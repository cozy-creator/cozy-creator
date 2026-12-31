//! This computer's machine, `local`: always recorded, never enabled. Anything that uses it boots
//! an in-process [`cozy_runtime::in_process::InProcessHost`] directly inside Calcifer (zero child
//! `engine` process, zero loopback HTTP/TLS/SSE/Cozy-Cap serialization for local runs), while
//! attaching to an already-running external `cozy machine serve` when one already holds the
//! machine root (such as a rental pod's image machine). Its executors give their memory back
//! after 5 minutes idle and the in-process machine stops after 15 minutes idle until used again.
use std::{
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

use api::{
    calcifer::DiskFull,
    config,
    error::{Error, Kind},
};
use platform::{
    lock::LockFile,
    paths::Home,
    watch::{Watcher, Writes},
};
use cozy_runtime::in_process::{InProcessHost, InProcessMachine, LocalBootOptions};
use futures_util::future::Shared;
use tokio::sync::oneshot;
use tracing::info;

use crate::store::Endpoint;

/// How long an already-running external Engine holding this computer's machine root may take to
/// publish its `api-ready.json` before `local` refuses it as not answering (cl-977).
/// Sampling cadence while waiting for an external Engine to write `api-ready.json` (resolution, never a deadline).
const SERVING_CHECK: Duration = Duration::from_secs(1);

/// How long the look at what's stuck may take: a read on a filesystem that stopped answering waits for good.
const LOOK: Duration = Duration::from_secs(2);

/// How `local` came up for Calcifer: either hosted directly in-process inside Calcifer, or
/// attached to an already-running external `cozy machine serve` process (e.g. a rental pod image).
pub(crate) enum StartedLocal {
    InProcess {
        endpoint: Endpoint,
        machine: InProcessMachine,
    },
    External(Endpoint),
}

pub(crate) type Start = Shared<oneshot::Receiver<Result<(), Error>>>;

struct HostSlot {
    generation: u64,
    host: Arc<InProcessHost>,
}

pub(crate) struct Local {
    root: PathBuf,
    home: Home,
    config: config::Config,
    /// Whether this `Local` instance owns the process-global Calcifer file store writer
    /// (`runs::files::store`). Enabled only by the serving daemon (`Machines::start_serving`)
    /// so isolated/auxiliary `Machines` instances never publish or hold process-global writer state.
    attach_shared_writer: bool,
    pub(crate) starting: tokio::sync::Mutex<()>,
    /// The start that's going, for everyone who waits for it (`Machines::local_up`).
    pub(crate) start: Mutex<Option<Start>>,
    next_generation: AtomicU64,
    /// True while this Calcifer is executing `InProcessHost::boot_local` (which holds `agent.lock`
    /// before `self.hosted` is populated), so `external_running()` never misclassifies our own
    /// in-flight boot as an external `cozy machine serve`.
    booting: AtomicBool,
    /// What it downloads for its graphics card and how far that is, while it does (`InProcessHost::boot_local_telling`).
    pub(crate) downloads: tokio::sync::watch::Sender<Option<cozy_runtime::ForTheCard>>,
    /// Live or shutting-down in-process Engine host. Remains populated until `host.shutdown()`
    /// finishes releasing `agent.lock`, so `external_running()` never misclassifies our own
    /// shutting-down host as an external `cozy machine serve`.
    hosted: Mutex<Option<HostSlot>>,
}

/// The code of a machine's start that failed.
pub(crate) const START_FAILED: &str = "machine_start_failed";

/// With less free, a disk is full to a machine that starts: its records, locks and logs are written before it serves.
const START_ROOM: u64 = 100_000_000;

struct BootingGuard<'a>(&'a AtomicBool);

impl<'a> BootingGuard<'a> {
    fn enter(flag: &'a AtomicBool) -> Self {
        flag.store(true, Ordering::Release);
        Self(flag)
    }
}

impl Drop for BootingGuard<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

impl Local {
    pub(crate) fn new(home: &Home, _user_home: &Path, config: &config::Config) -> Self {
        let mut config = config.clone();
        if cfg!(test) {
            // Unnamed, it's the store of whoever runs the tests, and one for all of them.
            config.machine.store.get_or_insert_with(|| home.root().join("tensorfs"));
        }
        Self {
            root: config.machine.root(home),
            home: home.clone(),
            config,
            attach_shared_writer: false,
            starting: tokio::sync::Mutex::new(()),
            start: Mutex::default(),
            next_generation: AtomicU64::new(1),
            booting: AtomicBool::new(false),
            downloads: tokio::sync::watch::Sender::new(None),
            hosted: Mutex::default(),
        }
    }

    pub(crate) fn with_shared_writer(mut self, attach: bool) -> Self {
        self.attach_shared_writer = attach;
        self
    }

    fn lock(&self) -> PathBuf {
        self.root.join("var/lib/cozy/machine/agent.lock")
    }

    /// Where Engine keeps the births of each vault view's processes (cl-1064).
    pub(crate) fn births(&self) -> PathBuf {
        self.root.join("var/lib/cozy/engine/private-executors")
    }

    fn ready(&self) -> PathBuf {
        self.root.join("var/lib/cozy/engine/api-ready.json")
    }

    fn start_log(&self) -> PathBuf {
        self.root.join("var/lib/cozy/machine/start.log")
    }

    /// Returns the live in-process Engine host and its monotonic generation if one is running
    /// inside Calcifer (not stopped). Does NOT clear `self.hosted` on a stopped host; cleanup
    /// clears `self.hosted` only after `agent.lock` is released.
    pub(crate) fn in_process(&self) -> Option<(u64, Arc<InProcessHost>)> {
        let hosted = self.hosted.lock().unwrap_or_else(|e| e.into_inner());
        hosted
            .as_ref()
            .filter(|slot| !slot.host.is_stopped())
            .map(|slot| (slot.generation, slot.host.clone()))
    }

    /// The generation of the currently tracked in-process host (live or shutting down), if any.
    pub(crate) fn host_generation(&self) -> Option<u64> {
        self.hosted
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|slot| slot.generation)
    }

    /// Whether an external `cozy machine serve` process (not this Calcifer's booting, live, or
    /// shutting-down in-process host) currently holds this computer's machine root.
    pub(crate) fn external_running(&self) -> bool {
        let ours = || self.booting.load(Ordering::Acquire) || self.host_generation().is_some();
        // Asked on both sides of the look: a start or a stop of our own may begin or end at that moment.
        !ours() && held(&self.lock()) && !ours()
    }

    /// Whether this computer's machine is currently running (either hosted live in-process inside
    /// Calcifer or externally holding `agent.lock`).
    pub(crate) fn running(&self) -> bool {
        self.in_process().is_some() || self.external_running()
    }

    /// Where an externally running Engine serves, as its `api-ready.json` says.
    pub(crate) fn endpoint(&self) -> Result<Endpoint, Error> {
        crate::machines::endpoint_of(&self.ready())
    }

    /// Where other computers reach this computer's machine: from the live in-process host's
    /// optional remote listener when hosted in-process, else from an external Engine's
    /// `api-ready.json`. None when purely local / loopback or stopped.
    pub(crate) fn reach(&self) -> Option<String> {
        if let Some((_, host)) = self.in_process() {
            return host.reach();
        }
        #[derive(serde::Deserialize)]
        struct Ready {
            reach: Option<String>,
        }
        let ready: Ready = serde_json::from_slice(&std::fs::read(self.ready()).ok()?).ok()?;
        ready.reach.filter(|_| self.external_running())
    }

    /// All non-loopback candidate `host:port` endpoints where peers can reach this computer's
    /// machine (LAN first, then Tailscale/CGNAT, then optional public address).
    pub(crate) fn reach_addresses(&self) -> Vec<String> {
        if let Some((_, host)) = self.in_process() {
            return host.reach_addresses();
        }
        #[derive(serde::Deserialize)]
        struct Ready {
            #[serde(default)]
            reach_addresses: Vec<String>,
            reach: Option<String>,
        }
        let Ok(bytes) = std::fs::read(self.ready()) else {
            return vec![];
        };
        let Ok(ready) = serde_json::from_slice::<Ready>(&bytes) else {
            return vec![];
        };
        if !self.external_running() {
            return vec![];
        }
        if !ready.reach_addresses.is_empty() {
            return ready.reach_addresses;
        }
        ready.reach.into_iter().collect()
    }

    /// Where an already-running external Engine serves; none when none runs externally.
    /// Cl-1375: wait on `api-ready.json`, external engine exit, or liveness stall evidence
    /// (never refuse `machine_not_answering` on a 300 s wall clock while large GPUs/arenas boot).
    pub(crate) async fn serving(&self) -> Result<Option<Endpoint>, Error> {
        if !self.external_running() {
            return Ok(None);
        }
        if let Ok(endpoint) = self.endpoint() {
            return Ok(Some(endpoint));
        }
        let woke = Arc::new(tokio::sync::Notify::new());
        let watched = woke.clone();
        let _watch = self.watch(move || watched.notify_one())?;
        let began = Instant::now();
        let mut watcher: Option<(u32, platform::liveness::PidWatcher)> = None;
        loop {
            if let Ok(endpoint) = self.endpoint() {
                return Ok(Some(endpoint));
            }
            if !self.external_running() {
                return Ok(None);
            }
            if let Some(pid) = self.external_pid() {
                let now = Instant::now();
                let need_new = watcher.as_ref().is_none_or(|(p, _)| *p != pid);
                if need_new {
                    watcher = Some((pid, platform::liveness::PidWatcher::new(pid, now)));
                }
                if let Some((_, w)) = watcher.as_mut() {
                    let report = w.check(now, 0);
                    if report.is_stalled() {
                        if report.evidence == Some(platform::liveness::Evidence::Exited) {
                            return Ok(None);
                        }
                        return Err(not_answering(
                            began,
                            &format!("{}; {}", report.summary(), self.stuck(Some(pid))),
                        ));
                    }
                }
            }
            let _ = tokio::time::timeout(SERVING_CHECK, woke.notified()).await;
        }
    }

    fn external_pid(&self) -> Option<u32> {
        let lock = platform::lock::LockFile::new(self.root.join("state").join("agent.lock"));
        let record = lock.holder().ok().flatten()?;
        serde_json::from_slice::<platform::process::Birth>(&record)
            .ok()
            .map(|b| b.pid)
    }

    /// Wakes `woke` as an external Engine writes where it serves.
    fn watch(&self, woke: impl FnMut() + Send + 'static) -> Result<Watcher, Error> {
        let dir = self.ready().parent().expect("a file has a directory").to_owned();
        let failed = |e: String| Error::new(Kind::Internal, "watch_failed", format!("{}: {e}", dir.display()));
        // Before its first start the directory isn't there yet.
        std::fs::create_dir_all(&dir).map_err(|e| failed(e.to_string()))?;
        Watcher::new("local-answer", &[(&dir, Writes::Named(&["api-ready.json"]))], woke)
            .map_err(|e| failed(e.to_string()))
    }

    /// What is stuck now (`stuck_now`), for an external start that isn't answering.
    fn stuck(&self, pid: Option<u32>) -> String {
        stuck_now(self.root.clone(), self.start_log(), pid)
    }

    /// Another computer's peer is admitted to use this machine (`keys/peers.json`): Calcifer
    /// starts it with itself, at login, and it stays up.
    pub(crate) fn authorized(&self) -> bool {
        !self.admitted_peers().is_empty()
    }

    /// Unix milliseconds until which a pairing offer is open on the live in-process host, if any.
    pub(crate) fn pairing_open_until_ms(&self) -> Option<i64> {
        self.in_process().and_then(|(_, host)| host.pairing_open_until_ms())
    }

    /// The admitted peers persisted in `keys/peers.json`.
    pub(crate) fn admitted_peers(&self) -> Vec<api::calcifer::AdmittedPeer> {
        let Ok(bytes) = std::fs::read(self.home.keys().join("peers.json")) else {
            return vec![];
        };
        serde_json::from_slice::<Vec<api::calcifer::AdmittedPeer>>(&bytes).unwrap_or_default()
    }

    /// Removes the peer matching `target` (by name or base64url public key) from `keys/peers.json`.
    /// When hosted in-process, reloads `Keys` immediately (ending its open streams) and closes
    /// the remote listener if no peers or offers remain.
    pub(crate) fn unshare(&self, target: &str) -> Result<bool, Error> {
        let wanted = target.trim();
        if wanted.is_empty() {
            return Err(Error::validation("peer_name_empty", "Name the peer to unshare."));
        }
        if let Some((_, host)) = self.in_process() {
            return host.unshare(wanted).map_err(|e| e.error);
        }
        let path = self.home.keys().join("peers.json");
        let mut entries = self.admitted_peers();
        let before = entries.len();
        entries.retain(|entry| {
            !entry.name.eq_ignore_ascii_case(wanted) && entry.public_key.trim() != wanted
        });
        let removed = entries.len() != before;
        if removed {
            let dir = path.parent().expect("peers.json has a directory");
            platform::durable::private_dir(dir)
                .map_err(|e| Error::internal("peers_unwritable", format!("{}: {e}", path.display())))?;
            let encoded = serde_json::to_vec_pretty(&entries)
                .map_err(|e| Error::internal("peers_unwritable", e.to_string()))?;
            platform::durable::replace(&path, &encoded, 0o600)
                .map_err(|e| Error::internal("peers_unwritable", format!("{}: {e}", path.display())))?;
        }
        Ok(removed)
    }

    /// Starts `local` in-process inside Calcifer via [`InProcessHost::boot_local`], or attaches
    /// to an already-running external `cozy machine serve` (such as a rental pod's image machine).
    /// Must be called while holding [`Self::starting`].
    pub(crate) async fn start_or_attach(
        &self,
        key: PathBuf,
        make_hooks: impl FnOnce(u64) -> (Arc<dyn Fn(i32) + Send + Sync>, Arc<dyn Fn() + Send + Sync>),
        downloads: Arc<dyn Fn(Option<cozy_runtime::ForTheCard>) + Send + Sync>,
    ) -> Result<StartedLocal, Error> {
        // Finish tearing down any previously idle-stopped host first so its `agent.lock` is
        // cleanly released before checking `external_running()` or booting a new host.
        let stale = {
            let hosted = self.hosted.lock().unwrap_or_else(|e| e.into_inner());
            hosted
                .as_ref()
                .filter(|slot| slot.host.is_stopped())
                .map(|slot| slot.host.clone())
        };
        if let Some(host) = stale {
            self.stop_host(&host).await;
            let mut hosted = self.hosted.lock().unwrap_or_else(|e| e.into_inner());
            if hosted.as_ref().is_some_and(|slot| Arc::ptr_eq(&slot.host, &host)) {
                *hosted = None;
            }
        }
        if let Some((_, host)) = self.in_process() {
            return Ok(StartedLocal::InProcess {
                endpoint: endpoint_of_host(&host),
                machine: host.machine(),
            });
        }
        if let Some(endpoint) = self.serving().await? {
            return Ok(StartedLocal::External(endpoint));
        }
        let log = self.start_log();
        let failed = |why: String| start_failed(&log, why, None);
        // A pod's machine is its image's, a rental with a Hub and an idle clock. One this starts would
        // own its root as neither. An explicit isolated COZY_MACHINE_ROOT is unaffected.
        if config::image_machine() && self.root == Path::new("/") {
            return Err(failed(
                "on a rental, its image starts the machine, and it isn't running now".into(),
            ));
        }
        let actor_public_key = crate::machines::signer(&key)?.verifying_key().actor_bytes();
        let generation = self.next_generation.fetch_add(1, Ordering::Relaxed);
        let (on_restart, on_idle_stop) = make_hooks(generation);
        let _booting = BootingGuard::enter(&self.booting);
        // A run sent while the machine starts waits for its store instead of finding it taken.
        let _taking = match self.attach_shared_writer {
            true => tokio::task::spawn_blocking(|| crate::runs::files::Handover::begin(None)).await.ok(),
            false => None,
        };
        let began = Instant::now();
        let host = InProcessHost::boot_local_telling(LocalBootOptions {
            home: self.home.clone(),
            config: self.effective_config(),
            actor_public_key,
            enable_webrtc: true,
            enable_remote_listener: true,
            on_restart: Some(on_restart),
            on_idle_stop: Some(on_idle_stop),
        }, downloads)
        .await
        .map_err(|e| start_failed(&log, e.to_string(), self.disk_full(platform::durable::quota_or_space(&e))))?;
        info!(
            target: "cozy.service_health",
            ms = began.elapsed().as_millis() as u64,
            worker_id = %host.worker_id(),
            generation,
            "this computer's machine serves in-process"
        );
        let endpoint = endpoint_of_host(&host);
        let machine = host.machine();
        if self.attach_shared_writer
            && let Some(writer) = host.store_writer()
        {
            crate::runs::files::attach_shared_writer(writer);
        }
        *self.hosted.lock().unwrap_or_else(|e| e.into_inner()) = Some(HostSlot { generation, host });
        drop(_booting);
        Ok(StartedLocal::InProcess { endpoint, machine })
    }

    /// The models in this computer's store, its machine running or not.
    pub(crate) fn models(&self) -> Vec<api::machine::Model> {
        cozy_runtime::in_process::local_store(&self.home, &self.config).map(|store| cozy_runtime::in_process::held_models(&store)).unwrap_or_default()
    }

    /// What this computer's store holds as `sha256`.
    pub(crate) fn model_object(&self, sha256: &str) -> Option<Vec<u8>> {
        let key = tensorfs::format::ObjectRef { sha256: sha256.to_owned(), length: 0 }.try_key().ok()?;
        std::fs::read(cozy_runtime::in_process::local_store(&self.home, &self.config).ok()?.join(key)).ok()
    }

    /// This computer's disk while it has no room for its machine to start, by what's free on it or as a write was `refused`; with the
    /// models that can go for it.
    pub(crate) fn disk_full(&self, refused: bool) -> Option<DiskFull> {
        let free = platform::durable::space(&self.root).ok()?.free;
        if !refused && free >= START_ROOM {
            return None;
        }
        let disk = |path: &Path| platform::durable::FileId::at(path).ok().map(|id| id.dev);
        let store = cozy_runtime::in_process::local_store(&self.home, &self.config).ok().filter(|store| disk(store) == disk(&self.root));
        let held = store.map(|store| cozy_runtime::in_process::held_models(&store)).unwrap_or_default();
        Some(DiskFull {
            line: format!("This computer's disk is full ({} free), and its machine needs some room to start.", api::room::bytes(free)),
            // One that's only here isn't suggested: it can't be downloaded again.
            models: crate::placement::removable(held.iter().filter(|model| model.unique_bytes > 0 && !model.model.starts_with("local/"))),
        })
    }

    /// Removes `model` from the machine's store by Calcifer itself, for a person whose machine doesn't start. None: it runs after all.
    /// Nothing starts or stops meanwhile. A run it left unfinished that reads the model downloads it again.
    pub(crate) async fn remove_unstarted(&self, model: &str) -> Result<Option<api::calcifer::RemovedModel>, Error> {
        let _starting = self.starting.lock().await;
        if self.running() || self.host_generation().is_some() {
            return Ok(None);
        }
        let model = model.trim().to_owned();
        if !tensorfs::format::model_name(&model) || model.contains('@') {
            return Err(Error::validation("model_ref_invalid", "Specify a model repository as org/name, without a release or lane"));
        }
        let internal = |why: String| Error::internal("model_remove_failed", why);
        let store = cozy_runtime::in_process::local_store(&self.home, &self.config).map_err(|e| internal(e.to_string()))?;
        let name = model.clone();
        let removed = tokio::task::spawn_blocking(move || crate::runs::files::without_machine(store, |store| store.remove_cached_model(&name)))
            .await
            .map_err(|e| internal(e.to_string()))??;
        Ok(Some(api::calcifer::RemovedModel { model, removed: removed.removed, cache_bytes_removed: removed.cache_bytes_removed, retained_bytes: removed.retained_bytes }))
    }

    /// Stops `host` on the blocking pool; its store is free again once this returns.
    async fn stop_host(&self, host: &Arc<InProcessHost>) {
        let (stopping, shared) = (host.clone(), self.attach_shared_writer);
        let _ = tokio::task::spawn_blocking(move || {
            let _giving = shared.then(|| crate::runs::files::Handover::begin(stopping.store_writer()));
            stopping.shutdown();
        })
        .await;
    }

    /// Shuts down the tracked in-process host asynchronously on the blocking pool, while the
    /// caller holds [`Self::starting`]. Keeps `self.hosted` populated until `host.shutdown()`
    /// finishes releasing `agent.lock`.
    ///
    /// When `expected_generation` is `Some(gen)`, returns `false` without touching the host if a
    /// different generation is currently hosted (preventing a stale idle/exit/restart event for
    /// Host #1 from tearing down a newly booted Host #2).
    pub(crate) async fn shutdown_locked(&self, expected_generation: Option<u64>) -> bool {
        let host = {
            let hosted = self.hosted.lock().unwrap_or_else(|e| e.into_inner());
            match (hosted.as_ref(), expected_generation) {
                (Some(slot), Some(expected)) if slot.generation == expected => Some(slot.host.clone()),
                (Some(_), Some(_)) | (None, Some(_)) => return false,
                (Some(slot), None) => Some(slot.host.clone()),
                (None, None) => None,
            }
        };
        if let Some(host) = host {
            self.stop_host(&host).await;
            let mut hosted = self.hosted.lock().unwrap_or_else(|e| e.into_inner());
            if hosted.as_ref().is_some_and(|slot| Arc::ptr_eq(&slot.host, &host)) {
                *hosted = None;
            }
        }
        true
    }

    /// Synchronous shutdown for Calcifer process teardown (`Machines::close`). Keeps
    /// `self.hosted` populated until `host.shutdown()` releases `agent.lock`.
    pub(crate) fn shutdown(&self) {
        let host = {
            let hosted = self.hosted.lock().unwrap_or_else(|e| e.into_inner());
            hosted.as_ref().map(|slot| slot.host.clone())
        };
        if let Some(host) = host {
            let _giving = self.attach_shared_writer.then(|| crate::runs::files::Handover::begin(host.store_writer()));
            host.shutdown();
            let mut hosted = self.hosted.lock().unwrap_or_else(|e| e.into_inner());
            if hosted.as_ref().is_some_and(|slot| Arc::ptr_eq(&slot.host, &host)) {
                *hosted = None;
            }
        }
    }

    /// Builds the config for an in-process boot, overlaying mutable machine settings
    /// (`gpu_memory_limit`, `models_budget`, `mode`) from `<home>/config.toml` when present while preserving
    /// this `Local`'s root, store, and test settings.
    fn effective_config(&self) -> config::Config {
        let mut cfg = self.config.clone();
        if let Ok(raw) = std::fs::read_to_string(self.home.config())
            && let Ok(disk) = toml::from_str::<config::Config>(&raw)
        {
            cfg.machine.gpu_memory_limit = disk.machine.gpu_memory_limit;
            cfg.machine.models_budget = disk.machine.models_budget;
            cfg.machine.mode = disk.machine.mode;
        }
        cfg
    }
}

fn endpoint_of_host(host: &InProcessHost) -> Endpoint {
    Endpoint {
        worker_id: host.worker_id().to_owned(),
        address: host.machine().identity(),
        addresses: vec![],
        pin: host.cert_pin(),
    }
}

/// `machine_start_failed`: why, and where its log is; on a full disk, how to make room.
fn start_failed(log: &Path, why: String, full: Option<DiskFull>) -> Error {
    let failed = |message: String| Error::new(Kind::Unavailable, START_FAILED, message);
    let log = log.display();
    let Some(full) = full else {
        return failed(format!("This computer's machine didn't start: {why}. Its log is at {log}.")).next("cozy doctor");
    };
    let error = failed(format!("{} It said: {why}. Its log is at {log}.", full.line)).remedy(match full.models.is_empty() {
        true => "Free some room on the disk, then try again.",
        false => "Remove a model you don't need, or free some room otherwise, then try again.",
    });
    full.models.iter().fold(error, |error, model| error.next(format!("cozy model uninstall {}", model.model)))
}

/// `machine_not_answering`: how long since it started, what is stuck, and the next command.
fn not_answering(began: Instant, stuck: &str) -> Error {
    let message = format!(
        "This computer's Engine isn't answering: it still isn't ready {}s after it started{stuck}.",
        began.elapsed().as_secs()
    );
    Error::new(Kind::Unavailable, "machine_not_answering", message)
        .remedy("This computer takes no work until it's ready. Run it on another machine, or rent one.")
        .next("cozy machine logs local")
}

/// What is stuck: an earlier Engine that can't exit (`stuck.json`), a process of this start's in the kernel, its log's last line.
/// Read on a thread of its own and waited for at most `LOOK`: the files may be on a filesystem that stopped answering.
fn stuck_now(root: PathBuf, log: PathBuf, pid: Option<u32>) -> String {
    let (said, heard) = std::sync::mpsc::channel();
    let looking = std::thread::Builder::new().name("local-stuck".into()).spawn(move || {
        let mut stuck = stuck_before(&root.join("var/lib/cozy/engine/update/stuck.json"));
        for member in pid.map(platform::process::tree).unwrap_or_default() {
            let pid = member.birth().pid;
            if let Some(wchan) = platform::process::in_kernel(pid) {
                let at = Some(&wchan)
                    .filter(|w| !w.is_empty())
                    .map(|w| format!(" at {w}"))
                    .unwrap_or_default();
                stuck += &format!("; process {pid} is stuck in the kernel{at}");
            }
        }
        if let Some(line) = std::fs::read_to_string(&log)
            .ok()
            .as_deref()
            .and_then(platform::process::last_line)
        {
            stuck += &format!("; its log ends with: {line}");
        }
        let _ = said.send(stuck);
    });
    match looking {
        Ok(_) => heard
            .recv_timeout(LOOK)
            .unwrap_or_else(|_| format!("; its files didn't answer a read within {}s", LOOK.as_secs())),
        Err(_) => String::new(),
    }
}

/// Whether an engine holds the machine root whose lock is at `lock`.
fn held(lock: &Path) -> bool {
    LockFile::new(lock).taken().unwrap_or(false)
}

/// The engines before this one that can't exit, as their stable parent recorded them (`cozy_runtime::machine::stuck`), each still there.
fn stuck_before(record: &Path) -> String {
    let Ok(raw) = std::fs::read(record) else { return String::new() };
    let Ok(all) = serde_json::from_slice::<Vec<serde_json::Value>>(&raw) else { return String::new() };
    let mut said = String::new();
    for stuck in all {
        let Ok(birth) = serde_json::from_value::<platform::process::Birth>(stuck["birth"].clone()) else {
            continue;
        };
        let same = platform::process::Birth::of(birth.pid).is_ok_and(|now| now == birth);
        if !same || (platform::process::threads(birth.pid).is_empty() && birth.ended().unwrap_or(true)) {
            continue;
        }
        let thread = stuck["threads"]
            .as_array()
            .and_then(|threads| threads.iter().find(|t| t["state"] == "D"));
        let at = thread
            .and_then(|t| t["wchan"].as_str())
            .filter(|w| !w.is_empty())
            .map(|w| format!(" at {w}"))
            .unwrap_or_default();
        said += &format!(
            "; the previous Engine (process {}) can't exit and is stuck in the kernel{at}",
            birth.pid
        );
    }
    said
}

impl Local {
    /// It runs as a worker image's machine (its root is `/`), which its renter names the address of.
    pub(crate) fn image(&self) -> bool {
        self.root == Path::new("/")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Calcifer, machines::Machines, store::{RunJournal as _, Sent}};
    use api::{ids::Digest, machine as v1};
    use platform::lock::Kind as LockKind;
    use sha2::{Digest as _, Sha256};

    /// cl-1857: a person removes a model though their machine doesn't start, as on a full disk; another stays, and so does all of it while
    /// a machine has the store. Once it starts, the machine does it.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_model_can_be_removed_though_the_machine_does_not_start() {
        use tensorfs::{format::{Header, Model, Tree}, store::StoreWriter};
        let dir = tempfile::tempdir().unwrap();
        let home = Home::under(dir.path());
        home.open().unwrap();
        let mut cfg = config::Config::default();
        let (root, at) = (dir.path().join("machine-root"), dir.path().join("tensorfs-store"));
        (cfg.machine.root, cfg.machine.store, cfg.machine.visible_devices) = (Some(root.clone()), Some(at.clone()), Some(String::new()));
        {
            let mut writer = StoreWriter::open_exclusive(&at).unwrap();
            writer.complete_reconciliation(&Default::default(), &Default::default()).unwrap();
            let store = writer.store();
            for name in ["test/one", "test/two", "test/three"] {
                let weights = store.put_bytes(name.repeat(1000).as_bytes()).unwrap();
                let header = store.put_bytes(&Header::new(vec![weights], None, vec![], Default::default()).unwrap().to_cbor().unwrap()).unwrap();
                let tree = store.put_tree(&Tree::of("bf16", header, &Default::default()).unwrap()).unwrap();
                store.update_ref(name, |_| {
                    let mut model = Model::new(name);
                    model.set_lane("1", "bf16", tree.clone());
                    Some(model)
                }).unwrap();
            }
        }
        let calcifer = Calcifer::open(&home.calcifer()).unwrap();
        let machines = Machines::start(calcifer.clone(), home.clone(), dir.path(), &cfg);
        let api = crate::api::Api::new(calcifer.clone(), machines.clone(), "full-disk-test");
        let remove = async |model: &str| {
            let body = serde_json::to_vec(&api::calcifer::RemoveModel { model: model.into() }).unwrap();
            crate::machines::remove_model(axum::extract::State(api.clone()), axum::extract::Path("local".to_owned()), Ok(body.into())).await
                .map(|removed| (removed.0.removed, removed.0.cache_bytes_removed)).map_err(|refused| refused.0.code.to_string())
        };
        let held = || cozy_runtime::in_process::held_models(&at).into_iter().map(|model| model.model).collect::<Vec<_>>();
        assert_eq!(held(), ["test/one", "test/three", "test/two"]);

        // Where the machine keeps its state is a file: no start can make its folder.
        let blocked = root.join("var/lib/cozy/machine");
        std::fs::create_dir_all(blocked.parent().unwrap()).unwrap();
        std::fs::write(&blocked, b"").unwrap();
        assert_eq!(machines.local_up().await.unwrap_err().code, START_FAILED);
        {
            // Another program's machine has the store.
            let _theirs = StoreWriter::open_exclusive(&at).unwrap();
            assert_eq!(remove("test/one").await.unwrap_err(), "file_store_unusable");
        }
        assert!(remove("test/one").await.is_ok_and(|(removed, bytes)| removed && bytes > 8000));
        assert_eq!(held(), ["test/three", "test/two"]);
        assert!(remove("test/one").await.is_ok_and(|(removed, _)| !removed), "it's gone already");
        assert_eq!(remove("test/two@1").await.unwrap_err(), "model_ref_invalid");

        std::fs::remove_file(&blocked).unwrap();
        machines.local_up().await.unwrap();
        assert!(machines.local.remove_unstarted("test/two").await.unwrap().is_none(), "the machine runs: it's the machine's to do");
        assert_eq!(held(), ["test/three", "test/two"]);
        assert!(remove("test/two").await.is_ok_and(|(removed, _)| removed));
        assert_eq!(held(), ["test/three"]);
        machines.local.shutdown();
    }

    /// A full disk says so, with how to make room (cl-1857).
    #[test]
    fn a_start_on_a_full_disk_says_how_to_make_room() {
        let model = |name: &str| v1::Model { model: name.into(), unique_bytes: 1, ..Default::default() };
        let full = |models: &[v1::Model]| Some(DiskFull { line: "This computer's disk is full.".into(), models: crate::placement::removable(models.iter()) });
        let said = start_failed(Path::new("start.log"), "no space".into(), full(&[model("a/b"), model("c/d")]));
        assert_eq!((said.code.to_string(), said.message.as_str()), (START_FAILED.to_owned(), "This computer's disk is full. It said: no space. Its log is at start.log."));
        assert_eq!(said.next, ["cozy model uninstall a/b", "cozy model uninstall c/d"]);
        assert!(said.remedy.as_ref().unwrap().starts_with("Remove a model"));
        let none = start_failed(Path::new("start.log"), "no space".into(), full(&[]));
        assert!(none.next.is_empty() && none.remedy.as_ref().unwrap().starts_with("Free some room"));
        assert_eq!(start_failed(Path::new("start.log"), "no".into(), None).next, ["cozy doctor"]);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn calcifer_hosts_local_in_process_without_loopback_http_and_shuts_down_cleanly() {
        let dir = tempfile::tempdir().unwrap();
        let home = Home::under(dir.path());
        home.open().unwrap();
        let root = dir.path().join("machine-root");
        let store_dir = dir.path().join("tensorfs-store");

        let mut cfg = config::Config::default();
        cfg.machine.root = Some(root.clone());
        cfg.machine.store = Some(store_dir.clone());
        cfg.machine.visible_devices = Some(String::new());

        let calcifer = Calcifer::open(&home.calcifer()).unwrap();
        let machines = Machines::start(calcifer.clone(), home.clone(), dir.path(), &cfg);

        // Before it ever ran, it says what it downloads for its graphics card, as long as it does, and the queue has a row of it.
        let told = machines.for_the_card();
        let libraries = |done| cozy_runtime::ForTheCard { part: cozy_runtime::CardPart::Libraries { why: "they aren't here yet" }, done, total: 858_000_000 };
        told(Some(libraries(0)));
        told(Some(libraries(312_000_000)));
        let starting = machines.show("local").await.unwrap();
        assert_eq!((starting.state, starting.boot.as_deref()), (api::calcifer::MachineState::Booting, Some("downloading NVIDIA's libraries, 312 of 858 MB, because they aren't here yet")));
        let [row] = starting.operations.as_slice() else { panic!("{:?}", starting.operations) };
        assert_eq!((row.kind, row.display_label.as_str(), row.bytes_done, row.bytes_total), (api::calcifer::OperationKind::Download, "NVIDIA's libraries", 312_000_000, 858_000_000));
        assert_eq!(row.stage, "needed once so that this computer's graphics card can be used");
        // The next part is a row of its own.
        told(Some(cozy_runtime::ForTheCard { part: cozy_runtime::CardPart::Kernels, done: 0, total: 9 }));
        let next = machines.show("local").await.unwrap().operations;
        assert_eq!(next.iter().map(|row| row.display_label.as_str()).collect::<Vec<_>>(), ["Cozy's code for this graphics card"]);
        told(None);
        let over = machines.show("local").await.unwrap();
        assert_eq!((over.boot, over.operations.len()), (None, 0));

        // Boot `local` directly inside Calcifer with zero child process and zero loopback HTTP.
        machines.local_up().await.unwrap();
        assert!(machines.local_runs());
        assert!(machines.local.in_process().is_some());
        assert!(!machines.local.external_running());
        let host_writer = machines
            .local
            .in_process()
            .expect("in-process host")
            .1
            .store_writer()
            .expect("host store writer");
        assert!(
            !crate::runs::files::is_shared_writer(&host_writer),
            "isolated Machines::start must not publish its StoreWriter into the process-global file store"
        );
        drop(host_writer);
        assert!(
            !root.join("var/lib/cozy/engine/api-ready.json").exists(),
            "in-process local machine must not start a loopback HTTP server or write api-ready.json"
        );

        let row = machines.store().machine("local").unwrap().unwrap();
        let endpoint = row.endpoint.expect("in-process endpoint recorded");
        let expected_id = Digest::from_bytes(endpoint.pin).to_string();
        let expected_addr = format!("in-process://{expected_id}");
        assert_eq!(endpoint.worker_id, expected_id);
        assert_ne!(endpoint.worker_id, "local");
        assert_eq!(endpoint.address, expected_addr);

        let link = calcifer.link("local").unwrap().expect("in-process link attached");
        assert_eq!(link.worker(), expected_addr);

        // `status` directly in-process.
        let frame = link.status().await.unwrap();
        assert_eq!(frame.node.worker_id, expected_id);
        assert_eq!(frame.node.phase, v1::NodePhase::Ready);
        assert!(frame.webrtc.is_some(), "str0m WebRTC player listener remains available");

        // `machines.show("local")` observes the live in-process status.
        let shown = machines.show("local").await.unwrap();
        assert_eq!(shown.name, "local");
        assert_eq!(shown.address.as_deref(), Some(expected_addr.as_str()));
        assert_eq!(shown.status.as_ref().map(|s| s.node.phase), Some(v1::NodePhase::Ready));

        // `runs` directly in-process.
        let listed = link.runs(0, 10).await.unwrap();
        assert!(listed.runs.is_empty());

        // `put_objects` (via Link::write_many) + `held_many` directly in-process.
        let payload = b"calcifer in-process local object";
        let file = dir.path().join("input.bin");
        std::fs::write(&file, payload).unwrap();
        let digest_bytes: [u8; 32] = Sha256::digest(payload).into();
        let digest = Digest::from_bytes(digest_bytes);
        let landed = link
            .write_many(vec![(digest, payload.len() as u64, file)], false)
            .await
            .unwrap();
        assert_eq!(landed.len(), 1);
        assert_eq!(v1::held_bytes(&landed[0]), payload.len() as u64);

        let held = link.held_many(&[digest]).await.unwrap();
        assert_eq!(held.len(), 1);
        assert_eq!(v1::held_bytes(&held[0]), payload.len() as u64);

        // `cancel` directly in-process.
        let sent = Sent::for_test("run-in-process-cancel");
        let canceled = link.cancel(&sent).await.unwrap();
        assert_eq!(canceled.state, "canceled");

        // Graceful shutdown clears link, stops the in-process host, and releases root/store locks.
        drop(link);
        machines.close();
        calcifer.close();
        assert!(machines.local.in_process().is_none());
        assert!(!machines.local.running());
        assert!(
            calcifer.link("local").unwrap().is_none(),
            "persisted in-process endpoint must never dial TCP after shutdown"
        );

        // A subsequent Calcifer + Machines on the exact same root immediately boots cleanly.
        let calcifer2 = Calcifer::open(&home.calcifer()).unwrap();
        let machines2 = Machines::start(calcifer2.clone(), home, dir.path(), &cfg);
        assert!(
            calcifer2.link("local").unwrap().is_none(),
            "fresh Calcifer does not return a stale link before local_up"
        );
        machines2.local_up().await.unwrap();
        let frame2 = calcifer2.link("local").unwrap().unwrap().status().await.unwrap();
        assert_eq!(frame2.node.phase, v1::NodePhase::Ready);
        assert_eq!(frame2.boot_id, frame.boot_id);
        machines2.close();
        calcifer2.close();
    }

    /// cl-1611: the engine booted on without its caller and kept the store locked, so no later start worked.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_start_goes_on_when_its_caller_leaves() {
        let dir = tempfile::tempdir().unwrap();
        let home = Home::under(dir.path());
        home.open().unwrap();
        let mut cfg = config::Config::default();
        cfg.machine.root = Some(dir.path().join("machine-root"));
        cfg.machine.store = Some(dir.path().join("tensorfs-store"));
        cfg.machine.visible_devices = Some(String::new());
        let calcifer = Calcifer::open(&home.calcifer()).unwrap();
        let machines = Machines::start(calcifer.clone(), home, dir.path(), &cfg);

        let held = machines.local.starting.lock().await;
        let task = machines.clone();
        let caller = tokio::spawn(async move { task.local_up().await });
        while machines.local.start.lock().unwrap().is_none() {
            tokio::task::yield_now().await;
        }
        assert_eq!(machines.list(false).await.unwrap().machines[0].state, api::calcifer::MachineState::Booting);
        drop(held);
        while !machines.local.booting.load(Ordering::Acquire) {
            tokio::task::yield_now().await;
        }
        caller.abort();
        assert!(caller.await.unwrap_err().is_cancelled());

        machines.local_up().await.unwrap();
        assert!(machines.local_runs());
        assert_eq!(machines.local.host_generation(), Some(1), "the start its caller left is the one that serves");
        assert!(machines.local.start.lock().unwrap().is_none());
        machines.close();
        calcifer.close();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_run_waiting_for_the_start_stays_queued_when_calcifer_stops() {
        let dir = tempfile::tempdir().unwrap();
        let home = Home::under(dir.path());
        home.open().unwrap();
        let mut cfg = config::Config::default();
        cfg.machine.root = Some(dir.path().join("machine-root"));
        cfg.machine.store = Some(dir.path().join("tensorfs-store"));
        cfg.machine.visible_devices = Some(String::new());
        let calcifer = Calcifer::open(&home.calcifer()).unwrap();
        let machines = Machines::start(calcifer.clone(), home, dir.path(), &cfg);

        let _held = machines.local.starting.lock().await;
        let submit = api::calcifer::SubmitRun {
            project: None,
            agreed: None,
            stays: vec![],
            placed: false,
            prompt: Default::default(), goes: None,
            on: api::calcifer::On::Machine("local".into()),
            hub: String::new(),
            kind: api::calcifer::Kind::Call,
            target: "_/ideogram-4-6/image".into(),
            spec: v1::RunSpec::default(),
            inputs: vec![],
            held: vec![],
            out: None,
            warnings: vec![],
        };
        let run = calcifer.submit("waits-for-local", submit, crate::store::Task::None).await.unwrap().run;
        let waits = async {
            while machines.local.start.lock().unwrap().is_none() {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        };
        tokio::time::timeout(Duration::from_secs(10), waits).await.expect("the run asks for the start");
        machines.close();
        // Time for a wrong answer to reach the run.
        tokio::time::sleep(Duration::from_millis(300)).await;
        calcifer.close();
        let run = calcifer.maintenance_store().run(run.id.as_str()).unwrap().unwrap();
        assert_eq!(run.state, crate::store::State::Queued, "{:?}", run.reason);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn stale_generation_stop_cannot_tear_down_newer_in_process_host() {
        let dir = tempfile::tempdir().unwrap();
        let home = Home::under(dir.path());
        home.open().unwrap();
        let root = dir.path().join("machine-root");
        let store_dir = dir.path().join("tensorfs-store");

        let mut cfg = config::Config::default();
        cfg.machine.root = Some(root.clone());
        cfg.machine.store = Some(store_dir);
        cfg.machine.visible_devices = Some(String::new());

        let calcifer = Calcifer::open(&home.calcifer()).unwrap();
        let machines = Machines::start(calcifer.clone(), home, dir.path(), &cfg);

        // Boot Host #1.
        machines.local_up().await.unwrap();
        let gen1 = machines.local.host_generation().expect("host 1 generation");
        assert!(machines.local_runs());

        // Stop Host #1 cleanly with its matching generation, then boot Host #2.
        assert!(machines.local_stopped_if(Some(gen1)).await);
        assert!(!machines.local_runs());
        assert!(calcifer.link("local").unwrap().is_none());

        machines.local_up().await.unwrap();
        let gen2 = machines.local.host_generation().expect("host 2 generation");
        assert!(gen2 > gen1);
        assert!(machines.local_runs());

        // A lagging callback/watcher for Host #1 (or an external `None` watcher) MUST NOT
        // stop or clear the newly booted Host #2.
        assert!(!machines.local_stopped_if(Some(gen1)).await);
        assert!(!machines.local_stopped_if(None).await);
        assert!(machines.local_runs());
        assert_eq!(machines.local.host_generation(), Some(gen2));
        let frame = calcifer.link("local").unwrap().unwrap().status().await.unwrap();
        assert_eq!(frame.node.phase, v1::NodePhase::Ready);

        // Stopping with Host #2's matching generation tears it down cleanly and releases agent.lock.
        assert!(machines.local_stopped_if(Some(gen2)).await);
        assert!(!machines.local_runs());
        assert!(machines.local.host_generation().is_none());
        assert!(calcifer.link("local").unwrap().is_none());
        let lock_path = root.join("var/lib/cozy/machine/agent.lock");
        assert!(
            LockFile::new(&lock_path).try_lock(LockKind::Exclusive).unwrap().is_some(),
            "agent.lock must be released once local_stopped_if finishes"
        );

        machines.close();
        calcifer.close();
    }

    #[test]
    fn external_running_ignores_in_flight_local_boot_cl1437() {
        let dir = tempfile::tempdir().unwrap();
        let home = Home::under(dir.path());
        home.open().unwrap();
        let root = dir.path().join("machine-root");
        let mut cfg = config::Config::default();
        cfg.machine.root = Some(root);
        let local = Local::new(&home, dir.path(), &cfg);

        std::fs::create_dir_all(local.lock().parent().unwrap()).unwrap();
        let _held_lock = LockFile::new(&local.lock())
            .try_lock(LockKind::Exclusive)
            .unwrap()
            .expect("acquired agent.lock");

        assert!(local.external_running(), "held agent.lock with no in-process host indicates external serve");
        {
            let _booting = BootingGuard::enter(&local.booting);
            assert!(
                !local.external_running(),
                "in-flight InProcessHost::boot_local must not be misclassified as external serve"
            );
        }
        assert!(local.external_running(), "clearing BootingGuard restores external detection");
    }
}
