//! Direct in-process handle to a running Engine instance (no TLS, HTTP, or Cozy-Cap framing).
//!
//! Calcifer's `InProcessMachine` adapter wraps [`InProcessMachine`] behind `trait ComputeMachine`
//! so local work executes in the same persistent Rust process as Calcifer while remote/rental
//! machines continue speaking pinned-TLS HTTP/2.
use std::{
    io::{self, Read as _},
    net::IpAddr,
    path::{Path, PathBuf},
    pin::Pin,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex, Weak,
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use ::api::{error::Error, machine as v1};
use bytes::Bytes;
use futures_util::{Stream, StreamExt as _};
use platform::{
    lock::{Held, LockFile},
    paths::Home,
    tail as logs,
};
use sha2::{Digest as _, Sha256};
use tokio::io::AsyncReadExt as _;

pub use crate::{held_models::held_models, reclaim::share};
use crate::{
    api::{
        auth::VerifiedActor,
        http::{blocking, followed, from_offset, open_gauges, received, run_id},
        machine_runs, machine_status, machine_update, MachineIdentity,
    },
    runs::{actor_id, OutputSnapshot, Runs},
};

/// A typed refusal returned by an in-process machine call, preserving HTTP status equivalents
/// (such as 412 for a moved output revision or 416 for an unsatisfiable byte range) alongside the
/// canonical [`api::error::Error`] envelope.
#[derive(Clone, Debug)]
pub struct InProcessError {
    pub status: u16,
    pub error: Error,
}

impl InProcessError {
    pub fn new(error: Error) -> Self {
        let status = error.http_status();
        Self { status, error }
    }

    pub fn with_status(status: u16, error: Error) -> Self {
        Self { status, error }
    }
}

impl From<Error> for InProcessError {
    fn from(error: Error) -> Self {
        Self::new(error)
    }
}

impl std::fmt::Display for InProcessError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} ({}): {}", self.error.code, self.status, self.error.message)
    }
}

impl std::error::Error for InProcessError {}

/// A run's newest preview returned directly from memory.
pub struct InProcessPreview {
    pub tag: String,
    pub step: String,
    pub media_type: String,
    pub body: Bytes,
}

/// One output of a run to read in-process.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct OutputTarget {
    pub run: String,
    pub output: String,
    /// A list item's 1-based index; 0 for a single output.
    pub index: u32,
    /// One file of a tree output, by its manifest path; empty for the manifest or single file.
    pub member: String,
}

/// A streamed byte range of an output at a pinned revision.
pub struct InProcessOutput {
    pub rev: u64,
    pub length: u64,
    pub range: (u64, u64),
    pub media_type: String,
    pub body: Pin<Box<dyn Stream<Item = Result<Bytes, InProcessError>> + Send>>,
}

/// A stream of typed items produced by an in-process Engine instance.
pub type InProcessStream<T> = Pin<Box<dyn Stream<Item = Result<T, InProcessError>> + Send>>;

struct LiveHost {
    identity: Arc<MachineIdentity>,
    runs: Arc<Runs>,
}

#[derive(Clone)]
enum MachineRef {
    Hosted(Weak<LiveHost>),
    #[cfg(test)]
    Owned(Arc<LiveHost>),
}

impl MachineRef {
    fn upgrade(&self) -> Option<Arc<LiveHost>> {
        match self {
            Self::Hosted(weak) => weak.upgrade(),
            #[cfg(test)]
            Self::Owned(strong) => Some(strong.clone()),
        }
    }
}

/// Direct in-process handle to a local engine's [`MachineIdentity`] and [`Runs`].
///
/// Holds only a weak reference to the owning [`InProcessHost`]'s live state so stale or cached
/// handles never keep `Store` or its exclusive OS `owner.lock` alive past
/// [`InProcessHost::shutdown`].
#[derive(Clone)]
pub struct InProcessMachine {
    identity_uri: String,
    target: MachineRef,
    actor: VerifiedActor,
    private: Option<(v1::LocalPrivateStorage, String)>,
}

const READ_CHUNK: usize = 64 << 10;
/// Largest per-object size accepted by `put_objects` (matches `api::http::BATCHED_EACH`).
const BATCHED_EACH: u64 = 64 << 20;

/// Exit code used by `Updates` when an update swapped the `cozy` binary on disk and requires
/// re-executing the host process (rather than reloading an in-process local host on the old binary).
pub const EXEC_EXIT: i32 = crate::machine::binary::EXEC_EXIT;

/// Configuration for booting a local engine instance directly inside the Calcifer process
/// (zero child process, zero loopback HTTP/TLS/SSE/Cozy-Cap for local work).
pub struct LocalBootOptions {
    /// Cozy home (`~/.cozy`), used for default machine root and owner/authorized keys.
    pub home: Home,
    /// Loaded Cozy configuration (`[machine]` settings and `dev` flag).
    pub config: ::api::config::Config,
    /// 32-byte SHA-256 actor key derived from this controller's FIPS 204 ML-DSA-65 owner key.
    pub actor_public_key: [u8; 32],
    /// Whether to bind the direct WebRTC (`cozy/1`) player listener.
    pub enable_webrtc: bool,
    /// Whether to expose the pinned-TLS HTTP machine listener when remote controllers are
    /// authorized (`keys/authorized`) or `machine.listen_host` is explicitly configured.
    pub enable_remote_listener: bool,
    /// Optional callback invoked when an update activates a restart (replaces `supervise::leave`
    /// so an in-process update never calls `std::process::exit`).
    pub on_restart: Option<Arc<dyn Fn(i32) + Send + Sync>>,
    /// Optional callback invoked when the local machine's idle clock expires and it stops itself.
    pub on_idle_stop: Option<Arc<dyn Fn() + Send + Sync>>,
}

/// Where the store of this computer's machine is, whether it runs or not.
pub fn local_store(home: &Home, config: &::api::config::Config) -> io::Result<PathBuf> {
    Ok(crate::config::for_local(home, config)?.grant.layout.store)
}

/// Single daemon-owned TensorFS [`tensorfs::store::StoreWriter`] handle shared with Calcifer.
pub type SharedStoreWriter = Arc<Mutex<tensorfs::store::StoreWriter>>;

struct HeldLocks {
    _agent: Held,
    _owner: std::fs::File,
    store_writer: Option<SharedStoreWriter>,
}

impl Drop for HeldLocks {
    fn drop(&mut self) {
        // Drop the TensorFS StoreWriter before releasing engine/owner.lock and agent.lock.
        let _ = self.store_writer.take();
        // Explicitly unlock before closing so a concurrent `fork()` before `execve()` in the
        // same process cannot retain `flock(2)` on an inherited open file description.
        let _ = self._owner.unlock();
    }
}

/// The executors of this computer's own machine get a group of their own, and this process one beside it ([`platform::contain::apart`]).
/// For the process that will run that machine, before it holds anything: what memory it has by then stays counted where it was.
pub fn apart(home: &platform::paths::Home, shared: &::api::config::Config) {
    let Ok(config) = crate::config::for_local(home, shared) else { return }; // the machine's start says why
    let engine = config.grant.layout.engine();
    if config.mode == ::api::config::MachineMode::Shared && std::fs::create_dir_all(&engine).is_ok() {
        group_apart(&engine);
    }
}

/// Once made, the groups stay for as long as this process lives.
fn group_apart(engine: &std::path::Path) {
    static SAID: std::sync::Once = std::sync::Once::new();
    let made = platform::contain::apart(&platform::contain::namespace(engine));
    SAID.call_once(|| match made {
        Ok(group) => tracing::info!("this machine's executors have a group of their own, {}", group.display()),
        Err(why) => tracing::info!("this machine's executors have no group of their own: {why}"),
    });
}

/// Owns a live in-process local engine instance inside Calcifer: its root/store locks,
/// execution service and executor pool, optional WebRTC/remote listeners, and idle lifecycle
/// thread. Calling [`Self::shutdown`] (or dropping the last `Arc`) stops everything cleanly
/// without terminating the host process.
pub struct InProcessHost {
    live: Mutex<Option<Arc<LiveHost>>>,
    actor_public_key: [u8; 32],
    worker_id: String,
    boot_id: String,
    cert_pin: [u8; 32],
    home: Home,
    state_dir: PathBuf,
    configured_listen_host: Option<IpAddr>,
    worker_port: Option<u16>,
    enable_remote_listener: bool,
    runtime: tokio::runtime::Handle,
    reach: Arc<Mutex<Option<String>>>,
    /// Set synchronously as soon as shutdown or idle-stop begins (`is_stopped()`).
    stopped: Arc<AtomicBool>,
    /// Serializes full teardown (`shutdown()`) so concurrent callers wait until all threads are
    /// joined and `agent.lock`/`owner.lock`/`store_claim` are released.
    torn_down: Mutex<bool>,
    tasks: Mutex<Vec<tokio::task::AbortHandle>>,
    webrtc: Mutex<Option<crate::api::WebRtcHandle>>,
    remote_listener: Arc<Mutex<Option<tokio::task::AbortHandle>>>,
    lifecycle_thread: Mutex<Option<std::thread::JoinHandle<()>>>,
    locks: Mutex<Option<HeldLocks>>,
}

/// Ensures `Service::force_stop()` runs if `boot_local` fails after `Service::open()`.
struct ServiceGuard(Option<Arc<crate::service::Service>>);

impl ServiceGuard {
    fn disarm(&mut self) {
        self.0 = None;
    }
}

impl Drop for ServiceGuard {
    fn drop(&mut self) {
        if let Some(service) = self.0.take() {
            let _ = service.force_stop();
        }
    }
}

/// Ensures partial async resources spawned in `boot_local` are cleaned up on error before
/// `InProcessHost` takes ownership.
struct AsyncBootGuard {
    service: Option<Arc<crate::service::Service>>,
    tasks: Vec<tokio::task::AbortHandle>,
    webrtc: Option<crate::api::WebRtcHandle>,
}

impl AsyncBootGuard {
    fn new(service: Arc<crate::service::Service>) -> Self {
        Self { service: Some(service), tasks: Vec::new(), webrtc: None }
    }

    fn take(mut self) -> (Vec<tokio::task::AbortHandle>, Option<crate::api::WebRtcHandle>) {
        self.service = None;
        (std::mem::take(&mut self.tasks), self.webrtc.take())
    }
}

impl Drop for AsyncBootGuard {
    fn drop(&mut self) {
        if let Some(webrtc) = self.webrtc.take() {
            webrtc.close();
        }
        for task in self.tasks.drain(..) {
            task.abort();
        }
        if let Some(service) = self.service.take() {
            let _ = service.force_stop();
        }
    }
}

impl InProcessHost {
    /// Boots a local engine instance in-process using the caller's current Tokio runtime.
    pub async fn boot_local(options: LocalBootOptions) -> io::Result<Arc<Self>> {
        Self::boot_local_telling(options, Arc::new(|_| {})).await
    }

    /// The same. `downloads` is told what the machine downloads for its graphics card, as it moves, at its start or
    /// later, and how far that is; None once it's over.
    pub async fn boot_local_telling(
        options: LocalBootOptions,
        downloads: Arc<dyn Fn(Option<crate::ForTheCard>) + Send + Sync>,
    ) -> io::Result<Arc<Self>> {
        let runtime = tokio::runtime::Handle::current();
        let LocalBootOptions {
            home,
            config: shared_config,
            actor_public_key,
            enable_webrtc,
            enable_remote_listener,
            on_restart,
            on_idle_stop,
        } = options;

        let loaded = crate::config::for_local(&home, &shared_config)?;
        let home_for_host = home.clone();
        let runtime_for_sidecars = runtime.clone();
        let booted = tokio::task::spawn_blocking(move || -> io::Result<_> {
            let crate::config::Config {
                grant,
                visible_devices,
                gpu_memory_limit,
                models_budget,
                mode,
                logs,
                gpu_samples,
                dev,
                vault_enabled,
                vault_quota_bytes,
                encrypt_objects,
                ..
            } = loaded;
            let layout = grant.layout.clone();
            std::fs::create_dir_all(&layout.state)?;
            let agent_lock = LockFile::new(layout.state.join("agent.lock"));
            let Some(agent_held) = agent_lock.claim().map_err(io::Error::other)? else {
                return Err(io::Error::new(
                    io::ErrorKind::AlreadyExists,
                    format!("another machine owns the root {}", layout.root.display()),
                ));
            };
            let birth = platform::process::Birth::own().map_err(io::Error::other)?;
            agent_held
                .publish(&serde_json::to_vec(&birth).map_err(io::Error::other)?)
                .map_err(io::Error::other)?;

            let lifetime = crate::machine::identity::open(&layout)?;
            let readiness = crate::machine::receipt::Readiness::open(
                Some(layout.bootstrap.join("readiness.json")),
                false,
                false,
            )?;
            if let Some(facts) = readiness.facts() {
                if crate::machine::receipt::boot_id(&facts).as_deref()
                    != Some(lifetime.boot_id.as_str())
                {
                    return Err(io::Error::other(
                        "the retained readiness facts name another boot than this machine root",
                    ));
                }
            }
            let fresh = readiness.facts().is_none();
            let keys = grant.keys(vec![])?;
            let leaf = crate::api::Leaf::machine(
                grant.worker_id.clone(),
                false,
                keys.clone(),
                lifetime,
                readiness,
            )?;
            let lifecycle = crate::machine::lifecycle::Lifecycle::open(
                layout.state.join("idle.json"),
                false,
                fresh,
                grant.idle_ms,
                false,
            )?;
            let engine = layout.engine();
            let generations = engine.join("generations");
            let paths = crate::machine::update::Paths::new_in_home(&engine, &grant.home);
            let stuck = crate::machine::stuck::current(&paths);
            let holder = stuck
                .first()
                .map(|stuck| format!("the engine before this one ({})", stuck.line()));
            let (owner_lock, store_writer, store) =
                crate::serve::own(&engine, &layout.store, false, holder.as_deref())?;
            crate::reclaim::share(&store, models_budget);
            if holder.is_some() {
                crate::serve::take_over_install_locks(&generations);
            }
            let origin = crate::origin::Machine::of_layout(store.clone(), &layout, true)?;
            // Before the sweep: earlier executor scopes are found where this machine's go.
            if mode == ::api::config::MachineMode::Shared {
                group_apart(&engine);
            }
            let cpu_slots = std::thread::available_parallelism()
                .map_or(1, |cores| (cores.get() / 4).max(1));
            let service = crate::service::Service::open_with_options(
                &engine,
                &generations,
                cpu_slots,
                store.clone(),
                false,
                encrypt_objects,
                false,
                crate::sealed_vault::swap,
                false,
            )?;
            service.configure_store_writer(store_writer.clone());
            let mut service_guard = ServiceGuard(Some(service.clone()));
            crate::objects::restore(&service.engine)?;
            let reclaimer = Arc::downgrade(&service);
            store.on_short(move |incoming| {
                reclaimer
                    .upgrade()
                    .is_some_and(|service| service.reclaim_for(incoming))
            });
            let (working, ended_ms) = service.engine.jobs(0)?;
            lifecycle.observe(
                crate::machine::lifecycle::Jobs { working, ended_ms },
                lifecycle.epoch(),
            );
            let holding = lifecycle.clone();
            service.hold_while(move || holding.holding());
            // Weak: a log follower keeps the lifecycle past the stop, which waits for whatever holds the engine's store.
            let executions = Arc::downgrade(&service.engine);
            lifecycle.on_change(move || {
                if let Some(executions) = executions.upgrade() {
                    executions.notify_activity();
                }
            });

            let updates = crate::machine::update::Updates::open(
                paths.clone(),
                service.engine.clone(),
                Some(lifecycle.clone()),
                Some(origin.clone()),
            )?;
            if let Some(restart_hook) = on_restart {
                updates.on_restart(restart_hook);
            } else {
                updates.on_restart(Arc::new(|code| {
                    tracing::warn!(code, "in-process local machine restart requested with no restart handler");
                }));
            }

            let (mut gpus, mut gpu_problems, opened) =
                crate::machine::receipt::gpus(visible_devices.as_deref(), !stuck.is_empty(), false);
            if let Some(why) = gpus
                .first()
                .and_then(|gpu| platform::gpu::below_floor(&gpu.driver_version))
            {
                gpu_problems.push(why);
                gpus.clear();
            }
            gpu_problems
                .iter()
                .for_each(|problem| tracing::error!("{problem}"));
            let broken = match (stuck.first(), opened) {
                (_, _) if gpus.is_empty() => None,
                (
                    Some(before),
                    crate::machine::receipt::GpuOpenCheck::Failed(
                        crate::machine::receipt::Unopened::Refused(why)
                        | crate::machine::receipt::Unopened::Silent(why),
                    ),
                ) => Some((
                    "stuck_in_driver",
                    format!(
                        "the engine before this one can't exit ({}), and its GPUs can't be opened: {why}",
                        before.line()
                    ),
                )),
                (
                    None,
                    crate::machine::receipt::GpuOpenCheck::Failed(
                        crate::machine::receipt::Unopened::Silent(why),
                    ),
                ) => Some(("stuck_in_driver", format!("its GPUs can't be opened: {why}"))),
                (
                    None,
                    crate::machine::receipt::GpuOpenCheck::Failed(
                        crate::machine::receipt::Unopened::Refused(why),
                    ),
                ) => Some(("gpus_unusable", format!("its GPUs can't be opened: {why}"))),
                (Some(before), crate::machine::receipt::GpuOpenCheck::Passed) => {
                    tracing::warn!(
                        "the engine before this one can't exit ({}); its GPUs still open, so this one serves",
                        before.line()
                    );
                    None
                }
                (_, crate::machine::receipt::GpuOpenCheck::Skipped)
                | (None, crate::machine::receipt::GpuOpenCheck::Passed) => None,
            };
            let broken = broken.map(|(code, message)| {
                tracing::error!("broken: {message}; it takes no work");
                ::api::machine::Broken { code: code.into(), message }
            });
            if let Some(broken) = &broken {
                lifecycle.broken(broken.clone());
            }
            updates.set_sidecar_context(
                grant.home.clone(),
                gpus.clone(),
                runtime_for_sidecars.clone(),
                dev,
                false,
            );
            let sidecars = if !gpus.is_empty() && broken.is_none() {
                crate::machine::local_sidecars::ensure_on_boot(
                    &paths,
                    &grant.home,
                    &updates,
                    &gpus,
                    &runtime_for_sidecars,
                    false,
                    false,
                    // This computer's machine starts because a run waits for it.
                    false,
                    &downloads,
                )
            } else {
                Ok(None)
            };
            let refused = sidecars.as_ref().err().inspect(|why| tracing::error!("{why}")).cloned();
            let sidecar_env = sidecars.ok().flatten();

            {
                let devices: Vec<String> =
                    gpus.iter().map(|g| g.device_index.to_string()).collect();
                let exec_home = engine.join("executor-home");
                std::fs::create_dir_all(&exec_home)?;
                crate::private_io::keep_births_in(engine.join("private-executors"))?;
                let mut executor_env =
                    crate::launch_identity::default_executor_environment(&exec_home, &grant.home.tools());
                if let Some(ref provisioned) = sidecar_env {
                    crate::machine::local_sidecars::apply_executor_env(
                        &mut executor_env,
                        provisioned,
                    );
                }
                let gpu_cfg = serde_json::json!({
                    "devices": devices.join(","),
                    "inventory": gpus,
                    "problems": gpu_problems,
                    "authorized_device_limit_bytes": null,
                    "gpu_memory_limit": gpu_memory_limit,
                    "environment": executor_env,
                    "sidecar_dir": sidecar_env.as_ref().map(|p| p.lib_dir.clone()),
                    "host": {"mode": mode.name()},
                    "gpu_samples": gpu_samples,
                    "dev": dev,
                    "broken": broken.as_ref().map(|b| format!("broken: {}", b.message)),
                });
                let gpu_cfg = serde_json::from_value::<crate::gpu_service::GpuConfig>(gpu_cfg)
                    .map_err(io::Error::other)?
                    .checked()?;
                service.configure_pool(crate::gpu_service::Pool::new(
                    &engine.join("gpu"),
                    gpu_cfg,
                    store.clone(),
                )?)?;
                service.complete_store_reconciliation()?;
                if let Some(pool) = service.pool() {
                    if !gpus.is_empty() && broken.is_none() {
                        if let Some(healer) = crate::machine::local_sidecars::SidecarHealer::new(
                            paths.clone(),
                            grant.home.clone(),
                            Arc::clone(&updates),
                            gpus.clone(),
                            runtime_for_sidecars.clone(),
                            false,
                            false,
                            downloads,
                            refused,
                        ) {
                            pool.set_sidecar_healer(Arc::new(healer));
                        }
                    }
                    let pool = Arc::downgrade(&pool);
                    updates.on_retire_native(Arc::new(move || {
                        pool.upgrade().map_or(Ok(()), |pool| pool.retire_native_executors())
                    }));
                }
            }
            if !gpus.is_empty() && gpu_samples.is_none() {
                let monitored: Vec<(u32, String)> = gpus
                    .iter()
                    .map(|g| (g.device_index, g.device_uuid.clone()))
                    .collect();
                platform::gpu::start_monitor(&monitored);
            }

            let webrtc_listener = if enable_webrtc {
                crate::machine::player::listen(
                    &layout.state,
                    grant.listen_host,
                    grant.webrtc_port,
                    true,
                )?
            } else {
                None
            };
            let webrtc_bound = webrtc_listener
                .as_ref()
                .map(|listener| listener.local_addr())
                .transpose()?;

            let crate::api::Leaf {
                authority,
                cert_pem,
                key_pem,
                cert_der,
                readiness,
                started_at_ms,
            } = leaf;
            let worker_id = authority.worker_id.clone();
            let boot_id = authority.boot_id.clone();
            let cert_pin: [u8; 32] = Sha256::digest(&cert_der).into();
            let vault_store = if vault_enabled && lifecycle.is_local() {
                Some(Arc::new(crate::vault_store::VaultStore::open(
                    &engine.join("vaults"),
                    vault_quota_bytes.unwrap_or(crate::vault_store::DEFAULT_QUOTA_BYTES),
                )?))
            } else {
                None
            };
            let identity = MachineIdentity {
                authority,
                cert_pem,
                key_pem,
                cert_der,
                readiness,
                started_at_ms,
                lifecycle: lifecycle.clone(),
                hubs: Vec::new(),
                updates: updates.clone(),
                webrtc: None,
                player: grant.webrtc_reach.clone(),
                webrtc_bound,
                webrtc_cert: std::sync::OnceLock::new(),
                store_logs: store.root().join("logs"),
                store: layout.store.clone(),
                logs,
                gpus,
                gpu_problems,
                gpu_memory_limit,
                gpu_samples,
                mode: mode.name(),
                // Pass `broken = false` so `Before::watch` never calls `supervise::leave` inside Calcifer.
                stuck: crate::machine::stuck::Before::watch(stuck, paths, false),
                broken,
                reach_addresses: Arc::default(),
                home: grant.home.clone(),
                pairing: Arc::new(crate::machine::pair::PairingStore::new()),
                vault_store,
                remote_pair_listener: None,
            };
            let measured = crate::machine::receipt::Measured {
                boot_id: &identity.authority.boot_id,
                worker_port: 0,
                cert_der: &identity.cert_der,
                gpus: identity.gpus.clone(),
                listener_bound: false,
                foreign_credential_refused: false,
                webrtc_port: identity.webrtc_bound.map(|bound| bound.port()),
            };
            identity.readiness.seal(measured.payload())?;
            let runs = crate::serve::wire_runs(
                &origin,
                &service,
                None,
            )?;
            if let Err(error) = updates.commit_and_ready(|| {}, |_| {}) {
                tracing::warn!("Runtime update commit: {error}");
            }
            service_guard.disarm();

            Ok((
                Arc::new(identity),
                runs,
                keys,
                webrtc_listener,
                worker_id,
                boot_id,
                cert_pin,
                layout.state,
                grant.configured_listen_host,
                grant.worker_port,
                HeldLocks {
                    _agent: agent_held,
                    _owner: owner_lock,
                    store_writer: Some(store_writer),
                },
            ))
        })
        .await
        .map_err(|error| io::Error::other(format!("in-process local boot stopped: {error}")))??;

        let (
            identity,
            runs,
            keys,
            webrtc_listener,
            worker_id,
            boot_id,
            cert_pin,
            state_dir,
            configured_listen_host,
            worker_port,
            locks,
        ) = booted;

        let mut boot_guard = AsyncBootGuard::new(runs.service.clone());
        if let Some(listener) = webrtc_listener {
            boot_guard.webrtc = Some(crate::api::spawn_webrtc(
                identity.clone(),
                runs.clone(),
                listener,
            )?);
        }

        let stopped = Arc::new(AtomicBool::new(false));
        let reach: Arc<Mutex<Option<String>>> = Arc::default();
        let remote_listener: Arc<Mutex<Option<tokio::task::AbortHandle>>> = Arc::default();
        // Wake lifecycle and close unused remote listener whenever admitted peer keys change.
        let (mut changes, woken) = (keys.subscribe(), Arc::downgrade(&runs.service.engine));
        let home_for_keys = home_for_host.clone();
        let pairing_for_keys = identity.pairing.clone();
        let remote_for_keys = remote_listener.clone();
        let reach_for_keys = reach.clone();
        let reach_addrs_for_keys = identity.reach_addresses.clone();
        boot_guard.tasks.push(
            runtime
                .spawn(async move {
                    while changes.changed().await.is_ok() {
                        close_remote_listener_if_unused(
                            &home_for_keys,
                            &pairing_for_keys,
                            &remote_for_keys,
                            &reach_for_keys,
                            &reach_addrs_for_keys,
                        );
                        if let Some(woken) = woken.upgrade() {
                            woken.notify_activity();
                        }
                    }
                })
                .abort_handle(),
        );

        let lifecycle_thread = {
            let lifecycle = identity.lifecycle.clone();
            let engine = runs.service.engine.clone();
            let stopped_flag = stopped.clone();
            let service = runs.service.clone();
            let released = service.clone();
            let stop_service = service.clone();
            let warm = service;
            let home_for_idle = home_for_host.clone();
            let pairing_for_idle = identity.pairing.clone();
            let remote_for_idle = remote_listener.clone();
            let reach_for_idle = reach.clone();
            let reach_addrs_for_idle = identity.reach_addresses.clone();
            std::thread::Builder::new()
                .name("local-lifecycle".into())
                .spawn(move || {
                    crate::machine::lifecycle::drive_in_process(
                        lifecycle,
                        engine,
                        stopped_flag,
                        move || released.release_idle(),
                        move || stop_service.stop(),
                        move || {
                            let has_pairing = pairing_for_idle.has_active();
                            let shared = !crate::machine::grant::unshared(&home_for_idle);
                            if !has_pairing && !shared {
                                close_remote_listener_if_unused(
                                    &home_for_idle,
                                    &pairing_for_idle,
                                    &remote_for_idle,
                                    &reach_for_idle,
                                    &reach_addrs_for_idle,
                                );
                            }
                            let swapped = crate::machine::binary::launch()
                                .is_some_and(|launch| launch.swapped());
                            (shared || warm.keeps_warm() || has_pairing) && !swapped
                        },
                        move || {
                            if let Some(callback) = on_idle_stop {
                                callback();
                            }
                        },
                    );
                })?
        };

        let (tasks, webrtc) = boot_guard.take();
        let live = Arc::new(LiveHost { identity, runs });
        let host = Arc::new(Self {
            live: Mutex::new(Some(live)),
            actor_public_key,
            worker_id,
            boot_id,
            cert_pin,
            home: home_for_host,
            state_dir,
            configured_listen_host,
            worker_port,
            enable_remote_listener,
            runtime,
            reach,
            stopped,
            torn_down: Mutex::new(false),
            tasks: Mutex::new(tasks),
            webrtc: Mutex::new(webrtc),
            remote_listener,
            lifecycle_thread: Mutex::new(Some(lifecycle_thread)),
            locks: Mutex::new(Some(locks)),
        });
        // If `sync_remote_listener()` fails, dropping `host` runs `InProcessHost::shutdown()`.
        host.sync_remote_listener()?;
        Ok(host)
    }

    fn live(&self) -> Option<Arc<LiveHost>> {
        self.live.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Direct in-process handle to this machine (no HTTP, TLS, SSE, or Cozy-Cap).
    pub fn machine(&self) -> InProcessMachine {
        let weak = self
            .live
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(Arc::downgrade)
            .unwrap_or_default();
        InProcessMachine::hosted(self.worker_id.clone(), weak, self.actor_public_key)
    }

    /// Single shared TensorFS [`tensorfs::store::StoreWriter`] owned by this in-process Engine.
    pub fn store_writer(&self) -> Option<SharedStoreWriter> {
        self.locks
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .and_then(|locks| locks.store_writer.as_ref().map(Arc::clone))
    }

    pub fn worker_id(&self) -> &str {
        &self.worker_id
    }

    pub fn boot_id(&self) -> &str {
        &self.boot_id
    }

    /// SHA-256 digest of this machine's persisted leaf TLS certificate DER.
    pub fn cert_pin(&self) -> [u8; 32] {
        self.cert_pin
    }

    /// Where other computers can reach this machine over TLS/HTTP when remote controllers are
    /// authorized or `listen_host` is explicitly configured; `None` when purely in-process.
    pub fn reach(&self) -> Option<String> {
        self.reach.lock().unwrap().clone()
    }

    /// All non-loopback candidate `host:port` endpoints where peers can reach this machine
    /// (LAN first, then Tailscale/CGNAT, then optional public address); empty when purely in-process.
    pub fn reach_addresses(&self) -> Vec<String> {
        self.live()
            .map(|live| live.identity.reach_addresses.read().unwrap().clone())
            .unwrap_or_default()
    }

    /// Unix milliseconds until which a pairing offer is open, if any.
    pub fn pairing_open_until_ms(&self) -> Option<i64> {
        self.live().and_then(|live| live.identity.pairing.open_until_ms())
    }

    /// Removes a peer (by name or base64url public key) from `keys/peers.json`, reloads `Keys`
    /// so its open streams end immediately, and closes the remote listener if no peers or offers
    /// remain.
    pub fn unshare(&self, target: &str) -> Result<bool, InProcessError> {
        let live = self.live().ok_or_else(crate::api::machine_stopped)?;
        let removed = live
            .identity
            .pairing
            .remove_peer_by_name_or_key(target, &self.home, &live.identity.authority.keys)
            .map_err(|e| Error::internal("unshare_failed", format!("could not update peer allowlist: {e}")))?;
        let _ = self.sync_remote_listener();
        live.runs.service.engine.notify_activity();
        Ok(removed)
    }

    /// Starts or stops the optional remote pinned-TLS HTTP listener to match whether a peer is
    /// currently admitted (`keys/peers.json`) or a pairing offer is active. `listen_host` picks
    /// the address when open, and never opens a listener on its own. When neither holds, zero
    /// HTTP listener sockets are bound.
    pub fn sync_remote_listener(&self) -> io::Result<()> {
        if !self.enable_remote_listener || self.is_stopped() {
            return Ok(());
        }
        let Some(live) = self.live() else {
            return Ok(());
        };
        let mut remote = self
            .remote_listener
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let has_pairing = live.identity.pairing.has_active();
        if !has_pairing && !crate::machine::grant::authorized(&self.home) {
            if !crate::machine::grant::unshared(&self.home) {
                return Ok(());
            }
            if let Some(handle) = remote.take() {
                handle.abort();
            }
            *self.reach.lock().unwrap_or_else(|e| e.into_inner()) = None;
            live.identity
                .reach_addresses
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .clear();
            return Ok(());
        }
        self.ensure_remote_listener_locked(&live, &mut remote)
    }

    /// Ensures the remote pinned-TLS HTTP listener is bound and mints a single-use pairing offer
    /// (`cozy-pair://v1/...`) for this local machine.
    pub fn create_pair_offer(
        &self,
        req: v1::PairOfferRequest,
    ) -> Result<v1::PairOfferResponse, InProcessError> {
        if self.is_stopped() {
            return Err(crate::api::machine_stopped().into());
        }
        let live = self.live().ok_or_else(crate::api::machine_stopped)?;
        let ttl_secs = crate::machine::pair::validate_offer_request(&req)?;
        let offer = {
            let mut remote = self
                .remote_listener
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if self.enable_remote_listener {
                self.ensure_remote_listener_locked(&live, &mut remote)
                    .map_err(|e| {
                        Error::unavailable(
                            "remote_listener_failed",
                            format!("could not start remote listener for pairing: {e}"),
                        )
                    })?;
            }
            let addresses = self.reach_addresses();
            let fingerprint = ::api::ids::Digest::from_bytes(self.cert_pin);
            match live.identity.pairing.create_offer(
                &req,
                &self.worker_id,
                &fingerprint,
                addresses,
            ) {
                Ok(offer) => offer,
                Err(err) => {
                    let still_needed = live.identity.pairing.has_active()
                        || !crate::machine::grant::unshared(&self.home);
                    if !still_needed {
                        if let Some(handle) = remote.take() {
                            handle.abort();
                        }
                        *self.reach.lock().unwrap_or_else(|e| e.into_inner()) = None;
                        live.identity
                            .reach_addresses
                            .write()
                            .unwrap_or_else(|e| e.into_inner())
                            .clear();
                    }
                    return Err(err.into());
                }
            }
        };
        // Close the temporary listener cleanly when this offer expires unclaimed and no
        // peers are admitted.
        let stopped = self.stopped.clone();
        let home = self.home.clone();
        let pairing = live.identity.pairing.clone();
        let remote_listener = self.remote_listener.clone();
        let reach = self.reach.clone();
        let reach_addresses = live.identity.reach_addresses.clone();
        let engine = Arc::downgrade(&live.runs.service.engine);
        let expiry_task = self
            .runtime
            .spawn(async move {
                tokio::time::sleep(Duration::from_secs(ttl_secs) + Duration::from_millis(250))
                    .await;
                if stopped.load(Ordering::Acquire) {
                    return;
                }
                if close_remote_listener_if_unused(
                    &home,
                    &pairing,
                    &remote_listener,
                    &reach,
                    &reach_addresses,
                ) {
                    if let Some(engine) = engine.upgrade() {
                        engine.notify_activity();
                    }
                }
            })
            .abort_handle();
        {
            let mut tasks = self.tasks.lock().unwrap_or_else(|e| e.into_inner());
            tasks.retain(|handle| !handle.is_finished());
            tasks.push(expiry_task);
        }
        live.runs.service.engine.notify_activity();
        Ok(offer)
    }

    fn ensure_remote_listener_locked(
        &self,
        live: &LiveHost,
        remote: &mut Option<tokio::task::AbortHandle>,
    ) -> io::Result<()> {
        if remote.as_ref().is_some_and(|handle| !handle.is_finished()) {
            return Ok(());
        }
        let host = crate::machine::grant::remote_listen_host(self.configured_listen_host);
        let listener = crate::machine::net::kept_listener(
            &self.state_dir.join("api-port"),
            host,
            self.worker_port,
        )?;
        let reach_addrs = crate::serve::reach_addresses(&listener, self.worker_port, None);
        let reach = reach_addrs
            .first()
            .cloned()
            .or_else(|| crate::serve::reach(&listener, self.worker_port, None));
        listener.set_nonblocking(true)?;
        let _guard = self.runtime.enter();
        let listener = tokio::net::TcpListener::from_std(listener)?;
        let identity = live.identity.clone();
        let runs = live.runs.clone();
        let handle = self
            .runtime
            .spawn(async move {
                if let Err(error) = crate::api::serve_http(listener, identity, runs).await {
                    tracing::error!("in-process machine remote listener stopped: {error}");
                }
            })
            .abort_handle();
        *remote = Some(handle);
        *self.reach.lock().unwrap_or_else(|e| e.into_inner()) = reach;
        *live
            .identity
            .reach_addresses
            .write()
            .unwrap_or_else(|e| e.into_inner()) = reach_addrs;
        Ok(())
    }

    /// Whether shutdown or idle-stop has been initiated for this host.
    pub fn is_stopped(&self) -> bool {
        self.stopped.load(Ordering::Acquire)
    }

    /// Cleanly stops this in-process local engine instance: marks it stopped, wakes waiters,
    /// aborts auxiliary listeners, stops the execution service and executor pool, joins both
    /// `machine-dispatch` and `local-lifecycle`, and releases `agent.lock`, `owner.lock`, and the
    /// TensorFS store claim. A run still preparing ends, to prepare again at the next start; whoever else has the
    /// store is waited for, however long, so the calling thread can't have it. Idempotent; concurrent callers wait until teardown finishes.
    pub fn shutdown(&self) {
        self.stopped.store(true, Ordering::Release);
        if let Some(live) = self.live() {
            live.runs.service.engine.notify_activity();
        }
        crate::activity::status_changed();
        let mut done = self.torn_down.lock().unwrap_or_else(|e| e.into_inner());
        if *done {
            return;
        }
        let live = self.live.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(webrtc) = self.webrtc.lock().unwrap_or_else(|e| e.into_inner()).take() {
            webrtc.close();
        }
        for task in self.tasks.lock().unwrap_or_else(|e| e.into_inner()).drain(..) {
            task.abort();
        }
        if let Some(remote) = self
            .remote_listener
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            remote.abort();
        }
        *self.reach.lock().unwrap_or_else(|e| e.into_inner()) = None;
        if let Some(live) = &live {
            live.identity
                .reach_addresses
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .clear();
            live.runs.stop_preparing();
            if let Err(error) = live.runs.service.force_stop() {
                tracing::warn!("stopping in-process local machine: {error}");
            }
        }
        if let Some(handle) = self
            .lifecycle_thread
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            if handle.thread().id() != std::thread::current().id() {
                let _ = handle.join();
            }
        }
        // Drop `store_writer` and live Engine/Identity/Runs (and every Arc<Store> / OwnerLock)
        // before releasing `agent.lock` and `engine/owner.lock` so a reboot immediately after
        // shutdown never hits `STORE_BUSY` on lingering handles.
        //
        // Coordinate via the process-local `OwnerRelease` condvar instead of opening a second
        // `flock(2)` file description on `<store>/owner.lock`: on Linux, open file descriptions
        // hold independent `flock(2)` locks, so a blocking shared lock in the same process
        // deadlocks against our own exclusive `OwnerLock` (and also stalls indefinitely if an
        // unrelated external process claims `owner.lock` right after we unlock it).
        let store_writer = self
            .locks
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_mut()
            .and_then(|locks| locks.store_writer.take());
        let store_release = live
            .as_ref()
            .map(|live| live.runs.service.engine.store.owner_release())
            .or_else(|| {
                store_writer
                    .as_ref()
                    .map(|writer| writer.lock().unwrap_or_else(|e| e.into_inner()).owner_release())
            });
        let projects = live.as_ref().map(|live| live.runs.service.engine.projects()).unwrap_or_default();
        drop(store_writer);
        drop(live);
        let on_current_thread_runtime = tokio::runtime::Handle::try_current()
            .is_ok_and(|h| h.runtime_flavor() == tokio::runtime::RuntimeFlavor::CurrentThread);
        if let Some(release) = store_release {
            if !release.is_released() && !on_current_thread_runtime {
                tracing::info!(store = %release.root().display(), holders = release.active_holders(), "the stop waits for the store's last holders");
                for _ in crate::private_io::wait_out(&projects, || release.is_released()) {
                    tracing::warn!("a project's folder doesn't answer: the stop leaves what waits for it");
                }
            }
        }
        let _ = self.locks.lock().unwrap_or_else(|e| e.into_inner()).take();
        *done = true;
    }
}

impl Drop for InProcessHost {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Aborts the optional remote pinned-TLS HTTP listener and clears its advertised reach addresses
/// when no peers are admitted and no pairing offers remain active. Returns `true` if a live listener
/// was closed.
fn close_remote_listener_if_unused(
    home: &Home,
    pairing: &crate::machine::pair::PairingStore,
    remote_listener: &Mutex<Option<tokio::task::AbortHandle>>,
    reach: &Mutex<Option<String>>,
    reach_addresses: &std::sync::RwLock<Vec<String>>,
) -> bool {
    let mut remote = remote_listener.lock().unwrap_or_else(|e| e.into_inner());
    // Check `has_active()` BEFORE `unshared(home)`: `claim` writes `peers.json` before removing
    // the active offer, so checking in this order never observes a transient false-false gap.
    if pairing.has_active() || !crate::machine::grant::unshared(home) {
        return false;
    }
    let had = remote
        .take()
        .map(|handle| {
            handle.abort();
        })
        .is_some();
    if had {
        *reach.lock().unwrap_or_else(|e| e.into_inner()) = None;
        reach_addresses
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }
    had
}

impl InProcessMachine {
    /// Boots a local engine instance directly inside the current process and returns its owning
    /// [`InProcessHost`] handle.
    pub async fn boot_local(options: LocalBootOptions) -> io::Result<Arc<InProcessHost>> {
        InProcessHost::boot_local(options).await
    }

    fn hosted(worker_id: String, live: Weak<LiveHost>, actor_public_key: [u8; 32]) -> Self {
        Self {
            identity_uri: format!("in-process://{worker_id}"),
            target: MachineRef::Hosted(live),
            actor: VerifiedActor { public_key: actor_public_key, owner: true, owns_machine: true },
            private: None,
        }
    }

    /// Wraps a running Engine's identity and runs table for the local owner controller whose
    /// 32-byte SHA-256 actor key (derived from its FIPS 204 ML-DSA-65 owner key) is `actor_public_key`.
    #[cfg(test)]
    pub(crate) fn new(
        identity: Arc<MachineIdentity>,
        runs: Arc<Runs>,
        actor_public_key: [u8; 32],
    ) -> Self {
        let identity_uri = format!("in-process://{}", identity.authority.worker_id);
        Self {
            identity_uri,
            target: MachineRef::Owned(Arc::new(LiveHost { identity, runs })),
            actor: VerifiedActor { public_key: actor_public_key, owner: true, owns_machine: true },
            private: None,
        }
    }

    fn live(&self) -> Result<Arc<LiveHost>, InProcessError> {
        self.target.upgrade().ok_or_else(|| crate::api::machine_stopped().into())
    }

    /// Stable identifier for this in-process machine instance.
    pub fn identity(&self) -> String {
        self.identity_uri.clone()
    }

    /// Lists every package served by this machine's runtime registry (`GET /v1/packages`, `cr-426`).
    pub async fn packages(&self) -> Result<::api::registry::Registry, InProcessError> {
        let live = self.live()?;
        let service = live.runs.service.clone();
        let registry = tokio::task::spawn_blocking(move || service.packages())
            .await
            .map_err(|_| Error::internal("packages_stopped", "package registry query stopped"))?
            .map_err(|detail| Error::unavailable("packages_unavailable", detail))?;
        Ok((*registry).clone())
    }

    /// Returns a handle scoped to a local private project workspace.
    pub fn with_private(&self, storage: v1::LocalPrivateStorage, token: String) -> Self {
        Self {
            private: Some((storage, token)),
            ..self.clone()
        }
    }

    async fn ensure_private(&self, live: &LiveHost) -> Result<Option<v1::LocalPrivateStorage>, InProcessError> {
        let Some((descriptor, token)) = &self.private else {
            return Ok(None);
        };
        if !live.identity.lifecycle.is_local() {
            return Err(Error::forbidden(
                "local_private_only",
                "private filesystem execution is supported only by this computer's local machine",
            )
            .into());
        }
        let (runs, project, token) = (live.runs.clone(), descriptor.clone(), token.clone());
        let actor = actor_id(self.actor);
        let vault_scope = crate::sealed_vault::current_scope();
        tokio::task::spawn_blocking(move || {
            crate::sealed_vault::within_optional_scope(vault_scope, || crate::runs::open_private(&runs, &project, &token, &actor))
        })
        .await
        .map_err(|_| Error::internal("private_storage_stopped", "opening the private workspace stopped"))??;
        Ok(Some(descriptor.clone()))
    }

    async fn scoped<T, F, Fut>(&self, work: F) -> Result<T, InProcessError>
    where
        F: FnOnce(Arc<LiveHost>) -> Fut,
        Fut: std::future::Future<Output = Result<T, InProcessError>>,
    {
        let live = self.live()?;
        let scope = self.ensure_private(&live).await?;
        crate::private_io::request_optional(scope, work(live)).await
    }

    /// Verifies that the local machine can protect private project execution storage.
    pub async fn probe_private(&self) -> Result<(), InProcessError> {
        let live = self.live()?;
        if !live.identity.lifecycle.is_local() {
            return Err(Error::forbidden(
                "local_private_only",
                "private filesystem execution is supported only by this computer's local machine",
            )
            .into());
        }
        self.ensure_private(&live).await?.ok_or_else(|| {
            Error::forbidden("private_storage_scope", "no private workspace was selected")
        })?;
        Ok(())
    }

    /// As it starts: forgets the projects of which `gone` says that no folder holds them any more.
    pub fn forget_gone(&self, gone: Arc<dyn Fn(&str) -> bool + Send + Sync>) {
        if let Ok(live) = self.live() { live.runs.service.engine.forget_gone_projects(gone); }
    }

    /// `waited_for` says what the renders waiting for this machine read, whenever an old model may go for another (`reclaim::share`).
    pub fn keeps(&self, waited_for: Arc<dyn Fn() -> Vec<String> + Send + Sync>) {
        *crate::reclaim::WAITED_FOR.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(waited_for);
    }

    /// Its models may take `most` in all from now on (`machine.models_budget`).
    pub fn models_budget(&self, most: Option<u64>) {
        if let Ok(live) = self.live() { live.runs.service.models_budget(most); }
    }

    /// Notifies the local machine that project `project`'s folder is gone.
    pub async fn project_gone(&self, project: &str) -> Result<(), InProcessError> {
        let live = self.live()?;
        if !live.identity.lifecycle.is_local() {
            return Err(Error::forbidden(
                "local_private_only",
                "only this computer's local machine runs its projects",
            )
            .into());
        }
        let project = project.to_owned();
        blocking(&live.runs, move |runs| {
            runs.service.engine.forget_project(&project).map(drop).map_err(|error| match error.kind() {
                std::io::ErrorKind::AlreadyExists => Error::conflict("project_present", error.to_string()),
                _ => Error::conflict("private_storage_busy", error.to_string()),
            })
        })
        .await?;
        Ok(())
    }

    /// See `Runs::view_gone`.
    pub async fn project_gone_at(&self, gone: v1::ViewGone) -> Result<(), InProcessError> {
        let live = self.live()?;
        if !live.identity.lifecycle.is_local() {
            return Err(Error::forbidden(
                "local_private_only",
                "only this computer's local machine runs its projects",
            )
            .into());
        }
        blocking(&live.runs, move |runs| runs.view_gone(&gone)).await?;
        Ok(())
    }

    /// Seals and closes the selected private workspace.
    pub async fn close_private(&self) -> Result<(), InProcessError> {
        let live = self.live()?;
        let descriptor = self.ensure_private(&live).await?.ok_or_else(|| {
            Error::forbidden("private_storage_scope", "no private workspace was selected")
        })?;
        let actor = actor_id(self.actor);
        crate::private_io::request_optional(Some(descriptor.clone()), async move {
            blocking(&live.runs, move |runs| {
                runs.service.engine.assert_private_idle(&descriptor.project_id).map_err(|_| {
                    Error::conflict(
                        "private_storage_busy",
                        "private execution or output finalization is still active",
                    )
                })?;
                if let Some(pool) = runs.service.pool() {
                    pool.close_private_namespace(&descriptor).map_err(|_| {
                        Error::conflict("private_storage_busy", "a private executor is still exiting")
                    })?;
                }
                runs.purge_private_wasm_memo(&descriptor.project_id);
                runs.service.let_go_in(&descriptor.project_id);
                runs.service.engine.close_private_storage(&descriptor.project_id).map_err(|_| {
                    Error::conflict("private_storage_busy", "private output custody is still active")
                })?;
                crate::private_io::close(&descriptor, &actor).map_err(|_| {
                    Error::conflict("private_storage_busy", "private input/output handles are still in use")
                })
            })
            .await
            .map_err(InProcessError::from)
        })
        .await
    }

    /// `Objects::clear_project`, of the selected project.
    pub async fn clear_private(&self, since_ms: i64, gone: Vec<String>) -> Result<bool, InProcessError> {
        let live = self.live()?;
        let descriptor = self.ensure_private(&live).await?.ok_or_else(|| Error::forbidden("private_storage_scope", "no private workspace was selected"))?;
        crate::private_io::request_optional(Some(descriptor.clone()), async move {
            blocking(&live.runs, move |runs| {
                runs.purge_private_wasm_memo(&descriptor.project_id);
                runs.objects.clear_project(since_ms, &gone).map_err(|error| Error::from(crate::objects::Refused::from(error)))
            })
            .await
            .map_err(InProcessError::from)
        })
        .await
    }

    /// Submits a batch of runs (plus inline carried objects), optionally opening the event stream
    /// for `batch.follow` in the same call.
    pub async fn submit_batch(
        &self,
        mut batch: v1::RunBatch,
    ) -> Result<(Vec<Result<v1::RunState, InProcessError>>, Option<InProcessStream<v1::RunEvent>>), InProcessError> {
        let actor = self.actor;
        self.scoped(move |live| async move {
            for request in &batch.runs {
                run_id(&request.id)?;
            }
            let follow = batch.runs.iter().position(|run| run.id == batch.follow);
            let followed_id = std::mem::take(&mut batch.follow);
            let admitted = live.identity.lifecycle.admit()?;
            let carried = std::mem::take(&mut batch.objects);
            let accepted = blocking(&live.runs, move |runs| {
                runs.accept_carrying(actor, carried, batch.runs)
            })
            .await?;
            drop(admitted);
            let answers: Vec<Result<v1::RunState, InProcessError>> = accepted
                .into_iter()
                .map(|admitted| match admitted {
                    Ok((_, state)) => Ok(state),
                    Err(error) => Err(InProcessError::from(error)),
                })
                .collect();
            if !follow.is_some_and(|at| answers[at].is_ok()) {
                return Ok((answers, None));
            }
            let events = match machine_runs::follow(live.runs.clone(), actor, followed_id, 0, None).await {
                Ok(events) => events,
                Err(_) => return Ok((answers, None)),
            };
            let stream: InProcessStream<v1::RunEvent> = Box::pin(followed(
                &live.identity,
                received(events).map(|item| item.map_err(InProcessError::from)),
            ));
            Ok((answers, Some(stream)))
        })
        .await
    }

    /// Submits a machine update run.
    pub async fn update(&self, request: v1::RunRequest) -> Result<v1::RunState, InProcessError> {
        if self.private.is_some() {
            return Err(Error::forbidden(
                "private_storage_operation",
                "this operation is not part of private project execution",
            )
            .into());
        }
        let live = self.live()?;
        run_id(&request.id)?;
        if request.spec.kind != v1::RunKind::Update {
            return Err(Error::validation(
                "invalid_kind",
                format!("work is sent to POST {}", v1::path::RUNS_BATCH),
            )
            .into());
        }
        let (_, state) = machine_update::submit(
            live.identity.clone(),
            live.runs.clone(),
            self.actor,
            request,
        )
        .await?;
        Ok(state)
    }

    /// Follows a run's event log after `after`.
    pub async fn events(&self, id: &str, after: u64) -> Result<InProcessStream<v1::RunEvent>, InProcessError> {
        let (id, actor) = (id.to_owned(), self.actor);
        self.scoped(move |live| async move {
            let (identity, owned) = (live.identity.clone(), id.clone());
            if blocking(&live.runs, move |runs| machine_update::owns(&identity, runs, actor, &owned)).await? {
                let events = machine_update::events(live.identity.clone(), id, after).await?;
                let stream: InProcessStream<v1::RunEvent> = Box::pin(followed(
                    &live.identity,
                    events.map(|item| item.map_err(InProcessError::from)),
                ));
                return Ok(stream);
            }
            let events = machine_runs::follow(live.runs.clone(), actor, id, after, None).await?;
            let stream: InProcessStream<v1::RunEvent> = Box::pin(followed(
                &live.identity,
                received(events).map(|item| item.map_err(InProcessError::from)),
            ));
            Ok(stream)
        })
        .await
    }

    /// Keeps the GPU of run `id`'s project free for its next ask, until it's dropped (`path::HOLD`).
    pub async fn hold(&self, id: &str) -> Result<InProcessStream<()>, InProcessError> {
        let (id, actor) = (id.to_owned(), self.actor);
        self.scoped(move |live| async move {
            let held: InProcessStream<()> = Box::pin(machine_runs::hold(live.runs.clone(), actor, id).await?);
            Ok(held)
        })
        .await
    }

    /// Replaces the upcoming jobs list.
    pub async fn upcoming(&self, list: v1::Upcoming) -> Result<(), InProcessError> {
        self.listed(crate::ahead::UPCOMING, list.jobs).await
    }

    /// Replaces the prepare demand list.
    pub async fn prepare(&self, list: v1::Prepare) -> Result<(), InProcessError> {
        self.listed(crate::ahead::PREPARE, list.items).await
    }

    async fn listed(&self, prefix: &'static str, items: Vec<v1::Predicted>) -> Result<(), InProcessError> {
        let actor = self.actor;
        self.scoped(move |live| async move {
            for item in &items {
                run_id(&format!("{prefix}{}", item.key))?;
            }
            let admitted = live.identity.lifecycle.admit()?;
            blocking(&live.runs, move |runs| crate::ahead::put(runs, actor, prefix, items, admitted)).await?;
            Ok(())
        })
        .await
    }

    /// Lists runs newest-first before `before`, up to `limit`.
    pub async fn runs(&self, before: u64, limit: u32) -> Result<v1::RunList, InProcessError> {
        let actor = self.actor;
        self.scoped(move |live| async move {
            let list = blocking(&live.runs, move |runs| runs.list(actor, before, limit)).await?;
            Ok(list)
        })
        .await
    }

    /// Fetches the machine's current status frame.
    pub async fn status(&self) -> Result<v1::StatusFrame, InProcessError> {
        let actor = self.actor;
        self.scoped(move |live| async move {
            let frame = machine_status::frame(&live.identity, &live.runs, actor).await?;
            Ok(frame)
        })
        .await
    }

    /// Watches status frames whenever the machine's state changes.
    pub async fn watch(&self) -> Result<InProcessStream<v1::StatusFrame>, InProcessError> {
        let live = self.live()?;
        let scope = self.ensure_private(&live).await?;
        let identity = Arc::downgrade(&live.identity);
        let runs = Arc::downgrade(&live.runs);
        let actor = self.actor;
        drop(live);
        let frames = crate::private_io::request_optional(scope, async move {
            machine_status::watch_weak(identity, runs, actor)
        })
        .await;
        Ok(Box::pin(frames.map(|item| item.map_err(InProcessError::from))))
    }

    /// Renews the idle clock and returns the updated status frame.
    pub async fn keepalive(&self) -> Result<v1::StatusFrame, InProcessError> {
        if self.private.is_some() {
            return Err(Error::forbidden(
                "private_storage_operation",
                "this operation is not part of private project execution",
            )
            .into());
        }
        let live = self.live()?;
        let lifecycle = live.identity.lifecycle.clone();
        blocking(&live.runs, move |_| lifecycle.renew()).await?;
        let frame = machine_status::frame(&live.identity, &live.runs, self.actor).await?;
        Ok(frame)
    }

    /// Cancels speculative ahead lists, halts load-ahead, and terminates idle GPU executors/daemons.
    pub async fn evict(&self) -> Result<v1::Evicted, InProcessError> {
        if self.private.is_some() {
            return Err(Error::forbidden(
                "private_storage_operation",
                "this operation is not part of private project execution",
            )
            .into());
        }
        let live = self.live()?;
        let admitted_upcoming = live.identity.lifecycle.admit()?;
        let admitted_prepare = live.identity.lifecycle.admit()?;
        let actor = self.actor;
        let evicted = blocking(&live.runs, move |runs| {
            let _ = crate::ahead::put(runs, actor, crate::ahead::UPCOMING, vec![], admitted_upcoming);
            let _ = crate::ahead::put(runs, actor, crate::ahead::PREPARE, vec![], admitted_prepare);
            match runs.service.pool() {
                Some(pool) => pool
                    .evict_idle()
                    .map_err(|e| Error::internal("evict_failed", e.to_string())),
                None => Ok(v1::Evicted::default()),
            }
        })
        .await?;
        Ok(evicted)
    }

    /// Deterministically replays the active boot of `Engine::NodeScheduler`'s WAL (`cl-1443`).
    pub async fn scheduler_replay(&self, from_seq: Option<u64>) -> Result<v1::SchedulerReplayReport, InProcessError> {
        if self.private.is_some() {
            return Err(Error::forbidden("private_storage_operation", "this operation is not part of private project execution").into());
        }
        let live = self.live()?;
        Ok(blocking(&live.runs, move |runs| match runs.service.pool() {
            Some(pool) => pool.scheduler_replay(from_seq).map_err(|e| Error::internal("scheduler_replay_failed", e.to_string())),
            None => Err(Error::unavailable("scheduler_unavailable", "this machine has no active GPU node scheduler")),
        }).await?)
    }

    /// Removes a cached model from the machine's store.
    pub async fn remove_model(&self, asked: v1::RemoveModel) -> Result<v1::RemovedModel, InProcessError> {
        if self.private.is_some() {
            return Err(Error::forbidden(
                "model_remove_scoped",
                "a model leaves the machine's store, never a project's",
            )
            .into());
        }
        let live = self.live()?;
        let model = asked.model.trim().to_owned();
        if !tensorfs::format::model_name(&model) || model.contains('@') {
            return Err(Error::validation(
                "model_ref_invalid",
                "Specify a model repository as org/name, without a release or lane",
            )
            .into());
        }
        let admitted = live.identity.lifecycle.admit()?;
        let asker = actor_id(self.actor);
        let removed = blocking(&live.runs, move |runs| {
            let reading = runs.reading(&model, &asker)?;
            if !reading.none() {
                let who = reading.said("and").unwrap_or_else(|| "another render".to_owned());
                let refused = Error::conflict(
                    "model_in_use",
                    format!("{model} is being used by {who}. Remove it once that finishes."),
                );
                return Err(match reading.first() {
                    Some(first) => refused.next(format!("cozy run watch {first}")),
                    None => refused,
                });
            }
            runs.service.let_go_of(&model);
            let result = runs
                .service
                .engine
                .store
                .remove_cached_model(&model)
                .map_err(|e| Error::internal("model_remove_failed", e.to_string()))?;
            if result.removed {
                runs.service
                    .engine
                    .with_journal(|journal| journal.move_catalog())
                    .map_err(|e| Error::internal("model_remove_failed", e.to_string()))?;
                runs.service.engine.notify_activity();
            }
            Ok(v1::RemovedModel {
                model,
                removed: result.removed,
                cache_bytes_removed: result.cache_bytes_removed,
                retained_bytes: result.retained_bytes,
            })
        })
        .await?;
        drop(admitted);
        Ok(removed)
    }

    fn resolve_log(&self, live: &LiveHost, name: &str) -> Result<logs::Log, InProcessError> {
        if self.private.is_some() {
            return Err(Error::forbidden(
                "private_storage_operation",
                "this operation is not part of private project execution",
            )
            .into());
        }
        match name {
            "tensorfs-transport" => Ok(logs::Log::rotated(live.identity.store_logs.clone(), "transport.log")),
            "memory" => Ok(logs::Log::rotated(live.identity.store_logs.clone(), "memory.log")),
            "engine" => Ok(logs::Log::daily(live.identity.logs.clone(), "engine")),
            _ => Err(Error::not_found("log_not_found", format!("this machine keeps no log {name}")).into()),
        }
    }

    /// Reads the newest `lines` whole lines (0 = all) of a machine log, optionally filtered from `since_ms`.
    pub async fn read_log(
        &self,
        name: &str,
        lines: u64,
        since_ms: Option<i64>,
    ) -> Result<Vec<u8>, InProcessError> {
        let live = self.live()?;
        let log = self.resolve_log(&live, name)?;
        let unreadable = |e: std::io::Error| Error::internal("log_unreadable", e.to_string());
        let body = blocking(&live.runs, move |_| {
            let text = log.read(logs::Start::Last(lines)).map_err(unreadable)?;
            let text = since_ms.map_or(text.as_str(), |since| v1::log_since(&text, since));
            Ok(text.as_bytes().to_vec())
        })
        .await?;
        Ok(body)
    }

    /// Follows a machine log from `lines` or cursor `after`.
    pub async fn follow_log(
        &self,
        name: &str,
        lines: u64,
        after: Option<&str>,
    ) -> Result<InProcessStream<v1::LogLines>, InProcessError> {
        let live = self.live()?;
        let log = self.resolve_log(&live, name)?;
        let start = match after {
            None => logs::Start::Last(lines),
            Some(id) => logs::Start::After(
                id.trim()
                    .parse()
                    .map_err(|_| Error::validation("invalid_request", "Last-Event-ID is not a log cursor"))?,
            ),
        };
        let unreadable = |e: std::io::Error| Error::internal("log_unreadable", e.to_string());
        let follow = blocking(&live.runs, move |_| match log.follow(start) {
            Ok(follow) => Ok(follow),
            Err(e) if e.is_unsupported() => Err(Error::unavailable("log_follow_unsupported", e.to_string())),
            Err(e) => Err(Error::internal("log_unreadable", e.to_string())),
        })
        .await?;
        let (sender, receiver) = tokio::sync::mpsc::channel(16);
        let leave = follow.on_leave();
        tokio::task::spawn_blocking(move || {
            let read = follow.run(|lines| sender.blocking_send(Ok(lines)).is_ok(), || !sender.is_closed());
            if let Err(e) = read {
                let _ = sender.blocking_send(Err(e));
            }
        });
        let stream = received(receiver).map(move |batch| {
            let _reading = &leave;
            match batch {
                Ok(batch) => Ok(v1::LogLines {
                    after: batch.after.to_string(),
                    text: batch.text,
                }),
                Err(e) => Err(InProcessError::from(unreadable(e))),
            }
        });
        Ok(Box::pin(followed(&live.identity, stream)))
    }

    /// Streams GPU gauge readings once per second while followed.
    pub async fn follow_gpus(&self) -> Result<InProcessStream<v1::GpuUse>, InProcessError> {
        let live = self.live()?;
        let gauges = open_gauges(&live.identity, &live.runs).await?;
        let readings = futures_util::stream::unfold((gauges, true), |(gauges, first)| async move {
            if !first {
                if gauges.is_empty() {
                    return std::future::pending().await;
                }
                tokio::time::sleep(Duration::from_secs(1)).await;
            }
            let at_unix_ms = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |at| at.as_millis() as i64);
            let gpus = gauges.read(at_unix_ms as usize / 1000).await;
            Some((Ok(v1::GpuUse { at_unix_ms, gpus }), (gauges, false)))
        });
        Ok(Box::pin(readings))
    }

    /// Returns the run's newest preview, or `None` when none is available yet.
    pub async fn preview(&self, id: &str) -> Result<Option<InProcessPreview>, InProcessError> {
        let (id, actor) = (id.to_owned(), self.actor);
        self.scoped(move |live| async move {
            run_id(&id)?;
            let Some(preview) = blocking(&live.runs, move |runs| runs.preview(actor, &id)).await? else {
                return Ok(None);
            };
            Ok(Some(InProcessPreview {
                tag: format!("\"p{}\"", preview.n),
                step: format!("{}/{}", preview.position, preview.total),
                media_type: preview.media_type.clone(),
                body: Bytes::from(preview.bytes.clone()),
            }))
        })
        .await
    }

    /// Cancels a run (tombstoning an unknown id as canceled).
    pub async fn cancel(&self, id: &str) -> Result<v1::RunState, InProcessError> {
        let (id, actor) = (id.to_owned(), self.actor);
        self.scoped(move |live| async move {
            run_id(&id)?;
            let (identity, owned) = (live.identity.clone(), id.clone());
            if blocking(&live.runs, move |runs| machine_update::owns(&identity, runs, actor, &owned)).await? {
                return Ok(machine_update::cancel(&live.identity, &id).await?);
            }
            let state = blocking(&live.runs, move |runs| runs.cancel(actor, &id)).await?;
            Ok(state)
        })
        .await
    }

    /// Purges a terminal run's artifacts, blobs, staging/scratch, and journal rows from the local
    /// in-process engine (`cl-1331`). Idempotent if already purged.
    pub async fn purge_artifacts(&self, id: &str) -> Result<(), InProcessError> {
        let (id, actor) = (id.to_owned(), self.actor);
        self.scoped(move |live| async move {
            run_id(&id)?;
            blocking(&live.runs, move |runs| runs.purge_artifacts(actor, &id, false)).await?;
            Ok(())
        })
        .await
    }

    /// Creates or extends a remote artifact lease (`POST /v1/artifacts/lease`).
    pub async fn lease_artifact(
        &self,
        req: v1::ArtifactLeaseRequest,
    ) -> Result<v1::ArtifactLease, InProcessError> {
        let actor = self.actor;
        self.scoped(move |live| async move {
            let (_, lease) = blocking(&live.runs, move |runs| runs.lease_artifact(actor, &req)).await?;
            Ok(lease)
        })
        .await
    }

    /// Explicitly releases a remote artifact lease early (`DELETE /v1/artifacts/lease/{id}`).
    pub async fn release_artifact_lease(&self, id: &str) -> Result<(), InProcessError> {
        let (id, actor) = (id.to_owned(), self.actor);
        self.scoped(move |live| async move {
            blocking(&live.runs, move |runs| runs.release_artifact_lease(actor, &id)).await?;
            Ok(())
        })
        .await
    }

    /// Queries held byte ranges for each digest in `digests`, preserving order.
    pub async fn held_many(&self, digests: &[String]) -> Result<Vec<v1::HeldObject>, InProcessError> {
        let (digests, actor) = (digests.to_vec(), actor_id(self.actor));
        self.scoped(move |live| async move {
            let held = blocking(&live.runs, move |runs| {
                digests
                    .into_iter()
                    .map(|digest| {
                        let ranges = runs.objects.held(&actor, &digest)?;
                        Ok(v1::HeldObject { digest, ranges })
                    })
                    .collect::<Result<Vec<_>, crate::objects::Refused>>()
                    .map_err(Error::from)
            })
            .await?;
            Ok(held)
        })
        .await
    }

    /// Lands multiple whole objects from local files directly into the object store.
    pub async fn put_objects(
        &self,
        objects: Vec<(String, u64, PathBuf)>,
    ) -> Result<Vec<v1::HeldObject>, InProcessError> {
        self.put_objects_with_background(objects, false).await
    }

    /// Lands multiple whole objects from local files directly into the object store; when
    /// `background` is true (speculative prefetch), does not reset the idle clock.
    pub async fn put_objects_with_background(
        &self,
        objects: Vec<(String, u64, PathBuf)>,
        background: bool,
    ) -> Result<Vec<v1::HeldObject>, InProcessError> {
        let actor = actor_id(self.actor);
        self.scoped(move |live| async move {
            drop(live.identity.lifecycle.admit()?);
            let mut held = Vec::with_capacity(objects.len());
            for (digest, length, path) in objects {
                if length > BATCHED_EACH {
                    return Err(Error::validation(
                        "object_too_large",
                        format!("{digest} is {length} bytes: one this large goes by PUT /v1/objects/{{digest}}"),
                    )
                    .into());
                }
                let data = tokio::fs::read(&path).await.map_err(|e| {
                    Error::validation("input_unreadable", format!("{}: {e}", path.display()))
                })?;
                if data.len() as u64 != length {
                    return Err(Error::validation(
                        "input_changed",
                        format!("{} changed: {} bytes, not {length}", path.display(), data.len()),
                    )
                    .into());
                }
                if !background {
                    live.identity.lifecycle.transferred();
                }
                let actor_for_call = actor.clone();
                let digest_for_call = digest.clone();
                let ranges = blocking(&live.runs, move |runs| {
                    runs.objects.carried(&actor_for_call, &digest_for_call, &data)?;
                    runs.objects.held(&actor_for_call, &digest_for_call).map_err(Error::from)
                })
                .await?;
                held.push(v1::HeldObject { digest, ranges });
            }
            Ok(held)
        })
        .await
    }

    /// Streams a single object from `path` directly into the local object store.
    pub async fn write_object(
        &self,
        digest: &str,
        length: u64,
        path: &Path,
        progress: &mut (dyn FnMut(u64, Option<f64>) + Send),
    ) -> Result<(), InProcessError> {
        self.write_object_with_background(digest, length, path, false, progress)
            .await
    }

    /// Streams a single object from `path` directly into the local object store; when `background`
    /// is true (speculative prefetch), does not reset the idle clock.
    pub async fn write_object_with_background(
        &self,
        digest: &str,
        length: u64,
        path: &Path,
        background: bool,
        progress: &mut (dyn FnMut(u64, Option<f64>) + Send),
    ) -> Result<(), InProcessError> {
        let digest = digest.to_owned();
        let path = path.to_owned();
        let actor = actor_id(self.actor);
        self.scoped(move |live| async move {
            drop(live.identity.lifecycle.admit()?);
            let digest_open = digest.clone();
            let Some(upload) = blocking(&live.runs, move |runs| {
                runs.objects.upload(&actor, &digest_open, length).map_err(Error::from)
            })
            .await?
            else {
                if length == 0 {
                    progress(0, None);
                }
                return Ok(());
            };
            let mut file = tokio::fs::File::open(&path).await.map_err(|e| {
                Error::validation("input_unreadable", format!("{}: {e}", path.display()))
            })?;
            let started = Instant::now();
            progress(0, None);
            let (sender, mut receiver) = tokio::sync::mpsc::channel::<Bytes>(8);
            let landing = upload.clone();
            let runs = live.runs.clone();
            let private = crate::private_io::current();
            let vault_scope = crate::sealed_vault::current_scope();
            let writer = tokio::task::spawn_blocking(move || {
                crate::sealed_vault::within_optional_scope(vault_scope, || {
                    crate::private_io::within(private, || -> Result<Vec<(u64, u64)>, crate::objects::Refused> {
                        let mut at = 0_u64;
                        let mut writer = landing.writer();
                        let mut wrote = Ok(());
                        while let Some(chunk) = receiver.blocking_recv() {
                            if at + chunk.len() as u64 > length {
                                wrote = Err(crate::objects::Refused {
                                    code: "object_length_exceeded",
                                    message: "the file grew past its expected length".into(),
                                    locked: None,
                                });
                                break;
                            }
                            if let Err(error) = landing.write_at(&mut writer, at, &chunk) {
                                wrote = Err(error);
                                break;
                            }
                            at += chunk.len() as u64;
                        }
                        drop(receiver);
                        let (held, _) = runs.objects.settled(&landing)?;
                        wrote.map(|()| held)
                    })
                })
            });
            let mut buf = vec![0_u8; READ_CHUNK];
            let mut sent = 0_u64;
            let mut read_error: Option<InProcessError> = None;
            while sent < length {
                let want = ((length - sent) as usize).min(buf.len());
                match file.read(&mut buf[..want]).await {
                    Ok(0) => {
                        read_error = Some(
                            Error::validation(
                                "input_unreadable",
                                format!("{}: ended at {sent} of {length} bytes", path.display()),
                            )
                            .into(),
                        );
                        break;
                    }
                    Ok(n) => {
                        if !background {
                            live.identity.lifecycle.transferred();
                        }
                        if sender.send(Bytes::copy_from_slice(&buf[..n])).await.is_err() {
                            break;
                        }
                        sent += n as u64;
                        let rate = sent as f64 / started.elapsed().as_secs_f64().max(1e-3);
                        progress(sent, Some(rate));
                    }
                    Err(e) => {
                        read_error = Some(
                            Error::validation("input_unreadable", format!("{}: {e}", path.display()))
                                .into(),
                        );
                        break;
                    }
                }
            }
            drop(sender);
            let held = writer
                .await
                .map_err(|_| Error::internal("machine_operation_stopped", "machine operation stopped"))?
                .map_err(Error::from)?;
            if let Some(err) = read_error {
                return Err(err);
            }
            let landed = v1::held_bytes(&held);
            if landed < length {
                return Err(Error::unavailable(
                    "object_incomplete",
                    format!("the machine holds {landed} of the {length} bytes of {digest}"),
                )
                .into());
            }
            let rate = length as f64 / started.elapsed().as_secs_f64().max(1e-3);
            progress(length, (length > 0).then_some(rate));
            Ok(())
        })
        .await
    }

    /// Gives the output `digest` a second name, `dest`, instead of a copy. False when it can't have one: then `read_output` has it.
    pub async fn link_output(&self, target: &OutputTarget, digest: &str, dest: &Path) -> Result<bool, InProcessError> {
        let (target, digest, dest, actor) = (target.clone(), digest.to_owned(), dest.to_owned(), self.actor);
        self.scoped(move |live| async move {
            let index = (target.index > 0).then_some(target.index);
            Ok(blocking(&live.runs, move |runs| runs.link_output(actor, &target.run, &target.output, index, &digest, &dest)).await?)
        })
        .await
    }

    /// Reads `[range.0, range.1)` (or the whole output when `range.1 <= range.0`) of an output
    /// at revision `rev` (0 = newest).
    pub async fn read_output(
        &self,
        target: &OutputTarget,
        range: (u64, u64),
        rev: u64,
    ) -> Result<InProcessOutput, InProcessError> {
        let (target, actor) = (target.clone(), self.actor);
        self.scoped(move |live| async move {
            let index = (target.index > 0).then_some(target.index);
            let snapshot = blocking(&live.runs, move |runs| match target.member.as_str() {
                "" => runs.open_output(actor, &target.run, &target.output, index),
                member => runs.open_member(actor, &target.run, &target.output, index, member),
            })
            .await?;
            if rev > 0 && snapshot.rev != rev {
                return Err(InProcessError::with_status(
                    412,
                    Error::conflict(
                        "output_revision_moved",
                        format!("the output is at revision {}", snapshot.rev),
                    ),
                ));
            }
            stream_snapshot(snapshot, range, live.identity.lifecycle.clone())
        })
        .await
    }
}

fn stream_snapshot(
    snapshot: OutputSnapshot,
    range: (u64, u64),
    lifecycle: Arc<crate::machine::lifecycle::Lifecycle>,
) -> Result<InProcessOutput, InProcessError> {
    let OutputSnapshot {
        rev,
        parts,
        length,
        media_type,
        ..
    } = snapshot;
    let (start, end) = if range.1 > range.0 {
        let start = range.0;
        let end = range.1.min(length);
        if start >= end {
            return Err(InProcessError::with_status(
                416,
                Error::validation("range_unsatisfiable", format!("the output is {length} bytes")),
            ));
        }
        (start, end)
    } else {
        (0, length)
    };
    let reader = from_offset(parts, start)
        .map_err(|e| Error::internal("output_unreadable", e.to_string()))?
        .take(end - start);
    let (sender, receiver) = tokio::sync::mpsc::channel(4);
    tokio::task::spawn_blocking(move || {
        let (mut reader, mut buffer, mut left) = (reader, vec![0_u8; 1 << 20], end - start);
        while left > 0 {
            let read = match reader.read(&mut buffer) {
                Ok(0) => Err(InProcessError::from(Error::internal(
                    "output_short",
                    "the output's bytes ended before its length",
                ))),
                Ok(n) => Ok(Bytes::copy_from_slice(&buffer[..n])),
                Err(error) => Err(InProcessError::from(Error::internal(
                    "output_unreadable",
                    error.to_string(),
                ))),
            };
            left = match &read {
                Ok(bytes) => left - bytes.len() as u64,
                Err(_) => 0,
            };
            if sender.blocking_send(read).is_err() {
                return;
            }
        }
    });
    let body = received(receiver).map(move |chunk| {
        if chunk.is_ok() {
            lifecycle.transferred();
        }
        chunk
    });
    Ok(InProcessOutput {
        rev,
        length,
        range: (start, end),
        media_type,
        body: Box::pin(body),
    })
}

/// A running pinned-TLS Engine `/v1/vaults/*` listener backed by a real
/// [`crate::vault_store::VaultStore`], for in-process end-to-end client/server vault sync tests.
pub struct VaultPeerServer {
    address: String,
    worker_id: String,
    cert_pin: [u8; 32],
    vaults_dir: PathBuf,
    keybag_tag: Arc<std::sync::Mutex<Option<Option<&'static str>>>>,
    task: tokio::task::AbortHandle,
}

impl VaultPeerServer {
    /// Starts an isolated pinned-TLS HTTP/2 Engine `/v1/vaults/*` peer server rooted at `root`.
    /// `peers` lists each authorized controller's FIPS 204 `ML-DSA-65` verifying key and its [`v1::PeerTier`].
    pub async fn start(
        root: &Path,
        _worker_id: &str,
        quota_bytes: u64,
        peers: Vec<(::api::machine::capability::MlDsa65VerifyingKey, v1::PeerTier)>,
    ) -> io::Result<Self> {
        use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine as _};
        use hyper_util::{
            rt::{TokioExecutor, TokioIo},
            server::conn::auto,
            service::TowerToHyperService,
        };
        use tokio_rustls::TlsAcceptor;

        let layout = crate::machine::grant::Layout::new(root, None);
        let lifetime = crate::machine::identity::open(&layout)?;
        let cert_pin: [u8; 32] = Sha256::digest(&lifetime.cert_der).into();
        let tls_config = crate::api::tls(&lifetime.key_pem, &lifetime.cert_der)?;
        let acceptor = TlsAcceptor::from(Arc::new(tls_config));

        let mut verifying = Vec::with_capacity(peers.len());
        let mut tiers = std::collections::HashMap::with_capacity(peers.len());
        for (vk, tier) in peers {
            tiers.insert(URL_SAFE_NO_PAD.encode(vk.as_bytes()), tier);
            verifying.push(vk);
        }
        let home_keys = crate::api::auth::HomeKeys {
            keys: verifying,
            tiers,
        };
        let keys =
            crate::api::auth::Keys::read(vec![], move || Ok(home_keys.clone()), || [(0, None); 2])?;
        let fingerprint = ::api::ids::Digest::from_bytes(cert_pin).to_string();
        let authority = crate::api::auth::Authority {
            worker_id: fingerprint.clone(),
            fingerprint: fingerprint.clone(),
            rental: false,
            boot_id: lifetime.boot_id,
            keys,
        };
        let lifecycle = crate::machine::lifecycle::Lifecycle::open(
            layout.state.join("idle.json"),
            false,
            true,
            900_000,
            false,
        )?;
        let vaults_dir = layout.engine().join("vaults");
        let store = Arc::new(crate::vault_store::VaultStore::open(
            &vaults_dir,
            quota_bytes,
        )?);
        let keybag_tag = Arc::new(std::sync::Mutex::new(None::<Option<&'static str>>));
        let given = Arc::clone(&keybag_tag);
        let router = crate::api::vault::router_for_peer(authority, lifecycle, Some(store)).layer(
            axum::middleware::map_response(move |mut response: axum::response::Response| {
                if let Some(tag) = *given.lock().expect("keybag tag") {
                    let headers = response.headers_mut();
                    match (headers.remove(axum::http::header::ETAG), tag) {
                        (Some(_), Some(tag)) => { headers.insert(axum::http::header::ETAG, axum::http::HeaderValue::from_static(tag)); }
                        _ => {}
                    }
                }
                std::future::ready(response)
            }),
        );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let service = TowerToHyperService::new(router);
        let http = Arc::new(auto::Builder::new(TokioExecutor::new()));
        let task = tokio::spawn(async move {
            loop {
                let (stream, _) = match listener.accept().await {
                    Ok(accepted) => accepted,
                    Err(_) => break,
                };
                let _ = stream.set_nodelay(true);
                let acceptor = acceptor.clone();
                let http = http.clone();
                let service = service.clone();
                tokio::spawn(async move {
                    if let Ok(tls_stream) = acceptor.accept(stream).await {
                        let _ = http.serve_connection(TokioIo::new(tls_stream), service).await;
                    }
                });
            }
        })
        .abort_handle();

        Ok(Self {
            address: addr.to_string(),
            worker_id: fingerprint,
            cert_pin,
            vaults_dir,
            keybag_tag,
            task,
        })
    }

    /// The `ETag` it gives keybags from now on: `Some(None)` for none, as an Engine too old to compare them.
    pub fn give_keybag_tag(&self, tag: Option<Option<&'static str>>) {
        *self.keybag_tag.lock().expect("keybag tag") = tag;
    }

    pub fn address(&self) -> &str {
        &self.address
    }

    pub fn worker_id(&self) -> &str {
        &self.worker_id
    }

    pub fn cert_pin(&self) -> [u8; 32] {
        self.cert_pin
    }

    pub fn vaults_dir(&self) -> &Path {
        &self.vaults_dir
    }
}

impl Drop for VaultPeerServer {
    fn drop(&mut self) {
        self.task.abort();
    }
}

pub(crate) fn keep_warm(runs: &Runs, actor: &str, items: &[v1::WarmItem]) -> io::Result<()> {
    let kept = |item: &v1::WarmItem| {
        let member = crate::gpu_service::KeptMember {
            installation: String::new(),
            level: serde_json::to_value(item.level)?.as_str().unwrap_or_default().to_owned(),
            preparation: String::new(),
            item: base64::Engine::encode(&base64::engine::general_purpose::STANDARD, serde_json::to_vec(item)?),
        };
        Ok(serde_json::to_string(&member)?)
    };
    let members = items.iter().map(kept).collect::<io::Result<Vec<_>>>()?;
    runs.service.engine.with_journal(|journal| journal.replace_warm_set(actor, &members))
}

/// Real pinned-TLS Engine HTTP server with encrypted-at-rest sealed worker vaults enabled
/// (`EncryptObjects::Ephemeral`), used by Calcifer integration tests to exercise the full
/// `Cozy-Project-Scope` + `423 project_locked` auto-unlock + `POST /v1/vault-scopes/{scope}/lock`
/// round-trip over real pinned TLS.
pub struct SealedVaultWorkerServer {
    address: String,
    cert_pin: [u8; 32],
    spki_id: [u8; 32],
    engine_dir: PathBuf,
    runs: Arc<Runs>,
    task: tokio::task::AbortHandle,
}

impl SealedVaultWorkerServer {
    /// Starts an isolated pinned-TLS HTTP/2 + HTTP/1.1 Engine server rooted at `dir` accepting
    /// machine capabilities signed by any FIPS 204 ML-DSA-65 verifying key in `client_keys`.
    pub async fn start(
        dir: &Path,
        client_keys: Vec<::api::machine::capability::MlDsa65VerifyingKey>,
    ) -> io::Result<Self> {
        Self::start_with(dir, client_keys, ::api::config::EncryptObjects::Ephemeral, None).await
    }

    /// The same as a rental that is told who it is (`cozy machine serve --identity`): it's `seed`'s machine, and admits `client_keys`.
    pub async fn start_hosted(dir: &Path, seed: [u8; 32], client_keys: Vec<::api::machine::capability::MlDsa65VerifyingKey>) -> io::Result<Self> {
        let own = crate::machine::own::Own::new(seed);
        Self::start_with(dir, client_keys, ::api::config::EncryptObjects::Ephemeral, Some(own)).await
    }

    /// The machine that [`Self::start_hosted`] starts, as it answers before its service is there. It answers until the task is aborted.
    pub fn booting(dir: &Path, seed: [u8; 32]) -> io::Result<(String, tokio::task::AbortHandle)> {
        let layout = crate::machine::grant::Layout::new(&dir.join("root"), None);
        let lifetime = crate::machine::identity::open_as(&layout, Some(&crate::machine::own::Own::new(seed)))?;
        let readiness = crate::machine::receipt::Readiness::open(None, true, false)?;
        let leaf = crate::api::Leaf::machine(None, true, crate::api::auth::Keys::fixed(vec![]), lifetime, readiness)?;
        let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
        listener.set_nonblocking(true)?;
        let address = listener.local_addr()?.to_string();
        Ok((address, tokio::spawn(crate::api::booting(listener, &leaf, crate::api::Boot::new(), true)?).abort_handle()))
    }

    /// The same without a sealed vault, as a computer that was joined.
    pub async fn start_joined(
        dir: &Path,
        client_keys: Vec<::api::machine::capability::MlDsa65VerifyingKey>,
    ) -> io::Result<Self> {
        Self::start_with(dir, client_keys, ::api::config::EncryptObjects::Off, None).await
    }

    async fn start_with(
        dir: &Path,
        client_keys: Vec<::api::machine::capability::MlDsa65VerifyingKey>,
        encrypt_objects: ::api::config::EncryptObjects,
        own: Option<crate::machine::own::Own>,
    ) -> io::Result<Self> {
        use hyper_util::{
            rt::{TokioExecutor, TokioIo},
            server::conn::auto,
            service::TowerToHyperService,
        };
        use tokio_rustls::TlsAcceptor;

        let root = dir.join("root");
        let layout = crate::machine::grant::Layout::new(&root, None);
        let lifetime = crate::machine::identity::open_as(&layout, own.as_ref())?;
        let cert_pin: [u8; 32] = Sha256::digest(&lifetime.cert_der).into();
        let spki_id = project_vault::wrap::x509_spki_sha256(&lifetime.cert_der)
            .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err.to_string()))?;
        let tls_config = crate::api::tls(&lifetime.key_pem, &lifetime.cert_der)?;
        let acceptor = TlsAcceptor::from(Arc::new(tls_config));

        let engine_dir = layout.engine();
        let generations = engine_dir.join("generations");
        let store_dir = dir.join("store");
        let logs = dir.join("logs");
        let store_logs = store_dir.join("logs");
        std::fs::create_dir_all(&engine_dir)?;
        std::fs::create_dir_all(&generations)?;
        std::fs::create_dir_all(&logs)?;
        std::fs::create_dir_all(&store_logs)?;

        let store = crate::storage::open(&store_dir)?;
        let origin = crate::origin::Machine::new(store.clone(), None)?;
        let service = crate::service::Service::open_with_options(
            &engine_dir,
            &generations,
            1,
            store,
            false,
            encrypt_objects,
            false,
            crate::sealed_vault::no_swap,
            false,
        )
        .map_err(|e| io::Error::other(e.to_string()))?;
        if let (Some(_), Some(vault)) = (&own, service.engine.sealed_vault()) {
            vault.keep();
        }
        let objects = Arc::new(crate::objects::Objects::new(service.engine.clone()));
        let paths = crate::machine::update::Paths::new(&engine_dir, &root);
        let publisher = crate::published::Publisher::new(origin.clone());
        let lifecycle =
            crate::machine::lifecycle::Lifecycle::open(dir.join("idle.json"), false, true, 900_000, false)?;
        let updates = crate::machine::update::Updates::open(
            paths.clone(),
            service.engine.clone(),
            Some(lifecycle.clone()),
            Some(origin),
        )?;

        let verifying = client_keys;
        let fingerprint = ::api::ids::Digest::from_bytes(cert_pin).to_string();
        let authority = crate::api::auth::Authority {
            worker_id: fingerprint.clone(),
            fingerprint,
            rental: false,
            boot_id: lifetime.boot_id,
            keys: crate::api::auth::Keys::fixed(verifying),
        };
        let identity = Arc::new(MachineIdentity {
            authority,
            cert_pem: lifetime.cert_pem,
            key_pem: lifetime.key_pem,
            cert_der: lifetime.cert_der,
            readiness: crate::machine::receipt::Readiness::open(None, false, false)?,
            started_at_ms: 1,
            lifecycle,
            hubs: Vec::new(),
            updates,
            webrtc: None,
            player: crate::machine::player::Reach::default(),
            webrtc_bound: None,
            webrtc_cert: std::sync::OnceLock::new(),
            store: store_dir,
            store_logs,
            logs,
            gpus: Vec::new(),
            gpu_problems: Vec::new(),
            gpu_memory_limit: None,
            gpu_samples: None,
            mode: "shared",
            stuck: crate::machine::stuck::Before::watch(Vec::new(), paths, false),
            broken: None,
            reach_addresses: Arc::default(),
            home: Home::under(dir),
            pairing: Arc::new(crate::machine::pair::PairingStore::new()),
            vault_store: None,
            remote_pair_listener: None,
        });
        let runs = Arc::new(Runs {
            service,
            objects,
            publisher,
            own_hub: None,
            contexts: Default::default(),
            projection: Default::default(),
            wasm_memo: Default::default(),
            need_fetches: Default::default(),
        });
        let router = crate::api::http::router(identity, runs.clone());

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let service = TowerToHyperService::new(router);
        let http = Arc::new(auto::Builder::new(TokioExecutor::new()));
        let task = tokio::spawn(async move {
            loop {
                let (stream, _) = match listener.accept().await {
                    Ok(accepted) => accepted,
                    Err(_) => break,
                };
                let _ = stream.set_nodelay(true);
                let acceptor = acceptor.clone();
                let http = http.clone();
                let service = service.clone();
                tokio::spawn(async move {
                    if let Ok(tls_stream) = acceptor.accept(stream).await {
                        let _ = http.serve_connection(TokioIo::new(tls_stream), service).await;
                    }
                });
            }
        })
        .abort_handle();

        Ok(Self {
            address: addr.to_string(),
            cert_pin,
            spki_id,
            engine_dir,
            runs,
            task,
        })
    }

    /// `items` are the warm set of `key` in the open `scope`, as a warm run there leaves them.
    pub fn keep_warm(&self, scope: &str, key: &::api::machine::capability::MlDsa65VerifyingKey, items: &[v1::WarmItem]) -> io::Result<()> {
        let actor = actor_id(VerifiedActor { public_key: key.actor_bytes(), owner: true, owns_machine: true });
        crate::sealed_vault::within_scope(scope.to_owned(), || keep_warm(&self.runs, &actor, items))
    }

    /// Run `id` of `key` waits in the open `scope` from now on.
    pub fn begin(&self, scope: &str, key: &::api::machine::capability::MlDsa65VerifyingKey, id: &str) -> io::Result<()> {
        let actor = actor_id(VerifiedActor { public_key: key.actor_bytes(), owner: true, owns_machine: true });
        let run = crate::journal::Accepting { id, digest: id, invocation: Default::default(), objects: &[], spec: b"{}" };
        crate::sealed_vault::within_scope(scope.to_owned(), || self.runs.service.engine.accept_runs(&actor, vec![run], false)?.remove(0).map(drop))
    }

    /// The projects that are open here.
    pub fn open_scopes(&self) -> Vec<String> {
        self.runs.service.engine.sealed_vault().map(|vault| vault.unlocked_scopes()).unwrap_or_default()
    }

    /// Where `scope`'s runs keep their files, which is there while it's open.
    pub fn run_root(&self, scope: &str) -> io::Result<std::path::PathBuf> {
        self.runs.service.engine.sealed_vault().ok_or_else(|| io::Error::other("no vault"))?.run_root(scope)
    }

    /// [`Self::over`] in the open `scope`.
    pub fn over_in(&self, scope: &str, key: &::api::machine::capability::MlDsa65VerifyingKey, id: &str, file: Option<(&str, &[u8])>) -> io::Result<()> {
        crate::sealed_vault::within_scope(scope.to_owned(), || self.over(key, id, file))
    }

    /// Run `id` of `key`, in no project's scope, is over here. It made `file`, given by its output's name.
    pub fn over(&self, key: &::api::machine::capability::MlDsa65VerifyingKey, id: &str, file: Option<(&str, &[u8])>) -> io::Result<()> {
        let actor = actor_id(VerifiedActor { public_key: key.actor_bytes(), owner: true, owns_machine: true });
        let engine = &self.runs.service.engine;
        let digest = format!("sha256:{}", tensorfs::sha256::hex_digest(id.as_bytes()));
        let run = crate::journal::Accepting { id, digest: &digest, invocation: Default::default(), objects: &[], spec: b"{}" };
        let run = engine.accept_runs(&actor, vec![run], false)?.remove(0)?.0.id;
        if !engine.with_journal(|j| j.claim(&run, 0))? {
            return Err(io::Error::other("the run wasn't there to begin"));
        }
        if let Some((output, bytes)) = file {
            let source = crate::products::retain(engine, &actor, &run, &format!("owner:{id}:{output}:0"), &mut &*bytes, &tensorfs::format::ObjectRef::of(bytes))?;
            let content = crate::stored::Ref { digest: tensorfs::sha256::digest(bytes).to_vec(), length: bytes.len() as u64 };
            let product = crate::stored::RunProduct {
                output: output.into(),
                checkpoint: None,
                op: crate::stored::RunProductOp::Set as i32,
                index: 0,
                content: Some(content),
                media_type: "application/octet-stream".into(),
                label: String::new(),
                source: Some(source),
                parts: Vec::new(),
            };
            engine.append_product(&run, |_| Ok(Some(crate::products::encode(&product))))?;
        }
        let result = crate::journal::ResultRecord { value: serde_json::json!({}), artifacts: Vec::new(), asset_bindings: Vec::new(), adjustments: Vec::new() };
        engine.finish(&run, crate::journal::Outcome::Completed(result))?;
        engine.end_observation(&run);
        Ok(())
    }

    /// Whether a run goes or waits in `scope`.
    pub fn goes(&self, scope: &str) -> bool {
        crate::sealed_vault::within_scope(scope.to_owned(), || self.runs.service.engine.jobs(i64::MAX)).is_ok_and(|(going, _)| going)
    }

    pub fn address(&self) -> &str {
        &self.address
    }

    pub fn cert_pin(&self) -> [u8; 32] {
        self.cert_pin
    }

    pub fn spki_id(&self) -> [u8; 32] {
        self.spki_id
    }

    pub fn engine_dir(&self) -> &Path {
        &self.engine_dir
    }
}

impl Drop for SealedVaultWorkerServer {
    fn drop(&mut self) {
        self.task.abort();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        api::auth::{Authority, Keys},
        machine::{lifecycle::Lifecycle, player::Reach, receipt::Readiness, stuck::Before, update},
        origin::Machine as OriginMachine,
        published::Publisher,
        service::Service,
    };
    use ::api::machine::capability::MlDsa65Keypair;
    use base64::Engine as _;
    use platform::lock::Kind as LockKind;

    fn test_machine(dir: &Path) -> InProcessMachine {
        let root = dir.join("root");
        let engine = root.join("var/lib/cozy/engine");
        let generations = engine.join("generations");
        let store_dir = dir.join("store");
        let logs = dir.join("logs");
        std::fs::create_dir_all(&engine).unwrap();
        std::fs::create_dir_all(&generations).unwrap();
        std::fs::create_dir_all(&logs).unwrap();

        let store = crate::storage::open(&store_dir).unwrap();
        let origin = OriginMachine::new(store.clone(), None).unwrap();
        let service = Service::open(&engine, &generations, 1, store.clone()).unwrap();
        let objects = Arc::new(crate::objects::Objects::new(service.engine.clone()));

        let paths = update::Paths::new(&engine, &root);
        let publisher = Publisher::new(origin.clone());
        let lifecycle = Lifecycle::open(dir.join("idle.json"), false, true, 900_000, false).unwrap();
        let updates = update::Updates::open(
            paths.clone(),
            service.engine.clone(),
            Some(lifecycle.clone()),
            Some(origin),
        )
        .unwrap();

        let key = MlDsa65Keypair::from_seed(&[7_u8; 32]).unwrap();
        let verifying = key.verifying_key();
        let authority = Authority {
            worker_id: "local-test-worker".into(),
            fingerprint: "local-test-worker".into(),
            rental: false,
            boot_id: "boot-test-1".into(),
            keys: Keys::fixed(vec![verifying.clone()]),
        };
        let identity = Arc::new(MachineIdentity {
            authority,
            cert_pem: String::new(),
            key_pem: String::new(),
            cert_der: Vec::new(),
            readiness: Readiness::open(None, false, false).unwrap(),
            started_at_ms: 1,
            lifecycle,
            hubs: Vec::new(),
            updates,
            webrtc: None,
            player: Reach::default(),
            webrtc_bound: None,
            webrtc_cert: std::sync::OnceLock::new(),
            store: store_dir.clone(),
            store_logs: store_dir.join("logs"),
            logs,
            gpus: Vec::new(),
            gpu_problems: Vec::new(),
            gpu_memory_limit: None,
            gpu_samples: None,
            mode: "shared",
            stuck: Before::watch(Vec::new(), paths, false),
            broken: None,
            reach_addresses: Arc::default(),
            home: Home::under(dir),
            pairing: Arc::new(crate::machine::pair::PairingStore::new()),
            vault_store: None,
            remote_pair_listener: None,
        });
        let runs = Arc::new(Runs {
            service,
            objects,
            publisher,
            own_hub: None,
            contexts: Default::default(),
            projection: Default::default(),
            wasm_memo: Default::default(),
            need_fetches: Default::default(),
        });
        InProcessMachine::new(identity, runs, verifying.actor_bytes())
    }

    #[tokio::test]
    async fn status_objects_runs_cancel_and_errors() {
        let dir = tempfile::tempdir().unwrap();
        let machine = test_machine(dir.path());
        assert_eq!(machine.identity(), "in-process://local-test-worker");

        // Status frame directly without TLS/HTTP.
        let frame = machine.status().await.unwrap();
        assert_eq!(frame.node.worker_id, "local-test-worker");
        assert_eq!(frame.boot_id, "boot-test-1");
        assert!(!frame.node.has_capability(api::machine::node_cap::VAULT_SYNC));

        // Keepalive renews idle clock and returns a frame.
        let kept = machine.keepalive().await.unwrap();
        assert_eq!(kept.node.worker_id, "local-test-worker");

        let sha256 = |bytes: &[u8]| -> String {
            let hex: String = Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect();
            format!("sha256:{hex}")
        };

        // Background object upload does NOT bump lifecycle.transferred().
        let bg_small = dir.path().join("bg-small.bin");
        let bg_small_bytes = b"speculative carry_ahead object";
        std::fs::write(&bg_small, bg_small_bytes).unwrap();
        let bg_small_digest = sha256(bg_small_bytes);
        let before_transferred = machine.target.upgrade().unwrap().identity.lifecycle.transferred_ms();
        let bg_landed = machine
            .put_objects_with_background(
                vec![(bg_small_digest, bg_small_bytes.len() as u64, bg_small)],
                true,
            )
            .await
            .unwrap();
        assert_eq!(bg_landed.len(), 1);
        assert_eq!(
            machine.target.upgrade().unwrap().identity.lifecycle.transferred_ms(),
            before_transferred,
            "background put_objects must not advance lifecycle.transferred()"
        );

        let bg_large = dir.path().join("bg-large.bin");
        let bg_large_bytes = vec![0xCD_u8; 64_000];
        std::fs::write(&bg_large, &bg_large_bytes).unwrap();
        let bg_large_digest = sha256(&bg_large_bytes);
        machine
            .write_object_with_background(
                &bg_large_digest,
                bg_large_bytes.len() as u64,
                &bg_large,
                true,
                &mut |_, _| {},
            )
            .await
            .unwrap();
        assert_eq!(
            machine.target.upgrade().unwrap().identity.lifecycle.transferred_ms(),
            before_transferred,
            "background write_object must not advance lifecycle.transferred()"
        );

        // Object upload via put_objects and held_many.
        let small = dir.path().join("small.bin");
        let small_bytes = b"hello in-process engine";
        std::fs::write(&small, small_bytes).unwrap();
        let small_digest = sha256(small_bytes);
        let landed = machine
            .put_objects(vec![(small_digest.clone(), small_bytes.len() as u64, small)])
            .await
            .unwrap();
        assert_eq!(landed.len(), 1);
        assert_eq!(v1::held_bytes(&landed[0].ranges), small_bytes.len() as u64);
        assert!(
            machine.target.upgrade().unwrap().identity.lifecycle.transferred_ms() > before_transferred,
            "non-background put_objects must advance lifecycle.transferred()"
        );

        let queried = machine.held_many(&[small_digest.clone()]).await.unwrap();
        assert_eq!(queried.len(), 1);
        assert_eq!(v1::held_bytes(&queried[0].ranges), small_bytes.len() as u64);

        // Object upload via streaming write_object with progress callbacks.
        let large = dir.path().join("large.bin");
        let large_bytes = vec![0xAB_u8; 200_000];
        std::fs::write(&large, &large_bytes).unwrap();
        let large_digest = sha256(&large_bytes);
        let mut last_done = 0_u64;
        machine
            .write_object(&large_digest, large_bytes.len() as u64, &large, &mut |done, _| {
                assert!(done >= last_done);
                last_done = done;
            })
            .await
            .unwrap();
        assert_eq!(last_done, large_bytes.len() as u64);

        // Empty runs list, cancel tombstone, and preview None.
        let listed = machine.runs(0, 10).await.unwrap();
        assert!(listed.runs.is_empty());

        let canceled = machine.cancel("run-never-submitted").await.unwrap();
        assert_eq!(canceled.state, "canceled");

        let preview = machine.preview("run-never-submitted").await.unwrap();
        assert!(preview.is_none());

        // Missing log maps to 404 log_not_found.
        let err = machine.read_log("no-such-log", 10, None).await.unwrap_err();
        assert_eq!(err.status, 404);
        assert_eq!(err.error.code, "log_not_found");

        // Unscoped probe_private refuses fail-closed with 403 private_storage_scope.
        let err = machine.probe_private().await.unwrap_err();
        assert_eq!(err.status, 403);
        assert_eq!(err.error.code, "private_storage_scope");

        // Oversized object in put_objects refuses before reading with 400 object_too_large.
        let err = machine
            .put_objects(vec![(
                small_digest,
                BATCHED_EACH + 1,
                dir.path().join("does-not-exist.bin"),
            )])
            .await
            .unwrap_err();
        assert_eq!(err.status, 400);
        assert_eq!(err.error.code, "object_too_large");
    }

    #[tokio::test]
    async fn boot_local_serves_without_http_and_reboots_cleanly_after_shutdown() {
        let dir = tempfile::tempdir().unwrap();
        let home = Home::under(dir.path());
        home.open().unwrap();
        let root = dir.path().join("machine-root");
        let store_dir = dir.path().join("tensorfs-store");
        let mut config = ::api::config::Config::default();
        config.machine.root = Some(root.clone());
        config.machine.store = Some(store_dir.clone());
        config.machine.visible_devices = Some(String::new());
        let key = MlDsa65Keypair::from_seed(&[11_u8; 32]).unwrap();
        let actor_public_key = key.verifying_key().actor_bytes();

        let host = InProcessMachine::boot_local(LocalBootOptions {
            home: home.clone(),
            config: config.clone(),
            actor_public_key,
            enable_webrtc: false,
            enable_remote_listener: true,
            on_restart: None,
            on_idle_stop: None,
        })
        .await
        .unwrap();

        let expected_id = ::api::ids::Digest::from_bytes(host.cert_pin()).to_string();
        assert_eq!(host.worker_id(), expected_id);
        assert_ne!(host.worker_id(), "local");
        assert!(host.reach().is_none());
        assert!(
            !root.join("var/lib/cozy/engine/api-ready.json").exists(),
            "in-process local boot must not start a loopback HTTP server or write api-ready.json"
        );

        let machine = host.machine();
        let frame = machine.status().await.unwrap();
        assert_eq!(frame.node.worker_id, expected_id);
        assert_eq!(frame.node.phase, v1::NodePhase::Ready);
        assert!(frame.webrtc.is_none());

        let listed = machine.runs(0, 10).await.unwrap();
        assert!(listed.runs.is_empty());

        let payload = b"boot_local in-process object";
        let file = dir.path().join("payload.bin");
        std::fs::write(&file, payload).unwrap();
        let hex: String = Sha256::digest(payload).iter().map(|b| format!("{b:02x}")).collect();
        let digest = format!("sha256:{hex}");
        let landed = machine
            .put_objects(vec![(digest.clone(), payload.len() as u64, file)])
            .await
            .unwrap();
        assert_eq!(v1::held_bytes(&landed[0].ranges), payload.len() as u64);

        let canceled = machine.cancel("boot-local-cancel-test").await.unwrap();
        assert_eq!(canceled.state, "canceled");

        let first_boot_id = host.boot_id().to_owned();
        let first_pin = host.cert_pin();

        // Clean shutdown releases locks so a second boot on the same root immediately succeeds
        // with persisted identity.
        host.shutdown();
        assert!(host.is_stopped());

        let rebooted = InProcessMachine::boot_local(LocalBootOptions {
            home,
            config,
            actor_public_key,
            enable_webrtc: false,
            enable_remote_listener: true,
            on_restart: None,
            on_idle_stop: None,
        })
        .await
        .unwrap();
        assert_eq!(rebooted.boot_id(), first_boot_id);
        assert_eq!(rebooted.cert_pin(), first_pin);
        let frame2 = rebooted.machine().status().await.unwrap();
        assert_eq!(frame2.node.phase, v1::NodePhase::Ready);
        rebooted.shutdown();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn shutdown_waits_for_store_writer_clones_before_releasing_locks() {
        let dir = tempfile::tempdir().unwrap();
        let home = Home::under(dir.path());
        home.open().unwrap();
        let root = dir.path().join("machine-root");
        let mut config = ::api::config::Config::default();
        config.machine.root = Some(root.clone());
        config.machine.store = Some(dir.path().join("tensorfs-store"));
        config.machine.visible_devices = Some(String::new());
        let actor_public_key = MlDsa65Keypair::from_seed(&[12_u8; 32])
            .unwrap()
            .verifying_key()
            .actor_bytes();
        let opts = |home, config| LocalBootOptions {
            home,
            config,
            actor_public_key,
            enable_webrtc: false,
            enable_remote_listener: false,
            on_restart: None,
            on_idle_stop: None,
        };

        let host = InProcessMachine::boot_local(opts(home.clone(), config.clone()))
            .await
            .unwrap();
        let held_writer = host.store_writer().expect("in-process host exposes store_writer");
        let agent_lock = root.join("var/lib/cozy/machine/agent.lock");
        let agent_lock_bg = agent_lock.clone();
        let released = Arc::new(AtomicBool::new(false));
        let released_bg = Arc::clone(&released);
        let (start_tx, start_rx) = std::sync::mpsc::channel::<()>();
        let holder = std::thread::spawn(move || {
            start_rx.recv().unwrap();
            std::thread::sleep(Duration::from_millis(40));
            assert!(
                LockFile::new(&agent_lock_bg).try_lock(LockKind::Exclusive).unwrap().is_none(),
                "agent.lock must stay held while a cloned store_writer is still alive during shutdown"
            );
            released_bg.store(true, Ordering::Release);
            drop(held_writer);
        });

        start_tx.send(()).unwrap();
        host.shutdown();
        holder.join().unwrap();
        assert!(
            released.load(Ordering::Acquire),
            "shutdown() must wait for cloned store_writer references to drain before returning"
        );
        assert!(
            LockFile::new(&agent_lock).try_lock(LockKind::Exclusive).unwrap().is_some(),
            "agent.lock must be released once shutdown() returns"
        );

        let rebooted = InProcessMachine::boot_local(opts(home, config)).await.unwrap();
        assert_eq!(rebooted.boot_id(), host.boot_id());
        rebooted.shutdown();
    }

    fn local_options(dir: &Path, seed: u8) -> LocalBootOptions {
        let home = Home::under(dir);
        home.open().unwrap();
        let mut config = ::api::config::Config::default();
        config.machine.root = Some(dir.join("machine-root"));
        config.machine.store = Some(dir.join("tensorfs-store"));
        config.machine.visible_devices = Some(String::new());
        // Nobody is there to say how much of this computer models may take.
        config.machine.models_budget = Some(500_000_000_000);
        LocalBootOptions {
            home,
            config,
            actor_public_key: MlDsa65Keypair::from_seed(&[seed; 32]).unwrap().verifying_key().actor_bytes(),
            enable_webrtc: false,
            enable_remote_listener: false,
            on_restart: None,
            on_idle_stop: None,
        }
    }

    /// The holder takes longer than a stop would guess, as a big file's closing hash does.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_stop_waits_for_a_slow_holder_of_the_store_and_the_next_start_works() {
        let dir = tempfile::tempdir().unwrap();
        let options = || local_options(dir.path(), 15);
        let store = dir.path().join("tensorfs-store");
        let locks = ["machine/agent.lock", "engine/owner.lock"].map(|lock| dir.path().join("machine-root/var/lib/cozy").join(lock));
        let free = move || locks.iter().all(|lock| LockFile::new(lock).try_lock(LockKind::Exclusive).unwrap().is_some());

        let host = InProcessMachine::boot_local(options()).await.unwrap();
        let held = tensorfs::store::Store::shared(store.join(".")).unwrap();
        let release = held.owner_release();
        let holder = std::thread::spawn({
            let (free, lock) = (free.clone(), store.join(tensorfs::store::OWNER_LOCK));
            move || {
                std::thread::sleep(Duration::from_secs(8));
                assert!(!free(), "the stop let the machine go while its store was held");
                #[cfg(target_os = "linux")]
                assert!(
                    !std::process::Command::new("flock").arg("-n").arg(&lock).arg("true").status().unwrap().success(),
                    "another process may not take a store held here"
                );
                drop((held, lock));
            }
        });
        tokio::task::spawn_blocking(move || host.shutdown()).await.unwrap();
        let next = InProcessMachine::boot_local(options()).await;
        holder.join().unwrap();
        next.expect("the next start").shutdown();
        assert!(release.is_released());
        assert!(free());

        // A start that finds the store held is refused, and lets go of the machine.
        let held = tensorfs::store::Store::shared(&store).unwrap();
        let busy = InProcessMachine::boot_local(options()).await.err().expect("the store is held");
        assert!(busy.to_string().contains("STORE_BUSY"), "{busy}");
        assert!(free());
        drop(held);
        InProcessMachine::boot_local(options()).await.unwrap().shutdown();
    }

    /// A plain project in `dir`, its token, and another program that has its records open.
    fn project(dir: &Path) -> (v1::LocalPrivateStorage, String, impl Fn() -> rusqlite::Connection) {
        let view = dir.join("project");
        std::fs::create_dir(&view).unwrap();
        let view_root = platform::durable::canonical(&view).unwrap();
        let records = view_root.join(".vault-machine/objects.sqlite3");
        let project = v1::LocalPrivateStorage { project_id: crate::uuid::simple().to_string(), generation: 1, view_root, ordinary: true };
        let token = "a".repeat(64);
        let marker = v1::LocalPrivateMarker { format_version: 1, storage: project.clone(), token: token.clone() };
        std::fs::write(view.join(v1::LOCAL_PRIVATE_MARKER), serde_json::to_vec(&marker).unwrap()).unwrap();
        (project, token, move || {
            let other = rusqlite::Connection::open(&records).unwrap();
            other.busy_timeout(Duration::ZERO).unwrap();
            other
        })
    }

    /// Two runs of one project accepted together keep its records from other programs once, not twice: they're let go of again as both are over.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn runs_accepted_together_let_go_of_their_projects_records() {
        let dir = tempfile::tempdir().unwrap();
        let (project, token, other) = project(dir.path());
        let host = InProcessMachine::boot_local(local_options(dir.path(), 21)).await.unwrap();
        let machine = host.machine().with_private(project, token);
        // Its Hub can't be reached, so each waits until it's canceled.
        let run = |id: &str| v1::RunRequest { id: id.into(), spec: v1::RunSpec {
            kind: v1::RunKind::Call,
            source: Some(v1::Source::Release(v1::Release { package: "author/package".into(), ..Default::default() })),
            entrypoint: "run".into(),
            hub: Some(v1::HubAccess { origin: "https://hub.invalid".into(), ..Default::default() }),
            ..Default::default()
        } };
        for ids in [["one", "two"], ["three", "four"]] {
            let sent = machine.submit_batch(v1::RunBatch { runs: ids.map(run).to_vec(), ..Default::default() });
            let sent = tokio::time::timeout(Duration::from_secs(30), sent).await.expect("they're accepted").unwrap().0;
            assert!(sent.iter().all(Result::is_ok), "{sent:?}");
            let other = other();
            assert!(other.execute_batch("BEGIN IMMEDIATE").is_err(), "another program writes between a run and its records");
            for id in ids {
                machine.cancel(id).await.unwrap();
            }
            let until = std::time::Instant::now() + Duration::from_secs(30);
            while other.execute_batch("BEGIN IMMEDIATE").is_err() {
                assert!(std::time::Instant::now() < until, "the project's records are still held");
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        }
        stop(host);
    }

    /// On a thread of its own: a stop that never ends fails its test instead of hanging it. A call to a Hub gives up after 30 s.
    fn stop(host: Arc<InProcessHost>) {
        let (stopped, stop) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            host.shutdown();
            let _ = stopped.send(());
        });
        stop.recv_timeout(Duration::from_secs(20)).expect("the stop still waits");
    }

    /// The machine's list keeps an ended download until Status has shown it, and here nobody reads Status.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_download_that_ends_unseen_does_not_hold_up_the_stop() {
        struct Nowhere;
        impl tensorfs::fetch::Origin for Nowhere {
            fn locate<'a>(&'a self, _: &'a [tensorfs::format::ObjectRef]) -> tensorfs::fetch::Boxed<'a, tensorfs::err::Result<Vec<tensorfs::fetch::Location>>> {
                Box::pin(std::future::pending())
            }
        }
        let dir = tempfile::tempdir().unwrap();
        let host = InProcessMachine::boot_local(local_options(dir.path(), 17)).await.unwrap();
        let machine = host.live().unwrap().runs.publisher.machine().clone();
        let download = crate::activity::wait(crate::activity::Kind::Download, "author/unseen", "unseen");
        let remote = crate::origin::Remote { origin: Arc::new(Nowhere), trust: None };
        download.objects(&machine, &remote, &[tensorfs::format::ObjectRef::of(b"never here")]);
        std::thread::spawn(move || {
            while machine.ended().sleep(Duration::from_secs(1)) {}
            drop(download);
        });
        stop(host);
        InProcessMachine::boot_local(local_options(dir.path(), 17)).await.expect("the next start").shutdown();
    }

    /// In a process of its own: its lines go where a machine's do, whichever thread says them.
    #[test]
    fn the_log_says_a_run_by_the_machines_own_number() {
        let ran = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "in_process::tests::runs_to_look_for", "--ignored", "--nocapture"])
            .output()
            .unwrap();
        let said = [ran.stdout, ran.stderr].map(|said| String::from_utf8_lossy(&said).into_owned()).concat();
        assert!(ran.status.success() && said.contains("1 passed"), "{said}");
    }

    /// A list that names an item it named before means that one. After a restart each item is taken anew: prepared once and not refused.
    /// No item is work here, nor in any file of the journal.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_list_sent_again_is_prepared_once_after_a_restart_too() {
        let dir = tempfile::tempdir().unwrap();
        let item = |key: &str, connected| v1::Predicted {
            key: key.into(),
            connected,
            // Its Hub can't be reached, so it's being prepared until it's dropped.
            spec: v1::RunSpec {
                kind: v1::RunKind::Call,
                source: Some(v1::Source::Release(v1::Release { package: "author/package".into(), ..Default::default() })),
                entrypoint: "run".into(),
                payload: Some(v1::Json::parse(serde_json::json!({ "prompt": "a field" }).to_string()).unwrap()),
                hub: Some(v1::HubAccess { origin: "https://hub.invalid".into(), ..Default::default() }),
                ..Default::default()
            },
            ..Default::default()
        };
        let (upcoming, prepare) = (vec![item("job", true), item("other-job", false)], vec![item("guess", true), item("other-guess", false)]);
        for _ in 0..2 {
            let host = InProcessMachine::boot_local(local_options(dir.path(), 19)).await.unwrap();
            let (machine, runs) = (host.machine(), host.live().unwrap().runs.clone());
            let mut before = std::collections::BTreeMap::new();
            for _ in 0..2 {
                machine.upcoming(v1::Upcoming { jobs: upcoming.clone() }).await.unwrap();
                machine.prepare(v1::Prepare { items: prepare.clone() }).await.unwrap();
                let until = std::time::Instant::now() + Duration::from_secs(20);
                let now = loop {
                    let ahead = machine.status().await.unwrap().ahead;
                    let going = |run: &v1::RunState| run.number > 0 && matches!(run.state.as_str(), "queued" | "preparing") && run.reason.is_none();
                    if ahead.len() == 4 && ahead.iter().all(going) {
                        break ahead.into_iter().map(|run| (run.id, run.number)).collect::<std::collections::BTreeMap<_, _>>();
                    }
                    assert!(std::time::Instant::now() < until, "{ahead:?}");
                    tokio::time::sleep(Duration::from_millis(20)).await;
                };
                assert!(before.is_empty() || before == now, "{before:?} {now:?}");
                before = now;
            }
            assert_eq!(crate::ahead::going(&runs, machine.actor).len(), 4);
            assert_eq!(runs.service.engine.jobs(0).unwrap(), (false, 0));
            let unsaid = || ["author/package", crate::ahead::UPCOMING, crate::ahead::PREPARE].iter().all(|name| !crate::journal::holds(dir.path(), name));
            assert!(unsaid());
            drop(runs);
            stop(host);
            assert!(unsaid());
        }
    }

    #[ignore = "run by the_log_says_a_run_by_the_machines_own_number"]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn runs_to_look_for() {
        use tracing_subscriber::{filter::LevelFilter, layer::SubscriberExt as _, util::SubscriberInitExt as _, Layer as _};
        const MARK: &str = "qz7sunflower";
        const LENGTH: usize = 1_234_567;
        let dir = tempfile::tempdir().unwrap();
        let options = || local_options(dir.path(), 18);
        let logs = [dir.path().join("logs"), dir.path().join("tensorfs-store/logs"), dir.path().join("machine-root/var/lib/cozy/machine/logs")];
        let engine = crate::config::log_layer(&logs[0]).unwrap();
        // A rental prints the other crates' lines too.
        let printed = std::fs::File::create(logs[0].join("printed.log")).unwrap();
        let printed = tracing_subscriber::fmt::layer().with_ansi(false).with_writer(Mutex::new(printed)).with_filter(LevelFilter::INFO);
        tracing_subscriber::registry().with(engine).with(printed).init();
        let log = || -> String {
            let files = logs.iter().filter_map(|dir| std::fs::read_dir(dir).ok()).flatten();
            files.map(|file| String::from_utf8_lossy(&std::fs::read(file.unwrap().path()).unwrap()).into_owned()).collect()
        };
        let says = |what: &'static str, of: String| {
            let log = &log;
            async move {
                let until = std::time::Instant::now() + Duration::from_secs(60);
                while !log().lines().any(|line| line.contains(what) && line.ends_with(&of)) {
                    assert!(std::time::Instant::now() < until, "never said: {what} {of}\n{}", log());
                    tokio::time::sleep(Duration::from_millis(20)).await;
                }
            }
        };

        // Nothing answers there: a run says so, and asks again.
        let origin = format!("http://{}", std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap());
        // This one sends every read on to there.
        let moved = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let hub = format!("http://{}", moved.local_addr().unwrap());
        tensorfs::fetch::declare_local([&origin, &hub]).unwrap();
        let on = format!("HTTP/1.1 302 Found\r\nLocation: {origin}/{MARK}.safetensors\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
        std::thread::spawn(move || {
            for mut socket in moved.incoming().map(Result::unwrap) {
                let _ = socket.read(&mut [0; 4096]);
                let _ = std::io::Write::write_all(&mut socket, on.as_bytes());
            }
        });
        let picture = dir.path().join(format!("{MARK}.png"));
        std::fs::write(&picture, vec![7; LENGTH]).unwrap();
        let digest = format!("sha256:{}", tensorfs::sha256::hex_digest(&vec![7; LENGTH]));
        let call = |prompt: &str| v1::RunSpec {
            kind: v1::RunKind::Call,
            source: Some(v1::Source::Release(v1::Release { package: "author/package".into(), ..Default::default() })),
            entrypoint: "run".into(),
            payload: Some(v1::Json::parse(&serde_json::json!({"prompt": format!("{MARK} {prompt}"), "picture": format!("{MARK}.png")}).to_string()).unwrap()),
            inputs: vec![v1::InputFile { field: "picture".into(), digest: digest.clone(), length: LENGTH as u64, media_type: "image/png".into(), order: 0 }],
            hub: Some(v1::HubAccess { origin: origin.clone(), ..Default::default() }),
            ..Default::default()
        };
        let key = format!("{MARK}-item");
        // The log names a run's package only if the run is no project's; a list's item doesn't say whose it is.
        let lora = v1::Adapter { model: format!("{MARK}/lora"), ..Default::default() };
        let model = v1::ModelChoice { parameter: MARK.into(), model: format!("{MARK}/model"), adapters: vec![lora], ..Default::default() };
        let marked = |release| v1::RunSpec {
            source: Some(v1::Source::Release(v1::Release { package: format!("{MARK}/package"), ..release })),
            entrypoint: MARK.into(),
            payload: Some(v1::Json::parse(&serde_json::json!({"prompt": MARK, MARK: MARK}).to_string()).unwrap()),
            inputs: vec![],
            models: vec![model.clone()],
            ..call("")
        };
        let predicted = |spec| v1::RunSpec { predicted: Some(key.clone()), ..spec };
        let with_token = v1::RunSpec { providers: Some(v1::ProviderAccess { huggingface: MARK.into(), ..Default::default() }), ..call("a field") };

        let host = InProcessMachine::boot_local(options()).await.unwrap();
        let machine = host.machine();
        machine.put_objects(vec![(digest.clone(), LENGTH as u64, picture)]).await.unwrap();
        // One whose package its caller sends is planned, and warned of its call's rule, which asks for a field it hasn't. Nothing answers
        // for the other's.
        let wasm = b"\0asm\x0d\0\x01\0".to_vec();
        let sha = tensorfs::sha256::hex_digest(&wasm);
        let interface = serde_json::json!({"format": "cozy.package/1", "package": format!("{MARK}/package"), "release": "0.1.0", "module": {"sha256": sha, "length": wasm.len(), "world": "cozy:package@0.3.0"}, "functions": [{"name": MARK, "accelerator": false,
            "request": {"fields": [{"name": "prompt", "type": "str"}, {"name": MARK, "type": "str"}]}, "result": {"fields": []}, "models": [], "calls": [{"function": format!("{MARK}/package/{MARK}"), "needs": "request.nowhere == 1"}]}]});
        let module = ::api::hub::release::Module { sha256: sha, length: wasm.len() as u64 };
        let card = serde_json::to_vec(&::api::hub::release::Release::own(&interface, Some(&module))).unwrap();
        let mut objects = vec![];
        for bytes in [wasm, card] {
            let (digest, path) = (format!("sha256:{}", tensorfs::sha256::hex_digest(&bytes)), dir.path().join(format!("object-{}", objects.len())));
            std::fs::write(&path, &bytes).unwrap();
            objects.push((digest, bytes.len() as u64, path));
        }
        let sent = v1::Release { release: "0.1.0".into(), card: objects[1].0.clone(), ..Default::default() };
        machine.put_objects(objects).await.unwrap();
        let items = [(key.clone(), call("a field")), (format!("{MARK}-asks"), marked(Default::default())), (format!("{MARK}-sent"), marked(sent))];
        let items = items.map(|(key, spec)| v1::Predicted { key, spec, ..Default::default() });
        machine.prepare(v1::Prepare { items: items.to_vec() }).await.unwrap();
        says("its request (2 fields)", String::new()).await;
        // A project's run.
        let (project, token, _) = project(dir.path());
        let in_project = machine.with_private(project, token);
        let run = v1::RunRequest { id: format!("{MARK}-in-project"), spec: marked(Default::default()) };
        in_project.submit_batch(v1::RunBatch { runs: vec![run], ..Default::default() }).await.unwrap().0.remove(0).unwrap();
        // Its own project is told by name what it waits for.
        let mut told = in_project.events(&format!("{MARK}-in-project"), 0).await.unwrap();
        while !matches!(told.next().await.unwrap().unwrap().event, v1::Event::State(state) if state.waiting.contains("can't connect") && state.waiting.contains(MARK)) {}
        // A download sent on, an executor's read, and a plan whose model isn't here.
        let from = format!("{hub}/{MARK}");
        let download = tokio::spawn(async move { tensorfs::fetch::get_pinned(&from, 0, &mut |_, _| Ok(())).await });
        says("; attempt 2/", String::new()).await;
        download.abort();
        let claims = serde_json::json!({"iat": 1, "cnf": {"jkt": crate::hub::workload_key().thumbprint()}}).to_string();
        let claims = base64::Engine::encode(&base64::engine::general_purpose::URL_SAFE_NO_PAD, claims);
        let access = v1::HubAccess { origin: hub, capability: format!("_.{claims}._"), ..Default::default() };
        let capability = crate::hub::Capability::offer("actor", &access).unwrap().unwrap();
        let read = format!("{}/v1/models/{MARK}/{MARK}/resolve", crate::gateway::url().unwrap());
        let _ = crate::hub::rental_http(None).unwrap().get(read).bearer_auth(capability.secret()).send().await;
        says("through the gateway", String::new()).await;
        let wants = needs::Wants { needed: vec![format!("{MARK}.models.{MARK}")], ..Default::default() };
        crate::gpu_service::Plan::weightless("generation", "application", MARK, 0).needs(&wants);
        says("no checkpoint here", String::new()).await;
        says("can't connect", String::new()).await;
        let runs = [("same", predicted(call("a field"))), ("other", predicted(call("a forest"))), ("with-token", with_token)];
        let runs = runs.map(|(id, spec)| v1::RunRequest { id: format!("{MARK}-{id}"), spec }).to_vec();
        let sent = machine.submit_batch(v1::RunBatch { runs, ..Default::default() }).await.unwrap().0;
        let numbers: Vec<u64> = sent.into_iter().map(|run| run.unwrap().number).collect();
        for number in &numbers {
            says("can't connect", format!(" run={number}")).await;
        }
        machine.prepare(v1::Prepare::default()).await.unwrap();
        says("dropped", String::new()).await;
        stop(host);
        // What the machine's own records keep of what its runs' work said, read before the next start forgets the items.
        let records = rusqlite::Connection::open(dir.path().join("machine-root/var/lib/cozy/engine/execution/executions.sqlite3")).unwrap();
        let mut lines = records.prepare("SELECT CAST(record AS TEXT) FROM run_logs").unwrap();
        let kept: Vec<String> = lines.query_map([], |line| line.get(0)).unwrap().map(Result::unwrap).collect();
        drop(lines);
        drop(records);
        let next = InProcessMachine::boot_local(options()).await.unwrap();
        says("needs_access", format!(" run={}", numbers[2])).await;
        // A LoRA is asked for by its name; nothing answers, and a moment later that isn't tried again.
        let runs = next.live().unwrap().runs.clone();
        let source = crate::hub::Source { origin: origin.clone(), ca_der: None, capability: None, local: Default::default(), known_as: String::new() };
        for _ in 0..2 {
            let named = crate::published::Named { model: format!("{MARK}/lora"), ..Default::default() };
            let asked = tokio::task::block_in_place(|| runs.publisher.resolve(&runs.service, &source, named, &Default::default(), 0, ""));
            let (code, why) = asked.unwrap_err();
            assert!(code == crate::published::NEEDS_CONNECTION && why.contains(MARK), "{code}: {why}");
        }
        says("a model needs its Hub", String::new()).await;
        drop(runs);
        stop(next);

        let log = log();
        assert!(log.contains(&format!("run {} is the request list item ", numbers[0])) && log.contains(&format!("run {} names list item ", numbers[1])), "{log}");
        let found: Vec<&str> = log.lines().chain(kept.iter().map(String::as_str)).filter(|line| [MARK, &LENGTH.to_string()].iter().any(|told| line.contains(told))).collect();
        assert!(found.is_empty(), "{found:#?}");
    }

    /// In a process of its own: a process declares its local origins once.
    #[test]
    fn a_stop_ends_runs_whose_hub_does_not_answer_and_the_next_start_prepares_them() {
        let ran = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "in_process::tests::a_silent_hub", "--ignored", "--nocapture"])
            .output()
            .unwrap();
        let said = [ran.stdout, ran.stderr].map(|said| String::from_utf8_lossy(&said).into_owned()).concat();
        assert!(ran.status.success() && said.contains("1 passed"), "{said}");
    }

    #[ignore = "run by a_stop_ends_runs_whose_hub_does_not_answer_and_the_next_start_prepares_them"]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_silent_hub() {
        // It says what it holds (by hash: its length) and never answers anything else.
        let holds = Arc::new(Mutex::new(std::collections::HashMap::<String, u64>::new()));
        let hub = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let origin = format!("http://{}", hub.local_addr().unwrap());
        tensorfs::fetch::declare_local([&origin]).unwrap();
        let (ask, asked) = std::sync::mpsc::channel();
        let held = holds.clone();
        std::thread::spawn(move || {
            for socket in hub.incoming() {
                let (mut socket, ask, held) = (socket.unwrap(), ask.clone(), held.clone());
                std::thread::spawn(move || {
                    let mut head = [0; 4096];
                    while let Ok(read @ 1..) = socket.read(&mut head) {
                        let head = String::from_utf8_lossy(&head[..read]).into_owned();
                        let length = held.lock().unwrap().iter().find(|(hash, _)| head.starts_with("HEAD ") && head.contains(*hash)).map(|(_, length)| *length);
                        if let Some(length) = length {
                            std::io::Write::write_all(&mut socket, format!("HTTP/1.1 200 OK\r\nContent-Length: {length}\r\n\r\n").as_bytes()).unwrap();
                        }
                        let _ = ask.send(head);
                    }
                });
            }
        });
        let all_asked = |mut left: Vec<&str>| {
            let mut heads = vec![];
            let until = std::time::Instant::now() + Duration::from_secs(60);
            while !left.is_empty() {
                let head = asked.recv_timeout(until.saturating_duration_since(std::time::Instant::now())).unwrap_or_else(|_| panic!("the Hub was never asked for {left:?}: {heads:?}"));
                left.retain(|name| !head.contains(name));
                heads.push(head);
            }
            heads
        };

        let dir = tempfile::tempdir().unwrap();
        let options = || local_options(dir.path(), 16);
        let (project, token, other) = project(dir.path());
        let access = || Some(v1::HubAccess { origin: origin.clone(), ..Default::default() });
        let call = |package: &str| v1::RunSpec {
            kind: v1::RunKind::Call,
            source: Some(v1::Source::Release(v1::Release { package: package.into(), ..Default::default() })),
            entrypoint: "run".into(),
            hub: access(),
            ..Default::default()
        };
        let model = v1::RunSpec {
            kind: v1::RunKind::Warm,
            models: vec![v1::ModelChoice { model: "author/model".into(), ..Default::default() }],
            hub: access(),
            ..Default::default()
        };
        let batch = |runs: Vec<(&str, v1::RunSpec)>| v1::RunBatch {
            runs: runs.into_iter().map(|(id, spec)| v1::RunRequest { id: id.into(), spec }).collect(),
            ..Default::default()
        };

        let host = InProcessMachine::boot_local(options()).await.unwrap();
        let machine = host.machine();
        // An upload whose objects are all at the Hub: what's left is its commit.
        let upload = {
            let store = host.live().unwrap().runs.publisher.store().clone();
            let weights = store.put_bytes(b"weights").unwrap();
            let header = tensorfs::format::Header::new(vec![weights.clone()], None, vec![], Default::default()).unwrap();
            let header = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
            let commit = store.put_tree(&tensorfs::format::Tree::of("bf16", header.clone(), &Default::default()).unwrap()).unwrap();
            let manifest = header.id();
            holds.lock().unwrap().extend([weights, header, commit].map(|object| (object.sha256, object.length)));
            v1::RunSpec {
                kind: v1::RunKind::Warm,
                models: vec![v1::ModelChoice { parameter: "model".into(), manifest, ..Default::default() }],
                weights_destination: "author/upload".into(),
                lane: "bf16".into(),
                tensorfs: Some(v1::TensorFSOptions { endpoint: origin.clone(), ..Default::default() }),
                ..Default::default()
            }
        };
        // Signed in, with a capability this Hub never grants.
        let claims = serde_json::json!({"iat": 1, "cnf": {"jkt": crate::hub::workload_key().thumbprint()}}).to_string();
        let claims = base64::Engine::encode(&base64::engine::general_purpose::URL_SAFE_NO_PAD, claims);
        let signed = v1::HubAccess { origin: origin.clone(), capability: format!("_.{claims}._"), ..Default::default() };
        let signed_in = v1::RunSpec { hub: Some(signed.clone()), ..call("author/signed-in") };
        // Prepared, but for its model's weights: it's in line, waiting for the Hub to grant them.
        let runs = host.live().unwrap().runs.clone();
        let waiting = {
            use tensorfs::format::{Body, ClassRef, Component, ComponentV2, Dtype, GroupKind, GroupMeta, Header, Location, Tensor};
            let tensor = Tensor { key: "w".into(), dtype: Dtype::F32, shape: vec![32, 32], body: Body::Data(Location { chunk: 0, offset: 0, length: 4096 }) };
            let part = Component { name: "transformer".into(), class: ClassRef::new("test", "1", "Weights"), tensors: vec![tensor], ..Default::default() };
            let groups = [(0, GroupMeta { kind: GroupKind::PinnedShared, aligned_bytes: 4096 })].into();
            let part = ComponentV2 { component: part, arch: "test.weights/1".into(), groups, tensor_groups: vec![0] };
            let header = Header::new_v2(vec![tensorfs::format::ObjectRef::of(&[1; 4096])], None, vec![part], Default::default()).unwrap();
            let store = runs.publisher.store();
            let header = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
            let tree = store.put_tree(&tensorfs::format::Tree::of("bf16", header.clone(), &Default::default()).unwrap()).unwrap();
            holds.lock().unwrap().extend([&header, &tree].map(|object| (object.sha256.clone(), object.length)));
            crate::held_models::Pulled { model: "author/held".into(), release: "0.1.0".into(), lane: "bf16".into(), tree }.record(store, &origin, true).unwrap();
            let card = serde_json::json!({"format": "cozy.package.interface/1", "application": "held:app", "entrypoints": [
                {"name": "run", "accelerator": false, "models": [{"path": "run.models.model", "class": "Model", "components": ["transformer"]}]}]});
            let (generation, runtime) = ("b".repeat(32), dir.path().join("gpu-worker"));
            std::fs::write(&runtime, b"#!/bin/sh\n").unwrap();
            #[cfg(unix)]
            std::fs::set_permissions(&runtime, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
            let native = crate::native_executor::NativeExecutor::Strassen(runtime);
            crate::published::publish_native_generation(runs.service.catalog.root(), &generation, "acme/held", "0.1.0", &card, "", &native).unwrap();
            let interface = serde_json::to_vec(&runs.service.catalog.resolve(&generation).unwrap().record.interface).unwrap();
            runs.service.engine.bind_installation(crate::journal::Installation {
                actor: actor_id(machine.actor), alias: "held".into(), generation, package: "acme/held".into(), release: "0.1.0".into(), interface, ..Default::default()
            }).unwrap();
            v1::RunSpec {
                source: Some(v1::Source::Installation("held".into())),
                models: vec![v1::ModelChoice { parameter: "model".into(), manifest: header.id(), manifest_length: header.length, ..Default::default() }],
                ..call("")
            }
        };
        let with_token = || v1::RunSpec { providers: Some(v1::ProviderAccess { huggingface: "token".into(), ..Default::default() }), ..waiting.clone() };
        let sent = [
            machine.submit_batch(batch(vec![("signed-in", signed_in), ("waiting", waiting.clone()), ("waiting-with-token", with_token()), ("canceled-in-line", waiting.clone()), ("package", call("author/package")), ("model", model), ("upload", upload), ("canceled", call("author/canceled"))])).await.unwrap().0,
            machine.with_private(project.clone(), token.clone()).submit_batch(batch(vec![("in-project", call("author/in-project"))])).await.unwrap().0,
        ];
        sent.into_iter().flatten().for_each(|run| drop(run.unwrap()));
        machine.cancel("canceled").await.unwrap();
        // What a run's functions read, ahead of their calls, has no stop of its own: weights from a provider, and a model that waits
        // for the Hub to grant the signed-in run's capability.
        let interface = serde_json::json!({"application": "demo:app", "entrypoints": [{"name": "run", "models": [
            {"path": "run.models.provided", "class": "Model"}, {"path": "run.models.signed_in", "class": "Model"}]}]});
        let ahead = crate::published::Request {
            run: "signed-in".into(),
            source: Some(crate::hub::Source { origin: origin.clone(), ca_der: None, capability: crate::hub::Capability::offer(&actor_id(machine.actor), &signed).unwrap(), local: Default::default(), known_as: String::new() }),
            package: "author/ahead".into(),
            release: String::new(),
            digest: String::new(),
            installed: Some(crate::journal::Installation { package: "author/ahead".into(), interface: serde_json::to_vec(&interface).unwrap(), ..Default::default() }),
            owner: String::new(),
            providers: Default::default(),
            entrypoint: "run".into(),
            choices: vec![
                crate::stored::ModelChoice { parameter: "run.models.provided".into(), source: format!("{origin}/provider/weights.safetensors"), ..Default::default() },
                crate::stored::ModelChoice { parameter: "run.models.signed_in".into(), model: "author/signed-in-model".into(), ..Default::default() },
            ],
            gpus: 0,
            lane: String::new(),
            order: 0,
            card: None,
            module: None,
            input: serde_json::Value::Null,
        };
        std::thread::spawn(move || {
            let _ = runs.publisher.predicted(&runs.service, &ahead, None, None);
        });
        let preparing = ["author/package", "author/model", "author/in-project", "/author/upload/checkpoints"];
        let comes = |machine: InProcessMachine, id: &'static str, state: &'static str| async move {
            let until = std::time::Instant::now() + Duration::from_secs(60);
            loop {
                let run = machine.runs(0, 10).await.unwrap().runs.into_iter().find(|run| run.id == id).unwrap();
                if run.state == state {
                    return;
                }
                assert!(["preparing", "queued"].contains(&run.state.as_str()) && std::time::Instant::now() < until, "{run:?}");
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        };
        for id in ["waiting", "waiting-with-token", "canceled-in-line"] {
            comes(machine.clone(), id, "queued").await;
        }
        machine.cancel("canceled-in-line").await.unwrap();
        let _ = all_asked([&preparing[..], &["/provider/weights.safetensors", "/v1/models/grants"]].concat());
        stop(host);
        while asked.try_recv().is_ok() {}
        // Its run goes on at the next start, so no other program writes to the project until then.
        let other = other();
        let writes = || other.execute_batch("BEGIN IMMEDIATE; COMMIT").is_ok();
        assert!(!writes());

        let next = InProcessMachine::boot_local(options()).await.expect("the next start");
        let machine = next.machine();
        let in_project = machine.with_private(project, token);
        // Dispatch may take the kept runs up before the start does, which then doesn't wait for it.
        comes(machine.clone(), "signed-in", "needs_access").await;
        // Its project is asked for several times at once, and each run is still taken up once; the canceled one isn't.
        let listed = futures_util::future::join_all([&machine, &in_project, &in_project, &in_project].map(|of| of.runs(0, 10))).await;
        let runs: Vec<_> = listed.into_iter().flat_map(|list| list.unwrap().runs).collect();
        let states: std::collections::BTreeMap<_, _> = runs.iter().filter(|run| !run.id.starts_with("waiting")).map(|run| (run.id.as_str(), run.state.as_str())).collect();
        let expected = [("canceled", "canceled"), ("canceled-in-line", "canceled"), ("in-project", "preparing"), ("model", "preparing"), ("package", "preparing"), ("signed-in", "needs_access"), ("upload", "preparing")];
        assert_eq!(states, expected.into());
        let mut heads = all_asked([&preparing[..], &["/v1/models/grants"]].concat());
        // In line, one that came with a token waits for its sender first, and both then wait for their weights again.
        comes(machine.clone(), "waiting-with-token", "needs_access").await;
        machine.submit_batch(batch(vec![("waiting-with-token", with_token())])).await.unwrap().0.into_iter().for_each(|run| drop(run.unwrap()));
        for id in ["waiting-with-token", "waiting"] {
            comes(machine.clone(), id, "queued").await;
        }
        heads.extend(asked.try_iter());
        assert_eq!(preparing.map(|name| heads.iter().filter(|head| head.contains(name)).count()), [1; 4], "{heads:?}");
        assert!(!heads.iter().any(|head| head.contains("author/canceled")), "{heads:?}");
        assert!(!writes());
        in_project.cancel("in-project").await.unwrap();
        assert!(writes());
        stop(next);
    }

    /// In a process of its own: a process declares its local origins once.
    #[test]
    fn nobody_is_asked_for_what_is_here() {
        let ran = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "in_process::tests::a_hub_that_only_counts", "--ignored", "--nocapture"])
            .output()
            .unwrap();
        let said = [ran.stdout, ran.stderr].map(|said| String::from_utf8_lossy(&said).into_owned()).concat();
        assert!(ran.status.success() && said.contains("1 passed"), "{said}");
    }

    /// cr-798: with everything here, a run of a computer's owner opens no connection to the Hub, not one, whatever it's named by. What
    /// isn't here waits for its sender's sign-in, and another's run is the Hub's to answer, after the owner's as before it.
    #[ignore = "run by nobody_is_asked_for_what_is_here"]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_hub_that_only_counts() {
        use crate::journal::State;
        use std::sync::atomic::Ordering;
        use tensorfs::format::{Body, ClassRef, Component, ComponentV2, Dtype, GroupKind, GroupMeta, Header, Location, Tensor};
        let hub = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let origin = format!("http://{}", hub.local_addr().unwrap());
        tensorfs::fetch::declare_local([&origin]).unwrap();
        let knocks = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let heard = Arc::new(Mutex::new(Vec::<String>::new()));
        let (counted, hears) = (knocks.clone(), heard.clone());
        std::thread::spawn(move || for socket in hub.incoming() {
            counted.fetch_add(1, Ordering::SeqCst);
            let (mut socket, mut said) = (socket.unwrap(), [0; 8192]);
            let read = std::io::Read::read(&mut socket, &mut said).unwrap_or(0);
            hears.lock().unwrap().push(String::from_utf8_lossy(&said[..read]).into_owned());
            let _ = std::io::Write::write_all(&mut socket, b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
        });

        let dir = tempfile::tempdir().unwrap();
        let host = InProcessMachine::boot_local(local_options(dir.path(), 18)).await.unwrap();
        let machine = host.machine();
        let guest = VerifiedActor { public_key: [9; 32], owner: false, owns_machine: false };
        let guest = InProcessMachine { actor: guest, ..machine.clone() };
        let runs = host.live().unwrap().runs.clone();
        let store = runs.publisher.store();
        let held = |name: &str| {
            let weights = store.put_bytes(&[name.len() as u8; 4096]).unwrap();
            let tensor = Tensor { key: "w".into(), dtype: Dtype::F32, shape: vec![32, 32], body: Body::Data(Location { chunk: 0, offset: 0, length: 4096 }) };
            let part = Component { name: "transformer".into(), class: ClassRef::new("test", "1", "Weights"), tensors: vec![tensor], ..Default::default() };
            let groups = [(0, GroupMeta { kind: GroupKind::PinnedShared, aligned_bytes: 4096 })].into();
            let part = ComponentV2 { component: part, arch: "test.weights/1".into(), groups, tensor_groups: vec![0] };
            let header = Header::new_v2(vec![weights], None, vec![part], Default::default()).unwrap();
            let header = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
            let tree = store.put_tree(&tensorfs::format::Tree::of("bf16", header.clone(), &Default::default()).unwrap()).unwrap();
            crate::held_models::Pulled { model: name.into(), release: "0.1.1".into(), lane: "bf16".into(), tree: tree.clone() }.record(store, &origin, true).unwrap();
            (header, tree)
        };
        let (header, tree) = held("author/private");
        let card = serde_json::json!({"format": "cozy.package.interface/1", "application": "held:app", "entrypoints": [
            {"name": "run", "accelerator": false, "models": [{"path": "run.models.model", "class": "Model", "components": ["transformer"]}]}]});
        let (generation, runtime) = ("b".repeat(32), dir.path().join("gpu-worker"));
        std::fs::write(&runtime, b"#!/bin/sh\n").unwrap();
        #[cfg(unix)]
        std::fs::set_permissions(&runtime, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
        let native = crate::native_executor::NativeExecutor::Strassen(runtime);
        crate::published::publish_native_generation(runs.service.catalog.root(), &generation, "acme/held", "0.1.0", &card, "", &native).unwrap();
        let interface = serde_json::to_vec(&runs.service.catalog.resolve(&generation).unwrap().record.interface).unwrap();
        for of in [&machine, &guest] {
            runs.service.engine.bind_installation(crate::journal::Installation {
                actor: actor_id(of.actor), alias: "held".into(), generation: generation.clone(), package: "acme/held".into(), release: "0.1.0".into(), interface: interface.clone(), ..Default::default()
            }).unwrap();
        }
        // Another package, whose own model is one commit outside the Hub. That was made here before.
        let open = format!("hf://nobody-at-all/open@{}/weights.safetensors", "0123456789".repeat(4));
        let mut card = card;
        card["application"] = "open:app".into();
        card["entrypoints"][0]["models"][0]["default"] = open.as_str().into();
        let generation = "c".repeat(32);
        crate::published::publish_native_generation(runs.service.catalog.root(), &generation, "acme/open", "0.1.0", &card, "", &native).unwrap();
        let interface = serde_json::to_vec(&runs.service.catalog.resolve(&generation).unwrap().record.interface).unwrap();
        for of in [&machine, &guest] {
            runs.service.engine.bind_installation(crate::journal::Installation {
                actor: actor_id(of.actor), alias: "open".into(), generation: generation.clone(), package: "acme/open".into(), release: "0.1.0".into(), interface: interface.clone(), ..Default::default()
            }).unwrap();
        }
        crate::storage::set_local(store, "source-open", &header, &Default::default(), "").unwrap();
        let asked = tensorfs::sha256::hex_digest(format!("source-v1 {}", serde_json::json!([open, [], "", {}])).as_bytes());
        crate::held_models::keep_asked(store, "local/source-open", &asked).unwrap();
        // A run of `package`, until it's past its preparation: its state then, and why it failed.
        let run_of = async |of: &InProcessMachine, id: &str, package: &str, models: Vec<v1::ModelChoice>, signs: bool| {
            let spec = v1::RunSpec {
                kind: v1::RunKind::Call,
                source: Some(v1::Source::Installation(package.into())),
                entrypoint: "run".into(),
                models,
                hub: Some(v1::HubAccess { origin: origin.clone(), signs, ..Default::default() }),
                ..Default::default()
            };
            let sent = of.submit_batch(v1::RunBatch { runs: vec![v1::RunRequest { id: id.into(), spec }], ..Default::default() }).await.unwrap().0;
            sent.into_iter().for_each(|run| drop(run.unwrap()));
            let until = std::time::Instant::now() + Duration::from_secs(60);
            loop {
                let run = runs.service.engine.get_public(Some(&actor_id(of.actor)), id).unwrap();
                match (run.state, run.waiting_reason.as_deref()) {
                    (State::Queued, Some(crate::journal::PREPARING)) => (),
                    (State::Queued, Some(waits)) => return (waits.to_owned(), String::new()),
                    (state, _) => return (format!("{state:?}").to_lowercase(), run.failure.unwrap_or_default()),
                }
                assert!(std::time::Instant::now() < until, "{id} is still being prepared");
                tokio::time::sleep(Duration::from_micros(100)).await;
            }
        };
        let run = async |of: &InProcessMachine, id: &str, model: v1::ModelChoice, signs: bool| {
            run_of(of, id, "held", vec![v1::ModelChoice { parameter: "model".into(), ..model }], signs).await
        };
        let named = |release: &str| v1::ModelChoice { model: "author/private".into(), release: release.into(), ..Default::default() };
        let by_tree = v1::ModelChoice { model: "author/private".into(), manifest: tree.id(), ..Default::default() };
        let by_header = v1::ModelChoice { manifest: header.id(), manifest_length: header.length, ..Default::default() };
        let ways = [("name", named("")), ("release", named("0.1.0")), ("tree", by_tree), ("header", by_header)];
        let refused = async |when: &str| {
            for (way, model) in &ways {
                let (state, why) = run(&guest, &format!("{way}-{when}"), model.clone(), false).await;
                assert!(state == "failed" && why.contains("model_resolution_failed"), "another's run by {way}, {when}: {state} {why}");
            }
        };
        refused("before").await;
        knocks.store(0, Ordering::SeqCst);
        for (way, model) in &ways {
            for signs in [true, false] {
                let (state, why) = run(&machine, &format!("{way}-{signs}"), model.clone(), signs).await;
                assert!(!["needs_access", "canceled"].contains(&state.as_str()) && !why.contains("model_") && !why.contains("Hub"), "by {way}: {state} {why}");
            }
        }
        // Hugging Face has no such repository, so whoever asked it would fail.
        for (whose, of) in [("owner", &machine), ("guest", &guest)] {
            let (state, why) = run_of(of, &format!("open-{whose}"), "open", vec![], false).await;
            assert!(!["needs_access", "canceled"].contains(&state.as_str()) && !why.contains("model_"), "a package's own model, {whose}: {state} {why}");
        }
        let missing = v1::ModelChoice { model: "author/missing".into(), release: "0.1.0".into(), ..Default::default() };
        assert_eq!(run(&machine, "missing", missing, true).await.0, "needs_access");
        assert_eq!(knocks.load(Ordering::SeqCst), 0, "somebody asked");
        // Many wait at once, and each is sent again the moment that shows, some canceled just before or after: one preparation takes each
        // up, a cancel reaches it, and the Hub hears of each no more than of one that never waited.
        let lacks = |name: String| v1::ModelChoice { model: name, release: "0.1.0".into(), ..Default::default() };
        run(&machine, "plain", lacks("author/plain".into()), false).await;
        let heard_of = |name: &str| heard.lock().unwrap().iter().filter(|said| said.contains(name)).count();
        let once = heard_of("author/plain");
        let again = futures_util::future::join_all((0..48).map(|n| {
            let (machine, id, name) = (machine.clone(), format!("again-{n}"), format!("author/lacks-{n}x"));
            let (run, model) = (&run, lacks(name.clone()));
            async move {
                assert_eq!(run(&machine, &id, model.clone(), true).await.0, "needs_access");
                if n % 3 == 1 { machine.cancel(&id).await.unwrap(); }
                let sent = run(&machine, &id, model.clone(), false);
                let canceled = async { if n % 3 == 2 { machine.cancel(&id).await.unwrap(); } };
                let ((state, _), ()) = futures_util::future::join(sent, canceled).await;
                (n, name, state)
            }
        })).await;
        assert!(once > 0);
        for (n, name, state) in &again {
            match n % 3 {
                0 => assert_eq!((state.as_str(), heard_of(name)), ("failed", once), "{n}"),
                1 => assert_eq!((state.as_str(), heard_of(name)), ("canceled", 0), "{n}"),
                _ => assert!(["canceled", "failed"].contains(&state.as_str()) && heard_of(name) <= once, "{n}: {state}"),
            }
        }
        // The step by itself, with nothing of a send in between: who takes a run up the moment it shows that it waits keeps it, and its stop.
        tokio::task::block_in_place(|| {
            let engine = &runs.service.engine;
            let id = engine.get_public(Some(&actor_id(machine.actor)), "missing").unwrap().id;
            for round in 0..500 {
                assert!(engine.unpark(&id).unwrap());
                let first = engine.stoppable(&id);
                let next = std::thread::scope(|threads| {
                    let next = threads.spawn(|| {
                        while !engine.unpark(&id).unwrap() { std::hint::spin_loop(); }
                        engine.stoppable(&id)
                    });
                    engine.park(&id).unwrap();
                    drop(first);
                    next.join().unwrap()
                });
                assert!(engine.owns_key(&engine.run_key(&id)) && engine.is_preparing(&id), "round {round}");
                engine.park(&id).unwrap();
                drop(next);
            }
        });
        refused("after").await;
        assert!(knocks.load(Ordering::SeqCst) > 0);
        drop(runs);
        stop(host);
    }

    /// A package whose log says that it computes, before it does `body`.
    fn build_pkg(body: &str) -> Vec<u8> {
        wat::parse_str(format!(
            r#"(component
              (import "cozy:package/host@0.3.0" (instance $host
                (type $err_t (record (field "code" string) (field "message" string) (field "retryable" bool)))
                (export "error" (type $err (eq $err_t)))
                (type $lvl_t (enum "debug" "info" "warn" "error"))
                (export "log-level" (type $lvl (eq $lvl_t)))
                (export "log" (func (param "level" $lvl) (param "msg" string)))))
              (alias export $host "error" (type $herr))
              (alias export $host "log" (func $log))
              (core module $memory
                (memory (export "memory") 1)
                (func (export "cabi_realloc") (param i32 i32 i32 i32) (result i32) (i32.const 1024)))
              (core instance $held (instantiate $memory))
              (alias core export $held "memory" (core memory $mem))
              (alias core export $held "cabi_realloc" (core func $realloc))
              (core func $says (canon lower (func $log) (memory $mem)))
              (core instance $h (export "log" (func $says)))
              (core module $m
                (import "held" "memory" (memory 1))
                (import "h" "log" (func $log (param i32 i32 i32)))
                (data (i32.const 16) "it computes")
                (func (export "invoke") (param i32 i32 i32 i32) (result i32)
                  (call $log (i32.const 1) (i32.const 16) (i32.const 11)) {body} (i32.const 0)))
              (core instance $i (instantiate $m (with "held" (instance $held)) (with "h" (instance $h))))
              (alias core export $i "invoke" (core func $invoke))
              (func (export "invoke") (param "entrypoint" string) (param "request-json" string) (result (result string (error $herr)))
                (canon lift (core func $invoke) (memory $mem) (realloc $realloc))))"#
        ))
        .unwrap()
    }

    /// The module's digest, the module, its card's digest and the card.
    fn stage_pkg(pkg_name: &str, wasm: Vec<u8>) -> (String, Vec<u8>, String, Vec<u8>) {
        let sha = tensorfs::sha256::hex_digest(&wasm);
        let iface = serde_json::json!({
            "format": "cozy.package/1",
            "package": pkg_name,
            "release": "0.1.0",
            "module": { "sha256": sha, "length": wasm.len(), "world": "cozy:package@0.3.0" },
            "functions": [{
                "name": "run",
                "accelerator": false,
                "request": { "fields": [] },
                "result": { "fields": [] },
                "models": []
            }]
        });
        let module = ::api::hub::release::Module { sha256: sha.clone(), length: wasm.len() as u64 };
        let card = serde_json::to_vec(&::api::hub::release::Release::own(&iface, Some(&module))).unwrap();
        let card_digest = format!("sha256:{}", tensorfs::sha256::hex_digest(&card));
        (format!("sha256:{sha}"), wasm, card_digest, card)
    }

    /// This computer's machine is only asked to restart, and goes on until Calcifer stops it: a run the update held waits for the next
    /// start meanwhile.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_run_held_by_an_update_starts_after_the_restart() {
        let dir = tempfile::tempdir().unwrap();
        let home = Home::under(dir.path());
        home.open().unwrap();
        let mut config = ::api::config::Config::default();
        config.machine.root = Some(dir.path().join("machine-root"));
        config.machine.store = Some(dir.path().join("tensorfs-store"));
        config.machine.visible_devices = Some(String::new());
        let actor_public_key = MlDsa65Keypair::from_seed(&[14_u8; 32]).unwrap().verifying_key().actor_bytes();
        let (asked, restart) = std::sync::mpsc::channel();
        let asked = Mutex::new(asked);
        let on_restart: Arc<dyn Fn(i32) + Send + Sync> = Arc::new(move |code| asked.lock().unwrap().send(code).unwrap());
        let opts = || LocalBootOptions {
            home: home.clone(),
            config: config.clone(),
            actor_public_key,
            enable_webrtc: false,
            enable_remote_listener: false,
            on_restart: Some(on_restart.clone()),
            on_idle_stop: None,
        };
        let host = InProcessMachine::boot_local(opts()).await.unwrap();
        let machine = host.machine();
        let (sha, wasm, card_digest, card) = stage_pkg("acme/spins", build_pkg("(loop $s (br $s))"));
        let (wasm_path, card_path) = (dir.path().join("spins.wasm"), dir.path().join("spins.card.json"));
        std::fs::write(&wasm_path, &wasm).unwrap();
        std::fs::write(&card_path, &card).unwrap();
        machine.put_objects(vec![(sha, wasm.len() as u64, wasm_path), (card_digest.clone(), card.len() as u64, card_path)]).await.unwrap();
        let batch = |id: &str| {
            let spec = v1::RunSpec {
                kind: v1::RunKind::Call,
                source: Some(v1::Source::Release(v1::Release { package: "acme/spins".into(), release: "0.1.0".into(), card: card_digest.clone(), ..Default::default() })),
                entrypoint: "run".into(),
                payload: Some(v1::Json::parse("{}").unwrap()),
                ..Default::default()
            };
            v1::RunBatch { runs: vec![v1::RunRequest { id: id.into(), spec }], ..Default::default() }
        };
        async fn until(machine: &InProcessMachine, id: &str, there: fn(&v1::RunState) -> bool) {
            let mut events = machine.events(id, 0).await.unwrap();
            while !matches!(events.next().await.unwrap().unwrap().event, v1::Event::State(run) if there(&run)) {}
        }
        machine.submit_batch(batch("going")).await.unwrap();
        until(&machine, "going", |run| run.state == "running").await;

        let updates = host.live().unwrap().identity.updates.clone();
        updates.request(serde_json::from_value(serde_json::json!({"operation": "op", "gpu_memory_limit": 0})).unwrap(), |_| {}).unwrap();
        while updates.update("op").unwrap().state != "waiting_activation" {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        machine.submit_batch(batch("held")).await.unwrap();
        until(&machine, "held", |run| run.waiting == "waiting for this machine to finish updating").await;
        machine.cancel("going").await.unwrap();
        restart.recv_timeout(Duration::from_secs(20)).expect("the update asks for a restart");
        // The machine goes on for a moment, long enough for a run to start.
        tokio::time::sleep(Duration::from_millis(300)).await;
        drop(updates);
        stop(host);

        let host = InProcessMachine::boot_local(opts()).await.unwrap();
        let machine = host.machine();
        // As it is now: its events would say all it was before the restart too.
        loop {
            let held = machine.runs(0, 10).await.unwrap().runs.into_iter().find(|run| run.id == "held").unwrap();
            assert_eq!(held.finished_at_ms, 0, "it ended as {}", held.state);
            if held.state == "running" {
                break;
            }
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        machine.cancel("held").await.unwrap();
        stop(host);
    }

    /// cl-1650: a project's folder is deleted while a package computes in it. The run goes on, and as it ends the project's records go.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_deleted_projects_run_goes_on_and_takes_its_records_with_it() {
        let dir = tempfile::tempdir().unwrap();
        let host = InProcessMachine::boot_local(local_options(dir.path(), 18)).await.unwrap();
        let (project, token, _) = project(dir.path());
        let machine = host.machine().with_private(project.clone(), token);
        let (sha, wasm, card_digest, card) = stage_pkg("acme/endless", build_pkg("(loop $s (br $s))"));
        let (wasm_path, card_path) = (dir.path().join("endless.wasm"), dir.path().join("endless.card.json"));
        std::fs::write(&wasm_path, &wasm).unwrap();
        std::fs::write(&card_path, &card).unwrap();
        machine.put_objects(vec![(sha, wasm.len() as u64, wasm_path), (card_digest.clone(), card.len() as u64, card_path)]).await.unwrap();
        let spec = v1::RunSpec {
            kind: v1::RunKind::Call,
            source: Some(v1::Source::Release(v1::Release { package: "acme/endless".into(), release: "0.1.0".into(), card: card_digest, ..Default::default() })),
            entrypoint: "run".into(),
            payload: Some(v1::Json::parse("{}").unwrap()),
            ..Default::default()
        };
        machine.submit_batch(v1::RunBatch { runs: vec![v1::RunRequest { id: "endless".into(), spec }], ..Default::default() }).await.unwrap();
        let engine = host.live().unwrap().runs.service.engine.clone();
        let number = engine.read_journal(|journal| journal.private_active_ids(&project.project_id)).unwrap().remove(0);
        let told_to_stop = engine.run_stop(&number);
        let goes = || engine.owns_key(&engine.run_key(&number)) && !told_to_stop.is_cancelled();
        let until = std::time::Instant::now() + Duration::from_secs(60);
        loop {
            let said = engine.logs(&number).unwrap().iter().map(|line| String::from_utf8_lossy(&line.product).into_owned()).collect::<String>();
            if said.contains("it computes") { break; }
            let run = engine.get(&number).unwrap();
            assert!(!run.state.terminal() && std::time::Instant::now() < until, "it doesn't compute: {:?}, {:?}, {said}", run.state, run.failure);
            tokio::time::sleep(Duration::from_millis(10)).await;
        }

        std::fs::remove_dir_all(&project.view_root).unwrap();
        host.machine().project_gone(&project.project_id).await.unwrap();
        tokio::time::sleep(Duration::from_millis(300)).await;
        assert!(goes(), "it goes on");
        told_to_stop.cancel();
        let until = std::time::Instant::now() + Duration::from_secs(30);
        while !engine.get(&number).is_err_and(|error| error.kind() == std::io::ErrorKind::NotFound) {
            assert!(std::time::Instant::now() < until, "its records are still here");
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        drop(engine);
        stop(host);
    }

    /// `project` at `folder`, as its marker says.
    fn at(project: &mut v1::LocalPrivateStorage, token: &str, folder: &Path) {
        project.view_root = platform::durable::canonical(folder).unwrap();
        let marker = v1::LocalPrivateMarker { format_version: 1, storage: project.clone(), token: token.to_owned() };
        std::fs::write(folder.join(v1::LOCAL_PRIVATE_MARKER), serde_json::to_vec(&marker).unwrap()).unwrap();
    }

    const OWN: &str = "quiet-heron";

    /// Sends run `id` of the project's own package, which traps as soon as it runs.
    async fn send_own(machine: &InProcessMachine, project: &v1::LocalPrivateStorage, id: &str) -> Vec<u8> {
        let package = format!("local/{OWN}");
        let (sha, wasm, card_digest, card) = stage_pkg(&package, build_pkg("(unreachable)"));
        let (wasm_path, card_path) = (project.view_root.join("sent.wasm"), project.view_root.join("sent.card.json"));
        std::fs::write(&wasm_path, &wasm).unwrap();
        std::fs::write(&card_path, &card).unwrap();
        machine.put_objects(vec![(sha, wasm.len() as u64, wasm_path), (card_digest.clone(), card.len() as u64, card_path)]).await.unwrap();
        let release = v1::Release { package, release: "local".into(), card: card_digest, ..Default::default() };
        let spec = v1::RunSpec {
            kind: v1::RunKind::Call,
            source: Some(v1::Source::Release(release)),
            entrypoint: "run".into(),
            payload: Some(v1::Json::parse("{}").unwrap()),
            ..Default::default()
        };
        machine.submit_batch(v1::RunBatch { runs: vec![v1::RunRequest { id: id.into(), spec }], ..Default::default() }).await.unwrap();
        wasm
    }

    async fn trapped(machine: &InProcessMachine, id: &str) {
        let mut events = machine.events(id, 0).await.unwrap();
        loop {
            if let v1::Event::Outcome(ended) = events.next().await.unwrap().unwrap().event {
                assert_eq!(ended.reason.unwrap().code, "wasm_trap", "{id}: it ran");
                return;
            }
        }
    }

    /// The only package in `packages`.
    #[track_caller]
    fn only(packages: &Path) -> PathBuf {
        let mut found: Vec<_> = std::fs::read_dir(packages).unwrap().flatten().map(|entry| entry.path()).filter(|path| path.join("module.wasm").is_file()).collect();
        assert_eq!(found.len(), 1, "{found:?}");
        found.remove(0)
    }

    /// A project was locked, or its folder went, without this machine. Once it hears of that, nothing here names the project.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_project_this_machine_hears_of_later_leaves_nothing() {
        for hears in ["of its lock", "as it starts"] {
            let dir = tempfile::tempdir().unwrap();
            let opts = || local_options(dir.path(), 19);
            let mut host = InProcessMachine::boot_local(opts()).await.unwrap();
            // An encrypted one's package would be in it, and its row with it.
            let (project, token, _) = project(dir.path());
            let machine = host.machine().with_private(project.clone(), token);
            send_own(&machine, &project, "run").await;
            trapped(&machine, "run").await;
            machine.purge_artifacts("run").await.unwrap();
            drop(machine);
            let named = |host: &Arc<InProcessHost>| host.live().unwrap().runs.service.engine.read_journal(|journal| journal.project_roots()).unwrap().remove(&project.project_id);
            assert_eq!(named(&host), Some(Default::default()), "{hears}: it's named");

            if hears == "as it starts" {
                stop(host);
                std::fs::remove_dir_all(&project.view_root).unwrap();
                host = InProcessMachine::boot_local(opts()).await.unwrap();
                host.machine().forget_gone(Arc::new(|_| true));
            } else {
                std::fs::remove_dir_all(&project.view_root).unwrap();
                host.machine().project_gone_at(v1::ViewGone { project: project.project_id.clone(), view: project.view_root.clone() }).await.unwrap();
            }
            let until = std::time::Instant::now() + Duration::from_secs(20);
            while named(&host).is_some() {
                assert!(hears == "as it starts" && std::time::Instant::now() < until, "{hears}");
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            stop(host);
            let (holds, _) = crate::execution::tests::scan_dir_for_canaries(dir.path(), &[project.project_id.as_bytes()]);
            assert!(holds.is_empty(), "{hears}: {holds:?}");
        }
    }

    /// A project deleted a file for good: this machine has it no more, nor names it. The project's next run goes as the first did.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_projects_objects_go_once_it_deleted_a_file() {
        let dir = tempfile::tempdir().unwrap();
        let host = InProcessMachine::boot_local(local_options(dir.path(), 23)).await.unwrap();
        let (project, token, _) = project(dir.path());
        let machine = host.machine().with_private(project.clone(), token);
        let area = project.view_root.join(".vault-machine");
        let picture = project.view_root.join("sent.png");
        std::fs::write(&picture, b"a grey heron").unwrap();
        let sha = tensorfs::sha256::hex_digest(b"a grey heron");
        let held = || crate::execution::tests::scan_dir_for_canaries(&area, &[b"a grey heron", sha.as_bytes()]);
        for id in ["first", "second"] {
            machine.put_objects(vec![(format!("sha256:{sha}"), 12, picture.clone())]).await.unwrap();
            send_own(&machine, &project, id).await;
            trapped(&machine, id).await;
            machine.purge_artifacts(id).await.unwrap();
            assert!(!held().0.is_empty(), "{id}: it was sent there");
            std::fs::create_dir_all(area.join("parts")).unwrap();
            std::fs::write(area.join("parts/whole.json"), format!(r#"[{{"sha256":"{sha}","length":12}}]"#)).unwrap();

            // A run that begins to be sent after `since` finds it here. Its use is noted only a minute after the last one.
            let there = || held().0.iter().any(|path| path.ends_with(&sha));
            let since = jiff::Timestamp::now().as_millisecond();
            machine.put_objects(vec![(format!("sha256:{sha}"), 12, picture.clone())]).await.unwrap();
            assert!(machine.clear_private(since, vec![]).await.unwrap() && there(), "{id}: that run may read it");
            // Itself deleted, or used by none for that long.
            let (since, gone) = if id == "first" { (since, vec![sha.clone()]) } else { (i64::MAX, vec![]) };
            machine.clear_private(since, gone).await.unwrap();
            let left: Vec<_> = held().0.into_iter().filter(|path| !path.to_string_lossy().contains("sqlite3")).collect();
            assert!(left.is_empty(), "{id}: {left:?}");
            let records = rusqlite::Connection::open(area.join("objects.sqlite3")).unwrap();
            for table in ["objects", "object_uses", "run_objects"] {
                let named = records.query_row(&format!("SELECT COUNT(*) FROM {table} WHERE sha256 = ?1"), [&sha], |row| row.get::<_, i64>(0));
                assert_eq!(named.unwrap(), 0, "{id}: {table}");
            }
        }
    }

    /// cl-1585: an encrypted project's own package is in the project only, also where two projects have the same one. It's found after the
    /// project was moved, and nothing keeps it open.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn an_encrypted_projects_own_package_is_in_the_project_only() {
        let dir = tempfile::tempdir().unwrap();
        let opts = || local_options(dir.path(), 14);
        let mut host = InProcessMachine::boot_local(opts()).await.unwrap();
        let shared = host.live().unwrap().runs.service.catalog.root().to_path_buf();
        // As an earlier build had it: the package where all are, its row in the machine's journal, and none of a project closed since.
        let for_all = |own: &Path, had: &[(&v1::LocalPrivateStorage, bool)]| {
            let records = rusqlite::Connection::open(shared.with_file_name("execution/executions.sqlite3")).unwrap();
            for (project, closed) in had {
                let its = rusqlite::Connection::open(project.view_root.join(".vault-machine/objects.sqlite3")).unwrap();
                let mut find = its.prepare("DELETE FROM installations RETURNING actor,alias,record").unwrap();
                let rows: Vec<[String; 3]> = find.query_map([], |row| Ok([row.get(0)?, row.get(1)?, row.get(2)?])).unwrap().map(Result::unwrap).collect();
                assert_eq!(rows.len(), 1);
                for [actor, alias, record] in rows.into_iter().filter(|_| !closed) {
                    let actor = format!("local-private:{}:{}:{actor}", project.project_id.len(), project.project_id);
                    records.execute("INSERT INTO installations(actor,alias,record) VALUES(?1,?2,?3)", [actor, alias, record]).unwrap();
                }
            }
            let to = shared.join(own.file_name().unwrap());
            std::fs::create_dir(&to).unwrap();
            for file in ["module.wasm", "release.json", ".hold"] {
                std::fs::copy(own.join(file), to.join(file)).unwrap();
            }
            let record = std::fs::read_to_string(own.join("generation.json")).unwrap();
            let path = serde_json::to_string(&to.join("module.wasm")).unwrap();
            assert!(record.contains("\"module.wasm\""), "{record}");
            std::fs::write(to.join("generation.json"), record.replace("\"module.wasm\"", &path)).unwrap();
            for old in ["gpu/interfaces", "execution/tmp/wasm-objects"] {
                let old = shared.with_file_name(old);
                std::fs::create_dir_all(&old).unwrap();
                std::fs::write(old.join("own"), OWN).unwrap();
            }
        };
        let (mut project, token, _) = project(dir.path());
        project.ordinary = false;
        let mut view = dir.path().join("project");
        std::fs::create_dir(dir.path().join("second")).unwrap();
        let (mut second, second_token, _) = self::project(&dir.path().join("second"));
        second.ordinary = false;
        at(&mut second, &second_token, &dir.path().join("second/project"));
        let second_packages = second.view_root.join(".vault-machine/generations");
        for id in ["here", "moved", "two-have-it", "one-was-closed", "packages-gone", "unnamed"] {
            // As after the project's key changed: what's installed is still said, and is installed again.
            if id == "packages-gone" {
                stop(host);
                std::fs::remove_dir_all(view.join(".vault-machine/generations")).unwrap();
                host = InProcessMachine::boot_local(opts()).await.unwrap();
            }
            if id == "moved" {
                let elsewhere = dir.path().join("elsewhere");
                std::fs::rename(&view, &elsewhere).unwrap();
                view = elsewhere;
            }
            at(&mut project, &token, &view);
            let machine = host.machine().with_private(project.clone(), token.clone());
            let wasm = send_own(&machine, &project, id).await;
            trapped(&machine, id).await;
            let packages = view.join(".vault-machine/generations");
            if ["two-have-it", "one-was-closed"].contains(&id) {
                let (closed, run) = (id == "one-was-closed", format!("{id}-second"));
                let machine = host.machine().with_private(second.clone(), second_token.clone());
                send_own(&machine, &second, &run).await;
                trapped(&machine, &run).await;
                if closed {
                    machine.close_private().await.unwrap();
                }
                stop(host);
                let own = only(&packages);
                std::fs::remove_dir_all(only(&second_packages)).unwrap();
                for_all(&own, &[(&project, false), (&second, closed)]);
                std::fs::remove_dir_all(&own).unwrap();
                host = InProcessMachine::boot_local(opts()).await.unwrap();
                assert_eq!(std::fs::read(only(&shared).join("module.wasm")).unwrap(), wasm, "its project isn't open yet");
                if closed {
                    // Installed again, in the second one, before the first one opens.
                    let machine = host.machine().with_private(second.clone(), second_token.clone());
                    send_own(&machine, &second, "again").await;
                    trapped(&machine, "again").await;
                    // Until the run has let go of the package.
                    std::fs::File::open(shared.join(own.file_name().unwrap()).join(".hold")).unwrap().lock().unwrap();
                }
                assert_eq!(std::fs::read(only(&shared).join("module.wasm")).unwrap(), wasm, "the first one has no copy yet");
                let machine = host.machine().with_private(project.clone(), token.clone());
                machine.probe_private().await.unwrap();
                assert_eq!(std::fs::read(only(&packages).join("module.wasm")).unwrap(), wasm, "as its project opened");
                assert_eq!(shared.join(own.file_name().unwrap()).exists(), !closed, "it goes once each has its own");
                let machine = host.machine().with_private(second.clone(), second_token.clone());
                machine.probe_private().await.unwrap();
                assert_eq!(std::fs::read(only(&second_packages).join("module.wasm")).unwrap(), wasm, "as the second one opened");
                machine.close_private().await.unwrap();
                let machine = host.machine().with_private(project.clone(), token.clone());
                let run = format!("{id}-2");
                send_own(&machine, &project, &run).await;
                trapped(&machine, &run).await;
            }
            let own = only(&packages);
            assert_eq!(std::fs::read(own.join("module.wasm")).unwrap(), wasm, "{id}");

            host.machine().with_private(project.clone(), token.clone()).close_private().await.unwrap();
            #[cfg(target_os = "linux")]
            for open in std::fs::read_dir("/proc/self/fd").unwrap().flatten().filter_map(|open| std::fs::read_link(open.path()).ok()) {
                assert!(!open.starts_with(&project.view_root), "{id}: {} is still open", open.display());
            }
            if id == "unnamed" {
                stop(host);
                for_all(&own, &[(&project, true)]);
                host = InProcessMachine::boot_local(opts()).await.unwrap();
            }
            let mut folders = vec![dir.path().to_path_buf()];
            while let Some(at) = folders.pop() {
                for path in std::fs::read_dir(at).unwrap().flatten().map(|entry| entry.path()).filter(|path| *path != view && *path != second.view_root) {
                    if path.is_dir() {
                        folders.push(path);
                    } else if let Ok(bytes) = std::fs::read(&path) {
                        let holds = |what: &[u8]| bytes.windows(what.len()).any(|part| part == what);
                        assert!(!holds(&wasm) && !holds(OWN.as_bytes()), "{id}: {} has it too", path.display());
                    }
                }
            }
        }
        stop(host);
    }

    /// A run of a project's own package waits as the project's folder goes away for a moment: it runs once the folder is back.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_run_of_a_projects_own_package_waits_for_its_folder() {
        let dir = tempfile::tempdir().unwrap();
        let host = InProcessMachine::boot_local(local_options(dir.path(), 14)).await.unwrap();
        let service = host.live().unwrap().runs.service.clone();
        // Runs that take all of the CPU's places.
        let (sha, wasm, card_digest, card) = stage_pkg("acme/spins", build_pkg("(loop $s (br $s))"));
        let (wasm_path, card_path) = (dir.path().join("spins.wasm"), dir.path().join("spins.card.json"));
        std::fs::write(&wasm_path, &wasm).unwrap();
        std::fs::write(&card_path, &card).unwrap();
        host.machine().put_objects(vec![(sha, wasm.len() as u64, wasm_path), (card_digest.clone(), card.len() as u64, card_path)]).await.unwrap();
        let spins: Vec<String> = (0..std::thread::available_parallelism().map_or(1, |cores| (cores.get() / 4).max(1))).map(|n| format!("spins-{n}")).collect();
        let spec = v1::RunSpec {
            kind: v1::RunKind::Call,
            source: Some(v1::Source::Release(v1::Release { package: "acme/spins".into(), release: "0.1.0".into(), card: card_digest, ..Default::default() })),
            entrypoint: "run".into(),
            payload: Some(v1::Json::parse("{}").unwrap()),
            ..Default::default()
        };
        let runs = spins.iter().map(|id| v1::RunRequest { id: id.clone(), spec: spec.clone() }).collect();
        host.machine().submit_batch(v1::RunBatch { runs, ..Default::default() }).await.unwrap();
        let until = std::time::Instant::now() + Duration::from_secs(30);
        let listed = |id: &str, there: fn(&v1::RunState) -> bool, machine: InProcessMachine| {
            let id = id.to_owned();
            async move {
                while !machine.runs(0, 100).await.unwrap().runs.iter().any(|run| run.id == id && there(run)) {
                    assert!(std::time::Instant::now() < until, "{id}: {:?}", machine.runs(0, 100).await.unwrap().runs);
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
            }
        };
        for id in &spins {
            listed(id, |run| run.state == "running", host.machine()).await;
        }
        let (mut project, token, _) = project(dir.path());
        project.ordinary = false;
        let view = dir.path().join("project");
        at(&mut project, &token, &view);
        let machine = host.machine().with_private(project.clone(), token.clone());
        send_own(&machine, &project, "waits").await;
        let mut events = machine.events("waits", 0).await.unwrap();
        while !matches!(events.next().await.unwrap().unwrap().event, v1::Event::State(run) if run.waiting.contains("CPU")) {}
        drop(events);
        let away = dir.path().join("away");
        std::fs::rename(&view, &away).unwrap();
        for id in &spins {
            host.machine().cancel(id).await.unwrap();
        }
        while !service.engine.is_away(Some(&project)) {
            assert!(std::time::Instant::now() < until, "it doesn't wait for its folder");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        std::fs::rename(&away, &view).unwrap();
        trapped(&machine, "waits").await;
        drop(service);
        stop(host);
    }

    /// One weightless `.wasm` run ended and one still runs; neither may keep the store from the next boot.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_machine_that_ran_wasm_packages_stops_and_boots_again() {
        let dir = tempfile::tempdir().unwrap();
        let home = Home::under(dir.path());
        home.open().unwrap();
        let mut config = ::api::config::Config::default();
        config.machine.root = Some(dir.path().join("machine-root"));
        config.machine.store = Some(dir.path().join("tensorfs-store"));
        config.machine.visible_devices = Some(String::new());
        let actor_public_key = MlDsa65Keypair::from_seed(&[14_u8; 32]).unwrap().verifying_key().actor_bytes();
        let opts = || LocalBootOptions {
            home: home.clone(),
            config: config.clone(),
            actor_public_key,
            enable_webrtc: false,
            enable_remote_listener: true,
            on_restart: None,
            on_idle_stop: None,
        };
        let host = InProcessMachine::boot_local(opts()).await.unwrap();
        let machine = host.machine();
        let (sha1, wasm1, card1_digest, card1) = stage_pkg("acme/ended", build_pkg("(unreachable)"));
        let w1_path = dir.path().join("ended.wasm");
        let c1_path = dir.path().join("ended.card.json");
        std::fs::write(&w1_path, &wasm1).unwrap();
        std::fs::write(&c1_path, &card1).unwrap();
        machine
            .put_objects(vec![
                (sha1, wasm1.len() as u64, w1_path),
                (card1_digest.clone(), card1.len() as u64, c1_path),
            ])
            .await
            .unwrap();
        machine
            .submit_batch(v1::RunBatch {
                runs: vec![v1::RunRequest {
                    id: "pkg-ended".into(),
                    spec: v1::RunSpec {
                        kind: v1::RunKind::Call,
                        source: Some(v1::Source::Release(v1::Release {
                            package: "acme/ended".into(),
                            release: "0.1.0".into(),
                            card: card1_digest,
                            ..Default::default()
                        })),
                        entrypoint: "run".into(),
                        payload: Some(v1::Json::parse("{}").unwrap()),
                        ..Default::default()
                    },
                }],
                ..Default::default()
            })
            .await
            .unwrap();
        let mut events = machine.events("pkg-ended", 0).await.unwrap();
        let mut ended = false;
        while let Some(event) = events.next().await {
            if matches!(event.unwrap().event, v1::Event::Outcome(_)) {
                ended = true;
                break;
            }
        }
        assert!(ended);

        // An open follower of its log, and another computer's connection that never signs in, don't keep it from stopping either.
        let _log = machine.follow_log("engine", 1, None).await.unwrap();
        host.create_pair_offer(v1::PairOfferRequest { tier: v1::PeerTier::Compute, ttl_secs: Some(300), machine_name: None }).unwrap();
        let port = host.reach().unwrap().rsplit(':').next().unwrap().parse().unwrap();
        let leaf = host.live().unwrap().identity.cert_der.to_vec();
        let _connection = crate::machine::probe::connect(port, &leaf).await.expect("the listener answers");

        // One that runs, and one the stop meets while it compiles, in a project. Each on its own: a computer with few cores runs one at a time.
        let slow_to_compile = "(i32.store (i32.const 0) (i32.add (i32.load (i32.const 0)) (i32.const 1)))".repeat(100_000);
        let (project, token, other) = project(dir.path());
        let mut held = None;
        let mut host = host;
        use v1::Priority::{Batch, Interactive};
        for (id, ahead, asked) in [("running", "", Batch), ("compiling", &*slow_to_compile, Interactive), ("silent", "", Batch)] {
            drop(held.take());
            let machine = host.machine().with_private(project.clone(), token.clone());
            let (sha, wasm, card_digest, card) = stage_pkg(&format!("acme/{id}"), build_pkg(&format!("{ahead} (loop $s (br $s))")));
            let (wasm_path, card_path) = (dir.path().join(format!("{id}.wasm")), dir.path().join(format!("{id}.card.json")));
            std::fs::write(&wasm_path, &wasm).unwrap();
            std::fs::write(&card_path, &card).unwrap();
            machine.put_objects(vec![(sha, wasm.len() as u64, wasm_path), (card_digest.clone(), card.len() as u64, card_path)]).await.unwrap();
            let spec = v1::RunSpec {
                kind: v1::RunKind::Call,
                source: Some(v1::Source::Release(v1::Release { package: format!("acme/{id}"), release: "0.1.0".into(), card: card_digest, ..Default::default() })),
                entrypoint: "run".into(),
                payload: Some(v1::Json::parse("{}").unwrap()),
                priority: asked,
                ..Default::default()
            };
            machine.submit_batch(v1::RunBatch { runs: vec![v1::RunRequest { id: id.into(), spec }], ..Default::default() }).await.unwrap();
            let mut events = machine.events(id, 0).await.unwrap();
            while !matches!(events.next().await.unwrap().unwrap().event, v1::Event::State(run) if run.state == "running") {}
            drop(events);
            let compiled = |host: &InProcessHost| host.live().unwrap().runs.service.pool().unwrap().wasm_packages().cached_count();
            // The first machine has compiled the one above too.
            while compiled(&host) < match id { "running" => 2, "silent" => 1, _ => 0 } {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }

            // Another program writes to the project's records as soon as it may, and goes on with that: the outcome is there (cl-1518).
            let other = other();
            assert!(other.execute_batch("BEGIN IMMEDIATE").is_err());
            let writes = std::thread::spawn(move || {
                let until = std::time::Instant::now() + Duration::from_secs(60);
                while other.execute_batch("BEGIN IMMEDIATE").is_err() {
                    assert!(std::time::Instant::now() < until, "the project's records are still held");
                    std::thread::sleep(Duration::from_millis(1));
                }
                other
            });
            // Its own thread: a stop that never ends fails this test instead of hanging it.
            let (stopped, stop) = std::sync::mpsc::channel();
            let stops = move || {
                std::thread::spawn(move || {
                    host.shutdown();
                    let _ = stopped.send(());
                });
                stop.recv_timeout(Duration::from_secs(60)).is_ok()
            };
            // The stop leaves what waits for a folder that doesn't answer (cl-1529).
            let ended = match id {
                "silent" => {
                    let marker = std::fs::read(project.view_root.join(v1::LOCAL_PRIVATE_MARKER)).unwrap();
                    let folder = crate::execution::tests::Silent::at(&project.view_root);
                    let (ended, waiting) = folder.during(stops);
                    folder.answers(waiting, &marker);
                    ended
                }
                _ => stops(),
            };
            assert!(ended, "the stop still waits for the store");
            held = Some(writes.join().unwrap());
            let until = std::time::Instant::now() + Duration::from_secs(10);
            host = loop {
                match InProcessMachine::boot_local(opts()).await {
                    // What waited for the folder is on its way out.
                    Err(_) if id == "silent" && std::time::Instant::now() < until => tokio::time::sleep(Duration::from_millis(20)).await,
                    booted => break booted.unwrap(),
                }
            };
            let mut events = host.machine().with_private(project.clone(), token.clone()).events(id, 0).await.unwrap();
            let ended = loop {
                if let v1::Event::Outcome(ended) = events.next().await.expect("its outcome is written").unwrap().event {
                    break ended;
                }
            };
            assert_eq!((ended.reason.unwrap().code.as_str(), ended.priority), ("machine_stopped", Some(asked)), "{id} went on until its fuel was gone");
        }
        host.shutdown();
    }

    #[tokio::test]
    async fn force_stop_wakes_and_joins_dispatch_and_shutdown_releases_locks_after_idle_mark() {
        let dir = tempfile::tempdir().unwrap();
        let home = Home::under(dir.path());
        home.open().unwrap();
        let root = dir.path().join("machine-root");
        let store_dir = dir.path().join("tensorfs-store");
        let mut config = ::api::config::Config::default();
        config.machine.root = Some(root.clone());
        config.machine.store = Some(store_dir);
        config.machine.visible_devices = Some(String::new());
        let key = MlDsa65Keypair::from_seed(&[13_u8; 32]).unwrap();
        let actor_public_key = key.verifying_key().actor_bytes();

        let host = InProcessMachine::boot_local(LocalBootOptions {
            home: home.clone(),
            config: config.clone(),
            actor_public_key,
            enable_webrtc: false,
            enable_remote_listener: false,
            on_restart: None,
            on_idle_stop: None,
        })
        .await
        .unwrap();

        // Simulate `drive_in_process` marking `stopped = true` synchronously before `shutdown()`
        // runs: `is_stopped()` immediately reads true, yet `shutdown()` MUST still join
        // `machine-dispatch` + `local-lifecycle` and release `agent.lock`/`owner.lock`/`store_claim`.
        host.stopped.store(true, Ordering::Release);
        assert!(host.is_stopped());

        // `agent.lock` is still held until full teardown finishes.
        let lock_path = root.join("var/lib/cozy/machine/agent.lock");
        assert!(
            LockFile::new(&lock_path).try_lock(LockKind::Exclusive).unwrap().is_none(),
            "agent.lock must stay held until shutdown() completes teardown"
        );

        let host_a = host.clone();
        let host_b = host.clone();
        let (a, b) = tokio::join!(
            tokio::task::spawn_blocking(move || host_a.shutdown()),
            tokio::task::spawn_blocking(move || host_b.shutdown()),
        );
        a.unwrap();
        b.unwrap();

        // After shutdown returns, dispatch + lifecycle threads are joined and `agent.lock` is free.
        assert!(host.lifecycle_thread.lock().unwrap().is_none());
        assert!(host.locks.lock().unwrap().is_none());
        assert!(
            LockFile::new(&lock_path).try_lock(LockKind::Exclusive).unwrap().is_some(),
            "agent.lock must be released after shutdown()"
        );
    }

    #[tokio::test]
    async fn repeated_in_process_boot_and_shutdown_joins_all_watchers_and_aligns_exit_wait() {
        let dir = tempfile::tempdir().unwrap();
        let home = Home::under(dir.path());
        home.open().unwrap();
        let root = dir.path().join("machine-root");
        let store_dir = dir.path().join("tensorfs-store");
        let mut config = ::api::config::Config::default();
        config.machine.root = Some(root.clone());
        config.machine.store = Some(store_dir);
        config.machine.visible_devices = Some(String::new());
        let key = MlDsa65Keypair::from_seed(&[17_u8; 32]).unwrap();
        let actor_public_key = key.verifying_key().actor_bytes();

        for cycle in 0..3 {
            let host = InProcessMachine::boot_local(LocalBootOptions {
                home: home.clone(),
                config: config.clone(),
                actor_public_key,
                enable_webrtc: false,
                enable_remote_listener: false,
                on_restart: None,
                on_idle_stop: None,
            })
            .await
            .unwrap_or_else(|e| panic!("cycle {cycle} boot_local failed: {e}"));

            let live = host.live().expect("in-process host live");
            let service = live.runs.service.clone();
            let pool = service.pool().expect("in-process pool configured");
            drop(live);

            let frame = host.machine().status().await.unwrap();
            assert_eq!(frame.node.phase, v1::NodePhase::Ready);

            host.shutdown();
            assert!(host.is_stopped());
            assert!(host.lifecycle_thread.lock().unwrap().is_none());
            assert!(host.locks.lock().unwrap().is_none());
            assert!(
                service.threads_joined(),
                "cycle {cycle}: dispatch and reclaim threads must be joined before releasing locks"
            );
            assert!(
                pool.watchers_joined(),
                "cycle {cycle}: pool background watcher threads must be joined on shutdown"
            );
            drop(service);
            drop(pool);

            // Verify both locks are immediately acquirable after shutdown.
            let agent_lock = root.join("var/lib/cozy/machine/agent.lock");
            assert!(
                LockFile::new(&agent_lock).try_lock(LockKind::Exclusive).unwrap().is_some(),
                "cycle {cycle}: agent.lock must be released"
            );
            let owner_lock = root.join("var/lib/cozy/engine/owner.lock");
            assert!(
                LockFile::new(&owner_lock).try_lock(LockKind::Exclusive).unwrap().is_some(),
                "cycle {cycle}: owner.lock must be released"
            );
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn in_process_log_layer_writes_daily_and_machine_logs_readable_via_read_log() {
        use tracing_subscriber::layer::SubscriberExt as _;

        let dir = tempfile::tempdir().unwrap();
        let home = Home::under(&dir.path().join("home"));
        home.open().unwrap();
        let root = dir.path().join("machine-root");
        let store_dir = dir.path().join("tensorfs-store");
        let mut config = ::api::config::Config::default();
        config.machine.root = Some(root.clone());
        config.machine.store = Some(store_dir);
        config.machine.visible_devices = Some(String::new());
        let key = MlDsa65Keypair::from_seed(&[19_u8; 32]).unwrap();
        let actor_public_key = key.verifying_key().actor_bytes();

        let logs_dir = root.join("var/lib/cozy/machine/logs");
        let layer = crate::config::log_layer(&logs_dir).expect("engine log_layer");
        let subscriber = tracing_subscriber::registry().with(layer);

        let host = InProcessMachine::boot_local(LocalBootOptions {
            home,
            config,
            actor_public_key,
            enable_webrtc: false,
            enable_remote_listener: false,
            on_restart: None,
            on_idle_stop: None,
        })
        .await
        .expect("boot_local");

        tracing::subscriber::with_default(subscriber, || {
            tracing::info!("in-process engine daily line");
            tracing::info!(target: crate::config::MACHINE, "in-process machine status line");
            tracing::info!(target: "calcifer::unrelated", "calcifer unrelated line");
            tracing::debug!("engine debug filtered out");
        });

        let raw = host
            .machine()
            .read_log("engine", 0, None)
            .await
            .expect("read_log(\"engine\") should read daily engine log");
        assert!(!raw.is_empty(), "in-process engine log must be non-empty");
        let text = String::from_utf8(raw).expect("utf-8 engine log");
        assert!(text.contains("in-process engine daily line"), "missing engine daily line: {text}");
        assert!(text.contains("in-process machine status line"), "missing machine line in daily log: {text}");
        assert!(!text.contains("calcifer unrelated line"), "unrelated target leaked into engine log: {text}");
        assert!(!text.contains("engine debug filtered out"), "debug level leaked into engine log: {text}");

        let machine_log = std::fs::read_to_string(logs_dir.join("machine.log")).expect("machine.log written");
        assert!(machine_log.contains("in-process machine status line"), "missing machine event in machine.log: {machine_log}");
        assert!(!machine_log.contains("in-process engine daily line"), "non-MACHINE event leaked into machine.log: {machine_log}");

        host.shutdown();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn boot_local_advertises_vault_sync_capability_only_when_enabled() {
        let dir = tempfile::tempdir().unwrap();
        let home = Home::under(&dir.path().join("home"));
        home.open().unwrap();
        let root = dir.path().join("machine-root");
        let store_dir = dir.path().join("tensorfs-store");
        let mut config = ::api::config::Config::default();
        config.machine.root = Some(root.clone());
        config.machine.store = Some(store_dir.clone());
        config.machine.visible_devices = Some(String::new());
        config.machine.vault_enabled = true;
        config.machine.vault_quota_bytes = Some(16 << 20);
        let key = MlDsa65Keypair::from_seed(&[23_u8; 32]).unwrap();
        let actor_public_key = key.verifying_key().actor_bytes();

        let host = InProcessMachine::boot_local(LocalBootOptions {
            home,
            config,
            actor_public_key,
            enable_webrtc: false,
            enable_remote_listener: false,
            on_restart: None,
            on_idle_stop: None,
        })
        .await
        .expect("boot_local with vault_enabled");

        let frame = host.machine().status().await.expect("status");
        assert!(frame.node.has_capability(api::machine::node_cap::VAULT_SYNC));
        assert!(root.join("var/lib/cozy/engine/vaults/vaults.sqlite3").is_file());
        assert!(!store_dir.join("vaults").exists());

        host.shutdown();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn boot_local_advertises_remote_artifacts_v1_and_leases_artifacts() {
        let dir = tempfile::tempdir().unwrap();
        let home = Home::under(&dir.path().join("home"));
        home.open().unwrap();
        let root = dir.path().join("machine-root");
        let store_dir = dir.path().join("tensorfs-store");
        let mut config = ::api::config::Config::default();
        config.machine.root = Some(root);
        config.machine.store = Some(store_dir);
        config.machine.visible_devices = Some(String::new());
        let key = MlDsa65Keypair::from_seed(&[29_u8; 32]).unwrap();
        let actor_public_key = key.verifying_key().actor_bytes();

        let host = InProcessMachine::boot_local(LocalBootOptions {
            home,
            config,
            actor_public_key,
            enable_webrtc: false,
            enable_remote_listener: false,
            on_restart: None,
            on_idle_stop: None,
        })
        .await
        .expect("boot_local");

        let machine = host.machine();
        let frame = machine.status().await.expect("status");
        assert!(
            frame
                .node
                .has_capability(v1::node_cap::REMOTE_ARTIFACTS_V1),
            "engine must advertise REMOTE_ARTIFACTS_V1"
        );

        let payload = b"in-process-remote-artifact-bytes";
        let file_path = dir.path().join("sample.bin");
        std::fs::write(&file_path, payload).unwrap();
        let hex = tensorfs::sha256::hex(&tensorfs::sha256::digest(payload));
        let digest = format!("sha256:{hex}");
        machine
            .put_objects(vec![(digest.clone(), payload.len() as u64, file_path)])
            .await
            .expect("put_objects");

        // Zero TTL must still be rejected.
        assert!(machine
            .lease_artifact(v1::ArtifactLeaseRequest {
                artifact: Some(format!("artifact:{digest}")),
                ttl_secs: Some(0),
                ..Default::default()
            })
            .await
            .is_err());

        // Owner decision (2026-12-16): Leases do not expire by TTL timers (`i64::MAX`); they
        // persist until explicitly released (`DELETE /v1/artifacts/lease/{id}`) or rental teardown.
        let lease = machine
            .lease_artifact(v1::ArtifactLeaseRequest {
                artifact: Some(format!("artifact:{digest}")),
                ttl_secs: Some(36_000),
                ..Default::default()
            })
            .await
            .expect("create lease");
        assert_eq!(lease.artifact, format!("artifact:{digest}"));
        assert_eq!(lease.digest, digest);
        assert_eq!(lease.length, payload.len() as u64);
        assert_eq!(lease.expires_at_ms, i64::MAX);

        // Extend lease by ID.
        let extended = machine
            .lease_artifact(v1::ArtifactLeaseRequest {
                lease_id: Some(lease.id.clone()),
                ttl_secs: Some(300),
                ..Default::default()
            })
            .await
            .expect("extend lease");
        assert_eq!(extended.id, lease.id);
        assert_eq!(extended.artifact, lease.artifact);
        assert_eq!(extended.expires_at_ms, i64::MAX);

        // Release lease early (and verify idempotent second delete).
        machine
            .release_artifact_lease(&lease.id)
            .await
            .expect("release lease");
        machine
            .release_artifact_lease(&lease.id)
            .await
            .expect("idempotent second release");

        // Extending a released lease must fail with not_found.
        assert!(machine
            .lease_artifact(v1::ArtifactLeaseRequest {
                lease_id: Some(lease.id),
                ttl_secs: Some(60),
                ..Default::default()
            })
            .await
            .is_err());

        host.shutdown();
    }

    #[tokio::test]
    async fn machine_trust_security_proofs_replay_owner_only_date_and_listener_gating() {
        use axum::{
            Router,
            body::Body,
            http::{Method, Request, StatusCode, header},
        };
        use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
        use http_body_util::BodyExt as _;
        use tower_service::Service;

        fn mint_cap(key: &MlDsa65Keypair, audience: &str, expires: u64) -> String {
            let grant = ::api::machine::capability::Grant {
                machine: audience.into(),
                action: ::api::machine::capability::MACHINE.into(),
                expires: expires as i64,
                ..Default::default()
            };
            format!("Cozy-Cap {}", ::api::machine::capability::mint(key, grant))
        }

        async fn call(
            app: &mut Router,
            method: Method,
            uri: &str,
            auth: Option<&str>,
            body: Vec<u8>,
        ) -> (StatusCode, axum::http::HeaderMap, serde_json::Value) {
            let mut builder = Request::builder().method(method).uri(uri);
            if let Some(auth) = auth {
                builder = builder.header(header::AUTHORIZATION, auth);
            }
            if !body.is_empty() {
                builder = builder.header(header::CONTENT_TYPE, "application/json");
            }
            let req = builder.body(Body::from(body)).unwrap();
            std::future::poll_fn(|cx| <Router as Service<Request<Body>>>::poll_ready(app, cx))
                .await
                .unwrap();
            let resp = <Router as Service<Request<Body>>>::call(app, req)
                .await
                .unwrap();
            let status = resp.status();
            let headers = resp.headers().clone();
            // Every response (200, 204, 401, 403, ...) must carry a valid RFC 7231 Date header.
            let date_hdr = headers
                .get(header::DATE)
                .and_then(|v| v.to_str().ok())
                .expect("every engine response must emit Date header");
            assert!(
                ::api::machine::capability::parse_http_date(date_hdr).is_some(),
                "Date header must be valid RFC 7231: {date_hdr}"
            );
            let bytes = resp.into_body().collect().await.unwrap().to_bytes();
            let json = if bytes.is_empty() {
                serde_json::Value::Null
            } else {
                serde_json::from_slice(&bytes).unwrap_or(serde_json::Value::Null)
            };
            (status, headers, json)
        }

        let dir = tempfile::tempdir().unwrap();
        let owner_a = MlDsa65Keypair::from_seed(&[31_u8; 32]).unwrap();
        let owner_b = MlDsa65Keypair::from_seed(&[32_u8; 32]).unwrap();
        let link_b = MlDsa65Keypair::from_seed(&[33_u8; 32]).unwrap();

        let write_owner = |home: &Home, key: &MlDsa65Keypair| {
            let pem = key.to_pkcs8_pem().unwrap();
            let path = home.owner_key();
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, pem.as_bytes()).unwrap();
        };

        let home_a = Home::under(&dir.path().join("home-a"));
        home_a.open().unwrap();
        write_owner(&home_a, &owner_a);
        let mut cfg_a = ::api::config::Config::default();
        cfg_a.machine.root = Some(dir.path().join("root-a"));
        cfg_a.machine.store = Some(dir.path().join("store-a"));
        cfg_a.machine.visible_devices = Some(String::new());
        // Even with listen_host = 0.0.0.0, zero peers & zero offers MUST bind no remote listener.
        cfg_a.machine.listen_host = Some("0.0.0.0".into());

        let host_a = InProcessMachine::boot_local(LocalBootOptions {
            home: home_a.clone(),
            config: cfg_a,
            actor_public_key: owner_a.verifying_key().actor_bytes(),
            enable_webrtc: false,
            enable_remote_listener: true,
            on_restart: None,
            on_idle_stop: None,
        })
        .await
        .expect("boot host_a");
        assert!(
            host_a.reach().is_none(),
            "listen_host alone must never open a remote listener when nobody is admitted"
        );

        let home_b = Home::under(&dir.path().join("home-b"));
        home_b.open().unwrap();
        write_owner(&home_b, &owner_b);
        let mut cfg_b = ::api::config::Config::default();
        cfg_b.machine.root = Some(dir.path().join("root-b"));
        cfg_b.machine.store = Some(dir.path().join("store-b"));
        cfg_b.machine.visible_devices = Some(String::new());
        cfg_b.machine.listen_host = None;
        cfg_b.machine.vault_enabled = true;
        cfg_b.machine.vault_quota_bytes = Some(16 << 20);

        let host_b = InProcessMachine::boot_local(LocalBootOptions {
            home: home_b.clone(),
            config: cfg_b,
            actor_public_key: owner_b.verifying_key().actor_bytes(),
            enable_webrtc: false,
            enable_remote_listener: true,
            on_restart: None,
            on_idle_stop: None,
        })
        .await
        .expect("boot host_b");
        assert!(host_b.reach().is_none());

        let fp_a = ::api::ids::Digest::from_bytes(host_a.cert_pin()).to_string();
        let fp_b = ::api::ids::Digest::from_bytes(host_b.cert_pin()).to_string();
        assert_ne!(fp_a, "local");
        assert_ne!(fp_b, "local");
        assert_ne!(fp_a, fp_b);
        assert_eq!(host_a.worker_id(), fp_a);
        assert_eq!(host_b.worker_id(), fp_b);

        let frame_a = host_a.machine().status().await.unwrap();
        assert!(
            frame_a
                .node
                .has_capability(v1::node_cap::FINGERPRINT_AUTH_V1),
            "home machine must advertise FINGERPRINT_AUTH_V1"
        );

        let live_a = host_a.live().unwrap();
        let mut app_a = crate::api::http::router(
            live_a.identity.clone(),
            live_a.runs.clone(),
        );
        drop(live_a);
        let live_b = host_b.live().unwrap();
        let mut app_b = crate::api::http::router(
            live_b.identity.clone(),
            live_b.runs.clone(),
        );
        drop(live_b);

        // 1. Unauthenticated /v1/status and /v1/health on home machine return 401 capability_absent + Date.
        let (st, _, body) = call(&mut app_a, Method::GET, "/v1/status", None, vec![]).await;
        assert_eq!(st, StatusCode::UNAUTHORIZED);
        assert_eq!(body["error"]["code"], "capability_absent");
        let (st, _, body) = call(&mut app_a, Method::GET, "/v1/health", None, vec![]).await;
        assert_eq!(st, StatusCode::UNAUTHORIZED);
        assert_eq!(body["error"]["code"], "capability_absent");

        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs();

        // 2. C2 Replay proof: cap minted for B (even signed by A's own owner key!) MUST fail at A.
        let cap_for_b_by_owner_a = mint_cap(&owner_a, &fp_b, now + 300);
        let (st, _, body) = call(
            &mut app_a,
            Method::GET,
            "/v1/status",
            Some(&cap_for_b_by_owner_a),
            vec![],
        )
        .await;
        assert_eq!(st, StatusCode::UNAUTHORIZED);
        assert_eq!(body["error"]["code"], "capability_invalid");

        let (st, _, body) = call(
            &mut app_a,
            Method::POST,
            "/v1/runs",
            Some(&cap_for_b_by_owner_a),
            serde_json::to_vec(&serde_json::json!({
                "id": "replay-update",
                "spec": {"kind": "update", "engine": {"version": "0.99.0"}}
            }))
            .unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::UNAUTHORIZED);
        assert_eq!(body["error"]["code"], "capability_invalid");

        // Literal "local" audience MUST be refused.
        let cap_literal_local = mint_cap(&owner_a, "local", now + 300);
        let (st, _, body) = call(
            &mut app_a,
            Method::GET,
            "/v1/status",
            Some(&cap_literal_local),
            vec![],
        )
        .await;
        assert_eq!(st, StatusCode::UNAUTHORIZED);
        assert_eq!(body["error"]["code"], "capability_invalid");

        // Expired (6 min ago) and too-far-ahead (> 600s) caps MUST return 401 capability_expired + Date.
        let cap_expired = mint_cap(&owner_a, &fp_a, now.saturating_sub(60));
        let (st, _, body) = call(
            &mut app_a,
            Method::GET,
            "/v1/status",
            Some(&cap_expired),
            vec![],
        )
        .await;
        assert_eq!(st, StatusCode::UNAUTHORIZED);
        assert_eq!(body["error"]["code"], "capability_expired");

        let cap_too_far = mint_cap(&owner_a, &fp_a, now + 900);
        let (st, _, body) = call(
            &mut app_a,
            Method::GET,
            "/v1/status",
            Some(&cap_too_far),
            vec![],
        )
        .await;
        assert_eq!(st, StatusCode::UNAUTHORIZED);
        assert_eq!(body["error"]["code"], "capability_expired");

        // Valid owner cap for A's fingerprint succeeds.
        let cap_owner_a = mint_cap(&owner_a, &fp_a, now + 300);
        let (st, _, _) = call(&mut app_a, Method::GET, "/v1/status", Some(&cap_owner_a), vec![]).await;
        assert_eq!(st, StatusCode::OK);

        // 3. Pairing offer opens listener on B; claim admits compute peer `link_b`.
        let offer = host_b
            .create_pair_offer(v1::PairOfferRequest {
                tier: v1::PeerTier::Compute,
                ttl_secs: Some(300),
                machine_name: Some("box-b".into()),
            })
            .expect("create_pair_offer");
        assert!(host_b.reach().is_some(), "offer must open remote listener");
        assert!(host_b.pairing_open_until_ms().is_some());
        let parsed = v1::pair::PairingToken::decode(&offer.token).unwrap();
        let secret_bytes = parsed.secret_bytes().unwrap();
        let claim_sig =
            v1::pair::sign_claim(&link_b, &parsed.worker_id, &parsed.fp, &secret_bytes);
        let claim_req = v1::PairClaimRequest {
            secret: parsed.secret.clone(),
            public_key: URL_SAFE_NO_PAD.encode(link_b.public_key()),
            device_name: "peer-a".into(),
            signature: claim_sig,
        };
        let (st, _, _) = call(
            &mut app_b,
            Method::POST,
            "/v1/pair/claim",
            None,
            serde_json::to_vec(&claim_req).unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::OK);

        // 4. Owner-only enforcement on B for admitted `compute` peer `link_b`.
        let cap_peer_b = mint_cap(&link_b, &fp_b, now + 300);
        let (st, _, _) = call(&mut app_b, Method::GET, "/v1/status", Some(&cap_peer_b), vec![]).await;
        assert_eq!(st, StatusCode::OK);

        let (st, _, body) = call(
            &mut app_b,
            Method::POST,
            "/v1/runs",
            Some(&cap_peer_b),
            serde_json::to_vec(&serde_json::json!({
                "id": "peer-release-update",
                "spec": {"kind": "update", "engine": {"version": "0.99.0"}}
            }))
            .unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::FORBIDDEN);
        assert_eq!(body["error"]["code"], "update_owner_only");

        let (st, _, body) = call(
            &mut app_b,
            Method::POST,
            "/v1/models/remove",
            Some(&cap_peer_b),
            serde_json::to_vec(&serde_json::json!({"repository": "org/model"})).unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::FORBIDDEN);
        assert_eq!(body["error"]["code"], "model_remove_owner_only");

        let (st, _, body) = call(
            &mut app_b,
            Method::GET,
            "/v1/logs/engine",
            Some(&cap_peer_b),
            vec![],
        )
        .await;
        assert_eq!(st, StatusCode::FORBIDDEN);
        assert_eq!(body["error"]["code"], "log_owner_only");

        let (st, _, body) = call(
            &mut app_b,
            Method::POST,
            "/v1/keepalive",
            Some(&cap_peer_b),
            vec![],
        )
        .await;
        assert_eq!(st, StatusCode::FORBIDDEN);
        assert_eq!(body["error"]["code"], "keepalive_owner_only");

        let (st, _, body) = call(
            &mut app_b,
            Method::POST,
            "/v1/pair/offer",
            Some(&cap_peer_b),
            b"{}".to_vec(),
        )
        .await;
        assert_eq!(st, StatusCode::FORBIDDEN);
        assert_eq!(body["error"]["code"], "pair_owner_only");

        let (st, _, body) = call(
            &mut app_b,
            Method::POST,
            "/v1/project-gone/proj-1",
            Some(&cap_peer_b),
            vec![],
        )
        .await;
        assert_eq!(st, StatusCode::FORBIDDEN);
        assert_eq!(body["error"]["code"], "project_owner_only");

        let (st, _, body) = call(
            &mut app_b,
            Method::GET,
            "/v1/vaults",
            Some(&cap_peer_b),
            vec![],
        )
        .await;
        assert_eq!(st, StatusCode::FORBIDDEN);
        assert_eq!(body["error"]["code"], "vault_tier_required");

        // Owner on B still succeeds on /v1/vaults (owner is its own role, not VaultPeer).
        let cap_owner_b = mint_cap(&owner_b, &fp_b, now + 300);
        let (st, _, _) = call(
            &mut app_b,
            Method::GET,
            "/v1/vaults",
            Some(&cap_owner_b),
            vec![],
        )
        .await;
        assert_eq!(st, StatusCode::OK);

        // 5. Peer self-leave via POST /v1/pair/leave revokes its access immediately.
        let (st, _, _) = call(
            &mut app_b,
            Method::POST,
            "/v1/pair/leave",
            Some(&cap_peer_b),
            vec![],
        )
        .await;
        assert_eq!(st, StatusCode::NO_CONTENT);
        let (st, _, body) = call(&mut app_b, Method::GET, "/v1/status", Some(&cap_peer_b), vec![]).await;
        assert_eq!(st, StatusCode::UNAUTHORIZED);
        assert_eq!(body["error"]["code"], "capability_invalid");

        // 6. Re-pair and verify host_b.unshare closes remote listener and revokes peer.
        let offer2 = host_b
            .create_pair_offer(v1::PairOfferRequest {
                tier: v1::PeerTier::Compute,
                ttl_secs: Some(300),
                machine_name: Some("box-b".into()),
            })
            .expect("offer2");
        assert!(
            host_b.reach().is_some(),
            "reach must be Some right after offer2 (reach_addresses={:?}, authorized={}, active={})",
            host_b.reach_addresses(),
            crate::machine::grant::authorized(&home_b),
            host_b.live().is_some_and(|l| l.identity.pairing.has_active()),
        );
        let parsed2 = v1::pair::PairingToken::decode(&offer2.token).unwrap();
        let secret2 = parsed2.secret_bytes().unwrap();
        let claim2 = v1::PairClaimRequest {
            secret: parsed2.secret.clone(),
            public_key: URL_SAFE_NO_PAD.encode(link_b.public_key()),
            device_name: "peer-a-2".into(),
            signature: v1::pair::sign_claim(&link_b, &parsed2.worker_id, &parsed2.fp, &secret2),
        };
        let (st, _, _) = call(
            &mut app_b,
            Method::POST,
            "/v1/pair/claim",
            None,
            serde_json::to_vec(&claim2).unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert!(
            host_b.reach().is_some(),
            "reach must be Some right after claim2 (reach_addresses={:?}, authorized={}, active={}, is_stopped={})",
            host_b.reach_addresses(),
            crate::machine::grant::authorized(&home_b),
            host_b.live().is_some_and(|l| l.identity.pairing.has_active()),
            host_b.is_stopped(),
        );

        // A paired computer keeps its connection while the list of them can't be read.
        let peers = crate::machine::grant::peers_file(&home_b);
        let kept = std::fs::read(&peers).unwrap();
        // Replaced whole, as Cozy writes it: the machine would read a file being rewritten as an empty list, which admits nobody.
        platform::durable::replace(&peers, b"[{", 0o600).unwrap();
        host_b.sync_remote_listener().unwrap();
        assert!(host_b.reach().is_some(), "an unreadable list must not close the remote listener");
        std::fs::write(&peers, kept).unwrap();

        assert!(host_b.unshare("peer-a-2").unwrap());
        assert!(
            host_b.reach().is_none(),
            "unsharing last peer must close remote listener immediately"
        );
        let (st, _, body) = call(&mut app_b, Method::GET, "/v1/status", Some(&cap_peer_b), vec![]).await;
        assert_eq!(st, StatusCode::UNAUTHORIZED);
        assert_eq!(body["error"]["code"], "capability_invalid");

        drop(app_a);
        drop(app_b);
        host_a.shutdown();
        host_b.shutdown();
    }
}
