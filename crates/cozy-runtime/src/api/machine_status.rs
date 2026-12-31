//! Status (G/API.md, D2). Anyone who reaches the machine gets one identity frame with the sealed
//! readiness receipt; a machine-scope cap gets the whole picture, sent again whenever it changes.
//! An open stream is not activity: only `keepalive` resets the idle deadline, once.
use super::{auth::VerifiedActor, http::blocking, v1, MachineIdentity};
use crate::runs::Runs;
use api::error::Error;
use std::{
    sync::{Arc, Mutex, Weak},
    time::Duration,
};
use futures_util::Stream;

/// While something goes (a run, an operation, an update, the boot, a stuck process), how often the picture is read again:
/// progress moves with no event of its own.
const BUSY_LOOK: Duration = Duration::from_secs(1);
/// With nothing going, the picture is read again on an event (`activity::status_changed`), or after this: other
/// programs' use of the disk, a display plugged in and kernels' verdicts written elsewhere have no event.
const IDLE_LOOK: Duration = Duration::from_secs(30);

/// Nothing in it moves on its own. (Only governs Status stream watch cadence; never affects the rental idle timer.)
fn idle(frame: &v1::StatusFrame) -> bool {
    frame.runs.is_empty()
        && frame.activity.is_empty()
        && !frame.ahead.iter().any(|item| {
            item.readiness.as_ref().is_some_and(|r| {
                matches!(
                    r.stage.as_str(),
                    "planning" | "installing" | "downloading" | "staging" | "loading"
                )
            })
        })
        && frame.update.is_none()
        && frame.node.phase == v1::NodePhase::Ready
        && frame.node.stuck.is_empty()
}

enum WatchTarget {
    Strong(Arc<MachineIdentity>, Arc<Runs>),
    Weak(Weak<MachineIdentity>, Weak<Runs>),
}

impl WatchTarget {
    fn upgrade(&self) -> Option<(Arc<MachineIdentity>, Arc<Runs>)> {
        match self {
            Self::Strong(identity, runs) => Some((identity.clone(), runs.clone())),
            Self::Weak(identity, runs) => Some((identity.upgrade()?, runs.upgrade()?)),
        }
    }
}

/// A Status stream's place: what it last sent, and what it waits on.
struct Watching {
    target: WatchTarget,
    actor: VerifiedActor,
    private: Option<api::machine::LocalPrivateStorage>,
    vault_scope: Option<String>,
    read: Arc<Mutex<Option<((u64, (u64, u64)), Held)>>>,
    changes: tokio::sync::watch::Receiver<u64>,
    last: Option<v1::StatusFrame>,
    looked: bool,
    /// `machine.log` as last read, and its files' lengths and times then (cl-1012).
    machine_log: Option<String>,
    machine_log_seen: Option<LogStamp>,
}

/// The whole picture, sent again whenever it changes, until the caller leaves: read each `BUSY_LOOK` while something
/// goes, else on the next event or after `IDLE_LOOK`. What the engine records (runs, environments, the warm set,
/// models) is read again only after engine activity, or once the store's models are others (`held_models::news`: one fetched ahead is no
/// activity, and its disk's free space is read each time); each look otherwise reads what the process holds in memory and the
/// disk's free space. Every read is on the blocking pool: a disk the machine's run saturates slows its Status, never
/// the API's own threads.
pub(crate) fn watch(
    identity: Arc<MachineIdentity>,
    runs: Arc<Runs>,
    actor: VerifiedActor,
) -> impl Stream<Item = Result<v1::StatusFrame, Error>> + Send {
    watch_with(WatchTarget::Strong(identity, runs), actor)
}

/// As [`watch`], holding only weak references between frames so an in-process status watcher
/// never keeps `Store` / `OwnerLock` alive past `InProcessHost::shutdown`.
pub(crate) fn watch_weak(
    identity: Weak<MachineIdentity>,
    runs: Weak<Runs>,
    actor: VerifiedActor,
) -> impl Stream<Item = Result<v1::StatusFrame, Error>> + Send {
    watch_with(WatchTarget::Weak(identity, runs), actor)
}

fn watch_with(
    target: WatchTarget,
    actor: VerifiedActor,
) -> impl Stream<Item = Result<v1::StatusFrame, Error>> + Send {
    let watching = Watching {
        target,
        actor,
        private: crate::private_io::current(),
        vault_scope: crate::sealed_vault::current_scope(),
        read: Arc::default(),
        changes: crate::activity::status_changes(),
        last: None,
        looked: false,
        machine_log: None,
        machine_log_seen: None,
    };
    futures_util::stream::unfold(watching, |mut watching| async move {
        loop {
            if watching.looked {
                match watching.last.as_ref().is_some_and(idle) {
                    false => tokio::time::sleep(BUSY_LOOK).await,
                    true => tokio::select! {
                        _ = watching.changes.changed() => {}
                        () = tokio::time::sleep(IDLE_LOOK) => {}
                    },
                }
            }
            watching.looked = true;
            // Seen before the read: a change while it reads is read again.
            watching.changes.borrow_and_update();
            let Some((identity, runs)) = watching.target.upgrade() else {
                return None;
            };
            let looked = look(&identity, &runs, &watching).await;
            let log_read = identity
                .authority
                .keys
                .owns(&watching.actor.public_key)
                .then(|| (identity.logs.clone(), watching.machine_log_seen));
            drop((identity, runs));
            if let Some((logs, seen)) = log_read {
                if let Ok((seen, read)) = tokio::task::spawn_blocking(move || machine_log(&logs, seen)).await {
                    watching.machine_log_seen = seen;
                    if let Some(read) = read {
                        watching.machine_log = Some(read);
                    }
                }
            }
            match looked.map(|next| v1::StatusFrame { machine_log: watching.machine_log.clone(), ..next }) {
                Ok(next) if watching.last.as_ref().is_some_and(|last| !changed(last, &next)) => {}
                Ok(next) => {
                    // The queue, the times and the machine's log go again only when they changed: absent, they stand as last sent.
                    let mut sent = next.clone();
                    if let Some(last) = &watching.last {
                        if last.queue == next.queue {
                            sent.queue = None;
                        }
                        if last.times == next.times {
                            sent.times = None;
                        }
                        if last.machine_log == next.machine_log {
                            sent.machine_log = None;
                        }
                    }
                    watching.last = Some(next);
                    return Some((Ok(sent), watching));
                }
                Err(error) => return Some((Err(error), watching)),
            }
        }
    })
}

/// `machine.log`'s and `machine.log.1`'s lengths and modification times.
type LogStamp = [(u64, Option<std::time::SystemTime>); 2];

/// The newest of the machine's own lines (`config::MACHINE`), read again only once its files changed since `seen`: a
/// stat a look, nothing while it stays as it was.
fn machine_log(dir: &std::path::Path, seen: Option<LogStamp>) -> (Option<LogStamp>, Option<String>) {
    let stamp = |name: &str| {
        std::fs::metadata(dir.join(name)).map_or((0, None), |meta| (meta.len(), meta.modified().ok()))
    };
    let now = [stamp("machine.log"), stamp("machine.log.1")];
    if seen == Some(now) || now == [(0, None), (0, None)] {
        return (Some(now), None);
    }
    let log = platform::tail::Log::rotated(dir.to_owned(), "machine.log");
    match log.read(platform::tail::Start::Last(api::machine::MACHINE_LOG_LINES)) {
        Ok(text) => (Some(now), Some(api::machine::log_tail(&text, 0, api::machine::MACHINE_LOG_BYTES).to_owned())),
        Err(_) => (seen, None),
    }
}

/// One read of the whole picture.
async fn look(
    identity: &Arc<MachineIdentity>,
    runs: &Arc<Runs>,
    watching: &Watching,
) -> Result<v1::StatusFrame, Error> {
    let (identity, runs, read, actor) = (
        identity.clone(),
        runs.clone(),
        watching.read.clone(),
        watching.actor,
    );
    crate::sealed_vault::in_optional_scope(
        watching.vault_scope.clone(),
        crate::private_io::request_optional(watching.private.clone(), async move {
            if let Some(scope) = crate::private_io::current() {
                tokio::task::spawn_blocking(move || crate::private_io::resolve(&scope)).await
                    .map_err(|_| Error::unavailable("private_storage_stopped", "private workspace verification stopped"))?
                    .map_err(|_| Error::forbidden("private_storage_locked", "the private project is locked"))?;
            }
            // Read before the records: activity meanwhile is read again at the next look. Observations count: a queued root's
            // `bytes_left` is its weights' progress (cl-1185).
            let epoch = blocking(&runs, |runs| Ok((runs.service.engine.observed_epoch(), crate::held_models::news(runs.service.engine.store.root())))).await?;
            let kept = read.lock().unwrap().clone();
            let held = match kept.filter(|(at, _)| *at == epoch) {
                Some((_, held)) => held,
                None => {
                    let held = held_now(&identity, &runs, actor).await?;
                    *read.lock().unwrap() = Some((epoch, held.clone()));
                    held
                }
            };
            pictured(identity, &runs, held, actor).await
        }),
    ).await
}

/// Disk use moves all the time; it alone is news once it moved by a hundredth of the disk, or by as much as a model that a render
/// waits for may lack. What models may take of it is news at once: a render waits for that too (cl-1762).
/// Page accounting moves with every allocation: never news alone.
fn changed(last: &v1::StatusFrame, next: &v1::StatusFrame) -> bool {
    let moved = match (&last.disk, &next.disk) {
        (Some(a), Some(b)) => {
            let by = (a.free_bytes.abs_diff(b.free_bytes)).max(a.reclaimable_bytes.abs_diff(b.reclaimable_bytes)).max(a.reserve_bytes.abs_diff(b.reserve_bytes));
            by >= (b.total_bytes / 100).min(::api::room::LARGE) || a.budget_bytes != b.budget_bytes
        }
        (a, b) => a != b,
    };
    let still = |frame: &v1::StatusFrame| v1::StatusFrame {
        disk: None,
        gpus: frame.gpus.iter().map(|gpu| v1::Gpu { memory: None, ..gpu.clone() }).collect(),
        ..frame.clone()
    };
    moved || still(last) != still(next)
}

pub(super) fn identity_frame(identity: &MachineIdentity) -> v1::StatusFrame {
    let mut capabilities = vec![
        v1::node_cap::CARRIED_OBJECTS.into(),
        v1::node_cap::OBJECTS_BATCH.into(),
        v1::node_cap::REMOTE_ARTIFACTS_V1.into(),
        v1::node_cap::FINGERPRINT_AUTH_V1.into(),
        v1::node_cap::SEALED_VAULT_V1.into(),
        v1::node_cap::PACKAGE_V1.into(),
        v1::node_cap::PRIORITIES_V1.into(),
    ];
    capabilities.push(match identity.updates.fixed() {
        true => v1::node_cap::FIXED_BUILD.into(),
        false => v1::node_cap::RC_BUILDS_V1.into(),
    });
    if identity.vault_store.is_some() && identity.lifecycle.is_local() {
        capabilities.push(v1::node_cap::VAULT_SYNC.into());
    }
    v1::StatusFrame {
        node: v1::NodeStatus {
            protocol_version: v1::NODE_PROTOCOL_VERSION,
            worker_id: identity.authority.worker_id.clone(),
            version: ::api::version().into(),
            commit: api::commit().into(),
            dev: identity.updates.dev(),
            capabilities,
            executor_backend: crate::native_executor::status_executor_backend().into(),
            engine_sha256: identity.updates.engine_digest(),
            executor_sha256: identity.updates.engine_digest(),
            ..Default::default()
        },
        boot_id: identity.authority.boot_id.clone(),
        workload_key: crate::hub::workload_key().thumbprint().into(),
        // A rental on which nothing can run is never ready, so its Hub doesn't accept it, and nobody pays for it (th-482).
        receipt: identity.readiness.facts().filter(|_| identity.broken.is_none() || !identity.authority.rental).unwrap_or_default(),
        reach_addresses: identity.reach_addresses.read().unwrap().clone(),
        swap: Some(crate::sealed_vault::swap()),
        ..Default::default()
    }
}

/// What the engine records for the caller: its live runs, environments, warm set and models.
#[derive(Clone)]
pub(crate) struct Held {
    runs: Vec<v1::RunState>,
    environments: Vec<v1::Environment>,
    warm: Vec<v1::WarmItem>,
    models: crate::held_models::Listing,
    /// Each GPU's page accounting by UUID.
    memory: std::collections::BTreeMap<String, v1::GpuMemory>,
    /// GPUs out of service by the stuck pid holding them.
    lost: std::collections::BTreeMap<u32, crate::gpu_service::Lost>,
    /// Why each GPU out of service is, by UUID.
    out: std::collections::BTreeMap<String, String>,
    /// Every root not ended, as the caller reads it, and each function's times (cl-967).
    pub(crate) queue: Vec<v1::Queued>,
    times: Vec<v1::Timed>,
    link: f64,
    drive: Option<f64>,
    serving: u32,
    nvlink: bool,
    interconnect: Option<v1::InterconnectClass>,
    files_memory: Option<u64>,
    /// The caller's lists' runs (`ahead`), never among `runs`: their states, and their downloads in its activity.
    ahead: Vec<v1::RunState>,
}

/// `StatusFrame::files_memory_bytes`.
fn files_memory(service: &crate::service::Service) -> Option<u64> {
    service.engine.sealed_vault()?;
    service.pool().map(|pool| pool.files_room())
}

async fn held_now(identity: &Arc<MachineIdentity>, runs: &Arc<Runs>, actor: VerifiedActor) -> Result<Held, Error> {
    let identity_limit = identity.gpus.iter()
        .find_map(|g| crate::gpu_service::effective_memory_limit(identity.gpu_memory_limit, g.memory_bytes))
        .unwrap_or(0);
    blocking(runs, move |runs| held_by(runs, actor, identity_limit)).await
}

/// Everybody's Status waits for no project's folder; a project's own request may ask its own.
pub(crate) fn held_by(runs: &Arc<Runs>, actor: VerifiedActor, identity_limit: u64) -> Result<Held, Error> {
    let read = || read_held(runs, actor, identity_limit);
    match crate::private_io::current() {
        None => crate::private_journal::for_all(read),
        Some(_) => read(),
    }
}

fn read_held(runs: &Arc<Runs>, actor: VerifiedActor, identity_limit: u64) -> Result<Held, Error> {
    let service = &runs.service;
    let machine = service.publisher().map(|publisher| publisher.machine().clone());
    let reader = crate::runs::actor_id(actor);
    let sealed_unavailable = service.engine.sealed_vault().is_some_and(|v| {
        crate::sealed_vault::current_scope()
            .is_none_or(|scope| !v.is_scope_accessible(&scope, &reader))
    });
    if sealed_unavailable {
        return Ok(Held {
            queue: Vec::new(),
            times: Vec::new(),
            link: crate::estimate::link(service),
            drive: crate::estimate::drive(service),
            serving: service.pool().map_or(0, |pool| pool.serving_width() as u32),
            nvlink: service.pool().is_some_and(|pool| pool.hardware_class().1),
            interconnect: service.pool().map(|pool| pool.interconnect()),
            files_memory: files_memory(service),
            ahead: Vec::new(),
            runs: Vec::new(),
            environments: Vec::new(),
            warm: Vec::new(),
            models: crate::held_models::listing(&service.engine.store, machine.as_ref()),
            memory: runs.memory(),
            lost: runs.lost(),
            out: runs.out_of_service(),
        });
    }
    let problem = |error: std::io::Error| Error::internal("status_unreadable", error.to_string());
    let roots = crate::estimate::roots(service).map_err(problem)?;
    let busy = roots.iter().any(|root| !crate::ahead::hidden(&root.caller_id));
    let queue = (roots.into_iter())
        .map(|root| {
            let own = root.actor == reader;
            v1::Queued {
                run: match actor.owner || own {
                    true => root.caller_id,
                    false => String::new(),
                },
                own,
                ..root.queued
            }
        })
        .collect();
    let memory_limit_bytes = service
        .pool()
        .map(|pool| pool.memory_limit_bytes())
        .unwrap_or(identity_limit);
    let mut times = service.engine.all_run_times(api::estimate::HISTORY, memory_limit_bytes).map_err(problem)?;
    // What each function's newest run here read, and of it what isn't here now (cl-967).
    for (function, read) in service.engine.function_reads().map_err(problem)? {
        let said = crate::access::said(&service.engine.store, &read, machine.as_ref());
        let at = match times.iter().position(|timed| timed.function == function) {
            Some(at) => at,
            None => {
                times.push(v1::Timed { function, ..Default::default() });
                times.len() - 1
            }
        };
        times[at].reads.push(said);
    }
    Ok(Held {
        queue,
        times,
        link: crate::estimate::link(service),
        drive: crate::estimate::drive(service),
        serving: service.pool().map_or(0, |pool| pool.serving_width() as u32),
        nvlink: service.pool().is_some_and(|pool| pool.hardware_class().1),
        interconnect: service.pool().map(|pool| pool.interconnect()),
        files_memory: files_memory(service),
        ahead: {
            let listed = crate::ahead::listed(&reader);
            let mut states = listed.iter().filter_map(|id| runs.listed_state(actor, id).ok()).collect();
            crate::ahead::planning(&listed, &mut states);
            crate::ahead::readiness(service.pool().as_deref(), &reader, crate::ahead::standing(&service.engine.store, busy, states))
        },
        runs: runs.live(actor)?,
        environments: runs.environments(actor)?,
        warm: runs.warm(actor)?,
        models: crate::held_models::listing(&service.engine.store, machine.as_ref()),
        memory: runs.memory(),
        lost: runs.lost(),
        out: runs.out_of_service(),
    })
}

pub(crate) async fn frame(
    identity: &Arc<MachineIdentity>,
    runs: &Arc<Runs>,
    actor: VerifiedActor,
) -> Result<v1::StatusFrame, Error> {
    pictured(
        identity.clone(),
        runs,
        held_now(identity, runs, actor).await?,
        actor,
    )
    .await
}

/// `picture` on the blocking pool: it reads the disk (the store's space, the installed software,
/// the kernels' verdicts) and `/proc`.
async fn pictured(
    identity: Arc<MachineIdentity>,
    runs: &Arc<Runs>,
    held: Held,
    actor: VerifiedActor,
) -> Result<v1::StatusFrame, Error> {
    blocking(runs, move |runs| {
        let pool = runs.service.pool();
        let resident = pool.as_deref().map(|pool| pool.resident()).unwrap_or_default();
        let overlays = pool
            .as_deref()
            .map(|pool| pool.gpu_status_overlays())
            .unwrap_or_default();
        crate::reclaim::seen_cut(runs.service.engine.store.cut().unwrap_or(0));
        let mut frame = picture(&identity, held, resident, &overlays);
        frame.finished = crate::activity::finished(actor.owns_machine);
        frame.node.keeps_projects = runs.service.engine.sealed_vault().is_some_and(|vault| vault.keeps());
        if let Some((sha256, schema_hash)) = pool.as_deref().map(|pool| pool.sidecar_identity()) {
            frame.node.sidecar_sha256 = sha256;
            frame.node.sidecar_schema_hash = schema_hash;
        }
        if let Some(vault) = runs.service.engine.sealed_vault() {
            frame.vault_scopes = vault.scope_statuses();
        }
        if actor.owns_machine && identity.updates.accepts_source() {
            apply_remote_build_fields(
                &mut frame.node,
                || identity.updates.engine_digest(),
            );
        }
        Ok(frame)
    })
    .await
}

/// Populates owner-only remote-build status fields (`REMOTE_BUILD` capability, `engine_sha256`,
/// and `executor_sha256`). Since the runtime ships embedded inside `cozy` (`cl-1359`),
/// `executor_sha256` always equals `engine_sha256`.
fn apply_remote_build_fields(
    node: &mut v1::NodeStatus,
    engine_digest: impl FnOnce() -> String,
) {
    node.capabilities.push(v1::node_cap::REMOTE_BUILD.into());
    let digest = engine_digest();
    node.engine_sha256 = digest.clone();
    if !digest.is_empty() {
        node.executor_sha256 = digest;
    }
}

/// Whether a GPU drives a display, read strictly from the non-blocking background NVML snapshot
/// cache (`cl-1435`) so a wedged NVIDIA driver can never stall `/v1/status`.
fn drives_display(uuid: &str) -> bool {
    platform::gpu::cached_display_active(uuid).unwrap_or(false)
}

/// This host's distribution and kernel major.minor (`Ubuntu 24.04 (6.8)`), never a build string, and the memory it may use: read once.
fn host() -> &'static (String, u64) {
    static HOST: std::sync::OnceLock<(String, u64)> = std::sync::OnceLock::new();
    HOST.get_or_init(|| {
        let release = std::fs::read_to_string("/etc/os-release").unwrap_or_default();
        let field = |key: &str| {
            release.lines().find_map(|line| line.strip_prefix(key)?.strip_prefix('=')).map(|v| v.trim_matches('"').to_owned()).unwrap_or_default()
        };
        let kernel = std::fs::read_to_string("/proc/sys/kernel/osrelease").unwrap_or_default();
        let kernel: Vec<&str> = kernel.trim().split(['.', '-']).take(2).collect();
        let distribution = format!("{} {}", field("NAME"), field("VERSION_ID")).trim().to_owned();
        let os = match (distribution.is_empty(), kernel.len() == 2) {
            (false, true) => format!("{distribution} ({}.{})", kernel[0], kernel[1]),
            (false, false) => distribution,
            (true, true) => format!("{} {}.{}", std::env::consts::OS, kernel[0], kernel[1]),
            (true, false) => String::new(),
        };
        let os: String = os.chars().filter(|c| c.is_ascii_alphanumeric() || " ._()+/-".contains(*c)).take(64).collect();
        (os, platform::contain::host_memory::computer().unwrap_or(0))
    })
}

fn apply_gpu_overlay(gpu: &mut v1::Gpu, overlay: Option<&crate::scheduler::types::GpuStatusOverlay>) {
    gpu.tier1_capable = overlay.is_some_and(|o| o.tier1_capable);
    gpu.tier2_yield_eta_ms = overlay.and_then(|o| o.tier2_yield_eta_ms);
    gpu.residency = overlay.map(|o| v1::GpuResidencySummary {
        nvml_free_bytes: o.nvml_free_bytes,
        varena_reclaimable_bytes: o.varena_reclaimable_bytes,
        varena_pinned_bytes: o.varena_pinned_bytes,
        nccl_comm_bytes: o.nccl_comm_bytes,
        warm_models: o.warm_models.clone(),
    });
}

fn picture(
    identity: &MachineIdentity,
    held: Held,
    resident: Vec<v1::Resident>,
    overlays: &std::collections::BTreeMap<executor_api::PhysicalGpuId, crate::scheduler::types::GpuStatusOverlay>,
) -> v1::StatusFrame {
    let Held { runs, environments, warm, models, mut memory, lost, mut out, queue, times, link, drive, serving, nvlink, interconnect, files_memory, mut ahead } = held;
    let (updates, lifecycle) = (&identity.updates, &identity.lifecycle);
    let activity = crate::activity::listed(|id| runs.iter().any(|run| run.id == id) || ahead.iter().any(|own| own.id == id));
    crate::ahead::progress(&mut ahead, &activity);
    let mut base = identity_frame(identity);
    if identity.webrtc_bound.is_some() {
        base.node.capabilities.push(v1::node_cap::WEBRTC_PLAYER.into());
    }
    base.node.ssh_sessions = crate::machine::ssh::sessions();
    base.node.phase = match (lifecycle.gives_up_its_rental(), identity.readiness.proved()) {
        (true, _) => v1::NodePhase::Releasing,
        (false, false) => v1::NodePhase::Booting,
        (false, true) => v1::NodePhase::Ready,
    };
    base.node.platform = format!("{}/{}", std::env::consts::OS, std::env::consts::ARCH);
    base.node.os_release = host().0.clone();
    base.node.memory_bytes = host().1;
    base.node.started_at_ms = identity.started_at_ms as i64;
    base.node.models_bytes = models.bytes;
    base.node.mode = identity.mode.into();
    base.node.driver_floor = match identity.gpus.is_empty() {
        true => String::new(),
        false => platform::gpu::DRIVER_FLOOR.into(),
    };
    base.node.gpu_problems = identity.gpu_problems.clone();
    base.node.stuck = platform::contain::stuck()
        .into_iter()
        .map(|s| {
            let gpus = lost.get(&s.pid).map(|l| l.gpus.clone()).unwrap_or_default();
            v1::StuckProcess {
                pid: s.pid,
                command: s.command,
                wchan: s.wchan,
                since_unix_ms: s.since_unix_ms,
                resident_bytes: s.resident_bytes,
                gpu_bytes: gpus.iter().map(|(_, bytes)| bytes).sum(),
                gpus: gpus.into_iter().map(|(gpu, _)| gpu).collect(),
            }
        })
        .chain(identity.stuck.now().iter().map(|s| v1::StuckProcess {
            pid: s.birth.pid,
            command: ::api::machine::STUCK_ENGINE.into(),
            wchan: s.wchan(),
            since_unix_ms: s.killed_unix_ms,
            ..Default::default()
        }))
        .collect();
    base.node.heat = crate::slowed::heat();
    base.node.resident = resident;
    v1::StatusFrame {
        idle_deadline_unix_ms: lifecycle.deadline_ms(),
        kept_alive_unix_ms: lifecycle.kept_alive_ms(),
        runs,
        activity,
        update: updates.current().map(|update| super::machine_update::state(&update.operation, &update)),
        gpus: identity
            .gpus
            .iter()
            .map(|g| {
                let mut row = v1::Gpu {
                    index: g.device_index,
                    name: g.device_name.clone(),
                    uuid: g.device_uuid.clone(),
                    pci_bus_id: g.pci_bus_id.clone(),
                    memory_bytes: g.memory_bytes,
                    driver: g.driver_version.clone(),
                    family: match g.compute_cap.as_str() {
                        "" => String::new(),
                        cc => crate::precision::Gpus::of(&[cc]).name,
                    },
                    memory_class: g.memory_class.clone(),
                    memory_limit_bytes: crate::gpu_service::effective_memory_limit(identity.gpu_memory_limit, g.memory_bytes).unwrap_or(0),
                    display: drives_display(&g.device_uuid),
                    memory: memory.remove(&g.device_uuid),
                    out_of_service: out.remove(&g.device_uuid).unwrap_or_default(),
                    tier1_capable: false,
                    tier2_yield_eta_ms: None,
                    residency: None,
                };
                apply_gpu_overlay(&mut row, overlays.get(&executor_api::PhysicalGpuId::new(g.device_uuid.clone())));
                row
            })
            .collect(),
        hubs: identity
            .hubs
            .iter()
            .map(|(origin, machine_id)| v1::Hub {
                origin: origin.clone(),
                machine_id: machine_id.clone(),
            })
            .collect(),
        environments,
        warm,
        disk: disk(&identity.store, if lifecycle.is_local() { ::api::room::KEPT_FREE } else { 0 }),
        models: with_going(models.models),
        webrtc: identity.webrtc_bound.map(|bound| {
            let cert_der = identity
                .webrtc_dtls_cert()
                .map(|cert| cert.certificate.as_slice())
                .unwrap_or(&identity.cert_der);
            crate::machine::player::endpoint(bound, &identity.player, cert_der)
        }),
        engine_pid: std::process::id(),
        broken: identity.broken.clone().or_else(|| lifecycle.broken_reason()),
        queue: Some(queue),
        times: Some(times),
        link_bytes_per_s: link,
        drive_bytes_per_s: drive,
        serving_gpus: serving,
        nvlink,
        interconnect,
        files_memory_bytes: files_memory,
        ahead,
        ..base
    }
}

/// `models` with what of each may go for a download now.
fn with_going(mut models: Vec<v1::Model>) -> Vec<v1::Model> {
    models.iter_mut().flat_map(|model| &mut model.checkpoints).for_each(|held| held.going_bytes = crate::reclaim::going(&held.manifest).min(held.held_bytes));
    models
}

fn disk(path: &std::path::Path, models_leave: u64) -> Option<v1::Disk> {
    let disk = crate::reclaim::measure(path).ok()?;
    crate::reclaim::seen_free(disk.available);
    let usage = crate::reclaim::usage().unwrap_or_default();
    Some(v1::Disk {
        total_bytes: disk.capacity,
        free_bytes: disk.available,
        models_bytes: usage.models,
        environments_bytes: usage.environments,
        runtime_bytes: usage.runtime,
        runs_bytes: usage.runs,
        reserve_bytes: disk.reserve().max(models_leave).max(usage.leaves),
        reclaimable_bytes: usage.reclaimable,
        budget_bytes: usage.budget,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::machine::{
        lifecycle::{Lifecycle, IDLE_GRACE_MS},
        update::{Paths, Updates},
    };
    use std::fs;

    #[test]
    fn remote_build_status_preserves_manual_strassen_override_over_executor_digest() {
        let dir = tempfile::tempdir().unwrap();
        let engine_dir = dir.path().join("engine");
        let store_dir = dir.path().join("store");
        let bin_dir = dir.path().join("bin");
        fs::create_dir_all(engine_dir.join("update")).unwrap();
        fs::create_dir_all(&bin_dir).unwrap();
        // Mark this rental as a dev machine so `accepts_source()` is exercised on Linux dev builds.
        fs::write(engine_dir.join("binary-dev"), ::api::version()).unwrap();

        let store = crate::storage::open(&store_dir).unwrap();
        let engine = crate::execution::Engine::open(&engine_dir, store).unwrap();
        let lifecycle =
            Lifecycle::open(engine_dir.join("idle.json"), true, true, IDLE_GRACE_MS, false).unwrap();
        let paths = Paths::new(&engine_dir, dir.path())
            .with_strassen_dirs(bin_dir.clone(), bin_dir.clone());
        let updates = Updates::open(paths.clone(), engine, Some(lifecycle), None).unwrap();

        if cfg!(target_os = "linux") && ::api::prerelease::dev(::api::version()) {
            assert!(updates.accepts_source());
        }

        let engine_sha = "1".repeat(64);

        // Runtime ships embedded inside `cozy` (`cl-1359`): remote-build status always sets both
        // `engine_sha256` and `executor_sha256` to the running `cozy` binary's digest, never
        // overridden by any legacy `strassen-sha256` marker on disk.
        let mut node = v1::NodeStatus::default();
        apply_remote_build_fields(&mut node, || engine_sha.clone());
        assert_eq!(node.capabilities, vec![v1::node_cap::REMOTE_BUILD]);
        assert_eq!(node.engine_sha256, engine_sha);
        assert_eq!(node.executor_sha256, engine_sha);

        fs::write(paths.update("strassen-sha256"), "a".repeat(64)).unwrap();
        let mut with_marker = v1::NodeStatus::default();
        apply_remote_build_fields(&mut with_marker, || engine_sha.clone());
        assert_eq!(with_marker.engine_sha256, engine_sha);
        assert_eq!(with_marker.executor_sha256, engine_sha);
    }

    /// A render that waits for its room goes on as a person raises the budget, or once a model of a few GB can go, however large the disk is.
    #[test]
    fn a_disk_with_room_for_a_render_that_waits_is_news() {
        const GB: u64 = 1_000_000_000;
        let frame = |disk: v1::Disk| v1::StatusFrame { disk: Some(disk), ..Default::default() };
        let was = v1::Disk { total_bytes: 4000 * GB, free_bytes: 300 * GB, reserve_bytes: 50 * GB, budget_bytes: 100 * GB, ..Default::default() };
        let news = |next: v1::Disk| super::changed(&frame(was.clone()), &frame(next));
        assert!(news(v1::Disk { budget_bytes: 200 * GB, ..was.clone() }));
        assert!(news(v1::Disk { reclaimable_bytes: 3 * GB, ..was.clone() }));
        assert!(!news(v1::Disk { free_bytes: was.free_bytes - GB / 2, ..was.clone() }));
    }

    #[test]
    fn hello_sidecar_schema_hash_surfaces_on_node_status_and_machine_show_json() {
        let dir = tempfile::tempdir().unwrap();
        let store = crate::storage::open(&dir.path().join("store")).unwrap();
        let config: crate::gpu_service::GpuConfig =
            serde_json::from_value(serde_json::json!({ "devices": "" }))
                .unwrap();
        let config = config.checked().unwrap();
        let pool = crate::gpu_service::Pool::new(&dir.path().join("gpu"), config, store.clone()).unwrap();

        // Idle CPU-only pool MUST NOT fabricate compile-time SIDECAR_SCHEMA_HASH or sidecar_sha256.
        assert_eq!(pool.observed_sidecar_identity(), (None, None));
        assert_eq!(pool.sidecar_identity(), (None, None));

        let expected = format!("0x{:016x}", strassen_kernels::abi::SIDECAR_SCHEMA_HASH);
        let expected_sha = "a".repeat(64);
        let fake_bin = dir.path().join("cozy-bin");
        fs::write(&fake_bin, b"stub").unwrap();
        let native = crate::native_executor::NativeExecutor::StrassenMultiCall(fake_bin);
        let hello = executor_api::Hello {
            runtime_version: format!("gpu-worker/{}", env!("CARGO_PKG_VERSION")),
            option_b_worker: 1,
            sidecar_schema_hash: Some(expected.clone()),
            sidecar_sha256: Some(expected_sha.clone()),
            ..executor_api::Hello::default()
        };
        pool.record_strassen_hello(&native, &hello);
        assert_eq!(pool.observed_sidecar_identity(), (Some(expected_sha.clone()), Some(expected.clone())));

        let (sidecar_sha256, sidecar_schema_hash) = pool.sidecar_identity();
        let frame = v1::StatusFrame {
            node: v1::NodeStatus {
                phase: v1::NodePhase::Ready,
                sidecar_schema_hash,
                sidecar_sha256,
                ..Default::default()
            },
            ..Default::default()
        };
        let frame_json = serde_json::to_value(&frame).unwrap();
        assert_eq!(frame_json["sidecar_schema_hash"], expected);
        assert_eq!(frame_json["sidecar_sha256"], expected_sha);

        let machine_status = ::api::calcifer::MachineStatus {
            node: frame.node.clone(),
            ..Default::default()
        };
        let mut machine: ::api::calcifer::Machine = serde_json::from_value(serde_json::json!({
            "name": "pod-1",
            "kind": "rental",
            "state": "ready",
        }))
        .unwrap();
        machine.status = Some(machine_status);
        let show_json = serde_json::to_value(&machine).unwrap();
        assert_eq!(show_json["status"]["sidecar_schema_hash"], expected);
        assert_eq!(show_json["status"]["sidecar_sha256"], expected_sha);

        // On-disk GPU sidecar inspection: modifying bytes MUST change reported sidecar_sha256!
        let sidecar_dir = dir.path().join("sidecars");
        fs::create_dir_all(&sidecar_dir).unwrap();
        let (compute_cap, local_name) = if cfg!(target_os = "macos") {
            ("apple9", ::api::sidecars::STRASSEN_APPLE_METALLIB.to_owned())
        } else {
            ("8.9", ::api::sidecars::sidecar_asset_and_local_name(platform::release::TARGET, "sm89").unwrap().1)
        };
        let sidecar_file = sidecar_dir.join(&local_name);
        fs::write(&sidecar_file, b"authentic-sm89-sidecar-v1").unwrap();
        let sha_v1 = strassen_kernels::pins::sha256_file(&sidecar_file).unwrap();
        let gpu_cfg = serde_json::from_value::<crate::gpu_service::GpuConfig>(serde_json::json!({
            "devices": "0", "sidecar_dir": sidecar_dir,
            "inventory": [{
                "device_index": 0, "device_name": "RTX 4090", "device_uuid": "GPU-test-0",
                "driver_version": "570.0", "memory_bytes": 25769803776u64,
                "pci_bus_id": "0000:01:00.0", "compute_cap": compute_cap,
            }],
        }))
        .unwrap()
        .checked()
        .unwrap();
        let gpu_pool = crate::gpu_service::Pool::new(&dir.path().join("gpu2"), gpu_cfg, store).unwrap();
        assert_eq!(gpu_pool.sidecar_identity(), (Some(sha_v1.clone()), None));

        fs::write(&sidecar_file, b"tampered-or-stale-sm89-sidecar-v2-longer").unwrap();
        let sha_v2 = strassen_kernels::pins::sha256_file(&sidecar_file).unwrap();
        assert_ne!(sha_v1, sha_v2);
        assert_eq!(gpu_pool.sidecar_identity().0.as_deref(), Some(sha_v2.as_str()));

        #[cfg(unix)]
        {
            let tmp = sidecar_dir.join("swap.tmp");
            fs::write(&tmp, b"tampered-or-stale-sm89-sidecar-v3-longer").unwrap();
            fs::rename(&tmp, &sidecar_file).unwrap();
            let sha_v3 = strassen_kernels::pins::sha256_file(&sidecar_file).unwrap();
            assert_ne!(sha_v2, sha_v3);
            assert_eq!(gpu_pool.sidecar_identity().0.as_deref(), Some(sha_v3.as_str()));
        }

        // Strict cache never ABI-probes a digest-mismatched sidecar, and surfaces probed schema_hash on match.
        let cache = crate::machine::local_sidecars::ActiveSidecarCache::default();
        let gpus = vec![crate::machine::receipt::Gpu {
            device_index: 0, device_name: "RTX 4090".into(), device_uuid: "GPU-test-0".into(),
            driver_version: "570.0".into(), memory_bytes: 25_769_803_776,
            pci_bus_id: "0000:01:00.0".into(), compute_cap: compute_cap.into(), memory_class: String::new(),
        }];
        let cur_sha = strassen_kernels::pins::sha256_file(&sidecar_file).unwrap();
        let mismatch = cache.inspect_with(
            &sidecar_dir, &gpus, platform::release::TARGET, true, false,
            |_| Some("0000000000000000000000000000000000000000000000000000000000000000"),
            |_, _| panic!("strict mode must never ABI-probe a digest-mismatched sidecar"),
        ).unwrap();
        assert_eq!((mismatch.sha256.as_str(), mismatch.schema_hash), (cur_sha.as_str(), None));
        if !cfg!(target_os = "macos") {
            cache.clear();
            let pin_static: &'static str = Box::leak(cur_sha.clone().into_boxed_str());
            let matched = cache.inspect_with(
                &sidecar_dir, &gpus, platform::release::TARGET, true, false,
                |_| Some(pin_static), |_, _| Ok(Some("0xfeedfacecafebeef".into())),
            ).unwrap();
            assert_eq!((matched.sha256.as_str(), matched.schema_hash.as_deref()), (cur_sha.as_str(), Some("0xfeedfacecafebeef")));
        }
    }

    #[test]
    fn live_scheduler_residency_report_populates_status_frame_gpu_overlays() {
        let dir = tempfile::tempdir().unwrap();
        let store = crate::storage::open(&dir.path().join("store")).unwrap();
        let gpu_cfg = serde_json::from_value::<crate::gpu_service::GpuConfig>(serde_json::json!({
            "devices": "0",
            "inventory": [{
                "device_index": 0,
                "device_name": "RTX PRO 6000",
                "device_uuid": "GPU-live-overlay-0",
                "driver_version": "570.0",
                "memory_bytes": 96u64 << 30,
                "pci_bus_id": "0000:01:00.0",
                "compute_cap": "12.0",
            }],
        }))
        .unwrap()
        .checked()
        .unwrap();
        let pool = crate::gpu_service::Pool::new(&dir.path().join("gpu"), gpu_cfg, store).unwrap();
        let gpu0 = executor_api::PhysicalGpuId::new("GPU-live-overlay-0");
        pool.scheduler().residency_report(
            gpu0.clone(),
            1,
            executor_api::GpuResidency {
                gpu: gpu0.clone(),
                local_ordinal: 0,
                worker_incarnation: 1,
                nvml_free_bytes: 50u64 << 30,
                varena_reclaimable_bytes: 20u64 << 30,
                varena_pinned_bytes: 12u64 << 30,
                nccl_comm_bytes: 512u64 << 20,
                resident_models: vec![executor_api::ResidentModel {
                    construction: "gpu-flux-2".into(),
                    gpu: 0,
                    tier: executor_api::ResidencyTier::Gpu,
                    ..Default::default()
                }],
                ..Default::default()
            },
        );
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        let overlay = loop {
            let overlays = pool.gpu_status_overlays();
            if overlays
                .get(&gpu0)
                .is_some_and(|o| o.warm_models.contains(&"gpu-flux-2".to_owned()))
            {
                break overlays;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "ResidencyReport did not propagate into live gpu_status_overlays()"
            );
            std::thread::sleep(Duration::from_millis(5));
        };

        let mut row = v1::Gpu {
            index: 0,
            uuid: "GPU-live-overlay-0".into(),
            ..Default::default()
        };
        apply_gpu_overlay(&mut row, overlay.get(&gpu0));
        let summary = row.residency.expect("residency summary must be populated");
        assert_eq!(summary.nvml_free_bytes, 50u64 << 30);
        assert_eq!(summary.varena_reclaimable_bytes, 20u64 << 30);
        assert_eq!(summary.varena_pinned_bytes, 12u64 << 30);
        assert_eq!(summary.nccl_comm_bytes, 512u64 << 20);
        assert_eq!(summary.warm_models, vec!["gpu-flux-2".to_owned()]);
        pool.stop().unwrap();
    }
}
