//! Status (G/API.md, D2). Anyone who reaches the machine gets one identity frame with the sealed
//! readiness receipt; a machine-scope cap gets the whole picture, sent again whenever it changes.
//! An open stream is not activity: only `keepalive` resets the idle deadline, once.
use super::{auth::VerifiedActor, http::blocking, v1, MachineIdentity};
use crate::runs::Runs;
use api::error::Error;
use std::{
    collections::HashMap,
    sync::{Arc, LazyLock, Mutex},
    time::{Duration, Instant},
};
use futures_util::Stream;

/// While something goes (a run, an operation, an update, the boot, a stuck process), how often the picture is read again:
/// progress moves with no event of its own.
const BUSY_LOOK: Duration = Duration::from_secs(1);
/// With nothing going, the picture is read again on an event (`activity::status_changed`), or after this: other
/// programs' use of the disk, a display plugged in and kernels' verdicts written elsewhere have no event.
const IDLE_LOOK: Duration = Duration::from_secs(30);

/// Nothing in it moves on its own.
fn idle(frame: &v1::StatusFrame) -> bool {
    frame.runs.is_empty()
        && frame.activity.is_empty()
        && frame.update.is_none()
        && frame.node.phase == v1::NodePhase::Ready
        && frame.node.stuck.is_empty()
}

/// A Status stream's place: what it last sent, and what it waits on.
struct Watching {
    identity: Arc<MachineIdentity>,
    runs: Arc<Runs>,
    actor: VerifiedActor,
    caller_kem_key_id: Option<String>,
    private: Option<api::machine::LocalPrivateStorage>,
    read: Arc<Mutex<Option<(u64, Held)>>>,
    changes: tokio::sync::watch::Receiver<u64>,
    last: Option<v1::StatusFrame>,
    looked: bool,
    /// `machine.log` as last read, and its files' lengths and times then (cl-1012).
    machine_log: Option<String>,
    machine_log_seen: Option<LogStamp>,
}

/// The whole picture, sent again whenever it changes, until the caller leaves: read each `BUSY_LOOK` while something
/// goes, else on the next event or after `IDLE_LOOK`. What the engine records (runs, environments, the warm set,
/// models) is read again only after engine activity; each look otherwise reads what the process holds in memory and the
/// disk's free space. Every read is on the blocking pool: a disk the machine's run saturates slows its Status, never
/// the API's own threads.
pub(crate) fn watch(
    identity: Arc<MachineIdentity>,
    runs: Arc<Runs>,
    actor: VerifiedActor,
    caller_kem_key_id: Option<String>,
) -> impl Stream<Item = Result<v1::StatusFrame, Error>> + Send {
    let watching = Watching {
        identity,
        runs,
        actor,
        caller_kem_key_id,
        private: crate::private_io::current(),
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
            let looked = look(&watching).await;
            if watching.identity.authority.keys.owns(&watching.actor.public_key) {
                let (logs, seen) = (watching.identity.logs.clone(), watching.machine_log_seen);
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
async fn look(watching: &Watching) -> Result<v1::StatusFrame, Error> {
    let (identity, runs, read, actor, caller_kem_key_id) = (
        watching.identity.clone(),
        watching.runs.clone(),
        watching.read.clone(),
        watching.actor,
        watching.caller_kem_key_id.clone(),
    );
    crate::private_io::request_optional(watching.private.clone(), async move {
        if let Some(scope) = crate::private_io::current() {
            tokio::task::spawn_blocking(move || crate::private_io::resolve(&scope)).await
                .map_err(|_| Error::unavailable("private_storage_stopped", "private workspace verification stopped"))?
                .map_err(|_| Error::forbidden("private_storage_locked", "the private project is locked"))?;
        }
        // Read before the records: activity meanwhile is read again at the next look. Observations count: a queued root's
        // `bytes_left` is its weights' progress (cl-1185).
        let epoch = runs.service.engine.observed_epoch();
        let kept = read.lock().unwrap().clone();
        let held = match kept.filter(|(at, _)| *at == epoch) {
            Some((_, held)) => held,
            None => {
                let held = held_now(&identity, &runs, actor).await?;
                *read.lock().unwrap() = Some((epoch, held.clone()));
                held
            }
        };
        pictured(identity, &runs, held, actor, caller_kem_key_id).await
    }).await
}

/// Disk use moves all the time; it alone is news once it moved by a hundredth of the disk.
/// Page accounting moves with every allocation: never news alone.
fn changed(last: &v1::StatusFrame, next: &v1::StatusFrame) -> bool {
    let moved = match (&last.disk, &next.disk) {
        (Some(a), Some(b)) => (a.free_bytes.abs_diff(b.free_bytes)).max(a.reclaimable_bytes.abs_diff(b.reclaimable_bytes)) >= b.total_bytes / 100,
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
    ];
    #[cfg(feature = "wasm")]
    capabilities.push(v1::node_cap::WORKFLOWS_V1.into());
    if identity.vault_store.is_some() && identity.lifecycle.is_local() {
        capabilities.push(v1::node_cap::VAULT_SYNC.into());
    }
    v1::StatusFrame {
        node: v1::NodeStatus {
            protocol_version: v1::NODE_PROTOCOL_VERSION,
            worker_id: identity.authority.worker_id.clone(),
            version: ::api::VERSION.into(),
            commit: api::COMMIT.into(),
            dev: identity.updates.dev(),
            capabilities,
            executor_backend: crate::native_executor::status_executor_backend().into(),
            executor_sha256: identity.updates.strassen_sha256(),
            ..Default::default()
        },
        boot_id: identity.authority.boot_id.clone(),
        workload_key: crate::hub::workload_key().thumbprint().into(),
        receipt: identity.readiness.facts().unwrap_or_default(),
        reach_addresses: identity.reach_addresses.read().unwrap().clone(),
        ..Default::default()
    }
}

/// What the engine records for the caller: its live runs, environments, warm set and models.
#[derive(Clone)]
struct Held {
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
    queue: Vec<v1::Queued>,
    times: Vec<v1::Timed>,
    link: f64,
    drive: Option<f64>,
    serving: u32,
    nvlink: bool,
    interconnect: Option<v1::InterconnectClass>,
    dedicated_te_gpus: Vec<i32>,
    /// The caller's lists' runs (`ahead`), never among `runs`: their states, and their downloads in its activity.
    ahead: Vec<v1::RunState>,
}

async fn held_now(identity: &Arc<MachineIdentity>, runs: &Arc<Runs>, actor: VerifiedActor) -> Result<Held, Error> {
    let store = identity.store.clone();
    blocking(runs, move |runs| {
        let service = &runs.service;
        let machine = service.publisher().map(|publisher| publisher.machine().clone());
        let rental_locked = service
            .engine
            .sealed_vault()
            .is_some_and(|v| v.is_rental_locked());
        if rental_locked {
            return Ok(Held {
                queue: Vec::new(),
                times: Vec::new(),
                link: crate::estimate::link(service),
                drive: crate::estimate::drive(service),
                serving: service.pool().map_or(0, |pool| pool.serving_width() as u32),
                nvlink: service.pool().is_some_and(|pool| pool.hardware_class().1),
                interconnect: service.pool().map(|pool| pool.interconnect()),
                dedicated_te_gpus: service.pool().map_or_else(Vec::new, |pool| pool.dedicated_te_gpus()),
                ahead: Vec::new(),
                runs: Vec::new(),
                environments: Vec::new(),
                warm: Vec::new(),
                models: crate::held_models::listing(&store, machine.as_ref()),
                memory: runs.memory(),
                lost: runs.lost(),
                out: runs.out_of_service(),
            });
        }
        let problem = |error: std::io::Error| Error::internal("status_unreadable", error.to_string());
        let reader = crate::runs::actor_id(actor);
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
        let mut times = service.engine.all_run_times(api::estimate::HISTORY).map_err(problem)?;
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
            dedicated_te_gpus: service.pool().map_or_else(Vec::new, |pool| pool.dedicated_te_gpus()),
            ahead: {
                let listed = crate::ahead::listed(&reader);
                let mut states = listed.iter().filter_map(|id| runs.listed_state(actor, id).ok()).collect();
                crate::ahead::planning(&listed, &mut states);
                crate::ahead::readiness(service.pool().as_deref(), &reader, crate::ahead::standing(&service.engine.store, busy, states))
            },
            runs: runs.live(actor)?,
            environments: runs.environments(actor)?,
            warm: runs.warm(actor)?,
            models: crate::held_models::listing(&store, machine.as_ref()),
            memory: runs.memory(),
            lost: runs.lost(),
            out: runs.out_of_service(),
        })
    })
    .await
}

pub(crate) async fn frame(
    identity: &Arc<MachineIdentity>,
    runs: &Arc<Runs>,
    actor: VerifiedActor,
    caller_kem_key_id: Option<String>,
) -> Result<v1::StatusFrame, Error> {
    pictured(
        identity.clone(),
        runs,
        held_now(identity, runs, actor).await?,
        actor,
        caller_kem_key_id,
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
    caller_kem_key_id: Option<String>,
) -> Result<v1::StatusFrame, Error> {
    blocking(runs, move |runs| {
        let resident = runs.service.pool().map(|pool| pool.resident()).unwrap_or_default();
        let mut frame = picture(&identity, held, resident);
        if let Some(vault) = runs.service.engine.sealed_vault() {
            frame.vault_locked = vault.is_rental_locked();
            frame.vault_scopes = vault.scope_statuses(caller_kem_key_id.as_deref());
        }
        if identity.authority.keys.owns(&actor.public_key) && identity.updates.accepts_source() {
            apply_remote_build_fields(
                &mut frame.node,
                || identity.updates.engine_digest(),
                identity.updates.has_manual_strassen_override(),
                || identity.updates.executor_digest(),
            );
        }
        Ok(frame)
    })
    .await
}

/// Populates owner-only remote-build status fields (`REMOTE_BUILD` capability, `engine_sha256`,
/// and `executor_sha256`).
///
/// Preserves the manual `--strassen` hot-swap digest already populated on `node.executor_sha256`
/// from `identity_frame()` whenever a manual override marker (`strassen-sha256`) is active, rather
/// than overwriting it with the running executable's `executor_digest()`.
fn apply_remote_build_fields(
    node: &mut v1::NodeStatus,
    engine_digest: impl FnOnce() -> String,
    has_manual_strassen_override: bool,
    executor_digest: impl FnOnce() -> String,
) {
    node.capabilities.push(v1::node_cap::REMOTE_BUILD.into());
    node.engine_sha256 = engine_digest();
    if !has_manual_strassen_override || node.executor_sha256.is_empty() {
        let digest = executor_digest();
        if !digest.is_empty() {
            node.executor_sha256 = digest;
        }
    }
}

/// Whether a GPU drives a display, read from the driver at most every 10 s: a monitor is plugged in rarely, and each read opens NVML.
fn drives_display(uuid: &str) -> bool {
    static READ: LazyLock<Mutex<HashMap<String, (Instant, bool)>>> = LazyLock::new(Mutex::default);
    let mut read = READ.lock().unwrap();
    if let Some((_, display)) = read.get(uuid).filter(|(at, _)| at.elapsed() < Duration::from_secs(10)) {
        return *display;
    }
    let display = platform::gpu::Device::open(uuid).and_then(|device| device.display_active()).unwrap_or(false);
    read.insert(uuid.to_owned(), (Instant::now(), display));
    display
}

/// This host's distribution and kernel major.minor (`Ubuntu 24.04 (6.8)`), never a build string, and its memory: read once.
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
        (os, u64::try_from(platform::contain::host_memory::total()).unwrap_or(0))
    })
}

fn picture(identity: &MachineIdentity, held: Held, resident: Vec<v1::Resident>) -> v1::StatusFrame {
    let Held { runs, environments, warm, models, mut memory, lost, mut out, queue, times, link, drive, serving, nvlink, interconnect, dedicated_te_gpus, mut ahead } = held;
    let (updates, lifecycle) = (&identity.updates, &identity.lifecycle);
    let activity = crate::activity::listed(|id| runs.iter().any(|run| run.id == id) || ahead.iter().any(|own| own.id == id));
    crate::ahead::progress(&mut ahead, &activity);
    let mut base = identity_frame(identity);
    if identity.webrtc_bound.is_some() {
        base.node.capabilities.push(v1::node_cap::WEBRTC_PLAYER.into());
    }
    base.node.ssh_sessions = crate::machine::ssh::sessions();
    base.node.phase = match (lifecycle.released(), identity.readiness.proved()) {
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
            .map(|g| v1::Gpu {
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
                memory_limit_bytes: identity.gpu_memory_limit.filter(|&l| l < g.memory_bytes).unwrap_or(0),
                display: drives_display(&g.device_uuid),
                memory: memory.remove(&g.device_uuid),
                out_of_service: out.remove(&g.device_uuid).unwrap_or_default(),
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
        disk: disk(&identity.store),
        models: models.models,
        webrtc: identity.webrtc_bound.map(|bound| {
            crate::machine::player::endpoint(bound, &identity.player, &identity.cert_der)
        }),
        engine_pid: std::process::id(),
        broken: identity.broken.clone(),
        queue: Some(queue),
        times: Some(times),
        link_bytes_per_s: link,
        drive_bytes_per_s: drive,
        serving_gpus: serving,
        nvlink,
        interconnect,
        dedicated_te_gpus,
        ahead,
        ..base
    }
}

fn disk(path: &std::path::Path) -> Option<v1::Disk> {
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
        reserve_bytes: disk.reserve(),
        reclaimable_bytes: usage.reclaimable,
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
        fs::write(engine_dir.join("binary-dev"), ::api::VERSION).unwrap();

        let store = crate::storage::open(&store_dir).unwrap();
        let engine = crate::execution::Engine::open(&engine_dir, store).unwrap();
        let lifecycle =
            Lifecycle::open(engine_dir.join("idle.json"), true, true, IDLE_GRACE_MS).unwrap();
        let paths = Paths::new(&engine_dir, dir.path())
            .with_strassen_dirs(bin_dir.clone(), bin_dir.clone());
        let updates = Updates::open(paths.clone(), engine, Some(lifecycle), None).unwrap();

        if cfg!(target_os = "linux") && ::api::prerelease::dev(::api::VERSION) {
            assert!(updates.accepts_source());
        }

        let engine_sha = "1".repeat(64);
        let executor_sha = "2".repeat(64);
        let manual_sha = "a".repeat(64);

        // 1. Without a manual `--strassen` override marker (even if a pre-baked standalone
        //    `cozy-runtime` exists on disk), remote-build status falls back to `executor_digest()`.
        fs::write(
            bin_dir.join(crate::native_executor::RUNTIME_BIN_NAME),
            b"prebaked-runtime",
        )
        .unwrap();
        updates.invalidate_strassen_sha256();
        assert!(!updates.has_manual_strassen_override());
        assert!(!updates.strassen_sha256().is_empty());

        let mut node = v1::NodeStatus {
            executor_sha256: updates.strassen_sha256(),
            ..Default::default()
        };
        apply_remote_build_fields(
            &mut node,
            || engine_sha.clone(),
            updates.has_manual_strassen_override(),
            || executor_sha.clone(),
        );
        assert_eq!(node.capabilities, vec![v1::node_cap::REMOTE_BUILD]);
        assert_eq!(node.engine_sha256, engine_sha);
        assert_eq!(node.executor_sha256, executor_sha);

        // 2. With a persisted manual `--strassen` override (`strassen-sha256` marker), remote-build
        //    status must keep the manual `strassen_sha256` digest rather than overwriting it with
        //    `executor_digest()`.
        fs::write(paths.update("strassen-sha256"), &manual_sha).unwrap();
        updates.invalidate_strassen_sha256();
        assert!(updates.has_manual_strassen_override());
        assert_eq!(updates.strassen_sha256(), manual_sha);

        let mut overridden = v1::NodeStatus {
            executor_sha256: updates.strassen_sha256(),
            ..Default::default()
        };
        apply_remote_build_fields(
            &mut overridden,
            || engine_sha.clone(),
            updates.has_manual_strassen_override(),
            || executor_sha.clone(),
        );
        assert_eq!(overridden.capabilities, vec![v1::node_cap::REMOTE_BUILD]);
        assert_eq!(overridden.engine_sha256, engine_sha);
        assert_eq!(overridden.executor_sha256, manual_sha);

        // 3. Once the manual override marker is cleared (e.g. after release/rc-dev un-hold),
        //    remote-build status falls back to `executor_digest()` again.
        fs::remove_file(paths.update("strassen-sha256")).unwrap();
        updates.invalidate_strassen_sha256();
        assert!(!updates.has_manual_strassen_override());

        let mut cleared = v1::NodeStatus {
            executor_sha256: updates.strassen_sha256(),
            ..Default::default()
        };
        apply_remote_build_fields(
            &mut cleared,
            || engine_sha.clone(),
            updates.has_manual_strassen_override(),
            || executor_sha.clone(),
        );
        assert_eq!(cleared.executor_sha256, executor_sha);
    }
}
