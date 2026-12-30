//! This machine's roots as its Status pictures them (cl-967) and its scheduler packs them (cl-816): each one's function, size,
//! widths, place and the weights it still waits for, timed by `api::estimate` from its function's runs here. Calcifer quotes from
//! the same picture with the same code, so what it plans is what happens here as far as the times hold.
use crate::{
    execution::Engine,
    journal::{function_key, Execution, Installation, State, PREPARING},
    sealed_vault::{RootKey, RunKey},
    service::Service,
};
use api::{
    estimate::{self, HISTORY, LINK},
    machine::{self as v1, JobSize},
};
use std::collections::HashMap;
use std::io;

/// The bytes a fetch ramps its streams up over, and then the bytes more before this machine's own link stands for the default's.
const MEASURED_LINK: u64 = 1 << 30;

/// The GPUs a started run holds.
fn held_width(record: &Execution) -> u32 {
    match record.width {
        0 => record.invocation.degree,
        width => width,
    }
}

/// A started run's whole time here at its width under `memory_limit_bytes` (`0`: uncapped), from
/// its function's runs (`estimate::time`); None when none of it ran here under that cap regime
/// (Paul 11-09, 2a: the overall bar is the machine's; `cl-1452`).
pub(crate) fn whole_ms(engine: &Engine, record: &Execution, memory_limit_bytes: u64) -> io::Result<Option<f64>> {
    let invocation = &record.invocation;
    let runs = match invocation.package.is_empty() {
        true => vec![],
        false => engine.run_times(&function_key(&invocation.package, &invocation.entrypoint), HISTORY, memory_limit_bytes)?,
    };
    let size = size_of(record);
    // A started run is its function's first call here when none ran before it (cold), else a later one (warm); its size as its
    // record keeps it, as its runs here are kept. This machine knows no release's rows, so its runs scale in proportion.
    let time = estimate::time(&runs, &size, &estimate::Shape::default(), None, !runs.is_empty());
    Ok(time.at(held_width(record)))
}

/// Its size by its function's own variables, as its record keeps them, else as its input is guessed.
fn size_of(record: &Execution) -> JobSize {
    match record.size.clone().filter(|size| !size.values.is_empty()) {
        Some(size) => JobSize { declared: record.sized, ..size },
        None => JobSize::of(&record.invocation.input),
    }
}

/// A root the machine gives its width as it starts: no count asked, and more than one width.
pub(crate) fn chooses(record: &Execution) -> bool {
    let invocation = &record.invocation;
    invocation.parent.is_empty() && invocation.gpus == 0 && invocation.widths.len() > 1
}

/// Its weights' arrival, bytes a second, past the first GiB its downloads brought: a fetch ramps its streams up over that (cl-1107,
/// the user-flow: cibo's first GiB came at 63 MB/s, and it was quoted 933 s for 59 GB; chocola's own came at 68 MB/s, and its 52 GB
/// at 216 MB/s). 0 until a GiB more came.
pub(crate) fn link(service: &Service) -> f64 {
    static RAMPED: std::sync::Mutex<Option<(u64, std::time::Duration)>> = std::sync::Mutex::new(None);
    let Some((bytes, time)) = service.publisher().map(|publisher| publisher.machine().received()) else { return 0.0 };
    if bytes < MEASURED_LINK {
        return 0.0;
    }
    let (ramped_bytes, ramped_time) = *RAMPED.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get_or_insert((bytes, time));
    let (after, took) = (bytes.saturating_sub(ramped_bytes), time.saturating_sub(ramped_time));
    match after >= MEASURED_LINK && !took.is_zero() {
        true => after as f64 / took.as_secs_f64(),
        false => 0.0,
    }
}

/// What its downloads read off its NFS drive (cl-1282), bytes a second, once 1 GiB came; 0 before. None: it has none.
pub(crate) fn drive(service: &Service) -> Option<f64> {
    let (bytes, time) = service.publisher()?.machine().volume_read()?;
    Some(match bytes >= MEASURED_LINK && !time.is_zero() {
        true => bytes as f64 / time.as_secs_f64(),
        false => 0.0,
    })
}

/// A root not ended: its scope-qualified identity, its caller and its caller's id for it, and as Status lists it.
pub(crate) struct Root {
    pub scope: Option<String>,
    pub id: String,
    pub root_seq: u64,
    pub accepted_at_ms: u64,
    pub actor: String,
    pub caller_id: String,
    pub queued: v1::Queued,
}

impl Root {
    pub(crate) fn key(&self) -> RunKey {
        RunKey::new(self.scope.clone(), &self.id)
    }

    pub(crate) fn root_key(&self) -> RootKey {
        RootKey::new(self.scope.clone(), self.root_seq)
    }
}

/// `actor`'s installation here (of `installations`, theirs) of code as a run names it: a release
/// by its package or an installation by its alias.
fn installation<'i>(installations: &'i [Installation], code: &str) -> Option<&'i Installation> {
    installations
        .iter()
        .rev()
        .find(|i| i.alias == code || i.package == code)
}

/// What `entrypoint` of `installation` takes here at `gpus` asked: its widths, and the package its runs are timed under, its
/// generation's (`Invocation::package` once bound).
fn installed(service: &Service, installation: &Installation, entrypoint: &str, gpus: u32) -> (Option<Vec<u32>>, String) {
    let Ok(generation) = service.catalog.record(&installation.generation) else { return (None, String::new()) };
    let interface: Option<serde_json::Value> = serde_json::from_slice(&installation.interface).ok();
    let entry = interface.as_ref().and_then(|interface| api::interface::entrypoint(interface, entrypoint));
    let widths = entry.zip(service.pool()).map(|(entry, pool)| pool.widths_cached(entry, &generation, gpus));
    (widths, generation.package)
}

/// Each of `installation`'s functions as this machine times and packs it (`Environment::functions`).
pub(crate) fn functions(service: &Service, installation: &Installation, entrypoints: &[String]) -> Vec<v1::HeldFunction> {
    (entrypoints.iter())
        .filter_map(|entrypoint| {
            let (widths, package) = installed(service, installation, entrypoint, 0);
            (!package.is_empty()).then(|| v1::HeldFunction { entrypoint: entrypoint.clone(), timed_as: function_key(&package, entrypoint), widths: widths.unwrap_or_default() })
        })
        .collect()
}

/// When a started run took its GPUs: its claim, else its start.
fn claimed(record: &Execution) -> u64 {
    match record.starting_at_ms {
        0 => record.started_at_ms,
        at => at,
    }
}

/// The bytes of weights a queued run still waits on, as its progress says: of the downloads it waits on, its own still to come
/// (`journal::Waits`, cl-1205), and what its own preparation transfers.
fn fetching(record: &Execution) -> u64 {
    let progress: serde_json::Value = record.progress.as_deref().and_then(|p| serde_json::from_str(p).ok()).unwrap_or_default();
    let count = |key: &str| progress.get(key).and_then(serde_json::Value::as_u64).unwrap_or(0);
    count("bytes_left") + count("bytes_total").saturating_sub(count("bytes_done"))
}

/// How far a run is, as its latest progress says: its stage (none for a private run's), and its step of its steps.
fn stepped(record: &Execution, private: bool) -> v1::Queued {
    let progress: serde_json::Value = record.progress.as_deref().and_then(|p| serde_json::from_str(p).ok()).unwrap_or_default();
    let count = |key: &str| progress.get(key).and_then(serde_json::Value::as_u64).unwrap_or(0);
    let stage = match private {
        true => String::new(),
        false => progress.get("stage").and_then(serde_json::Value::as_str).unwrap_or_default().chars().take(120).collect(),
    };
    v1::Queued { stage, step: count("position"), steps: count("total"), ..Default::default() }
}

/// Every root here not ended in the current vault scope, every caller's, by acceptance.
pub(crate) fn roots(service: &Service) -> io::Result<Vec<Root>> {
    let scope = service.engine.current_vault_scope();
    roots_in_scope(service, scope)
}

/// Every root not ended across `scopes`, merged in global acceptance order.
fn roots_in_scopes(service: &Service, scopes: &[Option<String>]) -> io::Result<Vec<Root>> {
    let mut all = Vec::new();
    for scope in scopes {
        let scoped = crate::sealed_vault::within_scope_opt(scope.as_deref(), || {
            roots_in_scope(service, scope.clone())
        });
        match scoped {
            Ok(items) => all.extend(items),
            Err(err) if crate::sealed_vault::downcast_locked(&err).is_some() => continue,
            Err(err) => return Err(err),
        }
    }
    all.sort_by(|a, b| {
        (a.accepted_at_ms, a.root_seq, a.scope.as_deref(), a.id.as_str()).cmp(&(
            b.accepted_at_ms,
            b.root_seq,
            b.scope.as_deref(),
            b.id.as_str(),
        ))
    });
    Ok(all)
}

fn roots_in_scope(service: &Service, scope: Option<String>) -> io::Result<Vec<Root>> {
    let engine = &service.engine;
    let gpus = service.pool().map_or(0, |pool| pool.serving_width());
    let downloading = crate::activity::downloading();
    let on_drive = crate::activity::drive_left();
    let mut held: HashMap<String, Vec<Installation>> = HashMap::new();
    let mut roots = vec![];
    let records = engine.nonterminal(usize::MAX)?;
    // Each root's calls not ended, by its id: an orchestrator's GPU work is theirs, and so are the weights it waits for (cl-1107).
    let mut calls: HashMap<&str, Vec<&Execution>> = HashMap::new();
    for call in records.iter().filter(|record| !record.invocation.parent.is_empty()) {
        calls.entry(call.invocation.root.as_str()).or_default().push(call);
    }
    for record in &records {
        let invocation = &record.invocation;
        // A project's fetch ahead (a function's warm run) fetches behind every run; it holds no place in the line.
        if !invocation.parent.is_empty() || (invocation.prepares && !invocation.entrypoint.is_empty()) {
            continue;
        }
        let actor = record.submission.as_ref().map(|s| s.actor.clone()).unwrap_or_default();
        let preparing = record.state == State::Queued && record.waiting_reason.as_deref() == Some(PREPARING);
        let (widths, package) = match (invocation.prepares || invocation.entrypoint.is_empty(), preparing) {
            // An install or a model's download: in the lines, never on a GPU.
            (true, _) => (vec![], String::new()),
            // As the installation of the code it names holds it, until it binds its own.
            (false, true) => {
                if !held.contains_key(&actor) {
                    held.insert(actor.clone(), engine.installations(&actor)?);
                }
                let (widths, package) = installation(&held[&actor], &invocation.package)
                    .map_or((None, String::new()), |i| installed(service, i, &invocation.entrypoint, invocation.gpus));
                (widths.unwrap_or_else(|| estimate::unheld_widths(gpus, invocation.gpus)), package)
            }
            (false, false) => (invocation.widths.clone(), invocation.package.clone()),
        };
        let running = matches!(record.state, State::Starting | State::Running);
        // An encrypted project's: its function, models and stage are its project's, as `api::calcifer::Run::outsider` rules for every
        // outsider (cl-1242). A plaintext project's are said, as `times` says them.
        let private = invocation.local_private.as_ref().is_some_and(|scope| !scope.ordinary);
        let caller = |record: &Execution| {
            (record.submission.as_ref().map(|s| s.request_id.clone()))
                .filter(|request| !request.is_empty())
                .unwrap_or_else(|| record.id.clone())
        };
        let caller_id = caller(record);
        let mine: &[&Execution] = calls.get(record.id.as_str()).map_or(&[][..], Vec::as_slice);
        // When its work took its GPUs: its own claim; a root on a lane for its calls alone (an orchestrator, which starts on its CPU
        // at once), its first GPU call's claim, ended or not. Until then all its work waits, for its calls' weights or a GPU.
        let lane = running && invocation.degree == 0 && record.width > 0;
        let gpu_at = match (running, lane) {
            (false, _) => 0,
            (true, false) => claimed(record),
            (true, true) => engine.first_gpu_claim(&record.id)?,
        };
        let models = match private {
            true => vec![],
            false => {
                let ids: Vec<String> = std::iter::once(caller_id.clone()).chain(mine.iter().map(|&call| caller(call))).collect();
                let mut models: Vec<String> = ids.iter().filter_map(|id| downloading.get(id)).flatten().cloned().collect();
                models.sort();
                models.dedup();
                models
            }
        };
        let bytes_left = match running {
            // Its own are here; what its calls not started wait for is still to come.
            true => mine.iter().filter(|call| call.state == State::Queued).map(|call| fetching(call)).sum(),
            false => fetching(record),
        };
        // Of them, the NFS drive's share of what the downloads it waits on have left (cl-1282).
        let (left, drive) = models.iter().filter_map(|model| on_drive.get(model)).fold((0, 0), |all: (u64, u64), one| (all.0 + one.0, all.1 + one.1));
        let size = size_of(record);
        let queued = v1::Queued {
            run: String::new(),
            function: match private || package.is_empty() {
                true => String::new(),
                false => function_key(&package, &invocation.entrypoint),
            },
            sized: size.declared,
            size,
            chooses: invocation.gpus == 0 && widths.len() > 1,
            widths,
            running,
            width: if running { held_width(record) } else { 0 },
            gpus: if running {
                service
                    .pool()
                    .map(|pool| pool.gpus_held(record.root_seq()))
                    .unwrap_or_default()
            } else {
                Vec::new()
            },
            started_at_unix_ms: record.started_at_ms as i64,
            gpu_at_unix_ms: gpu_at as i64,
            gpu_waits: lane && gpu_at == 0,
            models,
            bytes_left,
            drive_left: (u128::from(bytes_left) * u128::from(drive.min(left)) / u128::from(left.max(1))) as u64,
            client: crate::clients::name(&actor),
            // As stored, not `priority()`: a Calcifer from before cl-1607 can't read a status with `batch` in it. The two differ only
            // for a model's download made ahead, which never holds a GPU.
            priority: invocation.priority,
            ..stepped(record, private)
        };
        roots.push(Root {
            scope: scope.clone(),
            id: record.id.clone(),
            root_seq: record.root_seq(),
            accepted_at_ms: record.accepted_at_ms,
            actor,
            caller_id,
            queued,
        });
    }
    Ok(roots)
}

/// A waiting root's width as the machine packs its queue now, and about how long until it starts, ms; None: not known, as a run it
/// waits for has never been timed here.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Start {
    pub width: u32,
    pub wait_ms: Option<u64>,
}

/// Each waiting root's start across all unlocked `scopes`, of those the machine chooses for
/// (`chooses`), priced on the actual physical per-device availability schedule under contiguous
/// lane placement (`Codex §5`).
pub(crate) fn widths(
    service: &Service,
    pool: &crate::gpu_service::Pool,
    scopes: &[Option<String>],
) -> io::Result<HashMap<RunKey, Start>> {
    let roots = roots_in_scopes(service, scopes)?;
    let memory_limit_bytes = pool.memory_limit_bytes();
    let mut times: HashMap<String, Vec<api::machine::TimedRun>> = HashMap::new();
    for root in roots.iter().filter(|root| !root.queued.function.is_empty()) {
        if !times.contains_key(&root.queued.function) {
            let runs = crate::sealed_vault::within_scope_opt(root.scope.as_deref(), || {
                service.engine.run_times(&root.queued.function, HISTORY, memory_limit_bytes)
            });
            if let Ok(runs) = runs {
                times.insert(root.queued.function.clone(), runs);
            }
        }
    }
    let (card, nvlink) = pool.hardware_class();
    let interconnect = pool.interconnect();
    let link = link(service);
    let (device_states, active_lanes) = pool.physical_device_occupancy();
    let total_gpus = device_states.len();
    let machine = estimate::Machine {
        gpus: pool.serving_width(),
        link: if link > 0.0 { link / 1e3 } else { LINK },
        drive: drive(service).unwrap_or(0.0) / 1e3,
        card,
        memory: 0,
        nvlink,
        interconnect: Some(interconnect),
        times,
        now_ms: crate::machine::lifecycle::now_ms(),
        // Its own packing knows no release's benchmarks (cl-1024): what it never ran here is untimed; Calcifer's quotes know them.
        references: None,
        named: HashMap::new(),
    };
    let queued: Vec<v1::Queued> = roots.iter().map(|root| root.queued.clone()).collect();
    let tokens: Vec<usize> = queued
        .iter()
        .map(|root| estimate::estimate_workload_tokens(&root.function, &root.size))
        .collect();
    let (jobs, _) = machine.queue(&queued);

    // Map each currently-running root's estimated remaining time onto the exact physical GPUs it
    // holds in `pool`, so placement reflects actual per-GPU availability and preemption overlays.
    let mut root_left: HashMap<RootKey, Option<f64>> = HashMap::new();
    for (root, job) in roots.iter().zip(&jobs) {
        if let Some((_, left)) = job.running {
            root_left.insert(root.root_key(), left);
        }
    }
    let out_of_service: Vec<bool> = device_states.iter().map(|(out, _, _)| *out).collect();
    let mut device_free: Vec<Option<f64>> = vec![Some(0.0); total_gpus];
    for (d, (out, busy, holder)) in device_states.iter().enumerate() {
        if *out {
            device_free[d] = None;
            continue;
        }
        if !*busy {
            continue;
        }
        device_free[d] = holder
            .as_ref()
            .and_then(|rk| root_left.get(rk).copied())
            .unwrap_or(None);
    }
    for (run_key, lane) in active_lanes {
        let left = service
            .engine
            .get_in_scope(&run_key)
            .ok()
            .and_then(|rec| root_left.get(&RootKey::new(run_key.scope.clone(), rec.root_seq())).copied())
            .unwrap_or(None);
        for d in lane {
            if d < total_gpus && !out_of_service[d] {
                device_free[d] = match (device_free[d], left) {
                    (Some(a), Some(b)) => Some(a.max(b)),
                    _ => None,
                };
            }
        }
    }

    let gpu_states = build_gpu_plan_states(pool, &device_free, &out_of_service);
    let plan_jobs: Vec<estimate::PlanQueueJob> = jobs
        .iter()
        .zip(&queued)
        .zip(&tokens)
        .map(|((job, q), &tok)| estimate::PlanQueueJob {
            job: job.clone(),
            priority: q.priority,
            model_key: (!q.function.is_empty()).then(|| q.function.clone()),
            workload_tokens: tok,
        })
        .collect();
    let topology = estimate::PlanTopology {
        interconnect,
        gpu_states_preseeded: true,
        ..Default::default()
    };
    let placed = estimate::plan_queue(&plan_jobs, &gpu_states, &topology);
    Ok((roots.into_iter().zip(jobs).zip(placed))
        .filter(|((root, job), place)| job.running.is_none() && root.queued.chooses && place.placed.width > 0)
        .map(|((root, _), place)| (root.key(), Start { width: place.placed.width, wait_ms: place.placed.start_ms.map(|ms| ms.max(0.0) as u64) }))
        .collect())
}

fn build_gpu_plan_states(
    pool: &crate::gpu_service::Pool,
    device_free: &[Option<f64>],
    out_of_service: &[bool],
) -> Vec<estimate::GpuPlanState> {
    let overlays = pool.gpu_status_overlays();
    let gpu_ids = pool.gpu_physical_ids();
    (0..device_free.len())
        .map(|d| {
            let overlay = gpu_ids.get(d).and_then(|gpu| overlays.get(gpu));
            estimate::GpuPlanState {
                ordinal: d,
                free_ms: device_free[d],
                out_of_service: out_of_service[d],
                tier1_capable: overlay.is_some_and(|o| o.tier1_capable),
                tier2_yield_eta_ms: overlay.and_then(|o| o.tier2_yield_eta_ms),
                warm_keys: overlay.map(|o| o.warm_models.clone()).unwrap_or_default(),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn estimate_widths_reads_live_scheduler_residency_overlays() {
        let dir = tempfile::tempdir().unwrap();
        let store = crate::storage::open(&dir.path().join("store")).unwrap();
        let cfg = serde_json::from_value::<crate::gpu_service::GpuConfig>(serde_json::json!({
            "devices": "0,1",
            "inventory": [
                {
                    "device_index": 0,
                    "device_name": "RTX PRO 6000",
                    "device_uuid": "GPU-est-0",
                    "driver_version": "570.0",
                    "memory_bytes": 96u64 << 30,
                    "pci_bus_id": "0000:01:00.0",
                    "compute_cap": "12.0",
                },
                {
                    "device_index": 1,
                    "device_name": "RTX PRO 6000",
                    "device_uuid": "GPU-est-1",
                    "driver_version": "570.0",
                    "memory_bytes": 96u64 << 30,
                    "pci_bus_id": "0000:02:00.0",
                    "compute_cap": "12.0",
                }
            ],
        }))
        .unwrap()
        .checked()
        .unwrap();
        let pool = crate::gpu_service::Pool::new(&dir.path().join("pool"), cfg, store.clone()).unwrap();
        let gpu0 = executor_api::PhysicalGpuId::new("GPU-est-0");
        pool.scheduler().residency_report(
            gpu0.clone(),
            1,
            executor_api::GpuResidency {
                gpu: gpu0.clone(),
                local_ordinal: 0,
                worker_incarnation: 1,
                nvml_free_bytes: 60u64 << 30,
                resident_models: vec![executor_api::ResidentModel {
                    construction: "gpu-minimax-h3".into(),
                    gpu: 0,
                    tier: executor_api::ResidencyTier::Gpu,
                    ..Default::default()
                }],
                ..Default::default()
            },
        );
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        let states = loop {
            let st = build_gpu_plan_states(&pool, &[Some(0.0), Some(0.0)], &[false, false]);
            if st[0].warm_keys.contains(&"gpu-minimax-h3".to_owned()) {
                break st;
            }
            assert!(std::time::Instant::now() < deadline, "overlay did not propagate");
            std::thread::sleep(std::time::Duration::from_millis(5));
        };
        assert_eq!(states.len(), 2);
        assert_eq!(states[0].warm_keys, vec!["gpu-minimax-h3".to_owned()]);
        assert!(states[1].warm_keys.is_empty());

        let service = crate::service::Service::open(
            &dir.path().join("svc"),
            &dir.path().join("gens"),
            2,
            store,
        )
        .unwrap();
        let planned = widths(&service, &pool, &[None]).unwrap();
        assert!(planned.is_empty());
        pool.stop().unwrap();
    }
}
