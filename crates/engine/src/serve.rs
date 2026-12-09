//! The machine role: `cozy machine serve` on this computer (Calcifer starts it when something
//! uses it), `--rental` on a pod; and the `engine` binary's modes, which Engine's and
//! Calcifer's tests run.
use crate::{
    config::{self, Flags},
    machine::grant::Lifetime,
};
use std::{io, process::ExitCode, sync::Arc};
use crate::{origin::Machine, storage::Store};

/// `cozy machine serve [--rental]`, from the arguments after `machine`: this computer's or a
/// pod's machine, until it stops.
pub fn main(args: impl IntoIterator<Item = std::ffi::OsString>) -> ExitCode {
    #[derive(clap::Parser)]
    #[command(name = "cozy machine serve", about = "Run this computer's machine (Engine)")]
    struct Serve {
        #[command(flatten)]
        flags: Flags,
    }
    let serve = <Serve as clap::Parser>::parse_from(args);
    machine(serve.flags.lifetime())
}

/// The machine's stable parent and supervised service. Exits the process on failure.
pub fn machine(lifetime: Lifetime) -> ExitCode {
    if let Err(error) = run(lifetime) {
        config::init_logs(None);
        tracing::error!("{error}");
        crate::machine::supervise::leave(1);
    }
    ExitCode::SUCCESS
}

fn run(lifetime: Lifetime) -> io::Result<()> {
    use crate::machine::{identity, provider::ProviderSelf, ssh, supervise, update};
    // Where this binary was started from, before anything can rename another over it.
    if let Err(error) = platform::exe::record(::api::VERSION) {
        eprintln!("cannot record this binary's launch path ({error}): it never activates another");
    }
    // Linux names the calling thread: this one, before any other starts.
    if let Err(error) = platform::process::set_name("engine") {
        if !error.is_unsupported() {
            eprintln!("cannot set Engine process name: {error}");
        }
    }
    // Whatever this process inherited (its own re-execution's credential pipe) reaches nothing
    // it starts; descriptors it hands on are handed explicitly. 3 to 5 stay reserved for them: a
    // log file at 5 would be read as the credential pipe. Windows hands on none.
    #[cfg(unix)]
    {
        platform::process::cloexec_from(3);
        platform::process::reserve_handed()?;
    }
    let mut config = config::load(lifetime)?;
    config::init_logs(Some(&config.logs));
    for warning in &config.warnings {
        tracing::warn!("{warning}");
    }
    // Windows forks nothing: this process is the stable parent until the service it starts as
    // this executable again returns here.
    #[cfg(windows)]
    let ready = supervise::supervise(
        &update::Paths::new(&config.grant.layout.engine(), &config.grant.layout.root),
        None,
    )?;
    let grant = &mut config.grant;
    // A pod's provider credential, kept from everything this machine starts: on its first start
    // this re-executes the machine without the key in its environment, before any thread.
    if lifetime == Lifetime::Rental {
        grant.provider = ProviderSelf::take(&grant.layout.root, &config.provider);
    }
    let paths = update::Paths::new(&grant.layout.engine(), &grant.layout.root);
    // An engine before this one that can't exit (cl-977) holds nothing this one waits on.
    identity::hold(&grant.layout, &crate::machine::stuck::current(&paths))?;
    if let Some(key) = grant.developer_key.as_deref() {
        if let Err(error) = ssh::start(key) {
            tracing::warn!("{error}");
        }
    }
    // The stable parent holds the listeners: a service that can't exit keeps no port from the next (cl-977).
    #[cfg(unix)]
    let listeners = {
        let local = grant.lifetime != Lifetime::Rental;
        crate::machine::net::Listeners::hold(&grant.layout.state, grant.listen_host, grant.worker_port, grant.webrtc_port, local)?
    };
    #[cfg(unix)]
    let ready = supervise::supervise(&paths, grant.provider.clone(), &listeners)?;
    #[cfg(unix)]
    let listeners = Some(listeners);
    #[cfg(windows)]
    let listeners = None;
    // The service: why it fails reaches its parent's rollback reason.
    config::reread(&mut config)
        .and_then(|()| run_machine(config, ready, listeners))
        .inspect_err(|error| update::service_failed(&paths, error))
}

/// The machine's async runtime: its API and its lifecycle, where every request in flight is a
/// task, never a thread. Made in the service, after the stable parent's fork. TensorFS fetches
/// on its own runtime (`fetch::runtime`).
fn machine_runtime() -> io::Result<&'static tokio::runtime::Runtime> {
    static RUNTIME: std::sync::OnceLock<tokio::runtime::Runtime> = std::sync::OnceLock::new();
    if let Some(runtime) = RUNTIME.get() {
        return Ok(runtime);
    }
    let runtime = tokio::runtime::Builder::new_multi_thread().worker_threads(2).thread_name("engine").enable_all().build()?;
    Ok(RUNTIME.get_or_init(|| runtime))
}

/// The state root's one owner: its lock held while the process lives, and the TensorFS store it
/// serves (which may live outside `root`), claimed for this machine alone. An earlier service that
/// can't exit (`stuck`) may still hold them: it runs no code again, and this one takes them over.
pub(crate) fn own(root: &std::path::Path, store: &std::path::Path, stuck: Option<&str>) -> io::Result<((std::fs::File, std::fs::File), Arc<Store>)> {
    std::fs::create_dir_all(root)?;
    let lock = std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(false)
        .open(root.join("owner.lock"))?;
    match (lock.try_lock(), stuck) {
        (Ok(()), _) => {}
        (Err(_), Some(holder)) => tracing::warn!("this state's lock is held by {holder}; this machine takes the state over"),
        (Err(_), None) => return Err(io::Error::new(io::ErrorKind::AlreadyExists, "state already has a machine owner")),
    }
    platform::durable::set_mode(root, 0o700)?;
    let store = crate::storage::open(store)?;
    // The store is this machine's alone, whatever path another machine names it by.
    let claim = crate::storage::claim(store.root(), stuck)?;
    Ok(((lock, claim), store))
}

/// `cozy machine probe-gpus` (the `machine-daemon` binary's `probe-gpus`): a process of its own opening the GPUs for the machine
/// (`machine::receipt::gpus`). Not for people.
pub fn probe_gpus(args: impl IntoIterator<Item = std::ffi::OsString>) -> ExitCode {
    crate::machine::receipt::probe_gpus(args)
}

/// `machine-daemon version --json`: what a candidate binary declares to the machine's update.
pub fn version() -> io::Result<()> {
    #[derive(serde::Serialize)]
    struct Version {
        name: &'static str,
        version: &'static str,
        #[serde(skip_serializing_if = "Option::is_none")]
        commit: Option<&'static str>,
        api: [&'static str; 1],
    }
    let record = Version {
        name: "machine-daemon",
        version: ::api::VERSION,
        commit: Some(::api::COMMIT),
        api: ["cozy.machine.v1"],
    };
    println!("{}", serde_json::to_string(&record)?);
    Ok(())
}

/// Runs the machine from its grant: identity and readiness under the machine root, the engine
/// under `var/lib/cozy/engine`, the API on the granted port.
fn run_machine(
    config: config::Config,
    mut ready: crate::machine::supervise::Ready,
    listeners: Option<crate::machine::net::Listeners>,
) -> io::Result<()> {
    let config::Config { grant, visible_devices, gpu_memory_limit, mode, display_pace, endpoint, logs, gpu_samples, dev, .. } = config;
    // A shared computer's own programs come first: from this thread, before the runtime's, the
    // background priority reaches every thread and process the machine starts (executors too).
    if mode == ::api::config::MachineMode::Shared {
        platform::process::background_process();
    }
    let runtime = machine_runtime()?;
    use crate::machine::{identity, receipt};
    let layout = grant.layout.clone();
    let lifetime = identity::open(&layout)?;
    let rental = grant.lifetime == Lifetime::Rental;
    let readiness = receipt::Readiness::open(Some(layout.bootstrap.join("readiness.json")), rental)?;
    if let Some(facts) = readiness.facts() {
        if receipt::boot_id(&facts).as_deref() != Some(lifetime.boot_id.as_str()) {
            return Err(io::Error::other("the retained readiness facts name another boot than this machine root"));
        }
    }
    let fresh = readiness.facts().is_none();
    // A rental admits whom its Hub's last lease named until the Hub answers again.
    let leased = match rental {
        true => crate::machine::lifecycle::kept_lease(&layout.state),
        false => vec![],
    };
    let keys = grant.keys(leased)?;
    let identity = crate::api::Leaf::machine(
        grant.worker_id.clone(),
        keys.clone(),
        lifetime,
        readiness,
    )?;
    // The machine answers before it does anything slow: its listener first, then its step as it
    // starts, so whoever watches it (a rental's Hub, Calcifer) hears a slow start, never silence.
    let crate::machine::net::Listeners { api, webrtc } = match listeners {
        Some(held) => held,
        None => crate::machine::net::Listeners::hold(&layout.state, grant.listen_host, grant.worker_port, grant.webrtc_port, !rental)?,
    };
    let boot = crate::api::Boot::new();
    api.set_nonblocking(true)?;
    let booting = runtime.spawn(crate::api::booting(api.try_clone()?, &identity, boot.clone())?);
    boot.at("store");
    let lifecycle = crate::machine::lifecycle::Lifecycle::open(
        layout.state.join("idle.json"),
        rental,
        fresh,
        grant.idle_ms,
    )?;
    let engine = layout.engine();
    let generations = engine.join("generations");
    let paths = crate::machine::update::Paths::new(&engine, &layout.root);
    // Earlier services that can't exit, which the stable parent recorded (cl-977).
    let stuck = crate::machine::stuck::current(&paths);
    let holder = stuck.first().map(|stuck| format!("the engine before this one ({})", stuck.line()));
    let (_owned, store) = own(&engine, &layout.store, holder.as_deref())?;
    if holder.is_some() {
        crate::storage::take_over_locks(store.root(), &generations);
    }
    // The machine's one downloader, held for its life: it reads the datacenter volume before the
    // Hub and fills it. A variable naming no mount point (the volume was not delivered) is none.
    boot.at("cache");
    let machine = Machine::new(store.clone(), layout.cache.as_deref())?;
    boot.at("journal");
    // Before the sweep: earlier executor scopes are found where this machine's go.
    if mode == api::config::MachineMode::Shared {
        contain(&engine);
    }
    // A tool that composes holds a CPU slot while it computes, and every run's output work takes one: one slot for every four cores.
    let cpu_slots = std::thread::available_parallelism().map_or(1, |cores| (cores.get() / 4).max(1));
    let service = crate::service::Service::open(&engine, &generations, cpu_slots, store.clone())?;
    crate::objects::restore(&service.engine)?;
    // A short store admit frees the machine's garbage before the store evicts a model.
    let reclaimer = Arc::downgrade(&service);
    store.on_short(move |incoming| reclaimer.upgrade().is_some_and(|service| service.reclaim_for(incoming)));
    // The jobs this root held (a preparation the restart ended counts as ended now): Status
    // reports the true deadline from the first frame.
    let (working, ended_ms) = service.engine.jobs(0)?;
    lifecycle.observe(crate::machine::lifecycle::Jobs { working, ended_ms }, lifecycle.epoch());
    // An update's activation holds queued runs; one that ends without its restart lets them start.
    // An admission or a follower letting go may start the idle clock.
    let (holding, executions) = (lifecycle.clone(), service.engine.clone());
    service.hold_while(move || holding.holding());
    lifecycle.on_change(move || executions.notify_activity());
    // An image's base interpreter holds this machine's PyTorch layer; elsewhere the machine owns one.
    let image_torch = layout.root.join("opt/cozy/python");
    let torch = match platform::paths::venv_python(&image_torch).is_file() {
        true => crate::published::layer::Torch::Image(image_torch),
        false => crate::published::layer::Torch::Own { engine: engine.clone(), wanted: Default::default() },
    };
    let sdk = crate::published::PackageSdk::selected(&paths.sdk(), crate::machine::uv::Uv::of(&layout.root, &engine, rental), torch.clone());
    boot.at("updates");
    let updates = crate::machine::update::Updates::open(
        paths.clone(),
        sdk.uv.clone(),
        sdk.python.clone(),
        service.engine.clone(),
        Some(lifecycle.clone()),
        Some(machine.clone()),
    )?;
    let (readiness, committing) = (identity.readiness.clone(), updates.clone());
    std::thread::Builder::new()
        .name("readiness-report".into())
        .spawn(move || {
            let updates = committing;
            readiness.wait_proved();
            // A Runtime update this process started on is now committed.
            if let Err(error) = updates.commit() {
                tracing::warn!("Runtime update commit: {error}");
            }
            // An update queued behind the one this restart ended starts now.
            updates.next(|code| crate::machine::supervise::leave(code));
            ready.report();
        })?;
    // A machine serves every package on its pool: its GPUs (the envelope, sorted by index; a
    // degree-K plan uses the first K) and deviceless executors, with the executor environment
    // the pod proofs used.
    boot.at("gpus");
    // After an engine that can't exit, a fresh process must still open the GPUs as an executor does (cl-977).
    let (mut gpus, mut gpu_problems, opened) = receipt::gpus(visible_devices.as_deref(), !stuck.is_empty());
    // A driver below CUDA 13.0's floor serves no GPU; the machine stays for CPU work.
    if let Some(why) = gpus.first().and_then(|gpu| platform::gpu::below_floor(&gpu.driver_version)) {
        gpu_problems.push(format!("{why}; until then this machine runs on its CPU"));
        gpus.clear();
    }
    gpu_problems.iter().for_each(|problem| tracing::error!("{problem}"));
    // GPUs the driver lists that a fresh process can't open serve nothing: an executor would fail or hang the same way.
    let broken = match (stuck.first(), opened) {
        (_, Ok(())) | (_, Err(_)) if gpus.is_empty() => None,
        (Some(before), Err(receipt::Unopened::Refused(why) | receipt::Unopened::Silent(why))) => Some((
            "stuck_in_driver",
            format!("the engine before this one can't exit ({}), and its GPUs can't be opened: {why}", before.line()),
        )),
        (None, Err(receipt::Unopened::Silent(why))) => Some(("stuck_in_driver", format!("its GPUs can't be opened: {why}"))),
        (None, Err(receipt::Unopened::Refused(why))) => Some(("gpus_unusable", format!("its GPUs can't be opened: {why}"))),
        (before, Ok(())) => {
            if let Some(before) = before {
                tracing::warn!("the engine before this one can't exit ({}); its GPUs still open, so this one serves", before.line());
            }
            None
        }
    };
    let broken = broken.map(|(code, message)| {
        tracing::error!("broken: {message}; it takes no work, and a rental releases itself");
        ::api::machine::Broken { code: code.into(), message }
    });
    if let Some(broken) = &broken {
        lifecycle.broken(&broken.message);
    }
    boot.at("pool");
    {
        let devices: Vec<String> = gpus.iter().map(|g| g.device_index.to_string()).collect();
        let home = engine.join("executor-home");
        std::fs::create_dir_all(&home)?;
        crate::private_io::keep_births_in(engine.join("private-executors"))?;
        let config = serde_json::json!({
            "devices": devices.join(","),
            "inventory": gpus,
            "problems": gpu_problems,
            "authorized_device_limit_bytes": null,
            "gpu_memory_limit": gpu_memory_limit,
            "display_pace": display_pace,
            "environment": {"PATH": "/usr/local/bin:/usr/bin:/bin", "LANG": "C.UTF-8", "HOME": home, "COZY_HOME": home},
            // `machine.mode`, else a rented pod is the machine's alone and anywhere else it is a guest.
            "host": {"mode": mode.name()},
            "image_kernels": (!gpus.is_empty() && broken.is_none()).then(|| image_kernels(&layout.root, &paths.sdk())).flatten(),
            "toolchain": crate::machine::toolchain::dir(&engine),
            "gpu_samples": gpu_samples,
            "dev": dev,
            "broken": broken.as_ref().map(|broken| format!("broken: {}", broken.message)),
        });
        let config = serde_json::from_value::<crate::gpu_service::GpuConfig>(config)
            .map_err(io::Error::other)?
            .checked()?;
        let store = store.clone();
        service.configure_pool(crate::gpu_service::Pool::new(
            &engine.join("gpu"),
            config,
            store,
        )?)?;
        if let Some(pool) = service.pool() {
            let pool = Arc::downgrade(&pool);
            updates.on_retire_native(Arc::new(move || {
                pool.upgrade().map_or(Ok(()), |pool| pool.retire_native_executors())
            }));
        }
        if let Err(error) = service.import_installed() {
            tracing::warn!("importing the installed environments: {error}");
        }
    }
    if !rental {
        let (lifecycle, engine, home) = (lifecycle.clone(), service.engine.clone(), grant.home.clone());
        let (released, parents, stopped, warm) = (service.clone(), service.clone(), service.clone(), service.clone());
        // A change of its controllers (`cozy machine authorize`, `--remove`) wakes its lifecycle.
        let (mut changes, woken) = (keys.subscribe(), service.engine.clone());
        runtime.spawn(async move {
            while changes.changed().await.is_ok() {
                woken.notify_activity();
            }
        });
        let (open, configured, authorizes) = (api.local_addr()?.ip().is_unspecified(), grant.listen_configured, home.clone());
        std::thread::Builder::new().name("local-lifecycle".into()).spawn(move || {
            crate::machine::lifecycle::exit_when_idle(
                lifecycle,
                engine,
                move || released.release_idle(),
                move || parents.release_parents(),
                move || stopped.stop(),
                // Kept up for its authorized controllers and for a warm set member it holds, unless
                // `cozy update` replaced its binary: it exits idle and Calcifer starts the new one.
                move || {
                    let swapped = crate::machine::binary::launch().is_some_and(|launch| launch.swapped());
                    (crate::machine::grant::authorized(&home) || warm.keeps_warm()) && !swapped
                },
                // On every interface exactly while another computer's controller is authorized.
                move || !configured && open != crate::machine::grant::authorized(&authorizes),
            )
        })?;
    }
    let own_hub = grant.hub.clone().filter(|_| rental);
    if let Some(hub) = own_hub.clone() {
        let sign = crate::machine::identity::worker_signer(&identity.key_pem)?;
        let hub = Arc::new(crate::machine::hub::Hub::new(hub, sign)?);
        let lifecycle = lifecycle.clone();
        let service = service.clone();
        let provider = grant.provider.clone();
        let state = layout.state.clone();
        // Its check-ins (reads of its keys) on a thread and runtime of their own: the Hub hears it while it serves, whatever its
        // API or a download or an install does meanwhile, and releases it only once it falls silent (cl-977).
        let check_ins = crate::machine::hub::Hub::for_check_ins(&hub)?;
        let leased = state.clone();
        std::thread::Builder::new().name("rental-check-ins".into()).spawn(move || {
            match tokio::runtime::Builder::new_current_thread().enable_all().build() {
                Ok(own) => own.block_on(crate::machine::lifecycle::keep_authority(Arc::new(check_ins), keys, leased)),
                Err(error) => tracing::error!("no runtime for the rental's check-ins ({error}): its Hub releases it once it hears nothing"),
            }
        })?;
        #[cfg(unix)]
        if let Some(own) = provider.clone() {
            runtime.spawn(crate::machine::provider::stop_when_asked(own));
        }
        std::thread::Builder::new()
            .name("rental-lifecycle".into())
            .spawn(move || {
                runtime.block_on(async {
                    crate::machine::speed::serve(hub.clone(), state);
                    crate::machine::lifecycle::release_when_idle(lifecycle, hub, provider, service.engine.clone()).await;
                });
                // The Hub accepted the release, or the rental ended itself: this process ends.
                crate::machine::supervise::leave(0);
            })?;
    }
    boot.at("api");
    let reach = reach(&api, grant.worker_port, endpoint.as_ref());
    let crate::api::Leaf { authority, cert_pem, key_pem, cert_der, readiness, started_at_ms } = identity;
    let identity = crate::api::MachineIdentity {
        authority,
        cert_pem,
        key_pem,
        cert_der,
        readiness,
        started_at_ms,
        lifecycle,
        hubs: own_hub.iter().map(|hub| (hub.origin.clone(), hub.worker_id.clone())).collect(),
        updates,
        webrtc,
        player: grant.webrtc_reach.clone(),
        webrtc_bound: None,
        store_logs: store.root().join("logs"),
        store: layout.store.clone(),
        logs,
        gpus,
        gpu_problems,
        gpu_memory_limit,
        gpu_samples,
        mode: mode.name(),
        torch,
        stuck: crate::machine::stuck::Before::watch(stuck, paths.clone(), broken.is_some()),
        broken,
    };
    // The boot answer ends before the API takes its listener: one server answers at a time.
    booting.abort();
    let _ = runtime.block_on(booting);
    start_api(
        &engine,
        &generations,
        identity,
        api,
        &machine,
        &service,
        sdk,
        // A run naming no Hub reads this rental's own Hub's public content.
        own_hub,
        reach,
    )?;
    drop(service);
    // The machine runs on its own threads until it is stopped.
    loop {
        std::thread::park();
    }
}

/// The image's Runtime interpreter and the executors' Runtime wheel, when both are here: the
/// machine compiles its kernels with them as it starts.
pub(crate) fn image_kernels(root: &std::path::Path, sdk: &std::path::Path) -> Option<serde_json::Value> {
    let python = root.join("opt/cozy/python/bin/python");
    let wheel = std::fs::read_dir(sdk).ok()?.flatten().map(|entry| entry.path()).find(|path| {
        path.file_name().is_some_and(|name| {
            let name = name.to_string_lossy();
            name.starts_with("cozy_runtime-") && name.ends_with(".whl")
        })
    })?;
    python.is_file().then(|| serde_json::json!({"python": python, "runtime_wheel": wheel}))
}


/// Wires the publisher, object store, runs table, call broker, warm sets and resumed runs
/// shared by both standalone `cozy machine serve` and in-process local hosting.
pub(crate) fn wire_runs(
    root: &std::path::Path,
    generations: &std::path::Path,
    identity: &crate::api::MachineIdentity,
    machine: &Arc<Machine>,
    service: &Arc<crate::service::Service>,
    sdk: crate::published::PackageSdk,
    own_hub: Option<crate::machine::grant::HubGrant>,
) -> io::Result<Arc<crate::runs::Runs>> {
    let publisher = crate::published::Publisher::new(sdk, machine.clone(), root);
    service.configure_publisher(publisher.clone());
    identity.updates.installs_with(publisher.clone());
    let objects = Arc::new(crate::objects::Objects::new(service.engine.clone()));
    service.engine.hold_memos(&objects);
    let runs = Arc::new(crate::runs::Runs {
        service: service.clone(),
        objects: objects.clone(),
        local: Arc::new(crate::local_source::LocalSources::new(objects, publisher.clone(), generations)),
        publisher,
        own_hub: own_hub
            .map(|hub| crate::hub::Source::new(&hub.origin, hub.ca_der, None))
            .transpose()
            .map_err(|e| io::Error::other(e.0))?,
        contexts: Default::default(),
        projection: Default::default(),
    });
    service.engine.on_settled(Box::new({
        let runs = Arc::downgrade(&runs);
        move |record| {
            if let Some(runs) = runs.upgrade() {
                runs.settled(record);
            }
        }
    }));
    crate::calls::Calls::configure(service, machine.clone(), Some(&runs))?;
    runs.restore_warm_sets()?;
    crate::runs::resume(&runs)?;
    Ok(runs)
}

#[allow(clippy::too_many_arguments)]
fn start_api(
    root: &std::path::Path,
    generations: &std::path::Path,
    identity: crate::api::MachineIdentity,
    listener: std::net::TcpListener,
    machine: &Arc<Machine>,
    service: &Arc<crate::service::Service>,
    sdk: crate::published::PackageSdk,
    own_hub: Option<crate::machine::grant::HubGrant>,
    reach: Option<String>,
) -> io::Result<()> {
    use crate::api;
    let runs = wire_runs(root, generations, &identity, machine, service, sdk, own_hub)?;
    listener.set_nonblocking(true)?;
    #[derive(serde::Serialize)]
    struct Ready<'a> {
        address: String,
        /// Where other computers reach it (`cozy machine add`): a pod's public address as its
        /// provider mapped it, this computer's LAN address when it listens on every interface.
        #[serde(skip_serializing_if = "Option::is_none")]
        reach: Option<String>,
        worker_id: &'a str,
        boot_id: &'a str,
        cert_pem: &'a str,
    }
    let ready = serde_json::to_vec(&Ready {
        reach,
        address: listener.local_addr()?.to_string(),
        worker_id: &identity.authority.worker_id,
        boot_id: &identity.authority.boot_id,
        cert_pem: &identity.cert_pem,
    })?;
    crate::machine::identity::write_atomic(&root.join("api-ready.json"), &ready, 0o600)?;
    let runtime = machine_runtime()?;
    std::thread::Builder::new()
        .name("machine-api".into())
        .spawn(move || {
            let result = runtime.block_on(async {
                api::serve(
                    tokio::net::TcpListener::from_std(listener)?,
                    identity,
                    runs,
                )
                .await
            });
            if let Err(error) = result {
                tracing::error!("machine API stopped: {error}");
            }
        })?;
    Ok(())
}
/// Where other computers reach the API `listener`: the provider's public mapping of `port` on a
/// pod, else this computer's LAN address (the one its default route leaves from) when it listens
/// on every interface; none on loopback.
pub(crate) fn reach(listener: &std::net::TcpListener, port: Option<u16>, provider: Option<&crate::machine::endpoint::Endpoint>) -> Option<String> {
    let bound = listener.local_addr().ok()?;
    if let Some(endpoint) = provider {
        let public = endpoint.ports.get(&port.unwrap_or(bound.port()).to_string())?;
        return Some(format!("{}:{public}", endpoint.public_host));
    }
    if !bound.ip().is_unspecified() {
        return None;
    }
    // A UDP connect picks the route and sends nothing.
    let probe = std::net::UdpSocket::bind("0.0.0.0:0").ok()?;
    probe.connect("1.1.1.1:53").ok()?;
    let lan = probe.local_addr().ok()?.ip();
    (!lan.is_loopback() && !lan.is_unspecified()).then(|| format!("{lan}:{}", bound.port()))
}

/// A shared machine and its executors under one memory limit the kernel keeps: varena's host
/// number (`varena::ledger::host::machine`), below what this computer's other programs need;
/// the host rule follows it from here. Where the host gives no such cgroup: one warning, and only
/// the in-process limits hold.
fn contain(engine: &std::path::Path) {
    use platform::contain;
    let contained = contain::contain(&contain::namespace(engine))
        .and_then(|root| match contain::follow(varena::ledger::host::machine) {
            Some(Ok(budget)) => Ok((root, budget)),
            Some(Err(error)) => Err(format!("its limit was not written: {error}")),
            None => Err("not contained".into()),
        });
    match contained {
        Ok((root, budget)) => tracing::info!(
            "memory: this machine and its executors are contained in {} at {:.1} GiB ({:.1} GiB kept for the computer's other programs)",
            root.display(), budget.max as f64 / GIB, budget.reserve as f64 / GIB
        ),
        Err(why) => tracing::warn!(
            "memory: the kernel does not contain this machine ({why}); a run that outgrows the computer is stopped only by the machine's own limits"
        ),
    }
}

const GIB: f64 = (1u64 << 30) as f64;
