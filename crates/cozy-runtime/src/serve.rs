//! The machine role: `cozy machine serve` (standalone on this computer, or `--rental` on a pod)
//! and the shared wiring used by in-process local hosting inside Calcifer.
use crate::{
    config::{self, Flags},
    machine::grant::Lifetime,
};
use std::{io, process::ExitCode, sync::Arc};
use crate::{origin::Machine, storage::Store};

/// `cozy machine serve [--rental] [--home <DIR>]`, from the arguments after `machine`: this
/// computer's or a pod's machine, until it stops.
pub fn main(args: impl IntoIterator<Item = std::ffi::OsString>) -> ExitCode {
    #[derive(clap::Parser)]
    #[command(name = "cozy machine serve", about = "Run this computer's machine (Engine)")]
    struct Serve {
        #[command(flatten)]
        flags: Flags,
    }
    let serve = <Serve as clap::Parser>::parse_from(args);
    machine_with_flags(&serve.flags)
}

/// The machine's stable parent and supervised service. Exits the process on failure.
pub fn machine(lifetime: Lifetime) -> ExitCode {
    let flags = Flags {
        rental: lifetime == Lifetime::Rental,
        ..Flags::default()
    };
    machine_with_flags(&flags)
}

fn machine_with_flags(flags: &Flags) -> ExitCode {
    if let Err(error) = run(flags) {
        config::init_logs(None);
        tracing::error!("{error}");
        crate::machine::supervise::leave(1);
    }
    ExitCode::SUCCESS
}

/// A panic's place in the source. Its message may hold what a run was given, so it's said nowhere.
fn panicked(panic: &std::panic::PanicHookInfo<'_>) {
    tracing::error!("panicked at {}", panic.location().map(ToString::to_string).unwrap_or_default());
}

fn run(flags: &Flags) -> io::Result<()> {
    let lifetime = flags.lifetime();
    let explicit_home = flags.home.as_deref();
    let allow_unpinned_kernels = flags.allow_unpinned_kernels;
    use crate::machine::{identity, provider::ProviderSelf, ssh, supervise, update};
    // Sanitize the daemon environment before any thread starts (cl-1379): retired security env
    // vars fail loudly; on Unix, off-allowlist vars trigger one clean re-exec.
    let pre_warnings = ::api::env::sanitize_daemon_process("machine", lifetime == Lifetime::Rental)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e.message.clone()))?;
    // Where this binary was started from, before anything can rename another over it.
    if let Err(error) = platform::exe::record(::api::version()) {
        eprintln!("cannot record this binary's launch path ({error}): it never activates another");
    }
    let _ = crate::registry::publish_discovered_runtime_schema_hashes();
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
    let mut config = config::load(lifetime, explicit_home)?;
    let (gpu_arbiter_socket, idle_vram_release_secs, idle_exit_secs) =
        config::arbiter_flags(flags)?;
    validate_allow_unpinned_kernels(
        allow_unpinned_kernels,
        strassen_kernels::pins::allow_unpinned_kernels_build_allowed(),
        config.dev,
    )?;
    if flags.fixed_build && allow_unpinned_kernels {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "--fixed-build takes no unpinned kernels"));
    }
    config.fixed_build = flags.fixed_build;
    config.identity = flags.identity.clone();
    config.allow_unpinned_kernels = allow_unpinned_kernels;
    config.gpu_arbiter_socket = gpu_arbiter_socket;
    config.idle_vram_release_secs = idle_vram_release_secs;
    config.idle_exit_secs = idle_exit_secs;
    config::init_logs(Some(&config.logs));
    std::panic::set_hook(Box::new(panicked));
    for warning in pre_warnings.iter().chain(config.warnings.iter()) {
        tracing::warn!("{warning}");
    }
    // Windows forks nothing: this process is the stable parent until the service it starts as
    // this executable again returns here.
    #[cfg(windows)]
    let ready = supervise::supervise(
        &update::Paths::new_in_home(&config.grant.layout.engine(), &config.grant.home).fixed(config.fixed_build),
        None,
    )?;
    let grant = &mut config.grant;
    // A pod's provider credential, kept from everything this machine starts: on its first start
    // this re-executes the machine without the key in its environment, before any thread.
    if lifetime == Lifetime::Rental {
        grant.provider = ProviderSelf::take(
            &grant.system_root,
            &config.provider,
            config.provider_api_origin.as_deref(),
        );
    }
    let paths = update::Paths::new_in_home(&grant.layout.engine(), &grant.home).fixed(config.fixed_build);
    // An engine before this one that can't exit (cl-977) holds nothing this one waits on.
    identity::hold(&grant.layout, &crate::machine::stuck::current(&paths))?;
    // Told who it is, it starts anew each time, on this computer or another one: neither the cards it had nor its idle clock are of this
    // start. Here and not in the service, whose restart after a crash is the same start going on.
    if config.identity.is_some() {
        crate::machine::receipt::forget(&grant.layout.bootstrap.join("readiness.json"))?;
    }
    if let Some(key) = grant.developer_key.as_deref().filter(|_| !config.fixed_build) {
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

/// The state root's one owner: its exclusive OS lock held while the process lives, and the
/// TensorFS store it serves (which may live outside `root`), claimed exclusively for this machine
/// alone. Even when an earlier service was recorded stuck (`stuck`), ownership requires acquiring
/// the real OS exclusive locks on both `root/owner.lock` and `<store>/owner.lock`; a still-held
/// lock is refused loudly so two writers can never run concurrently.
pub(crate) fn own(
    root: &std::path::Path,
    store: &std::path::Path,
    zero_trace: bool,
    stuck: Option<&str>,
) -> io::Result<(std::fs::File, crate::storage::SharedStoreWriter, Arc<Store>)> {
    std::fs::create_dir_all(root)?;
    let lock = std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(false)
        .open(root.join("owner.lock"))?;
    match (lock.try_lock(), stuck) {
        (Ok(()), _) => {}
        (Err(std::fs::TryLockError::WouldBlock), Some(holder)) => {
            tracing::warn!("this state's lock is still held by {holder}; refusing unlocked takeover");
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                format!("state already has a machine owner (lock still held by {holder})"),
            ));
        }
        (Err(std::fs::TryLockError::WouldBlock), None) => {
            return Err(io::Error::new(io::ErrorKind::AlreadyExists, "state already has a machine owner"));
        }
        (Err(std::fs::TryLockError::Error(error)), _) => return Err(error),
    }
    platform::durable::set_mode(root, 0o700)?;
    match crate::storage::open_writer(store, zero_trace, stuck) {
        Ok((writer, store)) => Ok((lock, writer, store)),
        Err(error) => {
            let _ = lock.unlock();
            Err(error)
        }
    }
}

/// Replace environment install locks held by a stuck earlier engine (cl-977).
pub(crate) fn take_over_install_locks(generations: &std::path::Path) {
    for path in std::fs::read_dir(generations.join(".locks")).into_iter().flatten().flatten().map(|e| e.path()) {
        let Ok(file) = std::fs::OpenOptions::new().read(true).write(true).open(&path) else { continue };
        if !matches!(file.try_lock(), Err(std::fs::TryLockError::WouldBlock)) { continue; }
        let fresh = path.with_extension("fresh");
        match std::fs::File::create(&fresh).and_then(|_| std::fs::rename(&fresh, &path)) {
            Ok(()) => tracing::warn!("{} was held by the engine before this one: taken over", path.display()),
            Err(error) => tracing::warn!("{} is held by the engine before this one, and isn't taken over: {error}", path.display()),
        }
    }
}

/// `cozy machine probe-gpus`: a process of its own opening the GPUs for the machine
/// (`machine::receipt::gpus`). Not for people.
pub fn probe_gpus(args: impl IntoIterator<Item = std::ffi::OsString>) -> ExitCode {
    crate::machine::receipt::probe_gpus(args)
}

/// Runs the machine from its grant: identity and readiness under the machine root, the engine
/// under `var/lib/cozy/engine`, the API on the granted port.
fn run_machine(
    config: config::Config,
    mut ready: crate::machine::supervise::Ready,
    listeners: Option<crate::machine::net::Listeners>,
) -> io::Result<()> {
    let config::Config {
        grant,
        visible_devices,
        gpu_memory_limit,
        models_budget,
        mode,
        endpoint,
        logs,
        gpu_samples,
        dev,
        vault_enabled,
        vault_quota_bytes,
        encrypt_objects,
        allow_unpinned_kernels,
        gpu_arbiter_socket,
        idle_vram_release_secs,
        idle_exit_secs,
        fixed_build,
        identity: told,
        ..
    } = config;
    if gpu_arbiter_socket.is_some() {
        // Guarantee the arbiter-managed engine process never opens NVML or `/dev/nvidia*`
        // (including via liveness samplers or fallback status paths); child workers exec fresh.
        platform::gpu::disable_nvml();
    }
    if allow_unpinned_kernels {
        tracing::warn!(
            target: crate::config::MACHINE,
            "--allow-unpinned-kernels active: bypassing pinned kernel SHA-256 digest enforcement (ABI/schema_hash/SM checks remain enforced)"
        );
    }
    // A shared computer's own programs come first: from this thread, before the runtime's, the
    // background priority reaches every thread and process the machine starts (executors too).
    if mode == ::api::config::MachineMode::Shared {
        platform::process::background_process();
    }
    let runtime = machine_runtime()?;
    use crate::machine::{identity, receipt};
    let layout = grant.layout.clone();
    let told = told.map(|file| crate::machine::own::Own::read(&file)).transpose()?;
    let lifetime = identity::open_as(&layout, told.as_ref())?;
    let hosted = told.is_some();
    let rental = grant.lifetime == Lifetime::Rental;
    let readiness = receipt::Readiness::open(
        Some(layout.bootstrap.join("readiness.json")),
        rental,
        gpu_arbiter_socket.is_some(),
    )?;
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
        rental,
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
    let booting = runtime.spawn(crate::api::booting(api.try_clone()?, &identity, boot.clone(), hosted)?);
    boot.at("store");
    let lifecycle = crate::machine::lifecycle::Lifecycle::open(
        layout.state.join("idle.json"),
        rental,
        fresh,
        grant.idle_ms,
        gpu_arbiter_socket.is_some(),
    )?;
    let engine = layout.engine();
    let generations = engine.join("generations");
    let paths = crate::machine::update::Paths::new(&engine, &layout.root).fixed(fixed_build);
    // Earlier services that can't exit, which the stable parent recorded (cl-977).
    let stuck = crate::machine::stuck::current(&paths);
    let holder = stuck.first().map(|stuck| format!("the engine before this one ({})", stuck.line()));
    if rental {
        crate::storage::normalize_rental_store_format(&layout.store)?;
    }
    let zero_trace = !lifecycle.is_local();
    let (_owner_lock, store_writer, store) = own(&engine, &layout.store, zero_trace, holder.as_deref())?;
    if lifecycle.is_local() { crate::reclaim::share(&store, models_budget); }
    if holder.is_some() {
        take_over_install_locks(&generations);
    }
    // The machine's one downloader, held for its life: it reads the datacenter volume before the
    // Hub and fills it. A variable naming no mount point (the volume was not delivered) is none.
    boot.at("cache");
    let machine = Machine::of_layout(store.clone(), &layout, lifecycle.is_local())?;
    boot.at("journal");
    // Before the sweep: earlier executor scopes are found where this machine's go.
    if mode == api::config::MachineMode::Shared {
        contain(&engine);
    }
    // A tool that composes holds a CPU slot while it computes, and every run's output work takes one: one slot for every four cores.
    let cpu_slots = std::thread::available_parallelism().map_or(1, |cores| (cores.get() / 4).max(1));
    let service = crate::service::Service::open_with_options(
        &engine,
        &generations,
        cpu_slots,
        store.clone(),
        zero_trace,
        encrypt_objects,
        true,
        crate::sealed_vault::swap,
        hosted,
    )?;
    service.configure_store_writer(store_writer.clone());
    let sealed_boot = service.engine.sealed_vault().is_some();
    if !sealed_boot {
        crate::objects::restore(&service.engine)?;
    }
    // A short store admit frees the machine's garbage before the store evicts a model.
    let reclaimer = Arc::downgrade(&service);
    store.on_short(move |incoming| reclaimer.upgrade().is_some_and(|service| service.reclaim_for(incoming)));
    // The jobs this root held (a preparation the restart ended counts as ended now): Status
    // reports the true deadline from the first frame. On a sealed_boot restart, encrypted
    // scopes are still locked so `observe` merges `(false, 0)` with `last_job_ended_ms`
    // persisted in `idle.json` (cl-1423).
    let (working, ended_ms) = if sealed_boot {
        (false, 0)
    } else {
        service.engine.jobs(0)?
    };
    lifecycle.observe(crate::machine::lifecycle::Jobs { working, ended_ms }, lifecycle.epoch());
    // An update's activation holds queued runs; one that ends without its restart lets them start.
    // An admission or a follower letting go may start the idle clock.
    let (holding, executions) = (lifecycle.clone(), Arc::downgrade(&service.engine));
    service.hold_while(move || holding.holding());
    lifecycle.on_change(move || {
        if let Some(executions) = executions.upgrade() {
            executions.notify_activity();
        }
    });
    boot.at("updates");
    let updates = crate::machine::update::Updates::open(
        paths.clone(),
        service.engine.clone(),
        Some(lifecycle.clone()),
        Some(machine.clone()),
    )?;
    if rental && !fixed_build {
        boot.at("rc-autoupdate");
        crate::machine::rc_autoupdate::sync_cozy_on_boot_entry(
            &paths,
            &grant.home,
            &updates,
            runtime.handle(),
            rental,
            dev,
            allow_unpinned_kernels,
        );
    }
    let (readiness, committing) = (identity.readiness.clone(), updates.clone());
    std::thread::Builder::new()
        .name("readiness-report".into())
        .spawn(move || {
            let updates = committing;
            readiness.wait_proved();
            // A Runtime update this process started on is now committed, readiness is reported to
            // the supervisor, and any queued update starts atomically once ready flips true.
            if let Err(error) = updates.commit_and_ready(
                || ready.report(),
                |code| crate::machine::supervise::leave(code),
            ) {
                tracing::warn!("Runtime update commit: {error}");
            }
        })?;
    // A machine serves every package on its pool: its GPUs (the envelope, sorted by index; a
    // degree-K plan uses the first K) and deviceless executors, with the executor environment
    // the pod proofs used.
    boot.at("gpus");
    // After an engine that can't exit, a fresh process must still open the GPUs as an executor does (cl-977).
    // When `--gpu-arbiter-socket` manages GPU leases, prefer `Welcome.gpus` before touching NVML
    // so the main engine process keeps zero `/dev/nvidia*` fds open while unleased, and defer
    // startup CUDA context probing (`GpuOpenCheck::Skipped`).
    let (mut gpus, mut gpu_problems, opened) = if let Some(socket_path) = gpu_arbiter_socket.as_ref() {
        if visible_devices.as_deref().is_some_and(|v| v.trim().is_empty()) {
            (Vec::new(), Vec::new(), receipt::GpuOpenCheck::Skipped)
        } else {
            let welcome = crate::arbiter_client::probe_welcome(
                &crate::arbiter_client::ArbiterClientConfig::new(socket_path),
            )
            .map_err(|err| {
                io::Error::other(format!(
                    "external GPU arbiter Welcome GPU inventory probe failed on {}: {err}",
                    socket_path.display()
                ))
            })?;
            let from_welcome = receipt::gpus_from_arbiter_welcome(
                &welcome.gpus,
                visible_devices.as_deref(),
            );
            if !from_welcome.is_empty() {
                (from_welcome, Vec::new(), receipt::GpuOpenCheck::Skipped)
            } else {
                let (probed, problems, check) =
                    receipt::gpus(visible_devices.as_deref(), !stuck.is_empty(), true);
                if probed.is_empty() {
                    return Err(io::Error::other(format!(
                        "external GPU arbiter on {} advertised no usable GPUs (Welcome.gpus is empty or missing)",
                        socket_path.display()
                    )));
                }
                (probed, problems, check)
            }
        }
    } else {
        receipt::gpus(visible_devices.as_deref(), !stuck.is_empty(), false)
    };
    // A driver below CUDA 13.0's floor serves no GPU; the machine stays for CPU work.
    if let Some(why) = gpus.first().and_then(|gpu| platform::gpu::below_floor(&gpu.driver_version)) {
        gpu_problems.push(why);
        gpus.clear();
    }
    gpu_problems.iter().for_each(|problem| tracing::error!("{problem}"));
    // GPUs the driver lists that a fresh process can't open serve nothing: an executor would fail or hang the same way.
    let broken = match (stuck.first(), opened) {
        (_, _) if gpus.is_empty() => None,
        (
            Some(before),
            receipt::GpuOpenCheck::Failed(
                receipt::Unopened::Refused(why) | receipt::Unopened::Silent(why),
            ),
        ) => Some((
            "stuck_in_driver",
            format!("the engine before this one can't exit ({}), and its GPUs can't be opened: {why}", before.line()),
        )),
        (None, receipt::GpuOpenCheck::Failed(receipt::Unopened::Silent(why))) => {
            Some(("stuck_in_driver", format!("its GPUs can't be opened: {why}")))
        }
        (None, receipt::GpuOpenCheck::Failed(receipt::Unopened::Refused(why))) => {
            Some(("gpus_unusable", format!("its GPUs can't be opened: {why}")))
        }
        (Some(before), receipt::GpuOpenCheck::Skipped) => {
            tracing::warn!(
                "the engine before this one can't exit ({}); startup CUDA open check was skipped/deferred under --gpu-arbiter-socket",
                before.line()
            );
            None
        }
        (None, receipt::GpuOpenCheck::Skipped) => None,
        (Some(before), receipt::GpuOpenCheck::Passed) => {
            tracing::warn!("the engine before this one can't exit ({}); its GPUs still open, so this one serves", before.line());
            None
        }
        (None, receipt::GpuOpenCheck::Passed) => None,
    };
    let broken = broken.map(|(code, message)| {
        tracing::error!("broken: {message}; it takes no work, and a rental releases itself");
        ::api::machine::Broken { code: code.into(), message }
    });
    if let Some(broken) = &broken {
        lifecycle.broken(broken.clone());
    }
    updates.set_sidecar_context(
        grant.home.clone(),
        gpus.clone(),
        runtime.handle().clone(),
        dev,
        allow_unpinned_kernels,
    );
    let downloads: crate::machine::local_sidecars::Downloads = Arc::new(|_| {});
    let sidecars = if !gpus.is_empty() && broken.is_none() {
        boot.at("sidecars");
        crate::machine::local_sidecars::ensure_on_boot(
            &paths,
            &grant.home,
            &updates,
            &gpus,
            runtime.handle(),
            rental,
            allow_unpinned_kernels,
            !working && !sealed_boot,
            &downloads,
        )
    } else {
        Ok(None)
    };
    let refused = sidecars.as_ref().err().inspect(|why| tracing::error!(target: crate::config::MACHINE, "{why}")).cloned();
    let sidecar_env = sidecars.ok().flatten();
    boot.at("pool");
    {
        let devices: Vec<String> = gpus.iter().map(|g| g.device_index.to_string()).collect();
        // Where nothing that lies in the machine's folders is run: the card's compiled programs begin anew with each start too.
        let programs = service.engine.memory_root().filter(|_| hosted).map(|memory| memory.join("programs"));
        let home = if let Some(programs) = &programs {
            programs.join("executor-home")
        } else if zero_trace {
            service.engine.run_data_root().join("executor-home")
        } else {
            engine.join("executor-home")
        };
        std::fs::create_dir_all(&home)?;
        crate::private_io::keep_births_in(engine.join("private-executors"))?;
        // Of a machine that runs as it was started, an ffmpeg in the home isn't: it's the system's, or one that came with Cozy.
        let tools = if fixed_build { "/usr/local/lib/cozy/tools".into() } else { grant.home.tools() };
        let mut executor_env = crate::launch_identity::default_executor_environment(&home, &tools);
        if let Some(ref provisioned) = sidecar_env {
            crate::machine::local_sidecars::apply_executor_env(&mut executor_env, provisioned);
        }
        let config = serde_json::json!({
            "devices": devices.join(","),
            "inventory": gpus,
            "problems": gpu_problems,
            "authorized_device_limit_bytes": null,
            "gpu_memory_limit": gpu_memory_limit,
            "environment": executor_env,
            "sidecar_dir": sidecar_env.as_ref().map(|p| p.lib_dir.clone()),
            // `machine.mode`, else a rented pod is the machine's alone and anywhere else it is a guest.
            "host": {"mode": mode.name()},
            "gpu_samples": gpu_samples,
            "dev": dev,
            "broken": broken.as_ref().map(|broken| format!("broken: {}", broken.message)),
            "zero_trace": zero_trace,
            "ephemeral_root": zero_trace.then(|| service.engine.run_data_root().to_path_buf()),
            "memory_root": service.engine.memory_root(),
            "programs_root": programs,
            "arbiter_managed": gpu_arbiter_socket.is_some(),
        });
        let config = serde_json::from_value::<crate::gpu_service::GpuConfig>(config)
            .map_err(io::Error::other)?
            .checked()?;
        let store = store.clone();
        let pool = crate::gpu_service::Pool::new(&engine.join("gpu"), config, store)?;
        // Attach the external GPU lease arbiter BEFORE `service.configure_pool` so no persisted
        // queued GPU run can ever dispatch unleased on startup (`P0-2`).
        if let Some(socket_path) = gpu_arbiter_socket.clone() {
            let mut arbiter_cfg = crate::arbiter_client::ArbiterClientConfig::new(&socket_path);
            arbiter_cfg.idle_vram_release =
                idle_vram_release_secs.map(std::time::Duration::from_secs);
            arbiter_cfg.idle_exit = idle_exit_secs.map(std::time::Duration::from_secs);
            let (used, engine) = (lifecycle.clone(), service.engine.clone());
            let unused_for: Arc<dyn Fn() -> Option<std::time::Duration> + Send + Sync> = Arc::new(move || {
                let epoch = used.epoch();
                let (working, ended_ms) = engine.jobs(used.ended_ms()).ok()?;
                let working = working || crate::private_io::working(&engine.projects());
                used.unused_for(crate::machine::lifecycle::Jobs { working, ended_ms }, epoch)
            });
            let park_service = service.clone();
            let on_park_now: Arc<dyn Fn(&str) -> bool + Send + Sync> = Arc::new(move |reason| {
                tracing::info!(
                    target: crate::config::MACHINE,
                    reason,
                    "clean park shutdown requested; draining engine state and exiting cleanly"
                );
                if reason == "idle_exit_timeout" {
                    // Never abort live non-GPU CPU/install runs on idle-exit timeout (`P0-5`).
                    // Returning `false` tells `ArbiterClient` to clear its park fence and wake
                    // `NodeScheduler` for any queued GPU work (`P1-2`).
                    match park_service.stop_unused() {
                        Ok(true) => crate::machine::supervise::leave(0),
                        Ok(false) => {
                            tracing::info!(
                                target: crate::config::MACHINE,
                                "idle exit deferred: non-GPU work became active"
                            );
                            return false;
                        }
                        Err(error) => {
                            tracing::warn!("idle exit stop failed ({error}); deferring exit");
                            return false;
                        }
                    }
                }
                match park_service.stop() {
                    Ok(true) => {}
                    Ok(false) => {
                        let _ = park_service.force_stop();
                    }
                    Err(error) => {
                        tracing::warn!(
                            "clean park stop reported error ({error}); forcing state flush"
                        );
                        let _ = park_service.force_stop();
                    }
                }
                crate::machine::supervise::leave(0);
            });
            let client =
                pool.attach_arbiter(arbiter_cfg, Some(on_park_now), Some(unused_for))?;
            tracing::info!(
                target: crate::config::MACHINE,
                socket = %socket_path.display(),
                server = %client.welcome().server_version,
                heartbeat_ms = client.welcome().heartbeat_interval_ms,
                vram_share_mib = ?client.vram_share_bytes().map(|b| b >> 20),
                idle_vram_release_secs = ?idle_vram_release_secs,
                idle_exit_secs = ?idle_exit_secs,
                "connected to external GPU lease arbiter"
            );
        }
        service.configure_pool(pool)?;
        service.complete_store_reconciliation()?;
        if let Some(pool) = service.pool() {
            if !gpus.is_empty() && broken.is_none() {
                if let Some(healer) = crate::machine::local_sidecars::SidecarHealer::new(
                    paths.clone(),
                    grant.home.clone(),
                    Arc::clone(&updates),
                    gpus.clone(),
                    runtime.handle().clone(),
                    rental,
                    allow_unpinned_kernels,
                    downloads,
                    refused,
                ) {
                    pool.set_sidecar_healer(Arc::new(healer));
                }
            }
            let pool_weak = Arc::downgrade(&pool);
            updates.on_retire_native(Arc::new(move || {
                pool_weak
                    .upgrade()
                    .map_or(Ok(()), |pool| pool.retire_native_executors())
            }));
        }
    }
    if !gpus.is_empty() && gpu_samples.is_none() && gpu_arbiter_socket.is_none() {
        let monitored: Vec<(u32, String)> = gpus
            .iter()
            .map(|g| (g.device_index, g.device_uuid.clone()))
            .collect();
        platform::gpu::start_monitor(&monitored);
    }
    let pairing = Arc::new(crate::machine::pair::PairingStore::new());
    if !rental {
        let (lifecycle, engine, home) = (lifecycle.clone(), service.engine.clone(), grant.home.clone());
        let (released, stopped, warm, kill_service) = (service.clone(), service.clone(), service.clone(), service.clone());
        let pairing_for_idle = pairing.clone();
        // A change of its controllers (`cozy machine authorize`, `--remove`) wakes its lifecycle.
        let (mut changes, woken) = (keys.subscribe(), service.engine.clone());
        runtime.spawn(async move {
            while changes.changed().await.is_ok() {
                woken.notify_activity();
            }
        });
        let (open, authorizes) = (!api.local_addr()?.ip().is_loopback(), home.clone());
        std::thread::Builder::new().name("local-lifecycle".into()).spawn(move || {
            crate::machine::lifecycle::exit_when_idle(
                lifecycle,
                engine,
                move || released.release_idle(),
                move || stopped.stop(),
                gpu_arbiter_socket.is_none(),
                // Kept up for its admitted peers and for a warm set member it holds, unless
                // `cozy update` replaced its binary: it exits idle and Calcifer starts the new one.
                move || {
                    let swapped = crate::machine::binary::launch().is_some_and(|launch| launch.swapped());
                    (crate::machine::grant::authorized(&home)
                        || warm.keeps_warm()
                        || pairing_for_idle.has_active())
                        && !swapped
                },
                // Beyond loopback exactly while a peer is admitted (`listen_host` picks the address, never opens it).
                move || open != crate::machine::grant::authorized(&authorizes),
                move |reason| {
                    kill_service
                        .pool()
                        .map_or(0, |pool| pool.kill_all_gpu_processes_nonblocking(reason))
                },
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
        let check_in_lifecycle = lifecycle.clone();
        if let Some(vault) = service.engine.sealed_vault() {
            runtime.spawn(crate::sealed_vault::let_go_with_keys(vault.clone(), keys.clone()));
        }
        std::thread::Builder::new().name("rental-check-ins".into()).spawn(move || {
            match tokio::runtime::Builder::new_current_thread().enable_all().build() {
                Ok(own) => own.block_on(crate::machine::lifecycle::keep_authority(
                    Arc::new(check_ins),
                    keys,
                    leased,
                    check_in_lifecycle,
                )),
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
                let kill_service = service.clone();
                runtime.block_on(async {
                    crate::machine::speed::serve(hub.clone(), state);
                    crate::machine::lifecycle::release_when_idle(
                        lifecycle,
                        hub,
                        provider,
                        service.engine.clone(),
                        move |reason| {
                            kill_service
                                .pool()
                                .map_or(0, |pool| pool.kill_all_gpu_processes_nonblocking(reason))
                        },
                    )
                    .await;
                });
                // The Hub accepted the release, or the rental ended itself: wipe ephemeral run data and exit. One that keeps projects closes them.
                service.engine.wipe_ephemeral();
                crate::machine::supervise::leave(0);
            })?;
    }
    boot.at("api");
    let reach_addrs = reach_addresses(&api, grant.worker_port, endpoint.as_ref());
    let reach = reach(&api, grant.worker_port, endpoint.as_ref());
    let vault_store = if !rental && vault_enabled && lifecycle.is_local() {
        Some(Arc::new(crate::vault_store::VaultStore::open(
            &engine.join("vaults"),
            vault_quota_bytes.unwrap_or(crate::vault_store::DEFAULT_QUOTA_BYTES),
        )?))
    } else {
        None
    };
    let remote_pair_listener = (!rental && reach_addrs.is_empty()).then(|| {
        Arc::new(crate::api::RemotePairListener {
            configured_listen_host: grant.configured_listen_host,
            worker_port: grant.worker_port,
            handle: std::sync::Mutex::new(None),
        })
    });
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
        webrtc_cert: std::sync::OnceLock::new(),
        store_logs: store.root().join("logs"),
        store: layout.store.clone(),
        logs,
        gpus,
        gpu_problems,
        gpu_memory_limit,
        gpu_samples,
        mode: mode.name(),
        stuck: crate::machine::stuck::Before::watch(stuck, paths.clone(), broken.is_some()),
        broken,
        reach_addresses: Arc::new(std::sync::RwLock::new(reach_addrs.clone())),
        home: grant.home.clone(),
        pairing,
        vault_store,
        remote_pair_listener,
    };
    // The boot answer ends before the API takes its listener: one server answers at a time.
    booting.abort();
    let _ = runtime.block_on(booting);
    start_api(
        &engine,
        identity,
        api,
        &machine,
        &service,
        // A run naming no Hub reads this rental's own Hub's public content.
        own_hub,
        reach,
        reach_addrs,
    )?;
    drop(service);
    // The machine runs on its own threads until it is stopped.
    loop {
        std::thread::park();
    }
}

/// Wires the publisher, object store, runs table, call broker, warm sets and resumed runs
/// shared by both standalone `cozy machine serve` and in-process local hosting.
pub(crate) fn wire_runs(
    machine: &Arc<Machine>,
    service: &Arc<crate::service::Service>,
    own_hub: Option<crate::machine::grant::HubGrant>,
) -> io::Result<Arc<crate::runs::Runs>> {
    let publisher = crate::published::Publisher::new(machine.clone());
    service.configure_publisher(publisher.clone());
    let objects = Arc::new(crate::objects::Objects::new(service.engine.clone()));
    service.engine.hold_memos(&objects);
    let runs = Arc::new(crate::runs::Runs {
        service: service.clone(),
        objects,
        publisher,
        own_hub: own_hub
            .map(|hub| crate::hub::Source::new(&hub.origin, hub.ca_der, None))
            .transpose()
            .map_err(|e| io::Error::other(e.0))?,
        contexts: Default::default(),
        projection: Default::default(),
        wasm_memo: Default::default(),
        need_fetches: Default::default(),
    });
    service.engine.on_settled(Box::new({
        let runs = Arc::downgrade(&runs);
        move |record| {
            if let Some(runs) = runs.upgrade() {
                runs.settled(record);
            }
        }
    }));
    service.engine.on_erased(Box::new({
        let runs = Arc::downgrade(&runs);
        move |project, left| {
            if let Some(runs) = runs.upgrade() {
                runs.erased(project, left);
            }
        }
    }));
    crate::calls::Calls::configure(service, machine.clone(), Some(&runs))?;
    if let Some(pool) = service.pool() {
        if let Err(error) = pool.wasm_packages().sweep_stale_leases(&service.engine) {
            tracing::warn!("startup wasm pin lease sweep failed: {error}");
        }
    }
    if service.engine.sealed_vault().is_none() {
        runs.restore_warm_sets()?;
        crate::runs::resume(&runs)?;
    }
    Ok(runs)
}

#[allow(clippy::too_many_arguments)]
fn start_api(
    root: &std::path::Path,
    identity: crate::api::MachineIdentity,
    listener: std::net::TcpListener,
    machine: &Arc<Machine>,
    service: &Arc<crate::service::Service>,
    own_hub: Option<crate::machine::grant::HubGrant>,
    reach: Option<String>,
    reach_addresses: Vec<String>,
) -> io::Result<()> {
    use crate::api;
    let runs = wire_runs(machine, service, own_hub)?;
    listener.set_nonblocking(true)?;
    #[derive(serde::Serialize)]
    struct Ready<'a> {
        address: String,
        /// Where other computers reach it (`cozy machine add`): a pod's public address as its
        /// provider mapped it, this computer's LAN address when it listens on every interface.
        #[serde(skip_serializing_if = "Option::is_none")]
        reach: Option<String>,
        /// All non-loopback candidate `host:port` endpoints (LAN, Tailscale/CGNAT, optional public).
        #[serde(skip_serializing_if = "Vec::is_empty")]
        reach_addresses: Vec<String>,
        worker_id: &'a str,
        boot_id: &'a str,
        cert_pem: &'a str,
    }
    let ready = serde_json::to_vec(&Ready {
        reach,
        reach_addresses,
        address: listener.local_addr()?.to_string(),
        worker_id: &identity.authority.worker_id,
        boot_id: &identity.authority.boot_id,
        cert_pem: &identity.cert_pem,
    })?;
    crate::machine::identity::write_atomic(&root.join("api-ready.json"), &ready, 0o600)?;
    let runtime = machine_runtime()?;
    // Sweep orphaned `wasm-pin:*` leases on sealed-vault unlock, private-project open, and
    // periodically so crashes/SIGKILLs never leak `i64::MAX` pin leases permanently.
    {
        let mut status_rx = crate::activity::status_changes();
        let service_weak = Arc::downgrade(service);
        runtime.spawn(async move {
            let mut interval = tokio::time::interval(std::time::Duration::from_secs(300));
            interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            interval.tick().await;
            loop {
                tokio::select! {
                    changed = status_rx.changed() => {
                        if changed.is_err() {
                            break;
                        }
                    }
                    _ = interval.tick() => {}
                }
                let Some(svc) = service_weak.upgrade() else {
                    break;
                };
                let Some(pool) = svc.pool() else {
                    continue;
                };
                let engine = svc.engine.clone();
                let cache = Arc::clone(pool.wasm_packages());
                let _ = tokio::task::spawn_blocking(move || {
                    if let Err(error) = cache.sweep_stale_leases(&engine) {
                        tracing::warn!("periodic wasm pin lease sweep failed: {error}");
                    }
                })
                .await;
            }
        });
    }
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
/// All non-loopback candidate `host:port` endpoints where peers can reach `listener`,
/// prioritized LAN first, then Tailscale/WireGuard CGNAT (`100.64.0.0/10`), then optional public address.
pub(crate) fn reach_addresses(
    listener: &std::net::TcpListener,
    port: Option<u16>,
    provider: Option<&crate::machine::endpoint::Endpoint>,
) -> Vec<String> {
    let Ok(bound) = listener.local_addr() else {
        return vec![];
    };
    let public = provider.and_then(|endpoint| {
        let mapped = endpoint.ports.get(&port.unwrap_or(bound.port()).to_string())?;
        Some(format!("{}:{mapped}", endpoint.public_host))
    });
    if bound.ip().is_unspecified() {
        let default_route = default_route_ipv4();
        #[cfg(unix)]
        let iface_ips = platform::net::ipv4_addresses();
        #[cfg(not(unix))]
        let iface_ips: Vec<std::net::Ipv4Addr> = Vec::new();
        return filter_and_order_reach_addresses(bound.port(), default_route, &iface_ips, public);
    }
    let mut candidates = Vec::new();
    if !bound.ip().is_loopback() && !bound.ip().is_unspecified() {
        candidates.push(bound.to_string());
    }
    if let Some(public) = public {
        candidates.push(public);
    }
    ::api::machine::order_peer_addresses(candidates)
}

/// Pure helper that filters out loopback/unspecified/multicast/link-local addresses and orders
/// candidates as LAN -> Tailscale/CGNAT (`100.64.0.0/10`) -> public, preserving the active
/// default-route LAN interface ahead of other local interfaces.
fn filter_and_order_reach_addresses(
    port: u16,
    default_route: Option<std::net::Ipv4Addr>,
    interface_ips: &[std::net::Ipv4Addr],
    public: Option<String>,
) -> Vec<String> {
    let usable = |ip: std::net::Ipv4Addr| {
        !ip.is_loopback() && !ip.is_unspecified() && !ip.is_multicast() && !ip.is_link_local()
    };
    let mut candidates: Vec<String> = Vec::new();
    if let Some(ip) = default_route.filter(|ip| usable(*ip)) {
        candidates.push(std::net::SocketAddr::new(ip.into(), port).to_string());
    }
    for &ip in interface_ips {
        if usable(ip) {
            candidates.push(std::net::SocketAddr::new(ip.into(), port).to_string());
        }
    }
    if let Some(public) = public {
        candidates.push(public);
    }
    ::api::machine::order_peer_addresses(candidates)
}

fn default_route_ipv4() -> Option<std::net::Ipv4Addr> {
    // A UDP connect picks the route and sends nothing.
    let probe = std::net::UdpSocket::bind("0.0.0.0:0").ok()?;
    probe.connect("1.1.1.1:53").ok()?;
    match probe.local_addr().ok()?.ip() {
        std::net::IpAddr::V4(v4) => Some(v4),
        std::net::IpAddr::V6(_) => None,
    }
}

/// Where other computers reach the API `listener`: the provider's public mapping of `port` on a
/// pod, else this computer's primary LAN/Tailscale address when it listens on every interface;
/// none on loopback.
pub(crate) fn reach(
    listener: &std::net::TcpListener,
    port: Option<u16>,
    provider: Option<&crate::machine::endpoint::Endpoint>,
) -> Option<String> {
    let bound = listener.local_addr().ok()?;
    if let Some(endpoint) = provider {
        let public = endpoint.ports.get(&port.unwrap_or(bound.port()).to_string())?;
        return Some(format!("{}:{public}", endpoint.public_host));
    }
    reach_addresses(listener, port, None).into_iter().next()
}

/// A shared machine and its executors under one memory limit the kernel keeps: varena's host
/// number (`varena::ledger::host::machine`), below what this computer's other programs need;
/// the host rule follows it from here. Where the host gives no such cgroup: one warning, and only
/// the in-process limits hold.
fn contain(engine: &std::path::Path) {
    use platform::contain;
    let contained = contain::contain(&contain::namespace(engine))
        .and_then(|root| match contain::follow(|facts| varena::ledger::host::machine(facts, 0)) {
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

/// Refuse `--allow-unpinned-kernels` on release/non-dev builds or when `dev = true` is not
/// enabled in config (`cl-1446`).
fn validate_allow_unpinned_kernels(
    requested: bool,
    build_allowed: bool,
    config_dev: bool,
) -> io::Result<()> {
    if !requested {
        return Ok(());
    }
    if !build_allowed {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "--allow-unpinned-kernels is only available in dev builds (debug or `--features dev-unpinned-kernels`)",
        ));
    }
    if !config_dev {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "--allow-unpinned-kernels requires `dev = true` in config.toml",
        ));
    }
    Ok(())
}

const GIB: f64 = (1u64 << 30) as f64;

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::Ipv4Addr;

    /// In a process of its own: a process has one panic hook.
    #[test]
    fn a_panic_is_said_by_its_place_alone() {
        let ran = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "serve::tests::a_panic", "--ignored", "--nocapture"])
            .output()
            .unwrap();
        let said = [ran.stdout, ran.stderr].map(|said| String::from_utf8_lossy(&said).into_owned()).concat();
        assert!(ran.status.success() && said.contains(&format!("panicked at {}", file!())), "{said}");
        assert!(!said.contains("field"), "{said}");
    }

    #[ignore = "run by a_panic_is_said_by_its_place_alone"]
    #[test]
    fn a_panic() {
        crate::config::init_logs(None);
        std::panic::set_hook(Box::new(super::panicked));
        let given = "a field, cafe\u{301}";
        // Cut within a letter: Rust's own words for it quote the whole text.
        assert!(std::panic::catch_unwind(|| given[..given.len() - 1].len()).is_err());
    }

    #[test]
    fn filter_and_order_reach_addresses_excludes_loopback_and_prioritizes_lan_tailscale_public() {
        let addrs = filter_and_order_reach_addresses(
            8443,
            Some(Ipv4Addr::new(192, 168, 1, 50)),
            &[
                Ipv4Addr::LOCALHOST,
                Ipv4Addr::UNSPECIFIED,
                Ipv4Addr::new(169, 254, 1, 2),
                Ipv4Addr::new(224, 0, 0, 1),
                Ipv4Addr::new(100, 88, 12, 34),
                Ipv4Addr::new(172, 17, 0, 1),
                Ipv4Addr::new(192, 168, 1, 50),
                Ipv4Addr::new(100, 88, 12, 34),
            ],
            Some("203.0.113.5:18443".into()),
        );
        assert_eq!(
            addrs,
            vec![
                "192.168.1.50:8443",
                "172.17.0.1:8443",
                "100.88.12.34:8443",
                "203.0.113.5:18443",
            ]
        );
    }

    #[test]
    fn allow_unpinned_kernels_refused_on_release_or_non_dev_config() {
        validate_allow_unpinned_kernels(false, false, false).unwrap();
        validate_allow_unpinned_kernels(false, true, false).unwrap();
        validate_allow_unpinned_kernels(true, true, true).unwrap();

        let rel_no_dev = validate_allow_unpinned_kernels(true, false, false).unwrap_err();
        assert_eq!(rel_no_dev.kind(), io::ErrorKind::InvalidInput);
        assert!(rel_no_dev.to_string().contains("dev builds"));

        let rel_with_dev = validate_allow_unpinned_kernels(true, false, true).unwrap_err();
        assert_eq!(rel_with_dev.kind(), io::ErrorKind::InvalidInput);
        assert!(rel_with_dev.to_string().contains("dev builds"));

        let dev_build_no_cfg = validate_allow_unpinned_kernels(true, true, false).unwrap_err();
        assert_eq!(dev_build_no_cfg.kind(), io::ErrorKind::InvalidInput);
        assert!(dev_build_no_cfg.to_string().contains("dev = true"));
    }

    #[test]
    fn own_refuses_contended_takeover_and_keeps_store_lock_until_store_drops() {
        let dir = tempfile::tempdir().unwrap();
        let state_root = dir.path().join("engine");
        let store_root = dir.path().join("store");

        let (lock_a, writer_a, store_a) = own(&state_root, &store_root, false, None).unwrap();
        // Contended takeover with a stuck-holder description MUST fail while A holds the locks.
        let err = own(&state_root, &store_root, false, Some("stuck pid 99")).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::AlreadyExists);

        // Releasing state lock + writer_a while store_a still lives MUST still block store takeover.
        drop(lock_a);
        drop(writer_a);
        let err = own(&state_root, &store_root, false, Some("stuck pid 99")).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::AlreadyExists);

        // Once the last writable store handle drops, takeover acquires real OS locks and excludes C.
        drop(store_a);
        // A process that another test starts just then holds its locks too, until it runs its own program.
        let until = std::time::Instant::now() + std::time::Duration::from_secs(10);
        let (lock_b, writer_b, store_b) = loop {
            match own(&state_root, &store_root, false, Some("stuck pid 99")) {
                Err(why) if why.kind() == io::ErrorKind::AlreadyExists && std::time::Instant::now() < until => std::thread::sleep(std::time::Duration::from_millis(5)),
                owned => break owned.unwrap(),
            }
        };
        let err_c = own(&state_root, &store_root, false, None).unwrap_err();
        assert_eq!(err_c.kind(), io::ErrorKind::AlreadyExists);
        drop((lock_b, writer_b, store_b));
    }
}
