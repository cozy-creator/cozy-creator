//! `cozy calcifer`, the role entry. One Calcifer per home, held by `calcifer.lock`. It serves the
//! loopback API as soon as its store is open and publishes its `Holder` record, the readiness
//! signal; only then does it take up what an earlier Calcifer left (runs, their outputs), while its
//! machines reattach in their own tasks. It runs until `POST /v1/down`, an update or a crash: the
//! login service keeps it up. Machines keep running what they accepted either way. Each startup
//! step is logged with its time, so a slow start names itself.
use std::{
    io::ErrorKind,
    net::Ipv4Addr,
    path::PathBuf,
    process::ExitCode,
    sync::Arc,
    time::{Duration, Instant},
};

use platform::{
    durable,
    lock::{Held, LockFile},
    paths::Home,
    process,
    service::{ServiceSpec, Services},
};
use ::api::{
    calcifer::{Holder, REFUSED},
    config::{self, Loaded},
    error::{Envelope, Error, Kind},
};
use tokio::net::TcpListener;
use tracing::{error, info, warn};

use crate::{
    Calcifer,
    api::{self, Api},
    machines::Machines,
};

fn configuration(explicit_home: Option<&std::path::Path>) -> Result<Loaded, Error> {
    config::load_daemon(explicit_home)
}

/// Why `serve` returned.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Stopped {
    /// Another Calcifer holds this home.
    AnotherHolds,
    /// `POST /v1/down`.
    Down,
    /// cozy updated itself (cl-978): the installed binary starts in its place.
    Updated,
}

/// `cozy calcifer`: exits 0 unless Calcifer could not start, which `refused.json` then says.
/// Its persistent diagnostics are the closed events in `health.log`.
pub fn main() -> ExitCode {
    main_with_home(None, false)
}

/// `cozy calcifer --once --home <DIR>`: how the cozy before an update sees that this one comes up on what it has (`cozy::try_out`, cl-978), so
/// every later release answers to it. In `DIR`, a copy made for that, Calcifer starts away from its port, answers one request of its own, and
/// stops; it exits 0 if it did. Nothing goes out from it: it asks no Hub, no provider, no machine and no other computer anything, starts no
/// engine and opens no project.
pub fn once(home: PathBuf) -> ExitCode {
    main_with_home(Some(home), true)
}

/// `cozy calcifer [--home <DIR>]`: daemon entrypoint accepting an explicit home on argv instead
/// of `COZY_HOME` (`cl-1379`, `cl-1380`).
pub fn main_with_home(explicit_home: Option<PathBuf>, once: bool) -> ExitCode {
    // Sanitize the daemon environment before any thread starts (cl-1379): retired security env
    // vars fail loudly; on Unix, off-allowlist vars trigger one clean re-exec.
    let pre_warnings = match ::api::env::sanitize_daemon_process("calcifer", false) {
        Ok(warnings) => warnings,
        Err(error) => {
            let fallback_home = explicit_home
                .as_deref()
                .map(Home::at)
                .or_else(|| std::env::home_dir().map(|u| Home::under(&u)));
            match fallback_home {
                Some(home) => {
                    let _ = refuse(&home, error);
                }
                None => emit_refusal_stderr(&error),
            }
            return ExitCode::FAILURE;
        }
    };
    // What Calcifer inherited never reaches its worker or helper children.
    #[cfg(unix)]
    platform::process::cloexec_from(3);
    // A panic says nothing on stderr; the health log names its place, never its message.
    std::panic::set_hook(Box::new(crate::health::panicked));
    // Before the runtime's workers start: Linux names the calling thread.
    if let Err(e) = process::set_name("calcifer")
        && !e.is_unsupported()
    {
        warn!("{e}");
    }
    let served = match configuration(explicit_home.as_deref()) {
        Ok(loaded) => match (loaded.config.declare_local())
            .and_then(|()| {
                let diagnostics = loaded.config.dev && loaded.config.calcifer.diagnostics;
                project_mount::set_diagnostics_log(
                    diagnostics.then(|| loaded.home.logs_dir().join("vault-provider.log")),
                );
                let engine_logs = loaded.config.machine.root(&loaded.home).join("var/lib/cozy/machine/logs");
                crate::health::install(&loaded.home, diagnostics, Some(engine_logs.as_path()).filter(|_| !once))
            })
            .and_then(|()| {
                for warning in pre_warnings.iter().chain(loaded.warnings.iter()) {
                    warn!("{warning}");
                }
                runtime(&loaded)
            })
        {
            // Stopped, Calcifer exits now: nothing left on the runtime holds the process (or its
            // service) past `down`.
            Ok(runtime) => {
                let served = runtime.block_on(serve(&loaded, once));
                runtime.shutdown_background();
                served
            }
            Err(error) => Err(refuse(&loaded.home, error)),
        },
        Err(error) => {
            let fallback_home = explicit_home
                .as_deref()
                .map(Home::at)
                .or_else(|| std::env::home_dir().map(|u| Home::under(&u)));
            match fallback_home {
                Some(home) => Err(refuse(&home, error)),
                None => {
                    emit_refusal_stderr(&error);
                    Err(error)
                }
            }
        }
    };
    match served {
        Ok(Stopped::Updated) => successor(explicit_home.as_deref()),
        Ok(Stopped::AnotherHolds) if once => ExitCode::FAILURE,
        Ok(_) => ExitCode::SUCCESS,
        Err(_) => ExitCode::FAILURE,
    }
}

/// The installed cozy's Calcifer in this one's place, once it let go of the home (cl-978): on Unix this process becomes it, so its
/// service manager (or none) holds the same process; on Windows it starts detached, as the CLI starts one, and this one exits.
fn successor(explicit_home: Option<&std::path::Path>) -> ExitCode {
    let loaded = match configuration(explicit_home) {
        Ok(loaded) => loaded,
        Err(e) => {
            error!("the updated cozy: {e}; the next cozy command starts it");
            return ExitCode::SUCCESS;
        }
    };
    let binary = match crate::cozy::installed(&loaded.home) {
        Ok(binary) => binary,
        Err(e) => {
            error!("the updated cozy: {e}; the next cozy command starts it");
            return ExitCode::SUCCESS;
        }
    };
    let mut args: Vec<std::ffi::OsString> = vec!["calcifer".into()];
    if let Some(dir) = explicit_home {
        args.push("--home".into());
        args.push(dir.as_os_str().to_owned());
    }
    info!(binary = %binary.display(), "Calcifer starts on the updated cozy");
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt as _;
        let e = std::process::Command::new(&binary).args(&args).exec();
        error!("starting {}: {e}; the next cozy command starts it", binary.display());
        ExitCode::SUCCESS
    }
    #[cfg(not(unix))]
    {
        let log = Some(loaded.home.calcifer_log());
        let env = ::api::env::daemon_launch_environment(false);
        if let Err(e) = process::detach_with_env(&binary, &args, log.as_deref(), Some(&env)) {
            error!("starting {}: {e}; the next cozy command starts it", binary.display());
        }
        ExitCode::SUCCESS
    }
}

/// Release Windows' working-directory lock before any runtime worker starts. A worker that parks gives its own freed memory
/// back (cl-870): what it allocated for a project no other thread can.
fn runtime(_loaded: &Loaded) -> Result<tokio::runtime::Runtime, Error> {
    #[cfg(windows)]
    {
        let directory = _loaded.home.calcifer();
        durable::private_dir(&directory)
            .map_err(|e| Error::new(Kind::Internal, "calcifer_home", e.to_string()))?;
        std::env::set_current_dir(directory)
            .map_err(|e| Error::new(Kind::Internal, "calcifer_working_directory", e.to_string()))?;
    }
    // Its threads' stacks (workers' and the blocking pool's): a render walk's poll nests large futures, about 9.4 MiB deep in a dev
    // build (scripts/dev-local.sh) and a `/fit` estimate up to 1.8 MiB in a release, measured from frame prologues (cl-1069).
    // Tokio's 2 MiB default crashed dev homes. Pages are committed only as touched.
    tokio::runtime::Builder::new_multi_thread()
        .thread_stack_size(32 << 20)
        .enable_all()
        .on_thread_park(platform::heap::parked)
        .build()
        .map_err(|e| Error::new(Kind::Internal, "calcifer_runtime", e.to_string()))
}

/// Error codes whose message and remedy never contain project paths or secrets and are therefore
/// safe to print directly to `stderr` (for `journalctl --user -u cozy-calcifer`).
fn is_safe_startup_diagnostic(code: &str) -> bool {
    code.starts_with("config_")
        || matches!(
            code,
            "use_ssh_requires_dev_mode"
                | "no_home"
                | "calcifer_port"
                | "calcifer_development_web"
                | "calcifer_home"
                | "calcifer_working_directory"
                | "calcifer_runtime"
                | "calcifer_health"
                | "calcifer_service"
                | "calcifer_store"
        )
}

fn emit_refusal_stderr(error: &Error) {
    if is_safe_startup_diagnostic(&error.code) {
        eprintln!("calcifer could not start ({}): {}", error.code, error.message);
        if let Some(remedy) = error.remedy.as_deref().filter(|r| !r.is_empty()) {
            eprintln!("remedy: {remedy}");
        }
    } else {
        eprintln!("calcifer could not start ({}); run `cozy doctor`", error.code);
    }
}

/// Logs why Calcifer cannot start (`<cache_dir>/logs/health.log`) and leaves it in
/// `<runtime_dir>/refused.json` for the CLI: the failed step's code as its cause, never its message.
/// Always writes an actionable non-secret diagnostic to `stderr` so service logs never show a
/// silent exit-1 failure.
fn refuse(home: &Home, error: Error) -> Error {
    emit_refusal_stderr(&error);
    crate::health::service_health(crate::health::HealthEvent::StartRefused);
    // Its code only (a message may name a project: health.rs, never project detail).
    error!(target: "cozy.service_health", code = %error.code, "Calcifer could not start");
    let envelope = serde_json::to_vec(&Envelope {
        error: Error::new(Kind::Unavailable, "calcifer_start_failed", "Calcifer could not start")
            .cause(error.code.clone())
            .next("cozy doctor"),
    })
    .expect("serializes");
    let written = home
        .open()
        .and_then(|()| durable::private_dir(&home.runtime_dir()))
        .and_then(|()| durable::replace(&home.calcifer_refused(), &envelope, 0o600));
    let _ = written;
    error
}

/// Where Calcifer listens unless `calcifer.port` says: the same port each start, so a page's origin,
/// and what it keeps there, outlive a restart.
const PORT: u16 = config::DEFAULT_CALCIFER_PORT;

/// The port asked for and no other; none asked for, the default or the next free one.
async fn listen(asked: Option<u16>, default: u16) -> std::io::Result<TcpListener> {
    let mut port = asked.unwrap_or(default);
    if port == 0 {
        return Err(std::io::Error::new(ErrorKind::InvalidInput, "Calcifer's port must be between 1 and 65535"));
    }
    loop {
        match TcpListener::bind((Ipv4Addr::LOCALHOST, port)).await {
            // Windows answers a reserved port with permission denied.
            Err(e) if asked.is_none() && port < u16::MAX && matches!(e.kind(), ErrorKind::AddrInUse | ErrorKind::PermissionDenied) => port += 1,
            bound => return bound,
        }
    }
}

#[cfg(test)]
mod home_tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};

    /// Every `cozy` looks at Calcifer's lock: one that looks while Calcifer starts isn't another Calcifer.
    #[test]
    fn a_cozy_that_looks_ends_no_starting_calcifer() {
        let dir = tempfile::tempdir().unwrap();
        let home = Home::at(dir.path());
        drop(hold(&home).unwrap().expect("a free home"));
        let (lock, looking) = (LockFile::new(home.calcifer_lock()), AtomicBool::new(true));
        std::thread::scope(|threads| {
            threads.spawn(|| {
                while looking.load(Ordering::Relaxed) {
                    let _ = lock.taken();
                }
            });
            let ended = (0..2_000).filter(|_| !matches!(hold(&home), Ok(Some(_)))).count();
            looking.store(false, Ordering::Relaxed);
            assert_eq!(ended, 0, "a starting Calcifer took a look for another Calcifer");
        });
        let _calcifer = hold(&home).unwrap().expect("a free home");
        assert!(hold(&home).unwrap().is_none(), "two Calcifers on one home");
    }
}

#[cfg(test)]
mod port_tests {
    use super::*;

    #[tokio::test]
    async fn explicit_port_is_exact_and_busy_port_is_refused() {
        let held = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
        let port = held.local_addr().unwrap().port();
        assert!(matches!(listen(Some(port), PORT).await.unwrap_err().kind(), ErrorKind::AddrInUse | ErrorKind::PermissionDenied));
        drop(held);
        let listener = listen(Some(port), PORT).await.unwrap();
        assert_eq!(listener.local_addr().unwrap(), (Ipv4Addr::LOCALHOST, port).into());
    }

    #[tokio::test]
    async fn unconfigured_port_uses_the_next_free_loopback_port() {
        let held = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
        let port = held.local_addr().unwrap().port();
        assert!(port < u16::MAX);
        let listener = listen(None, port).await.unwrap();
        let address = listener.local_addr().unwrap();
        assert!(address.ip().is_loopback());
        assert!(address.port() > port);
        assert_eq!(PORT, 8818);
        drop(held);
        let at_default = listen(None, port).await.unwrap();
        assert_eq!(at_default.local_addr().unwrap().port(), port);
    }

    #[tokio::test]
    async fn zero_never_requests_a_random_port() {
        assert_eq!(listen(Some(0), PORT).await.unwrap_err().kind(), ErrorKind::InvalidInput);
    }
}

/// Takes the home for this Calcifer; `None`: another has it.
fn hold(home: &Home) -> platform::Result<Option<Held>> {
    home.open()?;
    durable::private_dir(&home.calcifer())?;
    durable::private_dir(&home.runtime_dir())?;
    LockFile::new(home.calcifer_lock()).claim()
}

/// Serves `loaded.home` on `127.0.0.1`, at [`listen`]'s port, until `POST /v1/down`. `once`: until it has answered itself ([`once`]).
pub(crate) async fn serve(loaded: &Loaded, once: bool) -> Result<Stopped, Error> {
    // What Calcifer makes is its account's alone: a project's database and files, and what its children write (calcifer-access.md).
    #[cfg(unix)]
    let _ = rustix::process::umask(rustix::fs::Mode::from_raw_mode(0o077));
    let (home, port) = (&loaded.home, loaded.config.calcifer.port);
    crate::project::purge::set_window(loaded.config.calcifer.undo_seconds);
    let (began, mut steps) = (Instant::now(), Steps(Instant::now()));
    let failed = |error| refuse(home, error);
    let held = hold(home).map_err(|e| failed(Error::new(Kind::Internal, "calcifer_home", e.to_string())))?;
    let Some(held) = held else {
        info!("another Calcifer holds this home");
        return Ok(Stopped::AnotherHolds);
    };
    crate::project::bind_calcifer(&home.calcifer()).map_err(failed)?;
    // Only the holder announces: its birth is what `Services::stop` must end.
    let services = Services::new(home, &loaded.user_home);
    services
        .announce("calcifer")
        .map_err(|e| {
            failed(Error::new(
                Kind::Internal,
                "calcifer_service",
                e.to_string(),
            ))
        })?;
    let managed = services.available();
    crate::project::vault::set_systemd_scope(managed);
    // An update runs in the place of the version before, under the definition that one wrote. Only the installed cozy writes it.
    if managed && let Ok(installed) = crate::cozy::installed(home) {
        let exe = std::env::current_exe().and_then(|exe| exe.canonicalize());
        if matches!((exe, installed.canonicalize()), (Ok(exe), Ok(it)) if exe == it) {
            match services.renew(&ServiceSpec::calcifer(installed, home, ::api::env::daemon_launch_environment(false))) {
                Ok(true) => info!("Calcifer's service definition is this version's now"),
                Ok(false) => {}
                Err(e) => warn!("Calcifer's service definition stays the version before's: {e}"),
            }
        }
    }
    // The unit is delegated by now, and nothing of a project is in memory yet.
    if !once {
        cozy_runtime::in_process::apart(home, &loaded.config);
    }
    for warning in &loaded.warnings {
        warn!("{warning}");
    }
    steps.done("home");

    if !once {
        crate::project::vault::sweep_views(home);
        crate::cozy::forget_trials(home);
    }
    let calcifer = Calcifer::open(&home.calcifer()).map_err(|e| failed(Error::new(Kind::Internal, "calcifer_store", e.to_string())))?;
    steps.done("store");
    let listening = match once {
        true => TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await,
        false => listen(port, PORT).await,
    };
    let listener = match listening {
        Ok(listener) => listener,
        Err(e) => {
            calcifer.close();
            return Err(failed(
                Error::new(
                    Kind::Unavailable,
                    "calcifer_port",
                    format!("Calcifer cannot listen on 127.0.0.1:{}: {e}", port.unwrap_or(PORT)),
                )
                .remedy("free the port, or take calcifer.port out of config.toml to use the next free one"),
            ));
        }
    };
    let address = listener
        .local_addr()
        .map_err(|e| failed(Error::new(Kind::Internal, "calcifer_port", e.to_string())))?;
    // Dev mode: the page's code from this local Vite, served as Calcifer's own (page/development.rs).
    let development_web = loaded.config.calcifer.development_web.filter(|_| loaded.config.dev);
    if development_web.is_some_and(|development| development.port() == address.port()) {
        calcifer.close();
        return Err(failed(Error::new(Kind::Usage, "calcifer_development_web", "Vite and Calcifer must use different ports")));
    }
    // ::1 on the same port too, so no other account can take it and answer `localhost` there (loopback::LOCALHOST).
    let listener6 = TcpListener::bind((std::net::Ipv6Addr::LOCALHOST, address.port())).await.ok();
    crate::loopback::LOCALHOST.store(listener6.is_some(), std::sync::atomic::Ordering::Relaxed);
    crate::loopback::TIMING.store(
        loaded.config.dev && loaded.config.calcifer.diagnostics,
        std::sync::atomic::Ordering::Relaxed,
    );
    steps.done("listen");
    let mut token = [0; 32];
    getrandom::fill(&mut token).expect("the OS provides randomness");
    let token = hex::encode(token);
    let machines = match once {
        true => Machines::start_still(calcifer.clone(), home.clone(), &loaded.user_home, &loaded.config),
        false => Machines::start_serving(calcifer.clone(), home.clone(), &loaded.user_home, &loaded.config),
    };
    steps.done("machines");
    let api = Api::new(calcifer.clone(), machines.clone(), &token);
    api.browser_address.set(address).expect("listener address set once");
    if let Some(development) = development_web {
        api.development_web.set(development).expect("development web address set once");
    }
    // A service manager's stop (SIGTERM) is `down`, as graceful: the machine runs on.
    #[cfg(unix)]
    if let Ok(mut term) = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
        let stopping = api.clone();
        tokio::spawn(async move {
            if term.recv().await.is_none() { return; }
            info!("SIGTERM: stopping as down does");
            shutdown_after_signal(stopping).await;
        });
    }
    // Adopt live detached vault supervisors from an earlier Calcifer before publishing readiness
    // so the very first request sees unlocked vaults immediately (Owner decision 2026-12-13, #4398).
    if !once {
        tokio::task::block_in_place(|| crate::project::vault::adopt_live(&api));
    }
    steps.done("vaults");
    if !once {
        tokio::spawn(drop_old_measurements(api.clone()));
    }
    // Unlocked projects claim their pending rental order digest keys BEFORE `resume_asks` forgets
    // unclaimed project orders (cl-1367). Locked vaults are never touched and only follow pods
    // already placed on the Hub.
    if !once {
        api.projects.claim_boot_orders(&api).await;
        machines.resume_asks();
    }
    steps.done("asks");
    // The record before the first answer (cl-885): a client that reconnects across a restart with the last Calcifer's bearer is
    // refused, and finds this one's record, never none. Served first, a record that was slow to land (a busy disk) ended a watch.
    let holder = Holder {
        address,
        token,
        pid: std::process::id(),
        version: ::api::version().into(),
        started_at_ms: crate::store::now_ms(),
    };
    let mut record = serde_json::to_vec(&holder).expect("serializes");
    record.push(b'\n');
    // Nobody but itself is to find one that runs `once`.
    if !once && let Err(e) = held.publish(&record) {
        api.stop();
        machines.close();
        calcifer.close();
        return Err(failed(Error::new(
            Kind::Internal,
            "calcifer_home",
            e.to_string(),
        )));
    }
    let _ = std::fs::remove_file(home.calcifer_refused());
    let _ = std::fs::remove_file(home.calcifer().join(REFUSED));
    steps.done("record");
    let app = api::router(api.clone()).into_make_service_with_connect_info::<crate::loopback::Peer>();
    let server = tokio::spawn(
        axum::serve(listener, app.clone())
            .with_graceful_shutdown(api.stopped())
            .into_future(),
    );
    // `localhost` stops being Calcifer's the moment ::1's server ends.
    let server6 = listener6.map(|listener| {
        let serving = axum::serve(listener, app).with_graceful_shutdown(api.stopped()).into_future();
        tokio::spawn(async move {
            let ended = serving.await;
            crate::loopback::LOCALHOST.store(false, std::sync::atomic::Ordering::Relaxed);
            ended
        })
    });
    crate::health::service_health(crate::health::HealthEvent::Started);
    info!(%address, ms = began.elapsed().as_millis() as u64, "Calcifer serves");
    if once {
        answers(address, &holder.token).await.map_err(failed)?;
        api.stop();
    } else {
        // What an earlier Calcifer left is taken up beside the answers, never ahead of them: a big store's reads take what they
        // take on a cold, busy disk (cl-1010).
        let resuming = calcifer.clone();
        calcifer.spawn_task(async move {
            let began = Instant::now();
            let pruning = resuming.clone();
            match tokio::task::spawn_blocking(move || resuming.resume()).await {
                Ok(Ok(_)) => info!(target: "cozy.service_health", step = "resume", ms = began.elapsed().as_millis() as u64, "started"),
                Ok(Err(e)) => warn!("resuming what an earlier Calcifer left: {e}"),
                Err(e) => warn!("resuming what an earlier Calcifer left: {e}"),
            }
            let _ = tokio::task::spawn_blocking(move || pruning.prune_ended_machines()).await;
        });
        tokio::spawn(crate::hub::jobs::resume(api.clone()));
        crate::events::tell(api.clone());
        crate::tools::install_at_start(api.machines.hubs.home().clone());
        crate::gpu_use::start(api.clone());
        crate::project::previews(api.clone());
        crate::project::resume(&api);
        crate::project::purge::start(api.clone());
    }

    api.stopped().await;
    crate::health::service_health(crate::health::HealthEvent::Stopping);
    crate::project::vault::begin_shutdown();
    // What the stop waits for, each in order, is bounded by its deadline (`stop_deadline` ends what's left past it).
    let until = Instant::now() + STOP_WITHIN;
    let explicit_home = loaded.home.is_explicit().then(|| loaded.home.root().to_path_buf());
    // Who tries this one waits for its end.
    if !once {
        stop_deadline(api.clone(), explicit_home);
    }
    stop_step(StopStep::Answers);
    if let Ok(Err(e)) = server.await {
        warn!("the API server ended: {e}");
    }
    if let Some(server6) = server6
        && let Ok(Err(e)) = server6.await
    {
        warn!("the API server on ::1 ended: {e}");
    }
    // Checkpoint open project SQLite connections (encrypted and plain) before detaching from live
    // vault supervisors so no -wal/-shm is left uncheckpointed across restarts.
    stop_step(StopStep::Projects);
    tokio::task::block_in_place(|| api.projects.close_all_open(until));
    tokio::task::block_in_place(|| api.projects.close_lingering(until));
    // Owner decision (2026-12-13, #4398): detach handles to live vault supervisors without locking
    // or unmounting them; they remain alive in the OS login session and self-enforce deadlines.
    stop_step(StopStep::Views);
    tokio::task::block_in_place(crate::project::vault::detach_all);
    stop_step(StopStep::Machines);
    tokio::task::block_in_place(|| machines.close());
    stop_step(StopStep::Store);
    calcifer.close();
    drop(held);
    crate::health::service_health(crate::health::HealthEvent::Stopped);
    Ok(if api.updated() { Stopped::Updated } else { Stopped::Down })
}

/// Whether the Calcifer at `address` answers a request.
async fn answers(address: std::net::SocketAddr, token: &str) -> Result<(), Error> {
    let unanswered = |e: reqwest::Error| Error::new(Kind::Unavailable, "calcifer_unanswered", e.to_string());
    let client = reqwest::Client::builder().no_proxy().build().map_err(unanswered)?;
    client.get(format!("http://{address}/v1/status")).bearer_auth(token).send().await.and_then(reqwest::Response::error_for_status).map(drop).map_err(unanswered)
}

/// How long a stop may take once it's under way: no step waits on what may never come (an answer or a lock a stuck task holds) past
/// it. A service manager kills one later (launchd at 20 s, systemd at 90 s), and nothing kills one an update restarts.
const STOP_WITHIN: Duration = Duration::from_secs(15);

/// The steps of a stop, in order, the one it's on kept for its deadline to name.
#[derive(Clone, Copy)]
#[repr(u8)]
enum StopStep {
    Views = 1,
    Answers,
    Projects,
    Machines,
    Store,
}

static STOP_STEP: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

fn stop_step(step: StopStep) {
    STOP_STEP.store(step as u8, std::sync::atomic::Ordering::Relaxed);
}

/// Past [`STOP_WITHIN`], the step still going is said in the health log and Calcifer exits as
/// stopped (an update's successor starts in its place). Live detached vault supervisors remain
/// running and self-enforce their own deadlines. Runs on its own thread so a wedged runtime
/// cannot hold it.
fn stop_deadline(api: Arc<Api>, explicit_home: Option<PathBuf>) {
    let spawned = std::thread::Builder::new().name("stop-deadline".into()).spawn(move || {
        std::thread::sleep(STOP_WITHIN);
        let step = match STOP_STEP.load(std::sync::atomic::Ordering::Relaxed) {
            1 => "encrypted views",
            2 => "answers",
            3 => "projects",
            4 => "machines",
            _ => "store",
        };
        crate::health::stop_late(step);
        crate::health::service_health(crate::health::HealthEvent::Stopped);
        if api.updated() {
            let _ = successor(explicit_home.as_deref());
        }
        std::process::exit(0);
    });
    if let Err(e) = spawned {
        warn!("a stop with no deadline: {e}");
    }
}

/// Logs each startup step with the time it took.
struct Steps(Instant);

impl Steps {
    /// A start's step and how long it took, in the closed health log: a slow start names its slow step.
    fn done(&mut self, step: &'static str) {
        info!(target: "cozy.service_health", step, ms = self.0.elapsed().as_millis() as u64, "started");
        self.0 = Instant::now();
    }
}

/// How long a settled run keeps its measurements, the timing `cozy run watch` breaks down. They are
/// most of what a run stores, about 70 MB a day on a busy computer. Nothing else of a run is ever
/// dropped: its row, result, reason, outputs, logs and calls stay for good.
const MEASURED_FOR: Duration = Duration::from_secs(30 * 24 * 3600);

/// A service stop owns its drain until views close; only transient close refusals retry.
#[cfg(unix)]
async fn shutdown_after_signal(api: Arc<Api>) {
    let began = Instant::now();
    let mut reported: Option<(String, Instant)> = None;
    loop {
        // Listening before it asks: a view that closes meanwhile isn't missed. The vault clock tries each close again.
        let mut closed = std::pin::pin!(crate::project::vault::CLOSED.notified());
        closed.as_mut().enable();
        let error = match api.shutdown().await {
            Ok(_) => return,
            Err(error) => error,
        };
        if !matches!(error.code.as_str(), "project_busy" | "project_locked") {
            warn!(code = %error.code, "SIGTERM: cannot finish closing encrypted views; shutdown remains blocked");
            return;
        }
        if reported.as_ref().is_none_or(|(code, at)| code != &error.code || at.elapsed() >= Duration::from_secs(5)) {
            info!(code = %error.code, elapsed_ms = began.elapsed().as_millis() as u64,
                "SIGTERM: waiting for encrypted views to close");
            reported = Some((error.into_code(), Instant::now()));
        }
        tokio::select! {
            () = api.stopped() => return,
            () = closed => {},
        }
    }
}

/// Drops measurements past [`MEASURED_FOR`] from Calcifer's `state.db` and every unlocked
/// project's `project.db` (`cl-1255`), now and daily. Each write is followed by a pause as long
/// as it took, so a store's one writer is never held more than half the time.
async fn drop_old_measurements(api: Arc<Api>) {
    loop {
        let began = Instant::now();
        let before_ms = crate::store::now_ms() - MEASURED_FOR.as_millis() as i64;
        let dropped = tokio::task::spawn_blocking({
            let calcifer = api.calcifer.clone();
            move || {
                let _took = crate::took::Took::new("drop_measurements");
                calcifer.store().drop_measurements(before_ms)
            }
        })
        .await;
        match dropped {
            Ok(Ok(true)) => {
                tokio::time::sleep(began.elapsed()).await;
                continue;
            }
            Ok(Ok(false)) => {}
            Ok(Err(e)) => warn!("dropping old measurements: {e}"),
            Err(e) => warn!("dropping old measurements: {e}"),
        }
        if api.projects.drop_old_measurements_batch(&api, before_ms).await {
            tokio::time::sleep(began.elapsed()).await;
            continue;
        }
        tokio::time::sleep(Duration::from_secs(24 * 3600)).await;
    }
}
