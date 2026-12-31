//! The only persistent daemon diagnostics: closed health events and what took a second or more (`took`), never project detail.
//! A test's config can add its warnings (`calcifer.diagnostics`), which may name projects.
use std::{fs::OpenOptions, sync::Mutex};
use platform::{durable, paths::Home};
use tracing_subscriber::{Layer as _, layer::SubscriberExt as _, util::SubscriberInitExt as _};

pub(crate) enum HealthEvent { Started, Stopping, Stopped, StartRefused, MountUnread }

static DIAGNOSTICS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether a test's config keeps diagnostics (`calcifer.diagnostics`): a project's go in its own log (`private_io::diagnose`).
pub(crate) fn diagnostics() -> bool {
    DIAGNOSTICS.load(std::sync::atomic::Ordering::Relaxed)
}

pub(crate) fn install(home: &Home, diagnostics: bool, engine_logs: Option<&std::path::Path>) -> Result<(), ::api::error::Error> {
    DIAGNOSTICS.store(diagnostics, std::sync::atomic::Ordering::Relaxed);
    let failed = || ::api::error::Error::new(::api::error::Kind::Internal, "calcifer_health", "Cozy can't open its health record.");
    home.open()
        .and_then(|()| durable::private_dir(&home.calcifer()))
        .and_then(|()| durable::private_dir(&home.logs_dir()))
        .map_err(|_| failed())?;
    cleared(home);
    let open = |path: std::path::PathBuf| -> Result<std::fs::File, ::api::error::Error> {
        let mut options = OpenOptions::new();
        options.create(true).append(true);
        #[cfg(unix)] {
            use std::os::unix::fs::OpenOptionsExt as _;
            options.mode(0o600).custom_flags(rustix::fs::OFlags::NOFOLLOW.bits() as i32);
        }
        let file = options.open(path).map_err(|_| failed())?;
        #[cfg(unix)] {
            use std::os::unix::fs::{MetadataExt as _, PermissionsExt as _};
            let metadata = file.metadata().map_err(|_| failed())?;
            if !metadata.is_file() || metadata.uid() != rustix::process::geteuid().as_raw() { return Err(failed()); }
            file.set_permissions(std::fs::Permissions::from_mode(0o600)).map_err(|_| failed())?;
        }
        Ok(file)
    };
    let layer = tracing_subscriber::fmt::layer()
        .with_ansi(false)
        .with_target(false)
        .with_writer(Mutex::new(open(home.calcifer_health())?))
        .with_filter(tracing_subscriber::filter::filter_fn(|meta| matches!(meta.target(), "cozy.service_health" | crate::took::TARGET | crate::prefetch::TARGET)));
    let warnings = diagnostics.then(|| open(home.logs_dir().join("diagnostics.log"))).transpose()?.map(|file| {
        tracing_subscriber::fmt::layer()
            .with_ansi(false)
            .with_writer(Mutex::new(file))
            .with_filter(tracing_subscriber::filter::LevelFilter::WARN)
    });
    let engine = engine_logs.and_then(|dir| {
        cozy_runtime::config::log_layer(dir)
            .map_err(|e| eprintln!("engine: no log file in {}: {e}", dir.display()))
            .ok()
    });
    tracing_subscriber::registry().with(layer).with(warnings).with(engine).try_init().map_err(|_| failed())?;
    Ok(())
}

/// The health log an earlier build wrote goes, once: its `cozy.prefetch` lines named projects' folders and boxes (cl-1123, cl-1895).
fn cleared(home: &Home) {
    const CLEARED: &[u8] = b"cl-1895\n";
    let marker = home.calcifer().join("health.cleared");
    if std::fs::read(&marker).is_ok_and(|by| by == CLEARED) {
        return;
    }
    let mut gone = true;
    for dir in [home.calcifer(), home.logs_dir()] {
        for name in ["health.log", "health.log.1"] {
            let removed = std::fs::remove_file(dir.join(name));
            gone &= removed.is_ok() || !dir.join(name).exists();
        }
    }
    // One that's held open goes at a later start.
    if gone { let _ = std::fs::write(marker, CLEARED); }
}

pub(crate) fn service_health(event: HealthEvent) {
    let event = match event {
        HealthEvent::Started => "started",
        HealthEvent::Stopping => "stopping",
        HealthEvent::Stopped => "stopped",
        HealthEvent::StartRefused => "start_refused",
        // An encrypted project's mount state could not be read; its session was kept as mounted.
        HealthEvent::MountUnread => "mount_unread",
    };
    tracing::info!(target: "cozy.service_health", event, pid = std::process::id(), version = env!("CARGO_PKG_VERSION"));
}

/// A stop past its deadline: the step it was still on, as Calcifer exits anyway.
pub(crate) fn stop_late(step: &'static str) {
    tracing::info!(target: "cozy.service_health", event = "stop_late", step, pid = std::process::id(), version = env!("CARGO_PKG_VERSION"));
}

/// A panic's place in the source. Its message may hold a project's data, so it goes nowhere. The vault clock goes on after one and may meet
/// it again, so it says each place once.
pub(crate) fn panicked(panic: &std::panic::PanicHookInfo<'_>) {
    static SAID: Mutex<std::collections::BTreeSet<String>> = Mutex::new(std::collections::BTreeSet::new());
    let at = panic.location().map(ToString::to_string).unwrap_or_default();
    if std::thread::current().name() == Some(crate::project::vault::CLOCK)
        && !SAID.lock().unwrap_or_else(std::sync::PoisonError::into_inner).insert(at.clone())
    {
        return;
    }
    tracing::info!(target: "cozy.service_health", event = "panicked", at, pid = std::process::id(), version = env!("CARGO_PKG_VERSION"));
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What an earlier Cozy wrote of projects goes at the first start, and only then.
    #[test]
    fn an_earlier_health_log_goes_once() {
        let dir = tempfile::tempdir().unwrap();
        let home = Home::under(dir.path());
        home.open().unwrap();
        for dir in [home.calcifer(), home.logs_dir()] { std::fs::create_dir_all(dir).unwrap(); }
        let logs = [home.calcifer().join("health.log"), home.calcifer_health(), home.logs_dir().join("health.log.1")];
        let write = || logs.iter().for_each(|log| std::fs::write(log, "/film: Performer isn't guessed").unwrap());
        for by in [None, Some("cl-1123\n")] {
            write();
            if let Some(by) = by { std::fs::write(home.calcifer().join("health.cleared"), by).unwrap(); }
            cleared(&home);
            assert!(logs.iter().all(|log| !log.exists()), "{by:?}");
        }
        write();
        cleared(&home);
        assert!(logs.iter().all(|log| log.exists()));
    }

    /// No line of a prediction reaches Calcifer's log, of an ordinary project either. Nor does why its files couldn't go ahead to a machine.
    #[tokio::test]
    async fn a_prediction_names_no_project_in_the_log() {
        #[derive(Clone, Default)]
        struct Log(std::sync::Arc<Mutex<Vec<u8>>>);
        impl std::io::Write for Log {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().extend(bytes);
                Ok(bytes.len())
            }
            fn flush(&mut self) -> std::io::Result<()> { Ok(()) }
        }
        let (log, dir) = (Log::default(), tempfile::tempdir().unwrap());
        let to = log.clone();
        let subscriber = tracing_subscriber::fmt().with_writer(move || to.clone()).finish();
        let _listens = tracing::subscriber::set_default(subscriber);
        let folder = dir.path().to_string_lossy().into_owned();
        crate::prefetch::say(&folder, || "Performer isn't guessed: a red fox".into());
        let calcifer = crate::Calcifer::open(&dir.path().join("calcifer")).unwrap();
        let input = crate::StagedInput { path: dir.path().join("files/gone.png"), digest: ::api::ids::Digest::of(b"gone"), length: 4 };
        let project = crate::project::Located::named("a-project", dir.path());
        let file = crate::AheadFile { project, folder: folder.clone(), boxes: vec!["Performer".into()], encrypted: false, input };
        calcifer.carry_ahead([("rental".to_owned(), vec![file])].into());
        for _ in 0..500 {
            if crate::lock(&calcifer.ahead.failed).contains("rental") { break; }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        let said = String::from_utf8(log.0.lock().unwrap().clone()).unwrap();
        assert!(said.contains("nothing more goes ahead to rental for now: a project's files didn't go\n"), "{said}");
        assert!(!said.contains(&folder) && !said.contains("Performer") && !said.contains("fox"), "{said}");
    }
}
