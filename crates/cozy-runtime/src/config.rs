//! Engine's configuration: the binary's one load ([`api::config`]: the `[machine]` table
//! of `~/.cozy/config.toml`, then a pod's environment), the command line's lifetime, and the
//! grant judged from them. Nothing else in Engine reads the environment; the processes it starts
//! inherit [`api::config::environment`], filtered.
use crate::machine::{
    endpoint::Endpoint,
    grant::{Grant, Lifetime},
};
use api::{
    config::{self as shared, EncryptObjects, Loaded, MachineConfig, MachineMode},
    env::{self, RENTAL_ENV},
};
use std::{
    collections::BTreeMap,
    io,
    path::{Path, PathBuf},
};

/// `cozy machine serve`: this computer's standalone machine, or with `--rental` a provider's pod.
#[derive(Clone, Debug, Default, PartialEq, Eq, clap::Args)]
pub struct Flags {
    /// A provider's pod: Hub lease, readiness receipt, idle release.
    #[arg(long)]
    pub rental: bool,
    /// Explicit Cozy home directory (argv handoff, replaces `COZY_HOME` for daemons).
    #[arg(long, value_name = "DIR")]
    pub home: Option<PathBuf>,
    /// Dev-only explicit CLI override permitting unpinned local kernel sidecars (`cl-1446`;
    /// bypasses pinned SHA-256 digest enforcement while still enforcing ABI/schema_hash/SM checks).
    #[arg(long = "allow-unpinned-kernels", hide = true)]
    pub allow_unpinned_kernels: bool,
    /// Unix domain socket path for an external GPU lease arbiter (`cozy-arbiter/1`, Unix only).
    /// When set, the machine relies on the arbiter for idle shutdown (via `ParkNow` or
    /// `--idle-exit-secs`) and never auto-exits on `idle.json` by itself, even if the socket drops.
    #[arg(long = "gpu-arbiter-socket", value_name = "PATH")]
    pub gpu_arbiter_socket: Option<PathBuf>,
    /// Drop resident GPU weights and voluntarily release any held arbiter lease after N idle
    /// seconds while keeping the engine warm in host RAM.
    #[arg(long = "idle-vram-release-secs", value_name = "SECS")]
    pub idle_vram_release_secs: Option<u64>,
    /// Drain/flush engine state and exit cleanly (exit code 0) after N idle seconds.
    #[arg(long = "idle-exit-secs", value_name = "SECS")]
    pub idle_exit_secs: Option<u64>,
    /// Run as started, for a machine that is updated by starting it from another image: it takes no update from anyone, fetches no
    /// build, and serves no SSH.
    #[arg(long = "fixed-build")]
    pub fixed_build: bool,
    /// Be the machine that FILE says (JSON, in memory).
    #[arg(long = "identity", value_name = "FILE", requires_all = ["rental", "fixed_build"])]
    pub identity: Option<PathBuf>,
}

impl Flags {
    pub fn lifetime(&self) -> Lifetime {
        match self.rental {
            true => Lifetime::Rental,
            false => Lifetime::Local,
        }
    }
}

/// One machine's configuration.
pub(crate) struct Config {
    pub grant: Grant,
    /// CUDA_VISIBLE_DEVICES as the launcher set it: indices or UUIDs; empty is no GPU.
    pub visible_devices: Option<String>,
    /// The most memory each GPU offers (`machine.gpu_memory_limit`).
    pub gpu_memory_limit: Option<u64>,
    /// The most that models may take of a person's own computer (`machine.models_budget`).
    pub models_budget: Option<u64>,
    /// How it shares its computer: `machine.mode`, else a rental dedicated and anything else shared.
    pub mode: MachineMode,
    /// The provider's public mapping of this pod's ports: where other computers reach it.
    pub endpoint: Option<Endpoint>,
    /// The provider's names, for [`crate::machine::provider::ProviderSelf::take`] (rentals only).
    pub provider: BTreeMap<String, String>,
    /// Dev-only loopback stand-in provider origin (`machine.provider_api_origin` when `dev = true`).
    pub provider_api_origin: Option<String>,
    /// Explicit `--home` path from argv, retained for `reread`.
    pub explicit_home: Option<PathBuf>,
    /// Where this machine's own log rolls: `<root>/var/lib/cozy/machine/logs`.
    pub logs: PathBuf,
    /// What the load ignored, said once the log is up.
    pub warnings: Vec<String>,
    /// Tests only: recorded GPU readings every call reads (`machine.gpu_samples`, when `dev = true`).
    pub gpu_samples: Option<PathBuf>,
    /// Top-level `dev = true`: unhides dev-only config keys and features.
    pub dev: bool,
    /// Whether this local machine serves zero-knowledge encrypted project vault sync (`machine.vault_enabled`).
    /// Always false on ephemeral rentals.
    pub vault_enabled: bool,
    /// Optional ciphertext storage quota for `<engine_root>/vaults/` (`machine.vault_quota_bytes`).
    pub vault_quota_bytes: Option<u64>,
    /// Whether worker run objects and results are encrypted at rest (`machine.encrypt_objects`).
    /// Defaults to `Off` for local machines and `Ephemeral` for `--rental`.
    pub encrypt_objects: EncryptObjects,
    /// Explicit CLI override (`cozy machine serve --allow-unpinned-kernels`) permitting unpinned
    /// local kernel sidecars while keeping ABI/schema_hash/SM checks active (`cl-1446`).
    pub allow_unpinned_kernels: bool,
    /// Optional Unix socket path for an external GPU lease arbiter (`cr-721`).
    pub gpu_arbiter_socket: Option<PathBuf>,
    /// Optional idle VRAM release threshold in seconds (`cr-721`).
    pub idle_vram_release_secs: Option<u64>,
    /// Optional idle clean-exit threshold in seconds (`cr-721`).
    pub idle_exit_secs: Option<u64>,
    /// It runs only the program it was started as (`--fixed-build`).
    pub fixed_build: bool,
    /// Who it's told it is (`--identity`).
    pub identity: Option<PathBuf>,
}

/// The three settings of a GPU that another program hands out.
pub(crate) fn arbiter_flags(flags: &Flags) -> io::Result<(Option<PathBuf>, Option<u64>, Option<u64>)> {
    let (socket, release, exit) = (flags.gpu_arbiter_socket.clone(), flags.idle_vram_release_secs, flags.idle_exit_secs);
    if socket.is_none() && (release.is_some() || exit.is_some()) {
        return Err(invalid("--idle-vram-release-secs and --idle-exit-secs need --gpu-arbiter-socket"));
    }
    if cfg!(not(unix)) && socket.is_some() {
        return Err(io::Error::new(io::ErrorKind::Unsupported, "--gpu-arbiter-socket works on Linux and macOS only"));
    }
    Ok((socket, release, exit))
}

/// The one load, which declares the origins this machine fetches at a local address.
pub(crate) fn load(lifetime: Lifetime, explicit_home: Option<&Path>) -> io::Result<Config> {
    let loaded = match lifetime {
        Lifetime::Rental => shared::load_rental(explicit_home),
        Lifetime::Local => shared::load_daemon(explicit_home),
    }
    .map_err(|e| invalid(&named(&e.message)))?;
    loaded.config.declare_local().map_err(|e| invalid(&e.message))?;
    from_loaded(lifetime, loaded, shared::environment(), explicit_home.map(Path::to_path_buf))
}

/// Builds a local machine configuration from an already-loaded Cozy config and home,
/// without reading process environment variables or touching global logging.
pub(crate) fn for_local(home: &platform::paths::Home, config: &shared::Config) -> io::Result<Config> {
    let machine = &config.machine;
    let reach = crate::machine::player::Reach::Interfaces;
    let grant = Grant::new(Lifetime::Local, machine, reach, home, config.dev)?;
    let mode = mode(Lifetime::Local, machine);
    Ok(Config {
        logs: grant.layout.state.join("logs"),
        visible_devices: machine.visible_devices.clone(),
        gpu_memory_limit: machine.gpu_memory_limit,
        models_budget: machine.models_budget,
        mode,
        endpoint: None,
        provider: BTreeMap::new(),
        provider_api_origin: None,
        explicit_home: home.is_explicit().then(|| home.root().to_path_buf()),
        grant,
        warnings: Vec::new(),
        gpu_samples: config.dev.then(|| machine.gpu_samples.clone()).flatten(),
        dev: config.dev,
        vault_enabled: machine.vault_enabled,
        vault_quota_bytes: machine.vault_quota_bytes,
        encrypt_objects: encrypt_objects(Lifetime::Local, machine),
        allow_unpinned_kernels: false,
        gpu_arbiter_socket: None,
        idle_vram_release_secs: None,
        idle_exit_secs: None,
        fixed_build: false,
        identity: None,
    })
}

/// `machine.gpu_memory_limit` and `machine.mode` as config.toml says them now. The service reads
/// them at each start: it is forked from a parent that loaded the config before an update wrote
/// the limit or a hand edit the mode.
pub(crate) fn reread(config: &mut Config) -> io::Result<()> {
    let loaded = match config.grant.lifetime {
        Lifetime::Rental => shared::load_rental(config.explicit_home.as_deref()),
        Lifetime::Local => shared::load_daemon(config.explicit_home.as_deref()),
    }
    .map_err(|e| invalid(&named(&e.message)))?;
    config.gpu_memory_limit = loaded.config.machine.gpu_memory_limit;
    config.models_budget = loaded.config.machine.models_budget;
    config.mode = mode(config.grant.lifetime, &loaded.config.machine);
    config.gpu_samples = loaded.config.dev.then(|| loaded.config.machine.gpu_samples.clone()).flatten();
    config.dev = loaded.config.dev;
    config.vault_enabled =
        config.grant.lifetime == Lifetime::Local && loaded.config.machine.vault_enabled;
    config.vault_quota_bytes = loaded.config.machine.vault_quota_bytes;
    config.encrypt_objects = encrypt_objects(config.grant.lifetime, &loaded.config.machine);
    Ok(())
}

/// `machine.encrypt_objects`, else `Ephemeral` on a rental and `Off` on a local machine.
fn encrypt_objects(lifetime: Lifetime, machine: &MachineConfig) -> EncryptObjects {
    machine.encrypt_objects.unwrap_or(match lifetime {
        Lifetime::Rental => EncryptObjects::Ephemeral,
        Lifetime::Local => EncryptObjects::Off,
    })
}

/// `machine.mode`, else a rental dedicated and anything else shared.
fn mode(lifetime: Lifetime, machine: &MachineConfig) -> MachineMode {
    machine.mode.unwrap_or(match lifetime {
        Lifetime::Rental => MachineMode::Dedicated,
        Lifetime::Local => MachineMode::Shared,
    })
}

fn from_loaded(
    lifetime: Lifetime,
    loaded: Loaded,
    environment: &BTreeMap<String, String>,
    explicit_home: Option<PathBuf>,
) -> io::Result<Config> {
    let rental = lifetime == Lifetime::Rental;
    let machine = &loaded.config.machine;
    let provider: BTreeMap<String, String> = if rental {
        environment
            .iter()
            .filter(|(n, _)| env::is_rental_provider_var(n))
            .map(|(n, v)| (n.clone(), v.clone()))
            .collect()
    } else {
        BTreeMap::new()
    };
    let reach = if rental {
        crate::machine::player::reach(machine.webrtc_port, &provider)
    } else {
        crate::machine::player::Reach::Interfaces
    };
    let grant = Grant::new(lifetime, machine, reach, &loaded.home, loaded.config.dev)?;
    let warnings = loaded.warnings;
    Ok(Config {
        logs: grant.layout.state.join("logs"),
        visible_devices: machine.visible_devices.clone(),
        gpu_memory_limit: machine.gpu_memory_limit,
        models_budget: machine.models_budget,
        mode: mode(lifetime, machine),
        endpoint: rental.then(|| crate::machine::endpoint::from_env(provider.clone())).flatten(),
        provider,
        provider_api_origin: loaded.config.dev.then(|| machine.provider_api_origin.clone()).flatten(),
        explicit_home,
        grant,
        warnings,
        gpu_samples: loaded.config.dev.then(|| machine.gpu_samples.clone()).flatten(),
        dev: loaded.config.dev,
        vault_enabled: !rental && machine.vault_enabled,
        vault_quota_bytes: machine.vault_quota_bytes,
        encrypt_objects: encrypt_objects(lifetime, machine),
        allow_unpinned_kernels: false,
        gpu_arbiter_socket: None,
        idle_vram_release_secs: None,
        idle_exit_secs: None,
        fixed_build: false,
        identity: None,
    })
}

/// A load refusal naming a `machine.*` key also names the variable a pod sets it with.
fn named(message: &str) -> String {
    let mut message = message.to_owned();
    for &(name, key) in RENTAL_ENV {
        message = message.replace(&format!("`{key}`"), &format!("`{key}` ({name})"));
    }
    message
}

/// The target of the machine's own lines: its boot, software, service, GPUs, disk, Hub lease and end. Never a run, a
/// prompt, or a project's file, package or path: Calcifer keeps these lines after the machine is gone (cl-1012).
pub(crate) const MACHINE: &str = "machine";
/// `machine.log` past this rotates to `machine.log.1`.
const MACHINE_ROTATE: u64 = 256 << 10;
/// The most one machine line holds.
const MACHINE_LINE: usize = 4 << 10;

/// Logs to stderr, and to `<dir>/engine.<date>.log` when a directory is given: rolled daily,
/// the newest seven kept. The [`MACHINE`] lines also go to `<dir>/machine.log`, one line each.
pub(crate) fn init_logs(dir: Option<&Path>) {
    use tracing_subscriber::{
        filter::{filter_fn, LevelFilter},
        fmt::writer::MakeWriterExt,
        layer::SubscriberExt as _,
        util::SubscriberInitExt as _,
        Layer as _,
    };
    let dir = dir.filter(|dir| {
        std::fs::create_dir_all(dir)
            .map_err(|e| eprintln!("engine: no log directory {}: {e}", dir.display()))
            .is_ok()
    });
    let file = dir.and_then(|dir| {
        DailyLog::open(dir)
            .map_err(|e| eprintln!("engine: no log file in {}: {e}", dir.display()))
            .ok()
    });
    let all = match file {
        Some(file) => tracing_subscriber::fmt::layer().with_ansi(false).with_writer(file.and(std::io::stderr)).boxed(),
        None => tracing_subscriber::fmt::layer().with_ansi(false).with_writer(std::io::stderr).boxed(),
    };
    let machine = dir.map(|dir| {
        tracing_subscriber::fmt::layer()
            .with_ansi(false)
            .with_writer(MachineLog(dir.join("machine.log")))
            .with_filter(filter_fn(|meta| meta.target() == MACHINE))
    });
    let _ = tracing_subscriber::registry().with(all.with_filter(LevelFilter::INFO)).with(machine).try_init();
}

/// Tracing layer for an in-process engine hosted inside another daemon (e.g. Calcifer): routes
/// `cozy_runtime::*` and [`MACHINE`] events (INFO and above) into `<dir>/engine.<UTC date>.log` (rolled
/// daily, seven kept) and [`MACHINE`] events into `<dir>/machine.log`, matching standalone
/// `cozy machine serve`.
pub fn log_layer<S>(dir: &Path) -> io::Result<Box<dyn tracing_subscriber::Layer<S> + Send + Sync>>
where
    S: tracing::Subscriber + for<'a> tracing_subscriber::registry::LookupSpan<'a>,
{
    use tracing_subscriber::{
        filter::{filter_fn, LevelFilter},
        Layer as _,
    };
    std::fs::create_dir_all(dir)?;
    let file = DailyLog::open(dir)?;
    let daily = tracing_subscriber::fmt::layer()
        .with_ansi(false)
        .with_writer(file)
        .with_filter(filter_fn(|meta| {
            *meta.level() <= LevelFilter::INFO
                && (meta.target() == "cozy_runtime"
                    || meta.target().starts_with("cozy_runtime::")
                    || meta.target() == MACHINE)
        }));
    let machine = tracing_subscriber::fmt::layer()
        .with_ansi(false)
        .with_writer(MachineLog(dir.join("machine.log")))
        .with_filter(filter_fn(|meta| meta.target() == MACHINE));
    Ok(daily.and_then(machine).boxed())
}

/// `machine.log`: each event one line (its newlines folded, at most [`MACHINE_LINE`]), appended, rotated once past
/// [`MACHINE_ROTATE`]. The parent and its service both append; Status sends its newest lines (cl-1012).
struct MachineLog(PathBuf);

impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for MachineLog {
    type Writer = MachineLine;

    fn make_writer(&'a self) -> MachineLine {
        MachineLine(self.0.clone())
    }
}

struct MachineLine(PathBuf);

impl io::Write for MachineLine {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let text = String::from_utf8_lossy(bytes);
        let mut line = text.trim_end().replace(['\r', '\n'], " ⏎ ");
        if line.len() > MACHINE_LINE {
            let cut = (0..=MACHINE_LINE).rev().find(|&i| line.is_char_boundary(i)).unwrap_or(0);
            line.truncate(cut);
        }
        line.push('\n');
        // The parent and its service take turns: two rotating at once would rename one's fresh file over the older one.
        let turn = std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(self.0.with_extension("log.lock"))?;
        turn.lock()?;
        if std::fs::metadata(&self.0).is_ok_and(|meta| meta.len() > MACHINE_ROTATE) {
            let _ = std::fs::rename(&self.0, self.0.with_extension("log.1"));
        }
        let mut file = std::fs::OpenOptions::new().create(true).append(true).open(&self.0)?;
        io::Write::write_all(&mut file, line.as_bytes())?;
        drop(turn);
        crate::activity::status_changed();
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// `<dir>/engine.<UTC date>.log`, appended to: a new file at each UTC midnight, and the oldest
/// removed so seven remain.
struct DailyLog {
    dir: PathBuf,
    today: std::sync::Mutex<(jiff::civil::Date, std::sync::Arc<std::fs::File>)>,
}

impl DailyLog {
    const KEPT: usize = 7;

    fn open(dir: &Path) -> io::Result<Self> {
        let day = Self::day();
        let file = Self::start(dir, day)?;
        Ok(Self { dir: dir.to_owned(), today: std::sync::Mutex::new((day, file.into())) })
    }

    fn day() -> jiff::civil::Date {
        jiff::Timestamp::now().to_zoned(jiff::tz::TimeZone::UTC).date()
    }

    /// `day`'s file, after the oldest others go.
    fn start(dir: &Path, day: jiff::civil::Date) -> io::Result<std::fs::File> {
        let name = format!("engine.{day}.log");
        let mut older: Vec<String> = std::fs::read_dir(dir)?
            .flatten()
            .filter(|entry| entry.file_type().is_ok_and(|kind| kind.is_file()))
            .filter_map(|entry| entry.file_name().into_string().ok())
            .filter(|other| other.starts_with("engine.") && other.ends_with(".log") && *other != name)
            .collect();
        older.sort();
        for old in &older[..older.len().saturating_sub(Self::KEPT - 1)] {
            if let Err(e) = std::fs::remove_file(dir.join(old)) {
                eprintln!("engine: cannot remove the old log {old}: {e}");
            }
        }
        std::fs::OpenOptions::new().create(true).append(true).open(dir.join(name))
    }
}

impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for DailyLog {
    type Writer = DayFile;

    fn make_writer(&'a self) -> DayFile {
        let mut today = self.today.lock().unwrap_or_else(|e| e.into_inner());
        let day = Self::day();
        if day != today.0 {
            match Self::start(&self.dir, day) {
                Ok(file) => *today = (day, file.into()),
                Err(e) => eprintln!("engine: no log file for {day} in {}: {e}", self.dir.display()),
            }
        }
        DayFile(today.1.clone())
    }
}

struct DayFile(std::sync::Arc<std::fs::File>);

impl io::Write for DayFile {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        (&*self.0).write(bytes)
    }

    fn flush(&mut self) -> io::Result<()> {
        (&*self.0).flush()
    }
}

fn invalid(detail: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, detail.to_owned())
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    #[test]
    fn deleted_engine_timeout_env_vars_emit_ignoring_warnings() {
        let env = BTreeMap::from([
            ("COZY_EXEC_SILENCE_TIMEOUT_S".into(), "900".into()),
            ("COZY_GPU_FENCE_TIMEOUT_S".into(), "900".into()),
            ("COZY_KEEPALIVE_MAX_EXTENSION_S".into(), "7200".into()),
            ("COZY_UNKNOWN_UNREAD_ENV_VAR".into(), "1".into()),
        ]);
        let warnings = ::api::env::ignored_env_warnings(&env, "machine", |name| {
            ::api::env::is_daemon_allowed_var(name, cfg!(windows), false)
        });
        for name in [
            "COZY_EXEC_SILENCE_TIMEOUT_S",
            "COZY_GPU_FENCE_TIMEOUT_S",
            "COZY_KEEPALIVE_MAX_EXTENSION_S",
            "COZY_UNKNOWN_UNREAD_ENV_VAR",
        ] {
            assert!(
                warnings.iter().any(|w| w.contains(name)),
                "expected 'ignoring' warning for {name}, got {warnings:?}"
            );
        }
    }

    #[test]
    fn allow_unpinned_kernels_cli_flag_defaults_false_and_parses_explicitly() {
        use clap::Parser as _;
        #[derive(clap::Parser)]
        struct TestServe {
            #[command(flatten)]
            flags: super::Flags,
        }
        let default = TestServe::try_parse_from(["serve"]).unwrap();
        assert!(!default.flags.allow_unpinned_kernels);
        let explicit = TestServe::try_parse_from(["serve", "--allow-unpinned-kernels"]).unwrap();
        assert!(explicit.flags.allow_unpinned_kernels);
    }

    #[test]
    fn the_idle_flags_need_the_arbiter_socket() {
        use clap::Parser as _;
        #[derive(clap::Parser)]
        struct TestServe {
            #[command(flatten)]
            flags: super::Flags,
        }
        let read = |args: &[&str]| super::arbiter_flags(&TestServe::try_parse_from([&["serve"], args].concat()).unwrap().flags);
        assert_eq!(read(&[]).unwrap(), (None, None, None));
        assert!(read(&["--idle-exit-secs", "60"]).unwrap_err().to_string().contains("need --gpu-arbiter-socket"));
        #[cfg(unix)]
        assert_eq!(read(&["--gpu-arbiter-socket", "/run/a.sock", "--idle-exit-secs", "60"]).unwrap(), (Some("/run/a.sock".into()), None, Some(60)));
    }
}
