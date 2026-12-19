//! Append-only SQLite scheduler event log and deterministic CPU replay runner (`cl-1443`).
//!
//! Every `(seq, tick, event)` processed by [`crate::scheduler::Core`] is persisted in SQLite WAL
//! mode so any live multi-GPU scheduling, preemption, or rank-recovery trace reproduces
//! bit-identically on a laptop CPU via `cozy machine replay <from-seq>`.

use std::io;
use std::path::{Path, PathBuf};

use rusqlite::{Connection, params};

use super::core::Core;
use super::types::{Command, CoreConfig, Event, Tick};

/// One persisted scheduler event row in the append-only SQLite log.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoggedEvent {
    pub seq: u64,
    pub tick: Tick,
    pub event: Event,
}

/// Complete deterministic output of replaying a scheduler SQLite event log.
#[derive(Clone, Debug)]
pub struct ReplayOutput {
    pub from_seq: u64,
    pub to_seq: Option<u64>,
    pub replayed_events: u64,
    pub commands: Vec<(u64, Tick, Command)>,
    pub final_core: Core,
    pub final_state_sha256: String,
}

impl ReplayOutput {
    pub fn to_wire_report(&self) -> api::machine::SchedulerReplayReport {
        let healthy_gpus = self
            .final_core
            .gpus
            .values()
            .filter(|g| g.state.is_healthy())
            .count() as u32;
        let out_gpus = self.final_core.gpus.len() as u32 - healthy_gpus;
        let live_nccl_comms = self
            .final_core
            .comms
            .values()
            .filter(|c| c.is_ready())
            .count() as u32;
        api::machine::SchedulerReplayReport {
            from_seq: self.from_seq,
            to_seq: self.to_seq,
            replayed_events: self.replayed_events,
            commands_emitted: self.commands.len() as u64,
            final_state_sha256: self.final_state_sha256.clone(),
            healthy_gpus,
            out_gpus,
            active_jobs: self.final_core.active_jobs.len() as u32,
            queued_jobs: self.final_core.queue.len() as u32,
            live_nccl_comms,
            stale_events_rejected: self.final_core.stale_events_rejected,
            command_names: self
                .commands
                .iter()
                .map(|(seq, tick, cmd)| format!("#{seq}@{}ms:{}", tick.0, cmd.name()))
                .collect(),
        }
    }
}

/// Append-only SQLite event log backing `NodeScheduler` (`cl-1443`).
pub struct SchedulerEventLog {
    conn: Connection,
}

impl SchedulerEventLog {
    /// Open or create an on-disk append-only SQLite scheduler event log.
    pub fn open(path: &Path, config: &CoreConfig) -> io::Result<Self> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let conn = Connection::open(path).map_err(sqlite_io_err)?;
        let log = Self { conn };
        log.init_schema(config)?;
        Ok(log)
    }

    /// Open an in-memory SQLite event log (for deterministic unit/simulation tests).
    pub fn open_in_memory(config: &CoreConfig) -> io::Result<Self> {
        let conn = Connection::open_in_memory().map_err(sqlite_io_err)?;
        let log = Self { conn };
        log.init_schema(config)?;
        Ok(log)
    }

    /// Open an existing on-disk SQLite event log read-only for offline `cozy machine replay`.
    pub fn open_existing(path: &Path) -> io::Result<Self> {
        let conn = Connection::open(path).map_err(sqlite_io_err)?;
        Ok(Self { conn })
    }

    fn init_schema(&self, config: &CoreConfig) -> io::Result<()> {
        self.conn
            .execute_batch(
                "PRAGMA journal_mode = WAL;
                 PRAGMA synchronous = NORMAL;
                 CREATE TABLE IF NOT EXISTS scheduler_meta (
                     id INTEGER PRIMARY KEY CHECK (id = 1),
                     config_json TEXT NOT NULL
                 );
                 CREATE TABLE IF NOT EXISTS scheduler_events (
                     seq INTEGER PRIMARY KEY AUTOINCREMENT,
                     tick_ms INTEGER NOT NULL,
                     event_json TEXT NOT NULL
                 );",
            )
            .map_err(sqlite_io_err)?;
        let config_json = serde_json::to_string(config)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        self.conn
            .execute(
                "INSERT OR IGNORE INTO scheduler_meta (id, config_json) VALUES (1, ?1)",
                params![config_json],
            )
            .map_err(sqlite_io_err)?;
        Ok(())
    }

    pub fn load_config(&self) -> io::Result<CoreConfig> {
        let raw: String = self
            .conn
            .query_row(
                "SELECT config_json FROM scheduler_meta WHERE id = 1",
                [],
                |row| row.get(0),
            )
            .map_err(sqlite_io_err)?;
        serde_json::from_str(&raw).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
    }

    /// Persist one `(tick, event)` row and return its monotonic `seq` (1-based).
    pub fn append(&self, at: Tick, ev: &Event) -> io::Result<u64> {
        let event_json = serde_json::to_string(ev)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        self.conn
            .execute(
                "INSERT INTO scheduler_events (tick_ms, event_json) VALUES (?1, ?2)",
                params![at.0 as i64, event_json],
            )
            .map_err(sqlite_io_err)?;
        Ok(self.conn.last_insert_rowid() as u64)
    }

    /// Read persisted events in strict `seq` order up to `to_seq` (inclusive).
    pub fn read_events(&self, to_seq: Option<u64>) -> io::Result<Vec<LoggedEvent>> {
        let mut out = Vec::new();
        let sql = match to_seq {
            Some(_) => {
                "SELECT seq, tick_ms, event_json FROM scheduler_events WHERE seq <= ?1 ORDER BY seq ASC"
            }
            None => "SELECT seq, tick_ms, event_json FROM scheduler_events ORDER BY seq ASC",
        };
        let mut stmt = self.conn.prepare(sql).map_err(sqlite_io_err)?;
        let mut rows = match to_seq {
            Some(max_seq) => stmt.query(params![max_seq as i64]).map_err(sqlite_io_err)?,
            None => stmt.query([]).map_err(sqlite_io_err)?,
        };
        while let Some(row) = rows.next().map_err(sqlite_io_err)? {
            let seq = row.get::<_, i64>(0).map_err(sqlite_io_err)? as u64;
            let tick_ms = row.get::<_, i64>(1).map_err(sqlite_io_err)? as u64;
            let json: String = row.get(2).map_err(sqlite_io_err)?;
            let event: Event = serde_json::from_str(&json)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            out.push(LoggedEvent {
                seq,
                tick: Tick(tick_ms),
                event,
            });
        }
        Ok(out)
    }

    /// Deterministically replay the event log through a fresh [`Core`], reconstructing full
    /// state from seq `1` and capturing every command emitted from `from_seq` onward.
    pub fn replay(&self, from_seq: u64, to_seq: Option<u64>) -> io::Result<ReplayOutput> {
        let config = self.load_config()?;
        let events = self.read_events(to_seq)?;
        let mut core = Core::new(config);
        let mut commands = Vec::new();
        let mut replayed_events = 0u64;

        for row in events {
            let emitted = core.apply(row.tick, row.event);
            if row.seq >= from_seq {
                replayed_events = replayed_events.saturating_add(1);
                for cmd in emitted {
                    commands.push((row.seq, row.tick, cmd));
                }
            }
        }
        let final_state_sha256 = core.state_digest_sha256();
        Ok(ReplayOutput {
            from_seq,
            to_seq,
            replayed_events,
            commands,
            final_core: core,
            final_state_sha256,
        })
    }
}

/// Replay an on-disk SQLite scheduler log deterministically on CPU (`cozy machine replay`).
pub fn replay_from_path(
    path: &Path,
    from_seq: u64,
    to_seq: Option<u64>,
) -> io::Result<ReplayOutput> {
    let log = SchedulerEventLog::open_existing(path)?;
    log.replay(from_seq, to_seq)
}

/// Default local SQLite scheduler event log path inside a machine's data root.
pub fn default_log_path(machine_root: &Path) -> PathBuf {
    machine_root.join("scheduler-events.sqlite3")
}

/// Offline CLI entrypoint for `cozy machine replay <from-seq> [--log <PATH>] [--to-seq <N>] [--json]`.
pub fn replay_cli(args: impl Iterator<Item = std::ffi::OsString>) -> std::process::ExitCode {
    let mut from_seq: Option<u64> = None;
    let mut to_seq: Option<u64> = None;
    let mut log_path: Option<PathBuf> = None;
    let mut json = false;

    let raw: Vec<String> = args.map(|a| a.to_string_lossy().into_owned()).collect();
    let mut i = 0;
    while i < raw.len() {
        match raw[i].as_str() {
            "--json" => json = true,
            "--log" if i + 1 < raw.len() => {
                log_path = Some(PathBuf::from(&raw[i + 1]));
                i += 1;
            }
            "--to-seq" if i + 1 < raw.len() => {
                match raw[i + 1].parse::<u64>() {
                    Ok(v) => to_seq = Some(v),
                    Err(e) => {
                        eprintln!("cozy machine replay: invalid --to-seq: {e}");
                        return std::process::ExitCode::FAILURE;
                    }
                }
                i += 1;
            }
            "-h" | "--help" => {
                println!(
                    "Usage: cozy machine replay <from-seq> [--log <SQLITE_PATH>] [--to-seq <SEQ>] [--json]"
                );
                return std::process::ExitCode::SUCCESS;
            }
            other if !other.starts_with('-') && from_seq.is_none() => match other.parse::<u64>() {
                Ok(v) => from_seq = Some(v),
                Err(e) => {
                    eprintln!("cozy machine replay: invalid <from-seq> `{other}`: {e}");
                    return std::process::ExitCode::FAILURE;
                }
            },
            other => {
                eprintln!("cozy machine replay: unexpected argument `{other}`");
                return std::process::ExitCode::FAILURE;
            }
        }
        i += 1;
    }

    let from_seq = from_seq.unwrap_or(1);
    let path = match log_path {
        Some(p) => p,
        None => {
            let home = std::env::var_os("HOME")
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("."));
            default_log_path(&home.join(".cozy").join("machine"))
        }
    };

    match replay_from_path(&path, from_seq, to_seq) {
        Ok(out) => {
            let report = out.to_wire_report();
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&report).unwrap_or_else(|_| "{}".into())
                );
            } else {
                println!(
                    "replayed {} events (from_seq={}, to_seq={:?}) -> {} commands | state_sha256={}",
                    report.replayed_events,
                    report.from_seq,
                    report.to_seq,
                    report.commands_emitted,
                    report.final_state_sha256
                );
                println!(
                    "gpus: healthy={} out={} | jobs: active={} queued={} | comms: live={} | stale_rejected={}",
                    report.healthy_gpus,
                    report.out_gpus,
                    report.active_jobs,
                    report.queued_jobs,
                    report.live_nccl_comms,
                    report.stale_events_rejected
                );
                for line in &report.command_names {
                    println!("  {line}");
                }
            }
            std::process::ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("cozy machine replay ({}): {err}", path.display());
            std::process::ExitCode::FAILURE
        }
    }
}

fn sqlite_io_err(err: rusqlite::Error) -> io::Error {
    io::Error::other(format!("scheduler event log sqlite error: {err}"))
}
