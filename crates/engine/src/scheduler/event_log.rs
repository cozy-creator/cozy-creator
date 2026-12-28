//! Bounded atomic SQLite WAL + `zero_trace` in-memory ring for `Engine::NodeScheduler` (`cl-1443`).
//! Owned exclusively inside [`super::shell::NodeScheduler`]'s single-threaded reactor so every
//! `Core::apply(tick, event)` and WAL append execute atomically (zero two-mutex races).

use std::collections::{BTreeMap, VecDeque};
use std::io;
use std::path::Path;

use executor_api::{JobId, PhysicalGpuId};
use rusqlite::{Connection, OptionalExtension, TransactionBehavior, params};
use serde::{Deserialize, Serialize};

pub use api::machine::{ReplayMismatch, SchedulerReplayReport as ReplayReport};

use super::core::Core;
use super::types::{Command, Event, PairwiseTopology, Tick};

pub const SCHEDULER_WAL_FILE: &str = "scheduler-wal.sqlite3";
pub const MAX_WAL_EVENTS: usize = 4_096;
pub const SNAPSHOT_INTERVAL_EVENTS: usize = 256;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BootBoundary { pub boot_id: u64, pub started_unix_ms: u64, pub host_budget_bytes: u64, pub topology: PairwiseTopology }
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EventRecord { pub seq: u64, pub boot_id: u64, pub tick_ms: u64, pub event_json: String, pub post_state_hash: u64 }
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoreSnapshot { pub boot_id: u64, pub seq: u64, pub state_hash: u64, pub core_json: String }

enum Backend {
    Sqlite { conn: Connection, active_boot_id: u64, next_seq: u64, since_snap: usize },
    Memory { boots: VecDeque<BootBoundary>, records: VecDeque<EventRecord>, snapshots: VecDeque<CoreSnapshot>, active_boot_id: u64, next_seq: u64, since_snap: usize },
}

/// Exclusive single-writer scheduler WAL backed by SQLite (persistent) or a `VecDeque` ring (`zero_trace`).
pub struct SchedulerEventLog {
    backend: Backend,
    max_events: usize,
    snapshot_interval: usize,
    /// Ephemeral in-memory map of `(redacted_reason, raw_reason)` for currently-running jobs whose
    /// `Event::CancelJob` stored a redacted `RunningJob.canceling` in `Core` state. Never persisted
    /// to SQLite, `snapshots.core_json`, or `Core::state_hash()`; cleared on job termination or boot.
    pending_cancel_reasons: BTreeMap<JobId, (String, String)>,
    #[cfg(test)]
    fail_next_matching: Option<Box<dyn FnMut(&Event) -> bool + Send>>,
}

fn db_io(e: rusqlite::Error) -> io::Error { io::Error::other(format!("scheduler WAL sqlite error: {e}")) }
fn json_io(e: serde_json::Error) -> io::Error { io::Error::new(io::ErrorKind::InvalidData, format!("scheduler WAL json error: {}", executor_api::misread(&e))) }
fn unix_now_ms() -> u64 { jiff::Timestamp::now().as_millisecond().max(0) as u64 }

/// Redact any freeform failure/stderr/reason text into a closed vocabulary of non-sensitive
/// static reason codes before persisting into the global `scheduler-wal.sqlite3` (`P1-15`).
/// Never copies arbitrary input substrings so private-project text can never leak to disk.
fn redact_reason_code(raw: &str, default_code: &'static str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let lower = trimmed.to_ascii_lowercase();
    let code = if lower.contains("evict_idle") {
        "evict_idle"
    } else if lower.contains("foreground_demand") {
        "foreground_demand"
    } else if lower.contains("cancel") {
        "canceled"
    } else if lower.contains("host_out_of_memory") || lower.contains("out of ram") {
        "host_out_of_memory"
    } else if lower.contains("out_of_memory") || lower.contains("out of memory") || lower.contains("oom") {
        "out_of_memory"
    } else if lower.contains("timeout") || lower.contains("timed out") {
        "timeout"
    } else if lower.contains("foreign") {
        "foreign_memory_pressure"
    } else if lower.contains("xid") || lower.contains("nvml") || lower.contains("ecc") {
        "gpu_hardware_fault"
    } else if lower.contains("spawn") {
        "worker_spawn_failed"
    } else if lower.contains("sigkill") || lower.contains("segfault") || lower.contains("exited") || lower.contains("shut down") {
        "worker_exited"
    } else if lower.contains("prepare") {
        "prepare_failed"
    } else if lower.contains("dropped") {
        "caller_dropped"
    } else if lower.contains("mid_step") || lower.contains("not_yieldable") || lower.contains("busy") || lower.contains("disarm") {
        "not_yieldable"
    } else {
        default_code
    };
    code.to_owned()
}

fn redact_event_for_wal(ev: &Event) -> Event {
    let mut out = ev.clone();
    match &mut out {
        Event::JobFinished { ok, detail, .. } => {
            *detail = if *ok { String::new() } else { redact_reason_code(detail, "job_failed") };
        }
        Event::PlanFailed { reason, .. } => {
            *reason = redact_reason_code(reason, "plan_failed");
        }
        Event::CancelJob { reason, .. } => {
            *reason = redact_reason_code(reason, "canceled");
        }
        Event::WorkerExited { reason, .. } => {
            *reason = redact_reason_code(reason, "worker_exited");
        }
        Event::GpuFault { reason, .. } => {
            *reason = redact_reason_code(reason, "gpu_fault");
        }
        Event::NcclInitFailed { detail, .. } => {
            *detail = redact_reason_code(detail, "nccl_init_failed");
        }
        Event::NcclCommInvalidated { reason, .. } => {
            *reason = redact_reason_code(reason, "nccl_comm_invalidated");
        }
        _ => {}
    }
    out
}

enum RawReasonRestore { None, ClearPending, CancelJob { job_id: JobId, raw_reason: String }, GpuDown { gpu: PhysicalGpuId, raw_reason: String } }

/// Apply redacted `wal_ev` for events persisted in `Core` state (`GpuState::Out`, `RunningJob.canceling`)
/// so `snapshots.core_json` and `Core::state_hash()` stay private-text-free and replay-identical,
/// while returning the raw diagnostic reason to restore onto emitted commands.
fn split_event_for_core_apply(raw: Event, wal_ev: &Event) -> (Event, RawReasonRestore) {
    match raw {
        Event::BootTopology { .. } => (raw, RawReasonRestore::ClearPending),
        Event::CancelJob { job_id, reason } => (wal_ev.clone(), RawReasonRestore::CancelJob { job_id, raw_reason: reason }),
        Event::WorkerExited { gpu, reason, .. } | Event::GpuFault { gpu, reason } => (wal_ev.clone(), RawReasonRestore::GpuDown { gpu, raw_reason: reason }),
        other => (other, RawReasonRestore::None),
    }
}

fn restore_raw_command_reasons(restore: RawReasonRestore, wal_ev: &Event, core: &Core, pending_cancel: &mut BTreeMap<JobId, (String, String)>, cmds: &mut [Command]) {
    match restore {
        RawReasonRestore::ClearPending => { pending_cancel.clear(); return; }
        RawReasonRestore::CancelJob { job_id, raw_reason } => {
            let Event::CancelJob { reason: redacted, .. } = wal_ev else { return };
            for cmd in cmds.iter_mut() {
                match cmd {
                    Command::FailJob { job_id: j, reason }
                    | Command::CancelWorkerJob { job_id: j, reason, .. }
                        if *j == job_id && reason.as_str() == redacted.as_str() => *reason = raw_reason.clone(),
                    Command::AbortNcclComm { reason, .. } if reason.as_str() == redacted.as_str() => *reason = raw_reason.clone(),
                    _ => {}
                }
            }
            if core.running.get(&job_id).is_some_and(|r| r.canceling.is_some()) {
                pending_cancel.insert(job_id, (redacted.clone(), raw_reason));
            } else {
                pending_cancel.remove(&job_id);
            }
            return;
        }
        RawReasonRestore::GpuDown { gpu, raw_reason } => {
            let redacted = match wal_ev {
                Event::WorkerExited { reason, .. } | Event::GpuFault { reason, .. } => reason.as_str(),
                _ => return,
            };
            let (redacted_msg, raw_msg) = (format!("gpu {gpu} fault: {redacted}"), format!("gpu {gpu} fault: {raw_reason}"));
            for cmd in cmds.iter_mut() {
                match cmd {
                    Command::FailJob { job_id, reason } => {
                        if reason.as_str() == redacted_msg.as_str() { *reason = raw_msg.clone(); }
                        pending_cancel.remove(&*job_id);
                    }
                    Command::CancelWorkerJob { reason, .. } if reason.as_str() == redacted_msg.as_str() => *reason = raw_msg.clone(),
                    Command::AbortNcclComm { reason, .. } if reason.as_str() == redacted_msg.as_str() => *reason = raw_msg.clone(),
                    Command::AbortNcclComm { reason, .. } if reason.as_str() == redacted => *reason = raw_reason.clone(),
                    Command::CompleteJob { job_id } => { pending_cancel.remove(&*job_id); }
                    _ => {}
                }
            }
            return;
        }
        RawReasonRestore::None => {}
    }
    for cmd in cmds.iter_mut() {
        if let Command::FailJob { job_id, reason } | Command::CancelWorkerJob { job_id, reason, .. } = cmd {
            if let Some((_, raw_cancel)) = pending_cancel.get(&*job_id).filter(|(r, _)| reason.as_str() == r.as_str()) {
                *reason = raw_cancel.clone();
            }
        }
    }
    for cmd in cmds.iter() {
        if let Command::FailJob { job_id, .. } | Command::CompleteJob { job_id } = cmd { pending_cancel.remove(job_id); }
    }
}

fn resolve_boot(ev: &Event, active_boot_id: u64) -> io::Result<(u64, Option<BootBoundary>)> {
    match ev {
        Event::BootTopology { topology, host_budget_limit_bytes, .. } => {
            let boot_id = active_boot_id.saturating_add(1);
            Ok((boot_id, Some(BootBoundary { boot_id, started_unix_ms: unix_now_ms(), host_budget_bytes: *host_budget_limit_bytes, topology: topology.clone() })))
        }
        _ if active_boot_id > 0 => Ok((active_boot_id, None)),
        _ => Err(io::Error::new(io::ErrorKind::InvalidInput, "scheduler WAL has no active boot boundary")),
    }
}

fn put_snapshot_sqlite(tx: &rusqlite::Transaction<'_>, boot_id: u64, seq: u64, hash: u64, core: &Core) -> io::Result<()> {
    tx.execute("INSERT OR REPLACE INTO snapshots (boot_id, seq, state_hash, core_json) VALUES (?1, ?2, ?3, ?4)",
        params![boot_id as i64, seq as i64, hash as i64, serde_json::to_string(core).map_err(json_io)?]).map_err(db_io)?;
    Ok(())
}

impl SchedulerEventLog {
    pub fn open(path: Option<&Path>, zero_trace: bool) -> io::Result<Self> { Self::open_with_limits(path, zero_trace, MAX_WAL_EVENTS, SNAPSHOT_INTERVAL_EVENTS) }
    pub fn in_memory() -> Self { Self::open_with_limits(None, true, MAX_WAL_EVENTS, SNAPSHOT_INTERVAL_EVENTS).expect("in-memory WAL") }

    pub fn open_with_limits(path: Option<&Path>, zero_trace: bool, max_events: usize, snapshot_interval: usize) -> io::Result<Self> {
        let (max_events, snapshot_interval) = (max_events.max(1), snapshot_interval.clamp(1, (max_events / 2).max(1)));
        let backend = match (zero_trace, path) {
            (false, Some(db_path)) => {
                if let Some(p) = db_path.parent().filter(|p| !p.as_os_str().is_empty()) { std::fs::create_dir_all(p)?; }
                let conn = Connection::open(db_path).map_err(db_io)?;
                platform::durable::set_mode(db_path, 0o600)?;
                // A record of decisions for `cozy machine replay`, never read to run anything: a power loss may cost its last events,
                // so no decision waits for the disk.
                conn.execute_batch(
                    "PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL; PRAGMA foreign_keys=ON;
                     CREATE TABLE IF NOT EXISTS boots (boot_id INTEGER PRIMARY KEY, started_unix_ms INTEGER NOT NULL, host_budget_bytes INTEGER NOT NULL, topology_json TEXT NOT NULL);
                     CREATE TABLE IF NOT EXISTS events (seq INTEGER PRIMARY KEY, boot_id INTEGER NOT NULL, tick_ms INTEGER NOT NULL, event_json TEXT NOT NULL, post_state_hash INTEGER NOT NULL);
                     CREATE INDEX IF NOT EXISTS idx_events_boot_seq ON events(boot_id, seq);
                     CREATE TABLE IF NOT EXISTS snapshots (boot_id INTEGER NOT NULL, seq INTEGER NOT NULL, state_hash INTEGER NOT NULL, core_json TEXT NOT NULL, PRIMARY KEY (boot_id, seq));",
                ).map_err(db_io)?;
                let max_u64 = |sql: &str| -> io::Result<u64> { Ok(conn.query_row(sql, [], |r| r.get::<_, i64>(0)).map_err(db_io)?.max(0) as u64) };
                let active_boot_id = max_u64("SELECT COALESCE(MAX(boot_id), 0) FROM boots")?;
                let next_seq = max_u64("SELECT COALESCE(MAX(seq), 0) FROM events")?.max(max_u64("SELECT COALESCE(MAX(seq), 0) FROM snapshots")?).saturating_add(1);
                Backend::Sqlite { conn, active_boot_id, next_seq, since_snap: 0 }
            }
            _ => Backend::Memory { boots: VecDeque::new(), records: VecDeque::new(), snapshots: VecDeque::new(), active_boot_id: 0, next_seq: 1, since_snap: 0 },
        };
        Ok(Self {
            backend,
            max_events,
            snapshot_interval,
            pending_cancel_reasons: BTreeMap::new(),
            #[cfg(test)]
            fail_next_matching: None,
        })
    }

    #[cfg(test)]
    pub fn inject_next_failure_when(&mut self, pred: impl FnMut(&Event) -> bool + Send + 'static) {
        self.fail_next_matching = Some(Box::new(pred));
    }

    pub fn active_boot_id(&self) -> u64 {
        match &self.backend { Backend::Sqlite { active_boot_id, .. } | Backend::Memory { active_boot_id, .. } => *active_boot_id }
    }

    /// Atomically apply `event` to `core` at `tick` and record `post_state_hash`.
    /// Fails closed on any disk write error without mutating `core` or advancing sequence counters.
    pub fn apply_and_record(&mut self, core: &mut Core, tick: Tick, event: Event) -> io::Result<Vec<Command>> {
        #[cfg(test)]
        if let Some(pred) = self.fail_next_matching.as_mut() {
            if pred(&event) {
                return Err(io::Error::other("injected scheduler WAL write failure"));
            }
        }
        let wal_event = redact_event_for_wal(&event);
        let event_json = serde_json::to_string(&wal_event).map_err(json_io)?;
        let (core_event, restore) = split_event_for_core_apply(event, &wal_event);
        let (max_events, snap_int) = (self.max_events, self.snapshot_interval);
        let mut cmds = match &mut self.backend {
            Backend::Memory { boots, records, snapshots, active_boot_id, next_seq, since_snap } => {
                let (boot_id, new_boot) = resolve_boot(&core_event, *active_boot_id)?;
                let (cmds, post_hash, seq) = (core.apply(tick, core_event), core.state_hash(), *next_seq);
                if let Some(b) = new_boot { boots.push_back(b); *active_boot_id = boot_id; *since_snap = 0; }
                records.push_back(EventRecord { seq, boot_id, tick_ms: tick.0, event_json, post_state_hash: post_hash });
                (*next_seq, *since_snap) = (seq.saturating_add(1), *since_snap + 1);
                if *since_snap >= snap_int {
                    snapshots.push_back(CoreSnapshot { boot_id, seq, state_hash: post_hash, core_json: serde_json::to_string(core).map_err(json_io)? });
                    *since_snap = 0;
                }
                if records.len() > max_events { boots.retain(|b| b.boot_id == boot_id); records.retain(|r| r.boot_id == boot_id); snapshots.retain(|s| s.boot_id == boot_id); }
                if records.len() > max_events {
                    let cut = match snapshots.iter().find(|s| records.iter().filter(|r| r.seq > s.seq).count() <= max_events).map(|s| s.seq) {
                        Some(c) => c,
                        None => { snapshots.push_back(CoreSnapshot { boot_id, seq, state_hash: post_hash, core_json: serde_json::to_string(core).map_err(json_io)? }); seq }
                    };
                    records.retain(|r| r.seq > cut);
                    snapshots.retain(|s| s.seq >= cut);
                }
                while snapshots.len() > 3 {
                    if records.front().is_some_and(|first| snapshots.front().is_some_and(|s| s.seq < first.seq)) { snapshots.remove(1); } else { snapshots.pop_front(); }
                }
                cmds
            }
            Backend::Sqlite { conn, active_boot_id, next_seq, since_snap } => {
                let (boot_id, new_boot) = resolve_boot(&core_event, *active_boot_id)?;
                let mut next_core = core.clone();
                let (cmds, post_hash, seq) = (next_core.apply(tick, core_event), next_core.state_hash(), *next_seq);
                let mut next_since = if new_boot.is_some() { 1 } else { *since_snap + 1 };
                let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate).map_err(db_io)?;
                if let Some(ref b) = new_boot {
                    tx.execute("INSERT INTO boots (boot_id, started_unix_ms, host_budget_bytes, topology_json) VALUES (?1, ?2, ?3, ?4)",
                        params![b.boot_id as i64, b.started_unix_ms as i64, b.host_budget_bytes as i64, serde_json::to_string(&b.topology).map_err(json_io)?]).map_err(db_io)?;
                }
                tx.execute("INSERT INTO events (seq, boot_id, tick_ms, event_json, post_state_hash) VALUES (?1, ?2, ?3, ?4, ?5)",
                    params![seq as i64, boot_id as i64, tick.0 as i64, event_json, post_hash as i64]).map_err(db_io)?;
                if next_since >= snap_int { put_snapshot_sqlite(&tx, boot_id, seq, post_hash, &next_core)?; next_since = 0; }
                let compacted = compact_sqlite(&tx, boot_id, seq, post_hash, &next_core, max_events)?;
                tx.commit().map_err(db_io)?;
                if compacted { let _ = conn.query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |_| Ok(())); }
                (*core, *active_boot_id, *next_seq, *since_snap) = (next_core, boot_id, seq.saturating_add(1), next_since);
                cmds
            }
        };
        restore_raw_command_reasons(restore, &wal_event, core, &mut self.pending_cancel_reasons, &mut cmds);
        Ok(cmds)
    }

    pub fn replay(&self, from_seq: Option<u64>) -> io::Result<ReplayReport> { self.replay_boot(None, from_seq) }

    pub fn replay_boot(&self, boot_id: Option<u64>, from_seq: Option<u64>) -> io::Result<ReplayReport> {
        let (target, records, snapshots) = match &self.backend {
            Backend::Memory { boots, records, snapshots, .. } => {
                let target = boot_id.or_else(|| boots.back().map(|b| b.boot_id)).or_else(|| records.iter().map(|r| r.boot_id).max()).unwrap_or(0);
                let mut evs: Vec<_> = records.iter().filter(|r| r.boot_id == target).cloned().collect();
                let mut snaps: Vec<_> = snapshots.iter().filter(|s| s.boot_id == target).cloned().collect();
                evs.sort_by_key(|r| r.seq);
                snaps.sort_by_key(|s| s.seq);
                (target, evs, snaps)
            }
            Backend::Sqlite { conn, .. } => {
                let target = match boot_id { Some(id) => id, None => conn.query_row("SELECT COALESCE(MAX(boot_id), 0) FROM boots", [], |r| r.get::<_, i64>(0)).map_err(db_io)?.max(0) as u64 };
                let mut stmt = conn.prepare("SELECT seq, boot_id, tick_ms, event_json, post_state_hash FROM events WHERE boot_id = ?1 ORDER BY seq ASC").map_err(db_io)?;
                let evs = stmt.query_map(params![target as i64], |r| Ok(EventRecord {
                    seq: r.get::<_, i64>(0)? as u64, boot_id: r.get::<_, i64>(1)? as u64, tick_ms: r.get::<_, i64>(2)? as u64, event_json: r.get(3)?, post_state_hash: r.get::<_, i64>(4)? as u64,
                })).map_err(db_io)?.collect::<Result<Vec<_>, _>>().map_err(db_io)?;
                let mut sstmt = conn.prepare("SELECT boot_id, seq, state_hash, core_json FROM snapshots WHERE boot_id = ?1 ORDER BY seq ASC").map_err(db_io)?;
                let snaps = sstmt.query_map(params![target as i64], |r| Ok(CoreSnapshot {
                    boot_id: r.get::<_, i64>(0)? as u64, seq: r.get::<_, i64>(1)? as u64, state_hash: r.get::<_, i64>(2)? as u64, core_json: r.get(3)?,
                })).map_err(db_io)?.collect::<Result<Vec<_>, _>>().map_err(db_io)?;
                (target, evs, snaps)
            }
        };
        let base_snap = from_seq.and_then(|min_seq| snapshots.iter().rev().find(|s| s.seq < min_seq))
            .or_else(|| match records.first() { Some(first) => snapshots.iter().rev().find(|s| s.seq < first.seq), None => snapshots.last() });
        Ok(replay_with_snapshot(target, base_snap, &records, from_seq))
    }
}

fn compact_sqlite(tx: &rusqlite::Transaction<'_>, boot_id: u64, seq: u64, post_hash: u64, core: &Core, max_events: usize) -> io::Result<bool> {
    let total = tx.query_row("SELECT COUNT(*) FROM events", [], |r| r.get::<_, i64>(0)).map_err(db_io)?.max(0) as usize;
    let mut compacted = total > max_events;
    if compacted {
        for sql in ["DELETE FROM events WHERE boot_id < ?1", "DELETE FROM snapshots WHERE boot_id < ?1", "DELETE FROM boots WHERE boot_id < ?1"] {
            tx.execute(sql, params![boot_id as i64]).map_err(db_io)?;
        }
    }
    let active = tx.query_row("SELECT COUNT(*) FROM events WHERE boot_id = ?1", params![boot_id as i64], |r| r.get::<_, i64>(0)).map_err(db_io)?.max(0) as usize;
    if active > max_events {
        compacted = true;
        let cut_seq: Option<u64> = tx.query_row(
            "SELECT s.seq FROM snapshots s WHERE s.boot_id = ?1 AND (SELECT COUNT(*) FROM events e WHERE e.boot_id = ?1 AND e.seq > s.seq) <= ?2 ORDER BY s.seq ASC LIMIT 1",
            params![boot_id as i64, max_events as i64], |r| r.get::<_, i64>(0).map(|v| v as u64),
        ).optional().map_err(db_io)?;
        let cut = match cut_seq { Some(c) => c, None => { put_snapshot_sqlite(tx, boot_id, seq, post_hash, core)?; seq } };
        tx.execute("DELETE FROM events WHERE boot_id = ?1 AND seq <= ?2", params![boot_id as i64, cut as i64]).map_err(db_io)?;
        tx.execute("DELETE FROM snapshots WHERE boot_id = ?1 AND seq < ?2", params![boot_id as i64, cut as i64]).map_err(db_io)?;
    }
    let min_ev: Option<i64> = tx.query_row("SELECT MIN(seq) FROM events WHERE boot_id = ?1", params![boot_id as i64], |r| r.get(0)).map_err(db_io)?;
    let base: Option<i64> = match min_ev { Some(first) => tx.query_row("SELECT MAX(seq) FROM snapshots WHERE boot_id = ?1 AND seq < ?2", params![boot_id as i64, first], |r| r.get(0)).map_err(db_io)?, None => None };
    tx.execute("DELETE FROM snapshots WHERE boot_id = ?1 AND seq != COALESCE(?2, -1) AND seq NOT IN (SELECT seq FROM snapshots WHERE boot_id = ?1 ORDER BY seq DESC LIMIT 2)", params![boot_id as i64, base]).map_err(db_io)?;
    Ok(compacted)
}

/// Pure deterministic replay over `records` starting from `boot_id` (or latest boot when `None`),
/// never folding multiple boots into one `Core`.
pub fn replay_from(records: &[EventRecord], boot_id: Option<u64>, from_seq: Option<u64>) -> ReplayReport {
    let target = boot_id.unwrap_or_else(|| records.iter().map(|r| r.boot_id).max().unwrap_or(0));
    let mut boot_records: Vec<_> = records.iter().filter(|r| r.boot_id == target).cloned().collect();
    boot_records.sort_by_key(|r| r.seq);
    replay_with_snapshot(target, None, &boot_records, from_seq)
}

fn replay_with_snapshot(boot_id: u64, base_snap: Option<&CoreSnapshot>, boot_records: &[EventRecord], from_seq: Option<u64>) -> ReplayReport {
    let (mut mismatches, mut core) = (Vec::new(), Core::new());
    let (mut expected_state_hash, mut start_after_seq, mut events_replayed) = (core.state_hash(), 0u64, 0u64);
    if let Some(snap) = base_snap {
        (expected_state_hash, start_after_seq) = (snap.state_hash, snap.seq);
        match serde_json::from_str::<Core>(&snap.core_json) {
            Ok(loaded) => {
                core = loaded;
                let actual = core.state_hash();
                if actual != snap.state_hash { mismatches.push(ReplayMismatch { seq: snap.seq, expected_state_hash: snap.state_hash, actual_state_hash: actual, detail: "snapshot state_hash mismatch".into() }); }
            }
            Err(err) => {
                mismatches.push(ReplayMismatch { seq: snap.seq, expected_state_hash: snap.state_hash, actual_state_hash: 0, detail: format!("corrupt snapshot json: {}", executor_api::misread(&err)) });
                return ReplayReport { boot_id, events_replayed: 0, final_state_hash: 0, expected_state_hash, hash_matches: false, mismatches };
            }
        }
    }
    for rec in boot_records.iter().filter(|r| r.seq > start_after_seq) {
        expected_state_hash = rec.post_state_hash;
        if from_seq.is_none_or(|min_seq| rec.seq >= min_seq) { events_replayed += 1; }
        match serde_json::from_str::<Event>(&rec.event_json) {
            Ok(ev) => {
                let _ = core.apply(Tick(rec.tick_ms), ev);
                let actual = core.state_hash();
                if actual != rec.post_state_hash { mismatches.push(ReplayMismatch { seq: rec.seq, expected_state_hash: rec.post_state_hash, actual_state_hash: actual, detail: "post_state_hash divergence".into() }); }
            }
            Err(err) => mismatches.push(ReplayMismatch { seq: rec.seq, expected_state_hash: rec.post_state_hash, actual_state_hash: core.state_hash(), detail: format!("corrupt event json: {}", executor_api::misread(&err)) }),
        }
    }
    let final_state_hash = core.state_hash();
    ReplayReport { boot_id, events_replayed, final_state_hash, expected_state_hash, hash_matches: mismatches.is_empty() && final_state_hash == expected_state_hash, mismatches }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scheduler::types::{GpuDeviceInfo, GpuState, JobSpec, Priority};

    fn gpu(i: u32) -> PhysicalGpuId { PhysicalGpuId::new(format!("GPU-wal-{i}")) }
    fn boot_ev(n: u32) -> Event { Event::BootTopology { gpus: (0..n).map(|i| GpuDeviceInfo { gpu: gpu(i), ordinal: i, total_vram_bytes: 24 << 30 }).collect(), topology: if n > 1 { PairwiseTopology::NvSwitchFull } else { PairwiseTopology::SingleGpu }, host_budget_limit_bytes: 64 << 30 } }
    fn job_spec(id: u64) -> JobSpec { JobSpec { id: JobId(id), priority: Priority::Normal, model_key: "qwen4".into(), allowed_widths: vec![1], per_rank_vram_bytes: 8 << 30, per_rank_host_ram_bytes: 2 << 30, ..JobSpec::default() } }
    fn reg_ev(i: u32) -> Event { Event::WorkerRegistered { gpu: gpu(i), worker_incarnation: 1, step_yield: true, nccl_version: 22300 } }

    #[test]
    fn sqlite_multi_boot_compaction_replay_and_tamper_rejection() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join(SCHEDULER_WAL_FILE);
        let (mut core1, mut log) = (Core::new(), SchedulerEventLog::open_with_limits(Some(&db), false, 10, 4).unwrap());
        for (t, ev) in [(0, boot_ev(1)), (1, reg_ev(0)), (2, Event::SubmitJob(job_spec(1))), (5, Event::JobFinished { job_id: JobId(1), ok: true, detail: String::new() })] { log.apply_and_record(&mut core1, Tick(t), ev).unwrap(); }
        assert_eq!(log.active_boot_id(), 1);
        drop(log);

        let (mut core2, mut log2) = (Core::new(), SchedulerEventLog::open_with_limits(Some(&db), false, 10, 4).unwrap());
        log2.apply_and_record(&mut core2, Tick(0), boot_ev(2)).unwrap();
        for i in 0..2 { log2.apply_and_record(&mut core2, Tick(1 + u64::from(i)), reg_ev(i)).unwrap(); }
        for i in 1..=6u64 {
            log2.apply_and_record(&mut core2, Tick(10 * i), Event::SubmitJob(job_spec(100 + i))).unwrap();
            log2.apply_and_record(&mut core2, Tick(10 * i + 5), Event::JobFinished { job_id: JobId(100 + i), ok: true, detail: String::new() }).unwrap();
        }
        let report = log2.replay(None).unwrap();
        assert_eq!((report.boot_id, report.hash_matches, report.final_state_hash, report.expected_state_hash), (2, true, core2.state_hash(), core2.state_hash()));
        assert!(report.events_replayed > 0 && report.events_replayed <= 10);

        let conn = Connection::open(&db).unwrap();
        let max_seq = conn.query_row("SELECT MAX(seq) FROM events", [], |r| r.get::<_, i64>(0)).unwrap() as u64;
        let suffix = log2.replay(Some(max_seq)).unwrap();
        assert_eq!((suffix.boot_id, suffix.events_replayed, suffix.hash_matches, suffix.final_state_hash), (2, 1, true, core2.state_hash()));
        let ev_count = conn.query_row("SELECT COUNT(*) FROM events", [], |r| r.get::<_, i64>(0)).unwrap() as usize;
        let boot_count = conn.query_row("SELECT COUNT(*) FROM boots", [], |r| r.get::<_, i64>(0)).unwrap() as usize;
        assert!(ev_count <= 10 && boot_count == 1, "bounded compaction violated: ev={ev_count} boots={boot_count}");

        conn.execute("UPDATE events SET post_state_hash = ~post_state_hash WHERE seq = ?1", params![max_seq as i64]).unwrap();
        let tampered = log2.replay(None).unwrap();
        assert!(!tampered.hash_matches && !tampered.mismatches.is_empty());
    }

    #[test]
    fn zero_trace_never_touches_disk_and_replays_ring_buffer() {
        let dir = tempfile::tempdir().unwrap();
        let (mut core, mut log) = (Core::new(), SchedulerEventLog::open_with_limits(Some(&dir.path().join(SCHEDULER_WAL_FILE)), true, 8, 4).unwrap());
        log.apply_and_record(&mut core, Tick(0), boot_ev(1)).unwrap();
        log.apply_and_record(&mut core, Tick(1), reg_ev(0)).unwrap();
        for i in 1..=6u64 {
            log.apply_and_record(&mut core, Tick(10 * i), Event::SubmitJob(job_spec(i))).unwrap();
            log.apply_and_record(&mut core, Tick(10 * i + 2), Event::JobFinished { job_id: JobId(i), ok: true, detail: String::new() }).unwrap();
        }
        assert!(std::fs::read_dir(dir.path()).unwrap().next().is_none(), "zero_trace must create ZERO disk files");
        let report = log.replay(None).unwrap();
        assert_eq!((report.boot_id, report.hash_matches, report.final_state_hash), (1, true, core.state_hash()));
        assert!(report.events_replayed > 0 && report.events_replayed <= 8);
    }

    #[test]
    fn pure_replay_from_isolates_latest_boot_and_fail_closed_on_write_error() {
        let (mut c1, mut c2, e1, e2) = (Core::new(), Core::new(), boot_ev(1), boot_ev(2));
        c1.apply(Tick(0), e1.clone());
        c2.apply(Tick(0), e2.clone());
        let r1 = EventRecord { seq: 1, boot_id: 1, tick_ms: 0, event_json: serde_json::to_string(&e1).unwrap(), post_state_hash: c1.state_hash() };
        let r2 = EventRecord { seq: 2, boot_id: 2, tick_ms: 0, event_json: serde_json::to_string(&e2).unwrap(), post_state_hash: c2.state_hash() };
        let rep = replay_from(&[r1, r2], None, None);
        assert_eq!((rep.boot_id, rep.events_replayed, rep.hash_matches, rep.final_state_hash), (2, 1, true, c2.state_hash()));

        let dir = tempfile::tempdir().unwrap();
        assert!(SchedulerEventLog::open(Some(dir.path()), false).is_err());
        let (mut mem, mut c) = (SchedulerEventLog::in_memory(), Core::new());
        let before = c.state_hash();
        assert!(mem.apply_and_record(&mut c, Tick(1), Event::SubmitJob(job_spec(9))).is_err());
        assert_eq!(c.state_hash(), before);
    }

    #[test]
    fn wal_redacts_private_project_failure_text_while_preserving_replay_determinism() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join(SCHEDULER_WAL_FILE);
        let (mut core, mut log) = (Core::new(), SchedulerEventLog::open_with_limits(Some(&db), false, 64, 2).unwrap());

        let sentinels = [
            "SECRET_PRIVATE_PROMPT_ALPHA_991",
            "SECRET_STDERR_PATH_BETA_882",
            "SECRET_CANCEL_NOTE_GAMMA_773",
            "SECRET_FAULT_DETAIL_DELTA_664",
            "SECRET_EXIT_TRACE_EPSILON_555",
            "SECRET_NCCL_ERR_ZETA_446",
        ];

        log.apply_and_record(&mut core, Tick(0), boot_ev(1)).unwrap();
        log.apply_and_record(&mut core, Tick(1), reg_ev(0)).unwrap();

        // 1. JobFinished with private-project failure text: WAL redacts it, while caller FailJob keeps detail!
        log.apply_and_record(&mut core, Tick(2), Event::SubmitJob(job_spec(1))).unwrap();
        let fail_cmds = log.apply_and_record(&mut core, Tick(3), Event::JobFinished {
            job_id: JobId(1),
            ok: false,
            detail: format!("executor stderr: failed rendering {}", sentinels[0]),
        }).unwrap();
        assert!(fail_cmds.iter().any(|c| matches!(c, Command::FailJob { job_id: JobId(1), reason } if reason.contains(sentinels[0]))));

        // 2. PlanFailed with private path/error text.
        log.apply_and_record(&mut core, Tick(4), Event::PlanFailed {
            job_id: JobId(99),
            reason: format!("plan error in /private/{}", sentinels[1]),
        }).unwrap();

        // 3. CancelJob on a running job (stored in Core::running.canceling -> hits snapshots.core_json!).
        log.apply_and_record(&mut core, Tick(5), Event::SubmitJob(job_spec(2))).unwrap();
        log.apply_and_record(&mut core, Tick(6), Event::CancelJob {
            job_id: JobId(2),
            reason: format!("user canceled {}", sentinels[2]),
        }).unwrap();
        log.apply_and_record(&mut core, Tick(7), Event::JobFinished {
            job_id: JobId(2),
            ok: false,
            detail: format!("canceled with stderr {}", sentinels[0]),
        }).unwrap();

        // 4. GpuFault and WorkerExited (stored in GpuState::Out -> hits snapshots.core_json!).
        log.apply_and_record(&mut core, Tick(8), Event::GpuFault {
            gpu: gpu(0),
            reason: format!("nvml xid during {}", sentinels[3]),
        }).unwrap();
        log.apply_and_record(&mut core, Tick(9), Event::GpuRecovered { gpu: gpu(0) }).unwrap();
        log.apply_and_record(&mut core, Tick(10), Event::WorkerExited {
            gpu: gpu(0),
            worker_incarnation: 1,
            reason: format!("sigkill trace {}", sentinels[4]),
        }).unwrap();
        log.apply_and_record(&mut core, Tick(11), Event::WorkerRegistered {
            gpu: gpu(0), worker_incarnation: 2, step_yield: true, nccl_version: 22300,
        }).unwrap();
        log.apply_and_record(&mut core, Tick(12), Event::NcclInitFailed {
            comm_id: 1, comm_generation: 1, gang_gpus: vec![gpu(0)], gpu: gpu(0), worker_incarnation: 2,
            detail: format!("nccl err {}", sentinels[5]),
        }).unwrap();

        // Replay must remain 100% deterministic with exact state_hash equality!
        let report = log.replay(None).unwrap();
        assert_eq!(
            (report.boot_id, report.hash_matches, report.final_state_hash, report.expected_state_hash, report.mismatches.len()),
            (1, true, core.state_hash(), core.state_hash(), 0)
        );
        drop(log);

        // Scan raw bytes of scheduler-wal.sqlite3 AND any -wal/-shm sidecar files on disk.
        let mut scanned_files = 0usize;
        for entry in std::fs::read_dir(dir.path()).unwrap() {
            let path = entry.unwrap().path();
            if !path.is_file() { continue; }
            scanned_files += 1;
            let raw = std::fs::read(&path).unwrap();
            for s in sentinels {
                assert!(
                    !raw.windows(s.len()).any(|w| w == s.as_bytes()),
                    "private sentinel {s:?} leaked into WAL file {}",
                    path.display()
                );
            }
        }
        assert!(scanned_files >= 1, "expected scheduler-wal.sqlite3 on disk");
    }

    #[test]
    fn wal_preserves_user_visible_reasons_on_cancel_fault_and_exit_while_keeping_disk_redacted() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join(SCHEDULER_WAL_FILE);
        let (mut core, mut log) = (Core::new(), SchedulerEventLog::open_with_limits(Some(&db), false, 64, 2).unwrap());
        let sentinels = ["PRIVATE_QUEUED_CANCEL_101", "PRIVATE_CUDA_XID_202", "PRIVATE_STDERR_303", "PRIVATE_RUNNING_CANCEL_404"];
        let start_gang = |log: &mut SchedulerEventLog, core: &mut Core, id: u64, t: u64| -> (u64, u64) {
            let spec = JobSpec { id: JobId(id), priority: Priority::Normal, model_key: "minimax-h3".into(), allowed_widths: vec![2], is_gang_capable: true, per_rank_vram_bytes: 8 << 30, per_rank_host_ram_bytes: 2 << 30, ..JobSpec::default() };
            let mint = log.apply_and_record(core, Tick(t), Event::SubmitJob(spec)).unwrap();
            let (cid, cgen) = mint.iter().find_map(|c| match c { Command::MintNcclUniqueId { comm_id, comm_generation, .. } => Some((*comm_id, *comm_generation)), _ => None }).expect("mint");
            let gpus = vec![gpu(0), gpu(1)];
            log.apply_and_record(core, Tick(t + 1), Event::NcclUniqueIdMinted { comm_id: cid, comm_generation: cgen, gang_gpus: gpus.clone(), unique_id_b64: "uid".into(), worker_incarnation: 1 }).unwrap();
            for i in 0..2 { log.apply_and_record(core, Tick(t + 2 + u64::from(i)), Event::NcclCommReady { comm_id: cid, comm_generation: cgen, gang_gpus: gpus.clone(), gpu: gpu(i), worker_incarnation: 1, comm_vram_bytes: 64 << 20 }).unwrap(); }
            (cid, cgen)
        };

        for (t, ev) in [(0, boot_ev(2)), (1, reg_ev(0)), (2, reg_ev(1))] { log.apply_and_record(&mut core, Tick(t), ev).unwrap(); }

        // 1. Queued CancelJob preserves raw reason on FailJob.
        let (cid1, cgen1) = start_gang(&mut log, &mut core, 10, 3);
        log.apply_and_record(&mut core, Tick(8), Event::SubmitJob(job_spec(11))).unwrap();
        let raw_q_cancel = format!("user canceled queued job {}", sentinels[0]);
        let q_cmds = log.apply_and_record(&mut core, Tick(9), Event::CancelJob { job_id: JobId(11), reason: raw_q_cancel.clone() }).unwrap();
        assert!(q_cmds.iter().any(|c| matches!(c, Command::FailJob { job_id: JobId(11), reason } if *reason == raw_q_cancel)));

        // 2. GpuFault preserves raw CUDA Xid on FailJob + surviving-rank CancelWorkerJob + AbortNcclComm, keeping Core redacted.
        let raw_fault = format!("CUDA Xid 79 fallen off bus ({})", sentinels[1]);
        let fault_msg = format!("gpu {} fault: {raw_fault}", gpu(0));
        let f_cmds = log.apply_and_record(&mut core, Tick(10), Event::GpuFault { gpu: gpu(0), reason: raw_fault.clone() }).unwrap();
        assert!(f_cmds.iter().any(|c| matches!(c, Command::FailJob { job_id: JobId(10), reason } if *reason == fault_msg)));
        assert!(f_cmds.iter().any(|c| matches!(c, Command::CancelWorkerJob { job_id: JobId(10), gpu: g, reason, .. } if *g == gpu(1) && *reason == fault_msg)));
        assert!(f_cmds.iter().any(|c| matches!(c, Command::AbortNcclComm { gpu: g, reason, .. } if *g == gpu(1) && *reason == raw_fault)));
        assert!(matches!(core.gpu_state(&gpu(0)), Some(GpuState::Out { reason }) if reason == "gpu_hardware_fault"));

        log.apply_and_record(&mut core, Tick(11), Event::NcclCommAborted { comm_id: cid1, comm_generation: cgen1, gang_gpus: vec![gpu(0), gpu(1)], gpu: gpu(1), worker_incarnation: 1 }).unwrap();
        log.apply_and_record(&mut core, Tick(12), Event::GpuRecovered { gpu: gpu(0) }).unwrap();

        // 3. WorkerExited preserves raw stderr crash on FailJob + surviving-rank CancelWorkerJob + AbortNcclComm, keeping Core redacted.
        let _ = start_gang(&mut log, &mut core, 12, 13);
        let raw_exit = format!("worker exited with SIGSEGV: stderr {}", sentinels[2]);
        let exit_msg = format!("gpu {} fault: {raw_exit}", gpu(1));
        let e_cmds = log.apply_and_record(&mut core, Tick(20), Event::WorkerExited { gpu: gpu(1), worker_incarnation: 1, reason: raw_exit.clone() }).unwrap();
        assert!(e_cmds.iter().any(|c| matches!(c, Command::FailJob { job_id: JobId(12), reason } if *reason == exit_msg)));
        assert!(e_cmds.iter().any(|c| matches!(c, Command::CancelWorkerJob { job_id: JobId(12), gpu: g, reason, .. } if *g == gpu(0) && *reason == exit_msg)));
        assert!(e_cmds.iter().any(|c| matches!(c, Command::AbortNcclComm { gpu: g, reason, .. } if *g == gpu(0) && *reason == raw_exit)));
        assert!(matches!(core.gpu_state(&gpu(1)), Some(GpuState::Out { reason }) if reason == "worker_exited"));

        // 4. Running CancelJob + JobFinished preserve raw cancel reason on CancelWorkerJob & FailJob while Core.canceling stays redacted.
        log.apply_and_record(&mut core, Tick(21), Event::SubmitJob(job_spec(13))).unwrap();
        let raw_run_cancel = format!("user canceled active job {}", sentinels[3]);
        let rc_cmds = log.apply_and_record(&mut core, Tick(22), Event::CancelJob { job_id: JobId(13), reason: raw_run_cancel.clone() }).unwrap();
        assert!(rc_cmds.iter().any(|c| matches!(c, Command::CancelWorkerJob { job_id: JobId(13), gpu: g, reason, .. } if *g == gpu(0) && *reason == raw_run_cancel)));
        assert_eq!(core.running.get(&JobId(13)).and_then(|r| r.canceling.as_deref()), Some("canceled"));
        let fin_cmds = log.apply_and_record(&mut core, Tick(23), Event::JobFinished { job_id: JobId(13), ok: false, detail: "worker stopped".into() }).unwrap();
        assert!(fin_cmds.iter().any(|c| matches!(c, Command::FailJob { job_id: JobId(13), reason } if *reason == raw_run_cancel)));
        assert!(log.pending_cancel_reasons.is_empty());

        // 5. Replay matches Core::state_hash() bit-for-bit, and SQLite rows + raw disk files leak ZERO sentinels.
        let report = log.replay(None).unwrap();
        assert_eq!((report.boot_id, report.hash_matches, report.final_state_hash, report.expected_state_hash, report.mismatches.len()), (1, true, core.state_hash(), core.state_hash(), 0));
        drop(log);

        let conn = Connection::open(&db).unwrap();
        assert!(conn.query_row("SELECT COUNT(*) FROM snapshots", [], |r| r.get::<_, i64>(0)).unwrap() >= 1);
        for sql in ["SELECT event_json FROM events", "SELECT core_json FROM snapshots"] {
            let mut stmt = conn.prepare(sql).unwrap();
            for row in stmt.query_map([], |r| r.get::<_, String>(0)).unwrap().map(Result::unwrap) {
                for s in sentinels { assert!(!row.contains(s), "sentinel {s:?} leaked into {sql}"); }
            }
        }
        drop(conn);
        for entry in std::fs::read_dir(dir.path()).unwrap() {
            let path = entry.unwrap().path();
            if !path.is_file() { continue; }
            let raw = std::fs::read(&path).unwrap();
            for s in sentinels { assert!(!raw.windows(s.len()).any(|w| w == s.as_bytes()), "sentinel {s:?} leaked into {}", path.display()); }
        }
    }

    #[test]
    fn wal_replay_determinism_across_unified_pause_expand_and_shrink_with_snapshots() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join(SCHEDULER_WAL_FILE);
        let (mut core, mut log) = (Core::new(), SchedulerEventLog::open_with_limits(Some(&db), false, 64, 3).unwrap());
        let h3 = JobSpec {
            id: JobId(2), priority: Priority::Normal, model_key: "minimax-h3".into(),
            allowed_widths: vec![1, 2], is_gang_capable: true, total_steps: Some(20),
            per_rank_vram_bytes: 8 << 30, per_rank_host_ram_bytes: 2 << 30, shared_slab_bytes: 2 << 30,
            ..JobSpec::default()
        };
        let mut blk = job_spec(1);
        blk.preferred_gpus = vec![gpu(0)];
        for (t, ev) in [(0, boot_ev(2)), (1, reg_ev(0)), (2, reg_ev(1)), (3, Event::SubmitJob(blk)), (4, Event::SubmitJob(h3))] {
            log.apply_and_record(&mut core, Tick(t), ev).unwrap();
        }
        log.apply_and_record(&mut core, Tick(5), Event::JobProgress { job_id: JobId(2), gpu: gpu(1), phase: executor_api::StagePhase::Denoise, step_ms: Some(2_000), remaining_ms: Some(36_000) }).unwrap();
        // GPU 0 finishes -> H3 yields to expand [1] -> [0, 1].
        let fin = log.apply_and_record(&mut core, Tick(10), Event::JobFinished { job_id: JobId(1), ok: true, detail: String::new() }).unwrap();
        assert!(fin.iter().any(|c| matches!(c, Command::YieldWorkerJob { job_id: JobId(2), .. })));
        let p1 = log.apply_and_record(&mut core, Tick(11), Event::JobPaused { job_id: JobId(2), state_bytes: 20 << 20, next_step: 2, total_steps: 20 }).unwrap();
        let (cid, cgen) = p1.iter().find_map(|c| match c { Command::MintNcclUniqueId { comm_id, comm_generation, .. } => Some((*comm_id, *comm_generation)), _ => None }).expect("mint");
        log.apply_and_record(&mut core, Tick(12), Event::NcclUniqueIdMinted { comm_id: cid, comm_generation: cgen, gang_gpus: vec![gpu(0), gpu(1)], unique_id_b64: "U".into(), worker_incarnation: 1 }).unwrap();
        for i in 0..2 {
            log.apply_and_record(&mut core, Tick(13 + u64::from(i)), Event::NcclCommReady { comm_id: cid, comm_generation: cgen, gang_gpus: vec![gpu(0), gpu(1)], gpu: gpu(i), worker_incarnation: 1, comm_vram_bytes: 64 << 20 }).unwrap();
        }
        log.apply_and_record(&mut core, Tick(16), Event::JobProgress { job_id: JobId(2), gpu: gpu(0), phase: executor_api::StagePhase::Denoise, step_ms: Some(1_200), remaining_ms: Some(20_400) }).unwrap();
        // Interactive job arrives -> H3 shrinks [0, 1] -> [0].
        let mut inter = job_spec(3);
        inter.priority = Priority::Interactive;
        let shrink = log.apply_and_record(&mut core, Tick(20), Event::SubmitJob(inter)).unwrap();
        assert!(shrink.iter().any(|c| matches!(c, Command::YieldWorkerJob { job_id: JobId(2), .. })));
        let p2 = log.apply_and_record(&mut core, Tick(22), Event::JobPaused { job_id: JobId(2), state_bytes: 20 << 20, next_step: 4, total_steps: 20 }).unwrap();
        assert!(p2.iter().any(|c| matches!(c, Command::DispatchGangRank { job_id: JobId(3), .. })));
        assert!(p2.iter().any(|c| matches!(c, Command::DispatchGangRank { job_id: JobId(2), world_size: 1, resume_checkpoint: true, .. })));
        let report = log.replay(None).unwrap();
        assert_eq!((report.boot_id, report.hash_matches, report.final_state_hash, report.mismatches.len()), (1, true, core.state_hash(), 0));
    }

    #[test]
    fn wal_replay_determinism_across_promote_job_with_snapshots() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join(SCHEDULER_WAL_FILE);
        let (mut core, mut log) = (Core::new(), SchedulerEventLog::open_with_limits(Some(&db), false, 64, 2).unwrap());

        let mut render = job_spec(1);
        render.yieldable = false;
        let mut batch_2 = job_spec(2);
        batch_2.priority = Priority::Batch;
        let mut batch_3 = job_spec(3);
        batch_3.priority = Priority::Batch;
        batch_3.total_steps = Some(20);

        for (t, ev) in [
            (0, boot_ev(1)),
            (1, reg_ev(0)),
            (2, Event::SubmitJob(render)),
            (3, Event::SubmitJob(batch_2)),
            (4, Event::SubmitJob(batch_3)),
        ] {
            log.apply_and_record(&mut core, Tick(t), ev).unwrap();
        }

        // Promote Job 3 from Batch -> Normal and verify monotonic no-demotion back to Batch.
        let p_up = log
            .apply_and_record(&mut core, Tick(5), Event::PromoteJob { job_id: JobId(3), priority: Priority::Normal })
            .unwrap();
        assert!(p_up.is_empty());
        let p_noop = log
            .apply_and_record(&mut core, Tick(6), Event::PromoteJob { job_id: JobId(3), priority: Priority::Batch })
            .unwrap();
        assert!(p_noop.is_empty());

        // When Job 1 finishes, promoted Job 3 MUST dispatch ahead of earlier Batch Job 2.
        let fin1 = log
            .apply_and_record(&mut core, Tick(10), Event::JobFinished { job_id: JobId(1), ok: true, detail: String::new() })
            .unwrap();
        assert!(fin1.iter().any(|c| matches!(c, Command::DispatchGangRank { job_id: JobId(3), .. })));
        assert!(!fin1.iter().any(|c| matches!(c, Command::DispatchGangRank { job_id: JobId(2), .. })));

        // Promote queued Job 2 to Interactive while Job 3 is running -> triggers yield/preemption.
        log.apply_and_record(&mut core, Tick(11), Event::JobProgress {
            job_id: JobId(3),
            gpu: gpu(0),
            phase: executor_api::StagePhase::Denoise,
            step_ms: Some(1_000),
            remaining_ms: Some(20_000),
        })
        .unwrap();
        let p_inter = log
            .apply_and_record(&mut core, Tick(12), Event::PromoteJob { job_id: JobId(2), priority: Priority::Interactive })
            .unwrap();
        assert!(p_inter.iter().any(|c| matches!(c, Command::YieldWorkerJob { job_id: JobId(3), .. })));

        // Full replay and suffix replay must round-trip `Event::PromoteJob` with exact state_hash match.
        let report = log.replay(None).unwrap();
        assert_eq!(
            (report.boot_id, report.hash_matches, report.final_state_hash, report.expected_state_hash, report.mismatches.len()),
            (1, true, core.state_hash(), core.state_hash(), 0)
        );
        let conn = Connection::open(&db).unwrap();
        let promote_count: i64 = conn
            .query_row("SELECT COUNT(*) FROM events WHERE event_json LIKE '%PromoteJob%'", [], |r| r.get(0))
            .unwrap();
        assert_eq!(promote_count, 3, "all three PromoteJob WAL events must be persisted");
        let suffix = log.replay(Some(5)).unwrap();
        assert_eq!(
            (suffix.boot_id, suffix.hash_matches, suffix.final_state_hash, suffix.mismatches.len()),
            (1, true, core.state_hash(), 0)
        );
    }
}
