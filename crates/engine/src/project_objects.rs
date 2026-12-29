//! Object bookkeeping (cl-984): the objects a signer wrote, their uses, each run's objects and its held memos. The
//! machine journal keeps an unscoped run's; a project's own are in `objects.sqlite3` in its machine area, opened only
//! under its verified scope, so no digest of a project's inputs, sources or outputs is the machine's.
use api::machine::LocalPrivateStorage;
use rusqlite::{params, Connection, OpenFlags, OptionalExtension, TransactionBehavior};
use platform::durable::{sealed, Durable};
use std::{
    cell::Cell,
    collections::{BTreeSet, HashMap, HashSet},
    io,
    path::Path,
    sync::{Arc, Mutex},
};
use tensorfs::format::ObjectRef;

use crate::journal::{ArtifactLeaseRow, HeldMemo};

/// A database error of a project's records.
pub(crate) fn failed(error: rusqlite::Error) -> io::Error {
    use rusqlite::ErrorCode::{DatabaseBusy, DatabaseLocked};
    match error.sqlite_error_code() {
        Some(DatabaseBusy | DatabaseLocked) => Held::Records.into(),
        _ => crate::journal::said_of("the project's records", &crate::journal::db_error(error)),
    }
}

/// What of a project somebody else has open, which its runs wait for.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Held {
    /// Another program is writing to its records.
    Records,
    /// The store its files go to.
    Objects,
}
impl std::fmt::Display for Held {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Held::Records => "This project's .vault-machine/objects.sqlite3 is open in another program. Close it there, and the project's runs go on.",
            Held::Objects => "This project's .vault-machine/objects is still in use, by a run from before its folder was moved, or by another Cozy. The project's runs go on once that ends.",
        })
    }
}
impl std::error::Error for Held {}
impl From<Held> for io::Error {
    fn from(held: Held) -> Self { io::Error::other(held) }
}
pub(crate) fn held_by(error: &io::Error) -> Option<Held> {
    error.get_ref()?.downcast_ref().copied()
}
pub(crate) fn held_open(error: &io::Error) -> bool {
    held_by(error).is_some()
}
pub(crate) fn held_again(error: &io::Error) -> Option<io::Error> {
    held_by(error).map(|held| io::Error::new(error.kind(), held))
}

fn now_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |since| since.as_millis() as i64)
}

/// A project's own database, `objects.sqlite3` in its machine area: the object bookkeeping, its runs' plans (`plans`) and the payloads
/// its runs' rows in the machine journal name (`private_journal`). Its verified scope keeps this machine's one connection
/// (`private_io::records`). Other programs may read the file at any time, and write to it while the project has no unfinished run here
/// (`keep`).
pub(crate) struct Records {
    /// None once its scope closed.
    connection: Mutex<Option<Connection>>,
    durable: Durable,
    /// The units that keep it now (`change`), and how many did before.
    users: Mutex<(usize, u64)>,
}

impl Records {
    pub(crate) fn open(area: &Path) -> io::Result<Self> {
        let path = area.join("objects.sqlite3");
        let wait = std::time::Duration::from_secs(30);
        let mut connection = sealed::open(&path, OpenFlags::default(), wait).map_err(failed)?;
        let durable = Durable::on_disk(path);
        connection
            .execute_batch(
                "PRAGMA journal_mode=WAL; PRAGMA temp_store=MEMORY;
        CREATE TABLE IF NOT EXISTS payloads(sequence INTEGER PRIMARY KEY,id TEXT NOT NULL UNIQUE,context TEXT NOT NULL,body BLOB NOT NULL);
        CREATE INDEX IF NOT EXISTS payloads_context ON payloads(context);
        CREATE TABLE IF NOT EXISTS objects(actor TEXT NOT NULL,sha256 TEXT NOT NULL,length INTEGER NOT NULL,client_sealed INTEGER NOT NULL DEFAULT 0,PRIMARY KEY(actor,sha256));
        CREATE TABLE IF NOT EXISTS object_uses(sha256 TEXT PRIMARY KEY,length INTEGER NOT NULL,used_ms INTEGER NOT NULL);
        CREATE TABLE IF NOT EXISTS run_objects(execution INTEGER NOT NULL,sha256 TEXT NOT NULL,length INTEGER NOT NULL,PRIMARY KEY(execution,sha256));
        CREATE INDEX IF NOT EXISTS run_objects_digest ON run_objects(sha256);
        CREATE TABLE IF NOT EXISTS held_memos(actor TEXT NOT NULL,computation TEXT NOT NULL,record BLOB NOT NULL,used_ms INTEGER NOT NULL DEFAULT 0,PRIMARY KEY(actor,computation));
        CREATE TABLE IF NOT EXISTS held_memo_objects(actor TEXT NOT NULL,computation TEXT NOT NULL,sha256 TEXT NOT NULL,PRIMARY KEY(actor,computation,sha256));
        CREATE INDEX IF NOT EXISTS held_memo_objects_digest ON held_memo_objects(sha256);
        CREATE TABLE IF NOT EXISTS artifact_leases(id TEXT PRIMARY KEY,actor TEXT NOT NULL,sha256 TEXT NOT NULL,length INTEGER NOT NULL,expires_at_ms INTEGER NOT NULL,created_at_ms INTEGER NOT NULL);
        CREATE INDEX IF NOT EXISTS artifact_leases_sha256 ON artifact_leases(sha256);
        CREATE INDEX IF NOT EXISTS artifact_leases_expires ON artifact_leases(expires_at_ms);",
            )
            .map_err(failed)?;
        sealed::flushed_by(&connection, &durable).map_err(failed)?;
        connection.execute_batch(crate::plans::TABLES).map_err(failed)?;
        ensure_objects_client_sealed_column(&connection)?;
        crate::private_journal::adopt_files(&mut connection, area)?;
        // From here on a write is one try: whoever has the file open may keep it for as long as it likes, and its run then says so.
        connection.busy_timeout(std::time::Duration::ZERO).map_err(failed)?;
        Ok(Self { connection: Mutex::new(Some(connection)), durable, users: Mutex::default() })
    }

    #[cfg(test)]
    pub(crate) fn durable(&self) -> &Durable {
        &self.durable
    }

    /// Leaves its file no room to grow, or gives it room again.
    #[cfg(test)]
    pub(crate) fn full(&self, full: bool) {
        let held = self.connection.lock().unwrap();
        let connection = held.as_ref().unwrap();
        let pages: i64 = connection.query_row("PRAGMA page_count", [], |row| row.get(0)).unwrap();
        let most = if full { pages } else { 1 << 30 };
        let _: i64 = connection.query_row(&format!("PRAGMA max_page_count={most}"), [], |row| row.get(0)).unwrap();
    }

    /// The project has an unfinished run: no other program writes here until it has none (`let_go`), so none can come between a run
    /// and its records. Refused as held if one does now.
    pub(crate) fn keep(&self) -> io::Result<()> {
        self.connection.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map_or(Ok(()), sealed::keep).map_err(failed)
    }
    /// The project had no unfinished run once `turn` units had kept it: others may write here again, unless more did since, or others
    /// than the `mine` that ask are at it.
    pub(crate) fn let_go(&self, turn: u64, mine: usize) {
        let open = self.connection.lock().unwrap_or_else(|e| e.into_inner());
        if *self.users() != (mine, turn) {
            return;
        }
        if let Some(Err(error)) = open.as_ref().map(sealed::let_go) {
            tracing::warn!("other programs still can't write to a project's records: {}", crate::private_io::kind(&failed(error)));
        }
    }

    /// The project opens and has no unfinished run: its older plans go (`plans::clear`).
    pub(crate) fn clear_plans(&self) {
        let open = self.connection.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(Err(error)) = open.as_ref().map(crate::plans::clear) {
            tracing::warn!("a project's older plans stay for now: {}", crate::private_io::kind(&failed(error)));
        }
    }

    /// How many units kept the project so far.
    pub(crate) fn turn(&self) -> u64 {
        self.users().1
    }
    /// A unit that kept the project has written the run it accepted, or accepted none.
    pub(crate) fn kept(&self) {
        let mut users = self.users();
        *users = (users.0 - 1, users.1 + 1);
    }
    /// Never held while the folder is asked.
    fn users(&self) -> std::sync::MutexGuard<'_, (usize, u64)> {
        self.users.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// After the work in hand: everything on disk and the file let go, so its folder can be unmounted, copied or moved.
    pub(crate) fn close(&self) -> io::Result<()> {
        let mut connection = self.connection.lock().unwrap_or_else(|e| e.into_inner());
        let flushed = self.durable.wait(self.durable.committed());
        *connection = None;
        flushed
    }
}

thread_local! {
    static UNWAITED: Cell<bool> = const { Cell::new(false) };
}
/// `work`, none of whose writes to a project's database is waited for here: the next one that is takes them to the disk too.
pub(crate) fn unwaited<T>(work: impl FnOnce() -> T) -> T {
    struct Before(bool);
    impl Drop for Before {
        fn drop(&mut self) {
            UNWAITED.set(self.0);
        }
    }
    let _before = Before(UNWAITED.replace(true));
    work()
}

/// `work` on the project's database, under its verified scope. What it wrote is on disk when this returns, but for [`unwaited`].
pub(crate) fn on<T>(scope: &LocalPrivateStorage, work: impl FnOnce(&mut Connection) -> io::Result<T>) -> io::Result<T> {
    let (done, wrote) = with(scope, |_, connection| work(connection))?;
    if let Some((records, commit)) = wrote.filter(|_| !UNWAITED.get()) {
        on_disk(&records, commit)?;
    }
    Ok(done)
}

/// `work` on the project's database, all of it or nothing, for a unit of the machine's journal (`private_journal::unit`); on disk when
/// this returns, if it is `durable`. If the unit `keeps` the project, no other program writes there from now on (`Records::kept`).
pub(crate) fn change(scope: &LocalPrivateStorage, keeps: bool, durable: bool, work: impl FnOnce(&Connection) -> io::Result<()>) -> io::Result<()> {
    let _at_work = crate::private_io::at_work(&scope.project_id);
    let ((), wrote) = with(scope, |records, connection| {
        if keeps {
            records.users().0 += 1;
        }
        let kept = if keeps { sealed::keep(connection).map_err(failed) } else { Ok(()) };
        let done = kept.and_then(|()| {
            let tx = connection.transaction_with_behavior(TransactionBehavior::Immediate).map_err(failed)?;
            work(&tx)?;
            tx.commit().map_err(failed)
        });
        if done.is_err() && keeps {
            records.users().0 -= 1;
        }
        done
    })?;
    let Some((records, commit)) = wrote.filter(|_| durable) else { return Ok(()) };
    let flushed = on_disk(&records, commit);
    if flushed.is_err() && keeps {
        records.users().0 -= 1;
    }
    flushed
}

/// What `work` answers, and the commit it made, if any.
type Wrote = Option<(Arc<Records>, u64)>;
fn with<T>(scope: &LocalPrivateStorage, work: impl FnOnce(&Records, &mut Connection) -> io::Result<T>) -> io::Result<(T, Wrote)> {
    let records = crate::private_io::records(scope)?;
    crate::private_io::asking(crate::private_io::Asked::Records, scope, || {
        let mut open = records.connection.lock().unwrap_or_else(|e| e.into_inner());
        let connection = open.as_mut().ok_or_else(crate::private_io::denied)?;
        let before = connection.total_changes();
        let done = work(&records, connection)?;
        let wrote = connection.total_changes() != before;
        drop(open);
        Ok((done, wrote.then(|| (records.clone(), records.durable.committed()))))
    })
}

fn on_disk(records: &Records, commit: u64) -> io::Result<()> {
    records.durable.wait(commit).map_err(|error| crate::journal::not_written(&error))
}

/// Ensures pre-existing `objects` tables carry the additive `client_sealed` column.
pub(crate) fn ensure_objects_client_sealed_column(conn: &Connection) -> io::Result<()> {
    let mut stmt = conn.prepare("PRAGMA table_info(objects)").map_err(failed)?;
    let mut rows = stmt.query([]).map_err(failed)?;
    while let Some(row) = rows.next().map_err(failed)? {
        if row.get::<_, String>(1).ok().as_deref() == Some("client_sealed") {
            return Ok(());
        }
    }
    drop(rows);
    drop(stmt);
    conn.execute(
        "ALTER TABLE objects ADD COLUMN client_sealed INTEGER NOT NULL DEFAULT 0",
        [],
    )
    .map_err(failed)?;
    Ok(())
}

/// The length and `client_sealed` flag of `sha256` as `actor` wrote it, if it did.
pub(crate) fn object_meta(
    conn: &Connection,
    actor: &str,
    sha256: &str,
) -> io::Result<Option<(u64, bool)>> {
    conn.query_row(
        "SELECT length, client_sealed FROM objects WHERE actor=?1 AND sha256=?2",
        params![actor, sha256],
        |row| Ok((row.get::<_, u64>(0)?, row.get::<_, i64>(1)? != 0)),
    )
    .optional()
    .map_err(failed)
}

/// The length of `sha256` as `actor` wrote it, if it did.
pub(crate) fn object(conn: &Connection, actor: &str, sha256: &str) -> io::Result<Option<u64>> {
    Ok(object_meta(conn, actor, sha256)?.map(|(length, _)| length))
}

/// `actor` wrote `object` with optional `client_sealed` (`Cozy-Sealed: czvb1`) tag.
pub(crate) fn bind_with_sealed(
    conn: &Connection,
    actor: &str,
    object: &ObjectRef,
    client_sealed: bool,
) -> io::Result<()> {
    conn.execute(
        "INSERT INTO objects(actor,sha256,length,client_sealed) VALUES(?1,?2,?3,?4) \
         ON CONFLICT(actor,sha256) DO UPDATE SET length=excluded.length, client_sealed=MAX(objects.client_sealed, excluded.client_sealed) \
         WHERE length<>excluded.length OR client_sealed<excluded.client_sealed",
        params![actor, object.sha256, object.length, i64::from(client_sealed)],
    )
    .map_err(failed)?;
    Ok(())
}

/// `actor` wrote `object`.
pub(crate) fn bind(conn: &Connection, actor: &str, object: &ObjectRef) -> io::Result<()> {
    bind_with_sealed(conn, actor, object, false)
}

/// Outcome of deleting an actor-owned object (`DELETE /v1/objects/{digest}`).
pub(crate) enum DeleteObjectOutcome {
    NotFound,
    InUse,
    Deleted { unreferenced: Option<ObjectRef> },
}

/// Deletes `actor`'s ownership of `sha256` in `conn`, refusing `InUse` when pinned by any
/// execution in `live_runs`, and returning `unreferenced: Some(ObjectRef)` when no other actor,
/// run, active lease, or held memo references the blob.
pub(crate) fn delete_object(
    conn: &mut Connection,
    actor: &str,
    sha256: &str,
    live_runs: &HashSet<i64>,
    actor_terminal_runs: &HashSet<i64>,
) -> io::Result<DeleteObjectOutcome> {
    let tx = conn
        .transaction_with_behavior(TransactionBehavior::Immediate)
        .map_err(failed)?;
    let Some(length) = object(&tx, actor, sha256)? else {
        return Ok(DeleteObjectOutcome::NotFound);
    };
    let exec_ids: Vec<i64> = {
        let mut stmt = tx
            .prepare("SELECT execution FROM run_objects WHERE sha256=?1")
            .map_err(failed)?;
        let rows = stmt.query_map([sha256], |row| row.get(0)).map_err(failed)?;
        rows.collect::<Result<_, _>>().map_err(failed)?
    };
    if exec_ids.iter().any(|id| live_runs.contains(id)) {
        return Ok(DeleteObjectOutcome::InUse);
    }
    for exec_id in &exec_ids {
        if actor_terminal_runs.contains(exec_id) {
            tx.execute(
                "DELETE FROM run_objects WHERE execution=?1 AND sha256=?2",
                params![exec_id, sha256],
            )
            .map_err(failed)?;
        }
    }
    tx.execute(
        "DELETE FROM objects WHERE actor=?1 AND sha256=?2",
        params![actor, sha256],
    )
    .map_err(failed)?;
    tx.execute(
        "DELETE FROM held_memos WHERE actor=?1 AND computation IN (SELECT computation FROM held_memo_objects WHERE actor=?1 AND sha256=?2)",
        params![actor, sha256],
    )
    .map_err(failed)?;
    tx.execute(
        "DELETE FROM held_memo_objects WHERE actor=?1 AND computation NOT IN (SELECT computation FROM held_memos WHERE actor=?1)",
        [actor],
    )
    .map_err(failed)?;
    let still_referenced: bool = tx
        .query_row(
            "SELECT EXISTS(SELECT 1 FROM objects WHERE sha256=?1) \
               OR EXISTS(SELECT 1 FROM run_objects WHERE sha256=?1) \
               OR EXISTS(SELECT 1 FROM artifact_leases WHERE sha256=?1) \
               OR EXISTS(SELECT 1 FROM held_memo_objects WHERE sha256=?1)",
            params![sha256],
            |row| row.get(0),
        )
        .map_err(failed)?;
    let unreferenced = if !still_referenced {
        tx.execute("DELETE FROM object_uses WHERE sha256=?1", [sha256])
            .map_err(failed)?;
        Some(ObjectRef {
            sha256: sha256.to_owned(),
            length,
        })
    } else {
        None
    };
    tx.commit().map_err(failed)?;
    Ok(DeleteObjectOutcome::Deleted { unreferenced })
}

/// A use is written down once a minute: a run that waits for room on its disk is asked for every few seconds, its files each time, and
/// would take the last of that room by it (cl-1522).
const USE_MS: i64 = 60_000;

pub(crate) fn touch(conn: &Connection, object: &ObjectRef) -> io::Result<()> {
    crate::storage::check_digest("run object", &object.sha256, false)?;
    conn.execute(
        "INSERT INTO object_uses(sha256,length,used_ms) VALUES(?1,?2,?3) \
         ON CONFLICT(sha256) DO UPDATE SET used_ms=excluded.used_ms WHERE ABS(excluded.used_ms-used_ms)>=?4",
        params![object.sha256, object.length, now_ms(), USE_MS],
    )
    .map_err(failed)?;
    Ok(())
}

/// Execution `execution` (its machine journal id) names `objects`.
pub(crate) fn reference(
    conn: &Connection,
    execution: &str,
    objects: &[ObjectRef],
) -> io::Result<()> {
    for object in objects {
        touch(conn, object)?;
        conn.execute(
            "INSERT OR IGNORE INTO run_objects(execution,sha256,length) VALUES(?1,?2,?3)",
            params![execution, object.sha256, object.length],
        )
        .map_err(failed)?;
    }
    Ok(())
}

/// Holds `held`, each signer keeping its `keep` most recently used.
pub(crate) fn hold(conn: &Connection, held: &HeldMemo, keep: i64) -> io::Result<()> {
    let HeldMemo {
        actor,
        computation,
        record,
        objects,
    } = held;
    conn.execute(
        "INSERT OR REPLACE INTO held_memos(actor,computation,record,used_ms) VALUES(?1,?2,?3,?4)",
        params![actor, computation, record, now_ms()],
    )
    .map_err(failed)?;
    conn.execute(
        "DELETE FROM held_memos WHERE actor=?1 AND computation NOT IN (SELECT computation FROM held_memos WHERE actor=?1 ORDER BY used_ms DESC LIMIT ?2)",
        params![actor, keep],
    )
    .map_err(failed)?;
    conn.execute(
        "DELETE FROM held_memo_objects WHERE actor=?1 AND computation NOT IN (SELECT computation FROM held_memos WHERE actor=?1)",
        params![actor],
    )
    .map_err(failed)?;
    conn.execute(
        "DELETE FROM held_memo_objects WHERE actor=?1 AND computation=?2",
        params![actor, computation],
    )
    .map_err(failed)?;
    for sha256 in objects {
        conn.execute(
            "INSERT OR IGNORE INTO held_memo_objects(actor,computation,sha256) VALUES(?1,?2,?3)",
            params![actor, computation, sha256],
        )
        .map_err(failed)?;
    }
    Ok(())
}

/// The record held for `actor`'s `computation`, now used.
pub(crate) fn held(
    conn: &Connection,
    actor: &str,
    computation: &str,
) -> io::Result<Option<Vec<u8>>> {
    let record: Option<Vec<u8>> = conn
        .query_row(
            "SELECT record FROM held_memos WHERE actor=?1 AND computation=?2",
            params![actor, computation],
            |row| row.get(0),
        )
        .optional()
        .map_err(failed)?;
    if record.is_some() {
        conn.execute(
            "UPDATE held_memos SET used_ms=?3 WHERE actor=?1 AND computation=?2",
            params![actor, computation, now_ms()],
        )
        .map_err(failed)?;
    }
    Ok(record)
}

/// The memo held for `actor`'s `computation` goes; the files it named, with their lengths.
pub(crate) fn drop_memo(conn: &Connection, actor: &str, computation: &str) -> io::Result<Vec<(String, u64)>> {
    let named = {
        let mut statement = conn
            .prepare("SELECT sha256,(SELECT length FROM objects WHERE objects.sha256=named.sha256 LIMIT 1) FROM held_memo_objects named WHERE actor=?1 AND computation=?2")
            .map_err(failed)?;
        let rows = statement
            .query_map(params![actor, computation], |row| Ok((row.get::<_, String>(0)?, row.get::<_, Option<i64>>(1)?)))
            .map_err(failed)?;
        rows.collect::<Result<Vec<_>, _>>().map_err(failed)?
    };
    for table in ["held_memos", "held_memo_objects"] {
        conn.execute(&format!("DELETE FROM {table} WHERE actor=?1 AND computation=?2"), params![actor, computation]).map_err(failed)?;
    }
    Ok(named.into_iter().filter_map(|(sha256, length)| Some((sha256, u64::try_from(length?).ok()?))).collect())
}

/// Every held memo naming `sha256` goes; how many.
pub(crate) fn drop_naming(conn: &Connection, sha256: &str) -> io::Result<usize> {
    let dropped = conn
        .execute(
            "DELETE FROM held_memos WHERE (actor,computation) IN (SELECT actor,computation FROM held_memo_objects WHERE sha256=?1)",
            [sha256],
        )
        .map_err(failed)?;
    conn.execute(
        "DELETE FROM held_memo_objects WHERE (actor,computation) NOT IN (SELECT actor,computation FROM held_memos)",
        [],
    )
    .map_err(failed)?;
    Ok(dropped)
}

/// Nothing of the project's objects is noted but what its `live` runs name, what's leased and what may have been used since `since_ms`: no more what runs that
/// are over read, made or left for reuse. Of those `gone` for good (by hash) not even that. Whether a use kept anything.
pub(crate) fn forget(conn: &mut Connection, since_ms: i64, gone: &[String], live: &HashSet<i64>) -> io::Result<bool> {
    let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate).map_err(failed)?;
    let (gone, live) = (serde_json::to_string(gone)?, serde_json::to_string(live)?);
    tx.execute("DELETE FROM run_objects WHERE execution NOT IN (SELECT value FROM json_each(?1))", [&live]).map_err(failed)?;
    let named = "SELECT sha256 FROM run_objects UNION SELECT sha256 FROM artifact_leases";
    // A use may be up to `USE_MS` later than it's noted (`touch`).
    tx.execute(
        &format!("DELETE FROM object_uses WHERE sha256 NOT IN ({named}) AND (used_ms<?1 OR sha256 IN (SELECT value FROM json_each(?2)))"),
        params![since_ms.saturating_sub(USE_MS), gone],
    )
    .map_err(failed)?;
    tx.execute(&format!("DELETE FROM objects WHERE sha256 NOT IN ({named} UNION SELECT sha256 FROM object_uses)"), []).map_err(failed)?;
    tx.execute_batch("DELETE FROM held_memos; DELETE FROM held_memo_objects;").map_err(failed)?;
    let kept = tx.query_row(&format!("SELECT EXISTS(SELECT 1 FROM object_uses WHERE sha256 NOT IN ({named}))"), [], |row| row.get(0)).map_err(failed)?;
    tx.commit().map_err(failed)?;
    Ok(kept)
}

/// What the project needs now: objects used since `since_ms`, those its `live` runs name, and
/// those held by unexpired per-project artifact leases.
pub(crate) fn needed(
    conn: &Connection,
    since_ms: i64,
    live: &HashSet<i64>,
) -> io::Result<Vec<ObjectRef>> {
    let mut needed: Vec<ObjectRef> = {
        let mut statement = conn
            .prepare("SELECT sha256,length FROM object_uses WHERE used_ms>=?1")
            .map_err(failed)?;
        let rows = statement
            .query_map([since_ms], |row| {
                Ok(ObjectRef {
                    sha256: row.get(0)?,
                    length: row.get(1)?,
                })
            })
            .map_err(failed)?;
        rows.collect::<Result<_, _>>().map_err(failed)?
    };
    {
        let mut statement = conn
            .prepare("SELECT execution,sha256,length FROM run_objects")
            .map_err(failed)?;
        let rows = statement
            .query_map([], |row| {
                Ok((
                    row.get::<_, i64>(0)?,
                    ObjectRef {
                        sha256: row.get(1)?,
                        length: row.get(2)?,
                    },
                ))
            })
            .map_err(failed)?;
        for row in rows {
            let (execution, object) = row.map_err(failed)?;
            if live.contains(&execution) && !needed.contains(&object) {
                needed.push(object);
            }
        }
    }
    {
        let mut statement = conn
            .prepare("SELECT sha256,length FROM artifact_leases")
            .map_err(failed)?;
        let rows = statement
            .query_map([], |row| {
                Ok(ObjectRef {
                    sha256: row.get(0)?,
                    length: u64::try_from(row.get::<_, i64>(1)?).unwrap_or(0),
                })
            })
            .map_err(failed)?;
        for row in rows {
            let object = row.map_err(failed)?;
            if !needed.contains(&object) {
                needed.push(object);
            }
        }
    }
    Ok(needed)
}

/// Whether nothing of the project needs `sha256`: no active artifact lease, no use since
/// `since_ms`, and none of its `live` runs names it.
pub(crate) fn releasable(
    conn: &Connection,
    sha256: &str,
    since_ms: i64,
    live: &HashSet<i64>,
) -> io::Result<bool> {
    let active_lease: bool = conn
        .query_row(
            "SELECT EXISTS(SELECT 1 FROM artifact_leases WHERE sha256=?1)",
            params![sha256],
            |row| row.get(0),
        )
        .map_err(failed)?;
    if active_lease {
        return Ok(false);
    }
    let used: bool = conn
        .query_row(
            "SELECT EXISTS(SELECT 1 FROM object_uses WHERE sha256=?1 AND used_ms>=?2)",
            params![sha256, since_ms],
            |row| row.get(0),
        )
        .map_err(failed)?;
    if used {
        return Ok(false);
    }
    let mut statement = conn
        .prepare("SELECT execution FROM run_objects WHERE sha256=?1")
        .map_err(failed)?;
    let rows = statement
        .query_map([sha256], |row| row.get::<_, i64>(0))
        .map_err(failed)?;
    for row in rows {
        if live.contains(&row.map_err(failed)?) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Creates a per-project artifact lease inside `.vault-machine/objects.sqlite3` so neither
/// `project_id` nor project artifact digests are ever written to the global machine journal.
pub(crate) fn create_lease(
    conn: &mut Connection,
    id: &str,
    actor: &str,
    object: &ObjectRef,
    expires_at_ms: i64,
    now_ms: i64,
) -> io::Result<ArtifactLeaseRow> {
    let tx = conn
        .transaction_with_behavior(TransactionBehavior::Immediate)
        .map_err(failed)?;
    bind(&tx, actor, object)?;
    touch(&tx, object)?;
    tx.execute(
        "INSERT INTO artifact_leases(id,actor,sha256,length,expires_at_ms,created_at_ms) VALUES(?1,?2,?3,?4,?5,?6)",
        params![id, actor, &object.sha256, object.length as i64, expires_at_ms, now_ms],
    )
    .map_err(failed)?;
    tx.commit().map_err(failed)?;
    Ok(ArtifactLeaseRow {
        id: id.to_owned(),
        actor: actor.to_owned(),
        sha256: object.sha256.clone(),
        length: object.length,
        expires_at_ms,
    })
}

/// Looks up a per-project artifact lease by `id`.
pub(crate) fn get_lease(conn: &Connection, id: &str) -> io::Result<Option<ArtifactLeaseRow>> {
    conn.query_row(
        "SELECT id,actor,sha256,length,expires_at_ms FROM artifact_leases WHERE id=?1",
        [id],
        |row| {
            Ok(ArtifactLeaseRow {
                id: row.get(0)?,
                actor: row.get(1)?,
                sha256: row.get(2)?,
                length: u64::try_from(row.get::<_, i64>(3)?).unwrap_or(0),
                expires_at_ms: row.get(4)?,
            })
        },
    )
    .optional()
    .map_err(failed)
}

/// Lists `(lease_id, actor)` rows whose lease id starts with `prefix` in this project's DB.
pub(crate) fn list_leases_by_prefix(
    conn: &Connection,
    prefix: &str,
) -> io::Result<Vec<(String, String)>> {
    let mut stmt = conn
        .prepare("SELECT id, actor FROM artifact_leases")
        .map_err(failed)?;
    let rows = stmt
        .query_map([], |row| Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?)))
        .map_err(failed)?;
    let mut out = Vec::new();
    for row in rows {
        let (id, actor) = row.map_err(failed)?;
        if id.starts_with(prefix) {
            out.push((id, actor));
        }
    }
    Ok(out)
}

/// Extends an unexpired per-project artifact lease `id` owned by `actor`.
pub(crate) fn extend_lease(
    conn: &mut Connection,
    id: &str,
    actor: &str,
    expires_at_ms: i64,
    now_ms: i64,
) -> io::Result<Option<ArtifactLeaseRow>> {
    let tx = conn
        .transaction_with_behavior(TransactionBehavior::Immediate)
        .map_err(failed)?;
    let existing: Option<(String, String, i64)> = tx
        .query_row(
            "SELECT actor,sha256,length FROM artifact_leases WHERE id=?1",
            [id],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
        )
        .optional()
        .map_err(failed)?;
    let Some((owner, sha256, length_i64)) = existing else {
        return Ok(None);
    };
    if owner != actor {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "artifact lease belongs to another actor",
        ));
    }
    let _ = now_ms;
    let length = u64::try_from(length_i64).unwrap_or(0);
    let object = ObjectRef {
        sha256: sha256.clone(),
        length,
    };
    tx.execute(
        "UPDATE artifact_leases SET expires_at_ms=?2 WHERE id=?1",
        params![id, expires_at_ms],
    )
    .map_err(failed)?;
    touch(&tx, &object)?;
    tx.commit().map_err(failed)?;
    Ok(Some(ArtifactLeaseRow {
        id: id.to_owned(),
        actor: owner,
        sha256,
        length,
        expires_at_ms,
    }))
}

/// Outcome of deleting one per-project lease in `objects.sqlite3`.
pub(crate) enum ProjectLeaseDelete {
    NotFound,
    Forbidden,
    Deleted {
        sha256: String,
        released_actors: Vec<(String, String)>,
        candidate_objects: Vec<ObjectRef>,
        owned_uses: Vec<String>,
    },
}

fn release_unleased_in_tx(
    tx: &rusqlite::Transaction<'_>,
    released: &[(String, String, u64)],
    now_ms: i64,
    live_runs: &HashSet<i64>,
    terminal_runs_by_actor: &HashMap<String, HashSet<i64>>,
) -> io::Result<(Vec<(String, String)>, Vec<ObjectRef>, Vec<String>)> {
    let mut released_actors = Vec::new();
    let mut candidate_objects = Vec::new();
    let mut owned_uses = BTreeSet::new();
    let mut seen_sha = BTreeSet::new();
    let _ = now_ms;
    for (actor, sha256, length) in released {
        let actor_held: bool = tx
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM artifact_leases WHERE actor=?1 AND sha256=?2) \
                   OR EXISTS(SELECT 1 FROM held_memo_objects WHERE actor=?1 AND sha256=?2)",
                params![actor, sha256],
                |row| row.get(0),
            )
            .map_err(failed)?;
        if actor_held {
            continue;
        }
        let exec_ids: Vec<i64> = {
            let mut stmt = tx
                .prepare("SELECT execution FROM run_objects WHERE sha256=?1")
                .map_err(failed)?;
            let rows = stmt.query_map([sha256], |row| row.get(0)).map_err(failed)?;
            rows.collect::<Result<_, _>>().map_err(failed)?
        };
        let has_live_run = exec_ids.iter().any(|id| live_runs.contains(id));
        if has_live_run {
            continue;
        }
        if let Some(actor_terminals) = terminal_runs_by_actor.get(actor) {
            for exec_id in &exec_ids {
                if actor_terminals.contains(exec_id) {
                    tx.execute(
                        "DELETE FROM run_objects WHERE execution=?1 AND sha256=?2",
                        params![exec_id, sha256],
                    )
                    .map_err(failed)?;
                }
            }
        }
        tx.execute(
            "DELETE FROM objects WHERE actor=?1 AND sha256=?2",
            params![actor, sha256],
        )
        .map_err(failed)?;
        released_actors.push((actor.clone(), sha256.clone()));

        let still_referenced: bool = tx
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM artifact_leases WHERE sha256=?1) \
                   OR EXISTS(SELECT 1 FROM objects WHERE sha256=?1) \
                   OR EXISTS(SELECT 1 FROM run_objects WHERE sha256=?1) \
                   OR EXISTS(SELECT 1 FROM held_memo_objects WHERE sha256=?1)",
                params![sha256],
                |row| row.get(0),
            )
            .map_err(failed)?;
        if !still_referenced && seen_sha.insert(sha256.clone()) {
            tx.execute("DELETE FROM object_uses WHERE sha256=?1", [sha256])
                .map_err(failed)?;
            if sha256.len() == 64 && sha256.bytes().all(|b| b.is_ascii_hexdigit()) {
                owned_uses.insert(sha256.clone());
            }
            candidate_objects.push(ObjectRef {
                sha256: sha256.clone(),
                length: *length,
            });
        }
    }
    Ok((
        released_actors,
        candidate_objects,
        owned_uses.into_iter().collect(),
    ))
}

/// Deletes a per-project lease `id` owned by `actor` and drops only `actor`'s own `objects` and
/// terminal `run_objects` rows, returning unreferenced objects for immediate unlink.
pub(crate) fn delete_lease(
    conn: &mut Connection,
    id: &str,
    actor: &str,
    now_ms: i64,
    live_runs: &HashSet<i64>,
    terminal_runs_by_actor: &HashMap<String, HashSet<i64>>,
) -> io::Result<ProjectLeaseDelete> {
    let tx = conn
        .transaction_with_behavior(TransactionBehavior::Immediate)
        .map_err(failed)?;
    let existing: Option<(String, String, i64)> = tx
        .query_row(
            "SELECT actor,sha256,length FROM artifact_leases WHERE id=?1",
            [id],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
        )
        .optional()
        .map_err(failed)?;
    let Some((owner, sha256, length_i64)) = existing else {
        return Ok(ProjectLeaseDelete::NotFound);
    };
    if owner != actor {
        return Ok(ProjectLeaseDelete::Forbidden);
    }
    tx.execute("DELETE FROM artifact_leases WHERE id=?1", [id])
        .map_err(failed)?;
    let length = u64::try_from(length_i64).unwrap_or(0);
    let (released_actors, candidate_objects, owned_uses) = release_unleased_in_tx(
        &tx,
        &[(owner, sha256.clone(), length)],
        now_ms,
        live_runs,
        terminal_runs_by_actor,
    )?;
    tx.commit().map_err(failed)?;
    Ok(ProjectLeaseDelete::Deleted {
        sha256,
        released_actors,
        candidate_objects,
        owned_uses,
    })
}
