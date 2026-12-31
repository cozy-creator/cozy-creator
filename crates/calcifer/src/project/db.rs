//! `project.db` (cl-803, `docs/PROJECT-DB.md`): one SQLite file in a project's folder, WAL, written by this Calcifer alone. The Automerge
//! document is canonical; `commit` saves its changes and, in the same transaction, the rows its boxes, head, canvas, heads and
//! alternatives project to, the document they stand at and their digest (`rows_kept`). `load` reads those rows, so a read never decodes the
//! document (cl-885: 600 ms of a 5,000-box project's every open); it's decoded only to write, to merge, for history (`document`), or when
//! the rows don't stand at it. `integrity` holds the rows to the document.
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    fs::OpenOptions,
    path::Path,
    sync::Arc,
};

use api::{calcifer::project::VaultRenamed, error::{Error, Kind}};
use project_mount::Zeroizing;
use rusqlite::{Connection, OptionalExtension, ToSql, Transaction, params, types::Value as Sql};
use sha2::{Digest as _, Sha256};

use crate::packages_store::PackagesStore;
use super::{
    crdt,
    folder::{Asset, Ask, File, Lock, Measured, RunFile, TOMBSTONE, Unread, Version, WalkFile},
    format,
    graph::name_key,
    unknown,
    written::{Boxed, Written},
};

#[cfg(test)]
#[path = "db_tests.rs"]
mod tests;

pub(crate) const DB: &str = "project.db";
/// Its write-ahead log, where a commit lands first.
pub(crate) const WAL: &str = "project.db-wal";
/// This schema's `user_version`. A database at any other version or missing required v1 tables
/// is refused before any writable pragma.
pub(super) const VERSION: i64 = 1;
/// The highest number a Cozy before v0.1.0 gave its schema, before they began again at 1: the next one is 8.
const OLD: i64 = 7;
/// What the keys a project held wait for, once (cl-1075): the next open names it by a key no other folder's name proposes.
pub(super) const KEY_REVIEW: &str = "key_review";
/// The keys its runs were named by, `KEY-N` (cl-987), in the order it took them: the last is its key now. It travels with the folder.
const KEYS: &str = "CREATE TABLE IF NOT EXISTS project_keys (key TEXT PRIMARY KEY, ord INTEGER NOT NULL) STRICT;";
/// Node-scoped MiniMax-H3 Director Chat turns keyed by immutable `Boxed.id` (`cl-1846`).
pub(super) const DIRECTOR_TURNS_SCHEMA: &str = "
    CREATE TABLE IF NOT EXISTS director_turns (
        box_id TEXT NOT NULL,
        turn_id TEXT NOT NULL,
        ord INTEGER NOT NULL,
        after_id TEXT,
        record TEXT NOT NULL,
        PRIMARY KEY (box_id, turn_id)
    ) STRICT, WITHOUT ROWID;
    CREATE INDEX IF NOT EXISTS director_turns_box_ord ON director_turns(box_id, ord);";
/// Per-video-node persisted Autonomous Director Loop state & USD/render budget (`cl-1848`).
pub(super) const DIRECTOR_LOOP_SCHEMA: &str = "
    CREATE TABLE IF NOT EXISTS director_loop (
        box_id TEXT PRIMARY KEY,
        record TEXT NOT NULL
    ) STRICT, WITHOUT ROWID;";
const SCHEMA: &str = "
    CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL) STRICT;
    CREATE TABLE head (key TEXT PRIMARY KEY, ord INTEGER NOT NULL, value TEXT NOT NULL) STRICT;
    CREATE TABLE boxes (key TEXT PRIMARY KEY, name TEXT NOT NULL, ord INTEGER NOT NULL, id TEXT NOT NULL DEFAULT '') STRICT;
    CREATE TABLE fields (
        box TEXT NOT NULL,
        ord INTEGER NOT NULL,
        field TEXT NOT NULL,
        value TEXT NOT NULL,
        PRIMARY KEY (box, field)
    ) STRICT, WITHOUT ROWID;
    CREATE TABLE canvas (key TEXT PRIMARY KEY, name TEXT NOT NULL, x REAL NOT NULL, y REAL NOT NULL, w REAL, seq INTEGER NOT NULL, by TEXT NOT NULL, collapsed INTEGER NOT NULL DEFAULT 0) STRICT;
    CREATE TABLE lock_assets (key TEXT PRIMARY KEY, record TEXT NOT NULL) STRICT;
    CREATE TABLE versions (
        key TEXT NOT NULL,
        number INTEGER NOT NULL,
        discarded INTEGER NOT NULL,
        record TEXT NOT NULL,
        PRIMARY KEY (key, number)
    ) STRICT, WITHOUT ROWID;
    CREATE TABLE lock_files (sha256 TEXT PRIMARY KEY, record TEXT NOT NULL) STRICT;
    CREATE TABLE lock_runs (ord INTEGER PRIMARY KEY, record TEXT NOT NULL) STRICT;
    CREATE TABLE facts (kind TEXT NOT NULL, name TEXT NOT NULL, value TEXT NOT NULL, PRIMARY KEY (kind, name)) STRICT, WITHOUT ROWID;
    CREATE TABLE walk (id INTEGER PRIMARY KEY CHECK (id = 1), record TEXT NOT NULL) STRICT;
    CREATE TABLE asked (digest TEXT PRIMARY KEY, text TEXT NOT NULL) STRICT;
    CREATE TABLE measured (sha256 TEXT PRIMARY KEY, record TEXT NOT NULL) STRICT;
    CREATE TABLE request_keys (key TEXT PRIMARY KEY, digest TEXT NOT NULL, status INTEGER, content_type TEXT, body BLOB, at_ms INTEGER NOT NULL) STRICT;";
const CRDT_SCHEMA: &str = "
    CREATE TABLE crdt_document (
        id INTEGER PRIMARY KEY CHECK (id = 1),
        format INTEGER NOT NULL,
        snapshot BLOB NOT NULL,
        heads TEXT NOT NULL
    ) STRICT;";
/// What each edit added to the document since it was last written whole (cl-1600): its stream is the snapshot and then these, in order.
/// `heads` is where the document stands after the row, `length` how much all rows up to it hold.
const TAIL: &str = "CREATE TABLE crdt_tail (n INTEGER PRIMARY KEY, bytes BLOB NOT NULL, heads TEXT NOT NULL, length INTEGER NOT NULL) STRICT;";
/// How the document is stored (`crdt_document.format`): all in its snapshot, as Cozy did it before cl-1600, or with `crdt_tail`. The first
/// edit takes a project from the one to the other, and a Cozy from before then says that it needs an update.
const WHOLE: i64 = 1;
pub(super) const TAILED: i64 = 2;
/// A stream this much longer than its snapshot is written whole at the first edit after it was read: 1 MB. (A test's debug build takes minutes to write that.)
const FOLD: i64 = if cfg!(test) { 1 << 16 } else { 1 << 20 };

/// How long a request's answer is kept for its retries.
const KEY_KEPT_MS: i64 = 24 * 60 * 60 * 1000;

/// A box's row on the canvas, and the transaction and client that last wrote it.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub(crate) struct CardRow {
    pub name: String,
    pub card: api::calcifer::project::Card,
    pub seq: u64,
    pub by: String,
}

/// Everything `project.db` holds but its history, keys and asked texts: what `Folder` keeps in memory. Each part is shared, so a
/// transaction copies only what it writes.
#[derive(Clone, Debug, Default)]
pub(crate) struct Stored {
    /// The canonical document, once something decoded it: a write, a merge or history. A read takes the rows (`load`).
    pub(super) crdt: Option<Arc<crdt::Document>>,
    /// The document's heads the rest stands at, kept on its row: what words typed on it were typed on.
    pub heads: Arc<Vec<String>>,
    /// The concurrent alternatives the document keeps, as its last commit found them.
    pub conflicts: Arc<Vec<String>>,
    /// Whether project.db's rows are what this holds, their digest checked as they were read or kept as they were written: a write then
    /// writes only what it changed of them.
    pub(super) rows_held: bool,
    /// Those rows are another build's, which reads the same (`ROWS_FORM`): what's written into the document never begins from them (`Folder::act`).
    pub(super) borrowed: bool,
    /// The ids of the rows that were told apart as they were read (`crdt::second_rows`): the document has them otherwise, until the next write.
    pub(super) mended: Vec<String>,
    pub seq: u64,
    pub written: Arc<Written>,
    /// By name key.
    pub canvas: Arc<BTreeMap<String, CardRow>>,
    /// Its files, assets, runs and facts: what the walk owes is in `walk`.
    pub lock: Arc<Lock>,
    pub walk: Arc<WalkFile>,
    pub measured: Arc<BTreeMap<String, Measured>>,
}

/// One history entry as its row holds it, each part JSON.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub(crate) struct OpRow {
    /// Stable history identity; `id` is only this replica's display number.
    #[serde(default)]
    pub uid: String,
    pub id: u64,
    pub at_ms: i64,
    pub by: String,
    pub words: String,
    pub edits: String,
    pub changes: String,
    pub undone: Option<String>,
    /// Explicit history scope (`"canvas"` or `"node:<box_id>"`); empty in legacy rows/snapshots.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub scope: String,
}

/// One node-scoped Director Chat turn stored in `director_turns` and mirrored in `ROOT["director_chat"]` (`cl-1846`).
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(crate) struct DirectorTurnRow {
    pub box_id: String,
    pub turn_id: String,
    pub ord: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub after_id: Option<String>,
    pub record: String,
}

/// What a transaction writes beside the rows it changed.
#[derive(Default)]
pub(crate) struct Extra {
    pub asked: Vec<(String, Option<String>)>,
    /// Every asked text gone.
    pub asked_cleared: bool,
    /// History rows written whole, or by id gone.
    pub ops: Vec<OpRow>,
    pub ops_gone: Vec<(String, u64)>,
    /// Node-scoped director chat turn rows upserted, cleared per `box_id`, or deleted by `(box_id, turn_id)`.
    pub director_turns: Vec<DirectorTurnRow>,
    pub director_turns_gone: Vec<String>,
    pub director_turn_ids_gone: Vec<(String, String)>,
    /// A request's key, with the digest of its ask: done, its answer kept after.
    pub key: Option<(String, String)>,
    /// A request's answer, said in its act, under its key (cl-885).
    pub answer: Option<(String, Said)>,
    /// `meta` rows set, or with none gone.
    pub meta: Vec<(String, Option<String>)>,
    /// Texts that what's written takes the place of.
    pub beside: Vec<crdt::Lost>,
    /// Whose tools mark which fields are prose (`crdt::Prose`).
    pub packages: Option<Arc<PackagesStore>>,
}

/// A request's answer as its act says it: its status, and its JSON made at the revision and heads the act's commit leaves it at.
pub(crate) struct Said {
    pub status: u16,
    pub body: Box<dyn Fn(u64, &[String]) -> Vec<u8> + Send>,
}

/// A kept request key: its ask's digest and, once kept, its answer.
pub(crate) struct Keyed {
    pub digest: String,
    pub answer: Option<(u16, String, Vec<u8>)>,
}

fn err(at: &Path, e: impl std::fmt::Display) -> Error {
    Error::new(Kind::Unavailable, "project_db", format!("Cozy couldn't use {}: {e}.", at.display()))
}

/// A SQLite error at `at`. Its write lock held past the busy timeout is another program's open transaction: `file_held`, which the page says
/// and waits out, and a landing is owed.
pub(super) fn sql(at: &Path, e: rusqlite::Error) -> Error {
    match e.sqlite_error_code() {
        Some(rusqlite::ErrorCode::DiskFull) => Error::new(Kind::Unavailable, super::folder::DISK_FAILED, "This project's disk is full, so Cozy couldn't save it.")
            .cause(e.to_string()).remedy("Make room on the disk."),
        Some(rusqlite::ErrorCode::SystemIoFailure | rusqlite::ErrorCode::ReadOnly) => Error::new(Kind::Unavailable, super::folder::DISK_FAILED, err(at, e).into_message())
            .remedy("Make room on its disk, or copy the project's folder to another one and open it there."),
        Some(rusqlite::ErrorCode::DatabaseBusy | rusqlite::ErrorCode::DatabaseLocked) => held(at),
        Some(rusqlite::ErrorCode::DatabaseCorrupt) => err(at, format_args!("it's damaged, or its disk can't read it, which Cozy can't put right ({e}). Nothing was changed")),
        _ => err(at, e),
    }
}

/// Whether the disk refused what `e` failed at, not another program or the database itself: it's full, over a quota (an I/O error to
/// SQLite), read-only or broken, or has no room for the log beside a database.
pub(crate) fn by_disk(e: &rusqlite::Error) -> bool {
    use rusqlite::ErrorCode::{CannotOpen, DiskFull, ReadOnly, SystemIoFailure};
    matches!(e.sqlite_error_code(), Some(DiskFull | SystemIoFailure | ReadOnly | CannotOpen))
}

pub(super) const SHUT: &str = "project_shut";

/// The log of a project's saves can't be read, nor put right without a guess (`platform::durable::torn`).
fn shut(why: &rusqlite::Error) -> Error {
    Error::new(Kind::Unavailable, SHUT, "This project can't be opened: its last saves can't be read.")
        .cause(why.to_string())
        .remedy("This computer's disk refused a save, or the power went in the middle of one. Cozy deleted nothing. Copy the project's folder to another disk now and keep that copy, and delete nothing in either of them.")
}

/// `at` held by another program: its write lock past the busy timeout.
pub(crate) fn held(at: &Path) -> Error {
    let name = at.file_name().map_or_else(|| at.display().to_string(), |name| name.to_string_lossy().into_owned());
    Error::new(Kind::Unavailable, "file_held", format!("{name} is open in another program.")).remedy("Close it, then save again.")
}

fn json<T: serde::Serialize>(value: &T) -> String {
    serde_json::to_string(value).expect("a project row serializes")
}

/// How long a write waits on another program's write lock before it's `file_held`.
const WAIT: std::time::Duration = std::time::Duration::from_secs(10);

/// A connection to `path` that waits `WAIT` on another's lock, as every one to a project.db does (cl-885: rusqlite's own 5 s wait
/// refused a run while the project's last connection checkpointed its WAL as it closed).
pub(crate) fn connect(path: &Path, read_only: bool) -> Result<Connection, Error> {
    let flags = match read_only {
        true => rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY | rusqlite::OpenFlags::SQLITE_OPEN_NO_MUTEX,
        false => rusqlite::OpenFlags::default() & !rusqlite::OpenFlags::SQLITE_OPEN_CREATE,
    };
    // A power loss as a project's first open gives it its WAL leaves a rollback journal. SQLite lets no read-only connection put the
    // database back from it, and every open begins with one (cl-1532).
    if read_only && path.with_extension("db-journal").exists() {
        connect(path, false)?.query_row("SELECT COUNT(*) FROM sqlite_schema", [], |_| Ok(())).map_err(|error| sql(path, error))?;
    }
    let agrees = |left: &Connection, pages: &[u32]| stands(left, pages, path).unwrap_or(false);
    platform::durable::sealed::open_if(path, flags, WAIT, Some(&agrees)).map_err(|error| match error.sqlite_error_code() {
        Some(rusqlite::ErrorCode::SystemIoFailure) => shut(&error),
        _ => sql(path, error),
    })
}

/// A connection that only reads a project.db already opened (and so migrated) here: a run journal's (`Folder::journal_read`), with
/// nothing checked or created, so a read that needs one more pays a file open, not an open's checks (cl-1010). It reads as any reader
/// does (`query_only`): one opened read-only would rebuild the WAL's index from the WAL itself, a slower read each time.
pub(crate) fn reader(path: &Path) -> Result<Connection, Error> {
    current_reader(path, false)
}

fn current_reader(path: &Path, read_only: bool) -> Result<Connection, Error> {
    let conn = connect(path, read_only)?;
    // Only a current one: a project.db not yet migrated is opened as the project's reader opens it, which migrates it.
    require_current(&conn, path)?;
    conn.pragma_update(None, "query_only", "ON").map_err(|error| sql(path, error))?;
    crate::store::register_owner(&conn, path.parent().map(Path::to_owned)).map_err(|error| sql(path, error))?;
    Ok(conn)
}

/// Inspect a closed project without migration, registration or journal admission.
/// Its native identity and document are read in the same transaction.
pub(super) fn inspect(path: &Path) -> Result<(String, Stored), Error> {
    let conn = current_reader(path, true)?;
    let tx = conn.unchecked_transaction().map_err(|e| sql(path, e))?;
    let (id, _) = identity(&tx).ok_or_else(|| Error::new(Kind::Validation, "project_identity", "This project has no native identity."))?;
    Ok((id, load(&tx, path)?))
}

/// Temporarily sets `busy_timeout(Duration::ZERO)` on `conn` and unconditionally restores what it was
/// on drop (even if the guarded work panics or returns early).
pub(crate) struct BusyTimeoutGuard<'a> {
    conn: &'a Connection,
    restore: Option<std::time::Duration>,
}

impl<'a> BusyTimeoutGuard<'a> {
    pub(crate) fn zero(conn: &'a Connection) -> rusqlite::Result<Self> {
        let was = conn.pragma_query_value(None, "busy_timeout", |row| row.get::<_, u32>(0))?;
        conn.busy_timeout(std::time::Duration::ZERO)?;
        Ok(Self { conn, restore: Some(std::time::Duration::from_millis(was.into())) })
    }

    fn restore(mut self) -> rusqlite::Result<()> {
        if let Some(wait) = self.restore.take() {
            self.conn.busy_timeout(wait)?;
        }
        Ok(())
    }
}

impl Drop for BusyTimeoutGuard<'_> {
    fn drop(&mut self) {
        if let Some(wait) = self.restore.take() {
            let _ = self.conn.busy_timeout(wait);
        }
    }
}

/// Whether another program holds the write lock this moment, asked with no wait: `conn` takes it, and lets it go at once.
pub(crate) fn locked_elsewhere(conn: &Connection) -> bool {
    let busy = |e: rusqlite::Error| matches!(e.sqlite_error_code(), Some(rusqlite::ErrorCode::DatabaseBusy | rusqlite::ErrorCode::DatabaseLocked));
    let Ok(_guard) = BusyTimeoutGuard::zero(conn) else {
        return false;
    };
    conn.execute_batch("BEGIN IMMEDIATE; ROLLBACK").is_err_and(busy)
}

/// Open an existing current-format project. Read-only validation precedes every writable pragma.
pub(crate) fn open(path: &Path) -> Result<Connection, Error> {
    let checked = connect(path, true)?;
    require_current(&checked, path)?;
    drop(checked);
    let mut conn = connect(path, false)?;
    require_current(&conn, path)?;
    configure(&mut conn, path, "FULL")?;
    Ok(conn)
}

fn has_table(conn: &Connection, name: &str) -> rusqlite::Result<bool> {
    conn.query_row("SELECT EXISTS(SELECT 1 FROM sqlite_schema WHERE type = 'table' AND name = ?1)", [name], |row| row.get(0))
}

fn has_column(conn: &Connection, table: &str, column: &str) -> rusqlite::Result<bool> {
    let sql = format!("SELECT EXISTS(SELECT 1 FROM pragma_table_info('{table}') WHERE name = ?1)");
    conn.query_row(&sql, [column], |row| row.get(0))
}

/// The identity a read takes, beside the document's.
fn identity_rows(conn: &Connection, id: &str, name: &str) -> rusqlite::Result<()> {
    for (key, value) in [("id", id), ("name", name)] {
        conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?1, ?2)", [key, value])?;
    }
    Ok(())
}

/// A project's files, versions, runs and what its tools make, from its rows: they're no part of its Automerge document.
fn read_lock(conn: &Connection, at: &Path) -> Result<Lock, Error> {
    let e = |error| sql(at, error);
    // What of a record this Cozy can't read is left out, and stays stored as it is.
    let unread = |what: &str| crate::private_io::warn_of(at.parent().unwrap_or(at), "a part of the project can't be read by this version of Cozy, and is kept as it is", || what.to_owned());
    let mut lock = Lock::default();
    let mut rows = conn.prepare("SELECT key, record FROM lock_assets").map_err(e)?;
    for row in rows.query_map([], |row| Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))).map_err(e)? {
        let (key, record) = row.map_err(e)?;
        match unknown::read(&record) {
            Some(held) => drop(lock.assets.insert(key, held)),
            None => unread("a box's record"),
        }
    }
    let mut rows = conn.prepare("SELECT key, discarded, record, number FROM versions ORDER BY key, number").map_err(e)?;
    for row in rows.query_map([], |row| Ok((row.get::<_, String>(0)?, row.get::<_, bool>(1)?, row.get::<_, String>(2)?, row.get::<_, u32>(3)?))).map_err(e)? {
        let (key, discarded, record, number) = row.map_err(e)?;
        let Some(held) = lock.assets.get_mut(&key) else { continue };
        // A version is what it was made as, or nothing: half of one could pass for a finished take.
        let Ok(version) = serde_json::from_str::<Version>(&record) else {
            unread("a version");
            held.unread.push(Unread::of(id_of(&record), number, discarded, record));
            continue;
        };
        match discarded {
            true => held.discarded.push(version),
            false if version.is_beside() => held.films.push(version),
            false => held.versions.push(version),
        }
    }
    let mut rows = conn.prepare("SELECT sha256, record FROM lock_files").map_err(e)?;
    for row in rows.query_map([], |row| Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))).map_err(e)? {
        let (sha256, record) = row.map_err(e)?;
        let Some(mut file) = unknown::read::<File>(&record).filter(|_| super::folder::valid_sha256(&sha256)) else {
            unread("a file's record");
            continue;
        };
        // A path is made of it.
        if !super::folder::valid_ext(&file.ext) {
            unread("a file's extension");
            file.ext.clear();
        }
        lock.files.insert(sha256, File { row: true, ..file });
    }
    let mut rows = conn.prepare("SELECT record FROM lock_runs ORDER BY ord").map_err(e)?;
    for row in rows.query_map([], |row| row.get::<_, String>(0)).map_err(e)? {
        match serde_json::from_str(&row.map_err(e)?) {
            Ok(row) => lock.runs.push(row),
            Err(_) => unread("a run's file"),
        }
    }
    let mut rows = conn.prepare("SELECT kind, name, value FROM facts").map_err(e)?;
    for row in rows.query_map([], |row| Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?, row.get::<_, String>(2)?))).map_err(e)? {
        match row.map_err(e)? {
            (kind, name, value) if kind == "reserved" => lock.reserved.extend(unknown::read(&value).map(|tags| (name, tags))),
            (kind, name, value) if kind == "workflows" => lock.workflows.extend(unknown::read(&value).map(|flows: api::workflow::Workflows| (name, flows.sound()))),
            (kind, name, value) if kind == "makes" => drop(lock.makes.insert(name, value)),
            (kind, name, value) if kind == "release" => drop(lock.releases.insert(name, value)),
            _ => {}
        }
    }
    Ok(lock)
}

/// A project that a newer Cozy wrote in a way this one can't read: it's left as it is, never opened in an older state.
fn newer(path: &Path) -> Error {
    Error::new(Kind::Validation, "project_db_version", format!("{} was last changed by a newer Cozy, which keeps projects in a way this one can't read. Nothing in it is changed.", path.display()))
        .remedy("Update Cozy, then open the project again.")
        .next("cozy update")
}

fn require_current(conn: &Connection, path: &Path) -> Result<(), Error> {
    let version: i64 = conn.pragma_query_value(None, "user_version", |row| row.get(0)).map_err(|error| sql(path, error))?;
    if version > OLD {
        return Err(newer(path));
    }
    if version != VERSION {
        return Err(Error::new(Kind::Validation, "project_db_version", format!("{} uses schema {version}, and Cozy only opens schema {VERSION}.", path.display()))
            .remedy("Keep this database safe, and make a new project in a separate empty folder."));
    }
    // Its format first: a newer Cozy may have other tables.
    let format: Option<i64> = match has_table(conn, "crdt_document").and_then(|has| Ok(has && has_column(conn, "crdt_document", "format")?)).map_err(|error| sql(path, error))? {
        true => conn.query_row("SELECT format FROM crdt_document WHERE id = 1", [], |row| row.get(0)).optional().map_err(|error| sql(path, error))?,
        false => None,
    };
    if format.is_some_and(|format| format > TAILED) {
        return Err(newer(path));
    }
    let required_tables = ["meta", "boxes", "fields", "canvas", "lock_runs", "runs", "project_keys", "crdt_document"];
    let mut valid_schema = true;
    for table in required_tables {
        if !has_table(conn, table).map_err(|error| sql(path, error))? {
            valid_schema = false;
            break;
        }
    }
    if valid_schema {
        valid_schema = has_column(conn, "boxes", "id").map_err(|error| sql(path, error))?
            && has_column(conn, "canvas", "collapsed").map_err(|error| sql(path, error))?
            && has_column(conn, "crdt_document", "format").map_err(|error| sql(path, error))?;
    }
    if !valid_schema {
        return Err(Error::new(Kind::Validation, "project_db_version", format!("{} is missing required schema {VERSION} tables or columns.", path.display()))
            .remedy("Keep this database safe, and make a new project in a separate empty folder."));
    }
    match format {
        Some(WHOLE | TAILED) => Ok(()),
        Some(format) => Err(Error::new(
            Kind::Validation,
            "project_db_version",
            format!("{} uses format {format}, and Cozy only opens formats {WHOLE} and {TAILED}.", path.display()),
        )),
        None => Err(Error::new(
            Kind::Validation,
            "project_db_version",
            format!("{} is missing its canonical schema {VERSION} document row.", path.display()),
        )
        .remedy("Keep this database safe, and make a new project in a separate empty folder.")),
    }
}

/// `synchronous`: SQLite's word for what it flushes, `FULL` for every database somebody may open.
fn configure(conn: &mut Connection, path: &Path, synchronous: &str) -> Result<(), Error> {
    let e = |error| sql(path, error);
    conn.pragma_update(None, "synchronous", synchronous).map_err(e)?;
    conn.pragma_update(None, "journal_mode", "WAL").map_err(e)?;
    conn.execute_batch(super::journal::UNSEEN_SCHEMA).map_err(e)?;
    conn.execute_batch(super::journal::PLACEMENTS).map_err(e)?;
    conn.execute_batch(super::journal::RETRIES).map_err(e)?;
    conn.execute_batch(super::journal::CAME_FROM).map_err(e)?;
    conn.execute_batch(super::journal::WORDS).map_err(e)?;
    conn.execute_batch(super::journal::ROUTES).map_err(e)?;
    conn.execute_batch(super::journal::RESPONSES).map_err(e)?;
    conn.execute_batch(super::journal::ELSEWHERE).map_err(e)?;
    conn.execute_batch(DIRECTOR_TURNS_SCHEMA).map_err(e)?;
    conn.execute_batch(DIRECTOR_LOOP_SCHEMA).map_err(e)?;
    conn.pragma_update(None, "foreign_keys", "ON").map_err(e)?;
    // What's deleted is overwritten, not left in a free page.
    conn.pragma_update(None, "secure_delete", "ON").map_err(e)?;
    crate::store::register_owner(conn, path.parent().map(Path::to_owned)).map_err(e)?;
    // Checkpoints run beside writes, never in a commit.
    conn.pragma_update(None, "wal_autocheckpoint", 0).map_err(e)
}

/// Its identity, as its rows keep it beside its document.
pub(crate) fn identity(conn: &Connection) -> Option<(String, String)> {
    require_current(conn, Path::new(DB)).ok()?;
    // Never a project with no native document: its cached meta only stands while rows_at matches crdt_document.
    if rows_kept(conn, Path::new(DB)).ok().flatten().is_some()
        && let Some(kept) = meta(conn, "id").zip(meta(conn, "name"))
    {
        return Some(kept);
    }
    let Stream { bytes, heads, .. } = stream(conn, Path::new(DB)).ok()?;
    crdt::identity_bytes(&bytes, &heads)
}

/// The project's id, and its public code if it holds one. None while either can't be read.
pub(crate) fn address(conn: &Connection) -> Option<(String, Option<String>)> {
    let (id, _) = identity(conn)?;
    Some((id, conn.query_row("SELECT value FROM meta WHERE key = 'code'", [], |row| row.get(0)).optional().ok()?))
}

const STORE_SECRET: &str = "store_secret";

/// The secret of the project `id` for what it has on rentals (`hosted`). It's kept with the id, which a copy has another of, and loses it as
/// it gets that one (`set_identity`). One that can't be read, or is another project's, is an error and never passes for none: what the
/// project has there opens with nothing else.
pub(crate) fn store_secret(conn: &Connection, id: &str) -> crate::store::Result<Option<Zeroizing<[u8; 32]>>> {
    let Some(kept) = try_meta(conn, STORE_SECRET)?.map(Zeroizing::new) else { return Ok(None) };
    let Some(spelled) = kept.strip_prefix(id).and_then(|rest| rest.strip_prefix(' ')) else {
        return Err(crate::store::StoreError::ProjectKey("the secret that opens its files there is another project's".into()));
    };
    let raw = Zeroizing::new(hex::decode(spelled).unwrap_or_default());
    raw.as_slice().try_into().map(|secret| Some(Zeroizing::new(secret))).map_err(|_| crate::store::StoreError::ProjectKey("the secret that opens its files there can't be read".into()))
}

/// [`store_secret`], made if there's none. In a write of its own, so of two that make it at once one does.
pub(crate) fn make_store_secret(tx: &rusqlite::Transaction<'_>, id: &str) -> crate::store::Result<Zeroizing<[u8; 32]>> {
    if let Some(kept) = store_secret(tx, id)? { return Ok(kept); }
    let mut made = Zeroizing::new([0u8; 32]);
    getrandom::fill(&mut *made).map_err(|error| crate::store::StoreError::ProjectKey(format!("the secret that opens its files there can't be made ({error})")))?;
    let kept = Zeroizing::new(format!("{id} {}", *Zeroizing::new(hex::encode(&*made))));
    tx.execute("INSERT INTO meta (key, value) VALUES (?1, ?2)", [STORE_SECRET, kept.as_str()])?;
    Ok(made)
}

/// Keeps the project's identity and optional public code in one transaction. One that gets another id is a copy: its original's secret goes.
pub(crate) fn set_identity(conn: &mut Connection, at: &Path, id: &str, name: &str, code: Option<&str>) -> Result<(), Error> {
    let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate).map_err(|e| sql(at, e))?;
    if try_meta(&tx, "id").map_err(|e| sql(at, e))?.is_some_and(|was| was != id) {
        tx.execute("DELETE FROM meta WHERE key = ?1", [STORE_SECRET]).map_err(|e| sql(at, e))?;
    }
    identity_rows(&tx, id, name).map_err(|e| sql(at, e))?;
    if let Some(code) = code {
        tx.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('code', ?1)", [code]).map_err(|e| sql(at, e))?;
    }
    let kept = rows_kept(&tx, at)?;
    let mut doc = read_document(&tx, at)?;
    let old_heads = doc.doc.get_heads();
    doc.set_identity(id, name)?;
    save_document(&tx, at, &mut doc, Some(&old_heads))?;
    // Its identity is no row of a box: rows that stood at the document stand at it still.
    if let Some(kept) = kept {
        keep_rows_at(&tx, at, kept)?;
    }
    tx.commit().map_err(|e| sql(at, e))
}

/// `meta`'s `key`, if it has one.
pub(crate) fn meta(conn: &Connection, key: &str) -> Option<String> {
    try_meta(conn, key).ok().flatten()
}

/// [`meta`], for what mustn't pass for absent when it can't be read.
pub(crate) fn try_meta(conn: &Connection, key: &str) -> rusqlite::Result<Option<String>> {
    conn.query_row("SELECT value FROM meta WHERE key = ?1", [key], |r| r.get::<_, String>(0)).optional()
}

/// Keeps `value` as `meta`'s `key`, in a transaction of its own: no part of the project changes, and `seq` doesn't move.
pub(crate) fn set_meta(conn: &Connection, at: &Path, key: &str, value: Option<&str>) -> Result<(), Error> {
    let done = match value {
        Some(value) => conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?1, ?2)", [key, value]),
        None => conn.execute("DELETE FROM meta WHERE key = ?1", [key]),
    };
    done.map(drop).map_err(|e| sql(at, e))
}

/// The keys its runs were named by (cl-987), in the order it took them: its key now is the last. None before schema 6.
pub(crate) fn keys(conn: &Connection) -> Vec<String> {
    let Ok(mut rows) = conn.prepare("SELECT key FROM project_keys ORDER BY ord") else { return vec![] };
    rows.query_map([], |row| row.get(0)).map(|rows| rows.flatten().collect()).unwrap_or_default()
}

/// Whether its keys wait to be looked at again as it opens (`KEY_REVIEW`).
pub(crate) fn key_review(conn: &Connection) -> bool {
    meta(conn, KEY_REVIEW).is_some()
}

/// Keeps `key` as its key now, after those it had; `fresh`, those go first (a copy's were its original's, a reviewed one's no one
/// names it by). Its review is done. `seq` doesn't move.
pub(crate) fn set_key(conn: &Connection, at: &Path, key: &str, fresh: bool) -> Result<(), Error> {
    let e = |error| sql(at, error);
    let tx = Transaction::new_unchecked(conn, rusqlite::TransactionBehavior::Immediate).map_err(e)?;
    if fresh {
        tx.execute("DELETE FROM project_keys", []).map_err(e)?;
    }
    tx.execute("DELETE FROM meta WHERE key = ?1", [KEY_REVIEW]).map_err(e)?;
    tx.execute("INSERT INTO project_keys (key, ord) VALUES (?1, (SELECT COALESCE(MAX(ord), 0) + 1 FROM project_keys))
        ON CONFLICT (key) DO UPDATE SET ord = excluded.ord", [key]).map_err(e)?;
    tx.commit().map_err(e)
}

/// `set_key` as a project opens: never waiting on another program's write lock, which may be holding it for minutes. False when one
/// holds it: the index keeps the key, and the next open writes it here (cl-987).
pub(crate) fn set_key_now(conn: &Connection, at: &Path, key: &str, fresh: bool) -> Result<bool, Error> {
    if locked_elsewhere(conn) { return Ok(false); }
    let guard = BusyTimeoutGuard::zero(conn).map_err(|e| sql(at, e))?;
    let done = set_key(conn, at, key, fresh);
    guard.restore().map_err(|e| sql(at, e))?;
    match done {
        Err(error) if error.code == "file_held" => Ok(false),
        done => done.map(|()| true),
    }
}

/// How many of its transactions changed it, read alone: for a project nothing holds open.
pub(crate) fn seq_at(path: &Path) -> Option<u64> {
    let conn = connect(path, true).ok()?;
    conn.query_row("SELECT value FROM meta WHERE key = 'seq'", [], |r| r.get::<_, String>(0)).optional().ok().flatten()?.parse().ok()
}

/// What another connection's commit changes: `Folder` reads again when this moves.
pub(crate) fn data_version(conn: &Connection) -> i64 {
    conn.pragma_query_value(None, "data_version", |r| r.get(0)).unwrap_or(0)
}

/// `rows` of the project at `at`, each take with a time: a rendered one gets it as the document first has it, which these missed. Their files say when.
fn made_at(at: &Path, mut rows: BTreeMap<String, Asset>) -> BTreeMap<String, Asset> {
    let files: Vec<_> = at.with_file_name(super::folder::FILES).read_dir().into_iter().flatten().flatten().collect();
    for take in rows.values_mut().flat_map(|held| held.versions.iter_mut().chain(&mut held.discarded).chain(&mut held.films)).filter(|take| take.created_at_ms.is_none()) {
        let Some(hex) = take.main().map(|sha256| super::folder::hex_of(sha256).to_owned()) else { continue };
        let file = files.iter().find(|file| file.file_name().to_string_lossy().starts_with(&hex));
        let landed = file.and_then(|file| file.metadata().ok()?.modified().ok()?.duration_since(std::time::UNIX_EPOCH).ok());
        take.created_at_ms = landed.map(|landed| landed.as_millis() as i64);
    }
    rows
}

/// `load` in one read transaction, all of it from `document` if that's as the document stands, and the `data_version` it's of.
pub(crate) fn read(conn: &Connection, at: &Path, document: Option<&Arc<crdt::Document>>) -> Result<(i64, Stored), Error> {
    let tx = conn.unchecked_transaction().map_err(|e| sql(at, e))?;
    let stored = load_from(&tx, at, document)?;
    Ok((data_version(&tx), stored))
}

/// Canonical project state plus machine-local bookkeeping: its rows, when they stand at its document as it is and are as its last commit
/// left them (`rows_kept`); else the document, decoded, as when another writer set a document in its place or changed a row, or it holds
/// what its rows can't (two boxes of one name).
pub(crate) fn load(conn: &Connection, at: &Path) -> Result<Stored, Error> {
    load_from(conn, at, None)
}

fn load_from(conn: &Connection, at: &Path, document: Option<&Arc<crdt::Document>>) -> Result<Stored, Error> {
    let stands = document_at(conn, at)?.0;
    let document = document.filter(|doc| doc.heads().into_iter().collect::<std::collections::BTreeSet<_>>() == stands);
    let (mut stored, from_doc) = match rows_kept(conn, at)?.filter(Kept::reads_alike) {
        _ if let Some(doc) = document => (from_document(doc.clone())?, true),
        Some(kept) => match read_rows(conn, at) {
            Ok((rows, read)) if read == kept.digest => (Stored { borrowed: !kept.is_ours(), ..rows }, false),
            Ok(_) => {
                tracing::warn!("a project: its rows aren't as its last commit left them; it's read from its document, and its next write writes them again");
                (from_document(read_document(conn, at)?)?, true)
            }
            Err(error) => {
                crate::private_io::warn_of(at.parent().unwrap_or(at), &format!("its cached rows couldn't be read ({}); rebuilding from its document", error.code), || error.message.clone());
                (from_document(read_document(conn, at)?)?, true)
            }
        },
        None => (from_document(read_document(conn, at)?)?, true),
    };
    let mut lock = read_lock(conn, at)?;
    let others = crdt::second_rows(&lock.assets, &stored.written);
    if !others.is_empty() {
        // Mended from the document alone, never from another build's rows.
        if stored.borrowed { return load_from(conn, at, Some(&Arc::new(read_document(conn, at)?))); }
        // Rows of a Cozy before cl-1873: what the box made since it came back is in them, and not in the document.
        let rows = made_at(at, crdt::part_rows(&mut lock.assets, others));
        let mut doc = match &stored.crdt {
            Some(doc) => (**doc).clone(),
            None => read_document(conn, at)?,
        };
        if doc.has_assets_namespace() {
            doc.mend_rows(&rows, &lock.files)?;
            lock.assets = doc.project_assets(&lock.assets)?;
        }
        (stored.mended, stored.rows_held) = (rows.into_values().map(|held| held.id).collect(), false);
    } else if from_doc
        && let Some(doc) = stored.crdt.as_deref()
        && doc.has_assets_namespace()
    {
        lock.assets = doc.project_assets(&lock.assets)?;
    }
    stored.lock = Arc::new(lock);
    stored.seq = meta(conn, "seq").and_then(|seq| seq.parse().ok()).unwrap_or(0);
    stored.walk = Arc::new(saved_walk(conn).map_err(|e| sql(at, e))?.unwrap_or_default());
    let mut measured = BTreeMap::new();
    let mut rows = conn.prepare("SELECT sha256, record FROM measured").map_err(|e| sql(at, e))?;
    for row in rows.query_map([], |row| Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))).map_err(|e| sql(at, e))? {
        let (hash, record) = row.map_err(|e| sql(at, e))?;
        match serde_json::from_str::<Measured>(&record) {
            Ok(entry) => {
                measured.insert(hash, entry);
            }
            Err(error) => {
                crate::private_io::warn_of(at.parent().unwrap_or(at), "skipping an undecodable cached measurement", || format!("{hash} ({error})"));
            }
        }
    }
    stored.measured = Arc::new(measured);
    Ok(stored)
}

/// `meta`'s key of what couldn't be read of a saved walk, and whose it was: apart from the walk, so no write of that replaces it, by
/// this build or one that doesn't know of it.
const WALK_UNREAD: &str = "walk_unread";

/// The walk as saved, with what of it can't be read. None: there's none.
fn saved_walk(conn: &Connection) -> rusqlite::Result<Option<WalkFile>> {
    let row = |of: &str| conn.query_row(of, [], |row| row.get::<_, String>(0)).optional();
    let record = row("SELECT record FROM walk WHERE id = 1")?;
    let Some(kept) = row(&format!("SELECT value FROM meta WHERE key = '{WALK_UNREAD}'"))? else { return Ok(record.map(WalkFile::read)) };
    let mut walk = record.map(WalkFile::read).unwrap_or_default();
    let (bound, was) = serde_json::from_str(&kept).unwrap_or_else(|_| (None, vec![kept.into()]));
    walk.bound = walk.bound.or(bound);
    walk.unread.splice(0..0, was);
    Ok(Some(walk))
}

fn save_walk(tx: &Transaction<'_>, walk: &WalkFile) -> rusqlite::Result<()> {
    match walk.unread.is_empty() {
        true => tx.execute("DELETE FROM meta WHERE key = ?1", [WALK_UNREAD])?,
        false => tx.execute("INSERT INTO meta (key, value) VALUES (?1, ?2) ON CONFLICT (key) DO UPDATE SET value = excluded.value WHERE value <> excluded.value",
            params![WALK_UNREAD, json(&(&walk.bound, &walk.unread))])?,
    };
    // What of it can't be read is in `WALK_UNREAD` alone.
    let was: Option<String> = tx.query_row("SELECT record FROM walk WHERE id = 1", [], |row| row.get(0)).optional()?.filter(|_| !walk.anew);
    let was = was.and_then(|was| WalkFile::pieces(&was));
    let over = |walk: &WalkFile| was.as_ref().map_or_else(|| serde_json::to_value(walk).expect("a project row serializes"), |(was, read)| unknown::merged(was, read, walk));
    let mut next = over(walk);
    if walk.is_empty() {
        // What only a newer Cozy knows is still to do, and whose it is stays with it.
        let Some((_, read)) = was.as_ref().filter(|_| serde_json::to_value(walk).is_ok_and(|bare| bare != next)) else { return tx.execute("DELETE FROM walk", []).map(drop) };
        next = over(&WalkFile { bound: read.bound.clone(), ..walk.clone() });
    }
    tx.execute("INSERT OR REPLACE INTO walk (id, record) VALUES (1, ?1)", [next.to_string()]).map(drop)
}

/// What a commit's rows say the document stood at as they were written (its heads, and the length of its stream), and their digest.
const ROWS_AT: &str = "rows_at";

/// What a build reads in a document, as a digest of what it reads in the one of `the_rows_form_is_what_a_document_reads_as`, which says what
/// this has to be once that changed: builds that read the same take each other's rows (cl-1915).
const ROWS_FORM: &str = "457933936ba9987a";

#[derive(serde::Serialize, serde::Deserialize)]
struct RowsAt {
    heads: std::collections::BTreeSet<String>,
    bytes: i64,
    rows: String,
    /// The Cozy that wrote them: its `ROWS_FORM` and commit. One with another form may read more in the document than that one put into its
    /// rows (cl-1692).
    #[serde(default)]
    by: String,
}

/// The rows' digest, and the Cozy that wrote them.
struct Kept {
    digest: Digest,
    by: String,
}

impl Kept {
    fn ours(digest: Digest) -> Self {
        Self { digest, by: format!("{ROWS_FORM} {}", api::commit()) }
    }

    fn reads_alike(&self) -> bool {
        self.by.split(' ').next() == Some(ROWS_FORM)
    }

    fn is_ours(&self) -> bool {
        self.by == Self::ours(self.digest).by
    }
}

/// The rows a read takes, as one value: each row's hash, XORed, so a commit moves it by the rows it takes out and puts in, and a read
/// checks it for the cost of a hash of what it reads. Rows changed past Calcifer don't match it.
#[derive(Clone, Copy, Default, PartialEq)]
struct Digest([u8; 32]);

impl Digest {
    fn flip(&mut self, table: &str, row: &[Sql]) {
        let mut hash = Sha256::new();
        hash.update(table.as_bytes());
        for value in row {
            match value {
                Sql::Null => hash.update([0u8]),
                Sql::Integer(n) => {
                    hash.update([1u8]);
                    hash.update(n.to_le_bytes());
                }
                Sql::Real(x) => {
                    hash.update([2u8]);
                    hash.update(x.to_bits().to_le_bytes());
                }
                Sql::Text(text) => {
                    hash.update([3u8]);
                    hash.update((text.len() as u64).to_le_bytes());
                    hash.update(text.as_bytes());
                }
                Sql::Blob(bytes) => {
                    hash.update([4u8]);
                    hash.update((bytes.len() as u64).to_le_bytes());
                    hash.update(bytes);
                }
            }
        }
        self.0.iter_mut().zip(hash.finalize()).for_each(|(at, by)| *at ^= by);
    }

    fn hex(&self) -> String {
        hex::encode(self.0)
    }
}

/// Each row in a read's order and a commit's alike.
const HEAD: &str = "head";
const BOXES: &str = "boxes";
const FIELDS: &str = "fields";
const CANVAS: &str = "canvas";
const CONFLICTS: &str = "conflicts";

/// Rows taken out by `statement` (a `DELETE … RETURNING` of every column), each flipped out of `digest` as it stood.
fn gone(tx: &Transaction, digest: &mut Digest, table: &str, statement: &str, key: &[&dyn ToSql]) -> rusqlite::Result<()> {
    let mut statement = tx.prepare(statement)?;
    let columns = statement.column_count();
    let mut rows = statement.query(key)?;
    while let Some(row) = rows.next()? {
        digest.flip(table, &(0..columns).map(|at| row.get::<_, Sql>(at)).collect::<rusqlite::Result<Vec<_>>>()?);
    }
    Ok(())
}

/// A row put in by `statement`, flipped into `digest`.
fn put(tx: &Transaction, digest: &mut Digest, table: &str, statement: &str, row: &[Sql]) -> rusqlite::Result<()> {
    tx.prepare(statement)?.execute(rusqlite::params_from_iter(row))?;
    digest.flip(table, row);
    Ok(())
}

/// `read` in one read transaction: the snapshot and its tail are of one state.
fn at_once<R>(conn: &Connection, at: &Path, read: impl FnOnce(&Connection) -> rusqlite::Result<R>) -> Result<R, Error> {
    match conn.is_autocommit() {
        true => conn.unchecked_transaction().and_then(|tx| read(&tx)),
        false => read(conn),
    }
    .map_err(|e| sql(at, e))
}

fn stored_as(conn: &Connection) -> rusqlite::Result<i64> {
    conn.query_row("SELECT format FROM crdt_document WHERE id = 1", [], |row| row.get(0))
}

/// The heads after the last row of its tail, and how much the tail holds. None: there's none.
fn tail(conn: &Connection) -> rusqlite::Result<Option<(String, i64)>> {
    match stored_as(conn)? {
        TAILED => conn.query_row("SELECT heads, length FROM crdt_tail ORDER BY n DESC LIMIT 1", [], |row| Ok((row.get(0)?, row.get(1)?))).optional(),
        _ => Ok(None),
    }
}

/// The document's heads as they're written, and its stream's length (SQLite reads a snapshot's from the row's header).
fn ends_at(conn: &Connection) -> rusqlite::Result<(String, i64)> {
    let (heads, whole): (String, i64) = conn.query_row("SELECT heads, length(snapshot) FROM crdt_document WHERE id = 1", [], |row| Ok((row.get(0)?, row.get(1)?)))?;
    Ok(tail(conn)?.map_or((heads, whole), |(heads, added)| (heads, whole + added)))
}

/// The document as it stands: its heads, and its stream's length.
fn document_at(conn: &Connection, at: &Path) -> Result<(std::collections::BTreeSet<String>, i64), Error> {
    let (heads, bytes) = at_once(conn, at, ends_at)?;
    let heads: Vec<String> = serde_json::from_str(&heads).map_err(|error| err(at, super::unparsed(&error)))?;
    Ok((heads.into_iter().collect(), bytes))
}

/// The digest its rows were written with, if they were written at the document as it stands: a document set in its place by another
/// writer, cut short or put back to an older one, isn't what they say.
fn rows_kept(conn: &Connection, at: &Path) -> Result<Option<Kept>, Error> {
    let (heads, bytes) = document_at(conn, at)?;
    let kept = meta(conn, ROWS_AT).and_then(|kept| serde_json::from_str::<RowsAt>(&kept).ok()).filter(|kept| kept.heads == heads && kept.bytes == bytes);
    Ok(kept.and_then(|kept| Some(Kept { digest: Digest(hex::decode(kept.rows).ok()?.try_into().ok()?), by: kept.by })))
}

/// The rows stand at the document as this transaction leaves it, as `kept`.
fn keep_rows_at(tx: &Transaction, at: &Path, kept: Kept) -> Result<(), Error> {
    let (heads, bytes) = document_at(tx, at)?;
    tx.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?1, ?2)", params![ROWS_AT, json(&RowsAt { heads, bytes, rows: kept.digest.hex(), by: kept.by })]).map(drop).map_err(|e| sql(at, e))
}

/// Its rows stand at the document as this transaction leaves it, when they can say all of it: rows hold one box a name, so a document
/// with two (a merge of two replicas') is read from itself. Whether they stand.
fn rows_written(tx: &Transaction, at: &Path, written: &Written, digest: Digest) -> Result<bool, Error> {
    let mut names = std::collections::HashSet::new();
    if written.boxes.iter().all(|held| names.insert(name_key(&held.name))) {
        keep_rows_at(tx, at, Kept::ours(digest))?;
        return Ok(true);
    }
    tx.execute("DELETE FROM meta WHERE key = ?1", [ROWS_AT]).map_err(|e| sql(at, e))?;
    Ok(false)
}

/// The project as its document says, decoded: what its rows say when they stand.
fn from_document(doc: impl Into<Arc<crdt::Document>>) -> Result<Stored, Error> {
    let doc = doc.into();
    let (heads, conflicts) = (doc.heads(), doc.conflicts());
    let mut stored = doc.into_stored()?;
    (stored.heads, stored.conflicts) = (Arc::new(heads), Arc::new(conflicts));
    Ok(stored)
}

/// Every row a read takes of what `stored` holds, written whole: the boxes with their ids, head, canvas and alternatives. Their digest.
fn all_rows(tx: &Transaction, at: &Path, stored: &Stored) -> Result<Digest, Error> {
    let e = |error| sql(at, error);
    let mut digest = Digest::default();
    tx.execute_batch("DELETE FROM head; DELETE FROM fields; DELETE FROM boxes; DELETE FROM canvas;").map_err(e)?;
    written_rows(tx, &Written::default(), &stored.written, &mut digest).map_err(e)?;
    for (key, row) in stored.canvas.iter() {
        put(tx, &mut digest, CANVAS, CANVAS_IN, &canvas_row(key, row)).map_err(e)?;
    }
    // Written whole: what the row said before was never in this digest.
    conflicts_row(tx, &mut digest, &stored.conflicts, false).map_err(e)?;
    Ok(digest)
}

const CANVAS_IN: &str = "INSERT INTO canvas (key, name, x, y, w, seq, by, collapsed) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)";

fn canvas_row(key: &str, row: &CardRow) -> [Sql; 8] {
    [
        Sql::Text(key.to_owned()),
        Sql::Text(row.name.clone()),
        Sql::Real(row.card.x),
        Sql::Real(row.card.y),
        row.card.w.map_or(Sql::Null, Sql::Real),
        Sql::Integer(row.seq as i64),
        Sql::Text(row.by.clone()),
        Sql::Integer(i64::from(row.card.collapsed)),
    ]
}

/// The alternatives' row, written over what it was, which `counted` says `digest` holds.
fn conflicts_row(tx: &Transaction, digest: &mut Digest, conflicts: &[String], counted: bool) -> rusqlite::Result<()> {
    if let Some(was) = meta(tx, CONFLICTS).filter(|_| counted) {
        digest.flip(CONFLICTS, &[Sql::Text(was)]);
    }
    let now = json(&conflicts);
    tx.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?1, ?2)", [CONFLICTS, now.as_str()])?;
    digest.flip(CONFLICTS, &[Sql::Text(now)]);
    Ok(())
}

/// The boxes, head, canvas, heads and alternatives the document projects to, from the rows each commit writes with it, and their digest.
fn read_rows(conn: &Connection, at: &Path) -> Result<(Stored, Digest), Error> {
    let e = |error| sql(at, error);
    let mut digest = Digest::default();
    let text = |value: &Sql| match value {
        Sql::Text(text) => Ok(text.clone()),
        other => Err(err(at, format!("a row has {other:?} where text belongs"))),
    };
    let mut read = |table: &str, query: &str| -> Result<Vec<Vec<Sql>>, Error> {
        let mut statement = conn.prepare(query).map_err(e)?;
        let columns = statement.column_count();
        let mut rows = statement.query([]).map_err(e)?;
        let mut found = Vec::new();
        while let Some(row) = rows.next().map_err(e)? {
            let values = (0..columns).map(|at| row.get::<_, Sql>(at)).collect::<rusqlite::Result<Vec<_>>>().map_err(e)?;
            digest.flip(table, &values);
            found.push(values);
        }
        Ok(found)
    };
    let value = |sql: &Sql| serde_json::from_str::<serde_json::Value>(&text(sql)?).map_err(|error| err(at, super::unparsed(&error)));
    let mut head = Vec::new();
    for row in read(HEAD, "SELECT key, ord, value FROM head ORDER BY ord")? {
        head.push((text(&row[0])?, value(&row[2])?));
    }
    let mut fields: HashMap<String, Vec<(String, serde_json::Value)>> = HashMap::new();
    for row in read(FIELDS, "SELECT box, ord, field, value FROM fields ORDER BY box, ord")? {
        let (name, held) = (text(&row[2])?, value(&row[3])?);
        let held = if name == "character" { super::character::listed(held) } else { held };
        fields.entry(text(&row[0])?).or_default().push((name, held));
    }
    let mut boxes = Vec::new();
    for row in read(BOXES, "SELECT key, name, ord, id FROM boxes ORDER BY ord")? {
        boxes.push(Boxed { id: text(&row[3])?, name: text(&row[1])?, fields: fields.remove(&text(&row[0])?).unwrap_or_default(), at: None });
    }
    let mut written = Written { head, boxes };
    // As the document reads them back: each mapping in key order.
    written.in_stored_order();
    let mut canvas = BTreeMap::new();
    let number = |value: &Sql| match value {
        Sql::Real(x) => Ok(*x),
        other => Err(err(at, format!("a canvas row has {other:?} where a number belongs"))),
    };
    for row in read(CANVAS, "SELECT key, name, x, y, w, seq, by, collapsed FROM canvas")? {
        let w = match &row[4] { Sql::Null => None, w => Some(number(w)?) };
        let seq = match row[5] { Sql::Integer(seq) => seq as u64, _ => 0 };
        let collapsed = matches!(row.get(7), Some(Sql::Integer(flag)) if *flag != 0);
        let card = api::calcifer::project::Card { x: number(&row[2])?, y: number(&row[3])?, w, collapsed };
        canvas.insert(text(&row[0])?, CardRow { name: text(&row[1])?, card, seq, by: text(&row[6])? });
    }
    let kept = meta(conn, CONFLICTS);
    if let Some(kept) = &kept {
        digest.flip(CONFLICTS, &[Sql::Text(kept.clone())]);
    }
    let conflicts: Vec<String> = kept.map(|text| serde_json::from_str(&text).map_err(|error| err(at, super::unparsed(&error)))).transpose()?.unwrap_or_default();
    // In the order the document gives them: a change hash orders as its hex.
    let heads: Vec<String> = document_at(conn, at)?.0.into_iter().collect();
    let stored = Stored { written: Arc::new(written), canvas: Arc::new(canvas), heads: Arc::new(heads), conflicts: Arc::new(conflicts), rows_held: true, ..Default::default() };
    Ok((stored, digest))
}

/// The canonical document of the project at `at`, decoded once its file is closed again: that takes seconds for a large one, and a lock waits for the file.
pub(super) fn document_in(at: &Path) -> Result<crdt::Document, Error> {
    let read = stream(&connect(at, true)?, at)?;
    decoded(read, at)
}

/// The canonical document, decoded: what a write, a merge or history needs, and what `integrity` holds the rows to.
pub(super) fn document(conn: &Connection, at: &Path) -> Result<crdt::Document, Error> {
    read_document(conn, at)
}

/// A version of a project, to tell which of two is the newer.
pub(super) struct ProjectVersion { document: crdt::Document, seq: u64 }

impl ProjectVersion {
    /// The one in `at`, read as a whole and left as it is.
    pub(super) fn of(at: &Path) -> Result<Self, Error> {
        let conn = connect(at, true)?;
        require_current(&conn, at)?;
        let whole: String = conn.query_row("PRAGMA quick_check(1)", [], |row| row.get(0)).map_err(|e| sql(at, e))?;
        if whole != "ok" { return Err(err(at, "the database is damaged")); }
        let seq = meta(&conn, "seq").and_then(|seq| seq.parse().ok()).unwrap_or(0);
        Ok(Self { document: document(&conn, at)?, seq })
    }

    /// Whether it has all changes `other` has and more or, with the same ones, was saved since: a file that arrives is no change.
    pub(super) fn newer(mut self, mut other: Self) -> bool {
        self.document.has_all_of(&other.document) && (!other.document.has_all_of(&self.document) || self.seq > other.seq)
    }
}

/// Where the rows a read takes differ from the document they were written with: none, always (each commit writes both). A difference
/// is a fault, said in full; nothing reads around it.
pub(crate) fn integrity(conn: &Connection, at: &Path) -> Result<Vec<String>, Error> {
    let tx = conn.unchecked_transaction().map_err(|e| sql(at, e))?;
    let digest = rows_kept(&tx, at)?;
    let (rows, read) = read_rows(&tx, at)?;
    let doc = read_document(&tx, at)?;
    let (heads, identity) = (doc.heads(), doc.identity());
    let projected_assets = doc
        .has_assets_namespace()
        .then(|| doc.project_assets(&BTreeMap::new()))
        .transpose()?;
    let mut projected = from_document(doc)?;
    Arc::make_mut(&mut projected.written).in_stored_order();
    let mut found = Vec::new();
    let kept = meta(&tx, "id").zip(meta(&tx, "name"));
    if kept != identity {
        found.push(format!("identity: rows {kept:?} | document {identity:?}"));
    }
    match digest {
        None => {
            let mut names = std::collections::HashSet::new();
            if projected.written.boxes.iter().all(|held| names.insert(name_key(&held.name))) {
                found.push(format!("rows written at {:?}, the document at {:?}", meta(&tx, ROWS_AT), document_at(&tx, at).map(|now| json(&now)).ok()));
                found.extend(rows_differ(&rows, &projected));
            }
            // A read takes the document: the rows aren't read.
            return Ok(found);
        }
        // A read takes the document: another Cozy's rows aren't read, and may hold other columns.
        Some(kept) if !kept.reads_alike() => return Ok(found),
        // A read takes the document, and the rows are said as they differ.
        Some(kept) if kept.digest != read => found.push(format!("rows changed past Calcifer: their digest is {}, their last commit's {}", read.hex(), kept.digest.hex())),
        Some(_) => {}
    }
    found.extend(rows_differ(&rows, &projected));
    if let Some(projected_assets) = projected_assets {
        let lock = read_lock(&tx, at)?;
        found.extend(crdt::canonical_assets_differ(&lock.assets, &projected_assets));
    }
    let set = |list: &[String]| list.iter().cloned().collect::<std::collections::BTreeSet<_>>();
    if set(&rows.heads) != set(&heads) {
        found.push(format!("heads: rows {:?} | document {:?}", rows.heads, heads));
    }
    Ok(found)
}

/// Whether the project.db `left` without a lost save is as a whole save left it, though it has these `pages` as the lost one wrote them too
/// (`torn::Agrees`). A part of a change to the tables that the rows' digest covers shows. Of a page of any other nothing would.
fn stands(left: &Connection, pages: &[u32], at: &Path) -> Result<bool, Error> {
    let e = |error| sql(at, error);
    let mut table = left.prepare("SELECT coalesce(tbl_name, dbstat.name) FROM dbstat LEFT JOIN sqlite_schema ON sqlite_schema.name = dbstat.name WHERE pageno = ?1").map_err(e)?;
    for page in pages {
        // One that is in no table holds nothing.
        let table: Option<String> = table.query_row([page], |row| row.get(0)).optional().map_err(e)?;
        if table.is_some_and(|table| ![HEAD, BOXES, FIELDS, CANVAS].contains(&table.as_str())) {
            return Ok(false);
        }
    }
    agrees(left, at)
}

/// Whether SQLite finds it whole, and its rows, its document and what `meta` says of both agree.
fn agrees(conn: &Connection, at: &Path) -> Result<bool, Error> {
    let whole: String = conn.query_row("PRAGMA integrity_check(1)", [], |row| row.get(0)).map_err(|error| sql(at, error))?;
    Ok(whole == "ok" && integrity(conn, at)?.is_empty())
}

/// Where `rows` (as a read takes them) and `document` (as it projects, in stored order) say otherwise: boxes, head, canvas, alternatives.
fn rows_differ(rows: &Stored, document: &Stored) -> Vec<String> {
    let mut found = Vec::new();
    if serde_json::to_string(&rows.written.head).ok() != serde_json::to_string(&document.written.head).ok() {
        found.push(format!("head: rows {} | document {}", json(&rows.written.head), json(&document.written.head)));
    }
    let boxes = |stored: &Stored| stored.written.boxes.iter().map(|held| (held.id.clone(), held.name.clone(), json(&held.fields))).collect::<Vec<_>>();
    let (row_boxes, doc_boxes) = (boxes(rows), boxes(document));
    if row_boxes != doc_boxes {
        let first = row_boxes.iter().zip(&doc_boxes).position(|(a, b)| a != b).unwrap_or(row_boxes.len().min(doc_boxes.len()));
        found.push(format!("boxes: {} rows, {} in the document; first differing at {first}: rows {:?} | document {:?}", row_boxes.len(), doc_boxes.len(), row_boxes.get(first), doc_boxes.get(first)));
    }
    let cards = |canvas: &BTreeMap<String, CardRow>| canvas.iter().map(|(key, row)| (key.clone(), row.name.clone(), json(&row.card), row.seq, row.by.clone())).collect::<Vec<_>>();
    if cards(&rows.canvas) != cards(&document.canvas) {
        found.push(format!("canvas: rows {:?} | document {:?}", cards(&rows.canvas), cards(&document.canvas)));
    }
    let set = |list: &[String]| list.iter().cloned().collect::<std::collections::BTreeSet<_>>();
    if set(&rows.conflicts) != set(&document.conflicts) {
        found.push(format!("conflicts: rows {:?} | document {:?}", rows.conflicts, document.conflicts));
    }
    found
}

/// The document's whole stream, and how much of it was added since it was last written whole: all of it, as far as one all in its snapshot tells.
struct Stream {
    format: i64,
    bytes: Vec<u8>,
    heads: String,
    added: i64,
}

fn stream(conn: &Connection, at: &Path) -> Result<Stream, Error> {
    at_once(conn, at, |conn| {
        let (format, mut bytes, mut heads): (i64, Vec<u8>, String) = conn.query_row("SELECT format, snapshot, heads FROM crdt_document WHERE id = 1", [], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)))?;
        let snapshot = if format == TAILED { bytes.len() } else { 0 };
        if format == TAILED {
            let mut rows = conn.prepare("SELECT bytes, heads FROM crdt_tail ORDER BY n")?;
            let mut rows = rows.query([])?;
            while let Some(row) = rows.next()? {
                bytes.extend_from_slice(row.get_ref(0)?.as_blob()?);
                heads = row.get(1)?;
            }
        }
        let added = (bytes.len() - snapshot) as i64;
        Ok(Stream { format, bytes, heads, added })
    })
}

fn read_document(conn: &Connection, at: &Path) -> Result<crdt::Document, Error> {
    decoded(stream(conn, at)?, at)
}

/// Which projects' documents were decoded, one entry each time.
#[cfg(test)]
pub(super) static DECODED: std::sync::Mutex<Vec<std::path::PathBuf>> = std::sync::Mutex::new(vec![]);

fn decoded(Stream { format, bytes, heads, added }: Stream, at: &Path) -> Result<crdt::Document, Error> {
    #[cfg(test)]
    DECODED.lock().unwrap().push(at.to_owned());
    if !matches!(format, WHOLE | TAILED) {
        return Err(err(at, format!("it uses storage format {format}, which this version of Cozy doesn't know. Update Cozy")));
    }
    let mut doc = crdt::Document::load(&bytes, &heads, at)?;
    doc.added = added;
    Ok(doc)
}

/// From now on each edit is a row. What nothing reads goes with it: the changes beside the document, unless one isn't in it, and the older form's other tables.
fn tailed(tx: &Transaction<'_>, at: &Path, doc: &mut crdt::Document) -> Result<(), Error> {
    let e = |error| sql(at, error);
    if stored_as(tx).map_err(e)? == TAILED {
        return Ok(());
    }
    let mut missing = 0;
    if has_table(tx, "crdt_changes").map_err(e)? {
        let mut hashes = tx.prepare("SELECT hash FROM crdt_changes").map_err(e)?;
        for hash in hashes.query_map([], |row| row.get::<_, String>(0)).map_err(e)? {
            missing += u32::from(!doc.has(&[hash.map_err(e)?]));
        }
    }
    match missing {
        0 => tx.execute_batch("DROP TABLE IF EXISTS crdt_changes;").map_err(e)?,
        missing => {
            tracing::warn!("a project: {missing} of the changes kept beside its document aren't in it; they stay in crdt_changes_apart");
            // Not under its name: a Cozy from before that has the project open writes there first, and so writes nothing.
            tx.execute_batch("ALTER TABLE crdt_changes RENAME TO crdt_changes_apart;").map_err(e)?;
        }
    }
    tx.execute_batch("DROP TABLE IF EXISTS ops; DROP TABLE IF EXISTS run_files; DROP TABLE IF EXISTS project_diagnostics; DROP TABLE IF EXISTS project_headers; DROP TABLE IF EXISTS journal_migrations;").map_err(e)?;
    tx.execute_batch(TAIL).map_err(e)?;
    tx.execute("UPDATE crdt_document SET format = ?1", [TAILED]).map(drop).map_err(e)
}

/// The document's snapshot, `bytes` at `heads`, in the place of all there was.
fn put_whole(tx: &Transaction<'_>, at: &Path, bytes: &[u8], heads: &[String]) -> Result<(), Error> {
    tx.execute("INSERT OR REPLACE INTO crdt_document (id, format, snapshot, heads) VALUES (1, ?1, ?2, ?3)", params![TAILED, bytes, json(&heads)]).map_err(|e| sql(at, e))?;
    tx.execute("DELETE FROM crdt_tail", []).map(drop).map_err(|e| sql(at, e))
}

/// `doc`, as it's stored now, written whole in the place of its snapshot and rows, once that's read back and is the same. It waits for nobody's lock,
/// and what stops it leaves the project as it is.
fn fold(conn: &Connection, at: &Path, doc: &crdt::Document) -> Result<(), Error> {
    let e = |error| sql(at, error);
    let long = at_once(conn, at, |conn| Ok(stored_as(conn)? == WHOLE || tail(conn)?.is_some_and(|(_, added)| added > FOLD)))?;
    if !long {
        return Ok(());
    }
    let mut doc = doc.clone();
    let bytes = doc.doc.save();
    let heads = doc.heads();
    if !crdt::Document::load(&bytes, &json(&heads), at)?.says_the_same(&doc) {
        return Err(err(at, "its document written whole doesn't read the same"));
    }
    let _guard = BusyTimeoutGuard::zero(conn).map_err(e)?;
    let tx = Transaction::new_unchecked(conn, rusqlite::TransactionBehavior::Immediate).map_err(e)?;
    if document_at(&tx, at)?.0 != heads.iter().cloned().collect() {
        return Ok(());
    }
    let kept = rows_kept(&tx, at)?;
    tailed(&tx, at, &mut doc)?;
    put_whole(&tx, at, &bytes, &heads)?;
    if let Some(kept) = kept {
        keep_rows_at(&tx, at, kept)?;
    }
    tx.commit().map_err(e)
}

fn save_document(tx: &Transaction<'_>, at: &Path, doc: &mut crdt::Document, base: Option<&[automerge::ChangeHash]>) -> Result<(), Error> {
    let heads: Vec<String> = doc.doc.get_heads().iter().map(ToString::to_string).collect();
    if tx.query_row("SELECT EXISTS (SELECT 1 FROM crdt_document)", [], |row| row.get(0)).map_err(|e| sql(at, e))? {
        tailed(tx, at, doc)?;
    }
    let Some(base) = base else { return put_whole(tx, at, &doc.doc.save(), &heads) };
    let e = |error| sql(at, error);
    let added = tail(tx).map_err(e)?.map_or(0, |(_, added)| added);
    let (token, _) = ends_at(tx).map_err(e)?;
    if crdt::head_set(&token)? != base.iter().copied().collect() {
        return Err(Error::new(Kind::Conflict, "project_changed", "The project changed while this edit was being committed. Reload it and try again."));
    }
    // Explicit heads avoid AutoCommit::load's empty save cursor. The result is
    // supported native Change chunks, the next part of the complete native stream.
    let bytes = doc.doc.save_after(base);
    let added = added + bytes.len() as i64;
    tx.execute("INSERT INTO crdt_tail (bytes, heads, length) VALUES (?1, ?2, ?3)", params![bytes, json(&heads), added]).map(drop).map_err(e)
}

/// `doc` in the document's place, past every check: what another Cozy's edit would leave.
#[cfg(test)]
pub(super) fn set_document(conn: &Connection, doc: &mut automerge::AutoCommit) {
    let heads: Vec<String> = doc.get_heads().iter().map(ToString::to_string).collect();
    conn.execute("UPDATE crdt_document SET snapshot = ?1, heads = ?2", params![doc.save(), json(&heads)]).unwrap();
    conn.execute("DELETE FROM crdt_tail", []).unwrap();
}

/// The project as it's stored all in its snapshot (`WHOLE`), with that form's tables.
#[cfg(test)]
pub(super) fn as_whole(conn: &Connection, at: &Path) {
    let Stream { bytes, heads, .. } = stream(conn, at).unwrap();
    let mut doc = read_document(conn, at).unwrap();
    conn.execute_batch("DROP TABLE crdt_tail;
        CREATE TABLE crdt_changes (hash TEXT PRIMARY KEY, seq INTEGER NOT NULL, actor TEXT NOT NULL, bytes BLOB NOT NULL) STRICT;
        CREATE TABLE ops (id INTEGER PRIMARY KEY, seq INTEGER NOT NULL, at_ms INTEGER NOT NULL, by TEXT NOT NULL, words TEXT NOT NULL, edits TEXT NOT NULL, changes TEXT NOT NULL, undone TEXT, scope TEXT NOT NULL DEFAULT '') STRICT;
        CREATE INDEX ops_scope_id ON ops(scope, id);
        CREATE TABLE run_files (ord INTEGER PRIMARY KEY, run INTEGER NOT NULL, function TEXT NOT NULL, output TEXT NOT NULL, sha256 TEXT NOT NULL) STRICT;
        CREATE TABLE project_diagnostics (id INTEGER PRIMARY KEY, at_ms INTEGER NOT NULL, code TEXT NOT NULL, detail TEXT NOT NULL) STRICT;
        CREATE TABLE journal_migrations (source TEXT PRIMARY KEY, digest TEXT NOT NULL, record TEXT NOT NULL) STRICT;
        CREATE TABLE project_headers (hub TEXT NOT NULL, sha256 TEXT NOT NULL, families TEXT NOT NULL, lora INTEGER NOT NULL, family TEXT, PRIMARY KEY (hub, sha256)) STRICT, WITHOUT ROWID;").unwrap();
    conn.execute("UPDATE crdt_document SET format = ?1, snapshot = ?2, heads = ?3", params![WHOLE, bytes, heads]).unwrap();
    for change in doc.doc.get_changes(&[]) {
        conn.execute("INSERT INTO crdt_changes (hash, seq, actor, bytes) VALUES (?1, 1, ?2, ?3)", params![change.hash().to_string(), change.actor_id().to_hex_string(), change.raw_bytes()]).unwrap();
    }
}

/// The initial current-format schema and native baseline commit atomically for a newly reserved file.
fn initialize_current(conn: &mut Connection, at: &Path, key:Option<&(String,String)>) -> Result<(), Error> {
    let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate).map_err(|error| sql(at, error))?;
    tx.execute_batch(SCHEMA).map_err(|error| sql(at, error))?;
    tx.execute_batch(CRDT_SCHEMA).map_err(|error| sql(at, error))?;
    tx.execute_batch(TAIL).map_err(|error| sql(at, error))?;
    tx.execute_batch(super::journal::SCHEMA).map_err(|error| sql(at, error))?;
    tx.execute_batch(KEYS).map_err(|error| sql(at, error))?;
    tx.execute_batch(DIRECTOR_TURNS_SCHEMA).map_err(|error| sql(at, error))?;
    tx.execute_batch(DIRECTOR_LOOP_SCHEMA).map_err(|error| sql(at, error))?;
    if let Some((key,digest))=key { tx.execute("INSERT INTO request_keys(key,digest,at_ms) VALUES(?1,?2,?3)",params![key,digest,super::now_ms()]).map_err(|error|sql(at,error))?; }
    tx.execute("INSERT INTO meta VALUES ('seq', '0')", []).map_err(|error| sql(at, error))?;
    let mut doc = crdt::Document::new(at);
    doc.initialize(crdt::value(&Stored::default(), &[], &serde_json::Value::Null, None))?;
    save_document(&tx, at, &mut doc, None)?;
    if let Some((id, name)) = doc.identity() {
        identity_rows(&tx, &id, &name).map_err(|error| sql(at, error))?;
    }
    rows_written(&tx, at, &Written::default(), Digest::default())?;
    tx.pragma_update(None, "user_version", VERSION).map_err(|error| sql(at, error))?;
    tx.commit().map_err(|error| sql(at, error))
}

/// The asset row of the lock, without its versions, which have rows of their own.
fn bare(held: &Asset) -> Asset {
    Asset { versions: vec![], discarded: vec![], films: vec![], ..held.clone() }
}

fn asset_record(held: &Asset) -> String {
    json(&bare(held))
}

/// A file's row: only what the file can't say of itself.
fn file_record(file: &File) -> String {
    json(file)
}

/// A write to the project's run journal made in an act (`Folder::join_act`): it commits with the act, or not at all.
pub(crate) type Joined = Box<dyn FnOnce(&Transaction<'_>) -> Result<(), Error>>;

/// Whether what `after` and `extra` change goes into the document. Host-local state (files, runs, walk, measured, tried, failed, local
/// `Version.run`) stays outside: a change of that alone leaves it untouched and undecoded.
pub(super) fn documented(before: &Stored, after: &mut Stored, extra: &Extra) -> bool {
    crdt::identify(before, after);
    !before.mended.is_empty()
        || !Arc::ptr_eq(&before.written, &after.written)
        || !Arc::ptr_eq(&before.canvas, &after.canvas)
        || !extra.ops.is_empty()
        || !extra.ops_gone.is_empty()
        || !extra.director_turns.is_empty()
        || !extra.director_turns_gone.is_empty()
        || !extra.director_turn_ids_gone.is_empty()
        || (!Arc::ptr_eq(&before.lock, &after.lock) && crdt::canonical_assets_changed(&before.lock, &after.lock))
}

/// `after` written over `before`, row by row, with `extra` and the journal writes `joined`, as one transaction: the new revision, or
/// none when nothing differed. `locked` runs once it holds the write lock. `before_commit` runs only at the final
/// SQLite commit, allowing the caller to publish its held view without a reload gap.
#[allow(clippy::too_many_arguments)]
pub(crate) fn commit(conn: &mut Connection, at: &Path, before: &Stored, after: &mut Stored, extra: &Extra, joined: Vec<Joined>, locked: impl FnOnce(), before_commit: impl FnOnce()) -> Result<Option<u64>, Error> {
    let e = |error: rusqlite::Error| sql(at, error);
    let documented = documented(before, after, extra);
    if !Arc::ptr_eq(&before.lock, &after.lock) {
        Arc::make_mut(&mut after.lock).mark_rows();
    }
    // Read from the file just now, and long: written whole before the first edit on it. An edit that decodes it itself, below, leaves that to the next.
    if documented
        && let Some(doc) = before.crdt.as_deref().filter(|doc| doc.added > FOLD)
        && let Err(why) = fold(conn, at, doc)
    {
        tracing::warn!("a project: its document stays as it is, and isn't written whole: {}", why.code);
    }
    let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate).map_err(e)?;
    locked();
    let was = tx.total_changes();
    // What the rows a read takes moved by.
    let mut moved = Digest::default();
    write(&tx, before, after, extra, &mut moved).map_err(e)?;
    // Its read took the document: what the lock's rows say is another Cozy's, or older, and they're to stand at it too.
    if documented && !before.rows_held {
        lock_written(&tx, &read_lock(&tx, at)?, &after.lock).map_err(e)?;
    }
    for write in joined {
        write(&tx)?;
    }
    // History has no row of its own: it's written with the document, below.
    if tx.total_changes() == was && extra.answer.is_none() && extra.ops.is_empty() && extra.ops_gone.is_empty() {
        tx.rollback().map_err(e)?;
        return Ok(None);
    }
    let seq = before.seq + 1;
    if !documented {
        (after.crdt, after.heads, after.conflicts, after.rows_held) = (before.crdt.clone(), before.heads.clone(), before.conflicts.clone(), before.rows_held);
        answered(&tx, extra, seq, &after.heads).map_err(e)?;
        tx.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('seq', ?1)", [seq.to_string()]).map_err(e)?;
        before_commit();
        tx.commit().map_err(e)?;
        return Ok(Some(seq));
    }
    let mut doc = match &before.crdt {
        Some(doc) => {
            let mut doc = (**doc).clone();
            doc.added = 0;
            doc
        }
        None => {
            // Read from its rows, its document is decoded now, as it stands in this transaction: at the heads `before` was read at, or
            // another commit came between and this one's view is stale.
            let doc = read_document(&tx, at)?;
            let stands: std::collections::BTreeSet<String> = doc.heads().into_iter().collect();
            if !before.heads.is_empty() && stands != before.heads.iter().cloned().collect::<std::collections::BTreeSet<_>>() {
                return Err(Error::new(Kind::Conflict, "project_changed", "The project changed while this edit was being committed. Reload it and try again."));
            }
            doc
        }
    };
    let old_heads = doc.doc.get_heads();
    if !before.mended.is_empty() {
        let rows = before.lock.assets.iter().filter(|(_, held)| before.mended.contains(&held.id)).map(|(key, held)| (key.clone(), held.clone())).collect();
        doc.mend_rows(&rows, &before.lock.files)?;
    }
    // Rows that weren't what `before` holds (its read decoded the document) are written whole with it, not by what changed.
    let kept = rows_kept(&tx, at)?.filter(|_| before.rows_held);
    let mut ops = doc.ops()?;
    let written: Vec<OpRow> = extra.ops.iter().map(|next| ops.iter().find(|was| was.uid == next.uid).map_or_else(|| next.clone(), |was| super::history::over(was, next))).collect();
    ops.retain(|row| !extra.ops_gone.iter().any(|(uid, _)| uid == &row.uid) && !written.iter().any(|next| next.uid == row.uid));
    ops.extend(written);
    doc.packages = extra.packages.clone();
    doc.update_stored(before, after, &ops)?;
    if !extra.director_turns.is_empty()
        || !extra.director_turns_gone.is_empty()
        || !extra.director_turn_ids_gone.is_empty()
    {
        doc.update_director_turns(
            &extra.director_turns,
            &extra.director_turns_gone,
            &extra.director_turn_ids_gone,
        )?;
    }
    if !extra.beside.is_empty() {
        doc.keep_beside(&extra.beside)?;
    }
    if doc.doc.get_heads() != old_heads {
        // A fresh staged store's first populated document is its full baseline, not
        // a large change tail on the empty initializer. Normal edits stay incremental.
        let base = (before.crdt.is_some() || !before.heads.is_empty()).then_some(old_heads.as_slice());
        save_document(&tx, at, &mut doc, base)?;
    }
    // What a read takes besides the rows `write` wrote: the heads they stand at, and the alternatives the document keeps.
    after.heads = Arc::new(doc.heads());
    after.conflicts = Arc::new(doc.conflicts());
    answered(&tx, extra, seq, &after.heads).map_err(e)?;
    let digest = match kept {
        Some(Kept { mut digest, .. }) => {
            if after.conflicts != before.conflicts {
                conflicts_row(&tx, &mut digest, &after.conflicts, true).map_err(e)?;
            }
            digest.0.iter_mut().zip(moved.0).for_each(|(at, by)| *at ^= by);
            digest
        }
        None => all_rows(&tx, at, after)?,
    };
    after.rows_held = rows_written(&tx, at, &after.written, digest)?;
    after.crdt = Some(Arc::new(doc));
    after.mended.clear();
    tx.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('seq', ?1)", [seq.to_string()]).map_err(e)?;
    before_commit();
    tx.commit().map_err(e)?;
    Ok(Some(seq))
}

fn write(tx: &Transaction, before: &Stored, after: &Stored, extra: &Extra, digest: &mut Digest) -> rusqlite::Result<()> {
    if !Arc::ptr_eq(&before.written, &after.written) {
        written_rows(tx, &before.written, &after.written, digest)?;
    }
    if !Arc::ptr_eq(&before.canvas, &after.canvas) {
        const OUT: &str = "DELETE FROM canvas WHERE key = ?1 RETURNING key, name, x, y, w, seq, by, collapsed";
        for key in before.canvas.keys().filter(|key| !after.canvas.contains_key(*key)) {
            gone(tx, digest, CANVAS, OUT, params![key])?;
        }
        for (key, row) in after.canvas.iter().filter(|(key, row)| before.canvas.get(*key) != Some(row)) {
            gone(tx, digest, CANVAS, OUT, params![key])?;
            put(tx, digest, CANVAS, CANVAS_IN, &canvas_row(key, row))?;
        }
    }
    if !Arc::ptr_eq(&before.lock, &after.lock) {
        lock_written(tx, &before.lock, &after.lock)?;
    }
    if !Arc::ptr_eq(&before.walk, &after.walk) && (json(&*before.walk) != json(&*after.walk) || before.walk.unread != after.walk.unread) {
        save_walk(tx, &after.walk)?;
    }
    if !Arc::ptr_eq(&before.measured, &after.measured) {
        for sha256 in before.measured.keys().filter(|sha256| !after.measured.contains_key(*sha256)) {
            tx.execute("DELETE FROM measured WHERE sha256 = ?1", [sha256])?;
        }
        for (sha256, held) in after.measured.iter().filter(|(sha256, held)| before.measured.get(*sha256) != Some(held)) {
            tx.execute("INSERT OR REPLACE INTO measured (sha256, record) VALUES (?1, ?2)", params![sha256, unknown::over(record_in(tx, "SELECT record FROM measured WHERE sha256 = ?1", sha256)?.as_deref(), held)])?;
        }
    }
    // A snapshot that what's unread names stays with it.
    let unread = json(&after.walk.unread);
    if extra.asked_cleared {
        tx.execute("DELETE FROM asked WHERE instr(?1, digest) = 0", [&unread])?;
    }
    for (digest, text) in &extra.asked {
        match text {
            Some(text) => drop(tx.execute("INSERT OR REPLACE INTO asked (digest, text) VALUES (?1, ?2)", params![digest, text])?),
            None => drop(tx.execute("DELETE FROM asked WHERE digest = ?1 AND instr(?2, digest) = 0", params![digest, unread])?),
        }
    }
    for box_id in &extra.director_turns_gone {
        tx.execute("DELETE FROM director_turns WHERE box_id = ?1", [box_id])?;
    }
    for (box_id, turn_id) in &extra.director_turn_ids_gone {
        tx.execute("DELETE FROM director_turns WHERE box_id = ?1 AND turn_id = ?2", params![box_id, turn_id])?;
    }
    for turn in &extra.director_turns {
        tx.execute(
            "INSERT OR REPLACE INTO director_turns (box_id, turn_id, ord, after_id, record) VALUES (?1, ?2, ?3, ?4, ?5)",
            params![turn.box_id, turn.turn_id, turn.ord, turn.after_id, turn.record],
        )?;
    }
    for (key, value) in &extra.meta {
        match value {
            Some(value) => drop(tx.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?1, ?2)", params![key, value])?),
            None => drop(tx.execute("DELETE FROM meta WHERE key = ?1", [key])?),
        }
    }
    if let Some((key, digest)) = &extra.key {
        let now = super::now_ms();
        tx.execute("DELETE FROM request_keys WHERE at_ms < ?1 AND key NOT GLOB 'render:*'", [now - KEY_KEPT_MS])?;
        tx.execute("INSERT OR REPLACE INTO request_keys (key, digest, at_ms) VALUES (?1, ?2, ?3)", params![key, digest, now])?;
    }
    Ok(())
}

/// The answer its act said, on its key's row, made at `seq` and `heads`: where the commit leaves the project.
fn answered(tx: &Transaction, extra: &Extra, seq: u64, heads: &[String]) -> rusqlite::Result<()> {
    let Some((key, said)) = &extra.answer else { return Ok(()) };
    let bytes = (said.body)(seq, heads);
    // Only explicit render actions retain terminal job facts across walks.
    // Register membership atomically with the admission response.
    if key.starts_with("render:") {
        let action: api::calcifer::project::Asked = serde_json::from_slice(&bytes)
            .map_err(|e| rusqlite::Error::ToSqlConversionFailure(Box::new(e)))?;
        for job in action.board.jobs {
            tx.execute("INSERT OR IGNORE INTO meta (key,value) VALUES (?1,'')", [format!("render-job:{}", job.id)])?;
        }
    }
    tx.execute("UPDATE request_keys SET status = ?2, content_type = 'application/json', body = ?3 WHERE key = ?1", params![key, said.status as i64, bytes]).map(drop)
}

/// Project the selected box for each normalized name, with each side's own ordinal.
fn written_rows(tx: &Transaction, before: &Written, after: &Written, digest: &mut Digest) -> rusqlite::Result<()> {
    if before.head != after.head {
        gone(tx, digest, HEAD, "DELETE FROM head RETURNING key, ord, value", params![])?;
        for (ord, (key, value)) in after.head.iter().enumerate() {
            put(tx, digest, HEAD, "INSERT INTO head (key, ord, value) VALUES (?1, ?2, ?3)", &[Sql::Text(key.clone()), Sql::Integer(ord as i64), Sql::Text(json(value))])?;
        }
    }
    const FIELDS_OUT: &str = "DELETE FROM fields WHERE box = ?1 RETURNING box, ord, field, value";
    const BOX_OUT: &str = "DELETE FROM boxes WHERE key = ?1 RETURNING key, name, ord, id";
    const BOX_IN: &str = "INSERT INTO boxes (key, name, ord, id) VALUES (?1, ?2, ?3, ?4)";
    fn boxed(key: &str, held: &Boxed, ord: usize) -> [Sql; 4] {
        [Sql::Text(key.to_owned()), Sql::Text(held.name.clone()), Sql::Integer(ord as i64), Sql::Text(held.id.clone())]
    }
    let common = before.boxes.iter().zip(&after.boxes)
        .take_while(|(old, new)| old.id == new.id && old.name == new.name)
        .count();
    let mut rows = BTreeMap::new();
    for (ord, (old, new)) in before.boxes.iter().zip(&after.boxes).take(common).enumerate() {
        rows.insert(name_key(&old.name), (Some((ord, old)), Some((ord, new))));
    }
    // Each side retains its last occurrence independently, including when a suffix
    // collides with a shared-prefix name after normalization.
    for (ord, held) in before.boxes.iter().enumerate().skip(common) {
        rows.entry(name_key(&held.name)).or_default().0 = Some((ord, held));
    }
    for (ord, held) in after.boxes.iter().enumerate().skip(common) {
        rows.entry(name_key(&held.name)).or_default().1 = Some((ord, held));
    }
    for (key, (old, new)) in &rows {
        if old.is_some() && new.is_none() {
            gone(tx, digest, FIELDS, FIELDS_OUT, params![key])?;
            gone(tx, digest, BOXES, BOX_OUT, params![key])?;
        }
    }
    for (key, (old, new)) in &rows {
        let Some((ord, held)) = new else { continue };
        // Only a row that changed: one written as it was looks like a copied one after a power loss (`torn::Agrees`).
        let row = boxed(key, held, *ord);
        if old.is_none_or(|(ord, was)| boxed(key, was, ord) != row) {
            gone(tx, digest, BOXES, BOX_OUT, params![key])?;
            put(tx, digest, BOXES, BOX_IN, &row)?;
        }
        if old.is_none_or(|(_, was)| was != *held || was.id != held.id) {
            gone(tx, digest, FIELDS, FIELDS_OUT, params![key])?;
            for (n, (field, value)) in held.fields.iter().enumerate() {
                put(tx, digest, FIELDS, "INSERT INTO fields (box, ord, field, value) VALUES (?1, ?2, ?3, ?4)", &[Sql::Text(key.clone()), Sql::Integer(n as i64), Sql::Text(field.clone()), Sql::Text(json(value))])?;
            }
        }
    }
    Ok(())
}

/// What a record says is its id.
fn id_of(record: &str) -> String {
    #[derive(serde::Deserialize)]
    struct Named { #[serde(default)] id: String }
    serde_json::from_str::<Named>(record).map(|named| named.id).unwrap_or_default()
}

fn record_in(tx: &Transaction, query: &str, key: &str) -> rusqlite::Result<Option<String>> {
    tx.query_row(query, [key], |row| row.get(0)).optional()
}

/// The records stored of what a write of the lock changes, by the id of what each is: a rename or a delete gives it another key.
#[derive(Default)]
struct Records { assets: HashMap<String, String>, versions: HashMap<String, String>, runs: HashMap<String, String>, unread_runs: Vec<String> }

impl Records {
    fn of(tx: &Transaction, before: &Lock, after: &Lock) -> rusqlite::Result<Self> {
        let mut found = Self::default();
        for (key, held) in before.assets.iter().filter(|(key, held)| after.assets.get(*key) != Some(held)) {
            found.assets.extend(record_in(tx, "SELECT record FROM lock_assets WHERE key = ?1", key)?.map(|record| (held.id.clone(), record)));
            let mut rows = tx.prepare("SELECT record FROM versions WHERE key = ?1")?;
            for record in rows.query_map([key], |row| row.get::<_, String>(0))? {
                let record = record?;
                found.versions.insert(id_of(&record), record);
            }
        }
        if before.runs != after.runs {
            let mut rows = tx.prepare("SELECT record FROM lock_runs ORDER BY ord")?;
            let records = rows.query_map([], |row| row.get::<_, String>(0))?.collect::<rusqlite::Result<Vec<_>>>()?;
            for record in records {
                match serde_json::from_str::<RunFile>(&record) {
                    Ok(row) => drop(found.runs.insert(row.id, record)),
                    Err(_) => found.unread_runs.push(record),
                }
            }
        }
        // One from before ids is nobody's.
        [&mut found.assets, &mut found.versions, &mut found.runs].map(|records| records.remove(""));
        Ok(found)
    }
}

/// The lock's rows that differ: an asset whose record or versions moved, a file whose row did, the runs and the facts.
fn lock_written(tx: &Transaction, before: &Lock, after: &Lock) -> rusqlite::Result<()> {
    let stored = Records::of(tx, before, after)?;
    for key in before.assets.keys().filter(|key| !after.assets.contains_key(*key)) {
        tx.execute("DELETE FROM versions WHERE key = ?1", [key])?;
        tx.execute("DELETE FROM lock_assets WHERE key = ?1", [key])?;
    }
    for (key, held) in &after.assets {
        let was = before.assets.get(key);
        if was == Some(held) {
            continue;
        }
        if was.is_none_or(|was| asset_record(was) != asset_record(held)) {
            let record = unknown::over(stored.assets.get(&held.id).map(String::as_str), &bare(held));
            tx.execute("INSERT OR REPLACE INTO lock_assets (key, record) VALUES (?1, ?2)", params![key, record])?;
        }
        #[derive(PartialEq)]
        enum Row<'a> { Read(&'a Version), Unread(&'a Unread) }
        fn numbered(held: Option<&Asset>) -> BTreeMap<u32, (bool, Row<'_>)> {
            let mut rows = BTreeMap::new();
            let Some(held) = held else { return rows };
            rows.extend(held.versions.iter().chain(&held.films).map(|v| (v.number, (false, Row::Read(v)))));
            rows.extend(held.discarded.iter().map(|v| (v.number, (true, Row::Read(v)))));
            // One without a row counts as gone, so no other ever takes its place.
            for v in &held.unread {
                let number = if rows.contains_key(&v.number) { rows.keys().last().map_or(1, |last| last + 1) } else { v.number };
                rows.insert(number, (v.discarded, Row::Unread(v)));
            }
            rows
        }
        let (old, new) = (numbered(was), numbered(Some(held)));
        for number in old.keys().filter(|number| !new.contains_key(*number)) {
            tx.execute("DELETE FROM versions WHERE key = ?1 AND number = ?2", params![key, *number as i64])?;
        }
        for (number, (discarded, version)) in new.iter().filter(|(number, row)| old.get(*number) != Some(row)) {
            let record = match version {
                Row::Read(version) => unknown::over(stored.versions.get(&version.id).map(String::as_str), *version),
                Row::Unread(version) => version.record.clone(),
            };
            tx.execute("INSERT OR REPLACE INTO versions (key, number, discarded, record) VALUES (?1, ?2, ?3, ?4)", params![key, *number as i64, discarded, record])?;
        }
    }
    let row = |lock: &Lock, sha256: &str| lock.files.get(sha256).filter(|file| file.row).map(file_record);
    for sha256 in before.files.keys().filter(|sha256| !after.files.contains_key(*sha256)) {
        tx.execute("DELETE FROM lock_files WHERE sha256 = ?1", [sha256])?;
    }
    // This Cozy needs no row for it any more, but a newer one may have said something there.
    for sha256 in before.files.iter().filter(|(sha256, file)| file.row && after.files.contains_key(*sha256) && row(after, sha256).is_none()).map(|(sha256, _)| sha256) {
        let Some(was) = record_in(tx, "SELECT record FROM lock_files WHERE sha256 = ?1", sha256)? else { continue };
        match unknown::over(Some(&was), &File::default()) {
            rest if rest == "{}" => drop(tx.execute("DELETE FROM lock_files WHERE sha256 = ?1", [sha256])?),
            rest if rest != was => drop(tx.execute("UPDATE lock_files SET record = ?2 WHERE sha256 = ?1", params![sha256, rest])?),
            _ => {}
        }
    }
    for (sha256, file) in after.files.iter().filter(|(_, file)| file.row) {
        if row(before, sha256).is_none_or(|was| was != file_record(file)) {
            let record = unknown::over(record_in(tx, "SELECT record FROM lock_files WHERE sha256 = ?1", sha256)?.as_deref(), file);
            tx.execute("INSERT OR REPLACE INTO lock_files (sha256, record) VALUES (?1, ?2)", params![sha256, record])?;
        }
    }
    if before.runs != after.runs {
        tx.execute("DELETE FROM lock_runs", [])?;
        for (ord, row) in after.runs.iter().enumerate() {
            tx.execute("INSERT INTO lock_runs (ord, record) VALUES (?1, ?2)", params![ord as i64, unknown::over(stored.runs.get(&row.id).map(String::as_str), row)])?;
        }
        for (at, record) in stored.unread_runs.iter().enumerate() {
            tx.execute("INSERT INTO lock_runs (ord, record) VALUES (?1, ?2)", params![(after.runs.len() + at) as i64, record])?;
        }
    }
    if before.reserved != after.reserved || before.makes != after.makes || before.workflows != after.workflows || before.releases != after.releases {
        tx.execute("DELETE FROM facts WHERE kind IN ('reserved', 'makes', 'workflows', 'release')", [])?;
        for (name, tags) in &after.reserved {
            tx.execute("INSERT INTO facts (kind, name, value) VALUES ('reserved', ?1, ?2)", params![name, json(tags)])?;
        }
        for (tool, kind) in &after.makes {
            tx.execute("INSERT INTO facts (kind, name, value) VALUES ('makes', ?1, ?2)", params![tool, kind])?;
        }
        for (package, flows) in &after.workflows {
            tx.execute("INSERT INTO facts (kind, name, value) VALUES ('workflows', ?1, ?2)", params![package, json(flows)])?;
        }
        for (release, digest) in &after.releases {
            tx.execute("INSERT INTO facts (kind, name, value) VALUES ('release', ?1, ?2)", params![release, digest])?;
        }
    }
    Ok(())
}

/// Read all persisted Director Chat turns for `box_id`, ordered oldest-first by `ord`.
pub(super) fn read_director_turns(conn: &Connection, at: &Path, box_id: &str) -> Result<Vec<DirectorTurnRow>, Error> {
    if !has_table(conn, "director_turns").map_err(|e| sql(at, e))? {
        return Ok(Vec::new());
    }
    let mut stmt = conn
        .prepare("SELECT box_id, turn_id, ord, after_id, record FROM director_turns WHERE box_id = ?1 ORDER BY ord ASC, turn_id ASC")
        .map_err(|e| sql(at, e))?;
    let rows = stmt
        .query_map([box_id], |row| {
            Ok(DirectorTurnRow {
                box_id: row.get(0)?,
                turn_id: row.get(1)?,
                ord: row.get(2)?,
                after_id: row.get(3)?,
                record: row.get(4)?,
            })
        })
        .map_err(|e| sql(at, e))?;
    rows.collect::<rusqlite::Result<Vec<_>>>().map_err(|e| sql(at, e))
}

/// The boxes with a Director Chat.
pub(super) fn director_boxes(conn: &Connection, at: &Path) -> Result<BTreeSet<String>, Error> {
    if !has_table(conn, "director_turns").map_err(|e| sql(at, e))? {
        return Ok(BTreeSet::new());
    }
    let mut stmt = conn.prepare("SELECT DISTINCT box_id FROM director_turns").map_err(|e| sql(at, e))?;
    let boxes = stmt.query_map([], |row| row.get(0)).map_err(|e| sql(at, e))?;
    boxes.collect::<rusqlite::Result<_>>().map_err(|e| sql(at, e))
}

/// Read persisted Autonomous Director Loop state JSON for `box_id` (`cl-1848`).
pub(super) fn read_director_loop(conn: &Connection, at: &Path, box_id: &str) -> Result<Option<String>, Error> {
    if !has_table(conn, "director_loop").map_err(|e| sql(at, e))? {
        return Ok(None);
    }
    conn.query_row("SELECT record FROM director_loop WHERE box_id = ?1", [box_id], |row| row.get(0))
        .optional()
        .map_err(|e| sql(at, e))
}

/// Persist Autonomous Director Loop state JSON for `box_id` (`cl-1848`).
pub(super) fn write_director_loop(conn: &Connection, at: &Path, box_id: &str, record: &str) -> Result<(), Error> {
    conn.execute_batch(DIRECTOR_LOOP_SCHEMA).map_err(|e| sql(at, e))?;
    conn.execute(
        "INSERT OR REPLACE INTO director_loop (box_id, record) VALUES (?1, ?2)",
        params![box_id, record],
    )
    .map(drop)
    .map_err(|e| sql(at, e))
}

/// Delete persisted Autonomous Director Loop state for `box_id` (`cl-1848`).
pub(super) fn delete_director_loop(conn: &Connection, at: &Path, box_id: &str) -> Result<(), Error> {
    if !has_table(conn, "director_loop").map_err(|e| sql(at, e))? {
        return Ok(());
    }
    conn.execute("DELETE FROM director_loop WHERE box_id = ?1", [box_id])
        .map(drop)
        .map_err(|e| sql(at, e))
}

/// The text a render was asked with, by its digest.
pub(crate) fn asked(conn: &Connection, digest: &str) -> Option<String> {
    conn.query_row("SELECT text FROM asked WHERE digest = ?1", [digest], |r| r.get(0)).optional().ok().flatten()
}

/// What the request under `key` asked and answered, if it was kept.
pub(crate) fn keyed(conn: &Connection, key: &str) -> rusqlite::Result<Option<Keyed>> {
    conn.query_row("SELECT digest, status, content_type, body FROM request_keys WHERE key = ?1", [key], |r| {
        let answer = match r.get::<_, Option<i64>>(1)? {
            Some(status) => Some((status as u16, r.get::<_, Option<String>>(2)?.unwrap_or_default(), r.get::<_, Option<Vec<u8>>>(3)?.unwrap_or_default())),
            None => None,
        };
        Ok(Keyed { digest: r.get(0)?, answer })
    })
    .optional()
}

/// The answer a key's request gave, kept on its row: written after the transaction that did it, so the effect never waits on its words.
pub(crate) fn keep_answer(conn: &Connection, key: &str, digest: &str, status: u16, content_type: &str, body: &[u8]) -> rusqlite::Result<()> {
    conn.execute(
        "INSERT INTO request_keys (key, digest, status, content_type, body, at_ms) VALUES (?1, ?2, ?3, ?4, ?5, ?6)
         ON CONFLICT (key) DO UPDATE SET status = excluded.status, content_type = excluded.content_type, body = excluded.body",
        params![key, digest, status as i64, content_type, body, super::now_ms()],
    )
    .map(drop)
}

/// Exclusively create a fresh current database. Existing paths, including incomplete stages, are preserved.
pub(crate) fn create(path: &Path, stored: &Stored, ops: &[OpRow], asked: &[(String, String)]) -> Result<(), Error> {
    whole(create_with_key(path,stored,ops,asked,None)?, path)
}

/// Nothing of it is flushed until it's `whole`: nobody opens it before.
pub(super) fn create_with_key(path:&Path,stored:&Stored,ops:&[OpRow],asked:&[(String,String)],key:Option<&(String,String)>)->Result<Connection,Error> {
    OpenOptions::new().write(true).create_new(true).open(path).map_err(|error| {
        if error.kind() == std::io::ErrorKind::AlreadyExists {
            Error::new(Kind::Conflict, "project_db_exists", format!("{} already exists. Keep it, and choose a new path for the database.", path.display()))
        } else { err(path, error) }
    })?;
    let mut conn = connect(path, false)?;
    configure(&mut conn, path, "OFF")?;
    initialize_current(&mut conn, path,key)?;
    let mut fresh = stored.clone();
    crdt::identify(&Stored::default(), &mut fresh);
    let mut ops = ops.to_vec();
    crdt::identify_history(&fresh, &mut ops);
    let extra = Extra { asked: asked.iter().map(|(digest, text)| (digest.clone(), Some(text.clone()))).collect(), ops, ..Default::default() };
    fresh.seq = 0;
    commit(&mut conn, path, &Stored::default(), &mut fresh, &extra, vec![], || (), || ())?;
    Ok(conn)
}

/// The database `create_with_key` made at `path`, closed: all in its one file, and that on the disk. It may get another name now, so
/// no log stays under this one.
pub(super) fn whole(conn: Connection, path: &Path) -> Result<(), Error> {
    let occupied: i64 = conn.query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |row| row.get(0)).map_err(|e| sql(path, e))?;
    conn.file_control(None::<&str>, rusqlite::FileControl::PersistWal(&mut 0)).map_err(|e| sql(path, e))?;
    conn.close().map_err(|(_, e)| sql(path, e))?;
    if occupied != 0 {
        return Err(Error::new(Kind::Unavailable, "project_db", format!("{} is held by another program.", path.display())));
    }
    OpenOptions::new().write(true).open(path).and_then(|file| file.sync_all()).map_err(|e| err(path, e))
}

/// What the WAL holds moved into the database, as far as readers let it: writes go on meanwhile. How many of its pages are there now.
pub(super) fn checkpoint(conn: &Connection) -> rusqlite::Result<i32> {
    conn.query_row("PRAGMA wal_checkpoint(PASSIVE)", [], |row| row.get(2))
}

/// How long the project's writes wait at most on those who still read what the WAL held before its last page (`begin_wal_anew`).
const READERS: std::time::Duration = std::time::Duration::from_millis(250);

/// The rest of the WAL moved into the database once nobody reads an older state, while the caller holds up the writes: the next one begins
/// the WAL anew. False if somebody still read.
pub(super) fn begin_wal_anew(conn: &Connection) -> bool {
    let done = conn.busy_timeout(READERS).and_then(|()| conn.query_row("PRAGMA wal_checkpoint(RESTART)", [], |row| row.get::<_, i64>(0)));
    done.is_ok_and(|busy| busy == 0)
}

/// Canonical project state read for zero-knowledge vault sync.
pub(super) struct SyncDbSnapshot {
    pub(super) doc: crdt::Document,
    pub(super) lock: Lock,
    pub(super) project_code: Option<String>,
    pub(super) project_key: Option<String>,
    pub(super) sync_meta: Option<String>,
    pub(super) local_deltas: u64,
}

/// Reads the current CRDT document, lock metadata, project code/key, and sync cursor in one read transaction.
pub(super) fn read_sync_snapshot(path: &Path) -> Result<SyncDbSnapshot, Error> {
    let conn = open(path)?;
    let tx = conn.unchecked_transaction().map_err(|e| sql(path, e))?;
    let mut doc = read_document(&tx, path)?;
    let local_deltas = doc.change_count();
    let lock = read_lock(&tx, path)?;
    let project_code = meta(&tx, "code");
    let project_key = keys(&tx).last().cloned();
    let sync_meta = meta(&tx, "vault_sync:v1");
    Ok(SyncDbSnapshot {
        doc,
        lock,
        project_code,
        project_key,
        sync_meta,
        local_deltas,
    })
}

/// The `vault_sync:v1` JSON metadata alone.
pub(super) fn sync_meta(path: &Path) -> Result<Option<String>, Error> {
    Ok(meta(&open(path)?, "vault_sync:v1"))
}

/// Atomically reads and updates `vault_sync:v1` JSON metadata in `project.db` inside an
/// `Immediate` transaction without changing `seq` or CRDT heads, preserving other peers' cursors.
pub(super) fn update_sync_meta(
    path: &Path,
    update: impl FnOnce(Option<&str>) -> Result<String, Error>,
) -> Result<(), Error> {
    let e = |error: rusqlite::Error| sql(path, error);
    let mut conn = open(path)?;
    let tx = conn
        .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)
        .map_err(e)?;
    let existing = meta(&tx, "vault_sync:v1");
    let updated = update(existing.as_deref())?;
    tx.execute(
        "INSERT OR REPLACE INTO meta (key, value) VALUES ('vault_sync:v1', ?1)",
        [updated.as_str()],
    )
    .map_err(e)?;
    tx.commit().map_err(e)
}

/// Lazily migrates a legacy pre-`ROOT["assets"]` `project.db` into Automerge `ROOT["assets"]`
/// inside one `Immediate` transaction, updating `ROWS_AT` and persisting any newly assigned IDs.
/// Returns `Ok(None)` if the document already has `ROOT["assets"]` or has no canonical assets.
pub(super) fn migrate_assets_if_needed(path: &Path) -> Result<Option<SyncDbSnapshot>, Error> {
    let e = |error: rusqlite::Error| sql(path, error);
    let mut conn = open(path)?;
    let tx = conn
        .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)
        .map_err(e)?;
    let mut doc = read_document(&tx, path)?;
    let before_lock = read_lock(&tx, path)?;
    if doc.has_assets_namespace() || !before_lock.assets.values().any(crdt::has_canonical_content) {
        return Ok(None);
    }
    let old_heads = doc.doc.get_heads();
    let kept = rows_kept(&tx, path)?;
    let seq = meta(&tx, "seq")
        .and_then(|value| value.parse::<u64>().ok())
        .unwrap_or(0);
    doc.import_legacy_assets(&[&before_lock.assets], &before_lock.files, false)?;
    let mut after_lock = before_lock.clone();
    after_lock.assets = doc.project_assets(&before_lock.assets)?;
    let next_seq = seq + 1;
    save_document(&tx, path, &mut doc, Some(&old_heads))?;
    match kept {
        Some(kept) => keep_rows_at(&tx, path, kept)?,
        None => {
            let mut projected = from_document(doc.clone())?;
            Arc::make_mut(&mut projected.written).in_stored_order();
            let digest = all_rows(&tx, path, &projected)?;
            rows_written(&tx, path, &projected.written, digest)?;
        }
    }
    if before_lock.assets != after_lock.assets {
        lock_written(&tx, &before_lock, &after_lock).map_err(e)?;
    }
    tx.execute(
        "INSERT OR REPLACE INTO meta (key, value) VALUES ('seq', ?1)",
        [next_seq.to_string()],
    )
    .map_err(e)?;
    let local_deltas = doc.change_count();
    let project_code = meta(&tx, "code");
    let project_key = keys(&tx).last().cloned();
    let sync_meta = meta(&tx, "vault_sync:v1");
    tx.commit().map_err(e)?;
    Ok(Some(SyncDbSnapshot {
        doc,
        lock: after_lock,
        project_code,
        project_key,
        sync_meta,
        local_deltas,
    }))
}

/// The new names a merge gave this computer's boxes, as its walk takes them.
pub(super) struct Moved {
    /// Each `(was, is)`, one at a time as a rename is: no two boxes share a name on the way.
    pub names: Vec<(String, String)>,
    pub asks: Vec<Ask>,
    /// Each snapshot they read, renamed, by its digest now.
    pub read: Vec<(String, Written)>,
}

pub(super) type Commit<'c> = Box<dyn FnOnce() -> Result<(), Error> + 'c>;

/// Commits a merge, and tells the walk in memory what it moved.
pub(super) type Follow<'f> = dyn FnMut(Moved, Commit<'_>) -> Result<(), Error> + 'f;

/// What this computer's boxes, `before` a merge, are called `after` it.
fn moved_names(before: &crdt::Names, after: &crdt::Names) -> Vec<(String, String)> {
    let taken: BTreeSet<String> = after.values().map(|name| name_key(name)).collect();
    let mut left: Vec<(String, String)> = before.iter()
        .filter_map(|(id, was)| match after.get(id) {
            Some(is) => Some((was.clone(), is.clone())),
            // Deleted there, and its name another's now: what's on its way for it is no box's, and ends as a deleted one's does.
            None => taken.contains(&name_key(was)).then(|| (was.clone(), format::free_of(|name| taken.contains(&name_key(name)), &Lock::default(), was))),
        })
        .filter(|(was, is)| name_key(was) != name_key(is))
        .collect();
    let mut names = vec![];
    while !left.is_empty() {
        let next = left.iter().position(|(_, is)| !left.iter().any(|(was, _)| name_key(was) == name_key(is)));
        let (was, is) = left.remove(next.unwrap_or_default());
        if next.is_some() {
            names.push((was, is));
            continue;
        }
        // Names that went round: one steps aside.
        let aside = super::new_key();
        names.push((was, aside.clone()));
        left.push((aside, is));
    }
    names
}

/// The walk's row with each box in `names` by its new name: what's queued and on its way, and the snapshots its renders read. `held` is every name
/// key the project has now.
fn walk_renamed(tx: &Transaction<'_>, names: Vec<(String, String)>, held: &BTreeSet<String>) -> rusqlite::Result<Option<Moved>> {
    let Some(mut walk) = saved_walk(tx)? else { return Ok(None) };
    let mut lock = Lock { pending: std::mem::take(&mut walk.pending), walk: std::mem::take(&mut walk.walk), ..Lock::default() };
    let going = lock.owes();
    for (was, is) in &names {
        super::renamed(&mut lock, was, is);
        // Another box's name now finds that one.
        if going && held.contains(&name_key(is)) && !held.contains(&name_key(was)) {
            lock.called(was, is);
        }
    }
    let mut read: Vec<(String, Written)> = vec![];
    for ask in &mut lock.walk.asks {
        let Some(mut written) = asked(tx, &ask.digest).and_then(|text| Written::of_snapshot(&text).ok()) else { continue };
        if !written.called(&names) {
            continue;
        }
        let (digest, text) = written.snapshot();
        tx.execute("INSERT OR REPLACE INTO asked (digest, text) VALUES (?1, ?2)", params![digest, text])?;
        ask.digest.clone_from(&digest);
        if !read.iter().any(|(held, _)| *held == digest) {
            read.push((digest, written));
        }
    }
    let asks = lock.walk.asks.clone();
    (walk.pending, walk.walk) = (lock.pending, lock.walk);
    save_walk(tx, &walk)?;
    Ok(Some(Moved { names, asks: asks.into_iter().collect(), read }))
}

/// Merges remote Automerge change chunks and file metadata atomically into `project.db`,
/// projecting `ROOT["assets"]` and SQLite read rows so `integrity` holds cleanly. The chunks go on from `began`, so a project that lacks
/// those heads is refused. The walk goes on by the names the merge gave: `follow` commits the merge, and tells it in memory.
pub(super) fn apply_synced_merge(
    path: &Path,
    automerge_chunks: &[Vec<u8>],
    legacy_remote_assets: &[BTreeMap<String, Asset>],
    remote_files: &BTreeMap<String, File>,
    project_code: Option<&str>,
    project_key: Option<&str>,
    began: &[String],
    cursor: &super::vault_sync::PeerSyncCursor,
    follow: &mut Follow<'_>,
) -> Result<(SyncDbSnapshot, bool, Vec<VaultRenamed>), Error> {
    let e = |error: rusqlite::Error| sql(path, error);
    let mut conn = open(path)?;
    let tx = conn
        .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)
        .map_err(e)?;
    let mut doc = read_document(&tx, path)?;
    if !doc.has(began) {
        return Err(Error::conflict("vault_project_replaced", "An earlier version of this project was put back while it was being synced. Nothing was merged into it.").remedy("Sync again."));
    }
    let kept_lock = read_lock(&tx, path)?;
    let seq = meta(&tx, "seq")
        .and_then(|value| value.parse::<u64>().ok())
        .unwrap_or(0);
    let mut before_lock = kept_lock.clone();
    let others = crdt::second_rows(&before_lock.assets, &doc.written());
    let mended = !others.is_empty();
    if mended {
        let rows = made_at(path, crdt::part_rows(&mut before_lock.assets, others));
        doc.mend_rows(&rows, &before_lock.files)?;
    }

    // Read these under the same write lock as the merge. Any edit committed while
    // the peer log or media was in flight must still be sent, even on a pull-only sync.
    let had_local_assets_ns = doc.has_assets_namespace();
    let heads_changed = cursor.heads_changed(&doc);
    let before = doc.names();
    let crdt_changed = doc.merge_incremental(automerge_chunks)?;
    let sides = doc.doc.get_heads();
    let mut after_lock = before_lock.clone();
    let mut lock_changed = false;
    for (sha256, file) in remote_files {
        if !super::folder::valid_sha256(sha256) || !super::folder::valid_ext(&file.ext) {
            continue;
        }
        if !after_lock.files.contains_key(sha256) {
            after_lock
                .files
                .insert(sha256.clone(), File { row: true, ..file.clone() });
            lock_changed = true;
        }
    }

    // Legacy migration / v1 envelope import: if the merged CRDT lacks `ROOT["assets"]`,
    // import local + v1 envelope `lock_assets` into Automerge once. If the CRDT already
    // gained `ROOT["assets"]` from the remote while this local DB was pre-migration, fold
    // any un-migrated local takes without overwriting CRDT state.
    let mut assets_migrated = mended;
    if !doc.has_assets_namespace() {
        let mut sources: Vec<&BTreeMap<String, Asset>> = Vec::new();
        if before_lock.assets.values().any(crdt::has_canonical_content) {
            sources.push(&before_lock.assets);
        }
        for legacy in legacy_remote_assets {
            if legacy.values().any(crdt::has_canonical_content) {
                sources.push(legacy);
            }
        }
        if !sources.is_empty() {
            assets_migrated = doc.import_legacy_assets(&sources, &after_lock.files, false)?;
        }
    } else if !had_local_assets_ns && before_lock.assets.values().any(crdt::has_canonical_content) {
        assets_migrated = doc.import_legacy_assets(&[&before_lock.assets], &after_lock.files, true)?;
    }

    let coalesced = if doc.has_assets_namespace() {
        doc.coalesce_asset_conflicts()?
    } else {
        false
    };
    let parted = doc.settle_names(&sides)?;
    let settled = doc.settle_boxes(&sides)? || parted.is_some();
    let after = doc.names();
    let held: BTreeSet<String> = after.values().map(|name| name_key(name)).collect();
    // A box whose name another has now: what mentions it is worth a look.
    let renamed: Vec<VaultRenamed> = after.iter()
        .filter_map(|(id, is)| {
            let was = before.get(id).or_else(|| parted.as_ref()?.get(id))?;
            let lost = name_key(was) != name_key(is) && held.contains(&name_key(was));
            lost.then(|| VaultRenamed { from: was.clone(), to: is.clone(), ours: before.contains_key(id) })
        })
        .collect();
    if doc.has_assets_namespace() {
        after_lock.assets = doc.project_assets(&before_lock.assets)?;
    }
    let moved_pin = doc.reconcile_take_pins(&mut after_lock)?;
    lock_changed |= kept_lock.assets != after_lock.assets;

    if crdt_changed || settled || assets_migrated || coalesced || moved_pin {
        let next_seq = seq + 1;
        save_document(&tx, path, &mut doc, None)?;
        if let Some((id, name)) = doc.identity() {
            identity_rows(&tx, &id, &name).map_err(e)?;
        }
        let mut projected = from_document(doc.clone())?;
        Arc::make_mut(&mut projected.written).in_stored_order();
        let digest = all_rows(&tx, path, &projected)?;
        rows_written(&tx, path, &projected.written, digest)?;
        tx.execute("DELETE FROM director_turns", []).map_err(e)?;
        for turn in doc.director_turns()? {
            tx.execute(
                "INSERT OR REPLACE INTO director_turns (box_id, turn_id, ord, after_id, record) VALUES (?1, ?2, ?3, ?4, ?5)",
                params![turn.box_id, turn.turn_id, turn.ord, turn.after_id, turn.record],
            )
            .map_err(e)?;
        }
        tx.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES ('seq', ?1)",
            [next_seq.to_string()],
        )
        .map_err(e)?;
    }
    if lock_changed {
        lock_written(&tx, &kept_lock, &after_lock).map_err(e)?;
    }
    if let Some(code) = project_code
        && !code.is_empty()
        && meta(&tx, "code").is_none()
    {
        tx.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES ('code', ?1)",
            [code],
        )
        .map_err(e)?;
    }
    if let Some(key) = project_key
        && !key.is_empty()
        && keys(&tx).is_empty()
    {
        tx.execute(
            "INSERT OR IGNORE INTO project_keys (key, ord) VALUES (?1, 1)",
            [key],
        )
        .map_err(e)?;
    }
    let local_deltas = doc.change_count();
    let project_code = meta(&tx, "code");
    let project_key = keys(&tx).last().cloned();
    let sync_meta = meta(&tx, "vault_sync:v1");
    let names = moved_names(&before, &after);
    let moved = if names.is_empty() { None } else { walk_renamed(&tx, names, &held).map_err(e)? };
    match moved {
        Some(moved) => follow(moved, Box::new(|| tx.commit().map_err(e)))?,
        None => tx.commit().map_err(e)?,
    }
    Ok((
        SyncDbSnapshot {
            doc,
            lock: after_lock,
            project_code,
            project_key,
            sync_meta,
            local_deltas,
        },
        heads_changed || settled || assets_migrated || coalesced || moved_pin,
        renamed,
    ))
}

/// Strips a deterministic collision suffix (`~<asset_id>`) previously appended to a live display key.
pub(super) fn base_display_key<'a>(key: &'a str, asset_id: &str) -> &'a str {
    if asset_id.is_empty() || key.contains(TOMBSTONE) {
        return key;
    }
    key.strip_suffix(asset_id)
        .and_then(|rest| rest.strip_suffix('~'))
        .unwrap_or(key)
}

/// Inserts `asset` into `map` under `preferred`, deterministically disambiguating if
/// another distinct asset temporarily or permanently shares the same display key.
pub(super) fn insert_asset_entry(
    map: &mut BTreeMap<String, Asset>,
    preferred: String,
    asset: Asset,
) {
    if !map.contains_key(&preferred) {
        map.insert(preferred, asset);
        return;
    }
    let key = if let Some((base, _)) = preferred.split_once(TOMBSTONE) {
        (1..)
            .map(|n| format!("{base}{TOMBSTONE}{n}"))
            .find(|candidate| !map.contains_key(candidate))
            .expect("a free tombstone key")
    } else {
        let base = base_display_key(&preferred, &asset.id);
        let tagged = if asset.id.is_empty() {
            format!("{base}~dup")
        } else {
            format!("{base}~{}", asset.id)
        };
        if !map.contains_key(&tagged) {
            tagged
        } else {
            (2..)
                .map(|n| format!("{tagged}~{n}"))
                .find(|candidate| !map.contains_key(candidate))
                .expect("a free disambiguated key")
        }
    };
    map.insert(key, asset);
}

/// Exclusively creates a fresh `project.db` from a synced/cloned Automerge document and lock metadata.
pub(super) fn create_from_synced(
    path: &Path,
    mut doc: crdt::Document,
    lock: &Lock,
    project_code: Option<&str>,
    project_key: Option<&str>,
    sync_meta_json: &str,
) -> Result<(), Error> {
    OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|error| {
            if error.kind() == std::io::ErrorKind::AlreadyExists {
                Error::new(
                    Kind::Conflict,
                    "project_db_exists",
                    format!(
                        "{} already exists. Keep it, and choose a new path for the database.",
                        path.display()
                    ),
                )
            } else {
                err(path, error)
            }
        })?;
    let e = |error: rusqlite::Error| sql(path, error);
    let mut conn = connect(path, false)?;
    configure(&mut conn, path, "FULL")?;
    let tx = conn
        .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)
        .map_err(e)?;
    tx.execute_batch(SCHEMA).map_err(e)?;
    tx.execute_batch(CRDT_SCHEMA).map_err(e)?;
    tx.execute_batch(TAIL).map_err(e)?;
    tx.execute_batch(super::journal::SCHEMA).map_err(e)?;
    tx.execute_batch(KEYS).map_err(e)?;
    tx.execute_batch(DIRECTOR_TURNS_SCHEMA).map_err(e)?;
    tx.execute_batch(DIRECTOR_LOOP_SCHEMA).map_err(e)?;
    tx.execute("INSERT INTO meta VALUES ('seq', '1')", [])
        .map_err(e)?;
    save_document(&tx, path, &mut doc, None)?;
    if let Some((id, name)) = doc.identity() {
        identity_rows(&tx, &id, &name).map_err(e)?;
    }
    let mut projected = from_document(doc.clone())?;
    Arc::make_mut(&mut projected.written).in_stored_order();
    let digest = all_rows(&tx, path, &projected)?;
    rows_written(&tx, path, &projected.written, digest)?;
    let mut cleaned_lock = lock.clone();
    cleaned_lock.mark_rows();
    lock_written(&tx, &Lock::default(), &cleaned_lock).map_err(e)?;
    for turn in doc.director_turns()? {
        tx.execute(
            "INSERT OR REPLACE INTO director_turns (box_id, turn_id, ord, after_id, record) VALUES (?1, ?2, ?3, ?4, ?5)",
            params![turn.box_id, turn.turn_id, turn.ord, turn.after_id, turn.record],
        )
        .map_err(e)?;
    }
    if let Some(code) = project_code
        && !code.is_empty()
    {
        tx.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES ('code', ?1)",
            [code],
        )
        .map_err(e)?;
    }
    if let Some(key) = project_key
        && !key.is_empty()
    {
        tx.execute(
            "INSERT OR IGNORE INTO project_keys (key, ord) VALUES (?1, 1)",
            [key],
        )
        .map_err(e)?;
    }
    tx.execute(
        "INSERT OR REPLACE INTO meta (key, value) VALUES ('vault_sync:v1', ?1)",
        [sync_meta_json],
    )
    .map_err(e)?;
    tx.pragma_update(None, "user_version", VERSION).map_err(e)?;
    tx.commit().map_err(e)?;
    conn.execute_batch("PRAGMA wal_checkpoint(TRUNCATE);")
        .map_err(|error| err(path, error))?;
    Ok(())
}

#[cfg(test)]
mod busy_timeout_tests {
    use super::*;

    fn busy_timeout_ms(conn: &Connection) -> i64 {
        conn.pragma_query_value(None, "busy_timeout", |row| row.get(0)).unwrap()
    }

    #[test]
    fn busy_timeout_guard_restores_wait_on_normal_drop_and_panic() {
        let conn = Connection::open_in_memory().unwrap();
        conn.busy_timeout(WAIT).unwrap();
        assert_eq!(busy_timeout_ms(&conn), WAIT.as_millis() as i64);

        {
            let guard = BusyTimeoutGuard::zero(&conn).unwrap();
            assert_eq!(busy_timeout_ms(&conn), 0);
            guard.restore().unwrap();
        }
        assert_eq!(busy_timeout_ms(&conn), WAIT.as_millis() as i64);

        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = BusyTimeoutGuard::zero(&conn).unwrap();
            assert_eq!(busy_timeout_ms(&conn), 0);
            panic!("simulated panic while busy_timeout == 0");
        }));
        assert!(panicked.is_err());
        assert_eq!(
            busy_timeout_ms(&conn),
            WAIT.as_millis() as i64,
            "BusyTimeoutGuard::drop must restore WAIT after panic"
        );
    }
}
