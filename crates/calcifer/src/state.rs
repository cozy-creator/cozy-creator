//! Calcifer's own state beside its runs, as tables of `state.db` (cl-818): the project folders it opened, your tool
//! list, Render here and independent asks. Project activity belongs to project.db. Each change is one
//! transaction; nothing is rewritten whole.
use std::path::{Path, PathBuf};

use api::calcifer::tool::ToolList;
use api::machine::ViewGone;
use rusqlite::{Connection, OptionalExtension, params};
use sha2::{Digest as _, Sha256};

use crate::project::seen::Seen;
use crate::store::{Result, Store, StoreError};

/// Made at open when absent, at the store's version: every statement names its columns.
pub(crate) const TABLES: &str = "
    CREATE TABLE IF NOT EXISTS projects (
        id TEXT PRIMARY KEY,
        path TEXT NOT NULL,
        code TEXT NOT NULL DEFAULT '',
        used_at_ms INTEGER NOT NULL DEFAULT 0,
        seen TEXT NOT NULL DEFAULT ''
    ) STRICT;
    CREATE UNIQUE INDEX IF NOT EXISTS projects_code ON projects (code) WHERE code <> '';
    CREATE TABLE IF NOT EXISTS project_keys (
        key TEXT PRIMARY KEY,
        id TEXT NOT NULL,
        current INTEGER NOT NULL DEFAULT 0
    ) STRICT;
    CREATE UNIQUE INDEX IF NOT EXISTS project_keys_current ON project_keys (id) WHERE current = 1;
    CREATE TABLE IF NOT EXISTS machine_owed (
        machine TEXT NOT NULL,
        view TEXT NOT NULL,
        folder TEXT NOT NULL,
        ended INTEGER NOT NULL DEFAULT 0,
        project TEXT NOT NULL DEFAULT '',
        PRIMARY KEY (machine, view)
    ) STRICT;
    -- Projects whose last lock ended their work while their disk refused to take that down (cl-1733): it ends there as they open next, for
    -- that lock once. By the digest of their ids, as nothing here names a locked project.
    CREATE TABLE IF NOT EXISTS ended_by_lock (project_sha256 TEXT PRIMARY KEY, lock TEXT NOT NULL) STRICT, WITHOUT ROWID;
    CREATE TABLE IF NOT EXISTS purge_due (
        project TEXT PRIMARY KEY,
        at_ms INTEGER NOT NULL
    ) STRICT;
    CREATE TABLE IF NOT EXISTS steps_done (step TEXT PRIMARY KEY) STRICT;
    -- How many deletions there were that leave no trace (`Store::erase`), and how many of them are finished. No row, as in an index from
    -- before this was kept: not known, so it's owed.
    CREATE TABLE IF NOT EXISTS erasures (
        one INTEGER PRIMARY KEY CHECK (one = 1),
        made INTEGER NOT NULL,
        done INTEGER NOT NULL
    ) STRICT;
    CREATE TABLE IF NOT EXISTS hub_listings (
        hub TEXT PRIMARY KEY,
        listing TEXT NOT NULL
    ) STRICT;
    CREATE TABLE IF NOT EXISTS tool_list (
        ord INTEGER PRIMARY KEY,
        package TEXT NOT NULL UNIQUE
    ) STRICT;
    CREATE TABLE IF NOT EXISTS tools_off (
        ord INTEGER PRIMARY KEY,
        tool TEXT NOT NULL UNIQUE
    ) STRICT;
    CREATE TABLE IF NOT EXISTS appearance (
        one INTEGER PRIMARY KEY CHECK (one = 1),
        value TEXT NOT NULL
    ) STRICT;
    CREATE TABLE IF NOT EXISTS after_steps (
        key_sha256 TEXT PRIMARY KEY,
        step TEXT NOT NULL
    ) STRICT;
    CREATE TABLE IF NOT EXISTS machine_warm (
        machine TEXT NOT NULL,
        item TEXT NOT NULL,
        PRIMARY KEY (machine, item)
    ) STRICT, WITHOUT ROWID;
    -- Calcifer's jobs once released (cl-1028), by machine ('' for its own), job type and outcome: what keeps the newest of each.
    CREATE TABLE IF NOT EXISTS ended_jobs (
        machine TEXT NOT NULL,
        task TEXT NOT NULL,
        status TEXT NOT NULL,
        number INTEGER NOT NULL,
        run TEXT NOT NULL UNIQUE,
        ended_at INTEGER NOT NULL,
        PRIMARY KEY (machine, task, status, number)
    ) STRICT, WITHOUT ROWID;";

/// A project Calcifer opened, by its id: its name, and where it last was.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct KnownProject {
    pub id: String,
    pub code: String,
    /// What its runs are named by here (cl-987); empty until it opens.
    pub key: String,
    pub name: String,
    pub path: PathBuf,
    pub used_at_ms: i64,
    pub seen: Seen,
    /// Its folder can't be seen now (`Look::Away`), as `project::indexed` says it.
    pub away: bool,
}

/// A project's keys here (cl-987): each it has or had, oldest first, and the one it goes by now.
#[derive(Clone, Debug, Default, PartialEq)]
struct Keys {
    all: Vec<String>,
    now: Option<String>,
}

impl Keys {
    fn add(&mut self, key: &str) {
        if !self.all.iter().any(|held| held == key) { self.all.push(key.to_owned()); }
    }
}

/// An encrypted project while it's unlocked: what the index holds of a plain one is only in memory of this one (`Store::unlocked`).
/// Its row is the same as when it's locked (`Store::stands_in`).
#[derive(Clone, Debug)]
pub(crate) struct Unlocked {
    id: String,
    path: String,
    code: String,
    keys: Keys,
}

fn known(row: &rusqlite::Row) -> rusqlite::Result<KnownProject> {
    let path = PathBuf::from(row.get::<_, String>(1)?);
    let name = Some(row.get::<_, String>(4)?).filter(|name| !name.is_empty());
    let name = name.unwrap_or_else(|| path.file_name().map(|name| name.to_string_lossy().into_owned()).unwrap_or_default());
    Ok(KnownProject { id: row.get(0)?, code: row.get(5)?, key: row.get::<_, Option<String>>(6)?.unwrap_or_default(), name, path, used_at_ms: row.get(2)?, seen: Seen::parse(&row.get::<_, String>(7)?), away: false })
}

/// `known`'s columns, from `projects`.
const KNOWN: &str = "SELECT id, path, used_at_ms, 0, '', code, (SELECT key FROM project_keys WHERE project_keys.id = projects.id AND current = 1), seen FROM projects";

fn project_code(conn: &Connection, unlocked: &[Unlocked], id: &str, preferred: Option<&str>, mut generate: impl FnMut() -> String) -> Result<String> {
    let existing = match unlocked.iter().find(|one| one.id == id) {
        Some(one) => Some(one.code.clone()),
        None => conn.query_row("SELECT code FROM projects WHERE id = ?1 AND code <> ''", [id], |row| row.get::<_, String>(0)).optional()?,
    };
    if let Some(code) = preferred {
        if crate::project::code::parse(code).as_deref() != Some(code) {
            return Err(StoreError::ProjectCode(format!("project {id} has an invalid public code {code:?}")));
        }
        if existing.as_deref().is_some_and(|existing| existing != code) {
            return Err(StoreError::ProjectCode(format!("project {id} already has another public code")));
        }
    }
    if let Some(code) = existing {
        return Ok(code);
    }
    for _ in 0..8 {
        let code = preferred.map(str::to_owned).unwrap_or_else(&mut generate);
        let taken: bool = conn.query_row("SELECT EXISTS (SELECT 1 FROM projects WHERE code = ?1)", [&code], |row| row.get(0))?;
        if !taken && unlocked.iter().all(|one| one.code != code) {
            return Ok(code);
        }
        if preferred.is_some() {
            return Err(StoreError::ProjectCode(format!("public code {code} already belongs to another project")));
        }
    }
    Err(StoreError::ProjectCode("could not assign a unique public project code after 8 attempts".into()))
}

#[cfg(test)]
mod project_code_tests {
    use super::*;

    #[test]
    fn collision_retries_and_kept_codes_are_checked() {
        let conn = Connection::open_in_memory().unwrap();
        conn.execute_batch(TABLES).unwrap();
        conn.execute("INSERT INTO projects (id, path, used_at_ms, code) VALUES ('old', '/old', 1, 'ABCD12345')", []).unwrap();
        let mut candidates = ["ABCD12345", "EFGH12345"].into_iter();
        assert_eq!(project_code(&conn, &[], "new", None, || candidates.next().unwrap().into()).unwrap(), "EFGH12345");
        assert!(project_code(&conn, &[], "new", Some("ABCD12345"), || unreachable!()).is_err());
        assert!(project_code(&conn, &[], "old", Some("EFGH12345"), || unreachable!()).is_err());
        assert_eq!(project_code(&conn, &[], "old", None, || unreachable!()).unwrap(), "ABCD12345");
        assert!(project_code(&conn, &[], "new", None, || "ABCD12345".into()).is_err());
    }
}

fn strings(conn: &Connection, sql: &str) -> Result<Vec<String>> {
    let mut statement = conn.prepare(sql)?;
    Ok(statement.query_map([], |r| r.get(0))?.collect::<rusqlite::Result<_>>()?)
}

/// Your tool list as it's kept: the packages you added, and the tools you took off.
fn tool_list_in(conn: &Connection) -> Result<ToolList> {
    Ok(ToolList { packages: strings(conn, "SELECT package FROM tool_list ORDER BY ord")?, without: strings(conn, "SELECT tool FROM tools_off ORDER BY ord")? })
}

/// A row's id that says nothing of its project.
fn handle(kind: &str) -> String {
    let mut bytes = [0u8; 16];
    getrandom::fill(&mut bytes).expect("the OS gives random bytes");
    format!("{kind}-{}", hex::encode(bytes))
}

/// An ask's step is kept by its key's digest, as its file was named.
fn digest(key: &str) -> String {
    hex::encode(Sha256::digest(key))
}


/// A folder as the index keys it: its components, so `/a/b/` and `/a/b` are one folder to its string compares (cl-1090: a project
/// registered with a trailing slash kept its locked handle's row beside it, and its handle named nothing).
fn folder(path: &Path) -> String {
    path.components().collect::<PathBuf>().to_string_lossy().into_owned()
}

impl Store {
    fn unlocked(&self) -> std::sync::MutexGuard<'_, Vec<Unlocked>> {
        self.unlocked.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The unlocked encrypted project that `is` says.
    fn unlocked_by(&self, is: impl Fn(&Unlocked) -> bool) -> Option<Unlocked> {
        self.unlocked().iter().find(|one| is(one)).cloned()
    }

    /// A write of project `id`'s: of an unlocked encrypted one only memory changes, one write at a time all the same, and no disk waits.
    fn write_of<T>(&self, id: &str, f: impl FnOnce(&rusqlite::Transaction) -> Result<T>) -> Result<T> {
        if self.unlocked_by(|one| one.id == id).is_some() { self.write_ephemeral(f) } else { self.write(f) }
    }

    pub(crate) fn known_project(&self, id: &str) -> Result<Option<KnownProject>> {
        let unlocked = self.unlocked_by(|one| one.id == id);
        let (by, named) = unlocked.as_ref().map_or(("id", id), |one| ("path", &one.path));
        self.read(|conn| Ok(conn.query_row(&format!("{KNOWN} WHERE {by} = ?1"), [named], known).optional()?)).map(|entry| entry.map(|entry| self.settled(self.named(entry))))
    }

    /// `entry`, a row of the index: with its id, code and key if it's an unlocked encrypted project's.
    fn named(&self, entry: KnownProject) -> KnownProject {
        match self.unlocked_by(|one| Path::new(&one.path) == entry.path) {
            Some(one) => KnownProject { id: one.id, code: one.code, key: one.keys.now.unwrap_or_default(), ..entry },
            None => entry,
        }
    }

    /// Every known project's id and folder as the index has them, with no look at the folders (`known_projects` resolves each).
    pub(crate) fn project_roots(&self) -> Result<Vec<(String, PathBuf)>> {
        self.read(|conn| {
            let mut statement = conn.prepare("SELECT id, path FROM projects")?;
            Ok(statement.query_map([], |row| Ok((row.get(0)?, PathBuf::from(row.get::<_, String>(1)?))))?.collect::<rusqlite::Result<_>>()?)
        })
    }

    /// Every known project as its row says it, with no look at the folders.
    pub(crate) fn project_rows(&self) -> Result<Vec<KnownProject>> {
        self.read(|conn| Ok(conn.prepare(KNOWN)?.query_map([], known)?.collect::<rusqlite::Result<_>>()?))
    }

    /// The project the index has in `path`, if any.
    pub(crate) fn project_in(&self, path: &Path) -> Result<Option<KnownProject>> {
        self.read(|conn| Ok(conn.query_row(&format!("{KNOWN} WHERE path = ?1"), [folder(path)], known).optional()?))
    }

    /// Project `id` was never made after all: nothing of it stays, and `was`, what the index had in its folder before, is back.
    pub(crate) fn project_unmade(&self, id: &str, was: Option<&KnownProject>) -> Result<()> {
        self.write(|tx| {
            tx.execute("DELETE FROM projects WHERE id = ?1", [id])?;
            tx.execute("DELETE FROM project_keys WHERE id = ?1", [id])?;
            if let Some(was) = was {
                tx.execute("INSERT OR IGNORE INTO projects (id, path, code, used_at_ms, seen) VALUES (?1, ?2, ?3, ?4, ?5)", params![was.id, folder(&was.path), was.code, was.used_at_ms, was.seen.spelled()])?;
            }
            Ok(())
        })
    }

    /// Each of `projects`, in its folder, was seen there so.
    pub(crate) fn projects_seen(&self, projects: &[(PathBuf, Seen)]) -> Result<()> {
        self.write_ephemeral(|tx| {
            for (path, seen) in projects { tx.execute("UPDATE projects SET seen = ?2 WHERE path = ?1", params![folder(path), seen.spelled()])?; }
            Ok(())
        })
    }

    /// When each project's deleted boxes are next due (`project::purge`), kept so a start opens only those: a project with none has
    /// nothing to purge until a box of it is deleted, or it opens (cl-1010).
    pub(crate) fn purge_due(&self) -> Result<Vec<(String, i64)>> {
        self.read(|conn| {
            let mut statement = conn.prepare("SELECT project, at_ms FROM purge_due")?;
            Ok(statement.query_map([], |row| Ok((row.get(0)?, row.get(1)?)))?.collect::<rusqlite::Result<_>>()?)
        })
    }

    /// `project`'s next due time as the purger keeps it: the time, of one the index names by its id, or none to take it out.
    pub(crate) fn keep_purge_due(&self, project: &str, at_ms: Option<i64>) -> Result<()> {
        self.write(|tx| {
            match at_ms {
                Some(at) => tx.execute("INSERT INTO purge_due (project, at_ms) SELECT ?1, ?2 WHERE EXISTS (SELECT 1 FROM projects WHERE id = ?1)
                    ON CONFLICT (project) DO UPDATE SET at_ms = ?2", params![project, at])?,
                None => tx.execute("DELETE FROM purge_due WHERE project = ?1", [project])?,
            };
            Ok(())
        })
    }

    /// Every project opened here, last used first.
    pub(crate) fn known_projects(&self) -> Result<Vec<KnownProject>> {
        let read = || self.read(|conn| {
            let mut statement = conn.prepare(&format!("{KNOWN} ORDER BY used_at_ms DESC, id"))?;
            Ok(statement.query_map([], known)?.collect::<rusqlite::Result<Vec<_>>>()?)
        }).map(|entries| entries.into_iter().map(|entry| self.named(entry)).collect::<Vec<_>>());
        let entries = read()?;
        let settled: Vec<_> = entries.iter().map(|entry| self.settled(entry.clone())).collect();
        // One that changed may have taken another's place: read again.
        if settled == entries { Ok(entries) } else { read() }
    }

    /// `entry` by its folder's real path, kept so: a folder above it that moved, a link left in its place, has the index name the
    /// folder as every request for it does. While it's unlocked, and when the index can't be written, it's as it was, which the link
    /// still finds. One encrypted no more is known by its own id again (`plain_again`).
    pub(crate) fn settled(&self, mut entry: KnownProject) -> KnownProject {
        let path = crate::project::vault::real(&entry.path);
        if path != entry.path && !crate::project::vault::unlocked(&entry.path) {
            match self.project_moved(&entry.path, &path) {
                Ok(()) => entry.path = path,
                Err(why) => tracing::warn!("a project: its folder moved, which the index couldn't keep: {why}"),
            }
        }
        crate::project::plain_again(self, &entry).unwrap_or(entry)
    }

    /// These left the index: their folders are gone, or a person took them off the list (cl-1031). Nothing of them stays (`erase`). Opened again from its folder, one registers
    /// again from its own project.db. Each with the folder that was looked for: one opened somewhere else since then stays. Answers the ids
    /// of those that left.
    pub(crate) fn projects_gone(&self, gone: &[(String, PathBuf)]) -> Result<Vec<String>> {
        let mut left = vec![];
        self.erase(|tx| {
            let mut paths = tx.prepare("SELECT path FROM projects WHERE id = ?1")?;
            for (id, was) in gone {
                let path = match self.unlocked_by(|one| one.id == *id) {
                    Some(one) => Some(one.path),
                    None => paths.query_row([id], |row| row.get::<_, String>(0)).optional()?,
                };
                if path.as_ref().is_some_and(|path| folder(Path::new(path)) != folder(was)) { continue; }
                left.push(id.clone());
                let Some(path) = path else { continue };
                tx.execute("DELETE FROM projects WHERE id = ?1 OR path = ?2", params![id, path])?;
                tx.execute("DELETE FROM project_keys WHERE id = ?1", [id])?;
                tx.execute("DELETE FROM purge_due WHERE project = ?1", [id])?;
            }
            Ok(())
        })?;
        self.unlocked().retain(|one| !left.contains(&one.id));
        Ok(left)
    }

    /// `id`, called `name`, in `path`, opened at `used_at_ms` (none: when it was last, or now if it's new here); whether it was walking stands.
    /// The index holds nothing of an encrypted one but its folder (`stands_in`).
    pub(crate) fn project_opened(&self, id: &str, _name: &str, path: &Path, used_at_ms: Option<i64>, preferred: Option<&str>) -> Result<String> {
        self.project_opened_while(id, path, used_at_ms, preferred, &|| true)
    }

    /// [`project_opened`](Self::project_opened), if `still` says that what was opened is in `path`: one that was moved meanwhile may have been
    /// opened where it is now, and its old folder never takes that one's place. Asked with the index's turn held, so no such open comes between.
    pub(crate) fn project_opened_while(&self, id: &str, path: &Path, used_at_ms: Option<i64>, preferred: Option<&str>, still: &dyn Fn() -> bool) -> Result<String> {
        // Before anything else: a folder that's gone isn't encrypted either, and would be kept as a plain one's.
        if !still() { return Err(StoreError::ProjectMoved); }
        if crate::project::vault::encrypted(path) { return self.unlocked_opened(id, folder(path), used_at_ms, preferred); }
        let path = folder(path);
        // Already so, as at nearly every open: read, the writer untouched (cl-1010: each open wrote it, and waited on whatever held the writer).
        let kept = self.read(|conn| {
            let kept = conn.query_row(
                "SELECT code FROM projects WHERE id = ?1 AND path = ?2 AND code <> ''
                   AND NOT EXISTS (SELECT 1 FROM projects WHERE path = ?2 AND id <> ?1)",
                params![id, path],
                |row| row.get::<_, String>(0),
            );
            Ok(kept.optional()?)
        })?;
        // Its use, when it's one, is `project_used`'s, off the open's path.
        if let Some(code) = kept.filter(|code| preferred.is_none_or(|preferred| preferred == code)) {
            return Ok(code);
        }
        let seen = Seen::of(Path::new(&path)).spelled();
        self.write(|tx| {
            if !still() { return Err(StoreError::ProjectMoved); }
            self.unlocked().retain(|one| one.id != id && one.path != path);
            // What stood in for it there while it was encrypted was this project: its last use stays.
            let was: i64 = tx.query_row("SELECT COALESCE(MAX(used_at_ms), 0) FROM projects WHERE id = ?1 OR path = ?2", params![id, path], |row| row.get(0))?;
            tx.execute("DELETE FROM projects WHERE path = ?2 AND id <> ?1", params![id, path])?;
            let code = project_code(tx, &self.unlocked(), id, preferred, crate::project::code::generate)?;
            tx.execute("INSERT INTO projects (id, path, code, used_at_ms, seen) VALUES (?1, ?2, ?3, ?4, ?5)
                ON CONFLICT(id) DO UPDATE SET path = excluded.path, code = excluded.code, used_at_ms = excluded.used_at_ms, seen = excluded.seen",
                params![id, path, code, used_at_ms.unwrap_or(was).max(was), seen])?;
            Ok(code)
        })
    }

    /// The encrypted project `id` in `path`, unlocked: from here on memory names it, by what the index held of it if it was plain.
    fn unlocked_opened(&self, id: &str, path: String, used_at_ms: Option<i64>, preferred: Option<&str>) -> Result<String> {
        let kept = self.unlocked_by(|one| one.id == id && one.path == path).map(|one| one.code);
        if let Some(code) = kept.filter(|code| preferred.is_none_or(|preferred| preferred == code)) {
            return Ok(code);
        }
        let code = self.write_ephemeral(|tx| {
            let keys = self.keys(tx, id)?;
            let mut unlocked = self.unlocked();
            let code = project_code(tx, &unlocked, id, preferred, || crate::project::code::derived(id))?;
            unlocked.retain(|one| one.id != id && one.path != path);
            unlocked.push(Unlocked { id: id.to_owned(), path: path.clone(), code: code.clone(), keys });
            Ok(code)
        })?;
        // Not registered if the index can't be written: its next open tries again.
        self.stands_in(id, &path, used_at_ms).inspect_err(|_| self.unlocked().retain(|one| one.id != id))?;
        Ok(code)
    }

    /// Encrypted project `id` in `path` has one row here, locked or not (cl-984): a handle that says nothing and its folder, so a list
    /// offers Unlock. What the index held of it as a plain project goes (`erase`). The handle never leaves Calcifer: a locked project
    /// is listed by its keybag's id and code (cl-1171).
    fn stands_in(&self, id: &str, path: &str, used_at_ms: Option<i64>) -> Result<()> {
        let (there, named): (bool, bool) = self.read(|conn| {
            Ok(conn.query_row(
                "SELECT (SELECT COUNT(*) FROM projects WHERE path = ?2 AND id GLOB 'locked-*') = 1,
                    EXISTS (SELECT 1 FROM projects WHERE (id = ?1 OR path = ?2) AND id NOT GLOB 'locked-*')
                    OR EXISTS (SELECT 1 FROM project_keys WHERE id = ?1) OR EXISTS (SELECT 1 FROM purge_due WHERE project = ?1)",
                [id, path],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )?)
        })?;
        if there && !named { return Ok(()); }
        let seen = Seen::of(Path::new(path));
        let replaced = |tx: &rusqlite::Transaction| {
            // When it was last used stays, so the list keeps its place.
            let was: i64 = tx.query_row("SELECT COALESCE(MAX(used_at_ms), 0) FROM projects WHERE id = ?1 OR path = ?2", [id, path], |row| row.get(0))?;
            // Away as it locks: as it was last seen.
            let seen = match seen == Seen::default() {
                true => tx.query_row("SELECT seen FROM projects WHERE path = ?1", [path], |row| row.get(0)).optional()?.unwrap_or_default(),
                false => seen.spelled(),
            };
            tx.execute("DELETE FROM projects WHERE id = ?1 OR path = ?2", [id, path])?;
            tx.execute("DELETE FROM project_keys WHERE id = ?1", [id])?;
            tx.execute("DELETE FROM purge_due WHERE project = ?1", [id])?;
            tx.execute("INSERT INTO projects (id, path, code, used_at_ms, seen) VALUES (?1, ?2, '', ?3, ?4)", params![handle("locked"), path, used_at_ms.unwrap_or(was).max(was), seen])?;
            Ok(())
        };
        if named { self.erase(replaced) } else { self.write(replaced) }
    }

    /// Project `from`'s folder is `to` now (cl-1097): renamed, it's the same project, its row and its time where they were.
    pub(crate) fn project_moved(&self, from: &Path, to: &Path) -> Result<()> {
        let (from, to) = (folder(from), folder(to));
        let seen = Seen::of(Path::new(&to)).spelled();
        self.write(|tx| {
            // An encrypted project's stand-in says only where it is, which the row there says already. Any other row goes through `erase`.
            tx.execute("DELETE FROM projects WHERE path = ?1 AND ?1 <> ?2 AND id GLOB 'locked-*' AND EXISTS (SELECT 1 FROM projects WHERE path = ?2)", params![from, to])?;
            tx.execute("UPDATE projects SET path = ?2, seen = ?3 WHERE path = ?1", params![from, to, seen])?;
            Ok(())
        })
    }

    /// How the page looks everywhere (cl-1097); none until it's set here.
    pub(crate) fn appearance(&self) -> Result<Option<api::calcifer::Appearance>> {
        let kept: Option<String> = self.read(|conn| Ok(conn.query_row("SELECT value FROM appearance WHERE one = 1", [], |row| row.get(0)).optional()?))?;
        Ok(kept.and_then(|kept| serde_json::from_str(&kept).ok()))
    }

    pub(crate) fn set_appearance(&self, appearance: &api::calcifer::Appearance) -> Result<()> {
        let value = serde_json::to_string(appearance).expect("an appearance serializes");
        self.write(|tx| Ok(tx.execute("INSERT INTO appearance (one, value) VALUES (1, ?1) ON CONFLICT (one) DO UPDATE SET value = excluded.value", [value]).map(drop)?))
    }

    /// Project `id` used now: a page shows it. Reconstructible MRU timestamp, so no synchronous fsync.
    pub(crate) fn project_used(&self, id: &str, at_ms: i64) -> Result<()> {
        let folder = self.unlocked_by(|one| one.id == id).map(|one| one.path);
        self.write_ephemeral(|tx| Ok(tx.execute("UPDATE projects SET used_at_ms = MAX(used_at_ms, ?2) WHERE id = ?1 OR path = ?3", params![id, at_ms, folder]).map(drop)?))
    }

    /// The key project `id`, in `path`, goes by here (cl-987), given `held`, the keys its project.db keeps, its key now last: that one
    /// when no other project here has it, else the one this index gave it, else the first free of `proposed` that no other folder here
    /// proposes first by its name, a locked one's too (`key::name_key`): a run's `KEY-N` never reads as another project's (cl-1075).
    /// `review`: a key it holds that another folder's name proposes first, and none of `own` (its own name's and folder's), goes, with
    /// every key it had: true. Each other held key free here names it too.
    pub(crate) fn project_keyed(&self, id: &str, path: &Path, held: &[String], own: &[String], review: bool, proposed: impl Iterator<Item = String> + Clone) -> Result<(String, bool)> {
        let others = |conn: &Connection| -> Result<std::collections::HashSet<String>> {
            let mut statement = conn.prepare("SELECT path FROM projects WHERE id <> ?1")?;
            let paths = statement.query_map([id], |row| row.get::<_, String>(0))?.collect::<rusqlite::Result<Vec<_>>>()?;
            Ok(paths.iter().map(Path::new).filter(|other| *other != path)
                .filter_map(Path::file_name).map(|folder| crate::project::key::name_key(&folder.to_string_lossy()))
                .filter(|key| !own.contains(key)).collect())
        };
        let settled = |conn: &Connection| -> Result<(Keys, String, bool)> {
            let mut keys = self.keys(conn, id)?;
            let goes = if review { others(conn)? } else { Default::default() };
            for key in held.iter().filter(|key| api::calcifer::project::key(key).as_ref() == Some(*key) && !goes.contains(*key)) {
                if self.key_free(conn, id, key)? { keys.add(key); }
            }
            let wanted = match held.last() {
                Some(key) if keys.all.contains(key) => Some(key.clone()),
                _ => keys.now.clone().filter(|key| self.key_free(conn, id, key).unwrap_or(false)),
            };
            let rekeyed = wanted.iter().chain(held.last()).any(|key| goes.contains(key));
            if rekeyed { keys = Keys::default(); }
            let key = match wanted.filter(|_| !rekeyed) {
                Some(key) => key,
                None => {
                    let (others, mut proposed) = (others(conn)?, proposed.clone());
                    loop {
                        let key = proposed.next().ok_or_else(|| StoreError::ProjectKey("no free project key".into()))?;
                        if !others.contains(&key) && self.key_free(conn, id, &key)? { break key; }
                    }
                }
            };
            keys.add(&key);
            keys.now = Some(key.clone());
            Ok((keys, key, rekeyed))
        };
        // Already so, as at nearly every open: read, the writer untouched (cl-1010).
        let kept = self.read(|conn| {
            let (keys, key, rekeyed) = settled(conn)?;
            Ok((keys == self.keys(conn, id)?).then_some((key, rekeyed)))
        })?;
        if let Some(kept) = kept { return Ok(kept); }
        self.write_of(id, |tx| {
            let (keys, key, rekeyed) = settled(tx)?;
            self.keep_keys(tx, id, keys)?;
            Ok((key, rekeyed))
        })
    }

    /// Whether project `id` may take `key` here: no reserved key, and none another project this index knows has, now or before (cl-987).
    /// A key of a project the index let go of is free.
    fn key_free(&self, conn: &Connection, id: &str, key: &str) -> Result<bool> {
        if api::calcifer::project::RESERVED_KEYS.contains(&key) { return Ok(false); }
        let taken: bool = conn.query_row("SELECT EXISTS (SELECT 1 FROM project_keys JOIN projects ON projects.id = project_keys.id
            WHERE key = ?1 AND project_keys.id <> ?2)", [key, id], |row| row.get(0))?;
        Ok(!taken && self.unlocked_by(|one| one.id != id && one.keys.all.iter().any(|held| held == key)).is_none())
    }

    fn keys(&self, conn: &Connection, id: &str) -> Result<Keys> {
        if let Some(one) = self.unlocked_by(|one| one.id == id) { return Ok(one.keys); }
        let mut statement = conn.prepare("SELECT key, current FROM project_keys WHERE id = ?1 ORDER BY rowid")?;
        let rows = statement.query_map([id], |row| Ok((row.get(0)?, row.get(1)?)))?.collect::<rusqlite::Result<Vec<(String, bool)>>>()?;
        let now = rows.iter().find(|(_, now)| *now).map(|(key, _)| key.clone());
        Ok(Keys { all: rows.into_iter().map(|(key, _)| key).collect(), now })
    }

    /// Project `id`'s keys are `keys` now, kept in the index only of one it names by its id: never of an encrypted one that just locked.
    fn keep_keys(&self, tx: &Connection, id: &str, keys: Keys) -> Result<()> {
        if let Some(one) = self.unlocked().iter_mut().find(|one| one.id == id) {
            one.keys = keys;
            return Ok(());
        }
        tx.execute("DELETE FROM project_keys WHERE id = ?1", [id])?;
        for key in &keys.all {
            tx.execute("INSERT OR REPLACE INTO project_keys (key, id, current) SELECT ?1, ?2, ?3 WHERE EXISTS (SELECT 1 FROM projects WHERE id = ?2)", params![key, id, keys.now.as_ref() == Some(key)])?;
        }
        Ok(())
    }

    /// Project `id`'s key is `key` now (cl-987); the one it had names it still. Refused when another project here has or had it.
    pub(crate) fn project_key_changed(&self, id: &str, key: &str) -> Result<()> {
        self.write_of(id, |tx| {
            if api::calcifer::project::RESERVED_KEYS.contains(&key) {
                return Err(StoreError::ProjectKey(format!("{key} is Calcifer's own: its runs are {key}-N")));
            }
            if !self.key_free(tx, id, key)? {
                return Err(StoreError::ProjectKey(format!("another project on this computer has the key {key}")));
            }
            let mut keys = self.keys(tx, id)?;
            keys.add(key);
            keys.now = Some(key.to_owned());
            self.keep_keys(tx, id, keys)
        })
    }

    /// The project `key` names here, now or before (cl-987): none of a locked one.
    pub(crate) fn key_owner(&self, key: &str) -> Result<Option<String>> {
        if let Some(one) = self.unlocked_by(|one| one.keys.all.iter().any(|held| held == key)) {
            return Ok((!crate::project::vault::locked_now(Path::new(&one.path))).then_some(one.id));
        }
        let owner: Option<(String, String)> = self.read(|conn| Ok(conn.query_row("SELECT projects.id, path FROM project_keys JOIN projects ON projects.id = project_keys.id WHERE key = ?1",
            [key], |row| Ok((row.get(0)?, row.get(1)?))).optional()?))?;
        Ok(owner.filter(|(_, path)| !crate::project::vault::locked_now(Path::new(path))).map(|(id, _)| id))
    }

    /// The keys project `id` had here, which name it still: oldest first.
    pub(crate) fn former_keys(&self, id: &str) -> Result<Vec<String>> {
        let keys = self.read(|conn| self.keys(conn, id))?;
        Ok(keys.all.into_iter().filter(|key| keys.now.as_ref() != Some(key)).collect())
    }

    /// The project in `path` by its id, if Calcifer knows more of it than its folder: open, or by its row from before it was encrypted.
    pub(crate) fn known_in(&self, path: &Path) -> Result<Option<String>> {
        let path = folder(path);
        if let Some(open) = self.unlocked_by(|one| one.path == path) { return Ok(Some(open.id)); }
        self.read(|conn| Ok(conn.query_row("SELECT id FROM projects WHERE path = ?1 AND id NOT GLOB 'locked-*'", [&path], |row| row.get(0)).optional()?))
    }

    /// Calcifer has encrypted project `id` in `path` open no more, locked or not yet (cl-1595): it knows only its folder (`stands_in`),
    /// and its KEY-N is unknown here (cl-987). Unlocking opens it, which registers it again from its own project.db.
    pub(crate) fn project_locked(&self, id: &str, path: &Path) -> Result<()> {
        let path = folder(path);
        let was = self.unlocked_by(|one| one.id == id && one.path != path);
        self.unlocked().retain(|one| one.id != id && one.path != path);
        if let Some(was) = was { self.project_moved(Path::new(&was.path), Path::new(&path))?; }
        self.stands_in(id, &path, None)
    }

    /// A machine's clean-up a lock owes (cl-1064): the lock couldn't reach `machine`, so what it held of `gone`'s project at `folder`,
    /// mounted at its view (a path new at each unlock), is cancelled and retired when it next answers. Nothing else of the project.
    pub(crate) fn owe(&self, machine: &str, gone: &ViewGone, folder: &Path, ended: u32) -> Result<()> {
        self.write(|tx| {
            tx.execute("INSERT OR REPLACE INTO machine_owed (machine, view, folder, ended, project) VALUES (?1, ?2, ?3, ?4, ?5)", params![machine, gone.view.to_string_lossy(), folder.to_string_lossy(), ended, gone.project])?;
            Ok(())
        })
    }

    /// What `machine` is owed: each view and its project's folder.
    pub(crate) fn owed_to(&self, machine: &str) -> Result<Vec<(ViewGone, PathBuf)>> {
        self.read(|conn| {
            let mut statement = conn.prepare("SELECT view, folder, project FROM machine_owed WHERE machine = ?1 ORDER BY view")?;
            let rows = statement.query_map([machine], |row| Ok((ViewGone { project: row.get(2)?, view: row.get::<_, String>(0)?.into() }, PathBuf::from(row.get::<_, String>(1)?))))?;
            Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
        })
    }

    /// `machine` did the clean-up owed for `view`.
    pub(crate) fn paid(&self, machine: &str, view: &Path) -> Result<()> {
        self.erase(|tx| Ok(tx.execute("DELETE FROM machine_owed WHERE machine = ?1 AND view = ?2", params![machine, view.to_string_lossy()]).map(drop)?))
    }

    /// `project`'s lock, called `lock`, ended its work, which its own database couldn't take (cl-1733).
    pub(crate) fn ended_by_lock(&self, project: &str, lock: &str) -> Result<()> {
        self.write(|tx| tx.execute("INSERT OR REPLACE INTO ended_by_lock (project_sha256, lock) VALUES (?1, ?2)", [&digest(project), lock]).map(drop).map_err(Into::into))
    }

    /// The lock that `project`'s database has yet to take that down of.
    pub(crate) fn lock_owes(&self, project: &str) -> Result<Option<String>> {
        self.read(|conn| Ok(conn.query_row("SELECT lock FROM ended_by_lock WHERE project_sha256 = ?1", [digest(project)], |row| row.get(0)).optional()?))
    }

    /// It has.
    pub(crate) fn lock_paid(&self, project: &str) -> Result<()> {
        self.erase(|tx| tx.execute("DELETE FROM ended_by_lock WHERE project_sha256 = ?1", [digest(project)]).map(drop).map_err(Into::into))
    }

    /// Whether each project is being walked, which the next start walks again.

    /// Each Hub's last listing of this account's rentals, as Calcifer last read it (cl-1010): a start answers it at once.
    pub(crate) fn hub_listings(&self) -> Result<Vec<(String, String)>> {
        self.read(|conn| {
            let mut statement = conn.prepare("SELECT hub, listing FROM hub_listings")?;
            let rows = statement.query_map([], |row| Ok((row.get(0)?, row.get(1)?)))?;
            Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
        })
    }

    /// Keeps each Hub's last listing in place of what was kept: a Hub not among them is forgotten.
    pub(crate) fn keep_hub_listings(&self, listings: &[(String, String)]) -> Result<()> {
        self.write(|tx| {
            tx.execute("DELETE FROM hub_listings", [])?;
            for (hub, listing) in listings {
                tx.execute("INSERT INTO hub_listings (hub, listing) VALUES (?1, ?2)
                    ON CONFLICT (hub) DO UPDATE SET listing = excluded.listing", [hub, listing])?;
            }
            Ok(())
        })
    }

    /// Legacy tool list (retired; kept for SQLite schema compatibility).
    #[allow(dead_code)]
    pub(crate) fn tool_list(&self) -> Result<ToolList> {
        self.read(tool_list_in)
    }

    /// Legacy tool list mutation (retired; kept for SQLite schema compatibility).
    #[allow(dead_code)]
    pub(crate) fn change_tool_list(&self, add: Option<(&str, &str)>, off: &[String]) -> Result<ToolList> {
        self.write(|tx| {
            if let Some((package, prefix)) = add {
                tx.execute("DELETE FROM tools_off WHERE substr(tool, 1, length(?1)) = ?1", [prefix])?;
                tx.execute("INSERT OR IGNORE INTO tool_list (package) VALUES (?1)", [package])?;
            }
            for tool in off {
                tx.execute("INSERT OR IGNORE INTO tools_off (tool) VALUES (?1)", [tool])?;
            }
            tool_list_in(tx)
        })
    }
}

