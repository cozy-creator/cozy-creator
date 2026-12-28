//! What planning a run leaves for the next one: its plan, which plan a request came to, and what the Hub answered to a name. That of runs
//! outside any project is in the machine's journal, a project's in its own `objects.sqlite3` (`Engine::planned`). What's planned ahead of a
//! run (`ahead`) is kept in memory only. An encrypted project, which has its own packages in it, has their installations there too.
use rusqlite::{params, types::Type, Connection, Error, OptionalExtension, Result, Row};

use crate::journal::{Installation, Preparation};

pub(crate) const TABLES: &str = "CREATE TABLE IF NOT EXISTS installations(actor TEXT NOT NULL,alias TEXT NOT NULL,record TEXT NOT NULL,PRIMARY KEY(actor,alias));
    CREATE TABLE IF NOT EXISTS preparations(actor TEXT NOT NULL,id TEXT NOT NULL,record TEXT NOT NULL,PRIMARY KEY(actor,id));
    CREATE TABLE IF NOT EXISTS resolutions(actor TEXT NOT NULL,key TEXT NOT NULL,package TEXT NOT NULL,preparation TEXT NOT NULL,PRIMARY KEY(actor,key));
    CREATE TABLE IF NOT EXISTS held_names(name TEXT PRIMARY KEY,named TEXT NOT NULL,read_ms INTEGER NOT NULL);";

/// A project keeps the plans of this many requests, those planned last (`clear`).
pub(crate) const KEPT: i64 = 32;

/// What `name` read as, and when.
pub(crate) fn named(at: &Connection, name: &str) -> Result<Option<(String, i64)>> {
    at.query_row("SELECT named,read_ms FROM held_names WHERE name=?1", [name], |row| Ok((row.get(0)?, row.get(1)?))).optional()
}
/// `name` as read now.
pub(crate) fn bind_named(at: &Connection, name: &str, named: &str) -> Result<()> {
    let now = crate::machine::lifecycle::now_ms();
    at.execute("INSERT OR REPLACE INTO held_names(name,named,read_ms) VALUES(?1,?2,?3)", params![name, named, now]).map(drop)
}

/// The checkpoints a Hub served here to no sign-in, by the checksums of their trees alone, as the model store has them anyway. It's the
/// machine's, for an encrypted project's runs too: it says nothing of who read one or when, and has no order of its own that would.
pub(crate) const PUBLIC_TABLE: &str = "CREATE TABLE IF NOT EXISTS public_checkpoints(tree TEXT PRIMARY KEY) WITHOUT ROWID;";

/// The plan that `actor`'s request `key` came to.
pub(crate) fn resolution(at: &Connection, actor: &str, key: &str) -> Result<Option<String>> {
    at.query_row("SELECT preparation FROM resolutions WHERE actor=?1 AND key=?2", [actor, key], |row| row.get(0)).optional()
}
pub(crate) fn bind_resolution(at: &Connection, actor: &str, key: &str, package: &str, plan: &str) -> Result<()> {
    at.execute("INSERT OR REPLACE INTO resolutions(actor,key,package,preparation) VALUES(?1,?2,?3,?4)", [actor, key, package, plan]).map(drop)
}

fn read<T: serde::de::DeserializeOwned>(row: &Row<'_>) -> Result<T> {
    // Says nothing of what's in it.
    serde_json::from_str(&row.get::<_, String>(0)?).map_err(|_| Error::InvalidColumnType(0, "record".into(), Type::Text))
}
pub(crate) fn plan(at: &Connection, actor: &str, id: &str) -> Result<Option<Preparation>> {
    at.query_row("SELECT record FROM preparations WHERE actor=?1 AND id=?2", [actor, id], read).optional()
}
/// Every plan `actor` has of `installation`.
pub(crate) fn all(at: &Connection, actor: &str, installation: &str) -> Result<Vec<Preparation>> {
    let mut find = at.prepare("SELECT record FROM preparations WHERE actor=?1 AND json_extract(record,'$.installation')=?2")?;
    let found = readable(find.query_map([actor, installation], read)?);
    found
}
fn readable<T>(rows: impl Iterator<Item = Result<T>>) -> Result<Vec<T>> {
    let mut found = vec![];
    for row in rows {
        match row {
            Err(Error::InvalidColumnType(..)) => tracing::warn!("a plan or an installation that was kept can't be read"),
            row => found.push(row?),
        }
    }
    Ok(found)
}
pub(crate) fn bind(at: &Connection, plan: &Preparation) -> Result<()> {
    let record = serde_json::to_string(plan).map_err(|error| Error::ToSqlConversionFailure(error.into()))?;
    let there = at.query_row("SELECT record=?3 FROM preparations WHERE actor=?1 AND id=?2", [&plan.actor, &plan.id, &record], |row| row.get(0));
    if there.optional()? != Some(true) {
        at.execute("INSERT OR REPLACE INTO preparations(actor,id,record) VALUES(?1,?2,?3)", [&plan.actor, &plan.id, &record])?;
    }
    Ok(())
}

/// `actor`'s plans of `installation` go, and what requests came to them.
pub(crate) fn forget(at: &Connection, actor: &str, installation: &str) -> Result<()> {
    at.execute(
        "DELETE FROM resolutions WHERE actor=?1 AND preparation IN
            (SELECT id FROM preparations WHERE actor=?1 AND json_extract(record,'$.installation')=?2)",
        [actor, installation],
    )?;
    at.execute("DELETE FROM preparations WHERE actor=?1 AND json_extract(record,'$.installation')=?2", [actor, installation]).map(drop)
}

/// An encrypted project's own package that `actor` installed.
pub(crate) fn installation(at: &Connection, actor: &str, alias: &str) -> Result<Option<Installation>> {
    at.query_row("SELECT record FROM installations WHERE actor=?1 AND alias=?2", [actor, alias], read).optional()
}
pub(crate) fn installations(at: &Connection, actor: &str) -> Result<Vec<Installation>> {
    let mut find = at.prepare("SELECT record FROM installations WHERE actor=?1")?;
    let found = readable(find.query_map([actor], read)?);
    found
}
/// Every generation the project installed.
pub(crate) fn generations(at: &Connection) -> Result<Vec<String>> {
    let mut find = at.prepare("SELECT json_extract(record,'$.generation') FROM installations")?;
    let found = find.query_map([], |row| row.get(0))?.collect();
    found
}
pub(crate) fn install(at: &Connection, record: &Installation) -> Result<()> {
    let was = installation(at, &record.actor, &record.alias);
    if was.map_or(true, |was| was.is_some_and(|was| record.replaces(&was))) {
        forget(at, &record.actor, &record.alias)?;
    }
    let text = serde_json::to_string(record).map_err(|error| Error::ToSqlConversionFailure(error.into()))?;
    at.execute("INSERT OR REPLACE INTO installations(actor,alias,record) VALUES(?1,?2,?3)", [&record.actor, &record.alias, &text]).map(drop)
}
pub(crate) fn uninstall(at: &Connection, actor: &str, alias: &str) -> Result<()> {
    forget(at, actor, alias)?;
    at.execute("DELETE FROM installations WHERE actor=?1 AND alias=?2", [actor, alias]).map(drop)
}

/// A project without an unfinished run keeps the plans of its last `KEPT` requests: no other is of use to anybody. Nor is what an earlier
/// build kept here for the machine's journal.
pub(crate) fn clear(project: &Connection) -> Result<()> {
    project.execute("DELETE FROM resolutions WHERE rowid NOT IN (SELECT rowid FROM resolutions ORDER BY rowid DESC LIMIT ?1)", [KEPT])?;
    project.execute_batch(
        "DELETE FROM preparations WHERE NOT EXISTS (SELECT 1 FROM resolutions AS came WHERE came.actor=preparations.actor AND came.preparation=preparations.id);
         DELETE FROM held_names WHERE substr(name,1,11)='[\"warnings\"' AND name NOT IN (SELECT json_array('warnings',key) FROM resolutions);
         DELETE FROM payloads WHERE context>='named:' AND context<'named;';
         DELETE FROM payloads WHERE context>='preparation:' AND context<'preparation;';
         DELETE FROM payloads WHERE context>='resolution:' AND context<'resolution;';",
    )
}
