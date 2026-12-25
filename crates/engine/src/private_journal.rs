//! A project's journal payloads. Only a verified project's own database receives their bytes (`project_objects::Records`); the
//! machine journal keeps opaque references and the public scheduling projection. A payload is written once, under a new name, and
//! is on disk before a durable journal commit names it. A routine commit (`Engine::with_journal_coalesced`) flushes neither: a
//! power loss may keep its row and lose its payload, which then reads as not found.
use std::{
    fs, io,
    path::{Path, PathBuf},
};

use api::machine::LocalPrivateStorage;
use base64::{Engine as _, engine::general_purpose::STANDARD};
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};

const PREFIX: &[u8] = b"cozy-private-blob:1:";

#[derive(Serialize, Deserialize)]
struct Reference {
    format: u32,
    storage: LocalPrivateStorage,
    context: String,
    file: String,
}

fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "private journal reference or content is invalid")
}
fn lost() -> io::Error {
    io::Error::new(io::ErrorKind::NotFound, "private journal payload is missing: lost with the power, or its earlier file couldn't be read")
}
fn failed(error: rusqlite::Error) -> io::Error {
    crate::journal::said_of("private journal", &crate::journal::db_error(error))
}

fn reference(value: &[u8]) -> io::Result<Option<Reference>> {
    let Some(encoded) = value.strip_prefix(PREFIX) else { return Ok(None) };
    let reference: Reference = serde_json::from_slice(encoded).map_err(|_| invalid())?;
    if reference.format != 1 {
        return Err(invalid());
    }
    Ok(Some(reference))
}

pub(crate) fn scope(value: &[u8]) -> io::Result<Option<LocalPrivateStorage>> {
    Ok(reference(value)?.map(|reference| reference.storage))
}

pub(crate) fn read_scoped(context: &str, value: &[u8]) -> io::Result<Vec<u8>> {
    if let Some(scope) = scope(value)? {
        if crate::private_io::current()
            .as_ref()
            .is_none_or(|current| current.project_id != scope.project_id)
        {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "private journal is outside this request's workspace",
            ));
        }
    }
    read(context, value, false)
}

pub(crate) fn write(scope: Option<&LocalPrivateStorage>, context: &str, value: &[u8]) -> io::Result<Vec<u8>> {
    let Some(scope) = scope else { return Ok(value.to_vec()) };
    let file = format!("{}.blob", crate::uuid::simple());
    crate::project_objects::on(scope, |project| {
        project
            .prepare("INSERT INTO payloads(id,context,body) VALUES(?1,?2,?3)")
            .and_then(|mut insert| insert.execute(params![file, context, value]))
            .map_err(failed)
    })?;
    crate::project_objects::wrote(scope, &file);
    let mut encoded = PREFIX.to_vec();
    serde_json::to_writer(&mut encoded, &Reference { format: 1, storage: scope.clone(), context: context.into(), file })?;
    Ok(encoded)
}

pub(crate) fn read(context: &str, value: &[u8], required: bool) -> io::Result<Vec<u8>> {
    if !required && !value.starts_with(PREFIX) {
        return Ok(value.to_vec());
    }
    let reference = named(context, value)?;
    crate::project_objects::on(&reference.storage, |project| payload(project, &reference))?
        .ok_or_else(lost)
}

/// The payload `value` names, or, when a power loss took it, the newest kept under the same context; whether it is the one named.
pub(crate) fn newest(context: &str, value: &[u8]) -> io::Result<(Vec<u8>, bool)> {
    let reference = named(context, value)?;
    crate::project_objects::on(&reference.storage, |project| {
        if let Some(body) = payload(project, &reference)? {
            return Ok((body, true));
        }
        project
            .query_row("SELECT body FROM payloads WHERE context=?1 ORDER BY sequence DESC LIMIT 1", [context], |row| row.get(0))
            .optional()
            .map_err(failed)?
            .map(|body| (body, false))
            .ok_or_else(lost)
    })
}

fn named(context: &str, value: &[u8]) -> io::Result<Reference> {
    reference(value)?.filter(|reference| reference.context == context && reference.storage.generation != 0).ok_or_else(invalid)
}

fn payload(project: &Connection, reference: &Reference) -> io::Result<Option<Vec<u8>>> {
    project
        .prepare("SELECT body FROM payloads WHERE id=?1 AND context=?2")
        .and_then(|mut find| find.query_row(params![reference.file, reference.context], |row| row.get(0)).optional())
        .map_err(failed)
}

/// An earlier build kept each payload in a file of its own, `journal/<id>.blob`: they move in, once. One that can't be read or
/// decoded stays where it is, and costs only the record that names it.
pub(crate) fn adopt_files(project: &mut Connection, area: &Path) -> io::Result<()> {
    let began = std::time::Instant::now();
    let journal = area.join("journal");
    let files = match earlier_files(&journal) {
        Ok(files) => files,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(error) => {
            tracing::warn!("a project's earlier journal stays as it is, and the runs it kept can't be read: {}", error.kind());
            return Ok(());
        }
    };
    let mut moved = vec![];
    let tx = project.transaction().map_err(failed)?;
    // Before all that was written here, which is newer, whenever a file moves in.
    let mut sequence: i64 = tx.query_row("SELECT COALESCE(MIN(sequence),1) FROM payloads", [], |row| row.get(0)).map_err(failed)?;
    for path in files {
        match earlier_payload(&path) {
            Ok((context, body)) => {
                sequence -= 1;
                tx.execute(
                    "INSERT OR IGNORE INTO payloads(sequence,id,context,body) VALUES(?1,?2,?3,?4)",
                    params![sequence, path.file_name().unwrap_or_default().to_string_lossy(), context, body],
                )
                .map_err(failed)?;
                moved.push(path);
            }
            Err(error) => tracing::warn!("a project's earlier journal file stays where it is, and the run it was of may not be readable: {}", error.kind()),
        }
    }
    tx.commit().map_err(failed)?;
    // On disk before their files go; else they stay, and move in again the next time.
    let busy: i64 = project.query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |row| row.get(0)).map_err(failed)?;
    if busy != 0 || moved.is_empty() {
        return Ok(());
    }
    for path in &moved {
        if let Err(error) = fs::remove_file(path) {
            tracing::warn!("a project's earlier journal file moved in, and couldn't be removed: {}", error.kind());
        }
    }
    // Only when nothing stays in it.
    let _ = fs::remove_dir(&journal);
    tracing::info!("{} of a project's earlier journal files moved into its database in {} ms", moved.len(), began.elapsed().as_millis());
    Ok(())
}

/// The files `journal` holds, the last written first.
fn earlier_files(journal: &Path) -> io::Result<Vec<PathBuf>> {
    if !fs::symlink_metadata(journal)?.is_dir() {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "it isn't a folder"));
    }
    let mut files = vec![];
    for file in fs::read_dir(journal)? {
        let file = file?;
        if file.file_type()?.is_file() {
            files.push((file.metadata().and_then(|found| found.modified()).ok(), file.path()));
        }
    }
    files.sort_by(|(one, _), (other, _)| other.cmp(one));
    Ok(files.into_iter().map(|(_, path)| path).collect())
}

fn earlier_payload(path: &Path) -> io::Result<(String, Vec<u8>)> {
    #[derive(Deserialize)]
    struct Blob {
        context: String,
        payload: String,
    }
    let blob: Blob = serde_json::from_slice(&fs::read(path)?)?;
    Ok((blob.context, STANDARD.decode(blob.payload).map_err(|_| invalid())?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::project_objects::Records;
    use std::time::{Duration, SystemTime};

    /// As an earlier build wrote it.
    fn earlier(journal: &Path, context: &str, body: &str) -> PathBuf {
        let path = journal.join(format!("{}.blob", crate::uuid::simple()));
        let blob = serde_json::json!({"format": 1, "project_id": "project-1", "generation": 1, "context": context, "payload": STANDARD.encode(body)});
        fs::write(&path, blob.to_string()).unwrap();
        path
    }

    /// What `area`'s database holds, in order.
    fn held(area: &Path) -> Vec<(String, String)> {
        let project = Connection::open(area.join("objects.sqlite3")).unwrap();
        let mut rows = project.prepare("SELECT context,CAST(body AS TEXT) FROM payloads ORDER BY sequence").unwrap();
        rows.query_map([], |row| Ok((row.get(0)?, row.get(1)?))).unwrap().map(Result::unwrap).collect()
    }

    fn pairs(of: &[(&str, &str)]) -> Vec<(String, String)> {
        of.iter().map(|(context, body)| (context.to_string(), body.to_string())).collect()
    }

    /// Each file moves in as its bytes were, in the order they were written however the folder lists them, and once: a move stopped
    /// before it removed them is made again, and changes nothing.
    #[test]
    fn earlier_files_move_in_once_in_the_order_they_were_written() {
        let area = tempfile::tempdir().unwrap();
        let journal = area.path().join("journal");
        fs::create_dir(&journal).unwrap();
        for _ in 0..4 {
            earlier(&journal, "run-1", "");
        }
        let listed: Vec<_> = fs::read_dir(&journal).unwrap().map(|file| file.unwrap().path()).collect();
        let mut kept = vec![];
        for (age, path) in listed.iter().enumerate() {
            let blob = serde_json::json!({"format": 1, "project_id": "project-1", "generation": 1, "context": "run-1", "payload": STANDARD.encode(format!("{age} old"))});
            fs::write(path, blob.to_string()).unwrap();
            let written = SystemTime::now() - Duration::from_secs(60 * age as u64);
            fs::File::options().write(true).open(path).unwrap().set_modified(written).unwrap();
            kept.push((path, fs::read(path).unwrap()));
        }
        let expected = pairs(&[("run-1", "3 old"), ("run-1", "2 old"), ("run-1", "1 old"), ("run-1", "0 old")]);
        drop(Records::open(area.path()).unwrap());
        assert_eq!(held(area.path()), expected);
        assert!(!journal.exists());

        fs::create_dir(&journal).unwrap();
        kept.iter().for_each(|(path, bytes)| fs::write(path, bytes).unwrap());
        drop(Records::open(area.path()).unwrap());
        assert_eq!(held(area.path()), expected);
        assert!(!journal.exists());
    }

    /// One that can't be read, or doesn't decode, stays and stops nothing; readable later, it moves in before what was written since.
    #[cfg(unix)]
    #[test]
    fn an_earlier_file_that_cannot_be_read_stays_and_stops_nothing() {
        use std::os::unix::fs::PermissionsExt;
        let area = tempfile::tempdir().unwrap();
        let journal = area.path().join("journal");
        fs::create_dir(&journal).unwrap();
        earlier(&journal, "run-1", "whole");
        let (shut, torn) = (earlier(&journal, "run-2", "shut"), earlier(&journal, "run-3", "torn"));
        fs::write(&torn, &fs::read(&torn).unwrap()[..40]).unwrap();
        fs::set_permissions(&shut, fs::Permissions::from_mode(0o000)).unwrap();
        for _ in 0..2 {
            drop(Records::open(area.path()).unwrap());
            assert_eq!(held(area.path()), pairs(&[("run-1", "whole")]));
            assert!(shut.exists() && torn.exists());
        }
        fs::set_permissions(&shut, fs::Permissions::from_mode(0o600)).unwrap();
        drop(Records::open(area.path()).unwrap());
        assert_eq!(held(area.path()), pairs(&[("run-2", "shut"), ("run-1", "whole")]));
        assert!(!shut.exists() && torn.exists());
    }

    /// A `journal` that links elsewhere is left alone, with what it links to, and stops nothing.
    #[cfg(unix)]
    #[test]
    fn a_linked_journal_is_left_alone() {
        let (area, other) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let file = earlier(other.path(), "run-1", "another's");
        std::os::unix::fs::symlink(other.path(), area.path().join("journal")).unwrap();
        drop(Records::open(area.path()).unwrap());
        assert_eq!(held(area.path()), []);
        assert!(file.exists());
    }
}
