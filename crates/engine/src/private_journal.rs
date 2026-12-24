//! A project's journal payloads. Only a verified project's own database receives their bytes (`project_objects::Records`); the
//! machine journal keeps opaque references and the public scheduling projection. A payload is written once, under a new name, and
//! is on disk before a durable journal commit names it. A routine commit (`Engine::with_journal_coalesced`) flushes neither: a
//! power loss may keep its row and lose its payload, which then reads as not found.
use std::{fs, io, path::Path};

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
    io::Error::new(io::ErrorKind::NotFound, "private journal payload was lost with the power")
}
fn failed(error: rusqlite::Error) -> io::Error {
    io::Error::other(format!("private journal: {error}"))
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

/// An earlier build kept each payload in a file of its own, `journal/<id>.blob`: they move in, once.
pub(crate) fn adopt_files(project: &mut Connection, area: &Path) -> io::Result<()> {
    #[derive(Deserialize)]
    struct Blob {
        context: String,
        payload: String,
    }
    let directory = area.join("journal");
    let files = match fs::read_dir(&directory) {
        Ok(files) => files,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error),
    };
    let mut moved = vec![];
    let tx = project.transaction().map_err(failed)?;
    for file in files {
        let file = file?;
        if !file.file_type()?.is_file() {
            continue;
        }
        let Ok(blob) = serde_json::from_slice::<Blob>(&fs::read(file.path())?) else { continue };
        let Ok(body) = STANDARD.decode(blob.payload) else { continue };
        tx.execute("INSERT OR IGNORE INTO payloads(id,context,body) VALUES(?1,?2,?3)", params![file.file_name().to_string_lossy(), blob.context, body])
            .map_err(failed)?;
        moved.push(file.path());
    }
    tx.commit().map_err(failed)?;
    // On disk before their files go.
    project.query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |_| Ok(())).map_err(failed)?;
    for path in moved {
        fs::remove_file(path)?;
    }
    if let Err(error) = fs::remove_dir(&directory) {
        tracing::warn!("a project's earlier journal files could not all be moved: {error}");
    }
    Ok(())
}
