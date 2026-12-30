//! A project's journal payloads. Only a verified project's own database receives their bytes (`project_objects::Records`); the
//! machine journal keeps opaque references and the public scheduling projection. A payload is written once, under a new name, and
//! is on disk before a durable journal commit names it. A routine commit (`Engine::with_journal_coalesced`) flushes neither: a
//! power loss may keep its row and lose its payload, which then reads as not found.
use std::{
    cell::{Cell, RefCell},
    collections::{BTreeMap, HashMap},
    fs, io,
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use crate::{journal::HeldMemo, project_objects::failed};
use api::machine::LocalPrivateStorage;
use base64::{Engine as _, engine::general_purpose::STANDARD};
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use tensorfs::format::ObjectRef;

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
    kept(scope, context, value, false)
}

/// [`write`], of an unfinished run's record: `newest` has it from memory as soon as a row may name it.
pub(crate) fn write_unfinished(scope: &LocalPrivateStorage, context: &str, value: &[u8]) -> io::Result<Vec<u8>> {
    kept(Some(scope), context, value, true)
}

fn kept(scope: Option<&LocalPrivateStorage>, context: &str, value: &[u8], unfinished: bool) -> io::Result<Vec<u8>> {
    let Some(scope) = scope else { return Ok(value.to_vec()) };
    let file = change(scope, Change::Payload { context: context.to_owned(), body: value.into(), unfinished })?;
    let mut encoded = PREFIX.to_vec();
    serde_json::to_writer(&mut encoded, &Reference { format: 1, storage: crate::private_io::unplaced(scope), context: context.into(), file })?;
    Ok(encoded)
}

/// What a unit of the machine's journal changes in a project's folder: made before the journal has the rows that go with it.
#[derive(PartialEq)]
pub(crate) enum Change {
    Payload { context: String, body: Arc<[u8]>, unfinished: bool },
    /// `actor` wrote an object.
    Bind { actor: String, object: ObjectRef },
    /// An execution names objects.
    Reference { execution: String, objects: Vec<ObjectRef> },
    Hold(HeldMemo),
    /// A run is accepted: no other program writes to the project's records until it has none that goes (`Records::keep`).
    Keep,
}

impl Change {
    fn make(&self, project: &Connection, name: &str) -> io::Result<()> {
        match self {
            Self::Payload { context, body, .. } => project
                .prepare("INSERT INTO payloads(id,context,body) VALUES(?1,?2,?3)")
                .and_then(|mut insert| insert.execute(params![name, context, body.as_ref()]))
                .map(drop)
                .map_err(failed),
            Self::Bind { actor, object } => crate::project_objects::bind(project, actor, object),
            Self::Reference { execution, objects } => crate::project_objects::reference(project, execution, objects),
            Self::Hold(memo) => crate::project_objects::hold(project, memo, crate::journal::MAX_HELD_MEMOS),
            Self::Keep => Ok(()),
        }
    }
}

/// Whether the journal has a row that goes with a change.
#[derive(Clone, Copy, PartialEq)]
enum Row {
    None,
    /// The transaction that is about to be committed.
    Coming,
    There,
}

struct Made {
    storage: LocalPrivateStorage,
    change: Change,
    /// A payload's.
    name: String,
    done: io::Result<()>,
    /// Where it was done.
    open: Option<crate::private_io::Open>,
    /// This pass has it.
    used: bool,
    row: Row,
}

/// A unit of the machine's journal, whose lock others wait for, so it never waits for a project's folder. What it lacks from one or
/// changes in one is noted, and nothing is committed; once it has let go of its locks that is done, and it runs again from its start.
#[derive(Default)]
struct Unit {
    /// Payloads read so far, by their names, and those this pass lacked.
    got: HashMap<String, io::Result<(Vec<u8>, bool)>>,
    lacks: Vec<(Reference, String)>,
    made: Vec<Made>,
    owes: Vec<Made>,
    /// Projects it keeps, once for each time (`project_objects::change`), however many runs it accepted there then.
    keeps: Vec<LocalPrivateStorage>,
    /// The same in every pass: when it is, and the ids of the runs it accepts, by their keys.
    now: Duration,
    ids: HashMap<String, i64>,
    /// Projects none of whose runs goes on, as of the count of units that had kept theirs until then.
    rests: BTreeMap<String, u64>,
    /// It committed before this pass lacked anything.
    #[cfg(test)]
    committed: bool,
}

thread_local! {
    static UNIT: RefCell<Option<Unit>> = const { RefCell::new(None) };
    static FOR_ALL: Cell<bool> = const { Cell::new(false) };
}

#[cfg(test)]
thread_local! {
    static OTHERS_NEED: Cell<i32> = const { Cell::new(0) };
}
/// This thread took a lock that others need, or let go of one.
#[cfg(test)]
pub(crate) fn others_need(more: i32) {
    OTHERS_NEED.set(OTHERS_NEED.get() + more);
}

fn in_unit<T>(of: impl FnOnce(&mut Unit) -> T) -> Option<T> {
    UNIT.with_borrow_mut(|unit| unit.as_mut().map(of))
}

/// `work`, which has the machine's journal, and may be run several times: what it does beside that journal it does as it returns Ok.
/// Part of the unit that runs on this thread, if one does: then that one goes round.
///
/// A payload is in its folder before a row names it, and on the disk too if the unit is `durable`.
pub(crate) fn unit<T>(durable: bool, mut work: impl FnMut() -> io::Result<T>) -> io::Result<T> {
    if in_unit(|_| ()).is_some() {
        let done = work()?;
        return whole().map(|()| done);
    }
    struct Outer;
    impl Drop for Outer {
        fn drop(&mut self) {
            UNIT.take();
        }
    }
    let mut unit = Unit { now: SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default(), ..Unit::default() };
    loop {
        unit.made.iter_mut().for_each(|made| made.used = false);
        unit.rests.clear();
        UNIT.set(Some(unit));
        let outer = Outer;
        let done = work();
        unit = UNIT.take().unwrap_or_default();
        drop(outer);
        if unit.lacks.is_empty() && unit.owes.is_empty() {
            unit.end();
            return done;
        }
        unit.ask(durable);
    }
}

impl Unit {
    /// Does what the last pass lacked and owed, with no lock of the machine's held: a folder that doesn't answer holds up this alone.
    fn ask(&mut self, durable: bool) {
        for (reference, context) in std::mem::take(&mut self.lacks) {
            let found = fetch(&context, &reference);
            self.got.insert(reference.file, found);
        }
        let mut owes = std::mem::take(&mut self.owes);
        while !owes.is_empty() {
            let project = owes[0].storage.project_id.clone();
            let (mut its, others): (Vec<_>, Vec<_>) = owes.into_iter().partition(|made| made.storage.project_id == project);
            let keeps = its.iter().any(|made| made.change == Change::Keep);
            let open = crate::private_io::Open::of(&project);
            its.iter_mut().for_each(|made| made.open = Some(open.clone()));
            let made = crate::project_objects::change(&its[0].storage, keeps, durable, |project| its.iter().try_for_each(|made| made.change.make(project, &made.name)));
            match made {
                Err(error) => its.iter_mut().for_each(|made| made.done = Err(crate::journal::again(&error))),
                Ok(()) if keeps => self.keeps.push(its[0].storage.clone()),
                Ok(()) => {}
            }
            self.made.extend(its);
            owes = others;
        }
    }

    /// Its rows are written, or never will be: payloads that none names go again. One that can't go now stays, and nothing reads it.
    fn end(self) {
        let mut gone: Vec<(LocalPrivateStorage, Vec<String>)> = vec![];
        for made in self.made.into_iter().filter(|made| matches!(made.change, Change::Payload { .. }) && made.row == Row::None) {
            match gone.iter_mut().find(|(of, _)| of.project_id == made.storage.project_id) {
                Some((_, names)) => names.push(made.name),
                None => gone.push((made.storage, vec![made.name])),
            }
        }
        for (storage, names) in gone {
            let _ = crate::project_objects::change(&storage, false, false, |project| {
                names.iter().try_for_each(|name| project.execute("DELETE FROM payloads WHERE id=?1", [name]).map(drop).map_err(failed))
            });
        }
        crate::private_io::rest(&self.rests, &self.keeps);
    }
}

/// What came of `change` in the project's folder, and the payload's name: owed first by a unit that runs on this thread, and only
/// done the next time it asks.
pub(crate) fn change(storage: &LocalPrivateStorage, change: Change) -> io::Result<String> {
    let name = format!("{}.blob", crate::uuid::simple());
    let mut change = Some(change);
    let noted = in_unit(|unit| {
        let change = change.take().expect("once");
        if let Some(made) = unit.made.iter_mut().find(|made| !made.used && made.storage.project_id == storage.project_id && made.change == change) {
            made.used = true;
            return made.done.as_ref().map(|()| made.name.clone()).map_err(crate::journal::again);
        }
        #[cfg(test)]
        assert!(!unit.committed, "a unit owes a project's folder something after it has committed");
        unit.owes.push(Made { storage: storage.clone(), change, name: name.clone(), done: Ok(()), open: None, used: false, row: Row::None });
        Ok(name.clone())
    });
    let Some(change) = change else { return noted.expect("a unit runs") };
    crate::project_objects::change(storage, change == Change::Keep, true, |project| change.make(project, &name))?;
    if let Change::Payload { context, body, unfinished: true } = change {
        crate::private_io::keep_unfinished(storage, &context, &name, (body, true));
    }
    Ok(name)
}

/// Refused if this pass of a unit lacks something or owes it: then nothing it did stays.
fn whole() -> io::Result<()> {
    match in_unit(|unit| unit.lacks.is_empty() && unit.owes.is_empty()) {
        Some(false) => Err(lacking()),
        _ => Ok(()),
    }
}

/// The journal is about to take the rows of a unit's transaction, if this pass is `whole` and what it did in a project's folder is still
/// where the project is: a project closes with the journal held.
pub(crate) fn naming() -> io::Result<()> {
    whole()?;
    if in_unit(|unit| unit.made.iter().any(|made| made.used && made.row == Row::None && made.open.as_ref().is_some_and(|open| !open.still()))) == Some(true) {
        return Err(io::Error::new(io::ErrorKind::PermissionDenied, "the private workspace was closed meanwhile"));
    }
    in_unit(|unit| {
        for made in unit.made.iter_mut().filter(|made| made.used && made.row == Row::None) {
            made.row = Row::Coming;
            if let Change::Payload { context, body, unfinished: true } = &made.change {
                crate::private_io::keep_unfinished(&made.storage, context, &made.name, (body.clone(), true));
            }
        }
    });
    Ok(())
}

/// Whether the journal took the rows of the transaction just now `naming`.
pub(crate) fn named(took: bool) {
    in_unit(|unit| {
        #[cfg(test)]
        {
            unit.committed |= took;
        }
        for made in unit.made.iter_mut().filter(|made| made.row == Row::Coming) {
            made.row = if took { Row::There } else { Row::None };
            if let (false, Change::Payload { unfinished: true, .. }) = (took, &made.change) {
                crate::private_io::not_written(&made.storage, &made.name);
            }
        }
    });
}

/// What the unit on this thread has committed so far it doesn't do again in its next pass.
pub(crate) fn done_once() {
    #[cfg(test)]
    in_unit(|unit| unit.committed = false);
}

/// When the unit on this thread is.
pub(crate) fn now() -> Option<Duration> {
    in_unit(|unit| unit.now)
}

/// The id the run `key` has in each pass of a unit: `new` in its first.
pub(crate) fn id(key: &str, new: impl FnOnce() -> io::Result<i64>) -> io::Result<i64> {
    if let Some(id) = in_unit(|unit| unit.ids.get(key).copied()).flatten() {
        return Ok(id);
    }
    let id = new()?;
    in_unit(|unit| unit.ids.insert(key.to_owned(), id));
    Ok(id)
}

/// None of `project`'s runs goes on: other programs may write to its records again, once this unit has let go of its locks.
pub(crate) fn rests(project_id: &str) {
    let Some(turn) = crate::private_io::turn(project_id) else { return };
    if in_unit(|unit| unit.rests.insert(project_id.to_owned(), turn)).is_none() {
        crate::private_io::rest(&BTreeMap::from([(project_id.to_owned(), turn)]), &[]);
    }
}

pub(crate) fn read(context: &str, value: &[u8], required: bool) -> io::Result<Vec<u8>> {
    if !required && !value.starts_with(PREFIX) {
        return Ok(value.to_vec());
    }
    newest(context, value).and_then(|(body, named)| named.then_some(body).ok_or_else(lost))
}

#[derive(Debug)]
struct Lacks;
impl std::fmt::Display for Lacks {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("this needs the project's folder, which isn't asked here")
    }
}
impl std::error::Error for Lacks {}
/// Whether `error` only says that a payload isn't here yet (`unit`), or that this thread asks no folder (`for_all`).
pub(crate) fn lacks(error: &io::Error) -> bool {
    error.get_ref().is_some_and(|error| error.is::<Lacks>())
}

fn lacking() -> io::Error {
    io::Error::new(io::ErrorKind::WouldBlock, Lacks)
}

/// As long as a thread has a GPU, which others need too: test builds see that it asks no folder meanwhile.
pub(crate) struct HasGpu;
impl HasGpu {
    pub(crate) fn now() -> Self {
        #[cfg(test)]
        others_need(1);
        Self
    }
}
impl Drop for HasGpu {
    fn drop(&mut self) {
        #[cfg(test)]
        others_need(-1);
    }
}

/// Whether this thread may wait for a project's folder now, which may never answer: not while it has the journal or another lock that
/// others need, and not while it works for everybody.
pub(crate) fn may_ask() -> io::Result<()> {
    #[cfg(test)]
    assert_eq!(OTHERS_NEED.get(), 0, "a project's folder is asked with a lock held that others need");
    if !FOR_ALL.get() && in_unit(|_| ()).is_none() {
        return Ok(());
    }
    #[cfg(test)]
    panic!("a project's folder is asked by a thread that others wait for");
    #[cfg(not(test))]
    Err(lacking())
}

/// Refused while this thread works for everybody (`for_all`), as what isn't in memory of a project is left out there.
pub(crate) fn for_one() -> io::Result<()> {
    if FOR_ALL.get() { Err(lacking()) } else { Ok(()) }
}

/// `work` for everybody, such as Status: what it would need a project's folder for is left out.
pub(crate) fn for_all<T>(work: impl FnOnce() -> T) -> T {
    struct Outer(bool);
    impl Drop for Outer {
        fn drop(&mut self) {
            FOR_ALL.set(self.0);
        }
    }
    let _outer = Outer(FOR_ALL.replace(true));
    work()
}

/// What was read of each row, unless one lacks something: then the first pass has asked for all that they lack (`reading`).
pub(crate) fn all<T>(rows: impl Iterator<Item = io::Result<T>>) -> io::Result<Vec<T>> {
    let (mut read, mut lacking) = (vec![], None);
    for row in rows {
        match row {
            Err(error) if lacks(&error) => lacking = Some(error),
            row => read.push(row?),
        }
    }
    lacking.map_or(Ok(read), Err)
}

/// The payload `value` names, or, when a power loss took it, the newest kept under the same context; whether it is the one named.
pub(crate) fn newest(context: &str, value: &[u8]) -> io::Result<(Vec<u8>, bool)> {
    let reference = referred(context, value)?;
    if let Some((body, named)) = crate::private_io::unfinished(&reference.storage, context, &reference.file)? {
        return Ok((body.to_vec(), named));
    }
    if FOR_ALL.get() {
        return Err(lacking());
    }
    match in_unit(|unit| unit.got.get(&reference.file).map(|got| got.as_ref().map(Clone::clone).map_err(crate::journal::again))) {
        None => fetch(context, &reference),
        Some(Some(got)) => got,
        Some(None) => {
            in_unit(|unit| unit.lacks.push((reference, context.to_owned())));
            Err(lacking())
        }
    }
}

/// Reads the unfinished runs' records of a project as it opens, in the thread that opens it: from then on `newest` has them. Answers
/// how each was sent.
pub(crate) fn keep_unfinished(runs: Vec<(String, Vec<u8>)>) -> Vec<crate::journal::SubmissionContext> {
    #[derive(Deserialize)]
    struct Sent {
        submission: Option<crate::journal::SubmissionContext>,
    }
    let mut sent = vec![];
    for (context, value) in runs {
        // One that can't be read is that run's own trouble, as it is without this.
        let Ok(reference) = referred(&context, &value) else { continue };
        let Ok((body, named)) = fetch(&context, &reference) else { continue };
        sent.extend(serde_json::from_slice::<Sent>(&body).ok().and_then(|run| run.submission));
        crate::private_io::keep_unfinished(&reference.storage, &context, &reference.file, (body.into(), named));
    }
    sent
}

fn fetch(context: &str, reference: &Reference) -> io::Result<(Vec<u8>, bool)> {
    crate::project_objects::on(&reference.storage, |project| {
        if let Some(body) = payload(project, reference)? {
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

fn referred(context: &str, value: &[u8]) -> io::Result<Reference> {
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
    let blob: Blob = serde_json::from_slice(&fs::read(path)?).map_err(|_| invalid())?;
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
        if rustix::process::geteuid().is_root() {
            return eprintln!("skipped: root reads every file");
        }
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
