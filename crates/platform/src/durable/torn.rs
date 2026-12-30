//! A log whose last save is torn (cl-1535). A power loss or a full disk stopped its writing in the middle, and in an encrypted folder a
//! block only partly written can't be read at all (`sealed`), so SQLite opens nothing. Here a log that ends with the last whole save
//! before that block takes its place, in one step, once the database and its log are kept beside them as they were.
//!
//! That is done only where it is shown that nothing else is wrong: the disk has every byte of the encrypted log, every save before the
//! first torn block is whole by its checksums, and the database has no part of a lost one. A lost save may also have written a page in which
//! nothing changed: whether that is all, the database's owner can say (`Agrees`). In every other case nothing is changed, and the error says
//! what is wrong with which file. Several saves go to the disk together, so whole ones can be behind that block. That none of
//! them was reported as saved, nor copied into the database, holds only for a log whose saves all end three times (`Log::is_ours`): a build
//! from before cl-1631 took the flush after a failed one for all. In a log that it had a part in, nothing may be behind the last save but
//! that one's own pages. These cases are left out, and open as a mix that no save left (`Log::cut`):
//! - A block that goes bad after it was flushed, in a log whose last checkpoint didn't finish, can hide that the database has only the
//!   later of two lost saves, or only pages that no save before them has in the log. So can two in a row, in a log that an earlier build
//!   wrote, if fewer than two whole saves are left in it.
//! - The same with several blocks, in any log.
//! - A power loss in a checkpoint can keep a page of the database and lose a lower one that was written before it. If a flushed block of a log
//!   of ours goes bad as well, that lower page passes for a sign that nothing was copied (`Log::uncopied`).
//! - A build from before cl-1631 took the flush after a failed one for all, and a checkpoint copied the save from memory: a middle that was
//!   never written then looks as a power loss leaves it, if the pages around it are torn as well.
//! - Blocks that go bad after they were flushed, in a log whose last checkpoint didn't finish, can hide pages of a lost save that the database
//!   has. If the only ones of it that can be read are as they were, its owner finds nothing (`Agrees`), and may open a part of that save.
//!
//! A log of ours that such a build went on with passes for ours if a flush of its failed and nothing that can be read shows who wrote what is
//! behind: with up to four saves there it can. They are lost without a word then, if the gap can be read.
use super::{FileAt as _, Mode as _, replace, sealed::Alone, space, sync_file, views};
use rusqlite::ffi;
use std::{
    cell::LazyCell,
    collections::BTreeMap,
    fs::{self, File},
    io::{self, Write as _},
    ops::Range,
    path::{Path, PathBuf},
    time::UNIX_EPOCH,
};

const BLOCK: usize = 4096;
/// The headers of a log and of each page in it. The one of a page has its number, the size of the database after it if a save ends with
/// it, the log's salts, and the checksum of all up to there.
const HEADER: usize = 32;
const PAGE_HEADER: usize = 24;
/// How often a log has the last page of a save (`sealed`).
pub(super) const ENDS: usize = 3;

/// A database and its log as they were before the log lost its end. The log's name is the database's with `-wal`, so SQLite opens the two.
#[derive(Debug)]
pub struct Kept {
    pub database: PathBuf,
    pub log: PathBuf,
    /// At most so many saves are missing since then. None if that can't be told.
    pub saves: Option<u32>,
}

/// Whether a database is one that a whole save left, by what its owner knows of it. It's given one in memory without the lost saves, and the
/// pages that are as a lost save wrote them too: either that save changed nothing in them, or a part of it was copied.
pub type Agrees<'a> = &'a dyn Fn(&rusqlite::Connection, &[u32]) -> bool;

const KEPT: &str = ".damaged-";
const HAS: &str = "the database already has a part of what was being saved";

/// What is kept beside `database`, until the person deletes it: nothing here reads it again, or goes by it.
pub fn kept(database: &Path) -> Vec<Kept> {
    let name = beside(database, KEPT);
    let name = name.file_name().unwrap_or_default().to_string_lossy();
    let entries = database.parent().and_then(|dir| fs::read_dir(dir).ok());
    let mut kept: Vec<_> = entries
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|entry| {
            let own = entry.file_name().to_string_lossy().into_owned();
            let own = own.strip_prefix(&*name)?.strip_suffix("-wal")?;
            Some(Kept {
                database: beside(database, &format!("{KEPT}{own}")),
                log: entry.path(),
                saves: own
                    .rsplit_once('-')
                    .and_then(|(_, saves)| saves.parse().ok()),
            })
        })
        .collect();
    kept.sort_by(|one, other| one.log.cmp(&other.log));
    kept
}

/// Puts right what keeps a database from being read, if that is its log's index or a torn save at its log's end. Where the database may have
/// a part of a lost save, only if its owner `agrees`.
pub(super) fn mend(database: &Alone, path: &Path, agrees: Option<Agrees>) -> rusqlite::Result<()> {
    // It only says where the log's pages are, and nobody uses it: SQLite makes it anew.
    let index = beside(path, "-shm");
    match fs::remove_file(&index) {
        Err(error) if error.kind() != io::ErrorKind::NotFound => return Err(failed(&index, error)),
        _ => {}
    }
    let at = beside(path, "-wal");
    let Some(mut log) = Log::read(&at)? else {
        let first = database.read(&mut [0; BLOCK], 0);
        return first.map_err(|why| {
            let why =
                format!("it can't be read at byte 0, and its log doesn't have that part: {why}");
            failed(path, why)
        });
    };
    let was = log.bytes.clone();
    let Some((ends, saves)) = log.cut(database, path, &at, agrees)? else {
        return Ok(());
    };
    keep_both(database, path, &was, saves)?;
    put(&at, &log.up_to(ends))
        .map_err(|why| error(ffi::SQLITE_IOERR, format!("{}: {why}", at.display())))
}

/// Puts the database and its log beside them as they were, before `saves` are left out of the log.
fn keep_both(
    database: &Alone,
    path: &Path,
    log: &[u8],
    saves: Option<u32>,
) -> rusqlite::Result<()> {
    let at = beside(path, "-wal");
    let size = database.size()?;
    let needs = size + 2 * log.len() as u64;
    let free = space(folder(path))
        .map_err(|error| failed(path, error))?
        .free;
    if free < needs {
        let mb = |bytes: u64| bytes.div_ceil(1_000_000);
        let why = format!(
            "the last save in {} is torn. To put that right Cozy first copies the database and its log, for which the disk needs {} MB free and has {}. Nothing was changed",
            at.display(),
            mb(needs),
            free / 1_000_000
        );
        return Err(error(ffi::SQLITE_FULL, why));
    }
    // By when the log was last written: stopped before the log is replaced, the next try writes the same files again.
    let when = fs::metadata(&at)
        .and_then(|about| about.modified())
        .map_err(|error| failed(&at, error))?;
    let when = when
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis();
    let (many, said) = match saves {
        Some(saves) => (format!("-{saves}"), format!("at most {saves}")),
        None => (String::new(), "an unknown number of".to_owned()),
    };
    let copy = beside(path, &format!("{KEPT}{when}{many}"));
    let copies = [(copy.clone(), None), (beside(&copy, "-wal"), Some(log))];
    for (to, bytes) in &copies {
        let written = keep(to, |file| match bytes {
            Some(bytes) => file.write_all(bytes),
            None => copy_of(database, size, file),
        });
        if let Err(error) = written {
            // The log is still as it was.
            for (to, _) in &copies {
                let _ = fs::remove_file(to);
            }
            return Err(failed(to, error));
        }
    }
    tracing::warn!(
        "a part of a {} was lost: {said} saves are missing. The database and its log are kept as they were, beside it",
        super::file_name(&at)
    );
    Ok(())
}

/// Replaces the log at `at`. The encrypted folder passes on no flush of a folder, but one of a file, and that takes the file's new name along.
fn put(at: &Path, log: &[u8]) -> io::Result<()> {
    let mode = super::mode(&fs::metadata(at)?).unwrap_or(0o600);
    replace(at, log, mode)
        .and_then(|()| sync_file(at))
        .map_err(|why| match why {
            crate::Error::Io { source, .. } => source,
            why => io::Error::other(why),
        })
}

/// The log beside the database at `path`, by the name that SQLite has for it, if anything is in it.
pub(super) fn log_of(path: &Path) -> Option<PathBuf> {
    let log = beside(path, "-wal");
    let about = fs::metadata(&log).ok().filter(|log| log.len() > 0);
    let folder = about.and_then(|_| super::canonical(folder(path)).ok())?;
    Some(folder.join(log.file_name()?))
}

/// Writes the log that an earlier process left to a new file, which takes its place once it is on the disk: after a flush that failed, a
/// part of it may be in memory alone (cl-1631). Returns where its last save ends. None if it has none.
pub(super) fn anew(database: &Alone, path: &Path) -> io::Result<Option<u64>> {
    let at = beside(path, "-wal");
    let file = File::open(&at)?;
    let (bytes, torn) = blocks(&file, file.metadata()?.len());
    drop(file);
    let torn = torn.into_iter().map(|(at, _)| at).collect();
    let log = Log { bytes, torn };
    let Some((ends, behind)) = log.ends() else {
        return Ok(None);
    };
    // SQLite reads it up to there, and says nothing of whole saves behind that. None of them was reported as saved, unless an earlier build
    // wrote them. Not the last one of its either: its own flush failed, or never came to an end.
    if behind > 1 && !log.is_ours(PAGE_HEADER + log.word(8) as usize) {
        keep_both(database, path, &log.bytes, Some(behind)).map_err(io::Error::other)?;
    } else if ends == 0 {
        return Ok(None);
    }
    let index = beside(path, "-shm");
    match fs::remove_file(&index) {
        Err(error) if error.kind() != io::ErrorKind::NotFound => return Err(error),
        _ => {}
    }
    let log = log.up_to(ends);
    put(&at, &log)?;
    Ok(Some(log.len() as u64))
}

/// All of `file`, and where its blocks begin that can't be read, which are zeros there.
fn blocks(file: &File, size: u64) -> (Vec<u8>, Vec<(usize, io::Error)>) {
    let (mut bytes, mut torn) = (vec![0; size as usize], vec![]);
    for (block, bytes) in bytes.chunks_mut(BLOCK).enumerate() {
        if let Err(error) = read(file, bytes, block * BLOCK) {
            bytes.fill(0);
            torn.push((block * BLOCK, error));
        }
    }
    (bytes, torn)
}

/// Writes the file `to`, and flushes it.
fn keep(to: &Path, write: impl FnOnce(&mut File) -> io::Result<()>) -> io::Result<()> {
    let mut anew = File::options();
    anew.write(true).create(true).truncate(true).mode(0o600);
    let mut file = anew.open(to)?;
    write(&mut file)?;
    file.sync_all()?;
    super::sync_dir(folder(to)).map_err(io::Error::other)
}

/// With zeros for the blocks that can't be read, as `Log::read`.
fn copy_of(database: &Alone, size: u64, to: &mut File) -> io::Result<()> {
    let mut many = vec![0; 64 * BLOCK];
    for at in (0..size).step_by(many.len()) {
        let some = &mut many[..(size - at).min(64 * BLOCK as u64) as usize];
        if database.read(some, at).is_err() {
            for (block, bytes) in some.chunks_mut(BLOCK).enumerate() {
                if database.read(bytes, at + (block * BLOCK) as u64).is_err() {
                    bytes.fill(0);
                }
            }
        }
        to.write_all(some)?;
    }
    Ok(())
}

pub(super) fn beside(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(suffix);
    name.into()
}

fn folder(path: &Path) -> &Path {
    let folder = path.parent().filter(|dir| !dir.as_os_str().is_empty());
    folder.unwrap_or(Path::new("."))
}

fn error(code: i32, what: String) -> rusqlite::Error {
    rusqlite::Error::SqliteFailure(ffi::Error::new(code), Some(what))
}

fn failed(path: &Path, why: impl std::fmt::Display) -> rusqlite::Error {
    let what = format!("{}: {why}. Nothing was changed", path.display());
    error(ffi::SQLITE_IOERR, what)
}

/// What is missing behind the last whole save.
struct Lost {
    /// At most so many saves. None if that can't be told.
    saves: Option<u32>,
    /// Whether the database may have a part of one.
    doubt: bool,
    /// The pages that it has as one of them wrote them.
    has: Vec<u32>,
}

struct Log {
    bytes: Vec<u8>,
    /// Where the blocks begin that aren't as they were written. They are zeros in `bytes`.
    torn: Vec<usize>,
}

impl Log {
    /// None if every block of it can be read, or there is none. A read that fails is no proof that a block is torn: only the encrypted
    /// folder refuses one that its disk has, so without all of it from there that failure is the error.
    fn read(path: &Path) -> rusqlite::Result<Option<Self>> {
        let file = match File::open(path) {
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
            file => file.map_err(|error| failed(path, error))?,
        };
        let about = file.metadata().map_err(|error| failed(path, error))?;
        let (mut bytes, mut torn) = blocks(&file, about.len());
        let stored = torn.is_empty() || stored(path, &about);
        // Asked again once the disk has given all of it.
        torn.retain_mut(|(at, error)| {
            let end = (*at + BLOCK).min(bytes.len());
            let again = read(&file, &mut bytes[*at..end], *at);
            again.map_err(|again| *error = again).is_err()
        });
        match torn.first() {
            None => return Ok(None),
            Some((at, error)) if !stored => {
                return Err(failed(
                    path,
                    format!("it can't be read at byte {at}: {error}"),
                ));
            }
            Some(_) => {}
        }
        let torn: Vec<_> = torn.into_iter().map(|(at, _)| at).collect();
        for at in &torn {
            let end = (at + BLOCK).min(bytes.len());
            bytes[*at..end].fill(0);
        }
        Ok(Some(Self { bytes, torn }))
    }

    fn is_torn(&self, bytes: &Range<usize>) -> bool {
        let mut torn = self.torn.iter();
        torn.any(|at| *at < bytes.end && bytes.start < at + BLOCK)
    }

    fn word(&self, at: usize) -> u32 {
        u32::from_be_bytes(self.bytes[at..at + 4].try_into().expect("four bytes"))
    }

    fn words(&self, at: usize) -> [u32; 2] {
        [self.word(at), self.word(at + 4)]
    }

    /// Where its last whole save ends, and how many may be missing after it, if that is all that is wrong (see above). None if SQLite
    /// reads none of the torn blocks.
    fn cut(
        &mut self,
        database: &Alone,
        path: &Path,
        own: &Path,
        agrees: Option<Agrees>,
    ) -> rusqlite::Result<Option<(usize, Option<u32>)>> {
        let refused = |at: usize, why: &str| {
            let what =
                format!("it can't be read at byte {at}, which Cozy can't put right, as {why}");
            Err(failed(own, what))
        };
        let begins = !self.is_torn(&(0..HEADER));
        let page = match begins {
            true => self.word(8) as usize,
            false => {
                let mut size = [0; 2];
                database
                    .read(&mut size, 16)
                    .map_err(|error| failed(path, error))?;
                match u16::from_be_bytes(size) {
                    1 => 65536,
                    size => size.into(),
                }
            }
        };
        let sound = page.is_power_of_two() && (512..=65536).contains(&page);
        if begins
            && !(sound
                && self.word(0) & !1 == 0x377f_0682
                && sum(&self.bytes, [0, 0], &self.bytes[..24]) == self.words(24))
        {
            return Ok(None);
        }
        if !sound {
            return refused(0, "the database has no pages");
        }
        // A page as the database has it. None past its end, or if a checkpoint was writing it as the power went: that copies only what the
        // log has on the disk, so nothing of what is lost.
        let size = database.size()?;
        let there = |number: u32| {
            let begin = u64::from(number.saturating_sub(1)) * page as u64;
            let mut there = vec![0; page];
            let read = begin + page as u64 <= size && database.read(&mut there, begin).is_ok();
            read.then_some(there)
        };

        // The pages up to the first that isn't whole, and how many of them are of saves that ended.
        let (mut pages, mut saved, mut ends) = (vec![], 0, 0);
        // Whether saves write their last page twice here, so that none ends within a block, as they do since `flushed_by`: none has
        // shown it yet, or the last that did. And whether the page before is such a last one, written once so far.
        let (mut twice, mut once) = (None, false);
        let step = PAGE_HEADER + page;
        let mut at = HEADER;
        while begins && self.whole(at, page, &pages, &there) {
            pages.push((self.word(at), at + PAGE_HEADER));
            let end = self.word(at + 4) != 0;
            let again = once
                && self.words(at) == self.words(at - step)
                && self.bytes[at + PAGE_HEADER..at + step] == self.bytes[at - page..at];
            if once {
                twice = Some(again);
            }
            at += step;
            once = end && !again && !at.is_multiple_of(BLOCK);
            if end {
                (saved, ends) = (pages.len(), at);
            }
        }
        let first = at..at + step;
        // SQLite reads all of them, and that one if the log doesn't end in it. It stops at one that was given its end back just as well.
        let read = match first.end > self.bytes.len() {
            true => first.start,
            false => first.end,
        };
        if begins && !self.is_torn(&(0..read)) {
            return Ok(None);
        }
        let torn = self.torn[0];
        let mut lost = pages.split_off(saved);
        // Whether the database may have, for this page, the one that is lost at `at`.
        let has = |number: u32, at: usize| {
            let there = there(number).unwrap_or_default();
            let newest = pages.iter().rfind(|(other, _)| *other == number);
            let kept = newest.is_some_and(|(_, at)| self.bytes[*at..at + page] == there[..]);
            let mut readable = (at..(at + page).min(self.bytes.len())).zip(&there);
            !kept
                && !there.is_empty()
                && readable.all(|(at, byte)| self.is_torn(&(at..at + 1)) || self.bytes[at] == *byte)
        };
        let saved: BTreeMap<_, _> = pages.iter().copied().collect();
        // Whether the database, which has these pages of what is lost, has no more of it than that.
        let agree = |has: &[u32]| agrees.is_some_and(|agrees| self.without(database, ends, step, &saved).is_some_and(|left| agrees(&left, has)));
        if self.is_ours(step) {
            let has = |number: u32, at: usize| !self.is_torn(&(at..at + page)) && has(number, at);
            // Whether the database surely has this page otherwise than the log does at each of these places, as far as those can be read. Of
            // one that a checkpoint was writing nothing is sure.
            let differs = |number: u32, all: &[usize]| match there(number) {
                Some(there) => all.iter().all(|at| {
                    (*at..(at + page).min(self.bytes.len()))
                        .zip(&there)
                        .any(|(at, byte)| !self.is_torn(&(at..at + 1)) && self.bytes[at] != *byte)
                }),
                None => u64::from(number) * page as u64 > size,
            };
            let lost = self.lost(ends, first.start, step, &has, &saved, &differs);
            if lost.doubt && !agree(&lost.has) {
                return refused(torn, HAS);
            }
            return Ok(Some((ends, lost.saves)));
        }

        // What follows is lost. Of a page whose header is torn, a save may have ended with it, and nothing says which page of the database
        // it is. If the last checkpoint finished, and the database has it and none of the others, then all that is lost up to there is this
        // page alone, so whether it comes from the log or the database, one of the saves left it so. With two such pages the later one may
        // be there without the first.
        let mut most = 0;
        // Whether all pages so far are of one save, so that the first end is its own.
        let (mut one, mut hidden) = (true, false);
        let own = |at: usize| {
            self.word(at) != 0 && (!begins || self.bytes[at + 8..at + 16] == self.bytes[16..24])
        };
        // Whether nothing of this log is there from `at` on, and nothing that can't be read.
        let empty = |at: usize| {
            let mut headers = (at..self.bytes.len())
                .step_by(step)
                .map(|at| at..at + PAGE_HEADER);
            headers.all(|header| {
                header.end > self.bytes.len() || !self.is_torn(&header) && !own(header.start)
            })
        };
        // Whether the page before was never written, and whether it was surely a save's last one for the second time.
        let (mut absent, mut copied) = (false, false);
        for at in (at..self.bytes.len()).step_by(step) {
            let (header, next) = (at..at + PAGE_HEADER, at + step);
            if header.end > self.bytes.len() {
                break;
            }
            let torn_here = self.is_torn(&header);
            // A save's last page once more is no other save, and no other page. Before any save has shown whether they do that here, it
            // may still be another.
            let end = torn_here || own(at) && self.word(at + 4) != 0;
            let torn_before = once && self.is_torn(&(at - step..at - page));
            if once && twice.is_none() && !torn_here && !torn_before {
                twice = Some(end && self.alike(at, step));
            }
            // With both torn, and this one's end that of a block, it may as well be the save's last page, which then isn't there twice.
            let either = torn_here && torn_before && next.is_multiple_of(BLOCK);
            let same = !either
                && (torn_before
                    || twice == Some(true)
                        && (torn_here || self.words(at) == self.words(at - step)));
            // Nor is it if that page was never written the first time, and the log ends with this one. Behind any other page that was
            // never written, whole saves may have been: after a flush that failed, the next one says nothing of what it lost.
            let last = self.is_torn(&(next..(next + PAGE_HEADER).min(self.bytes.len())));
            let alone = absent
                && end
                && !at.is_multiple_of(BLOCK)
                && empty(if last { next + step } else { next });
            let again = twice != Some(false) && (alone || once && end && same);
            once = end && !again && !next.is_multiple_of(BLOCK);
            absent = !torn_here && !own(at);
            let after_copy = std::mem::replace(&mut copied, again && !(torn_here && torn_before));
            if again {
                most += u32::from(twice.is_none() || alone && most == 0);
                // Behind a torn page nothing shows that this one is its copy (`whole` asks the checksums): it may be the save's next.
                if (alone || torn_before) && !torn_here {
                    lost.push((self.word(at), header.end));
                }
                continue;
            }
            if torn_here {
                // The first page of a save whose last one isn't there twice, so it never ended. Or no page at all: the log takes its
                // room by whole blocks.
                let unended = once && after_copy && empty(next);
                if hidden && !unended {
                    return refused(torn, "more than one of its pages can't be identified");
                }
                (most, one, hidden) = (most + 1, false, true);
                continue;
            }
            if absent {
                one = false;
                continue;
            }
            if end {
                if !one {
                    return refused(torn, "more than the last save may be damaged");
                }
                (most, one) = (most + 1, false);
            }
            // The database doesn't have the first one: `whole` would have found its end there.
            if at != first.start || !begins {
                lost.push((self.word(at), header.end));
            }
        }

        // One that can't be read may be what an earlier build copied from memory as the power went.
        let unread =
            |number: u32| u64::from(number) * page as u64 <= size && there(number).is_none();
        let there: Vec<_> = lost.iter().filter(|(number, at)| has(*number, *at)).map(|(number, _)| *number).collect();
        if lost.iter().any(|(number, _)| unread(*number)) || !there.is_empty() && !agree(&there) {
            return refused(torn, HAS);
        }
        Ok(Some((ends, Some(most))))
    }

    /// Where the last save ends that SQLite would find, or 0, and how many may be lost if whole ones are behind it: each page in between that
    /// never got to the disk may have ended one. None if it isn't a log, or if SQLite comes to a block that can't be read: that is for `mend`.
    fn ends(&self) -> Option<(usize, u32)> {
        let log = &self.bytes;
        if log.len() < HEADER
            || self.is_torn(&(0..HEADER))
            || sum(log, [0, 0], &log[..24]) != self.words(24)
        {
            return None;
        }
        let page = self.word(8) as usize;
        if !page.is_power_of_two() || !(512..=65536).contains(&page) {
            return None;
        }
        let step = PAGE_HEADER + page;
        let (mut last, mut whole, mut ends) = (self.words(24), true, 0);
        let (mut lost, mut behind) = (0, 0);
        for at in self.pages(step) {
            let own = &log[at..at + step];
            if whole && self.is_torn(&(at..at + step)) {
                return None;
            }
            let torn = self.is_torn(&(at..at + PAGE_HEADER));
            let same = !torn && own[8..16] == log[16..24];
            last = sum(log, sum(log, last, &own[..8]), &own[PAGE_HEADER..]);
            whole &= same && last == self.words(at + 16);
            let end = same && self.word(at + 4) != 0;
            if whole && end {
                ends = at + step;
            }
            if !whole {
                lost += u32::from(!same || end && !self.repeats(at, step));
                behind = if end { lost } else { behind };
            }
        }
        Some((ends, behind))
    }

    /// Where each page begins that the log has room for, if they take `step`.
    fn pages(&self, step: usize) -> std::iter::StepBy<Range<usize>> {
        (HEADER..(self.bytes.len() + 1).saturating_sub(step)).step_by(step)
    }

    /// Whether the page at `at` is the one before it once more.
    fn repeats(&self, at: usize, step: usize) -> bool {
        at >= HEADER + step
            && self.words(at) == self.words(at - step)
            && self.bytes[at + PAGE_HEADER..at + step] == self.bytes[at + PAGE_HEADER - step..at]
    }

    /// The mark that each page of this log has. If the header is torn, it's that of the newest log there: one that begins anew counts the
    /// first word up.
    fn mark(&self, step: usize) -> Option<[u32; 2]> {
        if !self.is_torn(&(0..HEADER)) {
            return Some(self.words(16));
        }
        self.pages(step)
            .filter(|at| !self.is_torn(&(*at..at + PAGE_HEADER)) && self.word(*at) != 0)
            .map(|at| self.words(at + 8))
            .reduce(
                |one, other| match other[0].wrapping_sub(one[0]) as i32 > 0 {
                    true => other,
                    false => one,
                },
            )
    }

    /// Whether the page at `at` is there whole, by the checksum that the page before it has.
    fn holds(&self, at: usize, step: usize, mark: [u32; 2]) -> bool {
        let first = at == HEADER;
        let before = if first { 24 } else { at - step + 16 };
        if self.is_torn(&(before..before + 8)) || self.is_torn(&(at..at + step)) {
            return false;
        }
        let own = &self.bytes[at..at + step];
        let header = sum(&self.bytes, self.words(before), &own[..8]);
        self.word(at) != 0
            && self.words(at + 8) == mark
            && (first || self.word(at - step) != 0 && self.words(at - step + 8) == mark)
            && sum(&self.bytes, header, &own[PAGE_HEADER..]) == self.words(at + 16)
    }

    /// Whether only builds since cl-1631 wrote to this log, which report no save, and copy none into the database, before a flush of all
    /// took it to the disk: every save there that can be read ends `ENDS` times, and one does.
    fn is_ours(&self, step: usize) -> bool {
        let Some(mark) = self.mark(step) else {
            return false;
        };
        // The page before if it is there, or the one that it repeats. How often that one was there if a save ends with it, and whether the
        // one before it was.
        let (mut held, mut times, mut known, mut ours) = (None, 0, true, false);
        for at in self.pages(step) {
            if times > 0 && held.is_some_and(|held| self.is_copy(at, held, step)) {
                times += 1;
            } else if !self.holds(at, step, mark) {
                (held, times) = (None, 0);
                continue;
            } else if times > 0 && known {
                return false;
            } else {
                known = at == HEADER || held.is_some();
                (held, times) = (Some(at), usize::from(self.word(at + 4) != 0));
            }
            if times == ENDS {
                (times, ours) = (0, true);
            }
        }
        ours
    }

    /// Whether the page at `at` is the one at `held` once more. Its checksum says so even if the rest of it can't be read.
    fn is_copy(&self, at: usize, held: usize, step: usize) -> bool {
        let (own, page) = (at..at + PAGE_HEADER, &self.bytes[held..held + step]);
        let add = |to, bytes| sum(&self.bytes, to, bytes);
        !self.is_torn(&own)
            && self.bytes[at..at + 16] == page[..16]
            && add(
                add(self.words(at - step + 16), &page[..8]),
                &page[PAGE_HEADER..],
            ) == self.words(at + 16)
    }

    /// The database in memory as the last whole save left it, which ends at `ends`: its pages, and those that the log has `saved`. None if one
    /// of them can't be read.
    fn without(&self, database: &Alone, ends: usize, step: usize, saved: &BTreeMap<u32, usize>) -> Option<rusqlite::Connection> {
        let page = step - PAGE_HEADER;
        let size = database.size().ok()? as usize;
        let pages = if ends > 0 { self.word(ends - step + 4) as usize } else { size / page };
        let mut all = vec![0; pages * page];
        for (at, to) in (0..).step_by(page).zip(all.chunks_exact_mut(page)) {
            match saved.get(&(at / page as u64 + 1).try_into().ok()?) {
                Some(from) => to.copy_from_slice(&self.bytes[*from..from + page]),
                None => database.read(to, at).ok()?,
            }
        }
        // In memory it has no log.
        all.get_mut(18..20)?.fill(1);
        let mut left = rusqlite::Connection::open_in_memory().ok()?;
        super::sealed::in_memory(&left).ok()?;
        left.deserialize_read_exact(rusqlite::MAIN_DB, &all[..], all.len(), true).ok()?;
        Some(left)
    }

    /// How many saves may be missing behind the last whole one, which ends at `ends`, in a log that `is_ours` (`saves`). It's in doubt if the
    /// database has a part of them all the same, so a block went bad after it was flushed. That it `has` a page says so only if the last whole save
    /// had it otherwise (`saved`), or if no lower one is lost, as a checkpoint copies in their order: a save also writes pages in which
    /// nothing changed. Nor does it if a lower page shows that no checkpoint copied this one (`uncopied`): the save then took it back to
    /// what the database has. Of the `first` page that isn't whole it says nothing: with what the database has for its gap, its checksum
    /// would be another (`whole`).
    fn lost(
        &self,
        ends: usize,
        first: usize,
        step: usize,
        has: &impl Fn(u32, usize) -> bool,
        saved: &BTreeMap<u32, usize>,
        differs: &impl Fn(u32, &[usize]) -> bool,
    ) -> Lost {
        let mut lost = Lost { saves: None, doubt: false, has: vec![] };
        let Some(mark) = self.mark(step) else {
            return Lost { doubt: true, ..lost };
        };
        let begin = ends.max(HEADER);
        let begins = !self.is_torn(&(0..HEADER));
        let uncopied = LazyCell::new(|| self.uncopied(begin, step, mark, saved, differs));
        // Whether a lower page shows that no checkpoint copied this one as it is at `at`, nor from a place before where it may be the same.
        let chance = |number: u32, at: usize| {
            let first = (begin..at).step_by(step).find(|at| {
                let unread = self.is_torn(&(*at..at + PAGE_HEADER));
                let may_be = unread || self.has_mark(*at, mark) && self.word(*at) == number;
                may_be && !differs(number, &[at + PAGE_HEADER])
            });
            let first = first.unwrap_or(at);
            let mut lower = uncopied.iter().take_while(|(lower, _)| *lower < number);
            lower.any(|(_, place)| *place < first)
        };
        // Where the last ends of which anything is there, and the pages in the last row of those that are, and where that begins.
        let (mut till, mut row, mut on, mut from) = (begin, vec![], false, begin);
        // The lowest page so far. Of one that isn't there the number isn't known.
        let mut lowest = u32::MAX;
        for at in (begin..(self.bytes.len() + 1).saturating_sub(PAGE_HEADER)).step_by(step) {
            let end = (at + step).min(self.bytes.len());
            let there = self.has_mark(at, mark);
            let number = if there { self.word(at) } else { 0 };
            let has = there && !(begins && at == first) && has(number, at + PAGE_HEADER);
            let copied = has && begins && (number <= lowest || saved.contains_key(&number));
            lost.doubt |= copied && !chance(number, at);
            if has {
                lost.has.push(number);
            }
            lowest = lowest.min(number);
            if self.is_torn(&(at..end)) || there && !has {
                till = at + step;
            }
            let whole = there && end == at + step && self.holds(at, step, mark);
            if whole && !on {
                row.clear();
                from = at;
            }
            if whole {
                row.push((number, (at, has), self.word(at + 4) != 0));
            }
            on = whole;
        }
        // Without its header the log may have had nothing yet but what was on its way, and what is there be the log before, all of which the
        // database has: it begins anew only then. A row to its end has the newest of each page.
        let last = row.iter().rposition(|(_, _, end)| *end);
        let row = &row[..last.map_or(0, |last| last + 1)];
        let newest: BTreeMap<_, _> = row.iter().map(|(number, is, _)| (*number, *is)).collect();
        if let Some((number, (at, true))) = newest.first_key_value() {
            if newest.values().all(|(_, has)| *has) {
                till = if begins { till } else { till.min(from) };
            } else {
                lost.doubt |= !chance(*number, *at);
            }
        }
        let missing = if ends > 0 {
            self.missing(ends, step)
        } else {
            0
        };
        lost.saves = self.saves(begin + missing * step..till, step, mark);
        lost
    }

    /// Whether the page at `at` is there, and of the log with this `mark`, by a header that can be read.
    fn has_mark(&self, at: usize, mark: [u32; 2]) -> bool {
        !self.is_torn(&(at..at + PAGE_HEADER)) && self.word(at) != 0 && self.words(at + 8) == mark
    }

    /// The pages that the database has otherwise than the log does anywhere, and where each is first behind `begin`, or 0 if a save before has
    /// it (`saved`). A checkpoint that copied something from behind that place copied the lower pages first, and would have left this one in
    /// one of those ways. None that may be one whose header can't be read.
    fn uncopied(
        &self,
        begin: usize,
        step: usize,
        mark: [u32; 2],
        saved: &BTreeMap<u32, usize>,
        differs: &impl Fn(u32, &[usize]) -> bool,
    ) -> Vec<(u32, usize)> {
        let saved = saved.iter().map(|(number, at)| (*number, (0, vec![*at])));
        let (mut known, mut unknown): (BTreeMap<_, _>, _) = (saved.collect(), vec![]);
        for at in (begin..(self.bytes.len() + 1).saturating_sub(PAGE_HEADER)).step_by(step) {
            if self.is_torn(&(at..at + PAGE_HEADER)) {
                unknown.push(at + PAGE_HEADER);
            } else if self.has_mark(at, mark) {
                let (_, all) = known.entry(self.word(at)).or_insert((at, vec![]));
                all.push(at + PAGE_HEADER);
            }
        }
        let is = known.into_iter().filter_map(|(number, (place, mut all))| {
            all.extend(&unknown);
            differs(number, &all).then_some((number, place))
        });
        is.collect()
    }

    /// At most how many saves these pages are of, with the one that was under way: one, or that can't be told. Each ends with a page `ENDS`
    /// times, so as many in a row that can't be read may be one too.
    fn saves(&self, pages: Range<usize>, step: usize, mark: [u32; 2]) -> Option<u32> {
        if pages.is_empty() {
            return Some(0);
        }
        // How many can't be read since the last that can, and the first that a save ends with, and whether one before that can't be.
        let (mut unread, mut end, mut hidden) = (0, None, false);
        for at in pages.step_by(step) {
            let there = at + PAGE_HEADER <= self.bytes.len() && self.has_mark(at, mark);
            let another = |end| at - end >= ENDS * step || there && !self.same(end, at, step);
            if end.is_some_and(another) || there && unread >= ENDS || !there && unread == ENDS {
                return None;
            }
            if there && self.word(at + 4) != 0 && end.is_none() {
                (end, hidden) = (Some(at), unread > 0);
            }
            unread = if there { 0 } else { unread + 1 };
        }
        (!hidden || unread == 0).then_some(1)
    }

    /// Whether these two begin the same, as far as their contents can be read.
    fn same(&self, one: usize, other: usize, step: usize) -> bool {
        let differ = |at: usize| {
            let all = [one + at, other + at];
            all.iter()
                .all(|at| *at < self.bytes.len() && !self.is_torn(&(*at..at + 1)))
                && self.bytes[all[0]] != self.bytes[all[1]]
        };
        self.words(one) == self.words(other) && !(PAGE_HEADER..step).any(differ)
    }

    /// The log up to `ends`, where a save ends. In one that `is_ours`, that save too ends as often as any other then.
    fn up_to(mut self, ends: usize) -> Vec<u8> {
        let page = if ends > HEADER { self.word(8) } else { 0 } as usize;
        let step = PAGE_HEADER + page;
        let missing = match page > 0 && self.is_ours(step) {
            true => self.missing(ends, step),
            false => 0,
        };
        self.bytes.truncate(ends);
        for _ in 0..missing {
            let last = self.bytes[self.bytes.len() - step..].to_vec();
            let log = &self.bytes;
            let before = self.words(log.len() - page - 8);
            let sums = sum(log, sum(log, before, &last[..8]), &last[PAGE_HEADER..]);
            self.bytes.extend(&last[..16]);
            self.bytes
                .extend(sums.iter().flat_map(|word| word.to_be_bytes()));
            self.bytes.extend(&last[PAGE_HEADER..]);
        }
        self.bytes
    }

    /// How often the last page of the save that ends at `ends` isn't there, of `ENDS` times.
    fn missing(&self, ends: usize, step: usize) -> usize {
        let mut before = (HEADER..=ends - step).rev().step_by(step);
        let times = 1 + before
            .position(|at| !self.repeats(at, step))
            .unwrap_or_default();
        (ENDS - times % ENDS) % ENDS
    }

    /// Whether the page at `at` begins as the one before it, as far as its first block goes and both can be read.
    fn alike(&self, at: usize, step: usize) -> bool {
        let same = |at: usize| {
            let either = [at - step, at].map(|at| (self.bytes[at], self.is_torn(&(at..at + 1))));
            either[0].0 == either[1].0 || either.iter().any(|(_, torn)| *torn)
        };
        let end = (at + step).min((at + 1).next_multiple_of(BLOCK));
        (at..at + 8).chain(at + PAGE_HEADER..end).all(same)
    }

    /// Whether the page behind the one at `at` is the same once more, which then takes its place. Its checksum follows from the one
    /// `before` them both only if that page was added to it twice.
    fn has_copy(&mut self, at: usize, page: usize, before: [u32; 2]) -> bool {
        let copy = at + PAGE_HEADER + page..at + 2 * (PAGE_HEADER + page);
        if copy.end > self.bytes.len()
            || self.is_torn(&copy)
            || self.bytes[copy.start + 8..copy.start + 16] != self.bytes[16..24]
        {
            return false;
        }
        let (header, content) = self.bytes[copy.clone()].split_at(PAGE_HEADER);
        let add = |to| sum(&self.bytes, sum(&self.bytes, to, &header[..8]), content);
        let first = add(before);
        if add(first) != self.words(copy.start + 16) {
            return false;
        }
        self.bytes.copy_within(copy, at);
        for (word, to) in first.into_iter().zip([at + 16, at + 20]) {
            self.bytes[to..to + 4].copy_from_slice(&word.to_be_bytes());
        }
        true
    }

    /// Whether the page at `at` is of this log and whole. One that lost a part is given it back, if its copy behind it, an older one in the
    /// log, or the one in the database, has it: the checksum says so. A block tears as the next save is written behind the last one's end,
    /// and SQLite puts what is new in a page before what was there. So that save, which was whole, is mostly not lost.
    fn whole(
        &mut self,
        at: usize,
        page: usize,
        pages: &[(u32, usize)],
        there: &impl Fn(u32) -> Option<Vec<u8>>,
    ) -> bool {
        let content = at + PAGE_HEADER..at + PAGE_HEADER + page;
        if content.end > self.bytes.len() {
            return false;
        }
        let before = match at {
            HEADER => 24,
            at => at - page - 8,
        };
        if self.is_torn(&(at..content.end)) && self.has_copy(at, page, self.words(before)) {
            return true;
        }
        if self.is_torn(&(at..content.start))
            || self.bytes[at + 8..at + 16] != self.bytes[16..24]
            || self.word(at) == 0
        {
            return false;
        }
        let is = |log: &Self| {
            let bytes = &log.bytes;
            let header = sum(bytes, log.words(before), &bytes[at..at + 8]);
            sum(bytes, header, &bytes[content.clone()]) == log.words(at + 16)
        };
        if !self.is_torn(&content) {
            return is(self);
        }
        let number = self.word(at);
        let older = pages.iter().rfind(|(other, _)| *other == number);
        let older = older.map(|(_, at)| self.bytes[*at..at + page].to_vec());
        for from in [older, there(number)].into_iter().flatten() {
            for (at, byte) in content.clone().zip(from) {
                if self.is_torn(&(at..at + 1)) {
                    self.bytes[at] = byte;
                }
            }
            if is(self) {
                return true;
            }
        }
        false
    }
}

/// SQLite's checksum of `bytes` on top of the one before them, in the byte order that `log` says as it begins.
pub(super) fn sum(log: &[u8], before: [u32; 2], bytes: &[u8]) -> [u32; 2] {
    let word = |at: &[u8]| {
        let word = [at[0], at[1], at[2], at[3]];
        match log[3] & 1 {
            1 => u32::from_be_bytes(word),
            _ => u32::from_le_bytes(word),
        }
    };
    bytes.chunks_exact(8).fold(before, |[one, two], at| {
        let one = one.wrapping_add(word(at)).wrapping_add(two);
        [one, two.wrapping_add(word(&at[4..])).wrapping_add(one)]
    })
}

fn read(file: &File, to: &mut [u8], at: usize) -> io::Result<()> {
    #[cfg(all(test, unix))]
    tests::read(file, at)?;
    file.read_exact_at(to, at as u64)
}

/// Whether the disk gives every byte of the encrypted file that is shown as the one at `path`. The error of a read of that one doesn't
/// say: the folder's provider takes a block of which its disk gives only a part for one that isn't as it was written. If the encrypted
/// file isn't found, that isn't the disk's doing, and the log says so: what is torn then stays so.
fn stored(path: &Path, about: &fs::Metadata) -> bool {
    // 16 bytes, then each block with 28 more.
    let shown = |stored: u64| {
        let (blocks, rest) = (
            stored.saturating_sub(16) / 4124,
            stored.saturating_sub(16) % 4124,
        );
        blocks * BLOCK as u64 + rest.saturating_sub(28)
    };
    let lost = |why: &str| {
        let file = super::file_name(path);
        tracing::error!("a {file} can't be read, and isn't put right: {why}");
        false
    };
    let Some(files) = views::behind(folder(path)) else {
        return lost("no encrypted files are known behind it");
    };
    let mut dirs = vec![files];
    let mut found = false;
    while let Some(dir) = dirs.pop() {
        let entries = match fs::read_dir(dir) {
            Ok(entries) => entries,
            Err(error) => return lost(&format!("its encrypted files can't be listed: {error}")),
        };
        // Its name there is encrypted too.
        for entry in entries.flatten() {
            match entry.metadata() {
                Ok(other) if other.is_dir() => dirs.push(entry.path()),
                Ok(other)
                    if other.is_file()
                        && shown(other.len()) == about.len()
                        && other.modified().ok() == about.modified().ok() =>
                {
                    if fs::read(entry.path()).is_err() {
                        return false;
                    }
                    found = true;
                }
                _ => {}
            }
        }
    }
    found || lost("its encrypted file wasn't found")
}

#[cfg(all(test, unix))]
mod tests;
