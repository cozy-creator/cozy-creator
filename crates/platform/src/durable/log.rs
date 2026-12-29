//! What of a log that SQLite writes is on the disk (cl-1631). Linux tells each open file once that the disk refused a write, and from
//! then on counts what it was as written: the next flush succeeds, and says nothing of what is missing. So all flushes of a log go
//! through one file here, opened before the first write that they answer for, and none vouches for what one before it lost: all since the
//! last good flush is read back, checked by the log's checksums, written once more to its place, and flushed. None of that was
//! reported as saved, and a save that was shares no block with it but by its own copy (`sealed::flushed_by`).
//!
//! If that fails too, `sealed` refuses each save before anyone sees it, and copies nothing into the database. The next save tries again.
//! What isn't as it was written any more, or stands behind another program's saves, isn't written again: saves are refused until all have
//! closed the database, and the next to open it for writing writes the whole log to a new file (`torn::anew`).
//!
//! One that `goes_on` takes saves meanwhile. They aren't on the disk, and those who wait for that are told so, until all of them are.
//!
//! What the disk refuses of the database costs nothing, as the log has it: all of it is copied again (`sealed`).
use super::{FileAt as _, torn::sum};
use std::{
    collections::HashMap,
    fs::File,
    io,
    path::{Path, PathBuf},
    sync::{
        Arc, LazyLock, Mutex, MutexGuard, PoisonError,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

const BLOCK: u64 = 4096;
const HEADER: u64 = 32;
const PAGE_HEADER: u64 = 24;

/// What SQLite's index says of a log.
#[derive(Clone, Debug)]
pub(super) struct Index {
    pub(super) page: u64,
    /// How many of its pages count, and how many of them the database has.
    pub(super) pages: u64,
    pub(super) copied: u64,
    pub(super) salts: [u8; 8],
    /// The checksum of all up to the last that counts.
    pub(super) sum: [u32; 2],
}

impl Index {
    /// Where the last save ends.
    pub(super) fn end(&self) -> u64 {
        HEADER + self.pages * (PAGE_HEADER + self.page)
    }
}

/// A log that this process has open, however many of its connections do.
pub(super) struct Log {
    path: PathBuf,
    state: Mutex<State>,
    /// One flush at a time.
    flushing: Mutex<()>,
    /// Held as this process takes SQLite's lock on writing: a save then waits for a repair that has it, and doesn't take it for another program.
    pub(super) turn: Mutex<()>,
    /// Whether it still is as an earlier process left it. The first to open it for writing sees to that (`sealed::open`), and those after it
    /// wait.
    pub(super) left: Mutex<bool>,
    /// How many opened it for writing so far.
    pub(super) writers: AtomicUsize,
    /// Whether it takes saves while the disk refuses it (`sealed::goes_on`).
    goes_on: AtomicBool,
    /// For tests: the disk refuses it now.
    #[cfg(feature = "refusing")]
    pub(super) refusing: AtomicBool,
}

#[derive(Default)]
struct State {
    /// How many connections have it open.
    open: usize,
    file: Option<Arc<File>>,
    page: u64,
    salts: [u8; 8],
    /// All before is on the disk.
    sure: u64,
    /// Where the last write ended, and the highest any did since the last good flush began.
    end: u64,
    high: u64,
    /// What was written since the flush under way began.
    during: Span,
    /// How many writes there were, and how many of them before the last good flush began.
    writes: u64,
    flushed: u64,
    /// The checksum of this process's last save, and of the one that it was written behind.
    own: [u32; 2],
    before: [u32; 2],
    /// Where this process's last save began, and where the last one of another process ends.
    began: u64,
    others: u64,
    head: [u8; PAGE_HEADER as usize],
    /// A flush failed: what is behind `sure` may be lost, though the next one succeeds. And also what is behind the last save, up to
    /// `high`, which stays so if the log begins anew.
    doubt: bool,
    behind: bool,
    refused: Option<Refused>,
}

struct Refused {
    why: io::Error,
    /// Until all have closed the database.
    lasts: bool,
}

static LOGS: LazyLock<Mutex<HashMap<PathBuf, Arc<Log>>>> = LazyLock::new(Mutex::default);

fn held<T>(lock: &Mutex<T>) -> MutexGuard<'_, T> {
    lock.lock().unwrap_or_else(PoisonError::into_inner)
}

fn copy(why: &io::Error) -> io::Error {
    match why.raw_os_error() {
        Some(code) => io::Error::from_raw_os_error(code),
        None => io::Error::new(why.kind(), why.to_string()),
    }
}

#[derive(Clone, Copy, Default)]
struct Span {
    from: u64,
    to: u64,
}

const NOTHING: Span = Span {
    from: u64::MAX,
    to: 0,
};

impl State {
    /// The log began anew, or this process hears of it for the first time: then a refusal is of this one. What a flush lost behind its end
    /// stays lost.
    fn begin(&mut self, page: u64, salts: [u8; 8]) {
        *self = Self {
            open: self.open,
            file: self.file.take(),
            refused: self.refused.take().filter(|_| self.page == 0),
            page,
            salts,
            high: self.high,
            during: Span {
                from: 0,
                ..self.during
            },
            behind: self.behind,
            writes: self.writes,
            flushed: self.flushed,
            ..Self::default()
        };
    }

    /// Where the page at `at` begins.
    fn page_at(&self, at: u64) -> u64 {
        match at.checked_sub(HEADER) {
            Some(own) => HEADER + own - own % (PAGE_HEADER + self.page),
            None => 0,
        }
    }

    /// Whether the last save that counts is this process's, or the one behind which its last write began. So is an `index` that is older
    /// than that write: it was looked at as that one began.
    fn wrote(&self, index: &Index) -> bool {
        index.end() <= self.began
            || index.pages == 0
            || [self.own, self.before].contains(&index.sum)
    }

    fn reach(&mut self, end: u64) {
        self.high = self.high.max(end);
        self.during.to = self.during.to.max(end);
    }
}

impl Log {
    /// The one at `path`, which one more connection has open. If none had, an earlier process may have `left` it.
    pub(super) fn opened(path: &Path, left: bool) -> Arc<Self> {
        let mut logs = held(&LOGS);
        let log = logs.entry(path.to_owned()).or_insert_with(|| {
            Arc::new(Self {
                path: path.to_owned(),
                state: Mutex::default(),
                flushing: Mutex::default(),
                turn: Mutex::default(),
                left: Mutex::new(left),
                writers: AtomicUsize::new(0),
                goes_on: AtomicBool::new(false),
                #[cfg(feature = "refusing")]
                refusing: AtomicBool::new(false),
            })
        });
        held(&log.state).open += 1;
        log.clone()
    }

    /// One connection less has it open. The last one's may delete it next.
    pub(super) fn closed(&self) {
        let mut logs = held(&LOGS);
        let mut state = held(&self.state);
        state.open -= 1;
        if state.open == 0 {
            state.file = None;
            logs.remove(&self.path);
        }
    }

    /// Whether somebody in this process only reads it, while it still is as an earlier one left it: all others then wait to write.
    pub(super) fn is_read(&self) -> bool {
        held(&self.state).open > self.writers.load(Ordering::SeqCst)
    }

    /// `torn::anew` wrote all that `index` counts, and flushed it.
    pub(super) fn is_safe(&self, index: &Index) {
        let mut state = held(&self.state);
        state.begin(index.page, index.salts);
        (state.sure, state.end, state.before) = (index.end(), index.end(), index.sum);
    }

    /// Up to where all is on the disk.
    pub(super) fn sure(&self) -> u64 {
        held(&self.state).sure
    }

    /// It takes saves from now on though the disk refuses it. If it couldn't be written anew just now, nothing of it is sure, and all that
    /// counts by `index` is written once more to its place.
    pub(super) fn goes_on(&self, index: Option<Index>) {
        self.goes_on.store(true, Ordering::SeqCst);
        let mut state = held(&self.state);
        let Some(index) = index.filter(|_| state.refused.is_some()) else {
            return;
        };
        let why = state.refused.take().map(|refused| refused.why);
        state.begin(index.page, index.salts);
        (state.end, state.before, state.doubt) = (index.end(), index.sum, true);
        state.refused = why.map(|why| Refused { why, lasts: false });
    }

    /// Whether only those who wait for the disk ask it once more: a save goes on beside them, and has what others need.
    pub(super) fn is_waited_for(&self) -> bool {
        let state = held(&self.state);
        state.refused.is_some() && self.stops(&state).is_ok()
    }

    /// Why no save is taken now.
    fn stops(&self, state: &State) -> io::Result<()> {
        match &state.refused {
            Some(refused) if refused.lasts || !self.goes_on.load(Ordering::SeqCst) => {
                Err(copy(&refused.why))
            }
            _ => Ok(()),
        }
    }

    /// How large its pages are.
    pub(super) fn page(&self) -> u64 {
        held(&self.state).page
    }

    /// Whether another program began the log anew. Then the database has all that this process wrote to it before.
    pub(super) fn is_another(&self, index: &Index) -> bool {
        let state = held(&self.state);
        index.pages > 0 && index.salts != state.salts
    }

    /// Whether the last save that counts is this process's.
    pub(super) fn is_own(&self, index: &Index) -> bool {
        let state = held(&self.state);
        index.pages > 0 && index.salts == state.salts && index.sum == state.own
    }

    /// Whether a connection has it open. An error if the last one closed it with something that the disk refused.
    pub(super) fn stands(&self) -> io::Result<bool> {
        let state = held(&self.state);
        match (&state.refused, state.open) {
            (_, 1..) => Ok(true),
            (Some(refused), 0) => Err(copy(&refused.why)),
            (None, 0) if state.doubt => Err(io::Error::other("the disk refused a write")),
            (None, 0) => Ok(false),
        }
    }

    /// Why no save is taken.
    pub(super) fn refused(&self) -> Option<io::Error> {
        let state = held(&self.state);
        let refused = state.refused.as_ref().filter(|_| state.open > 0);
        refused.map(|refused| copy(&refused.why))
    }

    /// No save is taken until all have closed the database.
    pub(super) fn refuse(&self, why: io::Error) -> io::Error {
        let said = copy(&why);
        held(&self.state).refused = Some(Refused { why, lasts: true });
        said
    }

    fn file(&self, state: &mut State) -> io::Result<Arc<File>> {
        if state.file.is_none() {
            let file = File::options().read(true).write(true).open(&self.path)?;
            state.file = Some(Arc::new(file));
        }
        Ok(state.file.clone().expect("opened"))
    }

    /// SQLite is about to write at `at`, and has its lock on writing. An error if the save isn't taken. Only as one `begins` nothing behind
    /// the last counts: later SQLite may write to what it wrote of it once more.
    pub(super) fn writes(&self, at: u64, index: Option<Index>, begins: bool) -> io::Result<()> {
        let mut state = held(&self.state);
        self.file(&mut state)?;
        let Some(index) = index.filter(|index| index.pages > 0 && at > 0) else {
            // It begins anew, and with it what is known of it (`wrote`).
            return match at {
                0 => Ok(()),
                _ => self.stops(&state),
            };
        };
        if index.salts != state.salts {
            state.begin(index.page, index.salts);
        }
        if begins && at == index.end() {
            if !state.wrote(&index) {
                state.others = at;
            }
            (state.before, state.began) = (index.sum, at);
            let waited_for = state.refused.is_some() && self.stops(&state).is_ok();
            if (state.doubt || state.behind || state.refused.is_some()) && !waited_for {
                drop(state);
                let done = self.again(&index, true);
                return done.or_else(|_| self.stops(&held(&self.state)));
            }
        }
        self.stops(&state)
    }

    /// SQLite wrote `bytes` at `at`, or a part of them, and the log takes room up to `room`.
    pub(super) fn wrote(&self, bytes: &[u8], at: u64, room: u64) {
        let mut state = held(&self.state);
        let end = at + bytes.len() as u64;
        #[cfg(all(test, unix))]
        tests::touched(&self.path, at..end);
        if at == 0 && end >= HEADER {
            let page = u32::from_be_bytes(bytes[8..12].try_into().expect("four bytes"));
            state.begin(page.into(), bytes[16..24].try_into().expect("eight bytes"));
        }
        state.writes += 1;
        state.sure = state.sure.min(state.page_at(at));
        state.end = end;
        state.during.from = state.during.from.min(at);
        state.reach(end.max(room));
        // A save's last page says that it is, and its checksum. SQLite may write its header in two parts.
        let begin = (at - state.page_at(at)) as usize;
        let most = state.head.len();
        if at >= HEADER && begin < most {
            let till = most.min(begin + bytes.len());
            state.head[begin..till].copy_from_slice(&bytes[..till - begin]);
            let word = |at: usize| {
                u32::from_be_bytes(state.head[at..at + 4].try_into().expect("four bytes"))
            };
            if till == most && word(4) != 0 {
                state.own = [word(16), word(20)];
            }
        }
    }

    /// Returns once all written before is on the disk. Else only `again` can take it there. If only what this process wrote matters (`own`),
    /// one that began after that does for it too: a save's and a checkpoint's mostly come together.
    pub(super) fn flush(&self, own: bool) -> io::Result<()> {
        let all = held(&self.state).writes;
        let _one = held(&self.flushing);
        let (file, end, writes) = {
            let mut state = held(&self.state);
            if let Some(refused) = &state.refused {
                return Err(copy(&refused.why));
            }
            if state.doubt {
                return Err(io::Error::other("an earlier flush failed"));
            }
            if own && all > 0 && state.flushed >= all {
                return Ok(());
            }
            state.during = NOTHING;
            (self.file(&mut state)?, state.end, state.writes)
        };
        let flushed = self.sync(&file);
        let mut state = held(&self.state);
        match &flushed {
            Ok(()) => {
                let sure = state.page_at(end.min(state.during.from));
                state.sure = state.sure.max(sure);
                state.flushed = writes;
                if !state.behind {
                    state.high = state.during.to;
                }
            }
            Err(why) => {
                (state.doubt, state.behind) = (true, true);
                tracing::warn!(
                    "the disk refused a part of a {}: {why}",
                    super::file_name(&self.path)
                );
            }
        }
        flushed
    }

    /// Takes all that counts by `index` to the disk after a flush that failed. The log can't begin anew meanwhile. With SQLite's lock on
    /// writing (`alone`) nothing behind that counts, and zeros go there: a block that the disk lost couldn't be read again in an
    /// encrypted folder. Without it that is left to the next save.
    pub(super) fn again(&self, index: &Index, alone: bool) -> io::Result<()> {
        let _one = held(&self.flushing);
        let (file, sure, high) = {
            let mut state = held(&self.state);
            if let Some(refused) = state.refused.as_ref().filter(|refused| refused.lasts) {
                return Err(copy(&refused.why));
            }
            let doubt = state.doubt;
            if index.pages > 0 && index.salts != state.salts {
                state.begin(index.page, index.salts);
                state.doubt = doubt;
            }
            if !state.wrote(index) {
                state.others = index.end();
            }
            state.during = NOTHING;
            let sure = if doubt { state.sure } else { u64::MAX };
            (self.file(&mut state)?, sure, state.high)
        };
        let to = index.end();
        let from = sure.min(to);
        let till = match alone {
            true => high.max(to).next_multiple_of(BLOCK),
            false => to,
        };
        let done = (|| {
            if held(&self.state).others > from {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "another program wrote to the database meanwhile",
                ));
            }
            let mut bytes = vec![0; (till - from) as usize];
            file.read_exact_at(&mut bytes[..(to - from) as usize], from)?;
            if !follows(&file, &bytes[..(to - from) as usize], from, index)? {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "what it was is gone from memory",
                ));
            }
            write(&file, &bytes, from)?;
            self.sync(&file)
        })();
        let mut state = held(&self.state);
        match done {
            Ok(()) => {
                let sure = to.min(state.page_at(state.during.from));
                state.sure = state.sure.max(sure);
                state.refused = None;
                if alone {
                    (state.doubt, state.behind) = (false, false);
                    state.high = state.during.to;
                }
                tracing::warn!(
                    "a {} is on the disk, written once more from byte {from} to {till}",
                    super::file_name(&self.path)
                );
                Ok(())
            }
            Err(why) => {
                let file = super::file_name(&self.path);
                let said = |was: &Refused| was.why.to_string() == why.to_string();
                if !state.refused.as_ref().is_some_and(said) {
                    tracing::error!(
                        "the disk refused a part of a {file}, which can't be saved: {why}"
                    );
                }
                let lasts = why.kind() == io::ErrorKind::InvalidData;
                state.refused = Some(Refused {
                    why: copy(&why),
                    lasts,
                });
                Err(why)
            }
        }
    }

    fn sync(&self, file: &File) -> io::Result<()> {
        #[cfg(feature = "refusing")]
        if self.refusing.load(Ordering::SeqCst) {
            return Err(io::Error::other("the disk refuses it, for a test"));
        }
        #[cfg(all(test, unix))]
        tests::synced(file)?;
        file.sync_data()
    }
}

/// Whether `bytes`, from `from` up to the last save, are what SQLite wrote: each page's checksum is that of all before it.
fn follows(file: &File, bytes: &[u8], from: u64, index: &Index) -> io::Result<bool> {
    let mut header = [0; HEADER as usize];
    file.read_exact_at(&mut header, 0)?;
    let words = |of: &[u8]| {
        [0, 4].map(|at| u32::from_be_bytes(of[at..at + 4].try_into().expect("four bytes")))
    };
    let (mut last, mut pages) = (words(&header[24..]), bytes);
    if from == 0 {
        if sum(&header, [0; 2], &header[..24]) != last {
            return Ok(false);
        }
        pages = &bytes[HEADER as usize..];
    } else if from > HEADER {
        let mut before = [0; 8];
        file.read_exact_at(&mut before, from - index.page - 8)?;
        last = words(&before);
    }
    for page in pages.chunks((PAGE_HEADER + index.page) as usize) {
        let (head, content) = page.split_at(PAGE_HEADER as usize);
        last = sum(&header, sum(&header, last, &head[..8]), content);
        if head[8..16] != index.salts || words(&head[16..]) != last {
            return Ok(false);
        }
    }
    Ok(index.pages == 0 || last == index.sum)
}

fn write(file: &File, bytes: &[u8], at: u64) -> io::Result<()> {
    #[cfg(all(test, unix))]
    tests::written(file, at..at + bytes.len() as u64)?;
    file.write_all_at(bytes, at)
}

#[cfg(all(test, unix))]
pub(super) mod tests;
