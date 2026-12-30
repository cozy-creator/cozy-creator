//! The downloader, as S3's own clients do it (aws-cli, CRT, s5cmd): a queue of objects, each read as
//! 16 MiB ranges (one request for an object of 16 MiB or less), one limit on requests in flight across
//! every object, and each request asked again by the one retry rule ([`ask`]) from the byte it reached.
//! A range is written at its offset in the object's one file, as aws-cli writes parts; nothing is joined.
//! The end game (cl-1180): once nothing is left to start, a place that comes free at once helps a range in flight. A range
//! behind what a median request takes (`BEHIND`) gives its back away a chunk at a time (`CHUNK`), and once it has one chunk
//! left is raced by more requests at once, the first to its end stopping the rest (BitTorrent's end game); a range moving
//! at the median is halved at a chunk's edge only while that pays (`SPLIT`, aria2's dynamic split). No tick: a place
//! coming free and a range's due are the events. The bulk, with something always waiting to start, never sees it.
//!
//! - **Order.** The queue is a plain number, smaller first; equal numbers go in arrival order. Its
//!   high 32 bits name a job (Engine's: a run, in job order), its low ones a part within it. An
//!   object wanted twice is downloaded once, at the more urgent of its numbers. Requests take their
//!   places in line as their object starts, so an object's ranges run together. A place that comes
//!   free while an earlier job's object is still in flight takes the back half of its range instead
//!   of starting a later job's: one job's download at a time at full speed, its tail never shared
//!   with the next (cl-905); a job's own parts follow one another with the link full. A task nothing
//!   wants stops (cl-686).
//! - **Giving way.** Places go to the most urgent waiting range first. Every place taken, a range in flight gives
//!   its place up at its next bytes to one waiting at an earlier job's order, and asks again from the byte it reached.
//!   While an object at order 0 is under way (an emergency: what a running call reads now), every other request gives
//!   way at its next bytes and nothing else starts, in every downloader of the process (`LINK`), so it has the whole
//!   link; then the rest go on (cl-966). Software (order 1: an install's or an update's files) never waits for it.
//!   While a need is under way (a weight before `BACKGROUND`: what a run reads before it starts), no background weight
//!   starts and one in flight gives way at its next bytes, in every downloader of the process too: a guess never takes
//!   the link from what a run waits on (cl-1101). They wait the same while a call starts cold ([`starting`]), until its
//!   models are loaded: an extra takes no disk, link or page cache from a request's start (cl-1118).
//! - **Sharing (cl-1007).** Orders 0 and 1 are never paced. Weights (every later order) take the whole link, except while an
//!   install downloads beside them ([`installing`]): its process group's own sockets, read once a second
//!   ([`install_received`]), tell when it does and at what rate. Then the weights yield at once to a sixteenth of the most
//!   the link has carried, and grow into whatever room the install leaves beyond its own rate: their reads are paced (the
//!   receive window slows the sender) and their requests in flight capped. Where the install's sockets can't be read (macOS,
//!   Windows), the weights take half the link while it runs.
//! - **Tiers.** The local store, then the volume (when one is bound), then the origin. Every byte
//!   enters the store's admission, which hashes it: wrong bytes are never admitted. A process sharing
//!   the store that is fetching an object is waited for, not raced (tfs-142).
//! - **Cut or killed.** What landed stays in the store's `tmp/` ([`Store::partial`]), and the next
//!   fetch asks only for the rest (tfs-143).
//! - **Every answer that is not 2xx is logged** with its object, range and attempt, and counted.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, HashMap, VecDeque};
use std::io::Read;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use futures_util::stream::{FuturesUnordered, StreamExt};
use tokio::sync::{mpsc, oneshot, watch, Notify, Semaphore};

use super::ask::{self, Backoff};
use super::net::{shown, Client, GetError};
use super::origin::{HttpLocation, Location, Origin};
use super::volume::{blocking, VolumeOrigin, Wrote, STEP};
use super::Tier;
use crate::store::{Partial, Store, Stretch};
use crate::err::{refuse, Code, Refusal, Result};
use crate::format::ObjectRef;
use crate::sha256::{hex, Sha256};

/// A range: 16 MiB. A request to R2 for never-read bytes pays a fixed start, so 4 MiB ranges moved
/// 3-4 MB/s each and 8 MiB about 7.5 (11-04). A dripping one is shared out by stealing (`STEAL`).
const PART: u64 = 16 << 20;
/// Bytes a request gathers before writing them: the most a cut loses per request.
const WRITE_BYTES: usize = 256 << 10;
const VOLUME_READS: usize = 8;
const WRITE_BACKS: usize = 2;
/// A volume read that takes no step for this long leaves the volume out (the network's stall rule).
const VOLUME_STALL: Duration = Duration::from_secs(30);
/// The least a cut gives away.
const STEAL: u64 = 512 << 10;
/// R2 fills a cold object an aligned MiB at a time: a request inside a chunk being filled waits for that fill, and
/// requests on other chunks fill theirs side by side (tfs-141). Cuts fall on chunk edges. Cut at any byte and halved
/// on a 500 ms tick, a 16 MiB object's crawling last 13 MiB took 4.4 s as 26 requests at 24-425 KB/s (hougetsu, 11-17).
const CHUNK: u64 = 1 << 20;
/// A range is behind once it has taken `BEHIND` times what a median request takes for its bytes (the median first byte,
/// then the bytes at the median rate) since its request began or it was last raced. At the end, one with more than a chunk
/// left gives its last chunk to each place that comes free; one with a chunk left is raced by `COPIES` requests at once on
/// other connections, each from the furthest its race reached, at most `HEDGES` a range. A tail that sent 16 KiB every
/// 27 s, under the 30 s stall, held a run 15 min (tfs-149, run 47820).
const BEHIND: f64 = 2.0;
const COPIES: u32 = 2;
const HEDGES: u32 = 4;
/// The base global duplicate allowance (plus 1/16 of received bytes); every task also gets
/// at least `TASK_DUPLICATE_FLOOR` (4 MiB) so earlier hedges can never permanently latch off tail hedging.
const DUPLICATE: u64 = 64 << 20;
const TASK_DUPLICATE_FLOOR: u64 = 4 << 20;
/// Minimum streaming body duration before judging a range as a pathological dead drip.
const MIN_DRIP_WINDOW: Duration = Duration::from_secs(30);
/// Pathological-drip floor (1 KiB/s) once `MIN_DRIP_WINDOW` has elapsed: catches a broken edge
/// dribbling 1 B / 25 s under the 30 s stall timer without penalizing slow links or R2 cold fills
/// (tfs-311).
const MIN_DRIP_RATE: f64 = (1 << 10) as f64;

fn can_hedge(task_duplicated: u64, task_length: u64, global_duplicated: u64, global_received: u64) -> bool {
    let task_cap = (task_length / 4).max(TASK_DUPLICATE_FLOOR);
    if task_duplicated >= task_cap {
        return false;
    }
    if task_duplicated < TASK_DUPLICATE_FLOOR {
        return true;
    }
    let global_cap = DUPLICATE.saturating_add(global_received / 16);
    global_duplicated < global_cap
}

fn dead_drip(elapsed: Duration, bytes: u64) -> bool {
    elapsed >= MIN_DRIP_WINDOW && (bytes as f64 / elapsed.as_secs_f64()) < MIN_DRIP_RATE
}

fn use_fresh_connection(attempt: u32, hedged: bool) -> bool {
    attempt >= 2 || hedged
}
/// The medians are of the last `SAMPLES` requests (`Speeds`); before any has said, a first byte and a rate. A first byte
/// from R2 can take seconds (tfs-141), and through a slow proxy every one does (tfs-149: 78 hedges of 500 first asks).
const SAMPLES: usize = 64;
const FIRST_BYTE: Duration = Duration::from_secs(2);
const TYPICAL: f64 = 2e6;
/// A range not behind is halved at the end only while what it has left takes `SPLIT` median first bytes at the median rate:
/// a cut costs a first byte and what its request has in flight. Cutting every range a free place found mid-download cost
/// 100-130 MB and 9% of the middle's speed (oberon, 11-17, 700 cuts a download).
const SPLIT: f64 = 4.0;
/// The ramp (AWS CRT's): requests in flight start at `START` and double each `WINDOW` while the bytes
/// received grow by `GAIN`, up to the cap. A doubling that hasn't shown is judged once its requests could deliver (from their
/// median first byte, over a range at the median rate) and given back if it didn't pay; the level settles, and probes again
/// after `REPROBE` such times. An error or a timeout halves them, once a window, down to `MIN_STREAMS`, and the ramp probes again.
const START: usize = 8;
const MIN_STREAMS: usize = 1;
const WINDOW: Duration = Duration::from_millis(500);
const GAIN: f64 = 1.1;
const REPROBE: u32 = 8;

/// The job a queue order names: its high 32 bits.
fn job(priority: u64) -> u64 {
    priority >> 32
}

/// What a running call reads now (`model_need`): first, and every weight waits for it in every downloader (cl-966).
pub const EMERGENCY: u64 = 0;
/// Software: an install's or a machine update's files. Never held or paced; weights yield to it (cl-1007).
pub const SOFTWARE: u64 = 1;

/// Background weights: every order from here on (Engine's: fetched ahead, guesses, prepared, warm sets). They wait for
/// every need (cl-1101).
pub const BACKGROUND: u64 = 2 + (1 << 62);

/// Weights: every order after software's, the ones that wait for an emergency and share the link with an install.
fn weights(order: u64) -> bool {
    order > SOFTWARE
}

/// A need: a weight a run waits on before it starts, which every background weight waits for.
fn need(order: u64) -> bool {
    weights(order) && order < BACKGROUND
}

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// One object being fetched, and everyone waiting for it.
pub(crate) struct Task {
    pub object: ObjectRef,
    origin: Arc<dyn Origin>,
    priority: AtomicU64,
    /// Everyone who wants it wants it as a model's (`Want::model`).
    model: AtomicBool,
    waiters: AtomicUsize,
    started: AtomicBool,
    /// Bytes here: those an earlier fetch left, and those arrived since.
    received: AtomicU64,
    /// Those an earlier fetch had left, which this one did not fetch.
    kept: AtomicU64,
    /// Where it is (`Phase`), and when it last moved: its phase changed or its bytes grew (Unix ms).
    phase: AtomicU8,
    moved_ms: AtomicU64,
    /// Its requests, the attempts in a row that moved nothing, and the slow tails asked again (`HEDGES`).
    asked: AtomicU32,
    unanswered: AtomicU32,
    hedged: AtomicU32,
    /// Duplicate bytes spent hedging this task's slow tails.
    duplicated: AtomicU64,
    /// Bytes it received that another request had already brought, or past a range's end a cut moved back.
    extra: AtomicU64,
    /// Its slowest range: how long it took, and its bytes.
    slowest: Mutex<(Duration, u64)>,
    /// Where the origin redirected this object: its other ranges ask there directly for the
    /// object's lifetime until storage refuses it, regardless of `Cache-Control` (xs-210).
    delivery: Mutex<Option<String>>,
    /// One request asks the origin where the object is; its other ranges wait for that answer's head.
    locating: AtomicBool,
    located: watch::Sender<bool>,
    /// Where its origin said to read it once storage refused the bearer URL first located (`Origin::renew`).
    renewed: Mutex<Option<Location>>,
    /// Whether the Hub/origin answered that this object is public and safe to write back to the
    /// shared datacenter volume (tfs-309).
    write_back: AtomicBool,
    /// Its last waiter left.
    left: Notify,
    done: watch::Sender<Option<std::result::Result<Tier, Refusal>>>,
}

impl Task {
    pub(crate) fn received(&self) -> u64 {
        self.received.load(Ordering::Acquire).min(self.object.length)
    }

    pub(crate) fn kept(&self) -> u64 {
        self.kept.load(Ordering::Acquire)
    }

    fn enter(&self, phase: Phase) {
        self.phase.store(phase as u8, Ordering::Release);
        self.moved_ms.store(unix_ms(), Ordering::Release);
    }

    fn gained(&self, bytes: u64) {
        self.received.fetch_add(bytes, Ordering::AcqRel);
        let _ = self.phase.compare_exchange(Phase::Origin as u8, Phase::Receiving as u8, Ordering::AcqRel, Ordering::Acquire);
        self.moved_ms.store(unix_ms(), Ordering::Release);
    }
}

/// Where an object's task is: waiting for a request, looking here and at the datacenter volume,
/// reading the volume, asking the origin, or receiving the origin's bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Phase {
    Queued,
    Starting,
    Volume,
    Origin,
    Receiving,
}

impl Phase {
    fn of(value: u8) -> Phase {
        match value {
            1 => Phase::Starting,
            2 => Phase::Volume,
            3 => Phase::Origin,
            4 => Phase::Receiving,
            _ => Phase::Queued,
        }
    }
}

impl std::fmt::Display for Phase {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Phase::Queued => "queued",
            Phase::Starting => "starting",
            Phase::Volume => "reading the datacenter volume",
            Phase::Origin => "connecting to the origin",
            Phase::Receiving => "receiving from the origin",
        })
    }
}

/// An object's task as its waiters see it (`Fetcher::fetching`): where it is, its bytes so far
/// of its length, when it last moved (Unix ms), how many wait for it, the attempts in a row
/// that moved nothing, and its slow tails asked again on another connection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fetching {
    pub phase: Phase,
    pub reached: u64,
    pub length: u64,
    pub moved_unix_ms: u64,
    pub waiters: usize,
    pub unanswered: u32,
    pub hedged: u32,
}

/// Downloaders made in this process, for their lines.
static DOWNLOADERS: AtomicU64 = AtomicU64::new(0);

/// The one link every downloader of this process shares, whichever store each fills (Engine's: one per project's
/// store): how many have an emergency under way, how many a need, how many calls start cold ([`starting`]), and each
/// downloader, woken when the last one ends. While any has an emergency, every other downloader's requests wait as its
/// own do; while any has a need or a call starts cold, every background weight does.
struct Link {
    urgent: AtomicUsize,
    needing: AtomicUsize,
    starting: AtomicUsize,
    sharers: Mutex<Vec<std::sync::Weak<Shared>>>,
}

static LINK: Link = Link {
    urgent: AtomicUsize::new(0),
    needing: AtomicUsize::new(0),
    starting: AtomicUsize::new(0),
    sharers: Mutex::new(Vec::new()),
};

impl Link {
    /// A downloader's emergencies ended; the last on the link, what waits in every downloader asks again.
    fn left(&self) {
        if self.urgent.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.calmed();
        }
    }

    /// A downloader's needs ended; the last on the link, the background weights of every downloader ask again.
    fn met(&self) {
        if self.needing.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.calmed();
        }
    }

    /// Whether a weight at `order` waits for another downloader's work: any weight for an emergency, a background
    /// one for a need or a call starting cold.
    fn holds(&self, order: u64) -> bool {
        self.urgent.load(Ordering::Acquire) > 0
            || order >= BACKGROUND && (self.needing.load(Ordering::Acquire) > 0 || self.starting.load(Ordering::Acquire) > 0)
    }

    fn calmed(&self) {
        lock(&self.sharers).retain(|sharer| match sharer.upgrade() {
            Some(shared) => {
                shared.moved.notify_waiters();
                shared.queued.notify_waiters();
                true
            }
            None => false,
        });
    }
}

/// The weights' share of the link (cl-1007), across every downloader of the process.
static SHARE: std::sync::LazyLock<Share> = std::sync::LazyLock::new(Share::default);

/// What the link carried in the windows it set the pace, across every downloader of the process (th-405): each one's ramp
/// window with every place taken and more to take, bytes arriving through it and the one before, the weights unpaced. A lone
/// small request, a stall, a tail's last ranges and a download held to a share measure what is asked of the link, or its
/// latency, and count nothing. [`sustained`] hears each window.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Sustained {
    pub bytes: u64,
    /// The windows' time; two downloaders' that overlap count once.
    pub time: Duration,
}

struct Sustain {
    told: watch::Sender<Sustained>,
    /// When the last window counted ended.
    last: Mutex<Option<Instant>>,
}

static SUSTAIN: std::sync::LazyLock<Sustain> =
    std::sync::LazyLock::new(|| Sustain { told: watch::Sender::new(Sustained::default()), last: Mutex::default() });

impl Sustain {
    /// A downloader's window ending `now`, in which the link set the pace of `bytes`.
    fn window(&self, bytes: u64, now: Instant) {
        let mut last = lock(&self.last);
        let from = now.checked_sub(WINDOW).unwrap_or(now);
        let from = last.map_or(from, |last| last.max(from));
        *last = Some(now);
        self.told.send_modify(|sustained| {
            sustained.bytes += bytes;
            sustained.time += now.saturating_duration_since(from);
        });
    }
}

/// Every window the link set the pace in, as it ends: the bytes and time of them all since the process started.
pub fn sustained() -> watch::Receiver<Sustained> {
    SUSTAIN.told.subscribe()
}

/// An install under way on this computer, until it drops ([`installing`]).
pub struct Installing(());

/// Until the guard drops, an install is under way: while it downloads (its packages from their index, its files here at
/// [`SOFTWARE`]), the weights of every downloader of the process leave it the link but a share (cl-1007). What it downloads
/// comes from [`install_received`]; where that can't be read, the weights take half the link while it runs.
pub fn installing() -> Installing {
    if SHARE.installs.fetch_add(1, Ordering::AcqRel) == 0 {
        *lock(&SHARE.install) = Install::default();
    }
    Installing(())
}

/// What the install under way received over the network since its last word, its process group's own sockets read once a second
/// (`platform::net::Received`); None where they can't be read.
pub fn install_received(bytes: Option<u64>) {
    let mut install = lock(&SHARE.install);
    let now = Instant::now();
    match bytes {
        Some(bytes) => {
            // Over the time since its last word, a second when that is long ago (a step's first).
            let seconds = install.at.map_or(1.0, |at| now.duration_since(at).as_secs_f64()).clamp(0.2, 1.0);
            (install.rate, install.at, install.readable) = (bytes as f64 / seconds, Some(now), Some(true));
        }
        None => {
            install.readable.get_or_insert(false);
        }
    }
}

impl Drop for Installing {
    fn drop(&mut self) {
        if SHARE.installs.fetch_sub(1, Ordering::AcqRel) == 1 {
            SHARE.whole("the install ended");
        }
    }
}

/// A call starting cold on this computer, until it drops ([`starting`]).
pub struct Starting(());

/// Until the guard drops, a call starts cold on this computer (Engine's: its executor new or its models not loaded, until
/// its Load returns): no background weight of any downloader of the process starts, and one in flight gives way at its next
/// bytes, as while a need downloads (cl-1118). They go on the moment the last such call has loaded.
pub fn starting() -> Starting {
    if LINK.starting.fetch_add(1, Ordering::AcqRel) == 0 {
        tracing::info!("background downloads wait: a call starts cold");
    }
    Starting(())
}

impl Drop for Starting {
    fn drop(&mut self) {
        if LINK.starting.fetch_sub(1, Ordering::AcqRel) == 1 {
            tracing::info!("background downloads go on: every call that started cold has loaded");
            LINK.calmed();
        }
    }
}

/// Whether a weight at `order` reads at its share now.
fn paced(order: u64) -> bool {
    weights(order) && SHARE.paced()
}

/// A paced weight's tokens may gather for this long at most: a pause earns no flood after it.
const BURST: f64 = 0.1;
/// The share grows only after the install's rate held this long: a TCP flow takes seconds to grow into new room, and a share
/// that grew faster would fill that room first.
const STEADY: Duration = Duration::from_secs(2);
/// The link's highest rate halves over this while the weights get less than they may: what it carries now soon outweighs an
/// old high (an earlier, faster link; a congested host), which would let the weights grow into room that isn't there.
const FORGET: Duration = Duration::from_secs(3);

/// While an install downloads, the weights read at an allowance, on as few requests as it needs. It is judged once a ramp
/// window (`Share::judge`) from what the install's own sockets received (`install_received`) and what ours did.
#[derive(Default)]
struct Share {
    installs: AtomicUsize,
    /// Bytes every downloader received: weights', and the rest (emergencies, software).
    weights: AtomicU64,
    others: AtomicU64,
    /// The weights' allowance in bytes/s (f64 bits); 0 while they take the whole link.
    allowance: AtomicU64,
    /// Weight requests receiving across every downloader, and the most there may be while paced.
    flights: AtomicUsize,
    cap: AtomicUsize,
    /// What one weight request moves at full speed, bytes/s (f64 bits): the cap's unit.
    connection: AtomicU64,
    /// The install under way, as it says what it received.
    install: Mutex<Install>,
    judged: Mutex<Measured>,
    /// The allowance moved: a paced read waits for it no longer.
    changed: Notify,
}

/// One weight request's pace: what it read beyond what its share of the allowance has earned is a debt it waits out before it
/// reads again, so its kernel buffer fills and the receive window holds the sender to that pace.
#[derive(Default)]
struct Pacer {
    tokens: f64,
    at: Option<Instant>,
}

impl Pacer {
    /// Earned at `rate` since the last look, at most `BURST` of it.
    fn earn(&mut self, rate: f64) {
        let now = Instant::now();
        let earned = self.at.map_or(0.0, |at| now.duration_since(at).as_secs_f64() * rate);
        (self.tokens, self.at) = ((self.tokens + earned).min(rate * BURST), Some(now));
    }

    fn spend(&mut self, bytes: usize) {
        self.tokens -= bytes as f64;
    }
}

/// How long `Share::earned` waits to pay off negative `tokens` at `rate` bytes/s.
/// Returns `None` when `tokens` or `rate` is non-finite or non-positive so `Duration::from_secs_f64`
/// can never panic; caps each sleep to `WINDOW` so pacing re-checks live allowance and flights.
fn pace_wait(tokens: f64, rate: f64) -> Option<Duration> {
    if !tokens.is_finite() || !rate.is_finite() || rate <= 0.0 {
        return None;
    }
    if tokens >= 0.0 {
        return Some(Duration::ZERO);
    }
    let secs = -tokens / rate;
    if !secs.is_finite() || secs <= 0.0 {
        return None;
    }
    Duration::try_from_secs_f64(secs.min(WINDOW.as_secs_f64())).ok()
}

#[derive(Default)]
struct Install {
    /// Bytes/s its sockets received at its last word, and when that came; whether they can be read here.
    rate: f64,
    at: Option<Instant>,
    readable: Option<bool>,
}

#[derive(Default)]
struct Measured {
    at: Option<Instant>,
    /// The weights' and the others' bytes at the last window.
    seen: Option<(u64, u64)>,
    /// The most the link has carried, ours and the install's (bytes/s).
    capacity: f64,
    /// The weights' rate and the install's, each smoothed over about two seconds: a paced request reads in whole frames.
    weights: f64,
    install: f64,
    /// When the share last moved on its own, and the install's rate then (`STEADY`).
    decided: Option<Instant>,
    install_then: f64,
    /// An install's download is under way, and the quiet windows in a row since.
    downloading: bool,
    quiet: u32,
}

impl Share {
    fn paced(&self) -> bool {
        self.allowance.load(Ordering::Acquire) != 0
    }

    /// Every request the paced weights may have is receiving: no other starts.
    fn full(&self) -> bool {
        self.paced() && self.flights.load(Ordering::Acquire) >= self.cap.load(Ordering::Acquire)
    }

    fn counted(&self, order: u64, bytes: usize) {
        match weights(order) {
            true => &self.weights,
            false => &self.others,
        }
        .fetch_add(bytes as u64, Ordering::Relaxed);
    }

    /// A weight range that moved at `rate` unpaced: one request's worth.
    fn connected(&self, rate: f64) {
        let was = f64::from_bits(self.connection.load(Ordering::Acquire));
        let now = if was > 0.0 { 0.8 * was + 0.2 * rate } else { rate };
        self.connection.store(now.to_bits(), Ordering::Release);
    }

    /// Whether `pacer`'s request may read: its debt is earned back at its share of the allowance (each request's equal share).
    /// False when the allowance or the cap moved meanwhile: the caller sees first whether it is now one request too many.
    async fn earned(&self, pacer: &mut Pacer) -> bool {
        loop {
            let changed = self.changed.notified();
            tokio::pin!(changed);
            changed.as_mut().enable();
            let allowance = f64::from_bits(self.allowance.load(Ordering::Acquire));
            if !allowance.is_finite() || allowance <= 0.0 {
                *pacer = Pacer::default();
                return true;
            }
            let rate = allowance / self.flights.load(Ordering::Acquire).max(1) as f64;
            if !rate.is_finite() || rate <= 0.0 {
                *pacer = Pacer::default();
                return true;
            }
            pacer.earn(rate);
            if !pacer.tokens.is_finite() {
                *pacer = Pacer::default();
                return true;
            }
            if pacer.tokens >= 0.0 {
                return true;
            }
            let Some(wait) = pace_wait(pacer.tokens, rate) else {
                *pacer = Pacer::default();
                return true;
            };
            tokio::select! {
                () = tokio::time::sleep(wait) => {}
                () = changed => return false,
            }
        }
    }

    /// The weights take the whole link again; what waited for room starts.
    fn whole(&self, why: &str) {
        if self.allowance.swap(0, Ordering::AcqRel) == 0 {
            return;
        }
        self.cap.store(usize::MAX, Ordering::Release);
        self.changed.notify_waiters();
        LINK.calmed();
        tracing::info!(why, "weights take the whole link");
    }

    /// The weights read at `allowance` bytes/s on as many requests as that needs, two at least: one alone, its few packets
    /// in flight lost at a full queue, waits out TCP's retransmission timer with the weights at nothing.
    fn pace_at(&self, allowance: f64) {
        if !allowance.is_finite() || allowance <= 0.0 {
            return;
        }
        let connection = f64::from_bits(self.connection.load(Ordering::Acquire));
        let cap = match connection > 0.0 {
            true => (allowance / connection).ceil().max(2.0) as usize,
            false => 2,
        };
        let was = self.cap.swap(cap, Ordering::AcqRel);
        let before = f64::from_bits(self.allowance.swap(allowance.max(1.0).to_bits(), Ordering::AcqRel));
        // Fewer requests: each paced one wakes to give its place up if it is one too many (`Flying::shed`), before it reads.
        if cap < was {
            self.changed.notify_waiters();
        }
        if before == 0.0 || cap > was {
            LINK.calmed();
        }
    }

    /// A weight request ended: one under a full cap lets another start.
    fn landed(&self) {
        let was = self.flights.fetch_sub(1, Ordering::AcqRel);
        if self.paced() && was == self.cap.load(Ordering::Acquire) {
            LINK.calmed();
        }
    }

    /// One window of the link, judged by whichever downloader's ramp comes first.
    fn judge(&self) {
        let mut judged = lock(&self.judged);
        let now = Instant::now();
        if judged.at.is_some_and(|at| now.duration_since(at) < WINDOW / 2) {
            return;
        }
        let since = judged.at.replace(now).map(|at| now.duration_since(at));
        let counts = (self.weights.load(Ordering::Relaxed), self.others.load(Ordering::Relaxed));
        let (Some(seen), Some(since)) = (judged.seen.replace(counts), since) else { return };
        // The downloaders were idle between: measured from this window on, and what the link carried before counts for as
        // little as that long ago does (another network, another cell's shaped link).
        if since > 2 * WINDOW {
            judged.capacity *= 0.5f64.powf(since.as_secs_f64() / FORGET.as_secs_f64());
            return;
        }
        let seconds = since.as_secs_f64();
        let (weights, others) = (counts.0.saturating_sub(seen.0) as f64 / seconds, counts.1.saturating_sub(seen.1) as f64 / seconds);
        let (rate, readable) = {
            let install = lock(&self.install);
            // A word more than two of its seconds old: the step that said it ended, and nothing downloads.
            (install.at.filter(|at| now.duration_since(*at) < 2 * Duration::from_secs(1)).map_or(0.0, |_| install.rate), install.readable)
        };
        // The install's download: its own sockets', with our software and emergency reads.
        let install = rate + others;
        let link = weights + install;
        // The most the link carries. Weights with requests out that get less than they may (unpaced, or under their
        // allowance) are held back by the link, which carries what it moved now: an old high halves every `FORGET`. Held to
        // their allowance, they leave room by design, and only a higher rate moves it.
        let allowance = f64::from_bits(self.allowance.load(Ordering::Acquire));
        (judged.weights, judged.install) = (0.7 * judged.weights + 0.3 * weights, 0.7 * judged.install + 0.3 * install);
        let limited = self.flights.load(Ordering::Acquire) > 0 && (allowance == 0.0 || judged.weights < 0.8 * allowance);
        let link = link.min(judged.weights + judged.install);
        judged.capacity = match limited {
            true => link.max(judged.capacity * 0.5f64.powf(seconds / FORGET.as_secs_f64())),
            false => link.max(judged.capacity),
        };
        let capacity = judged.capacity;
        if self.installs.load(Ordering::Acquire) == 0 || capacity <= 0.0 {
            judged.downloading = false;
            drop(judged);
            return self.whole("no install under way");
        }
        // Its sockets can't be read here: half the link while it runs, so neither starves the other.
        if readable != Some(true) {
            let blind = !self.paced();
            drop(judged);
            self.pace_at(capacity / 2.0);
            if blind {
                tracing::info!(capacity_mb_s = capacity / 1e6, "an install runs and its downloads can't be read here: weights take half the link");
            }
            return;
        }
        let quiet = install <= capacity / 1024.0;
        let floor = (capacity / 16.0).max(1.0);
        let next = match (judged.downloading, quiet) {
            (false, true) => {
                drop(judged);
                return self.whole("the install downloads nothing now");
            }
            (true, true) => {
                judged.quiet += 1;
                if judged.quiet < 2 {
                    return;
                }
                judged.downloading = false;
                drop(judged);
                return self.whole("the install's download paused");
            }
            // It started: the weights yield at once, then grow into what it leaves.
            (false, false) => {
                (judged.downloading, judged.quiet, judged.decided, judged.install_then) = (true, 0, Some(now), install);
                floor
            }
            // Each `STEADY`: the install slowed, so the weights took what it needed: half as much, never under the floor. It held
            // steady (it takes no more) with room beyond what it moves: a floor more. Rising, it is growing into the room: as is.
            (true, false) => {
                judged.quiet = 0;
                if judged.decided.is_some_and(|at| now.duration_since(at) < STEADY) {
                    allowance
                } else {
                    let (rate, then) = (judged.install, judged.install_then);
                    (judged.decided, judged.install_then) = (Some(now), rate);
                    let spare = (capacity - judged.weights - rate).max(0.0);
                    if rate < 0.8 * then {
                        allowance / 2.0
                    } else if rate <= 1.1 * then && spare > rate {
                        allowance + floor
                    } else {
                        allowance
                    }
                }
            }
        }
        .clamp(floor, capacity.max(floor));
        drop(judged);
        self.pace_at(next);
        let mb = |rate: f64| (rate / 1e4).round() / 1e2;
        tracing::info!(install_mb_s = mb(install), weights_mb_s = mb(weights), capacity_mb_s = mb(capacity), allowance_mb_s = mb(next),
            requests = self.cap.load(Ordering::Acquire), "link shared with an install");
    }
}

/// A weight range's request, among the share's (`Share::flights`) until it ends or gives its place up.
struct Flying(bool);

impl Flying {
    /// A place among the weights' requests for a range at `order` (any other needs none): None while the paced weights
    /// have every request they may.
    fn reserve(order: u64) -> Option<Flying> {
        if !weights(order) {
            return Some(Flying(false));
        }
        if !SHARE.paced() {
            SHARE.flights.fetch_add(1, Ordering::AcqRel);
            return Some(Flying(true));
        }
        let cap = SHARE.cap.load(Ordering::Acquire);
        SHARE.flights.try_update(Ordering::AcqRel, Ordering::Acquire, |n| (n < cap).then_some(n + 1)).ok().map(|_| Flying(true))
    }

    /// Whether it gives its place up: the paced weights have more requests receiving than their cap, one each surplus.
    fn shed(&mut self, order: u64) -> bool {
        if !self.0 || !weights(order) || !SHARE.paced() {
            return false;
        }
        let cap = SHARE.cap.load(Ordering::Acquire);
        let shed = SHARE.flights.try_update(Ordering::AcqRel, Ordering::Acquire, |n| (n > cap).then(|| n - 1)).is_ok();
        self.0 &= !shed;
        shed
    }
}

impl Drop for Flying {
    fn drop(&mut self) {
        if self.0 {
            SHARE.landed();
        }
    }
}

fn unix_ms() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64)
}

/// A place in a task's line of waiters; dropping it gives the place up.
pub(crate) struct Waiter {
    task: Arc<Task>,
    answer: watch::Receiver<Option<std::result::Result<Tier, Refusal>>>,
}

impl Waiter {
    pub(crate) fn task(&self) -> Arc<Task> {
        Arc::clone(&self.task)
    }

    pub(crate) async fn wait(mut self) -> Result<Tier> {
        let answer = self.answer.wait_for(Option::is_some).await;
        match answer.as_deref() {
            Ok(Some(answer)) => answer.clone(),
            _ => refuse(Code::TRANSFER_FAILED, format!("{}: the fetcher closed", self.task.object.sha256)),
        }
    }
}

impl Drop for Shared {
    /// Gone with an emergency or a need still counted, it leaves the link.
    fn drop(&mut self) {
        if self.on_link.swap(false, Ordering::AcqRel) {
            LINK.left();
        }
        if self.needing.swap(false, Ordering::AcqRel) {
            LINK.met();
        }
    }
}

impl Drop for Waiter {
    fn drop(&mut self) {
        if self.task.waiters.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.task.left.notify_one();
        }
    }
}

#[derive(Default)]
struct Queue {
    tasks: HashMap<String, Arc<Task>>,
    heap: BinaryHeap<Reverse<(u64, u64, String)>>,
    seq: u64,
    /// Its tasks at order 0 (emergencies).
    urgent: usize,
    /// Its tasks at a need's order (`need`), started or not.
    needed: usize,
}

impl Queue {
    /// The order past which every weight waits: 0 during an emergency, the last need's order while a need is under
    /// way, else none.
    fn floor(&self) -> u64 {
        match (self.urgent, self.needed) {
            (0, 0) => u64::MAX,
            (0, _) => BACKGROUND - 1,
            _ => EMERGENCY,
        }
    }

    /// A task at `order` joins its count (`by` 1) or leaves it (-1): an emergency's, or a need's.
    fn count(&mut self, order: u64, by: isize) {
        if order == EMERGENCY {
            self.urgent = self.urgent.saturating_add_signed(by);
        } else if need(order) {
            self.needed = self.needed.saturating_add_signed(by);
        }
    }

    /// `task` leaves the queue, unless a task of its own already took its object's place.
    fn remove(&mut self, task: &Arc<Task>) {
        if self.tasks.get(&task.object.sha256).is_some_and(|t| Arc::ptr_eq(t, task)) {
            self.tasks.remove(&task.object.sha256);
            self.count(task.priority.load(Ordering::Acquire), -1);
        }
    }

    /// Whether nothing wants `task`; then it leaves the queue in the same step, under the queue's
    /// lock, so a want after that starts a task of its own and never joins one that is ending.
    fn unwanted(&mut self, task: &Arc<Task>) -> bool {
        let unwanted = task.waiters.load(Ordering::Acquire) == 0;
        if unwanted {
            self.remove(task);
        }
        unwanted
    }
}

/// What the Fetcher shares with its dispatcher and transfers.
pub(crate) struct Shared {
    pub store: Arc<Store>,
    pub client: Client,
    pub volume: Option<VolumeOrigin>,
    queue: Mutex<Queue>,
    queued: Notify,
    /// A task's order moved earlier (`want`), the floor rose or the weights' share widened: what waits for a place asks again.
    moved: Notify,
    /// `Queue::floor`, read without the queue's lock.
    floor: AtomicU64,
    /// When the floor last moved, and what had been received by then (`floor_moved`).
    floor_since: Mutex<(Instant, u64)>,
    /// Its own runtime, which says each move of the floor: a caller's thread may say nothing (a project's).
    runtime: tokio::runtime::Handle,
    /// Which downloader it is, of the process's: each project has its own.
    id: u64,
    /// Whether it counts in `LINK.urgent`: an emergency of its own is under way.
    on_link: AtomicBool,
    /// Whether it counts in `LINK.needing`: a need of its own is under way.
    needing: AtomicBool,
    closed: AtomicBool,
    closing: Notify,
    /// Requests in flight, across every object, as many as the ramp allows (`Pace`).
    slots: Arc<Slots>,
    pace: Mutex<Pace>,
    /// Ranges in flight, for free places to take from.
    flights: Mutex<Vec<Arc<Flight>>>,
    /// What its last requests took: the end game's measure of behind (`BEHIND`).
    speeds: Mutex<Speeds>,
    /// Bytes the end game's races asked for since the downloader was last idle (`DUPLICATE`).
    duplicated: AtomicU64,
    /// Tasks and write-backs not yet ended.
    busy: AtomicUsize,
    settle: Notify,
    /// `busy` left 0: the ramp wakes.
    started: Notify,
    volume_reads: Semaphore,
    write_backs: Semaphore,
    #[cfg(test)]
    write_back_gate: Mutex<Option<watch::Receiver<bool>>>,
    pub late: Late,
    pub stats: Counters,
}

#[derive(Default)]
pub(crate) struct Counters {
    pub requests: AtomicU64,
    pub retries: AtomicU64,
    /// Back halves taken from ranges in flight by free places.
    pub steals: AtomicU64,
    /// Slow tails asked again on another connection (`HEDGES`).
    pub hedges: AtomicU64,
    /// Bytes received twice, or past a range's end a cut moved back (`Task::extra`).
    pub extra: AtomicU64,
    /// Bytes received from the origin, and the pacing windows (in ms) any of them arrived in, with the bytes of those
    /// windows: the time the machine was pulling, with no wait in a queue or between pulls in it, nor a window the
    /// weights were paced in (cl-1007).
    pub received: AtomicU64,
    pub receiving_ms: AtomicU64,
    pub unpaced: AtomicU64,
    /// Bytes read off the volume into the store, and the pacing windows (in ms) any of them came in: what its tier moves.
    pub volume_read: AtomicU64,
    pub volume_reading_ms: AtomicU64,
    pub volume_written: AtomicU64,
    pub volume_skipped: AtomicU64,
    /// Answers that were not 2xx, by status.
    pub statuses: Mutex<BTreeMap<u16, u64>>,
}

/// How one request ended short of its range.
enum Failed {
    /// Ask again (after the answer's stated wait, when it gave one).
    Again(String, Option<Duration>),
    /// Pathological dead drip (< 1 KiB/s over 30 s): reconnect on a fresh socket and count toward
    /// consecutive non-progress `ATTEMPTS` (tfs-311).
    DeadDrip(String),
    Fatal(Refusal),
    /// It gave its place up to a more urgent range (`Slots::outranked`): its bytes so far stay, and it asks again from there.
    GaveWay,
    /// Storage refused a bearer URL (the second): the origin may have another (`Origin::renew`).
    Renew(String, String),
}

impl From<Refusal> for Failed {
    fn from(refusal: Refusal) -> Failed {
        Failed::Fatal(refusal)
    }
}

/// How a file read ended.
enum FileRead {
    /// Every byte written, for commit to judge.
    Done,
    Absent,
    /// Abandoned as silent; the operation may still be blocked.
    Stuck(String),
    Failed(Refusal),
}

/// A range in flight as its stealers see it: the bytes it reached and the byte it ends at, which a
/// steal moves back. A request's has its object's task, whose order says who helps it first, and
/// where what was taken goes (`ranges`).
struct Flight {
    span: Mutex<(u64, u64)>,
    taken: Option<Taken>,
    /// The requests racing over its bytes, itself among them.
    race: Arc<Race>,
    /// How its race moves, for `Shared::hedge`.
    judged: Mutex<Judged>,
    /// Another of its race reached the end: its request stops where it is.
    cut: AtomicBool,
    stop: Notify,
}

/// When its race was last judged (or its request began) and its front then; its hedges so far, those its last verdict still
/// owes, and how far behind it was then.
struct Judged {
    since: Instant,
    seen: u64,
    hedges: u32,
    owed: u32,
    late: Duration,
}

/// What a race may take before it is behind: `BEHIND` times a median request's first byte and its bytes since `seen` at the
/// median rate, from `since`.
fn due(judged: &Judged, end: u64, (rate, first): (f64, Duration)) -> Instant {
    let seconds = BEHIND * (first.as_secs_f64() + end.saturating_sub(judged.seen) as f64 / rate);
    judged.since + Duration::try_from_secs_f64(seconds).unwrap_or(Duration::MAX).min(Duration::from_secs(3600))
}

/// Where a range behind gives its back away: its last chunk edge that leaves a back of at least `STEAL` past `reached`.
fn back(reached: u64, end: u64) -> Option<u64> {
    let at = end.saturating_sub(STEAL) / CHUNK * CHUNK;
    (at > reached).then_some(at)
}

/// Where a range `[reached, end)` is halved: the chunk edge nearest its middle that leaves a back of at least `STEAL`.
fn edge(reached: u64, end: u64) -> Option<u64> {
    let middle = reached + end.saturating_sub(reached) / 2;
    let below = middle / CHUNK * CHUNK;
    [below, below + CHUNK].into_iter().filter(|&at| at > reached && end.saturating_sub(at) >= STEAL).min_by_key(|&at| at.abs_diff(middle))
}

/// What the last `SAMPLES` requests took: their first bytes, and the rate of those that moved a chunk or more after it.
#[derive(Default)]
struct Speeds {
    firsts: VecDeque<Duration>,
    rates: VecDeque<f64>,
}

impl Speeds {
    fn first(&mut self, took: Duration) {
        self.firsts.push_back(took);
        if self.firsts.len() > SAMPLES {
            self.firsts.pop_front();
        }
    }

    fn rate(&mut self, rate: f64) {
        self.rates.push_back(rate);
        if self.rates.len() > SAMPLES {
            self.rates.pop_front();
        }
    }

    /// The median rate and first byte.
    fn medians(&self) -> (f64, Duration) {
        fn median<T: Copy + PartialOrd>(samples: &VecDeque<T>) -> Option<T> {
            let mut sorted: Vec<T> = samples.iter().copied().collect();
            sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            sorted.get(sorted.len() / 2).copied()
        }
        (median(&self.rates).unwrap_or(TYPICAL).max(1.0), median(&self.firsts).unwrap_or(FIRST_BYTE))
    }
}

impl Flight {
    fn stopped(&self) -> bool {
        self.cut.load(Ordering::Acquire)
    }

    /// Another of its race reached the end: its request stops where it is.
    fn halt(&self) {
        let mut span = lock(&self.span);
        span.1 = span.0;
        self.cut.store(true, Ordering::Release);
        self.stop.notify_one();
    }
}

/// A range's request and its hedges, asking for the same tail: what it counts is past the furthest any reached (a byte
/// two of them receive counts once), and the first to reach its end stops the rest.
struct Race {
    front: Mutex<u64>,
    members: Mutex<Vec<std::sync::Weak<Flight>>>,
    /// One reached its end: a hedge that joins now stops at once.
    done: AtomicBool,
}

impl Race {
    fn front(&self) -> u64 {
        *lock(&self.front)
    }

    /// The bytes `reached` moves the race past its front.
    fn advance(&self, reached: u64) -> u64 {
        let mut front = lock(&self.front);
        let gained = reached.saturating_sub(*front);
        *front = (*front).max(reached);
        gained
    }

    /// `winner` reached its end: every other member stops where it is, and one that joins later at once.
    fn won(&self, winner: &Flight) {
        let members = lock(&self.members);
        self.done.store(true, Ordering::Release);
        for member in members.iter().filter_map(std::sync::Weak::upgrade) {
            if !std::ptr::eq(Arc::as_ptr(&member), winner) {
                member.halt();
            }
        }
    }

    /// `flight` runs in this race, stopped at once when it is over (a hedge sent as its first reached the end).
    fn join(&self, flight: &Arc<Flight>) {
        let mut members = lock(&self.members);
        members.push(Arc::downgrade(flight));
        if self.done.load(Ordering::Acquire) {
            flight.halt();
        }
    }
}

/// What a free place does for a range in flight: takes its back half, or races its slow tail (a hedge).
enum Take {
    Half(u64, u64, Slot),
    Hedge(Arc<Race>, u64, u64, Slot),
}

impl Take {
    fn slot(self) -> Slot {
        match self {
            Take::Half(_, _, slot) | Take::Hedge(_, _, _, slot) => slot,
        }
    }
}

/// A request's range's object, and where a back half taken from it, or a hedge of its tail, goes.
type Taken = (Arc<Task>, mpsc::UnboundedSender<Take>);

/// One range of an object, its bytes written at their offsets as they arrive (`WRITE_BYTES` at a time,
/// off the runtime), registered among the ranges in flight while it lives.
struct Part<'s> {
    shared: &'s Shared,
    flight: Arc<Flight>,
    /// True when this part was spawned as a `Take::Hedge` tail race.
    hedged: bool,
    /// Bytes received; those before `written` are in the store, the rest in `buffer`.
    reached: u64,
    written: u64,
    writer: Option<Stretch>,
    buffer: Vec<u8>,
}

impl<'s> Part<'s> {
    /// A range of `[from, end)`; with `taken`, one free places may take from or hedge (a request's, not a file's); with
    /// `race`, a hedge in that range's race.
    fn new(shared: &'s Shared, admission: &Partial, from: u64, end: u64, taken: Option<Taken>, race: Option<Arc<Race>>) -> Result<Part<'s>> {
        let stealable = taken.is_some();
        let hedged = race.is_some();
        let race = race.unwrap_or_else(|| Arc::new(Race { front: Mutex::new(from), members: Mutex::default(), done: AtomicBool::new(false) }));
        let flight = Arc::new(Flight {
            span: Mutex::new((from, end)),
            taken,
            race: Arc::clone(&race),
            judged: Mutex::new(Judged { since: Instant::now(), seen: from, hedges: 0, owed: 0, late: Duration::ZERO }),
            cut: AtomicBool::new(false),
            stop: Notify::new(),
        });
        race.join(&flight);
        if stealable {
            lock(&shared.flights).push(Arc::clone(&flight));
        }
        let writer = if stealable || hedged { admission.writer_of_many() } else { admission.writer() };
        Ok(Part { shared, flight, hedged, reached: from, written: from, writer: Some(writer), buffer: Vec::new() })
    }

    fn end(&self) -> u64 {
        lock(&self.flight.span).1
    }

    /// `data` onto the range, up to its end, which a steal may have moved back: whether it wants more.
    async fn push(&mut self, task: &Task, data: &[u8]) -> Result<bool> {
        let (take, end) = {
            let mut span = lock(&self.flight.span);
            let take = (span.1.saturating_sub(span.0) as usize).min(data.len());
            span.0 += take as u64;
            (take, span.1)
        };
        self.buffer.extend_from_slice(&data[..take]);
        self.reached += take as u64;
        let gained = self.flight.race.advance(self.reached);
        task.gained(gained);
        let extra = (data.len() as u64).saturating_sub(gained);
        if extra > 0 {
            task.extra.fetch_add(extra, Ordering::Relaxed);
            self.shared.stats.extra.fetch_add(extra, Ordering::Relaxed);
        }
        if self.buffer.len() >= WRITE_BYTES {
            self.flush().await?;
        }
        Ok(self.reached < end)
    }

    async fn flush(&mut self) -> Result<()> {
        if self.buffer.is_empty() {
            return Ok(());
        }
        let (Some(mut writer), bytes, at) = (self.writer.take(), std::mem::take(&mut self.buffer), self.written) else {
            return refuse(Code::IO_FAILED, "the range's writer is gone");
        };
        let last = self.reached >= self.end();
        let written = tokio::task::spawn_blocking(move || {
            let written = writer.write_at(at, &bytes).and_then(|()| if last { writer.finish() } else { Ok(()) });
            (writer, bytes, written)
        })
        .await;
        let (writer, mut bytes, written) = written.map_err(|error| Refusal { code: Code::IO_FAILED, detail: error.to_string() })?;
        written?;
        self.written += bytes.len() as u64;
        bytes.clear();
        (self.writer, self.buffer) = (Some(writer), bytes);
        Ok(())
    }
}

impl Drop for Part<'_> {
    fn drop(&mut self) {
        lock(&self.shared.flights).retain(|flight| !Arc::ptr_eq(flight, &self.flight));
    }
}

/// An object's download is one fetch's while it holds this.
type Claim = Arc<dyn Send + Sync>;

/// What is told of what a fetch left on the disk after its last waiter had gone (`Shared::late`).
type Late = Arc<OnceLock<Box<dyn Fn() + Send + Sync>>>;

/// A fetch's claim until its last write is over, a commit's too, which goes on for a fetch that's given up.
struct Claimed {
    claim: Option<Claim>,
    task: Arc<Task>,
    late: Late,
}

impl Drop for Claimed {
    fn drop(&mut self) {
        self.claim.take();
        if self.task.waiters.load(Ordering::Acquire) == 0 {
            if let Some(told) = self.late.get() {
                told();
            }
        }
    }
}

/// The partial a fetch writes, and its claim. Cut, both go to a thread that may block, as the partial's drop waits for the
/// writes under way; the object's next fetch waits for the claim.
struct Arriving(Option<(Partial, Claim)>);

impl std::ops::Deref for Arriving {
    type Target = Partial;

    fn deref(&self) -> &Partial {
        &self.0.as_ref().expect("a fetch has its partial until it commits").0
    }
}

impl Drop for Arriving {
    fn drop(&mut self) {
        if let (Some(ended), Ok(runtime)) = (self.0.take(), tokio::runtime::Handle::try_current()) {
            runtime.spawn_blocking(move || drop(ended));
        }
    }
}

/// `[from, end)` stretches of `length` not in `held`, cut at multiples of `PART`.
fn lacking(held: &[(u64, u64)], length: u64) -> Vec<(u64, u64)> {
    let mut gaps = Vec::new();
    let mut at = 0;
    for &(a, b) in held.iter().chain(std::iter::once(&(length, length))) {
        let mut from = at;
        while from < a {
            let end = ((from / PART + 1) * PART).min(a);
            gaps.push((from, end));
            from = end;
        }
        at = at.max(b);
    }
    gaps
}

#[derive(Default)]
struct Pace {
    level: usize,
    max: usize,
    /// The rate the level must beat by `GAIN`: the one it doubled on. And the bytes received when it last looked.
    last: Option<f64>,
    /// The level before the last doubling: settling gives that doubling back when it didn't pay.
    before: usize,
    /// The last window received something: this one, if it did too, was spent whole on the transfer and measures it.
    flowing: bool,
    seen: u64,
    /// The bytes read off the volume when it last looked.
    volume_seen: u64,
    /// When it last doubled, and where what it measures began (a window with demand and bytes) with the bytes received then:
    /// a doubling's own requests' first bytes, or the settled level's hold. A window without either begins it again.
    doubled: Option<Instant>,
    mark: Option<(Instant, u64)>,
    settled: bool,
    /// Nothing waits, and every place is taking from ranges in flight: a new probe.
    tail: bool,
    halved: Option<Instant>,
}

/// The places for requests in flight: as many as the ramp allows, each given back as it drops, in the
/// order asked.
struct Slots {
    places: Mutex<Places>,
    /// A place came free with nothing waiting for it: the end game takes it (`Shared::tail`).
    freed: Notify,
}

#[derive(Default)]
struct Places {
    free: usize,
    /// Places the ramp gave up that are still out: each is kept as it comes back.
    owed: usize,
    /// Who waits for a place, by order and then arrival: the most urgent first.
    waiting: BTreeMap<(u64, u64), oneshot::Sender<Slot>>,
    arrivals: u64,
}

/// A place among the requests in flight; given back, it wakes the end game unless that just found nothing for it (`unused`).
struct Slot {
    slots: Arc<Slots>,
    wake: bool,
}

impl Slot {
    /// Back with nothing to do: free again, without waking the end game that just looked.
    fn unused(mut self) {
        self.wake = false;
    }
}

/// A range's ask for a place (`Shared::place`).
type Asking<'a> = std::pin::Pin<Box<dyn std::future::Future<Output = Slot> + Send + 'a>>;

impl Slots {
    fn new(free: usize) -> Arc<Slots> {
        Arc::new(Slots { places: Mutex::new(Places { free, ..Places::default() }), freed: Notify::new() })
    }

    fn slot(self: &Arc<Self>) -> Slot {
        Slot { slots: Arc::clone(self), wake: true }
    }

    /// A place for a range at `order`.
    async fn take(self: &Arc<Self>, order: u64) -> Slot {
        let waiting = {
            let mut places = lock(&self.places);
            if places.free > 0 {
                places.free -= 1;
                return self.slot();
            }
            let (sent, waiting) = oneshot::channel();
            places.arrivals += 1;
            let arrival = places.arrivals;
            places.waiting.insert((order, arrival), sent);
            waiting
        };
        waiting.await.expect("a place's sender lives as long as its queue")
    }

    /// Whether a range in flight at `order` gives its place up: every place is taken, and a range waits for one at an
    /// earlier job's order, or at an emergency's or software's.
    fn outranked(&self, order: u64) -> bool {
        let mut places = lock(&self.places);
        if places.free > 0 {
            return false;
        }
        while let Some(first) = places.waiting.first_entry() {
            if first.get().is_closed() {
                first.remove();
                continue;
            }
            let urgent = first.key().0;
            return urgent < order && (!weights(urgent) || job(urgent) < job(order));
        }
        false
    }

    /// A free place, when nothing waits for one.
    fn idle(self: &Arc<Self>) -> Option<Slot> {
        let mut places = lock(&self.places);
        places.waiting.retain(|_, waiter| !waiter.is_closed());
        (places.free > 0 && places.waiting.is_empty()).then(|| {
            places.free -= 1;
            self.slot()
        })
    }

    /// A place back: owed to the ramp, else to the most urgent waiter still waiting, else free, which wakes the end game
    /// (`wake`).
    fn give(self: &Arc<Self>, places: &mut Places, wake: bool) {
        if places.owed > 0 {
            places.owed -= 1;
            return;
        }
        while let Some((_, waiter)) = places.waiting.pop_first() {
            match waiter.send(self.slot()) {
                Ok(()) => return,
                // Its waiter left: the same place goes on to the next.
                Err(slot) => std::mem::forget(slot),
            }
        }
        places.free += 1;
        if wake {
            self.freed.notify_one();
        }
    }

    fn add(self: &Arc<Self>, more: usize) {
        let mut places = lock(&self.places);
        (0..more).for_each(|_| self.give(&mut places, true));
    }

    fn forget(&self, gone: usize) {
        let mut places = lock(&self.places);
        let now = gone.min(places.free);
        places.free -= now;
        places.owed += gone - now;
    }

    /// Every place taken.
    fn busy(&self) -> bool {
        lock(&self.places).free == 0
    }

    /// Every place taken, with requests waiting for one.
    fn full(&self) -> bool {
        let places = lock(&self.places);
        places.free == 0 && !places.waiting.is_empty()
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        let slots = Arc::clone(&self.slots);
        slots.give(&mut lock(&slots.places), self.wake);
    }
}

impl Shared {
    pub(crate) fn new(store: Arc<Store>, client: Client, volume: Option<VolumeOrigin>, requests: usize) -> Shared {
        Shared {
            store,
            client,
            volume,
            queue: Mutex::default(),
            queued: Notify::new(),
            moved: Notify::new(),
            floor: AtomicU64::new(u64::MAX),
            floor_since: Mutex::new((Instant::now(), 0)),
            runtime: tokio::runtime::Handle::current(),
            id: DOWNLOADERS.fetch_add(1, Ordering::Relaxed),
            on_link: AtomicBool::new(false),
            needing: AtomicBool::new(false),
            closed: AtomicBool::new(false),
            closing: Notify::new(),
            slots: Slots::new(START.min(requests.max(1))),
            flights: Mutex::default(),
            speeds: Mutex::default(),
            duplicated: AtomicU64::new(0),
            pace: Mutex::new(Pace { level: START.min(requests.max(1)), max: crate::descriptors::requests(requests.max(1)), ..Pace::default() }),
            busy: AtomicUsize::new(0),
            settle: Notify::new(),
            started: Notify::new(),
            volume_reads: Semaphore::new(VOLUME_READS),
            write_backs: Semaphore::new(WRITE_BACKS),
            #[cfg(test)]
            write_back_gate: Mutex::new(None),
            late: Late::default(),
            stats: Counters::default(),
        }
    }

    #[cfg(test)]
    pub(crate) fn set_write_back_gate(&self, gate: watch::Receiver<bool>) {
        *lock(&self.write_back_gate) = Some(gate);
    }

    /// Stops the dispatcher and every transfer.
    pub(crate) fn close(&self) {
        self.closed.store(true, Ordering::Release);
        self.closing.notify_waiters();
        self.queued.notify_waiters();
    }

    async fn closed(&self) {
        loop {
            let notified = self.closing.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if self.closed.load(Ordering::Acquire) {
                return;
            }
            notified.await;
        }
    }

    /// Whether no task or write-back is currently in flight.
    pub(crate) fn is_settled(&self) -> bool {
        self.busy.load(Ordering::Acquire) == 0
    }

    /// Resolves once no task or write-back is left.
    pub(crate) async fn settled(&self) {
        loop {
            let notified = self.settle.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if self.busy.load(Ordering::Acquire) == 0 {
                return;
            }
            notified.await;
        }
    }

    fn busy_one(&self) {
        if self.busy.fetch_add(1, Ordering::AcqRel) == 0 {
            self.started.notify_waiters();
        }
    }

    /// Resolves once a task or write-back is under way, or the fetcher closed.
    async fn active(&self) {
        loop {
            let notified = self.started.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if self.busy.load(Ordering::Acquire) > 0 {
                return;
            }
            tokio::select! {
                () = notified => {}
                () = self.closed() => return,
            }
        }
    }

    fn unbusy(&self) {
        if self.busy.fetch_sub(1, Ordering::AcqRel) == 1 {
            let statuses = lock(&self.stats.statuses).clone();
            let (requests, retries, steals) = (self.stats.requests.load(Ordering::Relaxed), self.stats.retries.load(Ordering::Relaxed), self.stats.steals.load(Ordering::Relaxed));
            let (hedges, extra) = (self.stats.hedges.load(Ordering::Relaxed), self.stats.extra.load(Ordering::Relaxed));
            tracing::info!(requests, retries, steals, hedges, extra, ?statuses, "downloads settled (counts since start)");
            self.duplicated.store(0, Ordering::Relaxed);
            self.settle.notify_waiters();
        }
    }

    /// The ramp, once a window while anything downloads: more requests while the bytes received grow, back to `START`
    /// when idle. Idle, it waits for the next download.
    pub(crate) async fn pace(self: Arc<Self>) {
        loop {
            tokio::select! {
                () = tokio::time::sleep(WINDOW) => {}
                () = self.closed() => return,
            }
            if self.window() {
                self.active().await;
            }
        }
    }

    /// One window of the ramp: true when nothing downloads. The link's share is judged on it too (`Share::judge`).
    fn window(&self) -> bool {
        SHARE.judge();
        let received = self.stats.received.load(Ordering::Relaxed);
        let (median, first) = lock(&self.speeds).medians();
        let now = Instant::now();
        let mut pace = lock(&self.pace);
        let (arrived, unpaced) = (received - pace.seen, !SHARE.paced());
        let rate = arrived as f64 / WINDOW.as_secs_f64();
        // What the link moves (th-364's report): a window the weights were paced in measures the share, not the link.
        if arrived > 0 && unpaced {
            self.stats.receiving_ms.fetch_add(WINDOW.as_millis() as u64, Ordering::Relaxed);
            self.stats.unpaced.fetch_add(arrived, Ordering::Relaxed);
        }
        pace.seen = received;
        let read = self.stats.volume_read.load(Ordering::Relaxed);
        if read > pace.volume_seen {
            self.stats.volume_reading_ms.fetch_add(WINDOW.as_millis() as u64, Ordering::Relaxed);
        }
        pace.volume_seen = read;
        if self.busy.load(Ordering::Acquire) == 0 {
            let target = START.min(pace.max);
            if pace.level > target {
                let gone = pace.level - target;
                self.shrink(&mut pace, gone);
            } else if pace.level < target {
                let grow = target - pace.level;
                pace.level = target;
                self.slots.add(grow);
            }
            (pace.last, pace.settled, pace.doubled, pace.mark, pace.flowing) = (None, false, None, None, false);
            return true;
        }
        // Demand is requests waiting, or ranges in flight with halves left to take; the tail is a new
        // phase, probed afresh from its own rate.
        let (waiting, stealable) = (self.slots.full(), self.stealable());
        let tail = !waiting && stealable && self.slots.busy();
        if tail && !pace.tail {
            (pace.last, pace.settled, pace.doubled, pace.mark) = (None, false, None, None);
        }
        pace.tail = tail;
        // Only a window spent whole on the transfer measures it: one that received nothing, or the first that did, is the requests'
        // latency (th-378: cale's ramp doubled on 0 MB/s, then again on anything against that, to 64 streams on 28 MB/s).
        let measured = rate > 0.0 && pace.flowing;
        pace.flowing = rate > 0.0;
        // With demand besides, the link set this window's pace (`Sustained`).
        if measured && unpaced && (waiting || tail) {
            SUSTAIN.window(arrived, now);
        }
        if !(waiting || tail) || pace.level >= pace.max || !measured {
            pace.mark = None;
            return false;
        }
        // One request's time for a range at the median rate, once its first byte came.
        let range = Duration::from_secs_f64(PART as f64 / median).max(2 * WINDOW);
        if pace.settled {
            let (since, bytes) = *pace.mark.get_or_insert((now, received));
            if now < since + REPROBE * (first + range) {
                return false;
            }
            let held = (received - bytes) as f64 / (now - since).as_secs_f64();
            pace.settled = false;
            self.double(&mut pace, held, now, true);
            return false;
        }
        let Some(last) = pace.last.filter(|&last| rate < last * GAIN) else {
            self.double(&mut pace, rate, now, false);
            return false;
        };
        // A doubling that hasn't shown yet is judged once its requests could deliver: from their median first byte on, over a
        // range's time at the median rate. Two flat windows gave back kirill's 8 → 16 a second in, while its requests took
        // 1-3 s; it pulled 47 GB on 8 streams at 72 MB/s (11-17).
        if pace.mark.is_none() && now >= pace.doubled.unwrap_or(now) + first {
            pace.mark = Some((now, received));
        }
        let Some((since, bytes)) = pace.mark.filter(|&(since, _)| now >= since + range) else { return false };
        let judged = (received - bytes) as f64 / (now - since).as_secs_f64();
        if judged >= last * GAIN {
            self.double(&mut pace, judged, now, false);
            return false;
        }
        // It bought nothing: given back.
        let gone = pace.level.saturating_sub(pace.before);
        self.shrink(&mut pace, gone);
        (pace.settled, pace.mark) = (true, Some((now, received)));
        tracing::info!(streams = pace.level, mb_s = judged / 1e6, over_s = (now - since).as_secs_f64(), "streams settled");
        false
    }

    /// Twice the requests in flight, up to the cap, against `rate`; `again` when a settled level probes again.
    fn double(&self, pace: &mut Pace, rate: f64, now: Instant, again: bool) {
        let grow = (pace.level * 2).min(pace.max) - pace.level;
        (pace.before, pace.level, pace.last, pace.doubled, pace.mark) = (pace.level, pace.level + grow, Some(rate), Some(now), None);
        self.slots.add(grow);
        tracing::info!(streams = pace.level, mb_s = rate / 1e6, again, "more streams");
    }

    /// The end game, woken as a place comes free with nothing waiting for it and as a range in flight may fall behind:
    /// each such place splits or races a range (`endgame`). In the bulk of a download no place is free for long enough:
    /// what waits takes it first.
    pub(crate) async fn tail(self: Arc<Self>) {
        loop {
            let (freed, moved) = (self.slots.freed.notified(), self.moved.notified());
            tokio::pin!(freed, moved);
            moved.as_mut().enable();
            let next = self.endgame();
            let behind = tokio::time::sleep_until(next.unwrap_or_else(Instant::now).into());
            tokio::select! {
                () = freed => {}
                () = moved => {}
                () = behind, if next.is_some() => {}
                () = self.closed() => return,
            }
        }
    }

    /// Once nothing is left to start, each place free with nothing waiting helps a range in flight (`help`). When a range may
    /// next fall behind; None while no place is free, or something waits to start (a place free between two of the
    /// dispatcher's starts is no end).
    fn endgame(&self) -> Option<Instant> {
        if self.next().is_some_and(|next| !self.waits(next)) {
            return None;
        }
        while let Some(slot) = self.slots.idle() {
            if let Err((slot, next)) = self.help(slot) {
                slot.unused();
                return next;
            }
        }
        None
    }

    /// `slot` takes the back half of the in-flight range with the most left of those a chunk's edge can halve (`edge`),
    /// neither held nor paced, whose object is an earlier job's than order `before` (of any, when None). The range's own
    /// request stops where the back begins. The slot back when there is none.
    fn take_half(&self, slot: Slot, before: Option<u64>) -> Option<Slot> {
        let flights = lock(&self.flights).clone();
        let urgent = |flight: &&Arc<Flight>| {
            flight.taken.as_ref().is_some_and(|(task, _)| {
                let order = task.priority.load(Ordering::Acquire);
                !self.held(order) && !paced(order) && before.is_none_or(|before| job(order) < job(before))
            })
        };
        let most = flights.iter().filter(urgent).filter_map(|flight| {
            let span = *lock(&flight.span);
            edge(span.0, span.1).map(|_| (span.1 - span.0, flight))
        });
        let Some((_, flight)) = most.max_by_key(|(left, _)| *left) else { return Some(slot) };
        self.cut(slot, flight, edge).err()
    }

    /// `slot` helps a range in flight, neither held nor paced (a paced weight is slow by design: asked again it would take more
    /// of the link). First a range behind its `due` with more than a chunk left, the one with most left: `slot` takes its last
    /// chunk. Else one behind with a chunk left, the furthest behind: the verdict owes it `COPIES` requests from the furthest
    /// its race reached, sent as places come free, at most `HEDGES` a range and `DUPLICATE` bytes a download. Else one worth
    /// halving (`SPLIT`), the one with most left. Err: the slot back, and when the next range may fall behind.
    fn help(&self, slot: Slot) -> std::result::Result<(), (Slot, Option<Instant>)> {
        let medians = lock(&self.speeds).medians();
        let (rate, first) = medians;
        let global_duplicated = self.duplicated.load(Ordering::Relaxed);
        let global_received = self.stats.received.load(Ordering::Relaxed);
        let now = Instant::now();
        let (mut next, mut give, mut race, mut halve) = (None::<Instant>, None::<(u64, Arc<Flight>)>, None::<(Duration, Arc<Flight>)>, None::<(u64, Arc<Flight>)>);
        for flight in lock(&self.flights).clone() {
            let Some((task, _)) = flight.taken.as_ref() else { continue };
            let order = task.priority.load(Ordering::Acquire);
            let (reached, end) = *lock(&flight.span);
            if flight.stopped() || reached >= end || self.held(order) || paced(order) {
                continue;
            }
            let (left, front) = (end - reached, flight.race.front());
            let mut judged = lock(&flight.judged);
            let due = due(&judged, end, medians);
            if back(reached, end).is_some() {
                if now >= due {
                    if give.as_ref().is_none_or(|(most, _)| left > *most) {
                        give = Some((left, Arc::clone(&flight)));
                    }
                    continue;
                }
                next = Some(next.map_or(due, |next| next.min(due)));
                if edge(reached, end).is_some() && left as f64 / rate > SPLIT * first.as_secs_f64() && halve.as_ref().is_none_or(|(most, _)| left > *most) {
                    halve = Some((left, Arc::clone(&flight)));
                }
                continue;
            }
            let task_duplicated = task.duplicated.load(Ordering::Relaxed);
            if !can_hedge(task_duplicated, task.object.length, global_duplicated, global_received) || judged.hedges >= HEDGES {
                continue;
            }
            if judged.owed == 0 {
                if now < due {
                    next = Some(next.map_or(due, |next| next.min(due)));
                    continue;
                }
                (judged.owed, judged.late, judged.since, judged.seen) = (COPIES.min(HEDGES - judged.hedges), now - due, now, front);
            }
            if race.as_ref().is_none_or(|(late, _)| judged.late > *late) {
                race = Some((judged.late, Arc::clone(&flight)));
            }
        }
        if let Some((_, flight)) = give {
            return self.cut(slot, &flight, back).map_err(|slot| (slot, next));
        }
        if let Some((late, flight)) = race {
            return self.hedge(slot, &flight, late, medians).map_err(|slot| (slot, next));
        }
        if let Some((_, flight)) = halve {
            return self.cut(slot, &flight, edge).map_err(|slot| (slot, next));
        }
        Err((slot, next))
    }

    /// `slot` takes `flight`'s range from where `at` cuts it to its end; its own request stops there. Err: no cut, the slot back.
    fn cut(&self, slot: Slot, flight: &Flight, at: fn(u64, u64) -> Option<u64>) -> std::result::Result<(), Slot> {
        let Some((_, taken)) = flight.taken.as_ref() else { return Err(slot) };
        let mut span = lock(&flight.span);
        let Some(from) = at(span.0, span.1) else { return Err(slot) };
        let end = span.1;
        span.1 = from;
        // Sent while the span is held: its range can't end and its object can't finish before.
        if let Err(error) = taken.send(Take::Half(from, end, slot)) {
            span.1 = end;
            return Err(error.0.slot());
        }
        self.stats.steals.fetch_add(1, Ordering::Relaxed);
        tracing::debug!(from, end, "a free place took the back of a range");
        Ok(())
    }

    /// `slot` races `flight`'s range, `late` behind: another request on another connection from the furthest its race reached.
    fn hedge(&self, slot: Slot, flight: &Flight, late: Duration, (rate, first): (f64, Duration)) -> std::result::Result<(), Slot> {
        let Some((task, taken)) = flight.taken.as_ref() else { return Err(slot) };
        let (front, end) = (flight.race.front(), lock(&flight.span).1);
        if let Err(error) = taken.send(Take::Hedge(Arc::clone(&flight.race), front, end, slot)) {
            return Err(error.0.slot());
        }
        let hedge = {
            let mut judged = lock(&flight.judged);
            (judged.owed, judged.hedges) = (judged.owed.saturating_sub(1), judged.hedges + 1);
            judged.hedges
        };
        let bytes = end.saturating_sub(front);
        task.duplicated.fetch_add(bytes, Ordering::Relaxed);
        self.duplicated.fetch_add(bytes, Ordering::Relaxed);
        self.stats.hedges.fetch_add(1, Ordering::Relaxed);
        task.hedged.fetch_add(1, Ordering::Relaxed);
        tracing::info!(object = %task.object.sha256, from = front, end, late_ms = late.as_millis() as u64, median_mb_s = rate / 1e6,
            median_first_ms = first.as_millis() as u64, hedge, "a slow tail asked again on another connection");
        Ok(())
    }

    /// Whether a range in flight has a back half left to take.
    fn stealable(&self) -> bool {
        lock(&self.flights).iter().any(|flight| {
            let span = lock(&flight.span);
            edge(span.0, span.1).is_some()
        })
    }

    /// Halves concurrency on a timeout or transport error, except on repeat timeouts (`attempt > 1`)
    /// of a single isolated range while other streams are actively moving bytes cleanly.
    fn congested_for_attempt(&self, attempt: u32) {
        if attempt > 1 {
            let other_flights = lock(&self.flights).len() > 1;
            let pace = lock(&self.pace);
            let flowing = pace.flowing || self.stats.received.load(Ordering::Relaxed) > pace.seen;
            if flowing && other_flights {
                return;
            }
        }
        self.congested();
    }

    /// An error or a timeout: half the requests go, once a window, down to `MIN_STREAMS` (allowing
    /// slow links to adapt down to 1–2 connections, tfs-311); the ramp then probes again.
    fn congested(&self) {
        let mut pace = lock(&self.pace);
        let floor = MIN_STREAMS.min(pace.max);
        if pace.level <= floor || pace.halved.is_some_and(|at| at.elapsed() < WINDOW) {
            return;
        }
        let gone = (pace.level / 2).min(pace.level - floor);
        self.shrink(&mut pace, gone);
        (pace.halved, pace.last, pace.settled, pace.doubled, pace.mark) = (Some(Instant::now()), None, false, None, None);
        tracing::info!(streams = pace.level, "fewer streams: an error or a timeout");
    }

    fn shrink(&self, pace: &mut Pace, gone: usize) {
        pace.level -= gone;
        self.slots.forget(gone);
    }

    /// A place in line for `object`, joining its task when one is open: at the more urgent of the two
    /// orders, an unstarted one's place in line and a started one's claim on the places that come free.
    pub(crate) fn want(&self, object: &ObjectRef, origin: &Arc<dyn Origin>, priority: u64, model: bool) -> Waiter {
        let mut queue = lock(&self.queue);
        let task = match queue.tasks.get(&object.sha256).cloned() {
            Some(task) => {
                task.waiters.fetch_add(1, Ordering::AcqRel);
                task.model.fetch_and(model, Ordering::AcqRel);
                let was = task.priority.load(Ordering::Acquire);
                if priority < was {
                    task.priority.store(priority, Ordering::Release);
                    queue.count(was, -1);
                    queue.count(priority, 1);
                    self.calmed(&queue);
                    if !task.started.load(Ordering::Acquire) {
                        queue.seq += 1;
                        let seq = queue.seq;
                        queue.heap.push(Reverse((priority, seq, object.sha256.clone())));
                    }
                    // What waits for a place at its old order asks again: the dispatcher, and its ranges.
                    self.queued.notify_one();
                    self.moved.notify_waiters();
                }
                task
            }
            None => {
                let task = Arc::new(Task {
                    object: object.clone(),
                    origin: Arc::clone(origin),
                    priority: AtomicU64::new(priority),
                    model: AtomicBool::new(model),
                    waiters: AtomicUsize::new(1),
                    started: AtomicBool::new(false),
                    received: AtomicU64::new(0),
                    kept: AtomicU64::new(0),
                    phase: AtomicU8::new(Phase::Queued as u8),
                    moved_ms: AtomicU64::new(unix_ms()),
                    asked: AtomicU32::new(0),
                    unanswered: AtomicU32::new(0),
                    hedged: AtomicU32::new(0),
                    duplicated: AtomicU64::new(0),
                    extra: AtomicU64::new(0),
                    slowest: Mutex::default(),
                    delivery: Mutex::default(),
                    locating: AtomicBool::new(false),
                    located: watch::channel(false).0,
                    renewed: Mutex::default(),
                    write_back: AtomicBool::new(false),
                    left: Notify::new(),
                    done: watch::channel(None).0,
                });
                queue.seq += 1;
                let seq = queue.seq;
                queue.heap.push(Reverse((priority, seq, object.sha256.clone())));
                queue.tasks.insert(object.sha256.clone(), Arc::clone(&task));
                queue.count(priority, 1);
                self.calmed(&queue);
                self.busy_one();
                self.queued.notify_one();
                task
            }
        };
        Waiter { answer: task.done.subscribe(), task }
    }

    /// Raises any open task for `objects` to `priority` when more urgent (smaller) than its
    /// current order, without opening new tasks or changing waiter counts. Used for
    /// Shortest-Remaining-Download-First (SRDF) remaining-byte promotion and anti-starvation aging.
    pub(crate) fn promote(&self, objects: &[ObjectRef], priority: u64) {
        if objects.is_empty() {
            return;
        }
        let mut queue = lock(&self.queue);
        let mut moved = false;
        for object in objects {
            let Some(task) = queue.tasks.get(&object.sha256).cloned() else {
                continue;
            };
            let was = task.priority.load(Ordering::Acquire);
            if priority < was {
                task.priority.store(priority, Ordering::Release);
                queue.count(was, -1);
                queue.count(priority, 1);
                if !task.started.load(Ordering::Acquire) {
                    queue.seq += 1;
                    let seq = queue.seq;
                    queue.heap.push(Reverse((priority, seq, object.sha256.clone())));
                }
                moved = true;
            }
        }
        if moved {
            self.calmed(&queue);
            self.queued.notify_one();
            self.moved.notify_waiters();
        }
    }

    /// The order of the most urgent task nobody has started that someone still wants, which stays in line.
    fn next(&self) -> Option<u64> {
        let mut queue = lock(&self.queue);
        let mut next = None;
        while let Some(Reverse((priority, _, sha256))) = queue.heap.peek().cloned() {
            if let Some(task) = queue.tasks.get(&sha256).cloned() {
                if !task.started.load(Ordering::Acquire) && task.priority.load(Ordering::Acquire) == priority {
                    if !queue.unwanted(&task) {
                        next = Some(priority);
                        break;
                    }
                    self.unbusy();
                }
            }
            queue.heap.pop();
        }
        self.calmed(&queue);
        next
    }

    /// `queue`'s floor, as read without its lock; risen, what waits under it wakes.
    fn calmed(&self, queue: &Queue) {
        let floor = queue.floor();
        let was = self.floor.swap(floor, Ordering::AcqRel);
        // Its emergency is the link's too: counted before its line's time, so another downloader's start after it holds.
        let urgent = queue.urgent > 0;
        if urgent != self.on_link.swap(urgent, Ordering::AcqRel) {
            if urgent {
                LINK.urgent.fetch_add(1, Ordering::AcqRel);
            } else {
                LINK.left();
            }
        }
        let needing = queue.needed > 0;
        if needing != self.needing.swap(needing, Ordering::AcqRel) {
            if needing {
                LINK.needing.fetch_add(1, Ordering::AcqRel);
            } else {
                LINK.met();
            }
        }
        if was != floor {
            self.floor_moved(was, floor);
        }
        if was < floor {
            self.moved.notify_waiters();
            self.queued.notify_waiters();
        }
    }

    /// One line for each move of the floor, with when it moved (`at_ms`, under the queue's lock) and what was
    /// received while it stood at `from`. Said on its runtime, where its transfers' lines are.
    fn floor_moved(&self, from: u64, to: u64) {
        let (at_ms, received) = (unix_ms(), self.stats.received.load(Ordering::Relaxed));
        let (bytes, seconds) = {
            let mut since = lock(&self.floor_since);
            let stood = (received.saturating_sub(since.1), since.0.elapsed().as_secs_f64());
            *since = (Instant::now(), received);
            stood
        };
        let shown = |order: u64| if order == u64::MAX { "none".to_string() } else { order.to_string() };
        let (from, to, downloader) = (shown(from), shown(to), self.id);
        self.runtime.spawn(async move {
            let mb_s = bytes as f64 / seconds.max(1e-3) / 1e6;
            tracing::info!(downloader, from = %from, to = %to, at_ms, bytes, seconds, mb_s, "floor moved");
        });
    }

    /// Whether a weight in flight at `order` gives way at its next bytes: an emergency is under way, or it is a background
    /// weight and a need is, this downloader's or another's on the link.
    fn held(&self, order: u64) -> bool {
        weights(order) && (order > self.floor.load(Ordering::Acquire) || LINK.holds(order))
    }

    /// Whether nothing at `order` starts: it is held, or it is a weight and the weights' share has every request it may.
    fn waits(&self, order: u64) -> bool {
        self.held(order) || weights(order) && SHARE.full()
    }

    /// It shares the process's link (`LINK`): another downloader's last emergency or need ending wakes what waits here.
    pub(crate) fn join_link(self: &Arc<Self>) {
        lock(&LINK.sharers).push(Arc::downgrade(self));
    }

    /// The most urgent task nobody has started that someone still wants, unless the floor holds it:
    /// read under the queue's lock, as the floor moves, so none starts past one that fell meanwhile.
    fn pop(&self) -> Option<Arc<Task>> {
        let mut queue = lock(&self.queue);
        let mut popped = None;
        while let Some(Reverse((priority, _, sha256))) = queue.heap.peek().cloned() {
            let Some(task) = queue.tasks.get(&sha256).cloned() else {
                queue.heap.pop();
                continue;
            };
            if task.started.load(Ordering::Acquire) || task.priority.load(Ordering::Acquire) != priority {
                queue.heap.pop();
                continue;
            }
            if queue.unwanted(&task) {
                self.unbusy();
                queue.heap.pop();
                continue;
            }
            if weights(priority) && (priority > queue.floor() || LINK.holds(priority) || SHARE.full()) {
                break;
            }
            queue.heap.pop();
            task.started.store(true, Ordering::Release);
            task.enter(Phase::Starting);
            // Under the lock the floor moves under: its line comes in the order they happened.
            tracing::info!(object = %task.object.sha256, bytes = task.object.length, priority, "fetching");
            popped = Some(task);
            break;
        }
        self.calmed(&queue);
        popped
    }

    /// `object`'s task as its waiters see it; None when none is open (landed, failed or unwanted).
    pub(crate) fn fetching(&self, object: &ObjectRef) -> Option<Fetching> {
        let task = lock(&self.queue).tasks.get(&object.sha256).cloned()?;
        Some(Fetching {
            phase: Phase::of(task.phase.load(Ordering::Acquire)),
            reached: task.received(),
            length: task.object.length,
            moved_unix_ms: task.moved_ms.load(Ordering::Acquire),
            waiters: task.waiters.load(Ordering::Acquire),
            unanswered: task.unanswered.load(Ordering::Acquire),
            hedged: task.hedged.load(Ordering::Acquire),
        })
    }

    fn finish(&self, task: &Arc<Task>, outcome: Result<Tier>) {
        {
            let mut queue = lock(&self.queue);
            queue.remove(task);
            self.calmed(&queue);
        }
        task.done.send_replace(Some(outcome));
        self.unbusy();
    }

    /// Whether nothing wants `task` any more; then it has left the queue (`Queue::unwanted`).
    fn unwanted(&self, task: &Arc<Task>) -> bool {
        let mut queue = lock(&self.queue);
        let unwanted = queue.unwanted(task);
        self.calmed(&queue);
        unwanted
    }

    /// Resolves once nothing wants `task`.
    async fn abandoned(&self, task: &Arc<Task>) {
        while !self.unwanted(task) {
            task.left.notified().await;
        }
    }

    /// Starts tasks as requests come free, most urgent first: the request it was started with is its first.
    pub(crate) async fn dispatch(self: Arc<Self>) {
        loop {
            // A place at the order of what is next, asked again as something more urgent comes.
            // During an emergency, nothing else starts.
            let permit = loop {
                let notified = self.queued.notified();
                tokio::pin!(notified);
                notified.as_mut().enable();
                let next = self.next();
                if next.is_some_and(|next| self.waits(next)) {
                    tokio::select! {
                        () = notified => continue,
                        () = self.closed() => return,
                    }
                }
                tokio::select! {
                    slot = self.slots.take(next.unwrap_or(u64::MAX)) => break slot,
                    () = notified => {}
                    () = self.closed() => return,
                }
            };
            let notified = self.queued.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if self.closed.load(Ordering::Acquire) {
                return;
            }
            // An earlier job's range in flight comes before a later job's object: the place takes its back half.
            let permit = match self.next() {
                Some(next) => match self.take_half(permit, Some(next)) {
                    Some(permit) => permit,
                    None => continue,
                },
                None => permit,
            };
            // Nothing to start: the place goes back to the ranges waiting for one until a want comes.
            // Held here at the tail it starved them for good (run 32321).
            let Some(task) = self.pop() else {
                drop(permit);
                notified.await;
                continue;
            };
            let priority = task.priority.load(Ordering::Acquire);
            let shared = Arc::clone(&self);
            tokio::spawn(async move {
                // Ensure a panicking origin/token provider or cancelled task always finishes
                // `task`, notifies waiters, and decrements `shared.busy` so `settled()` never
                // wedges.
                struct FinishGuard {
                    shared: Arc<Shared>,
                    task: Arc<Task>,
                    finished: bool,
                }
                impl FinishGuard {
                    fn finish(mut self, outcome: Result<Tier>) {
                        self.finished = true;
                        self.shared.finish(&self.task, outcome);
                    }
                }
                impl Drop for FinishGuard {
                    fn drop(&mut self) {
                        if !self.finished {
                            self.shared.finish(
                                &self.task,
                                refuse(Code::TRANSFER_FAILED, "fetch task terminated unexpectedly"),
                            );
                        }
                    }
                }
                let guard = FinishGuard {
                    shared: Arc::clone(&shared),
                    task: Arc::clone(&task),
                    finished: false,
                };
                let began = Instant::now();
                let outcome = tokio::select! {
                    outcome = shared.fetch(&task, permit) => outcome,
                    () = shared.abandoned(&task) => refuse(Code::TRANSFER_FAILED, "nothing wants it"),
                    () = shared.closed() => refuse(Code::TRANSFER_FAILED, "the fetcher closed"),
                };
                match &outcome {
                    Err(refusal) => tracing::info!(object = %task.object.sha256, %refusal, "fetch refused"),
                    Ok(Tier::Local) => {}
                    Ok(tier) => {
                        let (bytes, kept, requests) = (task.object.length, task.kept(), task.asked.load(Ordering::Relaxed));
                        let (hedged, extra) = (task.hedged.load(Ordering::Relaxed), task.extra.load(Ordering::Relaxed));
                        let (took, range) = *lock(&task.slowest);
                        let (slowest_range_s, slowest_range_kbps) = (took.as_secs_f64(), range as f64 / took.as_secs_f64().max(1e-3) / 1e3);
                        tracing::info!(object = %task.object.sha256, bytes, kept, ?tier, seconds = began.elapsed().as_secs_f64(), requests, hedged, extra, slowest_range_s, slowest_range_kbps, priority, "landed");
                    }
                }
                guard.finish(outcome);
            });
        }
    }

    /// `task`'s object from the first tier that has it. Another process on this store fetching it
    /// now (Engine, for an executor's read) is waited for, so it downloads once on this machine.
    async fn fetch(self: &Arc<Self>, task: &Arc<Task>, permit: Slot) -> Result<Tier> {
        if self.store.reuse(&task.object).map_err(crate::store::Error::refusal)? {
            return Ok(Tier::Local);
        }
        let (store, object) = (Arc::clone(&self.store), task.object.clone());
        let claim = tokio::task::spawn_blocking(move || Claim::from(store.claim_blocking(&object)))
            .await
            .map_err(|error| Refusal { code: Code::IO_FAILED, detail: error.to_string() })?;
        let claim: Claim = Arc::new(Claimed { claim: Some(claim), task: Arc::clone(task), late: Arc::clone(&self.late) });
        // It may have landed while another held the claim.
        if self.store.reuse(&task.object).map_err(crate::store::Error::refusal)? {
            return Ok(Tier::Local);
        }
        // Only a model's files are ever linked: anything else that's large comes from its origin.
        if let Some(volume) = self.volume.clone().filter(|volume| volume.is_shared() && task.model.load(Ordering::Acquire)) {
            if let Some(why) = volume.gone().await {
                return refuse(Code::IO_FAILED, why);
            }
            if volume.links(&task.object) && self.link(task, &volume).await? {
                return Ok(Tier::Volume);
            }
        }
        let admission = self.admit(task, &claim).await?;
        self.through_tiers(task, &claim, admission, permit).await
    }

    /// `task`'s object as a link to its file in `volume`, a shared folder, once that file's bytes are seen to be the object's. False: it
    /// isn't there whole, or can't be linked.
    async fn link(&self, task: &Task, volume: &VolumeOrigin) -> Result<bool> {
        let (path, length) = (volume.blob(&task.object), task.object.length);
        let silent = || refuse(Code::TRANSFER_FAILED, format!("{}: no step in {} s", path.display(), VOLUME_STALL.as_secs()));
        let _reading = self.volume_reads.acquire().await;
        task.enter(Phase::Volume);
        let opening = path.clone();
        let open = move || -> std::io::Result<_> {
            let file = std::fs::File::open(opening)?;
            let metadata = file.metadata()?;
            Ok((file, metadata.modified()?, metadata.is_file() && metadata.len() == length))
        };
        let (mut file, modified) = match blocking(Some(volume), open, tokio::time::sleep(VOLUME_STALL)).await {
            Some(Ok((file, modified, true))) => (file, modified),
            Some(_) => return Ok(false),
            None => return silent(),
        };
        let (mut hash, mut buffer, mut left) = (Sha256::new(), vec![0; STEP], length);
        while left > 0 {
            let want = left.min(STEP as u64) as usize;
            let step = move || {
                let read = file.read_exact(&mut buffer[..want]).map(|()| hash.update(&buffer[..want]));
                (file, hash, buffer, read)
            };
            let Some((was_file, was_hash, was_buffer, read)) = blocking(Some(volume), step, tokio::time::sleep(VOLUME_STALL)).await else {
                return silent();
            };
            (file, hash, buffer) = (was_file, was_hash, was_buffer);
            if let Err(error) = read {
                tracing::warn!("{}: can't be read, so it's downloaded: {error}", path.display());
                return Ok(false);
            }
            left -= want as u64;
            task.gained(want as u64);
            self.stats.volume_read.fetch_add(want as u64, Ordering::Relaxed);
        }
        let found = hex(&hash.finish());
        if found != task.object.sha256 {
            tracing::warn!("{} is damaged, so it's downloaded: its bytes hash to {found}", path.display());
            return Ok(false);
        }
        let (store, object) = (Arc::clone(&self.store), task.object.clone());
        let linked = tokio::task::spawn_blocking(move || store.link(&object, &path, modified)).await;
        match linked.map_err(|error| Refusal { code: Code::IO_FAILED, detail: error.to_string() })? {
            Ok(()) => Ok(true),
            // Changed as it was read, or here by now.
            Err(crate::store::Error::Io { source, .. }) if matches!(source.kind(), std::io::ErrorKind::NotFound | std::io::ErrorKind::AlreadyExists) => Ok(false),
            Err(crate::store::Error::Io { source, .. }) if matches!(source.kind(), std::io::ErrorKind::Unsupported | std::io::ErrorKind::PermissionDenied) => {
                tracing::warn!("this disk takes no links, so shared models are copied: {source}");
                volume.copies();
                Ok(false)
            }
            Err(error) => Err(error.refusal()),
        }
    }

    /// The object's door, with what an earlier fetch left: those bytes count as here already.
    async fn admit(&self, task: &Task, claim: &Claim) -> Result<Arriving> {
        let (store, object, model) = (Arc::clone(&self.store), task.object.clone(), task.model.load(Ordering::Acquire));
        let partial = move || if model { store.partial_of_model(&object) } else { store.partial(&object) };
        let admission = tokio::task::spawn_blocking(move || partial().map_err(crate::store::Error::refusal))
            .await
            .map_err(|error| Refusal { code: Code::IO_FAILED, detail: error.to_string() })??;
        let held: u64 = admission.held().iter().map(|(a, b)| b - a).sum();
        if held > 0 {
            tracing::info!(object = %task.object.sha256, held, "an earlier fetch's bytes taken up");
        }
        task.kept.store(held, Ordering::Release);
        task.received.store(held, Ordering::Release);
        Ok(Arriving(Some((admission, Arc::clone(claim)))))
    }

    /// Hashes and admits what was written: only the object's digest lets it in.
    async fn commit(mut admission: Arriving) -> Result<()> {
        let (partial, claim) = admission.0.take().expect("it commits once");
        tokio::task::spawn_blocking(move || {
            let _claim = claim;
            partial.commit()
        })
        .await
        .map_err(|error| Refusal { code: Code::IO_FAILED, detail: error.to_string() })?
    }

    /// The object from the volume, else the origin.
    async fn through_tiers(self: &Arc<Self>, task: &Arc<Task>, claim: &Claim, mut admission: Arriving, permit: Slot) -> Result<Tier> {
        let mut replace = false;
        if let Some(volume) = self.volume.clone().filter(|volume| volume.answering() && !volume.links(&task.object)) {
            let _reading = self.volume_reads.acquire().await;
            if volume.answering() {
                task.enter(Phase::Volume);
                match self.read_file(task, &admission, volume.blob(&task.object), Some(&volume)).await {
                    FileRead::Done => match Shared::commit(admission).await {
                        Ok(()) => {
                            let (touching, object) = (volume.clone(), task.object.clone());
                            tokio::task::spawn_blocking(move || touching.touch(&object));
                            return Ok(Tier::Volume);
                        }
                        Err(refusal) if refusal.code == Code::OBJECT_ID_MISMATCH => {
                            tracing::info!(object = %task.object.sha256, %refusal, "volume copy refused");
                            // Bytes kept from an earlier fetch are as suspect as the copy: only a whole
                            // read of the volume blames it.
                            replace = task.kept() == 0;
                            admission = self.admit(task, claim).await?;
                        }
                        Err(refusal) => return Err(refusal),
                    },
                    FileRead::Absent | FileRead::Stuck(_) => {}
                    FileRead::Failed(refusal) => return Err(refusal),
                }
            }
        }
        self.origin_copy(task, claim, admission, permit).await?;
        if task.write_back.load(Ordering::Acquire) {
            self.write_back(task.object.clone(), replace);
        }
        Ok(Tier::Origin)
    }

    /// The origin's copy. Wrong bytes are asked for once more, from nothing: different wrong bytes
    /// may be the link's, the same twice are the origin's.
    async fn origin_copy(&self, task: &Arc<Task>, claim: &Claim, mut admission: Arriving, permit: Slot) -> Result<()> {
        let (mut permit, mut wrong) = (Some(permit), None::<String>);
        loop {
            task.enter(Phase::Origin);
            *lock(&task.renewed) = None;
            task.write_back.store(false, Ordering::Release);
            let located = task.origin.locate(std::slice::from_ref(&task.object)).await;
            let Some(here) = located?.pop() else {
                return refuse(Code::REF_NOT_FOUND, format!("{}: the origin located nothing", task.object.sha256));
            };
            match &here {
                Location::File(path) => {
                    // Directory/file origins carry no Hub publicity declaration; never write back
                    // to the shared datacenter volume by default (tfs-309 / TV-8).
                    match self.read_file(task, &admission, path.clone(), None).await {
                        FileRead::Done => {}
                        FileRead::Absent => return refuse(Code::REF_NOT_FOUND, format!("{}: absent", path.display())),
                        FileRead::Stuck(why) => return refuse(Code::TRANSFER_FAILED, why),
                        FileRead::Failed(refusal) => return Err(refusal),
                    }
                }
                http => {
                    let http = http.http().expect("a URL location");
                    task.write_back
                        .store(http.public == Some(true), Ordering::Release);
                    self.ranges(task, &admission, &http, &mut permit).await?;
                }
            }
            match Shared::commit(admission).await {
                Ok(()) => return Ok(()),
                Err(refusal) if refusal.code == Code::OBJECT_ID_MISMATCH && wrong.as_ref() != Some(&refusal.detail) => {
                    tracing::info!(object = %task.object.sha256, %refusal, "refused, asked again");
                    wrong = Some(refusal.detail.clone());
                    admission = self.admit(task, claim).await?;
                }
                Err(refusal) => return Err(refusal),
            }
        }
    }

    /// What the object lacks, as `PART` ranges side by side, each written at its offset, and the back
    /// halves free places take from them (`steal`).
    async fn ranges(&self, task: &Arc<Task>, admission: &Partial, here: &HttpLocation<'_>, first: &mut Option<Slot>) -> Result<()> {
        let (taken, mut takes) = mpsc::unbounded_channel();
        let taken = (Arc::clone(task), taken);
        let mut flying = FuturesUnordered::new();
        for (from, end) in lacking(&admission.held(), task.object.length) {
            flying.push(self.part(task, Part::new(self, admission, from, end, Some(taken.clone()), None)?, here, first.take()));
        }
        loop {
            tokio::select! {
                biased;
                Some(take) = takes.recv() => {
                    let (part, slot) = match take {
                        Take::Half(from, end, slot) => (Part::new(self, admission, from, end, Some(taken.clone()), None)?, slot),
                        // A hedge is no range of its own: nothing takes from it, and its race stops it.
                        Take::Hedge(race, from, end, slot) => (Part::new(self, admission, from, end, None, Some(race))?, slot),
                    };
                    flying.push(self.part(task, part, here, Some(slot)));
                }
                done = flying.next() => match done {
                    Some(done) => done?,
                    None if takes.is_empty() => return Ok(()),
                    None => {}
                },
            }
        }
    }

    /// One range in a place among the requests in flight (`slot` when it has one: the task's first, or
    /// the free place that took it).
    /// Given way to a more urgent range (`Slots::outranked`), it asks for a place again at its own order.
    async fn part(&self, task: &Task, mut part: Part<'_>, here: &HttpLocation<'_>, slot: Option<Slot>) -> Result<()> {
        let mut slot = slot;
        loop {
            let reserved = slot.take().and_then(|place| Some((place, Flying::reserve(task.priority.load(Ordering::Acquire))?)));
            let (_place, mut flying) = match reserved {
                Some(reserved) => reserved,
                None => self.place(task).await,
            };
            if self.range(task, here, &mut part, &mut flying).await? {
                return Ok(());
            }
        }
    }

    /// A place for one of `task`'s ranges at its order, asked again when that order moves earlier (`want`), and a weight's
    /// among the paced weights' requests (`Flying::reserve`).
    async fn place(&self, task: &Task) -> (Slot, Flying) {
        let mut asked: Option<(u64, Asking<'_>)> = None;
        loop {
            let moved = self.moved.notified();
            tokio::pin!(moved);
            moved.as_mut().enable();
            let order = task.priority.load(Ordering::Acquire);
            let flying = (!self.held(order)).then(|| Flying::reserve(order)).flatten();
            let Some(flying) = flying else {
                asked = None;
                moved.await;
                continue;
            };
            if asked.as_ref().is_none_or(|(at, _)| *at != order) {
                asked = Some((order, Box::pin(self.slots.take(order))));
            }
            let (_, waiting) = asked.as_mut().expect("asked above");
            tokio::select! {
                place = waiting => return (place, flying),
                () = moved => {}
            }
        }
    }

    /// Clears `task`'s cached redirect delivery URL and forgets cached DNS for both the redirect
    /// host and `origin_url`'s host so retries fetch a fresh presigned URL and re-resolve DNS.
    fn invalidate_route(&self, task: &Task, origin_url: &str) {
        let delivery_url = lock(&task.delivery).take();
        for url in delivery_url.as_deref().into_iter().chain(std::iter::once(origin_url)) {
            if let Some(host) = super::net::Url::parse(url).ok().and_then(|u| u.host_str().map(str::to_owned)) {
                self.client.policy().resolved.forget(&host);
            }
        }
    }

    /// One range, asked again by the one rule (`ask`) from the byte reached, to its end. False: it gave its place up
    /// (`Failed::GaveWay`), its bytes so far written.
    async fn range(&self, task: &Task, here: &HttpLocation<'_>, part: &mut Part<'_>, flying: &mut Flying) -> Result<bool> {
        let (mut backoff, mut attempt, mut still) = (Backoff::transfer(), 0u32, 0u32);
        let (began, first) = (Instant::now(), part.reached);
        // Judged from its request's start (`due`), not from when it began waiting for a place.
        {
            let front = part.flight.race.front();
            let mut judged = lock(&part.flight.judged);
            (judged.since, judged.seen) = (began, front);
        }
        loop {
            attempt += 1;
            let from = part.reached;
            let failed = self.request(task, here, part, flying, attempt).await;
            let (why, wait, moved) = match failed {
                Ok(()) => {
                    part.flush().await?;
                    if part.flight.stopped() {
                        return Ok(true);
                    }
                    // Its race's others stop: what they lack, it has.
                    part.flight.race.won(&part.flight);
                    let (took, bytes) = (began.elapsed(), part.reached - first);
                    {
                        let mut slowest = lock(&task.slowest);
                        if took > slowest.0 {
                            *slowest = (took, bytes);
                        }
                    }
                    if bytes >= 4 << 20 && !paced(task.priority.load(Ordering::Acquire)) {
                        SHARE.connected(bytes as f64 / took.as_secs_f64().max(1e-3));
                    }
                    return Ok(true);
                }
                Err(Failed::GaveWay) => {
                    part.flush().await?;
                    return Ok(false);
                }
                Err(Failed::Fatal(refusal)) => return Err(refusal),
                Err(Failed::Again(why, wait)) => (why, wait, part.reached > from),
                Err(Failed::DeadDrip(why)) => (why, None, false),
                Err(Failed::Renew(why, url)) => match self.renewed(task, &url).await? {
                    true => (why, None, part.reached > from),
                    false => return refuse(Code::CREDENTIAL_REQUIRED, why),
                },
            };
            still = if moved { 0 } else { still + 1 };
            task.unanswered.store(still, Ordering::Release);
            if still >= 2 {
                self.invalidate_route(task, here.url);
            }
            self.stats.retries.fetch_add(1, Ordering::Relaxed);
            match backoff.after(moved, wait) {
                // Its race may end meanwhile: the next request then asks for nothing.
                Some(pause) => {
                    tokio::select! {
                        () = tokio::time::sleep(pause) => {}
                        () = part.flight.stop.notified() => {}
                    }
                }
                None => {
                    let detail = format!("{}: {}", task.object.sha256, backoff.spent(&why));
                    return refuse(Code::TRANSFER_FAILED, detail);
                }
            }
        }
    }

    /// One GET of what `part` still lacks, its body read to the end, or until another of its race reaches the end.
    async fn request(&self, task: &Task, here: &HttpLocation<'_>, part: &mut Part<'_>, flying: &mut Flying, attempt: u32) -> std::result::Result<(), Failed> {
        let (object, length) = (&task.object.sha256, task.object.length);
        let (from, end) = (part.reached, part.end());
        // Nothing left to ask: a range past the end is refused (R2: 400 for `bytes=N-(N-1)`).
        if from == end {
            return Ok(());
        }
        self.stats.requests.fetch_add(1, Ordering::Relaxed);
        task.asked.fetch_add(1, Ordering::Relaxed);
        let range = (from > 0 || end < length).then(|| format!("bytes={from}-{}", end - 1));
        let shown_range = range.as_deref().unwrap_or("all");
        let ranged: Vec<_> = range.clone().map(|range| ("range".to_owned(), range)).into_iter().collect();
        // A renewed bearer URL stands in for the one located.
        let renewed = lock(&task.renewed).clone();
        let renewed = renewed.as_ref().and_then(Location::http);
        let here = renewed.as_ref().unwrap_or(here);
        // Where the origin redirected this object for its lifetime (xs-210), with only the range
        // (credentials stay with the origin); else the origin.
        let current = || lock(&task.delivery).clone();
        let mut delivered = current();
        if delivered.is_none() && task.locating.swap(true, Ordering::AcqRel) {
            let _ = task.located.subscribe().wait_for(|located| *located).await;
            delivered = current();
        }
        let (sent, mut body) = (Instant::now(), None::<Instant>);
        let fresh = use_fresh_connection(attempt, part.hedged);
        let asked = match (&delivered, fresh) {
            (Some(at), false) => self.client.get_authorized(at, &ranged, None).await,
            (Some(at), true) => self.client.get_authorized_fresh(at, &ranged, None).await,
            (None, false) => self.client.get_authorized(here.url, &[here.headers, &ranged].concat(), here.provider).await,
            (None, true) => self.client.get_authorized_fresh(here.url, &[here.headers, &ranged].concat(), here.provider).await,
        };
        task.located.send_replace(true);
        let mut answer = match asked {
            Ok(answer) => {
                if delivered.is_none() {
                    if answer.redirected {
                        *lock(&task.delivery) = Some(answer.url.clone());
                    }
                    if here.public.is_none() && answer.cache_public == Some(true) {
                        task.write_back.store(true, Ordering::Release);
                    }
                }
                answer
            }
            Err(GetError::Exchange(refusal)) if ask::transient(&refusal) => {
                tracing::info!(object, range = shown_range, attempt, why = %refusal.detail, "request failed");
                self.congested_for_attempt(attempt);
                return Err(Failed::Again(refusal.detail, None));
            }
            Err(error) => return Err(Failed::Fatal(error.refusal())),
        };
        let status = answer.status();
        if !(200..300).contains(&status) {
            let (wait, said) = (answer.stated_wait(), answer.said().await);
            *lock(&self.stats.statuses).entry(status).or_default() += 1;
            tracing::warn!(object, status, range = shown_range, attempt, from = shown(&answer.url), %said, "answer not 2xx");
            let why = format!("{object}: {status} from {}; range {shown_range}; said {said:?}", shown(&answer.url));
            let code = match status {
                _ if ask::weather(status) => {
                    self.congested();
                    return Err(Failed::Again(why, wait));
                }
                // From storage the origin sent us to: the next attempt asks the origin for a fresh link.
                401 | 403 | 404 | 410 if answer.url != here.url => {
                    *lock(&task.delivery) = None;
                    return Err(Failed::Again(why, None));
                }
                // A URL that is its own authority (a grant's): the origin may give a newer one.
                401 | 403 if here.provider.is_none() && here.headers.is_empty() => return Err(Failed::Renew(why, here.url.to_owned())),
                401 | 403 => Code::CREDENTIAL_REQUIRED,
                404 | 410 => Code::REF_NOT_FOUND,
                416 => Code::LENGTH_MISMATCH,
                _ => Code::HUB_REFUSED,
            };
            return Err(Failed::Fatal(Refusal { code, detail: why }));
        }
        let mismatch = |detail: String| Failed::Fatal(Refusal { code: Code::LENGTH_MISMATCH, detail: format!("{object}: {detail}") });
        match status {
            206 => {
                let got = answer.content_range();
                if !got.is_some_and(|(first, total)| first == from && total.is_none_or(|t| t == length)) {
                    return Err(mismatch(format!("content-range {got:?} for byte {from}")));
                }
            }
            200 if range.is_some() => return Err(mismatch("the origin ignores ranges".into())),
            200 => {
                if let Some(sent) = answer.header("content-length").and_then(|v| v.parse::<u64>().ok()).filter(|sent| *sent != length) {
                    return Err(mismatch(format!("{sent} B, not {length}")));
                }
            }
            _ => return Err(mismatch(format!("{status} to a GET"))),
        }
        let mut pacer = Pacer::default();
        'frames: loop {
            // A weight beside an install's download reads at its share, one more request than the cap gives its place up
            // before it reads; the receive window slows the sender.
            let order = task.priority.load(Ordering::Acquire);
            while weights(order) {
                if flying.shed(order) {
                    return Err(Failed::GaveWay);
                }
                let earned = tokio::select! {
                    earned = SHARE.earned(&mut pacer) => earned,
                    () = part.flight.stop.notified() => break 'frames,
                };
                if earned {
                    break;
                }
            }
            // A paced weight waiting for bytes hears the cap narrow too: one too many gives its place up then, not only
            // once its next bytes come (a stalled one may wait a retransmission timer out first).
            let changed = SHARE.changed.notified();
            let frame = tokio::select! {
                frame = answer.frame() => frame,
                () = part.flight.stop.notified() => break,
                () = changed, if weights(order) && SHARE.paced() => continue 'frames,
            };
            match frame {
                Ok(Some(data)) => {
                    self.stats.received.fetch_add(data.len() as u64, Ordering::Relaxed);
                    let order = task.priority.load(Ordering::Acquire);
                    if body.is_none() {
                        body = Some(Instant::now());
                        if !paced(order) {
                            lock(&self.speeds).first(sent.elapsed());
                        }
                    }
                    SHARE.counted(order, data.len());
                    pacer.spend(data.len());
                    // A steal moved the end back: what is past it is another request's.
                    if !part.push(task, &data).await? {
                        break;
                    }
                    if !paced(order) {
                        let elapsed = body.expect("body started above").elapsed();
                        let received = part.reached.saturating_sub(from);
                        if dead_drip(elapsed, received) {
                            let at = part.reached;
                            tracing::info!(object, range = shown_range, attempt, at, received, elapsed_s = elapsed.as_secs_f64(), "body dead drip (<1 KiB/s)");
                            self.congested_for_attempt(attempt);
                            return Err(Failed::DeadDrip(format!("{object}: dead drip ({received} B in {:.1} s) at {at}", elapsed.as_secs_f64())));
                        }
                    }
                    if self.held(order) || self.slots.outranked(order) {
                        return Err(Failed::GaveWay);
                    }
                }
                Ok(None) => break,
                Err(refusal) => {
                    let at = part.reached;
                    tracing::info!(object, range = shown_range, attempt, at, why = %refusal.detail, "body failed");
                    self.congested_for_attempt(attempt);
                    return Err(Failed::Again(format!("{object}: {} at {at}", refusal.detail), None));
                }
            }
        }
        let end = part.end();
        let moved = part.reached - from;
        if let Some(body) = body.filter(|_| part.reached >= end && moved >= CHUNK && !part.flight.stopped() && !paced(task.priority.load(Ordering::Acquire))) {
            lock(&self.speeds).rate(moved as f64 / body.elapsed().as_secs_f64().max(1e-3));
        }
        match part.reached >= end {
            true => Ok(()),
            false => Err(Failed::Again(format!("{object}: the body ended at {} of {end}", part.reached), None)),
        }
    }

    /// Whether `task`'s origin gave a new place to read it once storage refused `url` (`Origin::renew`), which its
    /// requests then ask.
    async fn renewed(&self, task: &Task, url: &str) -> Result<bool> {
        if !task.origin.renew(&task.object, url).await? {
            return Ok(false);
        }
        let mut located = task.origin.locate(std::slice::from_ref(&task.object)).await?;
        match located.pop().filter(|here| here.http().is_some()) {
            Some(here) => {
                tracing::info!(object = %task.object.sha256, "storage refused its URL: read where the origin renewed it");
                if let Some(public) = here.http().and_then(|h| h.public) {
                    task.write_back.store(public, Ordering::Release);
                }
                *lock(&task.renewed) = Some(here);
                Ok(true)
            }
            None => Ok(false),
        }
    }

    /// The object read whole from a file. A step that takes `VOLUME_STALL` is abandoned, and a
    /// volume's abandoned read keeps it out of every fetch until it returns.
    async fn read_file(&self, task: &Task, admission: &Partial, path: PathBuf, volume: Option<&VolumeOrigin>) -> FileRead {
        let length = task.object.length;
        let stuck = || FileRead::Stuck(format!("{}: no step in {} s", path.display(), VOLUME_STALL.as_secs()));
        let mut part = match Part::new(self, admission, 0, length, None, None) {
            Ok(part) => part,
            Err(refusal) => return FileRead::Failed(refusal),
        };
        let opening = path.clone();
        let opened = blocking(
            volume,
            move || -> std::io::Result<std::fs::File> {
                let file = std::fs::File::open(&opening)?;
                let metadata = file.metadata()?;
                if !metadata.is_file() || metadata.len() != length {
                    return Err(std::io::ErrorKind::NotFound.into());
                }
                Ok(file)
            },
            tokio::time::sleep(VOLUME_STALL),
        )
        .await;
        let mut file = match opened {
            None => return stuck(),
            Some(Err(_)) => return FileRead::Absent,
            Some(Ok(file)) => file,
        };
        // The file's bytes replace whatever an earlier fetch kept, and count as they come.
        task.received.store(0, Ordering::Release);
        task.kept.store(0, Ordering::Release);
        while part.reached < length {
            let want = (length - part.reached).min(STEP as u64) as usize;
            let step = blocking(
                volume,
                move || {
                    let mut buffer = vec![0; want];
                    let read = file.read_exact(&mut buffer);
                    (file, buffer, read)
                },
                tokio::time::sleep(VOLUME_STALL),
            )
            .await;
            let Some((back, buffer, read)) = step else {
                return stuck();
            };
            if read.is_err() {
                return FileRead::Absent;
            }
            file = back;
            // Ours on the link when the volume is across the network: never an install's download.
            SHARE.counted(task.priority.load(Ordering::Acquire), buffer.len());
            let read = buffer.len() as u64;
            if let Err(refusal) = part.push(task, &buffer).await {
                return FileRead::Failed(refusal);
            }
            if volume.is_some() {
                self.stats.volume_read.fetch_add(read, Ordering::Relaxed);
            }
        }
        match part.flush().await {
            Ok(()) => FileRead::Done,
            Err(refusal) => FileRead::Failed(refusal),
        }
    }

    /// A public object onto the volume, behind everything else.
    fn write_back(self: &Arc<Self>, object: ObjectRef, replace: bool) {
        let Some(volume) = self.volume.clone() else {
            return;
        };
        self.busy_one();
        let shared = Arc::clone(self);
        tokio::spawn(async move {
            struct BusyGuard(Arc<Shared>);
            impl Drop for BusyGuard {
                fn drop(&mut self) {
                    self.0.unbusy();
                }
            }
            let _busy = BusyGuard(Arc::clone(&shared));
            #[cfg(test)]
            {
                let gate = lock(&shared.write_back_gate).clone();
                if let Some(mut gate) = gate {
                    let _ = gate.wait_for(|released| *released).await;
                }
            }
            if let Ok(_writing) = shared.write_backs.acquire().await {
                if volume.answering() {
                    let store = Arc::clone(&shared.store);
                    let wrote = tokio::task::spawn_blocking(move || volume.write(&store, &object, replace)).await;
                    match wrote {
                        Ok(Wrote::Written) => shared.stats.volume_written.fetch_add(1, Ordering::Relaxed),
                        Ok(Wrote::Skipped) => shared.stats.volume_skipped.fetch_add(1, Ordering::Relaxed),
                        _ => 0,
                    };
                }
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn share_earned_and_pace_wait_handle_nan_inf_zero_and_huge_values() {
        assert_eq!(pace_wait(f64::NAN, 100.0), None);
        assert_eq!(pace_wait(-10.0, f64::NAN), None);
        assert_eq!(pace_wait(-10.0, 0.0), None);
        assert_eq!(pace_wait(-10.0, -5.0), None);
        assert_eq!(pace_wait(-10.0, f64::INFINITY), None);
        assert_eq!(pace_wait(f64::NEG_INFINITY, 100.0), None);
        assert_eq!(pace_wait(5.0, 100.0), Some(Duration::ZERO));
        // Huge debt clamps safely to WINDOW without overflowing Duration.
        assert_eq!(pace_wait(-1e300, 1.0), Some(WINDOW));

        let rt = tokio::runtime::Builder::new_current_thread().enable_time().build().unwrap();
        rt.block_on(async {
            for bad_allowance in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, -10.0, f64::MIN_POSITIVE] {
                let share = Share::default();
                share.flights.store(100, Ordering::Release);
                share.allowance.store(bad_allowance.to_bits(), Ordering::Release);
                let mut pacer = Pacer { tokens: -1024.0, at: Some(Instant::now()) };
                assert!(share.earned(&mut pacer).await);
            }
            // Non-finite tokens must also never panic.
            let share = Share::default();
            share.flights.store(1, Ordering::Release);
            share.allowance.store(1024.0f64.to_bits(), Ordering::Release);
            let mut pacer = Pacer { tokens: f64::NAN, at: Some(Instant::now()) };
            assert!(share.earned(&mut pacer).await);
        });
    }

    #[test]
    fn a_cut_fetch_waits_for_its_write_off_the_async_threads() {
        let dir = tempfile::tempdir().unwrap();
        let (_w, store) = crate::store::test_store(dir.path());
        let object = ObjectRef::of(b"cut");
        let arriving = Arriving(Some((store.partial(&object).unwrap(), store.claim_blocking(&object).into())));
        arriving.writer().write_at(0, b"cu").unwrap();

        let (file, (begun, begins), (end, ends)) = (arriving.shared_file(), std::sync::mpsc::channel(), std::sync::mpsc::channel());
        let write = std::thread::spawn(move || {
            let _under_way = file.read().unwrap();
            begun.send(()).unwrap();
            ends.recv_timeout(Duration::from_secs(10)).is_ok()
        });
        begins.recv().unwrap();
        tokio::runtime::Builder::new_current_thread().build().unwrap().block_on(async {
            drop(arriving);
            assert!(store.claim(&object).is_none(), "the next fetch waits for the write");
            let _ = end.send(());
        });
        assert!(write.join().unwrap(), "the async thread waited for the write");
        let _next = store.claim_blocking(&object);
        assert_eq!(store.partial(&object).unwrap().held(), [(0, 2)]);
    }

    fn srdf_priority(band: u64, seq: u64, rank: u32) -> u64 {
        let slot = (band << 27) | seq;
        2 + ((slot << 32) | u64::from(rank))
    }

    #[test]
    fn slots_outranked_preempts_large_band_for_small_band_and_respects_aging() {
        let rt = tokio::runtime::Builder::new_current_thread().enable_time().build().unwrap();
        rt.block_on(async {
            let slots = Slots::new(1);
            let _held = slots.take(srdf_priority(4, 101, 0)).await;

            // Band-0 tiny job (seq 102) waiting in Slots strictly outranks in-flight Band-4 job (seq 101).
            let waiter = tokio::spawn({
                let slots = Arc::clone(&slots);
                async move { slots.take(srdf_priority(0, 102, 0)).await }
            });
            tokio::task::yield_now().await;

            assert!(
                slots.outranked(srdf_priority(4, 101, 0)),
                "waiting Band-0 job (seq 102) must preempt in-flight Band-4 job (seq 101)"
            );
            // Same-job components do not outrank each other.
            assert!(
                !slots.outranked(srdf_priority(0, 102, 1)),
                "same job (seq 102) must not preempt itself across ranks"
            );
            // Once seq 101 ages to Band 0, younger Band-0 seq 102 must NOT preempt seq 101.
            assert!(
                !slots.outranked(srdf_priority(0, 101, 0)),
                "aged Band-0 seq 101 must not yield to younger Band-0 seq 102"
            );

            drop(_held);
            let _ = waiter.await.unwrap();
        });
    }

    struct BarrierOrigin {
        files: HashMap<String, PathBuf>,
        gate_sha: String,
        entered: watch::Sender<bool>,
        release: watch::Receiver<bool>,
        located: Arc<Mutex<Vec<String>>>,
    }

    impl Origin for BarrierOrigin {
        fn locate<'a>(&'a self, objects: &'a [ObjectRef]) -> super::super::Boxed<'a, Result<Vec<Location>>> {
            let objects = objects.to_vec();
            Box::pin(async move {
                let mut out = Vec::with_capacity(objects.len());
                for obj in &objects {
                    lock(&self.located).push(obj.sha256.clone());
                    if obj.sha256 == self.gate_sha {
                        let _ = self.entered.send(true);
                        let mut rx = self.release.clone();
                        let _ = rx.wait_for(|&released| released).await;
                    }
                    let path = self.files.get(&obj.sha256).expect("fixture file").clone();
                    out.push(Location::File(path));
                }
                Ok(out)
            })
        }
    }

    #[test]
    fn what_lands_once_nobody_waits_for_it_is_told() {
        let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
        rt.block_on(async {
            let tmp = tempfile::tempdir().unwrap();
            let (_w, store) = crate::store::test_store(tmp.path().join("store"));
            let store = Arc::new(store);
            let ((waited, at), (left, left_at)) = (write_fixture_blob(tmp.path(), "waited", b"waited for"), write_fixture_blob(tmp.path(), "left", b"given up"));
            let ((entered, mut enters), (release, released)) = (watch::channel(false), watch::channel(false));
            let origin: Arc<dyn Origin> = Arc::new(BarrierOrigin {
                files: HashMap::from([(waited.sha256.clone(), at), (left.sha256.clone(), left_at)]),
                gate_sha: left.sha256.clone(), entered, release: released, located: Arc::default(),
            });
            let fetcher = Arc::new(super::super::Fetcher::new(Arc::clone(&store), Client::new(super::super::SourcePolicy::default()), None, Default::default()));
            let told = Arc::new(AtomicUsize::new(0));
            let tells = Arc::clone(&told);
            fetcher.on_late(move || { tells.fetch_add(1, Ordering::AcqRel); });
            fetcher.objects(&origin, std::slice::from_ref(&waited), &Default::default()).await.unwrap();

            let fetch = tokio::spawn({
                let (fetcher, origin, left) = (Arc::clone(&fetcher), Arc::clone(&origin), left.clone());
                async move { fetcher.objects(&origin, std::slice::from_ref(&left), &Default::default()).await.map(drop) }
            });
            enters.wait_for(|entered| *entered).await.unwrap();
            // Its commit can't end while this is held.
            let commit = store.active.lock().unwrap();
            release.send(true).unwrap();
            while !store.object_path(&left.sha256).exists() { tokio::time::sleep(Duration::from_millis(5)).await; }
            fetch.abort();
            while fetcher.fetching(std::slice::from_ref(&left))[0].is_some() { tokio::time::sleep(Duration::from_millis(5)).await; }
            assert_eq!(told.load(Ordering::Acquire), 0, "one that's waited for isn't told, and the other isn't over");
            drop(commit);
            while told.load(Ordering::Acquire) == 0 { tokio::time::sleep(Duration::from_millis(5)).await; }
            assert!(store.holds(&left) && store.active.lock().unwrap().partials.is_empty());
        });
    }

    fn write_fixture_blob(dir: &std::path::Path, name: &str, bytes: &[u8]) -> (ObjectRef, PathBuf) {
        let path = dir.join(name);
        std::fs::write(&path, bytes).unwrap();
        (ObjectRef::of(bytes), path)
    }

    #[test]
    fn fetcher_srdf_small_want_finishes_before_large_wants_remaining_chunks() {
        let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
        rt.block_on(async {
            let tmp = tempfile::tempdir().unwrap();
            let (_w, raw_store) = crate::store::test_store(tmp.path().join("store"));
            let store = Arc::new(raw_store);
            let blobs = tmp.path().join("blobs");
            std::fs::create_dir_all(&blobs).unwrap();

            // Job #101 (Band 4, e.g. 9.2 GiB): 4 chunks; Job #102 (Band 0, e.g. 1.5 MiB): 1 chunk.
            let (a1, p_a1) = write_fixture_blob(&blobs, "a1", &vec![0xA1u8; 4096]);
            let (a2, p_a2) = write_fixture_blob(&blobs, "a2", &vec![0xA2u8; 4096]);
            let (a3, p_a3) = write_fixture_blob(&blobs, "a3", &vec![0xA3u8; 4096]);
            let (a4, p_a4) = write_fixture_blob(&blobs, "a4", &vec![0xA4u8; 4096]);
            let (b1, p_b1) = write_fixture_blob(&blobs, "b1", &vec![0xB1u8; 4096]);

            let (entered_tx, mut entered_rx) = watch::channel(false);
            let (release_tx, release_rx) = watch::channel(false);
            let located = Arc::new(Mutex::new(Vec::new()));
            let origin: Arc<dyn Origin> = Arc::new(BarrierOrigin {
                files: HashMap::from([
                    (a1.sha256.clone(), p_a1),
                    (a2.sha256.clone(), p_a2),
                    (a3.sha256.clone(), p_a3),
                    (a4.sha256.clone(), p_a4),
                    (b1.sha256.clone(), p_b1),
                ]),
                gate_sha: a1.sha256.clone(),
                entered: entered_tx,
                release: release_rx,
                located: Arc::clone(&located),
            });

            let client = Client::new(super::super::SourcePolicy::default());
            let fetcher = Arc::new(super::super::Fetcher::new(
                store,
                client,
                None,
                super::super::Config { requests: 1 },
            ));

            let p_large = srdf_priority(4, 101, 0);
            let p_small = srdf_priority(0, 102, 0);

            let finished = Arc::new(Mutex::new(Vec::<&'static str>::new()));
            let large_task = tokio::spawn({
                let fetcher = Arc::clone(&fetcher);
                let origin = Arc::clone(&origin);
                let objs = vec![a1.clone(), a2.clone(), a3.clone(), a4.clone()];
                let finished = Arc::clone(&finished);
                async move {
                    fetcher.objects(&origin, &objs, &super::super::Want { priority: p_large, ..Default::default() }).await.unwrap();
                    lock(&finished).push("large_101");
                }
            });

            // Wait via level-triggered watch until chunk a1 of Job #101 is in flight while a2..a4 are queued.
            let _ = entered_rx.wait_for(|&entered| entered).await;

            // Now Job #102 (1.5 MiB, Band 0) arrives while Job #101 is mid-download.
            let small_task = tokio::spawn({
                let fetcher = Arc::clone(&fetcher);
                let origin = Arc::clone(&origin);
                let objs = vec![b1.clone()];
                let finished = Arc::clone(&finished);
                async move {
                    fetcher.objects(&origin, &objs, &super::super::Want { priority: p_small, ..Default::default() }).await.unwrap();
                    lock(&finished).push("small_102");
                }
            });

            // Ensure b1 is registered in the queue before releasing a1.
            while fetcher.fetching(std::slice::from_ref(&b1))[0].is_none() {
                tokio::task::yield_now().await;
            }
            let _ = release_tx.send(true);

            let (r_small, r_large) = tokio::join!(small_task, large_task);
            r_small.unwrap();
            r_large.unwrap();

            let order = lock(&located).clone();
            assert_eq!(order[0], a1.sha256, "a1 started first before small job arrived");
            assert_eq!(order[1], b1.sha256, "small job #102 (Band 0) must preempt queued chunks a2..a4 of large job #101 (Band 4)");
            assert_eq!(*lock(&finished), vec!["small_102", "large_101"], "small job #102 must finish before large job #101");
        });
    }

    #[test]
    fn fetcher_promote_prevents_starvation_of_aged_large_want() {
        let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
        rt.block_on(async {
            let tmp = tempfile::tempdir().unwrap();
            let (_w, raw_store) = crate::store::test_store(tmp.path().join("store"));
            let store = Arc::new(raw_store);
            let blobs = tmp.path().join("blobs");
            std::fs::create_dir_all(&blobs).unwrap();

            let (a1, p_a1) = write_fixture_blob(&blobs, "a1", &vec![0x11u8; 4096]);
            let (a2, p_a2) = write_fixture_blob(&blobs, "a2", &vec![0x12u8; 4096]);
            let (b1, p_b1) = write_fixture_blob(&blobs, "b1", &vec![0x21u8; 4096]);
            let (c1, p_c1) = write_fixture_blob(&blobs, "c1", &vec![0x31u8; 4096]);

            let (entered_tx, mut entered_rx) = watch::channel(false);
            let (release_tx, release_rx) = watch::channel(false);
            let located = Arc::new(Mutex::new(Vec::new()));
            let origin: Arc<dyn Origin> = Arc::new(BarrierOrigin {
                files: HashMap::from([
                    (a1.sha256.clone(), p_a1),
                    (a2.sha256.clone(), p_a2),
                    (b1.sha256.clone(), p_b1),
                    (c1.sha256.clone(), p_c1),
                ]),
                gate_sha: a1.sha256.clone(),
                entered: entered_tx,
                release: release_rx,
                located: Arc::clone(&located),
            });

            let client = Client::new(super::super::SourcePolicy::default());
            let fetcher = Arc::new(super::super::Fetcher::new(
                store,
                client,
                None,
                super::super::Config { requests: 1 },
            ));

            // Job #101 starts in Band 4.
            let large_task = tokio::spawn({
                let fetcher = Arc::clone(&fetcher);
                let origin = Arc::clone(&origin);
                let objs = vec![a1.clone(), a2.clone()];
                async move {
                    fetcher.objects(&origin, &objs, &super::super::Want { priority: srdf_priority(4, 101, 0), ..Default::default() }).await.unwrap();
                }
            });
            let _ = entered_rx.wait_for(|&entered| entered).await;

            // Younger Band-0 job #120 and EMERGENCY job arrive.
            let young_task = tokio::spawn({
                let fetcher = Arc::clone(&fetcher);
                let origin = Arc::clone(&origin);
                let objs = vec![b1.clone()];
                async move {
                    fetcher.objects(&origin, &objs, &super::super::Want { priority: srdf_priority(0, 120, 0), ..Default::default() }).await.unwrap();
                }
            });
            let emergency_task = tokio::spawn({
                let fetcher = Arc::clone(&fetcher);
                let origin = Arc::clone(&origin);
                let objs = vec![c1.clone()];
                async move {
                    fetcher.objects(&origin, &objs, &super::super::Want { priority: EMERGENCY, ..Default::default() }).await.unwrap();
                }
            });

            while fetcher.fetching(std::slice::from_ref(&b1))[0].is_none()
                || fetcher.fetching(std::slice::from_ref(&c1))[0].is_none()
            {
                tokio::task::yield_now().await;
            }

            // Simulate 60s anti-starvation aging: Job #101 promotes from Band 4 -> Band 0 (seq=101 < seq=120).
            // Also verify promote never demotes EMERGENCY c1.
            fetcher.promote(&[a2.clone(), c1.clone()], srdf_priority(0, 101, 0));

            let _ = release_tx.send(true);
            let (r_e, r_l, r_y) = tokio::join!(emergency_task, large_task, young_task);
            r_e.unwrap();
            r_l.unwrap();
            r_y.unwrap();

            let order = lock(&located).clone();
            assert_eq!(order, vec![a1.sha256, c1.sha256, a2.sha256, b1.sha256],
                "EMERGENCY c1 must never be demoted, and aged Band-0 seq 101 (a2) must preempt younger Band-0 seq 120 (b1)");
        });
    }

    #[test]
    fn dead_drip_guard_catches_pathological_drips_and_allows_slow_links() {
        assert!(!dead_drip(Duration::from_secs(29), 1));
        assert!(dead_drip(Duration::from_secs(30), 1), "1 B over 30 s is a dead drip");
        assert!(dead_drip(Duration::from_secs(60), 30 << 10), "512 B/s over 60 s is a dead drip");
        assert!(!dead_drip(Duration::from_secs(30), 24 * 30 * 1024), "24 KiB/s R2 cold fill must NOT be cut");
        assert!(!dead_drip(Duration::from_secs(30), 16 * 30 * 1024), "16 KiB/s slow link must NOT be cut");
        assert!(!dead_drip(Duration::from_secs(30), 1 << 20));
    }

    #[test]
    fn hedge_budget_stays_available_on_new_tasks_after_64mib_earlier_hedges() {
        // Even after earlier models exhausted 4x DUPLICATE with zero new global bytes,
        // a new task can always fire at least 2 (up to 4) hedges on a stalled 1 MiB tail.
        let one_mib = 1 << 20;
        for spent in [0, one_mib, 2 * one_mib, 3 * one_mib] {
            assert!(can_hedge(spent, one_mib, DUPLICATE * 4, 0));
        }
        assert!(!can_hedge(4 * one_mib, one_mib, DUPLICATE * 4, 0));

        let rt = tokio::runtime::Builder::new_current_thread().enable_time().build().unwrap();
        rt.block_on(async {
            let tmp = tempfile::tempdir().unwrap();
            let (_w, raw_store) = crate::store::test_store(tmp.path().join("store"));
            let store = Arc::new(raw_store);
            let client = Client::new(super::super::SourcePolicy::default());
            let shared = Shared::new(store.clone(), client, None, 8);
            // Simulate earlier downloads having spent 2x DUPLICATE while busy never returned to 0.
            shared.duplicated.store(DUPLICATE * 2, Ordering::Relaxed);
            {
                let mut speeds = lock(&shared.speeds);
                speeds.first(Duration::ZERO);
                speeds.rate(1e9);
            }

            let obj = ObjectRef { sha256: "a".repeat(64), length: one_mib };
            let origin: Arc<dyn Origin> = Arc::new(BarrierOrigin {
                files: HashMap::new(),
                gate_sha: String::new(),
                entered: watch::channel(false).0,
                release: watch::channel(false).1,
                located: Arc::new(Mutex::new(Vec::new())),
            });
            let waiter = shared.want(&obj, &origin, SOFTWARE, false);
            let task = waiter.task();
            let admission = store.partial(&obj).unwrap();
            let (tx, mut rx) = mpsc::unbounded_channel();
            let _part = Part::new(&shared, &admission, 0, one_mib, Some((Arc::clone(&task), tx)), None).unwrap();

            tokio::time::sleep(Duration::from_millis(10)).await;

            let slot1 = shared.slots.take(SOFTWARE).await;
            assert!(shared.help(slot1).is_ok(), "first tail hedge must fire despite prior global hedges");
            assert!(matches!(rx.try_recv(), Ok(Take::Hedge(_, 0, len, _)) if len == one_mib));

            let slot2 = shared.slots.take(SOFTWARE).await;
            assert!(shared.help(slot2).is_ok(), "second tail hedge must also fire");
            assert!(matches!(rx.try_recv(), Ok(Take::Hedge(_, 0, len, _)) if len == one_mib));
            assert_eq!(task.hedged.load(Ordering::Relaxed), 2);
        });
    }

    /// Only requests take turns at the disk, a hedge too, and what they wrote is there as they end. A model read from a file goes on as before.
    #[test]
    fn a_downloads_requests_take_turns_and_a_file_does_not() {
        let rt = tokio::runtime::Builder::new_current_thread().enable_time().build().unwrap();
        rt.block_on(async {
            let tmp = tempfile::tempdir().unwrap();
            let (_w, raw_store) = crate::store::test_store(tmp.path().join("store"));
            let store = Arc::new(raw_store);
            let shared = Shared::new(store.clone(), Client::new(super::super::SourcePolicy::default()), None, 8);
            let obj = ObjectRef { sha256: "d".repeat(64), length: 3 << 18 };
            let origin: Arc<dyn Origin> = Arc::new(BarrierOrigin {
                files: HashMap::new(),
                gate_sha: String::new(),
                entered: watch::channel(false).0,
                release: watch::channel(false).1,
                located: Arc::new(Mutex::new(Vec::new())),
            });
            let waiter = shared.want(&obj, &origin, SOFTWARE, false);
            let task = waiter.task();
            let admission = store.partial(&obj).unwrap();
            let (tx, _rx) = mpsc::unbounded_channel();
            let request = Part::new(&shared, &admission, 0, obj.length, Some((Arc::clone(&task), tx)), None).unwrap();
            let hedge = Part::new(&shared, &admission, 0, obj.length, None, Some(Arc::clone(&request.flight.race))).unwrap();
            let file = Part::new(&shared, &admission, 0, obj.length, None, None).unwrap();
            for (mut part, paced) in [(request, platform::durable::Paced::one_of_many()), (hedge, platform::durable::Paced::one_of_many()), (file, platform::durable::Paced::default())] {
                part.push(&task, &vec![7; obj.length as usize]).await.unwrap();
                assert_eq!(part.writer.as_ref().unwrap().paced, paced, "its own pace, and nothing left unwritten");
            }
        });
    }

    #[test]
    fn fresh_connection_selection_and_route_invalidation_on_retries_and_hedges() {
        assert!(!use_fresh_connection(1, false));
        assert!(use_fresh_connection(2, false));
        assert!(use_fresh_connection(3, false));
        assert!(use_fresh_connection(1, true));

        let rt = tokio::runtime::Builder::new_current_thread().enable_time().build().unwrap();
        rt.block_on(async {
            let tmp = tempfile::tempdir().unwrap();
            let (_w, raw_store) = crate::store::test_store(tmp.path().join("store"));
            let store = Arc::new(raw_store);
            let client = Client::new(super::super::SourcePolicy::default());
            let shared = Shared::new(store, client, None, 8);
            let obj = ObjectRef { sha256: "b".repeat(64), length: 1 << 20 };
            let origin: Arc<dyn Origin> = Arc::new(BarrierOrigin {
                files: HashMap::new(),
                gate_sha: String::new(),
                entered: watch::channel(false).0,
                release: watch::channel(false).1,
                located: Arc::new(Mutex::new(Vec::new())),
            });
            let waiter = shared.want(&obj, &origin, SOFTWARE, false);
            let task = waiter.task();

            let addr = std::net::SocketAddr::from(([93, 184, 216, 34], 443));
            shared.client.policy().resolved.seed("r2.example.com", vec![addr]);
            shared.client.policy().resolved.seed("hub.example.com", vec![addr]);
            *lock(&task.delivery) = Some("https://r2.example.com/blob?sig=stale".to_owned());

            shared.invalidate_route(&task, "https://hub.example.com/objects/test");

            assert!(lock(&task.delivery).is_none(), "cached 307 delivery URL must be cleared");
            assert!(!shared.client.policy().resolved.contains("r2.example.com"), "delivery host DNS cache must be forgotten");
            assert!(!shared.client.policy().resolved.contains("hub.example.com"), "origin host DNS cache must be forgotten");
        });
    }

    #[test]
    fn isolated_repeat_timeout_does_not_halve_global_concurrency_while_other_streams_flow() {
        let rt = tokio::runtime::Builder::new_current_thread().enable_time().build().unwrap();
        rt.block_on(async {
            let tmp = tempfile::tempdir().unwrap();
            let (_w, raw_store) = crate::store::test_store(tmp.path().join("store"));
            let store = Arc::new(raw_store);
            let client = Client::new(super::super::SourcePolicy::default());
            let shared = Shared::new(store.clone(), client, None, 32);
            {
                let mut pace = lock(&shared.pace);
                pace.level = 32;
                pace.max = 32;
                pace.flowing = true;
            }
            let obj = ObjectRef { sha256: "c".repeat(64), length: 2 << 20 };
            let origin: Arc<dyn Origin> = Arc::new(BarrierOrigin {
                files: HashMap::new(),
                gate_sha: String::new(),
                entered: watch::channel(false).0,
                release: watch::channel(false).1,
                located: Arc::new(Mutex::new(Vec::new())),
            });
            let waiter = shared.want(&obj, &origin, SOFTWARE, false);
            let task = waiter.task();
            let admission = store.partial(&obj).unwrap();
            let (tx, _rx) = mpsc::unbounded_channel();
            let _p1 = Part::new(&shared, &admission, 0, 1 << 20, Some((Arc::clone(&task), tx.clone())), None).unwrap();
            let _p2 = Part::new(&shared, &admission, 1 << 20, 2 << 20, Some((Arc::clone(&task), tx)), None).unwrap();

            // Repeat timeout on one isolated range while other streams flow must not halve concurrency.
            shared.congested_for_attempt(2);
            assert_eq!(lock(&shared.pace).level, 32);

            // First-attempt congestion still halves once.
            shared.congested_for_attempt(1);
            assert_eq!(lock(&shared.pace).level, 16);

            // Genuine outage (no streams flowing) halves even on repeat attempts.
            {
                let mut pace = lock(&shared.pace);
                pace.halved = None;
                pace.flowing = false;
                pace.seen = shared.stats.received.load(Ordering::Relaxed);
            }
            shared.congested_for_attempt(2);
            assert_eq!(lock(&shared.pace).level, 8);

            // Slow-link congestion can adapt all the way down to 1-2 connections (removing the old floor of 8, tfs-311).
            for expected in [4, 2, 1, 1] {
                lock(&shared.pace).halved = None;
                shared.congested();
                assert_eq!(lock(&shared.pace).level, expected);
            }
        });
    }

    #[test]
    fn panicking_origin_decrements_busy_and_unblocks_settled_and_waiters() {
        struct PanickingOrigin;
        impl Origin for PanickingOrigin {
            fn locate<'a>(&'a self, _objects: &'a [ObjectRef]) -> super::super::Boxed<'a, Result<Vec<Location>>> {
                Box::pin(async {
                    panic!("simulated token provider / origin panic");
                })
            }
        }

        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        rt.block_on(async {
            let dir = tempfile::tempdir().unwrap();
            let (_w, raw_store) = crate::store::test_store(dir.path().join("store"));
            let store = Arc::new(raw_store);
            let client = Client::new(super::super::SourcePolicy::default());
            let fetcher = super::super::Fetcher::new(
                store,
                client,
                None,
                super::super::Config { requests: 1 },
            );
            let origin: Arc<dyn Origin> = Arc::new(PanickingOrigin);
            let target = ObjectRef::of(b"panic-target-object");
            let err = tokio::time::timeout(
                Duration::from_secs(2),
                fetcher.objects(&origin, std::slice::from_ref(&target), &super::super::Want::default()),
            )
            .await
            .expect("waiter must not hang when fetch task panics")
            .unwrap_err();
            assert_eq!(err.code, Code::TRANSFER_FAILED);
            tokio::time::timeout(Duration::from_secs(2), fetcher.settled())
                .await
                .expect("settled() must not wedge after a panicking fetch task");
            assert!(fetcher.is_settled());
        });
    }

    #[test]
    fn shared_fetch_propagates_length_mismatch_as_integrity_error() {
        struct UnreachableOrigin;
        impl Origin for UnreachableOrigin {
            fn locate<'a>(&'a self, _objects: &'a [ObjectRef]) -> super::super::Boxed<'a, Result<Vec<Location>>> {
                Box::pin(async {
                    panic!("origin must not be contacted when local blob length mismatches caller ref");
                })
            }
        }

        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        rt.block_on(async {
            let dir = tempfile::tempdir().unwrap();
            let (_w, raw_store) = crate::store::test_store(dir.path().join("store"));
            let store = Arc::new(raw_store);
            let client = Client::new(super::super::SourcePolicy::default());
            let shared = Arc::new(Shared::new(Arc::clone(&store), client, None, 4));
            let origin: Arc<dyn Origin> = Arc::new(UnreachableOrigin);

            // Case 1: valid blob already present before claim with a different caller length.
            let actual_pre = store.put_bytes(b"valid-pre-claim-blob").unwrap();
            let bad_pre = ObjectRef {
                sha256: actual_pre.sha256.clone(),
                length: actual_pre.length + 1,
            };
            let waiter_pre = shared.want(&bad_pre, &origin, SOFTWARE, false);
            let task_pre = waiter_pre.task();
            let permit_pre = shared.slots.take(SOFTWARE).await;
            let err_pre = shared.fetch(&task_pre, permit_pre).await.unwrap_err();
            assert_eq!(err_pre.code, Code::OBJECT_ID_MISMATCH);
            assert_eq!(crate::Failure::from(err_pre).kind, crate::Kind::Integrity);
            assert!(store.holds(&actual_pre), "valid blob must remain intact on caller length mismatch");

            // Case 2: blob lands while another process holds the claim, then post-claim reuse sees mismatch.
            let bytes_post = b"valid-post-claim-blob";
            let actual_post = ObjectRef::of(bytes_post);
            let bad_post = ObjectRef {
                sha256: actual_post.sha256.clone(),
                length: actual_post.length + 1,
            };
            let claim = store.claim(&bad_post).expect("claim should succeed");
            let waiter_post = shared.want(&bad_post, &origin, SOFTWARE, false);
            let task_post = waiter_post.task();
            let permit_post = shared.slots.take(SOFTWARE).await;
            let shared_post = Arc::clone(&shared);
            let handle = tokio::spawn(async move { shared_post.fetch(&task_post, permit_post).await });

            // Let fetch() pass the first reuse() check (absent) and park waiting on the claim.
            tokio::time::sleep(Duration::from_millis(50)).await;
            store.put_bytes(bytes_post).unwrap();
            drop(claim);

            let err_post = tokio::time::timeout(Duration::from_secs(2), handle)
                .await
                .expect("post-claim fetch must not hang")
                .unwrap()
                .unwrap_err();
            assert_eq!(err_post.code, Code::OBJECT_ID_MISMATCH);
            assert_eq!(crate::Failure::from(err_post).kind, crate::Kind::Integrity);
            assert!(store.holds(&actual_post), "valid blob must remain intact on post-claim mismatch");
        });
    }
}
