//! The one reclaim order. Every memory consumer tries its real allocation before each step,
//! so nothing is evicted or waited on needlessly. No lock crosses a GPU wait or a callback,
//! and a wait holds a producer guard, so capture entry waits for it.
use crate::working::{self, PoolId};
use crate::{
    AllocationFailure, AllocationResult, Completion, Device, Error,
    ReclaimReason, Result, cache_owner, plan,
};
use std::collections::BTreeSet;
use std::ops::RangeInclusive;
use std::sync::OnceLock;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

/// Last resort against an owner callback that can never return, because it waits on something
/// this caller holds. No signal can tell that apart from a slow callback.
pub(crate) const RECOVERY_BUDGET: Duration = Duration::from_secs(2);

// Idle region classes, evicted lowest first. See `State::rank`.
pub(crate) const CONTENTLESS: u8 = 0;
pub(crate) const PREFETCHED: u8 = 1;
pub(crate) const UNPLANNED: u8 = 2;
pub(crate) const LATER_PHASE: u8 = 3;
pub(crate) const PHASE_FRESH: u8 = 4;
pub(crate) const PHASE_USED: u8 = 5;
pub(crate) const PHASE_NEXT: u8 = 6;
pub(crate) const HIGH: u8 = 7;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Wait {
    /// Peer service and owner collection: completed memory only.
    No,
    /// May also wait for GPU work already submitted and, before this process's weights go, an
    /// idle peer's answer; never on another thread, or on a process in a request.
    Local,
    /// May also wait for owner callbacks and peers.
    Yes,
}

#[derive(Clone, Copy, Default)]
pub(crate) struct Protect<'a> {
    /// The caller's own demand is never evicted.
    pub(crate) regions: Option<&'a BTreeSet<u64>>,
    /// The graph pool being prepared keeps its pages.
    pub(crate) pool: Option<PoolId>,
    /// The caller's fit already counts completed working pages, or they are not its to take.
    pub(crate) keep_working: bool,
    /// A weight's demand, or a loop's working one, leaves the free pages the rest of this phase
    /// will use again: they would only map straight back. It takes weights first, these pages last.
    pub(crate) keep_phase: bool,
    /// The caller's retry takes free working pages in place: what a wait completes is tried
    /// once before any working page goes.
    pub(crate) reuse_working: bool,
    /// The absent region this is for: a region of its size evicted moves its pages there.
    pub(crate) into: Option<u64>,
    /// No smaller unit stands behind the caller (a Region's fill, a working allocation): in a
    /// request, with nothing of ours left to give, it waits for memory held outside this process
    /// (`OUTSIDE_WAIT`).
    pub(crate) outside: bool,
}

/// Sampling cadence while waiting for another live Cozy request or active release to free VRAM
/// (resolution, never a kill deadline).
const OUTSIDE_POLL: Duration = Duration::from_millis(250);

/// View of one peer holder on the same GPU for evidence-based outside-wait decisions (`cr-364`, `RB-6`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct OutsidePeer {
    pid: u32,
    started_ns: u64,
    running: bool,
    waiting: bool,
}

/// Decision made on one tick of [`OutsideWaitEvaluator`] (`cr-364`).
#[derive(Clone, Debug, PartialEq, Eq)]
enum OutsideWaitDecision {
    /// Enough free bytes appeared on the card — retry allocation levers.
    RoomAvailable,
    /// A live `running` Cozy holder is working (even with constant VRAM) or VRAM is actively freeing.
    KeepWaiting,
    /// Confirmed evidence that waiting cannot succeed: fail OOM immediately.
    Stop {
        evidence: platform::liveness::Evidence,
        detail: String,
    },
}

/// Pure, testable evaluator for evidence-based `OUTSIDE_WAIT` (`cr-364`, `design/liveness.md` §2):
/// - Keeps waiting while any Cozy holder's ledger row is `running` AND its process is live (per
///   `platform::liveness`) with no wait cycle — **does NOT require `held` or `free` bytes to
///   keep changing** (steady-state denoise holds constant VRAM!).
/// - Fails immediately on:
///   1. **Wait cycle (`Evidence::Deadlock`)**: every `running` Cozy holder on the card is itself
///      waiting short for VRAM.
///   2. **Dead or hung Cozy holder (`Evidence::Hung` / `Evidence::Flat` / `Evidence::Exited`)**:
///      no live running Cozy holder remains.
///   3. **Static hold by non-Cozy PID or idle holder refusing trim (`Evidence::Flat`)**: no live
///      `running` Cozy holder exists and free VRAM is static (not increasing).
struct OutsideWaitEvaluator {
    target_free: usize,
    best_free: usize,
    static_non_cozy_ticks: u32,
    self_started_ns: u64,
    self_pid: u32,
}

impl OutsideWaitEvaluator {
    fn new(start_free: usize, want: usize, self_started_ns: u64, self_pid: u32) -> Self {
        Self {
            target_free: start_free.saturating_add(want),
            best_free: start_free,
            static_non_cozy_ticks: 0,
            self_started_ns,
            self_pid,
        }
    }

    fn step(
        &mut self,
        free_bytes: usize,
        peers: &[OutsidePeer],
        mut peer_liveness: impl FnMut(u32) -> platform::liveness::Report,
    ) -> OutsideWaitDecision {
        if free_bytes >= self.target_free {
            return OutsideWaitDecision::RoomAvailable;
        }

        let running_peers: Vec<&OutsidePeer> = peers.iter().filter(|p| p.running).collect();
        if !running_peers.is_empty() {
            // Rule 2 (`RB-6`): Wait cycle — every running Cozy holder is itself outside-waiting for
            // VRAM. Break symmetric cycles deterministically by `(started_ns, pid)`: the younger /
            // higher-pid waiter yields immediately while the oldest waiter stays alive and waits
            // for the yielding peer(s) to abort and release VRAM (never failing both co-tenants!).
            if running_peers.iter().all(|p| p.waiting) {
                let self_key = (self.self_started_ns, self.self_pid);
                let has_older_peer = running_peers
                    .iter()
                    .any(|p| (p.started_ns, p.pid) < self_key);
                if has_older_peer {
                    let pids: Vec<String> = running_peers.iter().map(|p| p.pid.to_string()).collect();
                    return OutsideWaitDecision::Stop {
                        evidence: platform::liveness::Evidence::Deadlock,
                        detail: format!(
                            "VRAM wait cycle: yielding to older running Cozy holder on this GPU (waiting peer pids {})",
                            pids.join(", ")
                        ),
                    };
                }
                // We are the oldest waiter in the cycle: keep waiting while at least one younger
                // waiting peer is live (and thus about to yield and release VRAM). If every peer
                // is hung/dead, stop so we never hang indefinitely.
                let mut last_stall: Option<(platform::liveness::Evidence, String)> = None;
                for peer in &running_peers {
                    let report = peer_liveness(peer.pid);
                    if report.is_live() {
                        self.static_non_cozy_ticks = 0;
                        return OutsideWaitDecision::KeepWaiting;
                    }
                    let ev = report
                        .evidence
                        .unwrap_or(platform::liveness::Evidence::Flat);
                    last_stall = Some((
                        ev,
                        format!(
                            "younger waiting Cozy holder pid {} stalled ({})",
                            peer.pid,
                            report.summary()
                        ),
                    ));
                }
                let (evidence, detail) = last_stall.unwrap_or((
                    platform::liveness::Evidence::Deadlock,
                    "VRAM wait cycle with no live younger Cozy waiter left to yield".into(),
                ));
                return OutsideWaitDecision::Stop { evidence, detail };
            }

            // Check liveness of non-waiting running Cozy holders: do NOT require VRAM bytes to
            // move (steady-state denoise holds constant VRAM!).
            let mut last_stall: Option<(platform::liveness::Evidence, String)> = None;
            for holder in running_peers.iter().filter(|p| !p.waiting) {
                let report = peer_liveness(holder.pid);
                if report.is_live() {
                    self.static_non_cozy_ticks = 0;
                    return OutsideWaitDecision::KeepWaiting;
                }
                let ev = report
                    .evidence
                    .unwrap_or(platform::liveness::Evidence::Flat);
                last_stall = Some((
                    ev,
                    format!("running Cozy holder pid {} stalled ({})", holder.pid, report.summary()),
                ));
            }
            let (evidence, detail) = last_stall.unwrap_or((
                platform::liveness::Evidence::HolderGone,
                "no live running Cozy holder remains on this GPU".into(),
            ));
            return OutsideWaitDecision::Stop { evidence, detail };
        }

        // No running Cozy holders (only non-Cozy PIDs or idle holders that already refused trim).
        // If free VRAM is actively increasing, wait for it to finish releasing; if static, fail
        // immediately instead of sitting on a 300 s clock.
        if free_bytes > self.best_free {
            self.best_free = free_bytes;
            self.static_non_cozy_ticks = 0;
            return OutsideWaitDecision::KeepWaiting;
        }
        self.static_non_cozy_ticks += 1;
        if self.static_non_cozy_ticks >= 2 {
            return OutsideWaitDecision::Stop {
                evidence: platform::liveness::Evidence::Flat,
                detail: "VRAM is statically held by a non-Cozy process or idle holder with no running Cozy request".into(),
            };
        }
        OutsideWaitDecision::KeepWaiting
    }
}

/// Wait on evidence until at least `want` more bytes come free on the card than at `start`, or
/// return `Ok(false)` once evidence proves waiting cannot succeed (wait cycle, hung/dead Cozy
/// holder, or static hold by non-Cozy PID / idle holder refusing trim; `cr-364`).
fn outside_gave(gpu: &Device, want: usize, start: usize) -> Result<bool> {
    let _waiting = crate::cooperative::WaitingGuard::enter(gpu.ordinal, want);
    let (self_started_ns, self_pid) = crate::cooperative::own_waiter_key(gpu.ordinal);
    let mut eval = OutsideWaitEvaluator::new(start, want, self_started_ns, self_pid);
    let mut watchers: std::collections::BTreeMap<u32, platform::liveness::PidWatcher> =
        std::collections::BTreeMap::new();
    loop {
        std::thread::sleep(OUTSIDE_POLL);
        let free = free_now(gpu)?;
        let peers: Vec<OutsidePeer> = crate::cooperative::peer_holders(gpu.ordinal)
            .into_iter()
            .map(|p| OutsidePeer {
                pid: p.pid,
                started_ns: p.started_ns,
                running: p.running,
                waiting: p.waiting,
            })
            .collect();
        let now = Instant::now();
        watchers.retain(|pid, _| peers.iter().any(|p| p.pid == *pid));
        match eval.step(free, &peers, |pid| {
            watchers
                .entry(pid)
                .or_insert_with(|| platform::liveness::PidWatcher::new(pid, now))
                .check(now, 0)
        }) {
            OutsideWaitDecision::RoomAvailable => return Ok(true),
            OutsideWaitDecision::KeepWaiting => continue,
            OutsideWaitDecision::Stop { evidence, detail } => {
                eprintln!(
                    "varena: GPU {}: stopping outside wait on evidence `{evidence}`: {detail}",
                    gpu.ordinal,
                );
                return Ok(false);
            }
        }
    }
}

/// The driver's free bytes now, the room's outside share sampled with them.
fn free_now(gpu: &Device) -> Result<usize> {
    let gate = crate::gate(gpu.ordinal)?;
    gate.not_capturing()?;
    let _context = gpu.driver().enter()?;
    gpu.sample()?;
    Ok(gpu.driver().memory_info()?.0)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Step {
    CompletedWorking,
    Contentless,
    IdlePools,
    PendingWorking,
    IdlePeers,
    Weights,
    Join,
    OwnerCaches,
    Peers,
    HighWeights,
}

// Scratch comes before any weight: it costs a remap or a wait, while every evicted weight is
// read again (H3 estimate for pending working: 112 GB per run). Time is measured, not assumed.
pub(crate) const STEPS: usize = 10;
const ORDER: [Step; STEPS] = [
    Step::CompletedWorking,
    Step::Contentless,
    Step::IdlePools,
    Step::PendingWorking,
    Step::IdlePeers,
    Step::Weights,
    Step::Join,
    Step::OwnerCaches,
    Step::Peers,
    Step::HighWeights,
];

static HOST_LOCK: OnceLock<fn() -> bool> = OnceLock::new();

/// A host runtime's "does this thread hold your global lock" (the GIL). Owner callbacks need
/// that lock, so an allocation holding it fails fast rather than waiting for them.
pub fn set_host_lock_probe(probe: fn() -> bool) {
    let _ = HOST_LOCK.set(probe);
}

struct Sequence<'a> {
    device: i32,
    gpu: &'static Device,
    wait: Wait,
    protect: Protect<'a>,
    reason: ReclaimReason,
    maximum: usize,
    step: usize,
    released: usize,
    evicted: usize,
    recovery: Recovery,
    ahead_stopped: bool,
    failed_captures: BTreeSet<u64>,
}

pub(crate) struct EventLease {
    gpu: &'static Device,
    pub(crate) events: Vec<usize>,
}

impl EventLease {
    pub(crate) fn new(gpu: &'static Device) -> Self {
        Self { gpu, events: Vec::new() }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.events.is_empty()
    }

    pub(crate) fn as_slice(&self) -> &[usize] {
        &self.events
    }
}

impl Drop for EventLease {
    fn drop(&mut self) {
        if !self.events.is_empty() {
            self.gpu.fences().end_wait(&self.events);
        }
    }
}

struct Pass {
    events: EventLease,
    unjoined: bool,
    capture_pins: Vec<crate::Pin>,
}

impl Pass {
    fn new(gpu: &'static Device) -> Self {
        Self {
            events: EventLease::new(gpu),
            unjoined: false,
            capture_pins: Vec::new(),
        }
    }
}

impl Drop for Pass {
    fn drop(&mut self) {
        for pin in self.capture_pins.drain(..) {
            pin.release_unused();
        }
    }
}

impl<'a> Sequence<'a> {
    fn new(device: i32, maximum: usize, wait: Wait, protect: Protect<'a>, reason: ReclaimReason) -> Result<Self> {
        Ok(Self {
            device,
            gpu: crate::gpu(device)?,
            wait,
            protect,
            reason,
            maximum,
            step: 0,
            released: 0,
            evicted: 0,
            recovery: Recovery::default(),
            ahead_stopped: false,
            failed_captures: BTreeSet::new(),
        })
    }

    /// Run steps until one makes progress. False: every step is exhausted.
    fn advance(&mut self, want: usize, physical: bool) -> Result<bool> {
        // A fill ahead of demand is a guess: it stops before anything real gives way.
        if self.wait != Wait::No && !std::mem::replace(&mut self.ahead_stopped, true)
            && crate::source::stop_and_wait(self.gpu)
        {
            return Ok(true);
        }
        while let Some(step) = ORDER.get(self.step).copied() {
            let (index, started, waited) = (self.step, Instant::now(), GPU_WAIT.get());
            let done = self.run(step, want, physical);
            self.gpu.driver().note_reclaim(index, started.elapsed(), GPU_WAIT.get().saturating_sub(waited));
            if done? {
                return Ok(true);
            }
            self.step += 1;
            if step == Step::Weights && self.protect.keep_phase {
                self.protect.keep_phase = false;
                self.step = 0;
            }
        }
        Ok(false)
    }

    fn working(&mut self, want: usize) -> Result<()> {
        if !self.protect.keep_working {
            let maximum = self.maximum.saturating_sub(self.released);
            self.released += if self.protect.keep_phase {
                working::release_beyond_phase(self.device, want, maximum, self.protect.pool)?
            } else {
                working::release_completed(self.device, want, maximum, self.protect.pool)?
            };
        }
        Ok(())
    }

    fn run(&mut self, step: Step, want: usize, physical: bool) -> Result<bool> {
        let waiting = self.wait != Wait::No;
        let released = self.released;
        match step {
            Step::CompletedWorking => {
                self.working(want)?;
                Ok(self.released > released)
            }
            Step::Contentless => self.weights(want, CONTENTLESS..=CONTENTLESS, waiting, waiting),
            Step::IdlePools => {
                self.released += working::release_idle_pools(self.device, want,
                    self.maximum.saturating_sub(self.released), self.protect.pool)?;
                Ok(self.released > released)
            }
            Step::Weights => self.weights(want, PREFETCHED..=PHASE_NEXT, waiting, waiting),
            Step::PendingWorking if waiting => {
                if self.protect.keep_phase && working::phase_known(self.device)? {
                    return Ok(false);
                }
                if !working::wait_pending(self.device, want, self.protect.pool)? {
                    return Ok(false);
                }
                // The retry uses what completed in place; if it can't, the order starts over.
                if std::mem::take(&mut self.protect.reuse_working) {
                    self.step = 0;
                    return Ok(true);
                }
                self.working(want)?;
                Ok(true)
            }
            // Processes in no request hold what nothing is about to use: theirs before our weights.
            Step::IdlePeers if waiting && physical => Ok(idle_peers_gave(self.device, want)),
            Step::Join if waiting => {
                let classes = CONTENTLESS..=PHASE_NEXT;
                let blocks = working::unjoined(self.device)?;
                if self.weights(want, classes.clone(), false, !blocks)? {
                    return Ok(true);
                }
                if !blocks {
                    return Ok(false);
                }
                let hold = crate::enter_producer(self.device)?;
                wait_outside(self.gpu, &[], true)?;
                drop(hold);
                self.working(want)?;
                self.weight_pass(want, &classes, false)?;
                Ok(true)
            }
            Step::OwnerCaches if self.wait == Wait::Yes => self.recovery.owner_caches(self.device, want),
            Step::Peers if self.wait == Wait::Yes => self.recovery.peers(self.device, want, physical),
            // Only `Yes` has asked the owner caches these rank above.
            Step::HighWeights if self.wait == Wait::Yes && self.gpu.any_high.load(Ordering::Acquire) => {
                self.weights(want, HIGH..=HIGH, true, true)
            }
            _ => Ok(false),
        }
    }

    /// Evict completed idle regions of these classes in rank order. One still in use on the GPU is
    /// passed over: waiting for the block just launched starts the copy only once the GPU has run
    /// dry (Flux-2 on a 4090: 0.4 s a step). Short of completed ones in its class, `wait` waits
    /// outside every lock for those passed over that finish first, before a costlier class goes.
    /// `join` also covers unknown consumers.
    fn weights(&mut self, want: usize, classes: RangeInclusive<u8>, wait: bool, join: bool) -> Result<bool> {
        let released = self.released;
        let mut first = self.weight_pass(want, &classes, wait)?;
        if self.released > released {
            return Ok(true);
        }
        let joining = join && first.unjoined;
        let has_captures = wait && !first.capture_pins.is_empty();
        if (!wait || first.events.events.is_empty()) && !joining && !has_captures {
            return Ok(false);
        }
        let hold = crate::enter_producer(self.device)?;
        if (wait && !first.events.events.is_empty()) || joining {
            let events = if wait { first.events.events.as_slice() } else { &[] };
            wait_outside(self.gpu, events, joining)?;
        }
        if has_captures {
            for pin in first.capture_pins.drain(..) {
                let id = pin.region_id();
                if pin.run_evict_capture().is_err() {
                    self.failed_captures.insert(id);
                }
            }
        }
        // Release wait leases before re-polling so completed events can return to the idle pool.
        drop(first);
        drop(hold);
        let mut second = self.weight_pass(want, &classes, wait)?;
        if self.released == released && wait && !second.capture_pins.is_empty() {
            let hold = crate::enter_producer(self.device)?;
            for pin in second.capture_pins.drain(..) {
                let id = pin.region_id();
                if pin.run_evict_capture().is_err() {
                    self.failed_captures.insert(id);
                }
            }
            drop(second);
            drop(hold);
            self.weight_pass(want, &classes, false)?;
        }
        Ok(self.released > released)
    }

    fn weight_pass(
        &mut self,
        want: usize,
        classes: &RangeInclusive<u8>,
        collect_captures: bool,
    ) -> Result<Pass> {
        // Plan data precedes the gate: a Plan's last drop reaches Regions, which need it.
        let order = plan::order(self.device)?;
        let gate = crate::gate(self.device)?;
        gate.not_capturing()?;
        // Declared strictly BEFORE `state` so any upgraded `Arc<Region>` drops AFTER `state`
        // releases its mutex (preventing `Region::drop` re-entrancy under the lock).
        let mut drop_outside: Vec<std::sync::Arc<crate::Region>> = Vec::new();
        let mut state = self.gpu.lock()?;
        self.gpu.poll_fences(&mut state)?;
        let start = self.released;
        // Release any stranded packed spare handles not needed by this fill target.
        let keep_spares = self.protect.into
            .and_then(|to| state.entries.get(&to))
            .filter(|to| to.handle.is_none())
            .and_then(|to| to.packed.map(|at| state.packs.missing(at, to.bytes) / self.gpu.granularity()))
            .unwrap_or(0);
        if state.packs.spare_len() > keep_spares {
            let granularity = self.gpu.granularity();
            let budget = self.maximum.saturating_sub(self.released) / granularity;
            let target = keep_spares.max(state.packs.spare_len().saturating_sub(budget));
            if target < state.packs.spare_len() {
                let _context = self.gpu.driver().enter()?;
                let freed = state.packs.release_spare_to(self.gpu, target)
                    .map_err(|error| crate::poison(&mut state, error))?;
                self.released += freed;
            }
        }
        if self.released - start >= want {
            return Ok(Pass::new(self.gpu));
        }
        let prefix = state.prefix(&order);
        let mut candidates: Vec<_> = state.entries.iter()
            .filter(|(id, entry)| {
                entry.idle()
                    && !self.protect.regions.is_some_and(|ids| ids.contains(id))
                    && !self.failed_captures.contains(id)
            })
            .map(|(id, entry)| (state.rank(*id, entry, &order, prefix), *id, entry.bytes))
            .filter(|(rank, ..)| classes.contains(&rank.0))
            .collect();
        candidates.sort_unstable();
        let mut pass = Pass::new(self.gpu);
        let mut pending: Vec<(u64, u8, u64, usize)> = Vec::new();
        let mut deferred_class: Option<u8> = None;
        let mut capture_bytes = 0usize;
        for ((class, _), id, bytes) in candidates {
            if self.released - start >= want {
                break;
            }
            // A costlier class goes only once this one's uses or captures have finished.
            if deferred_class.is_some_and(|other| other != class) {
                break;
            }
            match self.gpu.completion(&state, id) {
                Completion::Done => {
                    if state.entries[&id].needs_evict_capture_ready() {
                        deferred_class.get_or_insert(class);
                        if collect_captures
                            && bytes <= self.maximum.saturating_sub(self.released)
                            && (self.released - start).saturating_add(capture_bytes) < want
                            && let Some(pin) = self.gpu.pin_for_evict_capture(
                                &mut state,
                                id,
                                &mut drop_outside,
                            )?
                        {
                            pass.capture_pins.push(pin);
                            capture_bytes = capture_bytes.saturating_add(bytes);
                        }
                    } else if bytes <= self.maximum.saturating_sub(self.released) {
                        let _context = self.gpu.driver().enter()?;
                        self.gpu.evict(&mut state, id, self.reason, &mut self.released, self.protect.into)?;
                        self.evicted += 1;
                    }
                }
                Completion::Pending => {
                    deferred_class.get_or_insert(class);
                    pending.push((state.entries[&id].last_use, class, id, bytes));
                }
                Completion::Unjoined => pass.unjoined = true,
            }
        }
        // Uses run in order on the GPU: the oldest finishes first.
        pending.sort_unstable();
        let mut short = want.saturating_sub((self.released - start).saturating_add(capture_bytes));
        for (_, _, id, bytes) in pending {
            if short == 0 {
                break;
            }
            self.gpu.fences().begin_wait(&state.entries[&id].uses.waits(), &mut pass.events.events);
            short = short.saturating_sub(bytes);
        }
        Ok(pass)
    }
}

/// Of `came` bytes outside this process since its quietest sample, what other programs took
/// (`cooperative::others_came`), never this process's own; where no ledger or NVML can say, all of
/// it, as before.
fn theirs(device: i32, came: usize) -> usize {
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    return came.min(crate::cooperative::others_came(device));
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    { let _ = device; came }
}

fn idle_peers_gave(device: i32, bytes: usize) -> bool {
    #[cfg(target_os = "linux")]
    return crate::cooperative::reclaim_external(device, bytes as u64) > 0
        || (crate::cooperative::peers_idle(device) && crate::cooperative::ask_idle_peers(device, bytes));
    #[cfg(target_os = "windows")]
    return crate::cooperative::reclaim_external(device, bytes as u64) > 0;
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    { let _ = (device, bytes); false }
}

/// Call `try_map` until it succeeds, running the reclaim order between attempts. `need` is what
/// it will ask of the driver; a split refusal states its own deficit instead.
pub(crate) fn acquire<T>(
    device: i32,
    need: usize,
    wait: Wait,
    protect: Protect<'_>,
    mut try_map: impl FnMut() -> AllocationResult<T>,
) -> Result<T> {
    let mut sequence = Sequence::new(device, usize::MAX, wait, protect, ReclaimReason::Allocator)?;
    struct SpareGuard {
        gpu: &'static Device,
        armed: bool,
    }
    impl Drop for SpareGuard {
        fn drop(&mut self) {
            if self.armed {
                self.gpu.drain_spare();
            }
        }
    }
    let mut spare_guard = SpareGuard { gpu: sequence.gpu, armed: false };
    let mut floor = 2usize << 20;
    let mut waiting: Option<Instant> = None;
    loop {
        let failure = match try_map() {
            Ok(value) => return Ok(value),
            Err(AllocationFailure::RoomShort(_)) => {
                // The pages fit, not beside the driver's room: it is kept from what is idle and
                // finished, with no wait on our own work and no owner; short of that, the demand takes it.
                if protect.into.is_some() {
                    spare_guard.armed = true;
                }
                if keep_room(device, protect, wait != Wait::No)? {
                    continue;
                }
                // Taken, the room may be the driver's already (a context's growth, a library's
                // workspace): a refusal then goes through the order below, waits and owners
                // included, before the demand fails. var-021: RelayVSR's first keyframe on a 24 GB
                // card wrote its K/V while the frame's own work still ran; nothing was finished, so
                // the room was taken, the driver refused 113 MB, and the run failed beside 14 GiB of
                // idle weights and spillable K/V.
                match crate::taking_room(&mut try_map) {
                    Ok(value) => return Ok(value),
                    Err(failure) if failure.is_oom() => failure,
                    Err(failure) => return Err(failure.into()),
                }
            }
            Err(failure) if failure.is_oom() => failure,
            Err(failure) => return Err(failure.into()),
        };
        let want = shortfall(need, &failure, sequence.gpu)?.max(floor);
        sequence.released = 0;
        let physical = !sequence.gpu.capped() || failure.physical_bytes().is_some()
            || sequence.gpu.peers_can_lift(want);
        if protect.into.is_some() {
            spare_guard.armed = true;
        }
        if !sequence.advance(want, physical)? {
            // Nothing of ours is left to give. What came onto the card outside this process since
            // its quietest sample (a game's, a peer's) may go again: wait for it, and once the card
            // has `want` more free, every lever again from the first.
            // Only a physical refusal: under a cap the card's free bytes are no room of ours, and on
            // kesshouban H3's 207 MB GEMM output waited 300 s beside 19.6 GB free (run 43277).
            if protect.outside && wait == Wait::Yes && physical && sequence.gpu.in_request() {
                let start = free_now(sequence.gpu)?;
                // Of it, only what other programs took may come back: never wait on this process's own.
                let came = theirs(device, sequence.gpu.outside.load(Ordering::Acquire)
                    .saturating_sub(sequence.gpu.outside_floor.load(Ordering::Acquire)));
                if came >= want {
                    if waiting.is_none() {
                        eprintln!(
                            "varena: GPU {device}: {need} bytes waiting on liveness evidence for the {came} bytes \
                             held outside this process: {start} bytes free",
                        );
                    }
                    let began = *waiting.get_or_insert_with(Instant::now);
                    if outside_gave(sequence.gpu, want, start)? {
                        sequence = Sequence::new(device, usize::MAX, wait, protect, ReclaimReason::Allocator)?;
                        continue;
                    }
                    eprintln!(
                        "varena: GPU {device}: {need} bytes found no room after every lever and {} s waiting \
                         for the {came} bytes held outside this process: {start} bytes free",
                        began.elapsed().as_secs(),
                    );
                }
            }
            return Err(failure.into());
        }
        // Gave what the arithmetic said and still short: the driver's free reading is only
        // approximate. A wait that released nothing asks for no more: that overshoot evicted GBs.
        if sequence.released >= want {
            floor = want.saturating_mul(2);
        }
    }
}

fn shortfall(need: usize, failure: &AllocationFailure, gpu: &Device) -> Result<usize> {
    if let AllocationFailure::Other(Error::Exhausted { requested_bytes, available_bytes }) = failure {
        return Ok(requested_bytes.saturating_sub(*available_bytes));
    }
    let over = gpu.over(need);
    if over != 0 {
        return Ok(over);
    }
    let gate = crate::gate(gpu.ordinal)?;
    gate.not_capturing()?;
    let _context = gpu.driver().enter()?;
    Ok(need.saturating_sub(gpu.driver().memory_info()?.0))
}

/// No allocation to retry: give up `want` bytes in the same order. Returns regions evicted.
/// `completed` keeps every real release, even if a later step fails.
pub(crate) fn release(
    device: i32,
    want: usize,
    maximum: usize,
    wait: Wait,
    protect: Protect<'_>,
    reason: ReclaimReason,
    completed: &mut usize,
) -> Result<usize> {
    if working::existing(device)?.is_none() {
        return Ok(0); // Never opened: no bytes here to give up.
    }
    let mut sequence = Sequence::new(device, maximum, wait, protect, reason)?;
    let result = (|| {
        while sequence.released < want && sequence.step < ORDER.len() {
            let left = want - sequence.released;
            if !sequence.run(ORDER[sequence.step], left, false)? {
                sequence.step += 1;
            }
        }
        Ok(())
    })();
    *completed += sequence.released;
    result.map(|()| sequence.evicted)
}

/// The driver's room for pages that fit but not beside it, kept from what is idle and finished: the
/// one order with no wait on this process's GPU work and no owner. A demand (`ask`) asks idle peers before our weights go: they hold
/// what nothing is about to use, and ours are read again. Without the ask an idle H3 executor kept
/// 27 GB on a 5090 while SDXL beside it evicted and refilled 66 GB of its own weights a call (var-020).
/// Whether anything came free.
fn keep_room(device: i32, protect: Protect<'_>, ask: bool) -> Result<bool> {
    if working::existing(device)?.is_none() {
        return Ok(false);
    }
    let want = crate::gpu(device)?.driver_room();
    keep(device, protect, ask, want)
}

/// The card's free bytes made `want` for what the driver allocates on its own, by `keep_room`'s order:
/// as a request begins with its room (`cooperative::request_boundary`) or a plan reveals a larger
/// learned first-run growth (`cooperative::plan_seen`). Whether anything came free.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) fn free_for_driver(device: i32, want: usize) -> Result<bool> {
    if want == 0 || working::existing(device)?.is_none() {
        return Ok(false);
    }
    let short = want.saturating_sub(free_now(crate::gpu(device)?)?);
    if short == 0 {
        return Ok(false);
    }
    keep(device, Protect::default(), false, short)
}

/// Evicts up to `want` additional bytes for a library or driver allocation that was just refused
/// (`make_driver_room`): unlike `free_for_driver`, never subtracts `free_now`, because the refused
/// allocation already needed more than whatever was free on the card. Whether anything came free.
pub(crate) fn evict_for_driver(device: i32, want: usize) -> Result<bool> {
    if want == 0 || working::existing(device)?.is_none() {
        return Ok(false);
    }
    keep(device, Protect::default(), false, want)
}

/// Reclaim all idle, unpinned VMM memory on `device` (completed working slabs, retired /
/// contentless regions, idle pools, idle weights, and idle unpinned high-priority weights),
/// returning physical bytes released. When `wait_retired` is `true`, stops lookahead prefetch
/// and waits (outside all locks) on pending GPU fences for idle/retired regions and pending
/// working blocks before unmapping them.
pub(crate) fn reclaim_idle(device: i32, wait_retired: bool) -> Result<usize> {
    if working::existing(device)?.is_none() {
        return Ok(0);
    }
    let gpu = crate::gpu(device)?;
    if wait_retired {
        crate::source::stop_and_wait(gpu);
    }
    let wait = if wait_retired { Wait::Local } else { Wait::No };
    let mut completed = 0usize;
    release(
        device,
        usize::MAX,
        usize::MAX,
        wait,
        Protect::default(),
        ReclaimReason::Room,
        &mut completed,
    )?;
    if gpu.any_high.load(Ordering::Acquire) {
        let mut high = Sequence::new(device, usize::MAX, wait, Protect::default(), ReclaimReason::Room)?;
        let res: Result<()> = (|| {
            while high.weights(usize::MAX, HIGH..=HIGH, wait_retired, wait_retired)? {}
            Ok(())
        })();
        completed += high.released;
        res?;
    }
    Ok(completed)
}

/// Trim ONLY completed/idle working slabs, retired/contentless regions, and idle graph pools on
/// `device` — NEVER evicting resident model weights (`Step::Weights` / `Step::HighWeights`).
pub(crate) fn trim_working(device: i32) -> Result<usize> {
    if working::existing(device)?.is_none() {
        return Ok(0);
    }
    let mut seq = Sequence::new(
        device,
        usize::MAX,
        Wait::No,
        Protect::default(),
        ReclaimReason::Room,
    )?;
    let _ = seq.run(Step::CompletedWorking, usize::MAX, false)?;
    let _ = seq.run(Step::Contentless, usize::MAX, false)?;
    let _ = seq.run(Step::IdlePools, usize::MAX, false)?;
    Ok(seq.released)
}

/// Execute an external CUDA allocation closure (`cuMemAlloc_v2`, `cuMemCreate`, etc.) through
/// `varena`'s incremental demand-reclaim sequence:
/// 1. Fast path: try `try_alloc()` directly with zero reclaim overhead.
/// 2. Non-evicting trim: invoke `on_reclaim(false)` (e.g. graph mempool trim) and `trim_working`,
///    then retry `try_alloc()` without evicting any resident model weights.
/// 3. Full 10-step demand reclaim: invoke `on_reclaim(true)` (e.g. cuDNN scratch release) and run
///    `reclaim::acquire` (`CompletedWorking -> Contentless -> IdlePools -> PendingWorking ->
///    IdlePeers -> Weights -> Join -> OwnerCaches -> Peers -> HighWeights`), retrying `try_alloc`
///    after each step so only the minimum idle bytes needed are evicted.
pub(crate) fn acquire_external<T>(
    device: i32,
    bytes: usize,
    mut on_reclaim: impl FnMut(bool),
    mut try_alloc: impl FnMut() -> Result<T>,
) -> Result<T> {
    // 1. Fast path: zero reclaim when VRAM already fits.
    match try_alloc() {
        Ok(val) => return Ok(val),
        Err(Error::OutOfMemory { .. }) => {}
        Err(err) => return Err(err),
    }

    // 2. Non-evicting trim (graph mempool + completed working slabs / idle pools only).
    on_reclaim(false);
    let has_varena = working::existing(device).ok().flatten().is_some();
    if has_varena {
        let _ = trim_working(device);
    }
    match try_alloc() {
        Ok(val) => return Ok(val),
        Err(Error::OutOfMemory { .. }) => {}
        Err(err) => return Err(err),
    }

    // 3. Release external scratch (e.g. cuDNN scratch) before escalating to weight eviction.
    on_reclaim(true);
    if !has_varena {
        match try_alloc() {
            Ok(val) => return Ok(val),
            Err(Error::OutOfMemory { .. }) => {}
            Err(err) => return Err(err),
        }
        // Non-VMM engine fallback: still ask idle peer processes / external VRAM donors
        // (e.g. warm `cozy-llama` sidecar) to release headroom before propagating OOM.
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        {
            let target = (bytes as u64).max(512 * 1024 * 1024);
            if crate::cooperative::ensure_free_from_idle_peers(device, target) {
                return try_alloc();
            }
        }
        return Err(Error::OutOfMemory {
            requested_bytes: bytes,
        });
    }

    match acquire(
        device,
        bytes,
        Wait::Yes,
        Protect {
            outside: true,
            ..Default::default()
        },
        || match try_alloc() {
            Ok(val) => Ok(val),
            Err(Error::OutOfMemory { requested_bytes }) => {
                Err(AllocationFailure::DriverOutOfMemory(requested_bytes))
            }
            Err(err) => Err(AllocationFailure::Other(err)),
        },
    ) {
        Ok(val) => Ok(val),
        Err(Error::CaptureActive) => Err(Error::OutOfMemory {
            requested_bytes: bytes,
        }),
        Err(err) => Err(err),
    }
}

/// Reclaim ONLY the specified idle, unpinned VMM `region_ids` on `device` (including both
/// normal-priority and `high`-priority regions owned by the demoted model), returning exact
/// physical bytes released while leaving every other model's resident VMM pages untouched.
///
/// When `wait_retired` is `true`, stops any in-flight lookahead prefetch targeting one of
/// `region_ids` and waits (outside all locks) on pending GPU fences for those target regions
/// before unmapping them.
pub(crate) fn reclaim_regions(device: i32, region_ids: &[u64], wait_retired: bool) -> Result<usize> {
    if working::existing(device)?.is_none() || region_ids.is_empty() {
        return Ok(0);
    }
    let targets: BTreeSet<u64> = region_ids.iter().copied().collect();
    let gpu = crate::gpu(device)?;
    if wait_retired {
        crate::source::stop_and_wait_for_ids(gpu, &targets);
    }

    let mut total_released = 0usize;
    let mut failed_captures: BTreeSet<u64> = BTreeSet::new();
    let evict_pass = |total_released: &mut usize, collect_captures: bool, skip_captures: &BTreeSet<u64>| -> Result<Pass> {
        let gate = crate::gate(device)?;
        gate.not_capturing()?;
        // Declared strictly BEFORE `state` so upgraded `Arc<Region>`s drop AFTER `state` unlocks.
        let mut drop_outside: Vec<std::sync::Arc<crate::Region>> = Vec::new();
        let mut state = gpu.lock()?;
        gpu.poll_fences(&mut state)?;
        let mut evictable = BTreeSet::new();
        let mut capture_ids = Vec::new();
        let mut capture_pending = Vec::new();
        let mut capture_unjoined = false;
        for &id in &targets {
            let Some(entry) = state.entries.get(&id) else {
                continue;
            };
            if entry.idle() && entry.needs_evict_capture_ready() {
                if skip_captures.contains(&id) {
                    continue;
                }
                match gpu.completion(&state, id) {
                    Completion::Done => capture_ids.push(id),
                    Completion::Pending => capture_pending.push(id),
                    Completion::Unjoined => capture_unjoined = true,
                }
            } else {
                evictable.insert(id);
            }
        }
        let (released, mut pending_ids, mut has_unjoined) =
            gpu.reclaim_target_regions_with(&mut state, &evictable, |gpu, state, id, count| {
                let _context = gpu.driver().enter()?;
                gpu.evict(state, id, ReclaimReason::Room, count, None)
            })?;
        pending_ids.extend(capture_pending);
        has_unjoined |= capture_unjoined;
        *total_released += released;
        if state.packs.spare_len() > 0 {
            let _context = gpu.driver().enter()?;
            let freed = state
                .packs
                .release_spare_to(gpu, 0)
                .map_err(|error| crate::poison(&mut state, error))?;
            *total_released += freed;
        }
        let mut pass = Pass::new(gpu);
        pass.unjoined = has_unjoined;
        for id in pending_ids {
            if let Some(entry) = state.entries.get(&id) {
                gpu.fences().begin_wait(&entry.uses.waits(), &mut pass.events.events);
            }
        }
        if collect_captures {
            for id in capture_ids {
                if let Some(pin) = gpu.pin_for_evict_capture(&mut state, id, &mut drop_outside)? {
                    pass.capture_pins.push(pin);
                }
            }
        }
        Ok(pass)
    };

    let mut first = evict_pass(&mut total_released, wait_retired, &failed_captures)?;
    if wait_retired && (!first.events.is_empty() || first.unjoined || !first.capture_pins.is_empty()) {
        let hold = crate::enter_producer(device)?;
        if !first.events.is_empty() || first.unjoined {
            wait_outside(gpu, first.events.as_slice(), first.unjoined)?;
        }
        for pin in first.capture_pins.drain(..) {
            let id = pin.region_id();
            if pin.run_evict_capture().is_err() {
                failed_captures.insert(id);
            }
        }
        drop(first);
        drop(hold);
        let mut second = evict_pass(&mut total_released, wait_retired, &failed_captures)?;
        if !second.capture_pins.is_empty() {
            let hold = crate::enter_producer(device)?;
            for pin in second.capture_pins.drain(..) {
                let id = pin.region_id();
                if pin.run_evict_capture().is_err() {
                    failed_captures.insert(id);
                }
            }
            drop(second);
            drop(hold);
            let _ = evict_pass(&mut total_released, false, &failed_captures)?;
        }
    }
    Ok(total_released)
}

fn keep(device: i32, protect: Protect<'_>, ask: bool, want: usize) -> Result<bool> {
    let mut sequence = Sequence::new(device, usize::MAX, Wait::No, protect, ReclaimReason::Allocator)?;
    while sequence.released < want && sequence.step < ORDER.len() {
        let (step, left) = (ORDER[sequence.step], want - sequence.released);
        if step == Step::IdlePeers {
            if ask && idle_peers_gave(device, left) {
                return Ok(true);
            }
            sequence.step += 1;
        } else if !sequence.run(step, left, false)? {
            sequence.step += 1;
        }
    }
    Ok(sequence.released > 0)
}

/// A peer's ask, once this process's owner caches have answered: completed high regions may go.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) fn release_high(device: i32, want: usize) -> Result<()> {
    let mut sequence = Sequence::new(device, usize::MAX, Wait::No, Protect::default(), ReclaimReason::Allocator)?;
    if sequence.gpu.any_high.load(Ordering::Acquire) {
        sequence.weights(want, HIGH..=HIGH, false, false)?;
    }
    Ok(())
}

/// The prefetch rule: free >= bytes + what this phase's last pass still needs of working
/// memory. Short of that, a read-ahead takes what the region's demand fill would take, in its order:
/// working pages beyond the phase's need, then the weights demand would evict (`ahead`). The eviction
/// comes either way; ahead, the fill overlaps the work before it instead of waiting on it (var-033:
/// a loop's kept prefix had crowded out Klein's read-ahead on an 8 GB card, 9.5% slower). With
/// nothing measured yet, a first pass, it reads ahead only into room already free, and so does
/// `free_only`: a fill past the one a use asked for. False declines with no IO and no waiting.
pub(crate) fn prefetch_room(device: i32, bytes: usize, group: &BTreeSet<u64>, free_only: bool) -> Result<bool> {
    let Some((gap, reusable, excess, known)) = working::prefetch_gap(device)? else {
        return Ok(false);
    };
    // Mapped free pages serve the phase's working demand first.
    let needed = bytes + gap.saturating_sub(reusable);
    let gpu = crate::gpu(device)?;
    let room = {
        let gate = crate::gate(device)?;
        if gate.not_capturing().is_err() {
            return Ok(false);
        }
        let _context = gpu.driver().enter()?;
        gpu.spare(gpu.driver().memory_info()?.0).min(gpu.headroom())
    };
    if needed <= room {
        return Ok(true);
    }
    let short = needed - room;
    if !known || free_only {
        return Ok(false);
    }
    let into = group.first().copied();
    let weights = short.saturating_sub(excess);
    if weights > 0 && ahead(device, group, weights, into, false)? < weights {
        return Ok(false);
    }
    let trimmed = working::release_beyond_phase(device, short.min(excess), usize::MAX, None)?;
    let left = short.saturating_sub(trimmed);
    Ok(left == 0 || ahead(device, group, left, into, true)? >= left)
}

/// Of the weights the demand fill of `group` would evict, in its order (the weight classes by rank),
/// those finished and not used before it: in the active phase, only what lies between the last use
/// and the group's own plan position, a loop going round, comes first. A group the active phase
/// doesn't name keeps the classes a guess may take. No wait: one still in use is passed over, as
/// demand passes it within a class. The bytes found, up to `want`; `evict` takes them once they
/// reach it.
fn ahead(device: i32, group: &BTreeSet<u64>, want: usize, into: Option<u64>, evict: bool) -> Result<usize> {
    let order = plan::order(device)?;
    let gpu = crate::gpu(device)?;
    let gate = crate::gate(device)?;
    if gate.not_capturing().is_err() {
        return Ok(0);
    }
    let mut state = gpu.lock()?;
    gpu.poll_fences(&mut state)?;
    let at = group.iter().filter_map(|id| match order.next_use(*id) {
        Some((0, position)) => Some(position),
        _ => None,
    }).min();
    let cursor = state.last_used.and_then(|id| match order.next_use(id) {
        Some((0, position)) => Some(position),
        _ => None,
    });
    // Used before the group: after the last use and before the group's position, round the loop.
    let sooner = |position: u64| match (at, cursor) {
        (Some(at), Some(cursor)) if cursor < at => cursor < position && position < at,
        (Some(at), Some(cursor)) => position > cursor || position < at,
        (Some(at), None) => position < at,
        (None, _) => false,
    };
    let prefix = state.prefix(&order);
    let classes = if at.is_some() { CONTENTLESS..=PHASE_NEXT } else { UNPLANNED..=PHASE_FRESH };
    let mut candidates: Vec<_> = state.entries.iter()
        .filter(|(id, entry)| entry.idle() && !group.contains(id))
        .map(|(id, entry)| (state.rank(*id, entry, &order, prefix), *id, entry.bytes))
        .filter(|(rank, ..)| rank.0 == CONTENTLESS || classes.contains(&rank.0))
        .collect();
    candidates.sort_unstable();
    let (mut victims, mut found, mut busy) = (Vec::new(), 0usize, None);
    for ((class, _), id, bytes) in candidates {
        // A class with a victim still in use is as far as demand would go: it waits there before a
        // dearer class (`weight_pass`), so a read-ahead, which never waits, stops there too.
        if found >= want || busy.is_some_and(|busy| class > busy) {
            break;
        }
        let later = class == CONTENTLESS || !matches!(order.next_use(id), Some((0, position)) if sooner(position));
        if !later {
            continue;
        }
        if gpu.completion(&state, id) == Completion::Done
            && !state.entries[&id].needs_evict_capture_ready()
        {
            victims.push(id);
            found += bytes;
        } else {
            busy.get_or_insert(class);
        }
    }
    if evict && found >= want {
        let _context = gpu.driver().enter()?;
        let mut released = 0;
        for id in victims {
            gpu.evict(&mut state, id, ReclaimReason::Allocator, &mut released, into)?;
        }
    }
    Ok(found.min(want))
}

/// Wait for this region's own abandoned users, outside every lock.
pub(crate) fn settle(region: &crate::Region) -> Result<()> {
    let gpu = region.gpu;
    let (lease, joining, hold) = {
        let gate = crate::gate(gpu.ordinal)?;
        gate.not_capturing()?;
        let mut state = gpu.lock()?;
        gpu.poll_fences(&mut state)?;
        let mut lease = EventLease::new(gpu);
        gpu.fences().begin_wait(&region.uses.waits(), &mut lease.events);
        let joining = !gpu.joined(region.uses.unjoined.load(Ordering::Acquire));
        (lease, joining, gate.hold()?)
    };
    wait_outside(gpu, &lease.events, joining)?;
    drop(lease);
    drop(hold);
    Ok(())
}

/// A context join outside every lock, covering every release marked before it starts.
pub(crate) fn join(gpu: &Device) -> Result<()> {
    let hold = crate::enter_producer(gpu.ordinal)?;
    wait_outside(gpu, &[], true)?;
    drop(hold);
    Ok(())
}

thread_local! {
    /// This thread's time in `wait_outside`, which a reclaim step leaves out of its own.
    static GPU_WAIT: std::cell::Cell<Duration> = const { std::cell::Cell::new(Duration::ZERO) };
}

pub(crate) fn wait_outside(gpu: &Device, events: &[usize], join: bool) -> Result<()> {
    let started = Instant::now();
    let result = (|| {
        let driver = gpu.driver();
        let _context = driver.enter()?;
        for event in events {
            driver.wait_event(*event)?;
        }
        if join {
            let started = gpu.joins_started.fetch_add(1, Ordering::AcqRel) + 1;
            driver.synchronize()?;
            gpu.joins_finished.fetch_max(started, Ordering::AcqRel);
        }
        Ok(())
    })();
    let waited = started.elapsed();
    GPU_WAIT.set(GPU_WAIT.get() + waited);
    gpu.driver().note_gpu_wait(waited);
    // A failed wait is a device fault: nothing here can prove completion any more.
    result.inspect_err(|error: &Error| {
        if let Ok(mut state) = gpu.state.lock() {
            state.poison.get_or_insert_with(|| error.to_string());
        }
    })
}

/// Owner caches and peers: the only steps that wait on other threads or processes.
/// Each step owns an independent `RECOVERY_BUDGET` deadline so a slow owner callback
/// cannot starve peer recovery to 0 ms.
#[derive(Default)]
struct Recovery {
    cache_deadline: Option<Instant>,
    peers_deadline: Option<Instant>,
    cache_request: Option<cache_owner::ShrinkRequest>,
    peers_done: bool,
}

impl Recovery {
    fn cache_limit(&mut self, now: Instant) -> Instant {
        *self.cache_deadline.get_or_insert_with(|| now + RECOVERY_BUDGET)
    }

    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    fn peers_limit(&mut self, now: Instant) -> Instant {
        *self.peers_deadline.get_or_insert_with(|| now + RECOVERY_BUDGET)
    }

    /// Queue owner shrinks and wait for a release, for the shrink to finish, or for the last
    /// resort bound, on a physical card as under a local cap. No wait where owner callbacks
    /// cannot run: this thread is the dispatcher (no request) or holds the host lock.
    fn owner_caches(&mut self, device: i32, bytes: usize) -> Result<bool> {
        let now = Instant::now();
        let limit = self.cache_limit(now);
        if now >= limit || cache_owner::requestable(device)? == 0 {
            return Ok(false);
        }
        let before = crate::released_bytes(device)?;
        self.cache_request = cache_owner::request_shrink(device, cache_owner::RequestKey {
            generation: cache_owner::next_generation()?,
        }, bytes)?;
        let Some(request) = self.cache_request.as_ref() else { return Ok(false) };
        // Owners whose callbacks take the host lock cannot run while this thread holds it; native
        // ones can, so with only those this waits.
        if HOST_LOCK.get().is_some_and(|holds| holds()) && cache_owner::hosted(device)? != 0 {
            return Ok(crate::released_bytes(device)? > before);
        }
        working::invalidate_current_phase(device, "cache_recovery")?;
        request.wait_release(before, limit)
    }

    /// Only a physical refusal asks other processes: their memory cannot lift a local cap. A
    /// final answer still earns one last try of the real allocation; any progress starts anew.
    fn peers(&mut self, device: i32, bytes: usize, physical: bool) -> Result<bool> {
        if !physical || self.peers_done {
            return Ok(false);
        }
        #[cfg(target_os = "linux")]
        {
            let limit = self.peers_limit(Instant::now());
            if crate::cooperative::recover(device, bytes, limit) == crate::ledger::Recovery::Retry {
                self.peers_deadline = None;
            } else {
                self.peers_done = true;
            }
            Ok(true)
        }
        #[cfg(target_os = "windows")]
        {
            self.peers_done = true;
            Ok(crate::cooperative::reclaim_external(device, bytes as u64) > 0)
        }
        #[cfg(not(any(target_os = "linux", target_os = "windows")))]
        {
            let _ = (device, bytes);
            Ok(false)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recovery_peers_deadline_is_independent_of_expired_cache_deadline() {
        let mut recovery = Recovery::default();
        let t0 = Instant::now();
        let cache_limit = recovery.cache_limit(t0);
        assert_eq!(cache_limit, t0 + RECOVERY_BUDGET);

        // Simulate Step::OwnerCaches exhausting its full RECOVERY_BUDGET (e.g. a slow GIL callback).
        let after_cache_timeout = cache_limit + Duration::from_millis(50);
        assert!(after_cache_timeout >= recovery.cache_limit(after_cache_timeout));

        // Entering Step::Peers must receive a fresh RECOVERY_BUDGET, never the expired cache deadline.
        let peers_limit = recovery.peers_limit(after_cache_timeout);
        assert_eq!(peers_limit, after_cache_timeout + RECOVERY_BUDGET);
        assert!(peers_limit > after_cache_timeout);
    }

    #[test]
    fn recovery_cache_deadline_persists_across_retries() {
        let mut recovery = Recovery::default();
        let t0 = Instant::now();
        let first = recovery.cache_limit(t0);
        let second = recovery.cache_limit(t0 + Duration::from_millis(250));
        assert_eq!(first, second);
    }

    fn live_working_report() -> platform::liveness::Report {
        platform::liveness::Report {
            state: platform::liveness::State::Working,
            since_ms: 0,
            waits_on: None,
            evidence: None,
            detail: None,
            busy_without_progress: false,
        }
    }

    fn hung_report() -> platform::liveness::Report {
        platform::liveness::Report {
            state: platform::liveness::State::Stalled,
            since_ms: 0,
            waits_on: None,
            evidence: Some(platform::liveness::Evidence::Hung),
            detail: Some("all threads stopped (T)".into()),
            busy_without_progress: false,
        }
    }

    #[test]
    fn outside_wait_keeps_waiting_for_live_running_cozy_holder_with_constant_vram() {
        let mut eval = OutsideWaitEvaluator::new(1 << 30, 4 << 30, 200, 9000);
        let peers = [OutsidePeer {
            pid: 4242,
            started_ns: 100,
            running: true,
            waiting: false,
        }];
        // Steady-state denoise holds constant VRAM (free_bytes never changes for 2000 ticks > 300s).
        for _ in 0..2000 {
            let decision = eval.step(1 << 30, &peers, |_| live_working_report());
            assert_eq!(decision, OutsideWaitDecision::KeepWaiting);
        }
        // Once the holder finishes and frees memory, RoomAvailable is returned immediately.
        let ready = eval.step(6 << 30, &peers, |_| live_working_report());
        assert_eq!(ready, OutsideWaitDecision::RoomAvailable);
    }

    #[test]
    fn outside_wait_fails_immediately_on_wait_cycle() {
        let mut eval = OutsideWaitEvaluator::new(1 << 30, 4 << 30, 200, 2000);
        let peers = [
            OutsidePeer {
                pid: 1001,
                started_ns: 100,
                running: true,
                waiting: true,
            },
            OutsidePeer {
                pid: 1002,
                started_ns: 150,
                running: true,
                waiting: true,
            },
        ];
        match eval.step(1 << 30, &peers, |_| live_working_report()) {
            OutsideWaitDecision::Stop { evidence, .. } => {
                assert_eq!(evidence, platform::liveness::Evidence::Deadlock);
            }
            other => panic!("expected immediate Deadlock stop on wait cycle, got {other:?}"),
        }
    }

    #[test]
    fn outside_wait_fails_immediately_on_hung_holder_or_non_cozy_static_hold() {
        // Hung Cozy holder -> immediate Stop(Hung)
        let mut eval = OutsideWaitEvaluator::new(1 << 30, 4 << 30, 200, 9000);
        let peers = [OutsidePeer {
            pid: 7777,
            started_ns: 100,
            running: true,
            waiting: false,
        }];
        match eval.step(1 << 30, &peers, |_| hung_report()) {
            OutsideWaitDecision::Stop { evidence, .. } => {
                assert_eq!(evidence, platform::liveness::Evidence::Hung);
            }
            other => panic!("expected immediate Hung stop, got {other:?}"),
        }

        // Non-Cozy static hold (no running Cozy peers, constant free bytes) -> stops immediately on Flat
        let mut non_cozy = OutsideWaitEvaluator::new(1 << 30, 4 << 30, 200, 9000);
        let idle_only = [OutsidePeer {
            pid: 8888,
            started_ns: 100,
            running: false,
            waiting: false,
        }];
        assert_eq!(
            non_cozy.step(1 << 30, &idle_only, |_| live_working_report()),
            OutsideWaitDecision::KeepWaiting
        );
        match non_cozy.step(1 << 30, &idle_only, |_| live_working_report()) {
            OutsideWaitDecision::Stop { evidence, .. } => {
                assert_eq!(evidence, platform::liveness::Evidence::Flat);
            }
            other => panic!("expected immediate Flat stop on static non-Cozy hold, got {other:?}"),
        }
    }
}

