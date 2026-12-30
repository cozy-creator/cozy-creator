//! Engine decides no GPU bytes: varena's core does, and Engine ends an idle executor only when
//! a core's ask went unanswered (`gpu_service`). What is here is GPU status, and host RAM, which
//! no core owns: the pressure watcher and what the running calls hold.
use crate::machine::receipt;
use crate::sealed_vault::RunKey;
use platform::contain::host_memory;
use platform::contain::host_pressure::{self, Growth, HostMode, Nudge};
use platform::signal::{wait_any, Signal};
use platform::process::Exact;
use std::{collections::BTreeMap, fs::{self, OpenOptions}, io::{self, Write}, path::PathBuf,
    sync::{Arc, Condvar, LockResult, Mutex, MutexGuard, PoisonError, atomic::{AtomicBool, Ordering}},
    thread::JoinHandle, time::{Duration, Instant, SystemTime, UNIX_EPOCH}};

const ROTATE_BYTES: u64 = 4 << 20;

/// One physical GPU's readings. Allocation stays in each executor.
pub(crate) struct Gpu {
    pub uuid: String,
    /// What the card has beyond the development `gpu_memory_limit`: never free here.
    absent: u64,
    /// When true (`--gpu-arbiter-socket`), never open direct NVML device handles from the main
    /// engine process; VRAM telemetry arrives from lease-scoped workers via `GpuResidency`.
    arbiter_managed: bool,
}

impl Gpu {
    pub(crate) fn create(
        entry: &str,
        inventory: &[receipt::Gpu],
        limit: Option<u64>,
        arbiter_managed: bool,
    ) -> Option<Self> {
        let row = row(entry, inventory)?;
        let absent = limit.map_or(0, |limit| row.memory_bytes.saturating_sub(limit));
        Some(Self { uuid: row.device_uuid.clone(), absent, arbiter_managed })
    }

    /// A current driver reading, never a reservation or permission to allocate; under a
    /// development `gpu_memory_limit`, a card of that size's. Reads from the non-blocking
    /// background NVML snapshot cache whenever monitored (`cl-1435`).
    pub(crate) fn free(&self) -> Option<u64> {
        self.cached_free().map(|free| self.present(free))
    }

    fn cached_free(&self) -> Option<u64> {
        if self.arbiter_managed {
            return None;
        }
        if platform::gpu::is_monitored(&self.uuid) {
            platform::gpu::cached_reading(&self.uuid).map(|r| r.free)
        } else {
            platform::gpu::Device::open(&self.uuid).and_then(|gpu| gpu.free()).ok()
        }
    }

    /// `free`, read past the 1 s `nvml-sampler` cache where the driver answers.
    pub(crate) fn fresh_free(&self) -> Option<u64> {
        self.driver_free().map(|free| self.present(free))
    }

    /// The whole card's free bytes, whatever the development limit, as a worker reports them (`nvml_free_bytes`).
    pub(crate) fn driver_free(&self) -> Option<u64> {
        if self.arbiter_managed {
            return None;
        }
        platform::gpu::Device::open(&self.uuid).and_then(|gpu| gpu.free()).ok().or_else(|| self.cached_free())
    }

    /// The driver's free bytes, less what the development limit takes away.
    pub(crate) fn present(&self, free: u64) -> u64 {
        free.saturating_sub(self.absent)
    }

    /// Driver-attributed process usage. Missing pid accounting is unknown, not zero.
    /// Reads exclusively from the non-blocking background NVML snapshot cache when monitored so
    /// `/v1/status` can never block in the NVIDIA kernel driver (`cl-1435`).
    pub(crate) fn status(&self, tenants: &Tenants) -> Option<api::machine::GpuMemory> {
        if self.arbiter_managed {
            return None;
        }
        let read = if platform::gpu::is_monitored(&self.uuid) {
            platform::gpu::cached_reading(&self.uuid)?
        } else {
            platform::gpu::Device::open(&self.uuid).and_then(|gpu| gpu.read()).ok()?
        };
        let processes = read.processes?;
        let book = tenants.lock().unwrap_or_else(|e| e.into_inner());
        if !book.is_empty() && !book.keys().any(|pid| processes.contains_key(pid)) {
            return None; // e.g. the driver's host pids differ from this container's
        }
        let processes: Vec<_> = processes.into_iter().filter_map(|(pid, bytes)| {
            let tenant = book.get(&pid)?;
            Some(api::machine::ProcessMemory { pid, executor: format!("{}#{}", tenant.plan, tenant.start), bytes })
        }).collect();
        let allocated_bytes: u64 = processes.iter().map(|p| p.bytes).sum();
        Some(api::machine::GpuMemory {
            capacity_bytes: read.total, free_bytes: read.free,
            foreign_bytes: read.total.saturating_sub(read.free).saturating_sub(allocated_bytes),
            allocated_bytes, processes, ..Default::default()
        })
    }
}

/// Inventory identity, as CUDA_VISIBLE_DEVICES names it.
pub(crate) fn row<'a>(entry: &str, inventory: &'a [receipt::Gpu]) -> Option<&'a receipt::Gpu> {
    inventory.iter().find(|g| g.device_index.to_string() == entry || g.device_uuid == entry)
}

pub(crate) struct Tenant {
    pub plan: String,
    pub start: usize,
    /// Its lane's GPUs from `start`.
    pub width: usize,
    pub exact: Exact,
}

pub(crate) type Tenants = Arc<Registry>;
/// Executors by their pid here.
#[derive(Default)]
pub(crate) struct Registry(Mutex<BTreeMap<u32, Tenant>>);
impl Registry {
    pub(crate) fn lock(&self) -> std::sync::LockResult<std::sync::MutexGuard<'_, BTreeMap<u32, Tenant>>> { self.0.lock() }

    /// What programs that aren't Cozy's hold of GPU `uuid`. None: the driver lists none of Cozy's, as in a container whose pids
    /// aren't the driver's.
    pub(crate) fn others_hold(&self, uuid: &str) -> Option<u64> {
        let processes = platform::gpu::cached_reading(uuid)?.processes?;
        let ours = self.lock().unwrap_or_else(|e| e.into_inner());
        held_by_others(&processes, |pid| ours.contains_key(pid))
    }
}

fn held_by_others(processes: &BTreeMap<u32, u64>, ours: impl Fn(&u32) -> bool) -> Option<u64> {
    processes.keys().any(&ours).then(|| processes.iter().filter(|entry| !ours(entry.0)).map(|(_, bytes)| bytes).sum())
}

/// Engine's calls running until they end, each with the process that the host rule watches. One starting wakes
/// `wait_busy`.
#[derive(Clone, Default)]
pub(crate) struct Running(Arc<(Mutex<BTreeMap<RunKey, Option<u32>>>, Condvar)>);

/// A call that runs until this drops.
pub(crate) struct Call { running: Running, key: RunKey }

impl Drop for Call {
    fn drop(&mut self) {
        self.running.lock().unwrap_or_else(PoisonError::into_inner).remove(&self.key);
    }
}

impl Running {
    pub(crate) fn lock(&self) -> LockResult<MutexGuard<'_, BTreeMap<RunKey, Option<u32>>>> {
        self.0.0.lock()
    }

    /// `pid`: none for a call without a GPU, which the host rule doesn't watch.
    #[must_use]
    pub(crate) fn start(&self, key: RunKey, pid: Option<u32>) -> Call {
        self.lock().unwrap_or_else(PoisonError::into_inner).insert(key.clone(), pid);
        self.0.1.notify_all();
        Call { running: self.clone(), key }
    }

    /// Wakes every waiter on this `Running` table (used to break `wait_busy_or_stopped` on shutdown).
    pub(crate) fn wake_all(&self) {
        let _calls = self.lock().unwrap_or_else(PoisonError::into_inner);
        self.0.1.notify_all();
    }

    /// Returns `true` once a call runs (at once if one does), or `false` if `stop` became `true`.
    pub(crate) fn wait_busy_or_stopped(&self, stop: &AtomicBool) -> bool {
        let calls = self.lock().unwrap_or_else(PoisonError::into_inner);
        let calls = self.0.1.wait_while(calls, |calls| calls.is_empty() && !stop.load(Ordering::Acquire))
            .unwrap_or_else(PoisonError::into_inner);
        !stop.load(Ordering::Acquire) && !calls.is_empty()
    }

    /// Waits up to `duration` or until `stop` becomes `true`; returns `false` if stopped.
    pub(crate) fn wait_interval_or_stopped(&self, duration: Duration, stop: &AtomicBool) -> bool {
        let calls = self.lock().unwrap_or_else(PoisonError::into_inner);
        let (_calls, _) = self.0.1.wait_timeout_while(calls, duration, |_| !stop.load(Ordering::Acquire))
            .unwrap_or_else(PoisonError::into_inner);
        !stop.load(Ordering::Acquire)
    }
}

/// A process running calls: its anonymous bytes now, and how many it runs. File-backed model pages remain in the OS budget.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub(crate) struct HostCall {
    pub pid: u32,
    pub anon: u64,
    pub running: u64,
}

pub(crate) fn host_calls(running: &Running) -> Vec<HostCall> {
    let mut by = BTreeMap::<u32, u64>::new();
    for pid in running.lock().unwrap_or_else(PoisonError::into_inner).values().flatten() {
        *by.entry(*pid).or_default() += 1;
    }
    by.into_iter().map(|(pid, running)| HostCall { pid, anon: host_memory::resident(pid).map_or(0, |now| now.anon), running }).collect()
}

/// `short` runs each time a look found the host short, until the returned guard drops. It never times out.
pub(crate) fn react(host: Arc<Host>, short: impl Fn() + Send + 'static) -> io::Result<Reacting> {
    let stop = Arc::new(Signal::new().map_err(io::Error::other)?);
    let stopped = stop.clone();
    let thread = std::thread::Builder::new().name("memory-events".into()).spawn(move || {
        loop {
            let ready = match wait_any(&[stopped.waitable(), host.short.waitable()]) {
                Ok(ready) => ready,
                Err(error) => return tracing::warn!("memory: events: {error}"),
            };
            if ready.iter().any(|ready| ready.index == 0 || ready.broken) {
                return;
            }
            host.short();
            short();
        }
    })?;
    Ok(Reacting { stop, thread: Mutex::new(Some(thread)) })
}

/// The events thread's life: stopped or dropped, it exits and is joined.
pub(crate) struct Reacting {
    stop: Arc<Signal>,
    thread: Mutex<Option<JoinHandle<()>>>,
}

impl Reacting {
    pub(crate) fn stop(&self) {
        self.stop.set();
        if let Some(handle) = self.thread.lock().unwrap_or_else(PoisonError::into_inner).take() {
            if handle.thread().id() != std::thread::current().id() {
                let _ = handle.join();
            }
        }
    }
    #[cfg(test)]
    pub(crate) fn is_joined(&self) -> bool {
        self.thread.lock().unwrap_or_else(PoisonError::into_inner).is_none()
    }
}

impl Drop for Reacting {
    fn drop(&mut self) {
        self.stop();
    }
}

/// What a look at the host found, in bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize)]
pub(crate) struct Look {
    /// Before the tightest limit on this machine, page cache counted in; -1 when unreadable.
    pub available: i64,
    /// What the running calls must keep free.
    pub need: i64,
    /// Outside this machine, on a shared computer, and what its other programs keep of it; -1 where neither counts.
    pub outside: i64,
    pub reserve: i64,
    /// The computer's RAM, and its swap, all and free, where something ends programs once that is full.
    pub computer: u64,
    pub swap: (u64, u64),
    /// What the model processes hold beside files, and how many calls run on them.
    pub held: u64,
    pub calls: u64,
}

/// From so much on it matters to other programs what the models hold.
const HOLD_MUCH: u64 = 2 << 30;
/// So much has to be missing for an idle model to leave while nothing runs. A mixture fills the RAM up to the reserve: Qwen4 left
/// for 4 MiB, with all saved chats, which were read again for 12 to 40 s.
const WORTH_A_MODEL: i64 = 1 << 30;
/// So much less has to be held for something to have come back: what a run holds goes up and down by itself.
const CAME_BACK: u64 = 64 << 20;
/// The least time between two looks when nothing happens.
const LEAST_BETWEEN: Duration = Duration::from_secs(1);

impl Look {
    /// What is left past both. Negative: the host is short of that much.
    pub(crate) fn room(&self) -> i64 {
        let room = if self.available < 0 { i64::MAX } else { self.available.saturating_sub(self.need) };
        // A person's computer keeps its reserve for its own programs with no call running too: an idle executor's
        // pinned pages are what gives it back. What the calls grow by comes out of it: asked for on top, experts that came back
        // would have to leave again at once.
        if self.outside < 0 { room } else { room.min(self.outside - self.reserve) }
    }

    /// When to look again if nothing happens: before other programs, taking 2 GB a second, could have come to their reserve. This
    /// ends nothing, it reads a number, only while the models hold much or runs wait for RAM (`waits`), and no system says in time
    /// that memory gets short, or ever that there is some again: Linux swapped 2 GB without a sign, and Windows' notification came
    /// with 640 MB left.
    fn next(&self, waits: bool) -> Option<Duration> {
        let time = Duration::from_millis(u64::try_from(self.room()).unwrap_or(0) >> 21);
        (self.outside >= 0 && (self.held >= HOLD_MUCH || waits)).then(|| time.clamp(LEAST_BETWEEN, Duration::from_secs(5)))
    }

    /// Whether so much is missing that an idle model has to leave for it with nothing running. While something runs, any is enough:
    /// what an idle model keeps, that would have to give. The scheduler knows, a run that has just ended still counts in `calls`.
    pub(crate) fn is_worth_a_model(&self) -> bool {
        self.room() <= -WORTH_A_MODEL
    }

    /// Whether other programs have so little left that what runs has to stop if nothing comes back.
    pub(crate) fn has_come_to_the_last(&self) -> bool {
        u64::try_from(self.outside).is_ok_and(|outside| outside < varena::ledger::host::LAST_ROOM)
    }

    /// Whether what runs still has to answer what it was asked at `then`. Else it's asked anew: some came back, other calls run, or
    /// only now does it have to give what makes it slow. With hardly any left nothing puts its end off.
    fn goes_on(&self, then: &Look) -> bool {
        let same = self.held + CAME_BACK > then.held && self.calls == then.calls;
        !self.can_wait() || same && (self.needed() == 0 || then.needed() > 0)
    }

    /// Whether that still leaves the time for a step to end.
    pub(crate) fn can_wait(&self) -> bool {
        u64::try_from(self.outside).is_ok_and(|outside| outside >= varena::ledger::host::LAST_ROOM / 2)
    }

    /// What other programs are short of that they have to have.
    pub(crate) fn needed(&self) -> u64 {
        let reserve = u64::try_from(self.reserve).unwrap_or(0);
        u64::try_from(self.outside).map_or(0, |outside| varena::ledger::host::needed(reserve, self.swap, self.computer).saturating_sub(outside))
    }
}

/// What is known of the shortage under way.
#[derive(Default)]
struct Shortage {
    /// The look that found it last; empty once something was let go, until the next one.
    look: Look,
    /// It was logged as one nobody can relieve: no idle holder goes, and nothing that runs gives any back.
    told: bool,
    /// When what runs was asked for RAM, or there was nothing to ask, and how the look was that led to it.
    asked: Option<(Instant, Look)>,
    /// Runs were stopped, and wait until others have what they need.
    stopped: bool,
    /// They have, and the runs can go on.
    over: bool,
}

/// The host rule (#1851) on the platform's watcher: each pressure event, or a nudge (Engine's
/// own events, where the kernel gives none), is a look. What the calls running on these GPUs
/// must keep free, the most they grew between two looks ([`Growth`]), against the live budget, page cache counted as room.
/// Each look that finds it short, the events thread hears it ([`react`]): the pool lets one idle holder of RAM
/// go, a process without a GPU first, and with none has the running ones give some back. Only a look begun after that counts
/// for the next one. That and each run's end is a look too, and so is some time while the models hold much ([`Look::next`]).
/// The kernel's limit follows what they hold down, never ahead of it: it would end a run that is about to give memory back.
pub(crate) struct Host {
    short: Arc<Signal>,
    shortage: Arc<Mutex<Shortage>>,
    nudge: Nudge,
    stop: Arc<AtomicBool>,
    thread: Mutex<Option<JoinHandle<()>>>,
}

impl Host {
    /// Watches until [`Host::stop`] or drop; None (a memory-log note says why) where the platform
    /// gives no pressure events.
    pub(crate) fn watch(mode: HostMode, running: Running, tenants: Tenants, log: &MemoryLog) -> Option<Arc<Host>> {
        let notes = log.clone();
        let mut keep = Keep::default();
        // The processes the last note named, and how many calls each ran: a note when they change.
        let mut noted: Vec<(u32, u64)> = vec![];
        // The contained machine's limit the last note named.
        let mut limit: Option<u64> = None;
        Self::watch_with(mode, log, move || {
            let calls = host_calls(&running);
            let need = keep.look(&calls);
            let pids: Vec<u32> = tenants.lock().unwrap_or_else(PoisonError::into_inner).keys().copied().collect();
            let held: u64 = pids.into_iter().filter_map(|pid| host_memory::resident(pid).ok()).map(|now| now.anon).sum();
            let outside = if mode == HostMode::Shared { host_memory::available_outside() } else { -1 };
            let mut reserve = varena::ledger::host::reserve(held + u64::try_from(outside).unwrap_or(0));
            // A contained machine's limit follows the computer's other programs first: the
            // budget read below is then the kernel's.
            match platform::contain::follow(|facts| varena::ledger::host::machine(facts, need)) {
                Some(Ok(budget)) => {
                    reserve = budget.reserve;
                    if limit != Some(budget.max) {
                        notes.note(serde_json::json!({"event": "host_limit", "budget": budget}));
                        limit = Some(budget.max);
                    }
                }
                Some(Err(error)) if limit.is_some() => {
                    notes.note(serde_json::json!({"event": "host_limit_unwritten", "why": error.to_string()}));
                    limit = None;
                }
                _ => (),
            }
            let named: Vec<(u32, u64)> = calls.iter().map(|call| (call.pid, call.running)).collect();
            if named != noted {
                notes.note(serde_json::json!({"event": "host_calls", "calls": calls}));
                noted = named;
            }
            Look {
                available: host_memory::read().room(),
                need: i64::try_from(need).unwrap_or(i64::MAX),
                outside,
                reserve: i64::try_from(reserve).unwrap_or(i64::MAX),
                computer: host_memory::computer().unwrap_or(0),
                swap: host_memory::swap_that_ends_programs(),
                held,
                calls: calls.iter().map(|call| call.running).sum(),
            }
        })
    }

    /// [`Host::watch`], with `read` for what each look reads.
    pub(crate) fn watch_with(mode: HostMode, log: &MemoryLog, mut read: impl FnMut() -> Look + Send + 'static) -> Option<Arc<Host>> {
        let armed = host_pressure::Pressure::arm(mode).and_then(|pressure| Ok((pressure, Arc::new(Signal::new()?))));
        let (mut pressure, short) = armed
            .inspect_err(|error| log.note(serde_json::json!({"event": "host_unwatched", "mode": format!("{mode:?}"), "why": error.to_string()})))
            .ok()?;
        let nudge = pressure.nudge();
        let stop = Arc::new(AtomicBool::new(false));
        let stopped = stop.clone();
        let shortage = Arc::new(Mutex::new(Shortage::default()));
        let (signal, known) = (short.clone(), shortage.clone());
        let watching = std::thread::Builder::new().name("host-pressure".into()).spawn(move || {
            let mut next = None;
            while !stopped.load(Ordering::Acquire) && pressure.wait(next).is_ok() {
                if stopped.load(Ordering::Acquire) {
                    break;
                }
                // Held while it reads: a look begun before something went is over before [`Host::went`] forgets it.
                let mut known = known.lock().unwrap_or_else(PoisonError::into_inner);
                let look = read();
                // What was stopped doesn't wait for the whole reserve, which a small computer may never have free. Models take only
                // what is beyond it anyway.
                if known.stopped && look.needed() == 0 {
                    (known.stopped, known.over) = (false, true);
                }
                if look.room() >= 0 {
                    *known = Shortage { over: known.over, ..Default::default() };
                } else {
                    known.asked = known.asked.filter(|(_, then)| look.goes_on(then));
                    known.look = look;
                }
                if look.room() < 0 || known.over {
                    signal.set();
                }
                next = look.next(known.stopped);
            }
        });
        let thread = match watching {
            Ok(thread) => thread,
            Err(error) => {
                log.note(serde_json::json!({"event": "host_unwatched", "why": error.to_string()}));
                return None;
            }
        };
        Some(Arc::new(Host { short, shortage, nudge, stop, thread: Mutex::new(Some(thread)) }))
    }

    /// Signals the `host-pressure` watcher thread to exit and joins it.
    pub(crate) fn stop(&self) {
        self.stop.store(true, Ordering::Release);
        self.nudge.send();
        if let Some(handle) = self.thread.lock().unwrap_or_else(PoisonError::into_inner).take() {
            if handle.thread().id() != std::thread::current().id() {
                let _ = handle.join();
            }
        }
    }

    /// Something happened (a call began, an executor's frame came): the watcher looks.
    pub(crate) fn nudge(&self) {
        self.nudge.send();
    }

    /// Whether a look found the host short since this was last asked (the events thread asks).
    pub(crate) fn short(&self) -> bool {
        self.short.clear()
    }

    /// What the last look was short of, if it was.
    pub(crate) fn found(&self) -> Option<Look> {
        let look = self
            .shortage
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .look;
        (look.room() < 0).then_some(look)
    }

    /// Something was let go: looks again.
    pub(crate) fn went(&self) {
        let mut shortage = self.shortage.lock().unwrap_or_else(PoisonError::into_inner);
        (shortage.look, shortage.asked) = (Look::default(), None);
        drop(shortage);
        self.nudge();
    }

    /// Runs were stopped, and wait until [`Host::is_over`].
    pub(crate) fn stopped(&self) {
        self.shortage.lock().unwrap_or_else(PoisonError::into_inner).stopped = true;
        self.went();
    }

    pub(crate) fn has_stopped(&self) -> bool {
        self.shortage.lock().unwrap_or_else(PoisonError::into_inner).stopped
    }

    /// Whether stopped runs can go on, told once.
    pub(crate) fn is_over(&self) -> bool {
        std::mem::take(&mut self.shortage.lock().unwrap_or_else(PoisonError::into_inner).over)
    }

    /// What runs was asked for RAM, if there was anything to ask. Whether that was in vain before: a whole look has gone by, and
    /// nothing came back. A model that is being loaded, or waits for a video to be written, has no step in which to give, and
    /// counts as one that can't.
    pub(crate) fn asked_in_vain(&self) -> bool {
        let mut shortage = self.shortage.lock().unwrap_or_else(PoisonError::into_inner);
        let look = shortage.look;
        shortage.asked.get_or_insert_with(|| (Instant::now(), look)).0.elapsed() >= LEAST_BETWEEN
    }

    /// Whether nobody was told yet that nothing can relieve this shortage; now they are.
    pub(crate) fn tell(&self) -> bool {
        !std::mem::replace(&mut self.shortage.lock().unwrap_or_else(PoisonError::into_inner).told, true)
    }

    #[cfg(test)]
    pub(crate) fn is_joined(&self) -> bool {
        self.thread.lock().unwrap_or_else(PoisonError::into_inner).is_none()
    }
}

impl Drop for Host {
    fn drop(&mut self) {
        self.stop();
    }
}

/// What the host keeps free for the calls running on it: [`Growth`], the most a look saw them grow. Page cache is never need:
/// the budget holds it. With no call running nothing can grow, so nothing is kept: an idle executor the next call would use is
/// not ended for growth to come.
#[derive(Default)]
struct Keep {
    growth: Growth,
    /// Each process's requests running at the last look: each that ended settles the growth.
    running: BTreeMap<u32, u64>,
}

impl Keep {
    /// A look at the processes running calls: what must stay free.
    fn look(&mut self, calls: &[HostCall]) -> u64 {
        let now: BTreeMap<u32, u64> = calls.iter().map(|call| (call.pid, call.running)).collect();
        for (pid, was) in &self.running {
            for _ in now.get(pid).copied().unwrap_or(0)..*was {
                self.growth.settle();
            }
        }
        self.running = now;
        let growth = self.growth.observe(calls.iter().map(|call| (call.pid.to_string(), call.anon)).collect());
        if calls.is_empty() { 0 } else { growth }
    }
}

fn now_ms() -> u128 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis()).unwrap_or(0)
}

/// Where one machine's memory events go: `memory.log` in its store's `logs`, beside TensorFS's
/// transport log, read by `cozy machine logs --memory`. None logs to tracing.
#[derive(Clone, Debug, Default)]
pub(crate) struct MemoryLog(Option<Arc<PathBuf>>);

impl MemoryLog {
    pub(crate) fn at(dir: PathBuf) -> Self {
        Self(Some(Arc::new(dir)))
    }

    pub(crate) fn note(&self, event: serde_json::Value) {
        let Some(dir) = self.0.as_deref() else {
            return tracing::info!("memory: {event}");
        };
        let path = dir.join("memory.log");
        if fs::metadata(&path).is_ok_and(|meta| meta.len() > ROTATE_BYTES) {
            let _ = fs::rename(&path, dir.join("memory.log.1"));
        }
        let line = format!("{:.3} {event}\n", now_ms() as f64 / 1e3);
        let written = fs::create_dir_all(dir)
            .and_then(|_| OpenOptions::new().create(true).append(true).open(&path))
            .and_then(|mut file| file.write_all(line.as_bytes()));
        if let Err(error) = written {
            tracing::warn!("memory: {event} ({}: {error})", path.display());
        }
    }
}

#[cfg(all(test, any(target_os = "linux", windows)))]
mod other_programs;

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;

    /// cr-514: one holder goes per look until the shortage is over, though the first gives next to nothing back and the
    /// shortage grows meanwhile.
    #[test]
    fn a_shortage_takes_one_holder_per_look_until_it_is_over() {
        const GIB: i64 = 1 << 30;
        let dir = tempfile::tempdir().expect("tempdir");
        let computer = Arc::new(Mutex::new(Look {
            available: 20 * GIB,
            outside: 13 * GIB,
            reserve: 14 * GIB,
            ..Default::default()
        }));
        let seen = Arc::clone(&computer);
        let host = Host::watch_with(
            HostMode::Shared,
            &MemoryLog::at(dir.path().to_owned()),
            move || *seen.lock().unwrap(),
        )
        .expect("watch");
        // What the computer has more after each, the last first.
        let holders = Arc::new(Mutex::new(vec![8 * GIB, 3 * GIB, -GIB, 1 << 20]));
        let (watched, idle) = (Arc::clone(&host), Arc::clone(&holders));
        let events = react(Arc::clone(&host), move || {
            if watched.found().is_some() {
                computer.lock().unwrap().outside += idle.lock().unwrap().pop().expect("a holder");
                watched.went();
            }
        })
        .expect("react");
        for _ in 0..50 {
            host.nudge();
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        drop(events);
        host.stop();
        assert_eq!(*holders.lock().unwrap(), [8 * GIB]);
    }

    /// A model takes 3 GB of experts back, as there is room beyond the reserve.
    #[test]
    fn what_a_model_took_beyond_the_reserve_is_not_asked_back() {
        let mut keep = Keep::default();
        let short = |mib: i64| Look { available: 20 << 30, outside: (5 << 30) - (mib << 20), reserve: 5 << 30, ..Default::default() };
        assert_eq!([4, 1023, 1024].map(|mib| short(mib).is_worth_a_model()), [false, false, true], "MiB missing");
        for (held, room) in [(10i64, 5), (13, 2), (13, 2), (16, -1)] {
            let need = keep.look(&[HostCall { pid: 1, anon: (held as u64) << 30, running: 1 }]);
            let outside = (20 - held) << 30;
            let look = Look { available: outside, need: need as i64, outside, reserve: 5 << 30, ..Default::default() };
            assert_eq!(look.room() >> 30, room, "{held} GiB held");
        }
    }

    /// An ask that was only for what costs little says nothing of one that makes a run slow.
    #[test]
    fn a_run_is_asked_anew_unless_hardly_any_ram_is_left() {
        let look = |mib: i64, held: u64, calls| Look { outside: mib << 20, reserve: 4 << 30, held: held << 30, calls, ..Default::default() };
        let first = look(3000, 10, 1);
        for (now, then, goes_on) in [
            (look(2100, 10, 1), first, true),
            (look(2000, 10, 1), first, false),
            (look(900, 10, 1), look(2000, 10, 1), true),
            (look(900, 9, 1), look(2000, 10, 1), false),
            (look(900, 10, 2), look(2000, 10, 1), false),
            (look(500, 9, 2), first, true),
        ] {
            assert_eq!(now.goes_on(&then), goes_on, "{now:?} after {then:?}");
        }
    }

    #[test]
    fn no_worker_of_cozys_counts_as_another_program() {
        let ours = |pid: &u32| [10, 11].contains(pid);
        let held = |processes: &[(u32, u64)]| held_by_others(&processes.iter().copied().collect(), ours);
        assert_eq!(held(&[(10, 5), (11, 7)]), Some(0));
        assert_eq!(held(&[(10, 5), (11, 7), (20, 3), (21, 1)]), Some(4));
        assert_eq!(held(&[(20, 3)]), None, "the pids aren't the driver's");
    }
}
