//! GPU allocations, as Slurm's: a root run (a request with no parent) holds a contiguous lane
//! of GPUs from its first GPU step until `Context.release_gpus()` or its executor's exit, and
//! its calls (steps) run only there, one call per GPU at a time. Roots queue by acceptance and
//! take their place only with a GPU step ready (`Claims`): a root still downloading or in CPU
//! start-up claims nothing, so younger ready roots use the GPUs meanwhile. A holder keeps its
//! lane between its steps; only an older root's first ready step takes it from a younger
//! holder, at the holder's next step boundary: the holder starts no new step, its calls in
//! flight and their families finish (nothing is preempted), then its lane ends and it queues
//! again at its own place. A root that released (or yielded) its lane comes back at its place
//! among the waiting ones and never displaces a holder. A call's family may call where it
//! calls: a call waiting on its child shares its GPU with it. A root's width is chosen until its
//! first lane binds (`choose`, cl-1187), and kept from then on.
use std::{
    collections::BTreeMap,
    ops::Range,
    sync::{Arc, Mutex, OnceLock},
    time::{Duration, Instant},
};

/// Per GPU, the oldest request waiting for it in this dispatch pass.
pub(crate) type Claims = [Option<u64>];

pub(crate) struct Allocations {
    table: Mutex<Table>,
    /// Dispatch's wake, run once the table is unlocked after every change that can let a waiting
    /// call place: a call slot, lane or root ended. A pass that found a GPU
    /// busy is always followed by one that sees it free.
    wake: OnceLock<Box<dyn Fn() + Send + Sync>>,
}
struct Table {
    gpus: Vec<Gpu>,
    roots: BTreeMap<u64, Root>,
}
#[derive(Default)]
struct Gpu {
    /// The root whose lane this GPU is.
    root: Option<u64>,
    /// Calls running there, all of one family.
    calling: usize,
    /// The family of the calls running there, if any, and their root.
    caller: Option<String>,
    running: Option<u64>,
    /// How many of its calls are prefetch prewarms, which end with their owner (`GpuPool::prefetch`).
    hints: usize,
    /// Out of service: a killed executor stuck in the kernel holds its memory (cl-935).
    out: bool,
}
struct Root {
    width: usize,
    lane: Option<Range<usize>>,
    released: bool,
    /// It held a lane before: its later steps wait for free GPUs, displacing no holder.
    started: bool,
    /// The blocker its newest reported wait named, until it binds.
    reported: Option<Option<u64>>,
    /// While open, about how long until it starts, ms, as `choose` last said (None: not known); and as its newest reported wait
    /// said it, and when: a change of its minute reports again.
    wait_ms: Option<u64>,
    told: Option<(u64, Instant)>,
    holders: usize,
}
/// Per-GPU residency hint supplied by the executor pool when choosing among free contiguous lanes.
///
/// Only ranks *free* lanes; never blocks or delays a ready root when a non-preferred lane is free.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct GpuAffinity {
    /// Lanes that currently hold the target construction warm in GPU VRAM (`Level::Gpu`).
    pub(crate) vram_lanes: Vec<Range<usize>>,
    /// Lanes that currently hold the target construction warm in host RAM (`Level::Host`).
    pub(crate) ram_lanes: Vec<Range<usize>>,
    /// Lanes that currently hold *another* construction warm in GPU VRAM (`Level::Gpu`).
    /// Used to prefer cold/empty GPUs over evicting another model's warm VRAM.
    pub(crate) other_vram_lanes: Vec<Range<usize>>,
    /// Lanes that currently hold *another* construction warm in host RAM (`Level::Host`).
    pub(crate) other_ram_lanes: Vec<Range<usize>>,
}

impl GpuAffinity {
    fn count_overlap(lanes: &[Range<usize>], candidate: &Range<usize>) -> usize {
        candidate
            .clone()
            .filter(|d| lanes.iter().any(|lane| lane.contains(d)))
            .count()
    }

    /// Higher score wins among free contiguous lanes:
    /// 1. Target construction warm in GPU VRAM (exact lane match, then highest GPU overlap),
    /// 2. Target construction warm in host RAM (exact lane match, then highest GPU overlap),
    /// 3. Cold / empty lane (fewest GPUs holding another model's VRAM, then another model's RAM),
    /// 4. Lowest starting GPU index (existing first-free fallback).
    pub(crate) fn score(
        &self,
        lane: Range<usize>,
    ) -> (
        bool,
        usize,
        bool,
        usize,
        std::cmp::Reverse<usize>,
        std::cmp::Reverse<usize>,
        std::cmp::Reverse<usize>,
    ) {
        let exact_vram = self.vram_lanes.iter().any(|existing| *existing == lane);
        let vram_hits = Self::count_overlap(&self.vram_lanes, &lane);
        let exact_ram = self.ram_lanes.iter().any(|existing| *existing == lane);
        let ram_hits = Self::count_overlap(&self.ram_lanes, &lane);
        let other_vram = Self::count_overlap(&self.other_vram_lanes, &lane);
        let other_ram = Self::count_overlap(&self.other_ram_lanes, &lane);
        (
            exact_vram,
            vram_hits,
            exact_ram,
            ram_hits,
            std::cmp::Reverse(other_vram),
            std::cmp::Reverse(other_ram),
            std::cmp::Reverse(lane.start),
        )
    }
}

/// A root's lane, or the request it waits behind and what holds it. `new`: the first answer
/// since it changed.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Lane {
    Held { lane: Range<usize>, new: bool },
    Waiting { behind: Option<u64>, blocker: Blocker, new: bool },
}
/// What a waiting root's lane is held by.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Blocker {
    /// Another request's lane, claim or call (`hint`: a prefetch's prewarm).
    Request { seq: u64, hint: bool },
    /// Machine work of no request: warming, or an idle executor ending.
    Machine,
}
/// What a released root's executor holds: none of its lane, until its next step binds one.
pub(crate) struct Hold {
    table: Arc<Allocations>,
    root: u64,
}
pub(crate) struct Permit {
    table: Arc<Allocations>,
    devices: Range<usize>,
    hint: bool,
}

/// A wait in whole minutes, nearest, as a person is told it.
fn minutes(wait_ms: Option<u64>) -> Option<u64> {
    wait_ms.map(|ms| (ms + 30_000) / 60_000)
}

/// How long a wait of `ms` counts down before `minutes` says one less; None once it says 0.
fn next_minute(ms: u64) -> Option<Duration> {
    (ms >= 30_000).then(|| Duration::from_millis((ms + 30_000) % 60_000 + 1))
}

impl Table {
    fn free(&self, device: usize, root: u64, claims: &Claims) -> bool {
        let gpu = &self.gpus[device];
        !gpu.out && gpu.root.is_none() && gpu.calling == 0
            && claims.get(device).copied().flatten().is_none_or(|claimer| claimer == root)
    }
    /// `root` gets `device` at the latest at its holder's next step boundary: no other request
    /// waits for it first, and it is free or (for a root's first step) a younger root holds it.
    fn obtainable(&self, device: usize, root: u64, first: bool, claims: &Claims) -> bool {
        !self.gpus[device].out && self.gpus[device].root.is_none_or(|holder| first && holder > root)
            && claims.get(device).copied().flatten().is_none_or(|claimer| claimer == root)
    }
    /// The oldest request besides `root` that claims, holds or still calls on a GPU of `lane`;
    /// `root`'s own claim from an earlier step this pass hides none of them.
    fn other(&self, lane: Range<usize>, root: u64, claims: &Claims) -> Option<u64> {
        lane.flat_map(|d| [claims.get(d).copied().flatten(), self.gpus[d].root, self.gpus[d].running])
            .flatten().filter(|other| *other != root).min()
    }
    /// What holds `lane` from `root`: the request `other` names, else the machine's own work.
    fn blocker(&self, lane: Range<usize>, root: u64, claims: &Claims) -> Blocker {
        match self.other(lane.clone(), root, claims) {
            Some(seq) => Blocker::Request {
                seq, hint: lane.clone().any(|d| {
                    let gpu = &self.gpus[d];
                    gpu.running == Some(seq) && gpu.hints > 0 && gpu.hints == gpu.calling
                }),
            },
            None => Blocker::Machine,
        }
    }
    /// No call runs on `root`'s lane.
    fn between_steps(&self, root: u64) -> bool {
        self.gpus.iter().filter(|gpu| gpu.root == Some(root)).all(|gpu| gpu.calling == 0)
    }
    /// An older root's first ready step waits for `root`'s lane: it starts no new step.
    fn yielding(&self, root: u64, claims: &Claims) -> bool {
        self.gpus.iter().zip(claims).any(|(gpu, claim)| {
            gpu.root == Some(root) && claim.is_some_and(|claimer| claimer < root && self.roots.contains_key(&claimer))
        })
    }
    /// A call of `family` continues a step in flight: its family calls on a GPU.
    fn continuing(&self, family: Option<&str>) -> bool {
        family.is_some_and(|family| self.gpus.iter().any(|gpu| gpu.caller.as_deref() == Some(family)))
    }
    fn bind(&mut self, root: u64, lane: Range<usize>) {
        lane.clone().for_each(|d| self.gpus[d].root = Some(root));
        let entry = self.roots.get_mut(&root).expect("a registered root");
        (entry.lane, entry.released, entry.started, entry.reported, entry.wait_ms) = (Some(lane), false, true, None, None);
    }
}

impl Allocations {
    pub(crate) fn new(width: usize) -> Arc<Self> {
        let gpus = (0..width).map(|_| Gpu::default()).collect();
        Arc::new(Self { table: Mutex::new(Table { gpus, roots: BTreeMap::new() }), wake: OnceLock::new() })
    }
    pub(crate) fn wake_with(&self, wake: impl Fn() + Send + Sync + 'static) {
        let _ = self.wake.set(Box::new(wake));
    }
    fn freed(&self) {
        if let Some(wake) = self.wake.get() { wake() }
    }
    /// `root` holds an allocation `width` GPUs wide, unbound until its first step, for as long
    /// as the hold lives.
    pub(crate) fn register(self: &Arc<Self>, root: u64, width: usize) -> Hold {
        let mut table = self.table.lock().unwrap();
        let width = width.clamp(1, table.gpus.len().max(1));
        table.roots.entry(root)
            .or_insert(Root { width, lane: None, released: false, started: false, reported: None, wait_ms: None, told: None, holders: 0 })
            .holders += 1;
        Hold { table: self.clone(), root }
    }
    pub(crate) fn registered(&self, root: u64) -> bool {
        self.table.lock().unwrap().roots.contains_key(&root)
    }
    /// Its lane while bound; `Some(None)` once released, `None` while not yet bound.
    pub(crate) fn bound(&self, root: u64) -> Option<Option<Range<usize>>> {
        let table = self.table.lock().unwrap();
        let root = table.roots.get(&root)?;
        match (&root.lane, root.released) {
            (Some(lane), _) => Some(Some(lane.clone())),
            (None, true) => Some(None),
            (None, false) => None,
        }
    }
    /// A registered root's width (0: none).
    pub(crate) fn width(&self, root: u64) -> usize {
        self.table.lock().unwrap().roots.get(&root).map_or(0, |r| r.width)
    }
    /// Envelope indices of GPUs currently in service and idle (neither held by a root nor running
    /// any call), in ascending index order (`#4474`).
    pub(crate) fn free_devices(&self) -> Vec<usize> {
        let table = self.table.lock().unwrap();
        table
            .gpus
            .iter()
            .enumerate()
            .filter(|(_, gpu)| !gpu.out && gpu.root.is_none() && gpu.calling == 0)
            .map(|(idx, _)| idx)
            .collect()
    }
    /// A registered root that has never held a lane: its width is still the machine's to choose (`choose`).
    pub(crate) fn open(&self, root: u64) -> bool {
        self.table.lock().unwrap().roots.get(&root).is_some_and(|r| !r.started && r.lane.is_none())
    }
    /// `root`'s width, while it is open, as its first step goes (cl-1187: the machine's packing, by the soonest finish), and about
    /// how long it waits for it. Either changed (the wait by a minute), its next wait is reported with it.
    pub(crate) fn choose(&self, root: u64, width: usize, wait_ms: Option<u64>) {
        let mut table = self.table.lock().unwrap();
        let width = width.clamp(1, table.gpus.len().max(1));
        if let Some(entry) = table.roots.get_mut(&root).filter(|r| !r.started && r.lane.is_none()) {
            if entry.width != width || minutes(wait_ms) != minutes(entry.told.map(|(ms, _)| ms)) {
                entry.reported = None;
            }
            (entry.width, entry.wait_ms) = (width, wait_ms);
        }
    }
    /// When the soonest told wait of an open root says its next minute, counted down from when it was told (cl-1233): dispatch
    /// re-plans then, since nothing else wakes it while the runs ahead only compute. One already due is not again: a wait that
    /// didn't count down (a holder past its time) waits for an event. None: no root waits a known time of a minute or more.
    pub(crate) fn told_due(&self) -> Option<Instant> {
        let now = Instant::now();
        let table = self.table.lock().unwrap();
        (table.roots.values())
            .filter(|r| !r.started && r.lane.is_none())
            .filter_map(|r| r.told.and_then(|(ms, at)| Some(at + next_minute(ms)?)))
            .filter(|due| *due > now)
            .min()
    }
    /// About how long open `root` waits for its GPUs, ms, as `choose` last said; None: not known.
    pub(crate) fn wait_ms(&self, root: u64) -> Option<u64> {
        self.table.lock().unwrap().roots.get(&root).and_then(|r| r.wait_ms)
    }
    /// Keep the lane `root` would take from later requests in this pass; the request it waits
    /// behind.
    pub(crate) fn claim(&self, root: u64, width: usize, claims: &mut Claims) -> Option<u64> {
        let table = self.table.lock().unwrap();
        let width = width.min(table.gpus.len());
        let start = (0..=table.gpus.len() - width)
            .max_by_key(|start| {
                let free = (*start..start + width).filter(|d| table.free(*d, root, claims)).count();
                (free, std::cmp::Reverse(*start))
            })
            .unwrap_or(0);
        let behind = table.other(start..start + width, root, claims);
        for claim in claims.iter_mut().skip(start).take(width) {
            claim.get_or_insert(root);
        }
        behind
    }
    /// `root`'s lane for its ready step, binding the first lane of its width whose GPUs are
    /// free and claimed by no older request. Else, for its first step, it waits for a lane no
    /// older root holds: its younger holders yield at their next step boundary (those between
    /// steps now: returned with the lanes that ended). Otherwise it waits behind the oldest
    /// blocker, keeping only free GPUs from later requests.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn lane(&self, root: u64, claims: &mut Claims) -> (Lane, Vec<(u64, Range<usize>)>) {
        self.lane_with_affinity(root, claims, &GpuAffinity::default())
    }
    /// Like [`Self::lane`], but when multiple contiguous lanes of `root`'s width are currently
    /// free, prefers the highest-scoring lane according to `affinity` (target VRAM > target host
    /// RAM > cold/empty > first free). Strictly work-conserving: never delays `root` for a busy
    /// warm GPU while another lane of its width is immediately free.
    pub(crate) fn lane_with_affinity(
        &self,
        root: u64,
        claims: &mut Claims,
        affinity: &GpuAffinity,
    ) -> (Lane, Vec<(u64, Range<usize>)>) {
        let mut table = self.table.lock().unwrap();
        let Some(entry) = table.roots.get(&root) else {
            return (Lane::Waiting { behind: None, blocker: Blocker::Machine, new: false }, vec![]);
        };
        if let Some(lane) = &entry.lane {
            return (Lane::Held { lane: lane.clone(), new: false }, vec![]);
        }
        let (width, first) = (entry.width.min(table.gpus.len()), !entry.started);
        let starts = 0..=table.gpus.len() - width;
        if let Some(start) = starts
            .clone()
            .filter(|start| (*start..start + width).all(|d| table.free(d, root, claims)))
            .max_by_key(|start| affinity.score(*start..start + width))
        {
            table.bind(root, start..start + width);
            return (Lane::Held { lane: start..start + width, new: true }, vec![]);
        }
        let (obtainable, _, start) = starts
            .map(|start| {
                let lane = start..start + width;
                let free = lane.clone().filter(|d| table.free(*d, root, claims)).count();
                (lane.clone().all(|d| table.obtainable(d, root, first, claims)), free, std::cmp::Reverse(start))
            })
            .max()
            .expect("a lane of its width");
        let lane = start.0..start.0 + width;
        let mut yielded = vec![];
        if obtainable {
            let mut holders: Vec<u64> = lane.clone().filter_map(|d| table.gpus[d].root).collect();
            holders.dedup();
            holders.retain(|holder| table.between_steps(*holder));
            for holder in holders {
                let entry = table.roots.get_mut(&holder).expect("a holder is registered");
                let ended = entry.lane.take().expect("a holder has a lane");
                ended.clone().for_each(|d| table.gpus[d].root = None);
                yielded.push((holder, ended));
            }
            if lane.clone().all(|d| table.free(d, root, claims)) {
                table.bind(root, lane.clone());
                drop(table);
                self.freed();
                return (Lane::Held { lane, new: true }, yielded);
            }
        }
        let behind = table.other(lane.clone(), root, claims);
        let blocker = table.blocker(lane.clone(), root, claims);
        for d in lane {
            if obtainable || table.gpus[d].root.is_none_or(|holder| holder < root) {
                claims[d].get_or_insert(root);
            }
        }
        let entry = table.roots.get_mut(&root).expect("a registered root");
        let new = entry.reported.replace(behind) != Some(behind);
        if new {
            entry.told = entry.wait_ms.map(|ms| (ms, Instant::now()));
        }
        drop(table);
        if !yielded.is_empty() {
            self.freed();
        }
        (Lane::Waiting { behind, blocker, new }, yielded)
    }
    /// End `root`'s lane now; a call in flight keeps its GPUs until it returns. The lane ended.
    pub(crate) fn release(&self, root: u64) -> Option<Range<usize>> {
        self.release_when(root, false)
    }
    /// A child waiting on sources must not clear the lane of its still-running GPU parent.
    pub(crate) fn release_between_steps(&self, root: u64) -> Option<Range<usize>> {
        self.release_when(root, true)
    }
    fn release_when(&self, root: u64, idle_only: bool) -> Option<Range<usize>> {
        let mut table = self.table.lock().unwrap();
        if idle_only && !table.between_steps(root) { return None; }
        let entry = table.roots.get_mut(&root)?;
        entry.released = true;
        let lane = entry.lane.take()?;
        lane.clone().for_each(|d| table.gpus[d].root = None);
        drop(table);
        self.freed();
        Some(lane)
    }
    /// A call on `devices`: inside `root`'s lane when it is registered, else on GPUs no root
    /// holds or older request claims (a standalone call: its own root; `None`: machine
    /// warming). No GPU may be calling outside `family`. A yielding root's call runs only when
    /// it continues a step in flight.
    pub(crate) fn call(self: &Arc<Self>, root: Option<u64>, family: Option<&str>, devices: Range<usize>, claims: &Claims) -> Option<Permit> {
        let mut table = self.table.lock().unwrap();
        let registered = root.is_some_and(|root| table.roots.contains_key(&root));
        let usable = !devices.is_empty() && devices.end <= table.gpus.len() && devices.clone().all(|d| {
            let gpu = &table.gpus[d];
            let placed = match registered {
                true => gpu.root == root,
                false => gpu.root.is_none() && claims.get(d).copied().flatten().is_none_or(|c| Some(c) == root),
            };
            let shared = family.is_some() && gpu.caller.as_deref() == family;
            !gpu.out && placed && (gpu.calling == 0 || shared)
        }) && !(registered && root.is_some_and(|root| table.yielding(root, claims)) && !table.continuing(family));
        if !usable {
            return None;
        }
        for d in devices.clone() {
            let gpu = &mut table.gpus[d];
            (gpu.calling, gpu.caller, gpu.running) = (gpu.calling + 1, family.map(String::from), root);
        }
        Some(Permit { table: self.clone(), devices, hint: false })
    }
    /// Takes `devices` out of service (`out`) or puts them back (cl-935); back, dispatch wakes.
    pub(crate) fn set_out(&self, devices: &[usize], out: bool) {
        let mut table = self.table.lock().unwrap();
        for d in devices {
            if let Some(gpu) = table.gpus.get_mut(*d) {
                gpu.out = out;
            }
        }
        drop(table);
        self.freed();
    }
    /// The widest lane of GPUs in service.
    pub(crate) fn serving(&self) -> usize {
        let table = self.table.lock().unwrap();
        table.gpus.split(|gpu| gpu.out).map(<[Gpu]>::len).max().unwrap_or(0)
    }
    /// Whether a GPU of `lane` is out of service.
    pub(crate) fn out(&self, lane: Range<usize>) -> bool {
        self.table.lock().unwrap().gpus.get(lane).is_some_and(|gpus| gpus.iter().any(|gpu| gpu.out))
    }
    /// Whether request `seq` still holds a lane or a call slot anywhere.
    pub(crate) fn holds(&self, seq: u64) -> bool {
        self.table.lock().unwrap().gpus.iter().any(|gpu| gpu.root == Some(seq) || gpu.running == Some(seq))
    }
    /// Machine upkeep on `devices` (ending idle executors): no call there.
    pub(crate) fn upkeep(self: &Arc<Self>, devices: Range<usize>) -> Option<Permit> {
        let mut table = self.table.lock().unwrap();
        if devices.clone().any(|d| table.gpus.get(d).is_none_or(|gpu| gpu.calling > 0)) {
            return None;
        }
        devices.clone().for_each(|d| table.gpus[d].calling += 1);
        Some(Permit { table: self.clone(), devices, hint: false })
    }
}
impl Drop for Permit {
    fn drop(&mut self) {
        let mut table = self.table.table.lock().unwrap();
        for gpu in &mut table.gpus[self.devices.clone()] {
            gpu.calling -= 1;
            gpu.hints -= usize::from(self.hint);
            if gpu.calling == 0 {
                (gpu.caller, gpu.running) = (None, None);
            }
        }
        drop(table);
        self.table.freed();
    }
}
impl Permit {
    /// This call is a prefetch's prewarm, which ends with its owner: a root waiting behind it
    /// keeps waiting (`Blocker::Request { hint }`).
    pub(crate) fn hint(&mut self) {
        if self.hint { return }
        self.hint = true;
        let mut table = self.table.table.lock().unwrap();
        self.devices.clone().for_each(|d| table.gpus[d].hints += 1);
    }
}
impl Hold {
    pub(crate) fn root(&self) -> u64 {
        self.root
    }
}
impl Drop for Hold {
    fn drop(&mut self) {
        let mut table = self.table.table.lock().unwrap();
        let ended = table.roots.get_mut(&self.root).is_some_and(|root| {
            root.holders -= 1;
            root.holders == 0
        });
        if ended {
            table.roots.remove(&self.root);
            table.gpus.iter_mut().filter(|gpu| gpu.root == Some(self.root)).for_each(|gpu| gpu.root = None);
        }
        drop(table);
        self.table.freed();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefers_vram_warm_gpu_over_first_free() {
        // 2-GPU machine: GPU 0 holds Model A (VRAM), GPU 1 holds Model B (VRAM), both free.
        // A new Model B root must land on GPU 1 rather than GPU 0.
        let allocs = Allocations::new(2);
        let _hold = allocs.register(10, 1);
        let mut claims = vec![None; 2];
        let affinity = GpuAffinity {
            vram_lanes: vec![1..2],
            other_vram_lanes: vec![0..1],
            ..Default::default()
        };

        let (lane, yielded) = allocs.lane_with_affinity(10, &mut claims, &affinity);
        assert!(yielded.is_empty());
        assert_eq!(lane, Lane::Held { lane: 1..2, new: true });
    }

    #[test]
    fn prefers_cold_gpu_over_evicting_other_warm_vram() {
        // 2-GPU machine: GPU 0 holds Model A (VRAM), GPU 1 is empty/cold, both free.
        // A new Model C root must land on GPU 1, preserving Model A warm on GPU 0.
        let allocs = Allocations::new(2);
        let _hold = allocs.register(20, 1);
        let mut claims = vec![None; 2];
        let affinity = GpuAffinity {
            other_vram_lanes: vec![0..1],
            ..Default::default()
        };

        let (lane, yielded) = allocs.lane_with_affinity(20, &mut claims, &affinity);
        assert!(yielded.is_empty());
        assert_eq!(lane, Lane::Held { lane: 1..2, new: true });
    }

    #[test]
    fn prefers_host_ram_warm_gpu_over_other_vram_and_vram_over_ram() {
        // 2-GPU machine: GPU 0 holds Model B (Host RAM), GPU 1 holds Model A (VRAM).
        // Model B prefers GPU 0 over evicting GPU 1's VRAM.
        let allocs = Allocations::new(2);
        let _hold_b = allocs.register(30, 1);
        let mut claims = vec![None; 2];
        let ram_affinity = GpuAffinity {
            ram_lanes: vec![0..1],
            other_vram_lanes: vec![1..2],
            ..Default::default()
        };
        let (lane, _) = allocs.lane_with_affinity(30, &mut claims, &ram_affinity);
        assert_eq!(lane, Lane::Held { lane: 0..1, new: true });

        // Reversed indices: GPU 0 holds Model A (VRAM), GPU 1 holds Model B (Host RAM).
        // Model B still prefers GPU 1.
        let allocs = Allocations::new(2);
        let _hold_b = allocs.register(31, 1);
        let mut claims = vec![None; 2];
        let ram_affinity_gpu1 = GpuAffinity {
            ram_lanes: vec![1..2],
            other_vram_lanes: vec![0..1],
            ..Default::default()
        };
        let (lane, _) = allocs.lane_with_affinity(31, &mut claims, &ram_affinity_gpu1);
        assert_eq!(lane, Lane::Held { lane: 1..2, new: true });

        // GPU 0 holds Model B (Host RAM), GPU 1 holds Model B (VRAM): VRAM beats Host RAM.
        let allocs = Allocations::new(2);
        let _hold_b = allocs.register(32, 1);
        let mut claims = vec![None; 2];
        let vram_vs_ram = GpuAffinity {
            vram_lanes: vec![1..2],
            ram_lanes: vec![0..1],
            ..Default::default()
        };
        let (lane, _) = allocs.lane_with_affinity(32, &mut claims, &vram_vs_ram);
        assert_eq!(lane, Lane::Held { lane: 1..2, new: true });
    }

    #[test]
    fn work_conserving_uses_free_gpu_when_warm_gpu_is_busy() {
        // 2-GPU machine: GPU 1 (warm for Model B) is busy with root 1's active call,
        // GPU 0 is free. Root 2 (Model B) must start immediately on GPU 0 rather than waiting.
        let allocs = Allocations::new(2);
        let _hold_1 = allocs.register(1, 1);
        let _hold_2 = allocs.register(2, 1);
        let mut claims = vec![None; 2];

        // Bind root 1 onto GPU 1 and hold an active call permit there.
        let gpu1_affinity = GpuAffinity { vram_lanes: vec![1..2], ..Default::default() };
        let (lane1, _) = allocs.lane_with_affinity(1, &mut claims, &gpu1_affinity);
        assert_eq!(lane1, Lane::Held { lane: 1..2, new: true });
        let _active_call = allocs.call(Some(1), Some("fam-1"), 1..2, &claims).expect("call permit on gpu 1");

        // Root 2 also wants Model B (warm on busy GPU 1), but GPU 0 is free -> binds GPU 0 immediately.
        let (lane2, yielded) = allocs.lane_with_affinity(2, &mut claims, &gpu1_affinity);
        assert!(yielded.is_empty());
        assert_eq!(lane2, Lane::Held { lane: 0..1, new: true });
    }

    #[test]
    fn four_gpu_width_two_prefers_warm_or_cold_contiguous_lane() {
        // 4-GPU machine, width=2: 0..2 holds Model A (VRAM), 2..4 holds Model B (VRAM).
        // Model B must bind 2..4 instead of 0..2.
        let allocs = Allocations::new(4);
        let _hold_b = allocs.register(40, 2);
        let mut claims = vec![None; 4];
        let affinity_b = GpuAffinity {
            vram_lanes: vec![2..4],
            other_vram_lanes: vec![0..2],
            ..Default::default()
        };
        let (lane, _) = allocs.lane_with_affinity(40, &mut claims, &affinity_b);
        assert_eq!(lane, Lane::Held { lane: 2..4, new: true });

        // 4-GPU machine, width=2: 0..2 holds Model A (VRAM), 2..4 is cold/empty.
        // Model C must bind 2..4 (0 overlap with Model A) instead of 0..2 or 1..3.
        let allocs = Allocations::new(4);
        let _hold_c = allocs.register(41, 2);
        let mut claims = vec![None; 4];
        let affinity_c = GpuAffinity {
            other_vram_lanes: vec![0..2],
            ..Default::default()
        };
        let (lane, _) = allocs.lane_with_affinity(41, &mut claims, &affinity_c);
        assert_eq!(lane, Lane::Held { lane: 2..4, new: true });

        // Exact width-2 VRAM match on 2..4 beats partial 1-GPU VRAM overlap on 0..1.
        let allocs = Allocations::new(4);
        let _hold_exact = allocs.register(42, 2);
        let mut claims = vec![None; 4];
        let partial_vs_exact = GpuAffinity {
            vram_lanes: vec![0..1, 2..4],
            ..Default::default()
        };
        let (lane, _) = allocs.lane_with_affinity(42, &mut claims, &partial_vs_exact);
        assert_eq!(lane, Lane::Held { lane: 2..4, new: true });
    }

    #[test]
    fn preserves_out_exclusion_claims_family_sharing_and_default_first_free() {
        // Default lane() without affinity picks first free GPU (0..1).
        let allocs = Allocations::new(2);
        let _hold = allocs.register(50, 1);
        let mut claims = vec![None; 2];
        let (lane, _) = allocs.lane(50, &mut claims);
        assert_eq!(lane, Lane::Held { lane: 0..1, new: true });

        // Out-of-service warm GPU 1 is never bound; falls back to healthy free GPU 0.
        let allocs = Allocations::new(2);
        allocs.set_out(&[1], true);
        let _hold = allocs.register(51, 1);
        let mut claims = vec![None; 2];
        let gpu1_warm = GpuAffinity { vram_lanes: vec![1..2], ..Default::default() };
        let (lane, _) = allocs.lane_with_affinity(51, &mut claims, &gpu1_warm);
        assert_eq!(lane, Lane::Held { lane: 0..1, new: true });

        // Claims from an older root on GPU 1 prevent a younger root from taking GPU 1 even if warm.
        let allocs = Allocations::new(2);
        let _hold_younger = allocs.register(60, 1);
        let mut claims = vec![None, Some(10)]; // older root 10 claimed GPU 1
        let (lane, _) = allocs.lane_with_affinity(60, &mut claims, &gpu1_warm);
        assert_eq!(lane, Lane::Held { lane: 0..1, new: true });

        // Family-child GPU sharing works inside an affinity-bound lane.
        let allocs = Allocations::new(2);
        let _hold_parent = allocs.register(70, 1);
        let mut claims = vec![None; 2];
        let (lane, _) = allocs.lane_with_affinity(70, &mut claims, &gpu1_warm);
        assert_eq!(lane, Lane::Held { lane: 1..2, new: true });
        let parent_call = allocs.call(Some(70), Some("fam-70"), 1..2, &claims).expect("parent permit");
        let child_call = allocs.call(Some(70), Some("fam-70"), 1..2, &claims).expect("family child shares GPU 1");
        assert!(allocs.call(Some(70), Some("other-fam"), 1..2, &claims).is_none());
        drop((child_call, parent_call));
    }

    #[test]
    fn prefers_cold_gpu_over_other_ram_and_other_ram_over_other_vram() {
        // GPU 0 holds another model in host RAM, GPU 1 is completely cold -> Model C picks GPU 1.
        let allocs = Allocations::new(2);
        let _hold = allocs.register(80, 1);
        let mut claims = vec![None; 2];
        let other_ram = GpuAffinity {
            other_ram_lanes: vec![0..1],
            ..Default::default()
        };
        let (lane, _) = allocs.lane_with_affinity(80, &mut claims, &other_ram);
        assert_eq!(lane, Lane::Held { lane: 1..2, new: true });

        // GPU 0 holds another model in VRAM, GPU 1 holds another model in host RAM -> Model C picks GPU 1.
        let allocs = Allocations::new(2);
        let _hold = allocs.register(81, 1);
        let mut claims = vec![None; 2];
        let vram_vs_other_ram = GpuAffinity {
            other_vram_lanes: vec![0..1],
            other_ram_lanes: vec![1..2],
            ..Default::default()
        };
        let (lane, _) = allocs.lane_with_affinity(81, &mut claims, &vram_vs_other_ram);
        assert_eq!(lane, Lane::Held { lane: 1..2, new: true });
    }

    #[test]
    fn overlapping_affinity_ranges_deduplicate_per_gpu_and_clamp_width() {
        // Duplicate/overlapping ranges on GPU 0 must count as 1 distinct GPU, not 3,
        // so 2 distinct warm GPUs on 2..4 win over duplicated GPU 0 entries.
        let allocs = Allocations::new(4);
        let _hold = allocs.register(90, 2);
        let mut claims = vec![None; 4];
        let dup_vs_distinct = GpuAffinity {
            vram_lanes: vec![0..1, 0..1, 0..1, 2..3, 3..4],
            ..Default::default()
        };
        let (lane, _) = allocs.lane_with_affinity(90, &mut claims, &dup_vs_distinct);
        assert_eq!(lane, Lane::Held { lane: 2..4, new: true });

        // Requesting width > gpus.len() clamps safely to the machine width (0..2).
        let allocs = Allocations::new(2);
        let _hold_wide = allocs.register(91, 4);
        let mut claims = vec![None; 2];
        let affinity = GpuAffinity { vram_lanes: vec![1..2], ..Default::default() };
        let (lane, _) = allocs.lane_with_affinity(91, &mut claims, &affinity);
        assert_eq!(lane, Lane::Held { lane: 0..2, new: true });
    }

    #[test]
    fn preserves_slurm_oldest_root_step_boundary_yielding_under_lane_with_affinity() {
        // 1. Younger holders between steps yield immediately to an older root's first step.
        let allocs = Allocations::new(2);
        let _hold_young_a = allocs.register(20, 1);
        let _hold_young_b = allocs.register(30, 1);
        let mut claims = vec![None; 2];
        assert_eq!(allocs.lane(20, &mut claims).0, Lane::Held { lane: 0..1, new: true });
        assert_eq!(allocs.lane(30, &mut claims).0, Lane::Held { lane: 1..2, new: true });

        let _hold_old = allocs.register(10, 1);
        let affinity = GpuAffinity { vram_lanes: vec![1..2], ..Default::default() };
        let (lane, yielded) = allocs.lane_with_affinity(10, &mut claims, &affinity);
        assert_eq!(lane, Lane::Held { lane: 0..1, new: true });
        assert_eq!(yielded, vec![(20, 0..1)]);

        // 2. When younger holders are actively calling, older root waits and claims the lane,
        // blocking the younger holder from starting a new step while allowing its in-flight family.
        let allocs = Allocations::new(2);
        let _hold_20 = allocs.register(20, 1);
        let _hold_30 = allocs.register(30, 1);
        let mut claims = vec![None; 2];
        assert_eq!(allocs.lane(20, &mut claims).0, Lane::Held { lane: 0..1, new: true });
        assert_eq!(allocs.lane(30, &mut claims).0, Lane::Held { lane: 1..2, new: true });
        let _call_20 = allocs.call(Some(20), Some("fam-20"), 0..1, &claims).expect("call 20");
        let _call_30 = allocs.call(Some(30), Some("fam-30"), 1..2, &claims).expect("call 30");

        let _hold_10 = allocs.register(10, 1);
        let (lane, yielded) = allocs.lane_with_affinity(10, &mut claims, &affinity);
        assert!(yielded.is_empty());
        assert_eq!(
            lane,
            Lane::Waiting {
                behind: Some(20),
                blocker: Blocker::Request { seq: 20, hint: false },
                new: true,
            }
        );
        assert_eq!(claims[0], Some(10));
        // Continuing family call on yielding root 20 still succeeds; a new non-continuing step is blocked.
        let cont = allocs.call(Some(20), Some("fam-20"), 0..1, &claims);
        assert!(cont.is_some(), "in-flight family call must continue");
        drop((cont, _call_20));
        assert!(
            allocs.call(Some(20), Some("fam-20-next"), 0..1, &claims).is_none(),
            "yielding younger holder must not start a new step while older root claims its GPU"
        );
    }
}
