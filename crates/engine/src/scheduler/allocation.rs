//! Unified GPU slot/lane allocation & priority-fair queue ordering (`cl-1443`, `cl-1445`),
//! folding the deleted `gpu_allocation.rs` and `queue.rs` into `crates/engine/src/scheduler/`.
//!
//! Fixes the live `cl-1445` fairness bug: interactive overtake starvation is rechecked after
//! **EVERY committed start** (at 3 prior overtakes with 2 free slots, a 4th interactive start
//! immediately leaves the next slot strictly for waiting background work — never 5 overtakes
//! when `max_interactive_consecutive == 4`). Uses `BTreeMap`/`BTreeSet` ONLY.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::ops::Range;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use api::machine::RequestPriority;

use crate::journal::Execution;
use crate::sealed_vault::{RootKey, RunKey};

const GIB: u64 = 1 << 30;
pub(crate) const SHARED_INTERACTIVE_MIN_GPU_BYTES: u64 = 44 * GIB;
pub(crate) const SHARED_INTERACTIVE_MIN_AVAILABLE_BYTES: u64 = 24 * GIB;
pub(crate) const SHARED_INTERACTIVE_SAFETY_HEADROOM_BYTES: u64 = 4 * GIB;
const SOONEST_RECHECK_MIN_MS: u64 = 250;

pub(crate) const DEFAULT_MAX_COALESCE_BATCH: usize = 4;
pub(crate) const DEFAULT_MAX_STARVE_SKIPS: usize = 4;
pub(crate) const DEFAULT_MAX_STARVE_AGE: Duration = Duration::from_secs(60);
pub(crate) const DEFAULT_MAX_INTERACTIVE_CONSECUTIVE: usize = 4;
pub(crate) const DEFAULT_INTERACTIVE_STARVE_AGE: Duration = Duration::from_secs(120);

pub(crate) type Claims = [Option<RootKey>];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SharedVramHeadroom {
    pub(crate) gpu_total_bytes: Option<u64>,
    pub(crate) live_free_bytes: Option<u64>,
    pub(crate) reclaimable_varena_bytes: u64,
    pub(crate) vlm_footprint_bytes: u64,
    pub(crate) vlm_already_warm: bool,
}

impl SharedVramHeadroom {
    pub(crate) fn available_bytes(&self) -> Option<u64> {
        Some(self.live_free_bytes?.saturating_add(self.reclaimable_varena_bytes))
    }

    pub(crate) fn required_bytes(&self) -> u64 {
        if self.vlm_already_warm {
            SHARED_INTERACTIVE_SAFETY_HEADROOM_BYTES
        } else {
            self.vlm_footprint_bytes
                .saturating_add(SHARED_INTERACTIVE_SAFETY_HEADROOM_BYTES)
                .max(SHARED_INTERACTIVE_MIN_AVAILABLE_BYTES)
        }
    }

    pub(crate) fn sufficient(&self) -> bool {
        let Some(total) = self.gpu_total_bytes else {
            return false;
        };
        if total < SHARED_INTERACTIVE_MIN_GPU_BYTES {
            return false;
        }
        let Some(available) = self.available_bytes() else {
            return false;
        };
        available >= self.required_bytes()
    }
}

pub(crate) struct Allocations {
    table: Mutex<Table>,
    wake: OnceLock<Box<dyn Fn() + Send + Sync>>,
}

struct Table {
    gpus: Vec<Gpu>,
    roots: BTreeMap<RootKey, Root>,
    interactive_waiters: BTreeSet<RootKey>,
    soonest_recheck_at: Option<Instant>,
}

#[derive(Default)]
struct Gpu {
    root: Option<RootKey>,
    calling: usize,
    calling_lane_len: usize,
    caller: Option<RunKey>,
    running: Option<RootKey>,
    hints: usize,
    shared_interactive: Option<RootKey>,
    yielded_interactive: Option<RootKey>,
    out: bool,
}

impl Gpu {
    fn has_interactive_tenant(&self) -> bool {
        self.shared_interactive.is_some() || self.yielded_interactive.is_some()
    }
    fn has_active_execution(&self) -> bool {
        self.calling > 0 || self.has_interactive_tenant()
    }
    fn is_idle(&self) -> bool {
        self.root.is_none() && !self.has_active_execution()
    }
    fn occupants(&self) -> [Option<&RootKey>; 4] {
        [
            self.root.as_ref(),
            self.running.as_ref(),
            self.shared_interactive.as_ref(),
            self.yielded_interactive.as_ref(),
        ]
    }
    fn holds(&self, root: &RootKey) -> bool {
        self.occupants().into_iter().flatten().any(|r| r == root)
    }
    fn primary_holder(&self) -> Option<RootKey> {
        self.occupants().into_iter().flatten().next().cloned()
    }
}

struct Root {
    width: usize,
    priority: RequestPriority,
    accepted_at_ms: u64,
    lane: Option<Range<usize>>,
    released: bool,
    started: bool,
    reported: Option<Option<RootKey>>,
    wait_ms: Option<u64>,
    told: Option<(u64, Instant)>,
    holders: usize,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct GpuAffinity {
    pub(crate) vram_lanes: Vec<Range<usize>>,
    pub(crate) ram_lanes: Vec<Range<usize>>,
    pub(crate) other_vram_lanes: Vec<Range<usize>>,
    pub(crate) other_ram_lanes: Vec<Range<usize>>,
    pub(crate) conflicting_executor_lanes: Vec<Range<usize>>,
    pub(crate) prefer_high_gpu: bool,
    pub(crate) busy_remaining_ms: BTreeMap<usize, u64>,
    pub(crate) cold_load_ms: u64,
    pub(crate) ram_load_ms: u64,
}

impl GpuAffinity {
    fn count_overlap(lanes: &[Range<usize>], candidate: &Range<usize>) -> usize {
        candidate
            .clone()
            .filter(|d| lanes.iter().any(|lane| lane.contains(d)))
            .count()
    }

    pub(crate) fn is_vram_warm(&self, lane: &Range<usize>) -> bool {
        !lane.is_empty()
            && lane
                .clone()
                .all(|d| self.vram_lanes.iter().any(|existing| existing.contains(&d)))
    }

    pub(crate) fn load_ms(&self, lane: &Range<usize>) -> u64 {
        if self.is_vram_warm(lane) {
            return 0;
        }
        let is_ram_warm = !lane.is_empty()
            && lane
                .clone()
                .all(|d| self.ram_lanes.iter().any(|existing| existing.contains(&d)));
        if is_ram_warm {
            self.ram_load_ms
        } else {
            self.cold_load_ms
        }
    }

    #[allow(clippy::type_complexity)]
    pub(crate) fn score(
        &self,
        lane: Range<usize>,
    ) -> (
        bool,
        usize,
        std::cmp::Reverse<usize>,
        bool,
        usize,
        std::cmp::Reverse<usize>,
        std::cmp::Reverse<usize>,
        isize,
    ) {
        let exact_vram = self.vram_lanes.iter().any(|existing| *existing == lane);
        let vram_hits = Self::count_overlap(&self.vram_lanes, &lane);
        let conflict_hits = Self::count_overlap(&self.conflicting_executor_lanes, &lane);
        let exact_ram = self.ram_lanes.iter().any(|existing| *existing == lane);
        let ram_hits = Self::count_overlap(&self.ram_lanes, &lane);
        let other_vram = Self::count_overlap(&self.other_vram_lanes, &lane);
        let other_ram = Self::count_overlap(&self.other_ram_lanes, &lane);
        let gpu_tie = if self.prefer_high_gpu {
            lane.start as isize
        } else {
            -(lane.start as isize)
        };
        (
            exact_vram,
            vram_hits,
            std::cmp::Reverse(conflict_hits),
            exact_ram,
            ram_hits,
            std::cmp::Reverse(other_vram),
            std::cmp::Reverse(other_ram),
            gpu_tie,
        )
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Lane {
    Held { lane: Range<usize>, new: bool },
    Waiting { behind: Option<RootKey>, blocker: Blocker, new: bool },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Blocker {
    Request { root: RootKey, hint: bool },
    Machine,
}

pub(crate) struct Hold {
    table: Arc<Allocations>,
    root: RootKey,
}

pub(crate) struct Permit {
    table: Arc<Allocations>,
    devices: Range<usize>,
    hint: bool,
    shared_interactive: bool,
    yielded_interactive: bool,
}

fn minutes(wait_ms: Option<u64>) -> Option<u64> {
    wait_ms.map(|ms| (ms + 30_000) / 60_000)
}

fn next_minute(ms: u64) -> Option<Duration> {
    (ms >= 30_000).then(|| Duration::from_millis((ms + 30_000) % 60_000 + 1))
}

impl Table {
    fn priority_of(&self, root: &RootKey) -> RequestPriority {
        if self.interactive_waiters.contains(root) {
            return RequestPriority::Interactive;
        }
        self.roots
            .get(root)
            .map_or(RequestPriority::Background, |r| r.priority)
    }

    fn outranks(&self, challenger: &RootKey, holder: &RootKey) -> bool {
        match self.priority_of(challenger).cmp(&self.priority_of(holder)) {
            std::cmp::Ordering::Greater => true,
            std::cmp::Ordering::Less => false,
            std::cmp::Ordering::Equal => {
                if challenger.scope == holder.scope {
                    challenger.seq < holder.seq
                } else {
                    let c_at = self.roots.get(challenger).map_or(u64::MAX, |r| r.accepted_at_ms);
                    let h_at = self.roots.get(holder).map_or(u64::MAX, |r| r.accepted_at_ms);
                    (c_at, challenger) < (h_at, holder)
                }
            }
        }
    }

    fn free(&self, device: usize, root: &RootKey, claims: &Claims) -> bool {
        let gpu = &self.gpus[device];
        !gpu.out
            && gpu.is_idle()
            && claims
                .get(device)
                .and_then(Option::as_ref)
                .is_none_or(|claimer| claimer == root)
    }

    fn obtainable(&self, device: usize, root: &RootKey, first: bool, claims: &Claims) -> bool {
        let gpu = &self.gpus[device];
        !gpu.out
            && gpu
                .root
                .as_ref()
                .is_none_or(|holder| first && self.outranks(root, holder))
            && claims
                .get(device)
                .and_then(Option::as_ref)
                .is_none_or(|claimer| claimer == root)
    }

    fn other(&self, lane: Range<usize>, root: &RootKey, claims: &Claims) -> Option<RootKey> {
        lane.flat_map(|d| {
            std::iter::once(claims.get(d).and_then(Option::as_ref))
                .chain(self.gpus[d].occupants())
        })
        .flatten()
        .filter(|other| *other != root)
        .min_by(|a, b| {
            if a.scope == b.scope {
                a.seq.cmp(&b.seq)
            } else {
                let a_at = self.roots.get(*a).map_or(u64::MAX, |r| r.accepted_at_ms);
                let b_at = self.roots.get(*b).map_or(u64::MAX, |r| r.accepted_at_ms);
                (a_at, *a).cmp(&(b_at, *b))
            }
        })
        .cloned()
    }

    fn blocker(&self, lane: Range<usize>, root: &RootKey, claims: &Claims) -> Blocker {
        match self.other(lane.clone(), root, claims) {
            Some(other) => Blocker::Request {
                hint: lane.clone().any(|d| {
                    let gpu = &self.gpus[d];
                    gpu.running.as_ref() == Some(&other) && gpu.hints > 0 && gpu.hints == gpu.calling
                }),
                root: other,
            },
            None => Blocker::Machine,
        }
    }

    fn between_steps(&self, root: &RootKey) -> bool {
        self.gpus
            .iter()
            .filter(|gpu| gpu.root.as_ref() == Some(root))
            .all(|gpu| !gpu.has_active_execution())
    }

    fn yielding(&self, root: &RootKey, claims: &Claims) -> bool {
        let holder_prio = self.priority_of(root);
        self.gpus.iter().zip(claims).any(|(gpu, claim)| {
            gpu.root.as_ref() == Some(root)
                && claim.as_ref().is_some_and(|claimer| {
                    let claimer_prio = self.priority_of(claimer);
                    if claimer_prio > holder_prio {
                        true
                    } else {
                        claimer_prio == holder_prio
                            && self.roots.contains_key(claimer)
                            && self.outranks(claimer, root)
                    }
                })
        })
    }

    fn continuing(&self, family: Option<&RunKey>) -> bool {
        family.is_some_and(|family| {
            self.gpus
                .iter()
                .any(|gpu| gpu.caller.as_ref() == Some(family))
        })
    }

    fn bind(&mut self, root: &RootKey, lane: Range<usize>) {
        lane.clone().for_each(|d| self.gpus[d].root = Some(root.clone()));
        self.interactive_waiters.remove(root);
        let entry = self.roots.get_mut(root).expect("a registered root");
        (entry.lane, entry.released, entry.started, entry.reported, entry.wait_ms) =
            (Some(lane), false, true, None, None);
    }

    fn note_soonest_recheck(&mut self, wait_ms: u64) {
        let delay = Duration::from_millis(wait_ms.max(SOONEST_RECHECK_MIN_MS));
        let due = Instant::now() + delay;
        self.soonest_recheck_at = Some(match self.soonest_recheck_at {
            Some(existing) => existing.min(due),
            None => due,
        });
    }

    fn soonest_finish_warm_lane(
        &self,
        width: usize,
        free_lane: &Range<usize>,
        root: &RootKey,
        claims: &Claims,
        affinity: &GpuAffinity,
    ) -> Option<(Range<usize>, u64)> {
        if width == 0 || width > self.gpus.len() {
            return None;
        }
        let free_load_ms = affinity.load_ms(free_lane);
        if free_load_ms == 0 {
            return None;
        }
        let mut best: Option<(u64, Range<usize>)> = None;
        for start in 0..=self.gpus.len() - width {
            let cand = start..start + width;
            if cand == *free_lane || !affinity.is_vram_warm(&cand) {
                continue;
            }
            if cand.clone().any(|d| self.gpus[d].out) {
                continue;
            }
            if cand.clone().any(|d| {
                claims
                    .get(d)
                    .and_then(Option::as_ref)
                    .is_some_and(|claimer| claimer != root)
            }) {
                continue;
            }
            let mut max_rem_ms: Option<u64> = None;
            let mut valid = true;
            for d in cand.clone() {
                if self.free(d, root, claims) {
                    continue;
                }
                match affinity.busy_remaining_ms.get(&d).copied() {
                    Some(rem) => {
                        max_rem_ms = Some(max_rem_ms.map_or(rem, |cur| cur.max(rem)));
                    }
                    None => {
                        valid = false;
                        break;
                    }
                }
            }
            if !valid {
                continue;
            }
            let Some(rem_ms) = max_rem_ms else {
                continue;
            };
            if rem_ms < free_load_ms {
                let better = match &best {
                    None => true,
                    Some((best_rem, best_lane)) => (rem_ms, cand.start) < (*best_rem, best_lane.start),
                };
                if better {
                    best = Some((rem_ms, cand));
                }
            }
        }
        best.map(|(rem_ms, lane)| (lane, rem_ms))
    }
}

impl Allocations {
    pub(crate) fn new(width: usize) -> Arc<Self> {
        let gpus = (0..width).map(|_| Gpu::default()).collect();
        Arc::new(Self {
            table: Mutex::new(Table {
                gpus,
                roots: BTreeMap::new(),
                interactive_waiters: BTreeSet::new(),
                soonest_recheck_at: None,
            }),
            wake: OnceLock::new(),
        })
    }

    pub(crate) fn wake_with(&self, wake: impl Fn() + Send + Sync + 'static) {
        let _ = self.wake.set(Box::new(wake));
    }

    fn freed(&self) {
        if let Some(wake) = self.wake.get() {
            wake();
        }
    }

    pub(crate) fn begin_dispatch_pass(&self) {
        let mut table = self.table.lock().unwrap();
        table.interactive_waiters.clear();
        if table.soonest_recheck_at.is_some_and(|at| at <= Instant::now()) {
            table.soonest_recheck_at = None;
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn register(self: &Arc<Self>, root: RootKey, width: usize) -> Hold {
        self.register_with_priority(root, width, RequestPriority::Background, 0)
    }

    pub(crate) fn register_with_priority(
        self: &Arc<Self>,
        root: RootKey,
        width: usize,
        priority: RequestPriority,
        accepted_at_ms: u64,
    ) -> Hold {
        let mut table = self.table.lock().unwrap();
        let width = width.clamp(1, table.gpus.len().max(1));
        let entry = table.roots.entry(root.clone()).or_insert(Root {
            width,
            priority,
            accepted_at_ms,
            lane: None,
            released: false,
            started: false,
            reported: None,
            wait_ms: None,
            told: None,
            holders: 0,
        });
        if priority > entry.priority {
            entry.priority = priority;
        }
        if accepted_at_ms > 0 && (entry.accepted_at_ms == 0 || accepted_at_ms < entry.accepted_at_ms) {
            entry.accepted_at_ms = accepted_at_ms;
        }
        entry.holders += 1;
        Hold { table: self.clone(), root }
    }

    pub(crate) fn registered(&self, root: &RootKey) -> bool {
        self.table.lock().unwrap().roots.contains_key(root)
    }

    pub(crate) fn bound(&self, root: &RootKey) -> Option<Option<Range<usize>>> {
        let table = self.table.lock().unwrap();
        let root = table.roots.get(root)?;
        match (&root.lane, root.released) {
            (Some(lane), _) => Some(Some(lane.clone())),
            (None, true) => Some(None),
            (None, false) => None,
        }
    }

    pub(crate) fn width(&self, root: &RootKey) -> usize {
        self.table.lock().unwrap().roots.get(root).map_or(0, |r| r.width)
    }

    pub(crate) fn free_devices(&self) -> Vec<usize> {
        let table = self.table.lock().unwrap();
        table
            .gpus
            .iter()
            .enumerate()
            .filter(|(_, gpu)| !gpu.out && gpu.is_idle())
            .map(|(idx, _)| idx)
            .collect()
    }

    pub(crate) fn device_states(&self) -> Vec<(bool, bool, Option<RootKey>)> {
        let table = self.table.lock().unwrap();
        table
            .gpus
            .iter()
            .map(|gpu| (gpu.out, !gpu.is_idle(), gpu.primary_holder()))
            .collect()
    }

    pub(crate) fn open(&self, root: &RootKey) -> bool {
        self.table.lock().unwrap().roots.get(root).is_some_and(|r| !r.started && r.lane.is_none())
    }

    pub(crate) fn choose(&self, root: &RootKey, width: usize, wait_ms: Option<u64>) {
        let mut table = self.table.lock().unwrap();
        let width = width.clamp(1, table.gpus.len().max(1));
        if let Some(entry) = table.roots.get_mut(root).filter(|r| !r.started && r.lane.is_none()) {
            if entry.width != width || minutes(wait_ms) != minutes(entry.told.map(|(ms, _)| ms)) {
                entry.reported = None;
            }
            (entry.width, entry.wait_ms) = (width, wait_ms);
        }
    }

    pub(crate) fn told_due(&self) -> Option<Instant> {
        let now = Instant::now();
        let table = self.table.lock().unwrap();
        let minute_due = (table.roots.values())
            .filter(|r| !r.started && r.lane.is_none())
            .filter_map(|r| r.told.and_then(|(ms, at)| Some(at + next_minute(ms)?)))
            .filter(|due| *due > now)
            .min();
        let soonest_due = table.soonest_recheck_at.filter(|due| *due > now);
        match (minute_due, soonest_due) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) | (None, Some(a)) => Some(a),
            (None, None) => None,
        }
    }

    pub(crate) fn wait_ms(&self, root: &RootKey) -> Option<u64> {
        self.table.lock().unwrap().roots.get(root).and_then(|r| r.wait_ms)
    }

    pub(crate) fn claim(&self, root: &RootKey, width: usize, claims: &mut Claims) -> Option<RootKey> {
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
            claim.get_or_insert_with(|| root.clone());
        }
        behind
    }

    pub(crate) fn mark_interactive_waiter(&self, root: &RootKey) {
        self.table.lock().unwrap().interactive_waiters.insert(root.clone());
    }

    pub(crate) fn claim_with_priority(
        &self,
        root: &RootKey,
        width: usize,
        priority: RequestPriority,
        claims: &mut Claims,
    ) -> Option<RootKey> {
        if priority.is_interactive() {
            self.mark_interactive_waiter(root);
        }
        self.claim(root, width, claims)
    }

    pub(crate) fn should_wait_for_warm_lane(
        &self,
        root: Option<&RootKey>,
        width: usize,
        free_lane: &Range<usize>,
        claims: &mut Claims,
        affinity: &GpuAffinity,
    ) -> Option<(Range<usize>, u64)> {
        let root = root?;
        let mut table = self.table.lock().unwrap();
        if free_lane.is_empty()
            || free_lane.end > table.gpus.len()
            || !free_lane.clone().all(|d| table.free(d, root, claims))
        {
            return None;
        }
        let (warm_lane, wait_ms) =
            table.soonest_finish_warm_lane(width, free_lane, root, claims, affinity)?;
        for d in warm_lane.clone() {
            claims[d].get_or_insert_with(|| root.clone());
        }
        table.note_soonest_recheck(wait_ms);
        Some((warm_lane, wait_ms))
    }

    pub(crate) fn lane_with_affinity(
        &self,
        root: &RootKey,
        claims: &mut Claims,
        affinity: &GpuAffinity,
    ) -> (Lane, Vec<(RootKey, Range<usize>)>) {
        let mut table = self.table.lock().unwrap();
        let Some(entry) = table.roots.get(root) else {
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
            let free_lane = start..start + width;
            if let Some((warm_lane, wait_ms)) =
                table.soonest_finish_warm_lane(width, &free_lane, root, claims, affinity)
            {
                let behind = table.other(warm_lane.clone(), root, claims);
                let blocker = table.blocker(warm_lane.clone(), root, claims);
                for d in warm_lane {
                    claims[d].get_or_insert_with(|| root.clone());
                }
                table.note_soonest_recheck(wait_ms);
                let entry = table.roots.get_mut(root).expect("a registered root");
                entry.wait_ms = Some(wait_ms);
                let new = entry.reported.replace(behind.clone()) != Some(behind.clone());
                if new {
                    entry.told = Some((wait_ms, Instant::now()));
                }
                return (Lane::Waiting { behind, blocker, new }, vec![]);
            }
            table.bind(root, free_lane.clone());
            return (Lane::Held { lane: free_lane, new: true }, vec![]);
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
            let mut holders: Vec<RootKey> = lane.clone().filter_map(|d| table.gpus[d].root.clone()).collect();
            holders.sort();
            holders.dedup();
            holders.retain(|holder| table.between_steps(holder));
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
            if obtainable || table.gpus[d].root.as_ref().is_none_or(|holder| !table.outranks(root, holder)) {
                claims[d].get_or_insert_with(|| root.clone());
            }
        }
        let entry = table.roots.get_mut(root).expect("a registered root");
        let new = entry.reported.replace(behind.clone()) != Some(behind.clone());
        if new {
            entry.told = entry.wait_ms.map(|ms| (ms, Instant::now()));
        }
        drop(table);
        if !yielded.is_empty() {
            self.freed();
        }
        (Lane::Waiting { behind, blocker, new }, yielded)
    }

    pub(crate) fn release(&self, root: &RootKey) -> Option<Range<usize>> {
        self.release_when(root, false)
    }

    pub(crate) fn release_between_steps(&self, root: &RootKey) -> Option<Range<usize>> {
        self.release_when(root, true)
    }

    fn release_when(&self, root: &RootKey, idle_only: bool) -> Option<Range<usize>> {
        let mut table = self.table.lock().unwrap();
        if idle_only && !table.between_steps(root) {
            return None;
        }
        let entry = table.roots.get_mut(root)?;
        entry.released = true;
        let lane = entry.lane.take()?;
        lane.clone().for_each(|d| table.gpus[d].root = None);
        drop(table);
        self.freed();
        Some(lane)
    }

    pub(crate) fn call(
        self: &Arc<Self>,
        root: Option<&RootKey>,
        family: Option<&RunKey>,
        devices: Range<usize>,
        claims: &Claims,
    ) -> Option<Permit> {
        self.call_with_priority(root, family, devices, RequestPriority::Background, claims).0
    }

    pub(crate) fn call_with_priority(
        self: &Arc<Self>,
        root: Option<&RootKey>,
        family: Option<&RunKey>,
        devices: Range<usize>,
        priority: RequestPriority,
        claims: &Claims,
    ) -> (Option<Permit>, Vec<(RootKey, Range<usize>)>) {
        let mut table = self.table.lock().unwrap();
        let registered = root.is_some_and(|root| table.roots.contains_key(root));
        let mut yielded = vec![];
        if !registered
            && priority.is_interactive()
            && !devices.is_empty()
            && devices.end <= table.gpus.len()
        {
            let can_yield_all = devices.clone().all(|d| {
                let gpu = &table.gpus[d];
                let unclaimed = claims
                    .get(d)
                    .and_then(Option::as_ref)
                    .is_none_or(|c| Some(c) == root);
                let free_or_yieldable = match &gpu.root {
                    None => !gpu.has_active_execution(),
                    Some(holder) => table.priority_of(holder) < priority && table.between_steps(holder),
                };
                !gpu.out && unclaimed && free_or_yieldable
            });
            if can_yield_all {
                let mut holders: Vec<RootKey> = devices
                    .clone()
                    .filter_map(|d| table.gpus[d].root.clone())
                    .collect();
                holders.sort();
                holders.dedup();
                for holder in holders {
                    if let Some(ended) = table.roots.get_mut(&holder).and_then(|entry| entry.lane.take()) {
                        ended.clone().for_each(|d| table.gpus[d].root = None);
                        yielded.push((holder, ended));
                    }
                }
            }
        }
        let usable = !devices.is_empty()
            && devices.end <= table.gpus.len()
            && devices.clone().all(|d| {
                let gpu = &table.gpus[d];
                let placed = match registered {
                    true => gpu.root.as_ref() == root,
                    false => gpu.root.is_none() && claims.get(d).and_then(Option::as_ref).is_none_or(|c| Some(c) == root),
                };
                let shared = family.is_some() && gpu.caller.as_ref() == family;
                !gpu.out && placed && !gpu.has_interactive_tenant() && (gpu.calling == 0 || shared)
            })
            && !(registered
                && root.is_some_and(|root| table.yielding(root, claims))
                && !table.continuing(family));
        if !usable {
            drop(table);
            if !yielded.is_empty() {
                self.freed();
            }
            return (None, yielded);
        }
        if let Some(root) = root {
            table.interactive_waiters.remove(root);
        }
        let lane_len = devices.len();
        for d in devices.clone() {
            let gpu = &mut table.gpus[d];
            (gpu.calling, gpu.caller, gpu.running) = (gpu.calling + 1, family.cloned(), root.cloned());
            gpu.calling_lane_len = gpu.calling_lane_len.max(lane_len);
        }
        drop(table);
        if !yielded.is_empty() {
            self.freed();
        }
        (
            Some(Permit {
                table: self.clone(),
                devices,
                hint: false,
                shared_interactive: false,
                yielded_interactive: false,
            }),
            yielded,
        )
    }

    pub(crate) fn call_shared_interactive(
        self: &Arc<Self>,
        root: &RootKey,
        device: usize,
        headroom: SharedVramHeadroom,
    ) -> Option<Permit> {
        if !headroom.sufficient() {
            return None;
        }
        let mut table = self.table.lock().unwrap();
        let is_multi_gpu_gang = {
            let gpu = table.gpus.get(device)?;
            let root_is_gang = gpu
                .root
                .as_ref()
                .and_then(|r| table.roots.get(r))
                .and_then(|entry| entry.lane.as_ref())
                .is_some_and(|lane| lane.len() > 1);
            gpu.calling_lane_len > 1 || root_is_gang
        };
        if is_multi_gpu_gang {
            return None;
        }
        let gpu = table.gpus.get_mut(device)?;
        if gpu.out || gpu.has_interactive_tenant() || gpu.is_idle() {
            return None;
        }
        gpu.shared_interactive = Some(root.clone());
        table.interactive_waiters.remove(root);
        Some(Permit {
            table: self.clone(),
            devices: device..device + 1,
            hint: false,
            shared_interactive: true,
            yielded_interactive: false,
        })
    }

    #[allow(dead_code)]
    pub(crate) fn call_yielded_interactive(
        self: &Arc<Self>,
        root: &RootKey,
        device: usize,
    ) -> Option<Permit> {
        let mut table = self.table.lock().unwrap();
        let gpu = table.gpus.get_mut(device)?;
        if gpu.out || gpu.has_interactive_tenant() || gpu.is_idle() {
            return None;
        }
        gpu.yielded_interactive = Some(root.clone());
        table.interactive_waiters.remove(root);
        Some(Permit {
            table: self.clone(),
            devices: device..device + 1,
            hint: false,
            shared_interactive: false,
            yielded_interactive: true,
        })
    }

    #[allow(dead_code)]
    pub(crate) fn notify_freed(&self) {
        self.freed();
    }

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

    pub(crate) fn serving(&self) -> usize {
        let table = self.table.lock().unwrap();
        table.gpus.split(|gpu| gpu.out).map(<[Gpu]>::len).max().unwrap_or(0)
    }

    pub(crate) fn out(&self, lane: Range<usize>) -> bool {
        self.table.lock().unwrap().gpus.get(lane).is_some_and(|gpus| gpus.iter().any(|gpu| gpu.out))
    }

    pub(crate) fn holds(&self, root: &RootKey) -> bool {
        self.table.lock().unwrap().gpus.iter().any(|gpu| gpu.holds(root))
    }

    pub(crate) fn devices_held(&self, root: &RootKey) -> Vec<usize> {
        self.table
            .lock()
            .unwrap()
            .gpus
            .iter()
            .enumerate()
            .filter(|(_, gpu)| gpu.holds(root))
            .map(|(idx, _)| idx)
            .collect()
    }

    pub(crate) fn upkeep(self: &Arc<Self>, devices: Range<usize>) -> Option<Permit> {
        let mut table = self.table.lock().unwrap();
        if devices.clone().any(|d| table.gpus.get(d).is_none_or(Gpu::has_active_execution)) {
            return None;
        }
        let lane_len = devices.len();
        devices.clone().for_each(|d| {
            table.gpus[d].calling += 1;
            table.gpus[d].calling_lane_len = table.gpus[d].calling_lane_len.max(lane_len);
        });
        Some(Permit {
            table: self.clone(),
            devices,
            hint: false,
            shared_interactive: false,
            yielded_interactive: false,
        })
    }
}

impl Drop for Permit {
    fn drop(&mut self) {
        let mut table = self.table.table.lock().unwrap();
        if self.shared_interactive {
            for gpu in &mut table.gpus[self.devices.clone()] {
                gpu.shared_interactive = None;
            }
        } else if self.yielded_interactive {
            for gpu in &mut table.gpus[self.devices.clone()] {
                gpu.yielded_interactive = None;
            }
        } else {
            for gpu in &mut table.gpus[self.devices.clone()] {
                gpu.calling -= 1;
                gpu.hints -= usize::from(self.hint);
                if gpu.calling == 0 {
                    (gpu.caller, gpu.running, gpu.calling_lane_len) = (None, None, 0);
                }
            }
        }
        drop(table);
        self.table.freed();
    }
}

impl Permit {
    pub(crate) fn is_shared_interactive(&self) -> bool {
        self.shared_interactive
    }

    pub(crate) fn hint(&mut self) {
        if self.hint {
            return;
        }
        self.hint = true;
        let mut table = self.table.table.lock().unwrap();
        self.devices.clone().for_each(|d| table.gpus[d].hints += 1);
    }
}

impl Hold {
    pub(crate) fn root(&self) -> &RootKey {
        &self.root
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
            table
                .gpus
                .iter_mut()
                .filter(|gpu| gpu.root.as_ref() == Some(&self.root))
                .for_each(|gpu| gpu.root = None);
        }
        drop(table);
        self.table.freed();
    }
}

// --------------------------------------------------------------------------- Unified Priority-Fair Queue (replaces queue.rs)

pub(crate) struct QueuedRun {
    pub(crate) scope: Option<String>,
    pub(crate) record: Execution,
    pub(crate) root_accepted_at_ms: u64,
    pub(crate) width: usize,
}

impl QueuedRun {
    pub(crate) fn key(&self) -> RunKey {
        RunKey::new(self.scope.clone(), &self.record.id)
    }

    pub(crate) fn order_key(&self) -> (u64, u64) {
        (self.root_accepted_at_ms, self.record.root_seq())
    }
}

pub(crate) fn job(record: &Execution) -> bool {
    record.invocation.parent.is_empty()
        || (record.invocation.degree > 0 && record.invocation.family.is_empty())
}

fn is_interactive(record: &Execution) -> bool {
    record.invocation.priority.is_interactive()
}

#[derive(Clone, Copy)]
struct FairnessCaps {
    max_coalesce_batch: usize,
    max_starve_skips: usize,
    max_starve_age: Duration,
    max_interactive_consecutive: usize,
    interactive_starve_age: Duration,
}

impl Default for FairnessCaps {
    fn default() -> Self {
        Self {
            max_coalesce_batch: DEFAULT_MAX_COALESCE_BATCH,
            max_starve_skips: DEFAULT_MAX_STARVE_SKIPS,
            max_starve_age: DEFAULT_MAX_STARVE_AGE,
            max_interactive_consecutive: DEFAULT_MAX_INTERACTIVE_CONSECUTIVE,
            interactive_starve_age: DEFAULT_INTERACTIVE_STARVE_AGE,
        }
    }
}

#[derive(Clone)]
struct JobMeta {
    order: (u64, u64),
    width: usize,
    model: String,
}

#[derive(Clone, Default)]
struct FairnessTracker {
    models: BTreeMap<RunKey, JobMeta>,
    skips: BTreeMap<RunKey, usize>,
    waiting_since: BTreeMap<RunKey, Instant>,
    per_model_served: BTreeMap<String, usize>,
    interactive_ids: BTreeSet<RunKey>,
    interactive_consecutive: usize,
    caps: FairnessCaps,
}

impl FairnessTracker {
    fn sync_ready<'a>(
        &mut self,
        jobs: impl IntoIterator<Item = &'a QueuedRun>,
        now: Instant,
        mut model: impl FnMut(&QueuedRun) -> String,
    ) {
        let mut models = BTreeMap::new();
        let mut interactive_ids = BTreeSet::new();
        for item in jobs {
            let key = item.key();
            let known = self
                .models
                .remove(&key)
                .filter(|meta| meta.width == item.width)
                .map(|meta| meta.model)
                .unwrap_or_else(|| model(item));
            if is_interactive(&item.record) {
                interactive_ids.insert(key.clone());
            }
            models.insert(
                key,
                JobMeta {
                    order: item.order_key(),
                    width: item.width,
                    model: known,
                },
            );
        }
        self.skips.retain(|key, _| models.contains_key(key));
        self.waiting_since.retain(|key, _| models.contains_key(key));
        for key in models.keys() {
            self.waiting_since.entry(key.clone()).or_insert(now);
        }
        let waiting_models: BTreeSet<&str> = models.values().map(|m| m.model.as_str()).collect();
        self.per_model_served
            .retain(|m, _| waiting_models.contains(m.as_str()));
        self.models = models;
        self.interactive_ids = interactive_ids;
    }

    fn model_of(&self, key: &RunKey) -> Option<&str> {
        self.models.get(key).map(|meta| meta.model.as_str())
    }

    fn waited(&self, key: &RunKey, now: Instant) -> Duration {
        self.waiting_since
            .get(key)
            .map_or(Duration::ZERO, |since| now.saturating_duration_since(*since))
    }

    fn is_starved(&self, key: &RunKey, now: Instant) -> bool {
        let skips = self.skips.get(key).copied().unwrap_or(0);
        skips >= self.caps.max_starve_skips || self.waited(key, now) >= self.caps.max_starve_age
    }

    fn is_interactive_starved(&self, key: &RunKey, now: Instant) -> bool {
        !self.interactive_ids.contains(key)
            && (self.interactive_consecutive >= self.caps.max_interactive_consecutive
                || self.waited(key, now) >= self.caps.interactive_starve_age)
    }

    fn has_multiple_background_models(&self) -> bool {
        let mut first: Option<&str> = None;
        for (key, meta) in &self.models {
            if self.interactive_ids.contains(key) {
                continue;
            }
            match first {
                None => first = Some(meta.model.as_str()),
                Some(m) if m != meta.model.as_str() => return true,
                Some(_) => {}
            }
        }
        false
    }

    fn model_within_coalesce_cap(&self, model: &str) -> bool {
        !self.has_multiple_background_models()
            || self.per_model_served.get(model).copied().unwrap_or(0) < self.caps.max_coalesce_batch
    }

    fn record_start(&mut self, key: &RunKey, interactive: bool) -> Option<String> {
        if interactive {
            let bg_waiting = self
                .models
                .keys()
                .any(|other| other != key && !self.interactive_ids.contains(other));
            self.interactive_consecutive = if bg_waiting {
                self.interactive_consecutive.saturating_add(1)
            } else {
                0
            };
            self.remove(key);
            return None;
        }
        self.interactive_consecutive = 0;
        self.interactive_ids.remove(key);
        let started = self.models.get(key)?.clone();
        let mut other_model_waiting = false;
        for (other_key, other) in &self.models {
            if other_key != key
                && !self.interactive_ids.contains(other_key)
                && other.model != started.model
            {
                other_model_waiting = true;
                if other.order < started.order {
                    let entry = self.skips.entry(other_key.clone()).or_insert(0);
                    *entry = entry.saturating_add(1);
                }
            }
        }
        if other_model_waiting {
            self.per_model_served
                .retain(|m, count| m == &started.model || *count < self.caps.max_coalesce_batch);
            let entry = self.per_model_served.entry(started.model.clone()).or_insert(0);
            *entry = entry.saturating_add(1);
        } else {
            self.per_model_served.clear();
        }
        self.remove(key);
        Some(started.model)
    }

    fn remove(&mut self, key: &RunKey) {
        self.models.remove(key);
        self.interactive_ids.remove(key);
        self.skips.remove(key);
        self.waiting_since.remove(key);
    }
}

struct Turn {
    model: String,
    served: usize,
    started: bool,
    cap_rotated_from: Option<String>,
}

/// Priority-fair, starvation-bounded queue adapter used by `Service::dispatch_ready`, enforcing
/// the `cl-1445` invariant that interactive fairness is rechecked after EVERY committed start.
#[derive(Default)]
pub(crate) struct Queue {
    turn: Option<Turn>,
    last_started: Option<(String, usize)>,
    fairness: FairnessTracker,
}

impl Queue {
    pub(crate) fn order_scoped(
        &mut self,
        ready: Vec<QueuedRun>,
        warm: &HashSet<String>,
        model: impl FnMut(&QueuedRun) -> String,
    ) -> Vec<QueuedRun> {
        let warm_bt: BTreeSet<String> = warm.iter().cloned().collect();
        self.order_scoped_at(ready, &warm_bt, Instant::now(), model)
    }

    pub(crate) fn order_multi_gpu_scoped(
        &mut self,
        ready: Vec<QueuedRun>,
        gpu_count: usize,
        free_gpus: &[usize],
        warm_by_gpu: &BTreeMap<usize, HashSet<String>>,
        model: impl FnMut(&QueuedRun) -> String,
    ) -> Vec<QueuedRun> {
        if gpu_count <= 1 {
            let warm: BTreeSet<String> = warm_by_gpu
                .values()
                .flat_map(|s| s.iter().cloned())
                .collect();
            return self.order_scoped_at(ready, &warm, Instant::now(), model);
        }
        self.order_multi_gpu_scoped_at(ready, free_gpus, warm_by_gpu, Instant::now(), model)
    }

    fn order_multi_gpu_scoped_at(
        &mut self,
        ready: Vec<QueuedRun>,
        free_gpus: &[usize],
        warm_by_gpu: &BTreeMap<usize, HashSet<String>>,
        now: Instant,
        model: impl FnMut(&QueuedRun) -> String,
    ) -> Vec<QueuedRun> {
        let (jobs, non_jobs): (Vec<_>, Vec<_>) =
            ready.into_iter().partition(|item| job(&item.record));

        self.fairness.sync_ready(&jobs, now, model);
        let keys: Vec<RunKey> = jobs.iter().map(QueuedRun::key).collect();
        let mut sim = self.fairness.clone();
        let mut picked = vec![false; jobs.len()];
        let mut selected = Vec::new();
        let mut avail_gpus = free_gpus.to_vec();
        avail_gpus.sort_unstable();
        avail_gpus.dedup();
        let mut picked_models = BTreeSet::<String>::new();

        let consume = |avail: &mut Vec<usize>, need: usize, target_model: &str| {
            let take = need.min(avail.len());
            for _ in 0..take {
                let pos = avail
                    .iter()
                    .position(|d| warm_by_gpu.get(d).is_some_and(|w| w.contains(target_model)))
                    .or_else(|| {
                        avail
                            .iter()
                            .position(|d| warm_by_gpu.get(d).is_none_or(HashSet::is_empty))
                    })
                    .unwrap_or(avail.len() - 1);
                avail.remove(pos);
            }
        };

        let pick = |idx: usize,
                    preferred_pos: Option<usize>,
                    picked: &mut [bool],
                    selected: &mut Vec<usize>,
                    avail: &mut Vec<usize>,
                    picked_models: &mut BTreeSet<String>,
                    sim: &mut FairnessTracker| {
            picked[idx] = true;
            selected.push(idx);
            let m = self.fairness.model_of(&keys[idx]).expect("synced model");
            picked_models.insert(m.to_owned());
            let need = jobs[idx].width.max(1);
            if let Some(pos) = preferred_pos {
                avail.remove(pos);
                if need > 1 {
                    consume(avail, need - 1, m);
                }
            } else {
                consume(avail, need, m);
            }
            sim.record_start(&keys[idx], is_interactive(&jobs[idx].record));
        };

        // 0. Priority + interactive fairness loop (`cl-1445` FIX):
        //    Recheck `sim.is_interactive_starved` BEFORE EVERY committed interactive start so at
        //    3 prior overtakes with 2 free slots, the 4th interactive start leaves slot 2 strictly
        //    for waiting background work (never 5 overtakes when max = 4!).
        loop {
            if let Some(bg_idx) = (0..jobs.len())
                .find(|&i| !picked[i] && sim.is_interactive_starved(&keys[i], now))
            {
                pick(
                    bg_idx,
                    None,
                    &mut picked,
                    &mut selected,
                    &mut avail_gpus,
                    &mut picked_models,
                    &mut sim,
                );
                continue;
            }
            let next_int = (0..jobs.len())
                .filter(|&i| !picked[i] && is_interactive(&jobs[i].record))
                .min_by_key(|&i| {
                    let m = self.fairness.model_of(&keys[i]).expect("model");
                    let warm = avail_gpus
                        .iter()
                        .any(|d| warm_by_gpu.get(d).is_some_and(|w| w.contains(m)));
                    (!warm, i)
                });
            let Some(int_idx) = next_int else {
                break;
            };
            pick(
                int_idx,
                None,
                &mut picked,
                &mut selected,
                &mut avail_gpus,
                &mut picked_models,
                &mut sim,
            );
        }

        // 1. Starved background jobs go next.
        for idx in 0..jobs.len() {
            if !picked[idx] && sim.is_starved(&keys[idx], now) {
                pick(
                    idx,
                    None,
                    &mut picked,
                    &mut selected,
                    &mut avail_gpus,
                    &mut picked_models,
                    &mut sim,
                );
            }
        }

        // 2. Per-GPU warm affinity matching.
        while !avail_gpus.is_empty() {
            if let Some(idx) = (0..jobs.len()).find(|&i| !picked[i] && sim.is_starved(&keys[i], now))
            {
                pick(
                    idx,
                    None,
                    &mut picked,
                    &mut selected,
                    &mut avail_gpus,
                    &mut picked_models,
                    &mut sim,
                );
                continue;
            }
            let avail_len = avail_gpus.len();
            let matched = avail_gpus.iter().enumerate().find_map(|(gpu_pos, gpu)| {
                let warm_set = warm_by_gpu.get(gpu)?;
                jobs.iter().enumerate().find_map(|(i, item)| {
                    if picked[i] || item.width.max(1) > avail_len {
                        return None;
                    }
                    let m = self.fairness.model_of(&keys[i]).expect("model");
                    (warm_set.contains(m) && sim.model_within_coalesce_cap(m))
                        .then_some((gpu_pos, i))
                })
            });
            let Some((gpu_pos, idx)) = matched else {
                break;
            };
            pick(
                idx,
                Some(gpu_pos),
                &mut picked,
                &mut selected,
                &mut avail_gpus,
                &mut picked_models,
                &mut sim,
            );
        }

        // 3. Work-conserving cold fallback.
        let free_set: BTreeSet<usize> = free_gpus.iter().copied().collect();
        let busy_warm_models: BTreeSet<&str> = warm_by_gpu
            .iter()
            .filter(|(gpu, _)| !free_set.contains(gpu))
            .flat_map(|(_, set)| set.iter().map(String::as_str))
            .collect();
        while !avail_gpus.is_empty() {
            let avail_len = avail_gpus.len();
            let fits = |i: usize| !picked[i] && jobs[i].width.max(1) <= avail_len;
            let candidate = (0..jobs.len())
                .find(|&i| {
                    let m = self.fairness.model_of(&keys[i]).expect("model");
                    fits(i) && !picked_models.contains(m) && !busy_warm_models.contains(m)
                })
                .or_else(|| {
                    (0..jobs.len()).find(|&i| {
                        let m = self.fairness.model_of(&keys[i]).expect("model");
                        fits(i) && !picked_models.contains(m)
                    })
                })
                .or_else(|| (0..jobs.len()).find(|&i| fits(i)));
            let Some(idx) = candidate else {
                break;
            };
            pick(
                idx,
                None,
                &mut picked,
                &mut selected,
                &mut avail_gpus,
                &mut picked_models,
                &mut sim,
            );
        }

        let mut slots: Vec<Option<QueuedRun>> = jobs.into_iter().map(Some).collect();
        let mut out = Vec::with_capacity(non_jobs.len() + slots.len());
        out.extend(non_jobs);
        for idx in selected {
            if let Some(item) = slots[idx].take() {
                out.push(item);
            }
        }
        out.extend(slots.into_iter().flatten());
        out
    }

    fn order_scoped_at(
        &mut self,
        mut ready: Vec<QueuedRun>,
        warm: &BTreeSet<String>,
        now: Instant,
        model: impl FnMut(&QueuedRun) -> String,
    ) -> Vec<QueuedRun> {
        self.fairness
            .sync_ready(ready.iter().filter(|item| job(&item.record)), now, model);
        let roots: Vec<(RunKey, &str)> = ready
            .iter()
            .filter(|item| job(&item.record) && !is_interactive(&item.record))
            .filter_map(|item| {
                let key = item.key();
                let m = self.fairness.model_of(&key)?;
                Some((key, m))
            })
            .collect();
        let warm_eligible = |m: &str| -> bool {
            warm.contains(m)
                && self.last_started.as_ref().is_none_or(|(last_m, served)| {
                    last_m != m || *served < self.fairness.caps.max_coalesce_batch
                })
        };
        let oldest_starved = roots
            .first()
            .is_some_and(|(key, _)| self.fairness.is_starved(key, now));
        let mut cap_rotated = false;
        let keep_turn = self.turn.as_ref().is_some_and(|turn| {
            if !roots.iter().any(|(_, m)| *m == turn.model) {
                return false;
            }
            let Some((other_key, _)) = roots.iter().find(|(_, m)| *m != turn.model) else {
                return true;
            };
            if turn.served >= self.fairness.caps.max_coalesce_batch
                || self.fairness.is_starved(other_key, now)
            {
                cap_rotated = true;
                return false;
            }
            !(!turn.started
                && turn.cap_rotated_from.is_none()
                && !warm.contains(turn.model.as_str())
                && !oldest_starved
                && roots.iter().any(|(_, m)| warm_eligible(m)))
        });
        if !keep_turn {
            let previous = self.turn.take().map(|turn| turn.model);
            let next_model = roots.first().map(|&(ref oldest_key, oldest_model)| {
                if self.fairness.is_starved(oldest_key, now) {
                    oldest_model
                } else {
                    roots
                        .iter()
                        .find(|(_, m)| {
                            warm_eligible(m) && (!cap_rotated || previous.as_deref() != Some(*m))
                        })
                        .or_else(|| roots.iter().find(|(_, m)| previous.as_deref() != Some(*m)))
                        .map_or(oldest_model, |(_, m)| *m)
                }
            });
            self.turn = next_model.map(|model| {
                let resumed_served = match &self.last_started {
                    Some((last_m, count)) if last_m == model => *count,
                    _ => 0,
                };
                Turn {
                    model: model.to_owned(),
                    served: resumed_served,
                    started: false,
                    cap_rotated_from: cap_rotated.then(|| previous.unwrap_or_default()),
                }
            });
        }
        let starved_bg_key = roots
            .iter()
            .find(|(key, _)| self.fairness.is_interactive_starved(key, now))
            .map(|(key, _)| key.clone());
        let turn_model = self.turn.as_ref().map(|t| t.model.as_str());
        ready.sort_by_key(|item| {
            let key = item.key();
            match self.fairness.model_of(&key) {
                None => (0u8, false),
                Some(_) if starved_bg_key.as_ref() == Some(&key) => (1u8, false),
                Some(m) if is_interactive(&item.record) => (2u8, !warm.contains(m)),
                Some(m) if Some(m) == turn_model => (3u8, false),
                Some(_) => (4u8, false),
            }
        });
        ready
    }

    pub(crate) fn started_scoped(&mut self, run: &QueuedRun) {
        let Some(started_model) = self
            .fairness
            .record_start(&run.key(), is_interactive(&run.record))
        else {
            return;
        };
        let served = match self.turn.as_mut() {
            Some(turn) if turn.model == started_model => {
                turn.started = true;
                turn.served = turn.served.saturating_add(1);
                turn.cap_rotated_from = None;
                turn.served
            }
            _ => {
                let next_count = match &self.last_started {
                    Some((last_m, count)) if last_m == &started_model => count.saturating_add(1),
                    _ => 1,
                };
                self.turn = Some(Turn {
                    model: started_model.clone(),
                    served: next_count,
                    started: true,
                    cap_rotated_from: None,
                });
                next_count
            }
        };
        self.last_started = Some((started_model, served));
    }

    #[cfg(test)]
    pub(crate) fn set_interactive_consecutive_for_test(&mut self, count: usize) {
        self.fairness.interactive_consecutive = count;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::journal::{Invocation, State};

    fn make_queued(id: &str, accepted_at_ms: u64, priority: RequestPriority) -> QueuedRun {
        let mut invocation = Invocation::default();
        invocation.degree = 1;
        invocation.priority = priority;
        let record: Execution = serde_json::from_value(serde_json::json!({
            "id": id,
            "idempotency_key": id,
            "invocation": invocation,
            "state": State::Queued,
            "revision": 1,
            "accepted_at_ms": accepted_at_ms,
            "completed_units": 0,
        }))
        .expect("execution fixture");
        QueuedRun {
            scope: None,
            record,
            root_accepted_at_ms: accepted_at_ms,
            width: 1,
        }
    }

    #[test]
    fn fairness_two_free_slots_same_tick_never_grants_fifth_overtake() {
        let mut q = Queue::default();
        let warm_by_gpu: BTreeMap<usize, HashSet<String>> = BTreeMap::new();
        let model_of = |item: &QueuedRun| {
            if item.record.invocation.priority.is_interactive() {
                "qwen4".to_string()
            } else {
                "wan22".to_string()
            }
        };

        // Commit 3 prior interactive overtakes while `bg-wait` is already waiting.
        for k in 0..3u64 {
            let inter = make_queued(&format!("prev-i-{k}"), 10 + k, RequestPriority::Interactive);
            let bg = make_queued("bg-wait", 1, RequestPriority::Background);
            let ordered = q.order_multi_gpu_scoped(vec![bg, inter], 2, &[0], &warm_by_gpu, model_of);
            assert_eq!(ordered[0].record.id, format!("prev-i-{k}"));
            q.started_scoped(&ordered[0]);
        }

        // Now 2 free GPUs open up with [bg-wait, inter-4, inter-5] queued.
        let bg_wait = make_queued("bg-wait", 1, RequestPriority::Background);
        let inter_4 = make_queued("inter-4", 20, RequestPriority::Interactive);
        let inter_5 = make_queued("inter-5", 21, RequestPriority::Interactive);
        let ordered = q.order_multi_gpu_scoped(
            vec![bg_wait, inter_4, inter_5],
            2,
            &[0, 1],
            &warm_by_gpu,
            model_of,
        );
        let ids: Vec<&str> = ordered.iter().take(2).map(|r| r.record.id.as_str()).collect();
        assert_eq!(
            ids,
            vec!["inter-4", "bg-wait"],
            "allocation::Queue must recheck fairness after every committed slot (never 5 overtakes)"
        );
    }
}
