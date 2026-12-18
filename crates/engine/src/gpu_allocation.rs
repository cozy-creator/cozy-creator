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
use crate::sealed_vault::{RootKey, RunKey};
use api::machine::RequestPriority;
use std::{
    collections::{BTreeMap, BTreeSet},
    ops::Range,
    sync::{Arc, Mutex, OnceLock},
    time::{Duration, Instant},
};

const GIB: u64 = 1 << 30;
/// Minimum total usable GPU VRAM to allow Tier 1 concurrent interactive VLM co-tenancy (`xs-262`).
/// 44 GiB covers all 48–192 GiB datacenter/workstation GPUs (including ECC-reduced 48 GB cards
/// like A40/L40S reporting ~45–46 GiB) while strictly excluding <= 32 GB consumer cards
/// (RTX 3060 / 4090 / 5090), which fall back cleanly to high-priority queue admission.
pub(crate) const SHARED_INTERACTIVE_MIN_GPU_BYTES: u64 = 44 * GIB;
/// Minimum combined live free VRAM + reclaimable `varena` slabs required to load an interactive
/// VLM (`qwen4/ask`) concurrently alongside an active background render (`xs-262`).
pub(crate) const SHARED_INTERACTIVE_MIN_AVAILABLE_BYTES: u64 = 24 * GIB;
/// Safety VRAM headroom above the VLM's weight footprint for KV cache, CUDA context, and
/// background render activation jitter.
pub(crate) const SHARED_INTERACTIVE_SAFETY_HEADROOM_BYTES: u64 = 4 * GIB;
/// Minimum recheck interval when soonest-finish defers to a warm busy GPU so dispatch wakes
/// promptly if the busy GPU overruns its ETA.
const SOONEST_RECHECK_MIN_MS: u64 = 250;

/// Per GPU, the oldest request waiting for it in this dispatch pass.
pub(crate) type Claims = [Option<RootKey>];

/// Measured VRAM headroom snapshot used to gate Tier 1 shared-GPU interactive VLM admission
/// (`xs-262`, Owner decision 2026-12-17).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SharedVramHeadroom {
    /// Total usable VRAM on the candidate GPU (`None` when unknown).
    pub(crate) gpu_total_bytes: Option<u64>,
    /// Current driver-observed live free VRAM (`None` when unreadable -> refuse conservatively).
    pub(crate) live_free_bytes: Option<u64>,
    /// Reclaimable `varena` slabs backed by host RAM on the candidate GPU (`ledger.idle()`).
    pub(crate) reclaimable_varena_bytes: u64,
    /// Estimated VRAM weight footprint of the interactive VLM request (`plan_gpu_bytes`).
    pub(crate) vlm_footprint_bytes: u64,
    /// Whether the target VLM construction is already warm in VRAM on this GPU.
    pub(crate) vlm_already_warm: bool,
}

impl SharedVramHeadroom {
    /// Combined live free VRAM + reclaimable `varena` slabs, or `None` when live free VRAM
    /// cannot be observed (strict OOM safety: never guess).
    pub(crate) fn available_bytes(&self) -> Option<u64> {
        Some(self.live_free_bytes?.saturating_add(self.reclaimable_varena_bytes))
    }

    /// Minimum available VRAM bytes required before admitting the interactive VLM co-tenant.
    pub(crate) fn required_bytes(&self) -> u64 {
        if self.vlm_already_warm {
            SHARED_INTERACTIVE_SAFETY_HEADROOM_BYTES
        } else {
            self.vlm_footprint_bytes
                .saturating_add(SHARED_INTERACTIVE_SAFETY_HEADROOM_BYTES)
                .max(SHARED_INTERACTIVE_MIN_AVAILABLE_BYTES)
        }
    }

    /// Strict OOM-safety gate for Tier 1 shared-GPU admission:
    /// - GPU must be in the 48–192 GiB class (`>= 44 GiB` usable VRAM),
    /// - Live free VRAM must be observable,
    /// - `live_free + reclaimable_varena >= required_bytes()`.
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
    /// Dispatch's wake, run once the table is unlocked after every change that can let a waiting
    /// call place: a call slot, lane or root ended. A pass that found a GPU
    /// busy is always followed by one that sees it free.
    wake: OnceLock<Box<dyn Fn() + Send + Sync>>,
}
struct Table {
    gpus: Vec<Gpu>,
    roots: BTreeMap<RootKey, Root>,
    /// Standalone interactive requests waiting this pass (so `yielding` recognizes them even
    /// when not registered in `roots`). Refreshed at the start of each dispatch pass.
    interactive_waiters: BTreeSet<RootKey>,
    /// Earliest instant to re-evaluate a soonest-finish warm wait if the busy GPU overruns
    /// its estimated remaining time.
    soonest_recheck_at: Option<Instant>,
}
#[derive(Default)]
struct Gpu {
    /// The root whose lane this GPU is.
    root: Option<RootKey>,
    /// Calls running there, all of one family.
    calling: usize,
    /// Width of the active call's lane (`> 1` for a multi-GPU gang, `0` when idle; `cl-1414` SC-7).
    calling_lane_len: usize,
    /// The family of the calls running there, if any, and their root.
    caller: Option<RunKey>,
    running: Option<RootKey>,
    /// How many of its calls are prefetch prewarms, which end with their owner (`GpuPool::prefetch`).
    hints: usize,
    /// Active Tier 1 shared-GPU interactive VLM co-tenant (at most 1 per GPU, `xs-262`).
    /// Runs alongside a busy 1-GPU background render without evicting or aborting `root`/`calling`.
    shared_interactive: Option<RootKey>,
    /// Active Tier 2 step-boundary yielded interactive VLM tenant (at most 1 per GPU, `xs-262`).
    /// Runs while the background render holding this GPU has paused and unmapped its VMM weights.
    yielded_interactive: Option<RootKey>,
    /// Out of service: a killed executor stuck in the kernel holds its memory (cl-935).
    out: bool,
}
impl Gpu {
    /// Whether any Tier 1 shared or Tier 2 step-yielded interactive tenant currently occupies this GPU.
    fn has_interactive_tenant(&self) -> bool {
        self.shared_interactive.is_some() || self.yielded_interactive.is_some()
    }
    /// Whether any active call or interactive co-tenant is executing on this GPU (ignoring lane
    /// reservation `root` between steps and `out`-of-service status).
    fn has_active_execution(&self) -> bool {
        self.calling > 0 || self.has_interactive_tenant()
    }
    /// Whether this GPU is completely unoccupied (no lane holder, no active call, and no
    /// interactive tenant; ignores `out`-of-service status).
    fn is_idle(&self) -> bool {
        self.root.is_none() && !self.has_active_execution()
    }
    /// All occupant slots on this GPU in priority order (lane holder, active call root, Tier 1
    /// shared interactive co-tenant, Tier 2 step-yielded interactive tenant).
    fn occupants(&self) -> [Option<&RootKey>; 4] {
        [
            self.root.as_ref(),
            self.running.as_ref(),
            self.shared_interactive.as_ref(),
            self.yielded_interactive.as_ref(),
        ]
    }
    /// Whether `root` holds this GPU in any role (lane, active call, Tier 1 shared interactive
    /// slot, or Tier 2 step-yielded interactive slot).
    fn holds(&self, root: &RootKey) -> bool {
        self.occupants().into_iter().flatten().any(|r| r == root)
    }
    /// Primary holder root for occupancy/ETA snapshots (`device_states`).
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
    /// It held a lane before: its later steps wait for free GPUs, displacing no holder.
    started: bool,
    /// The blocker its newest reported wait named, until it binds.
    reported: Option<Option<RootKey>>,
    /// While open, about how long until it starts, ms, as `choose` last said (None: not known); and as its newest reported wait
    /// said it, and when: a change of its minute reports again.
    wait_ms: Option<u64>,
    told: Option<(u64, Instant)>,
    holders: usize,
}
/// Per-GPU residency and soonest-finish timing hint supplied by the executor pool when placing
/// a ready root or standalone call on multi-GPU machines (`xs-262`, 11-17 soonest-finish rule).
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
    /// Lanes that currently hold a warm model in a *conflicting* executor family (e.g. standalone
    /// `cozy-llama` when incoming is `cozy-runtime`, or `cozy-runtime` when incoming is standalone
    /// `cozy-llama`), where placing the incoming call would trigger cross-executor eviction/demotion.
    pub(crate) conflicting_executor_lanes: Vec<Range<usize>>,
    /// Prefer higher GPU indices (e.g. GPU `N-1`) over lower GPU indices when cold/tied on
    /// multi-GPU machines (`true` for standalone `cozy-llama` interactive VLMs like `qwen4/ask`,
    /// keeping them naturally separated from diffusion models that default to GPU `0`).
    pub(crate) prefer_high_gpu: bool,
    /// Estimated remaining time (ms) until each currently busy GPU finishes its active run.
    /// Absent means unknown (work-conserving fallback to a free GPU; never stalls indefinitely).
    pub(crate) busy_remaining_ms: BTreeMap<usize, u64>,
    /// Estimated cold load time (ms) to load the target construction onto a cold GPU.
    /// `0` disables soonest-finish waiting (strictly work-conserving).
    pub(crate) cold_load_ms: u64,
    /// Estimated host-RAM-to-VRAM reload time (ms) onto a GPU that already holds the target
    /// construction warm in host RAM (`ram_lanes`).
    pub(crate) ram_load_ms: u64,
}

impl GpuAffinity {
    fn count_overlap(lanes: &[Range<usize>], candidate: &Range<usize>) -> usize {
        candidate
            .clone()
            .filter(|d| lanes.iter().any(|lane| lane.contains(d)))
            .count()
    }

    /// Whether every GPU in `lane` already holds the target construction warm in VRAM.
    pub(crate) fn is_vram_warm(&self, lane: &Range<usize>) -> bool {
        !lane.is_empty()
            && lane
                .clone()
                .all(|d| self.vram_lanes.iter().any(|existing| existing.contains(&d)))
    }

    /// Estimated load overhead (ms) before step 0 starts if placed on `lane`:
    /// - `0` when `lane` already holds the target warm in VRAM,
    /// - `ram_load_ms` when `lane` holds the target warm in host RAM,
    /// - `cold_load_ms` when `lane` is cold for the target.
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

    /// Higher score wins among free contiguous lanes:
    /// 1. Target construction warm in GPU VRAM (exact lane match, then highest GPU overlap),
    /// 2. Avoid lanes holding a warm model in a conflicting executor family (e.g. don't evict
    ///    standalone `cozy-llama` on GPU 1 when GPU 0 hosts `cozy-runtime`, and vice versa),
    /// 3. Target construction warm in host RAM (exact lane match, then highest GPU overlap),
    /// 4. Cold / empty lane (fewest GPUs holding another model's VRAM, then another model's RAM),
    /// 5. Highest GPU index when `prefer_high_gpu` (interactive LLM/VLM), else lowest GPU index.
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

/// A root's lane, or the request it waits behind and what holds it. `new`: the first answer
/// since it changed.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Lane {
    Held { lane: Range<usize>, new: bool },
    Waiting { behind: Option<RootKey>, blocker: Blocker, new: bool },
}
/// What a waiting root's lane is held by.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Blocker {
    /// Another request's lane, claim or call (`hint`: a prefetch's prewarm).
    Request { root: RootKey, hint: bool },
    /// Machine work of no request: warming, or an idle executor ending.
    Machine,
}
/// What a released root's executor holds: none of its lane, until its next step binds one.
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

/// A wait in whole minutes, nearest, as a person is told it.
fn minutes(wait_ms: Option<u64>) -> Option<u64> {
    wait_ms.map(|ms| (ms + 30_000) / 60_000)
}

/// How long a wait of `ms` counts down before `minutes` says one less; None once it says 0.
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
    /// Whether `challenger` outranks `holder`: `Interactive` always outranks `Background`;
    /// within the same priority class, the older root wins (by sequence within the same scope,
    /// and by acceptance timestamp across different scopes).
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
    /// `root` gets `device` at the latest at its holder's next step boundary: no other request
    /// waits for it first, and it is free or (for a root's first step) a lower-ranked holder
    /// (younger same-priority root, or a `Background` root challenged by `Interactive`) holds it.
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
    /// The oldest request besides `root` that claims, holds or still calls on a GPU of `lane`;
    /// `root`'s own claim from an earlier step this pass hides none of them.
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
    /// What holds `lane` from `root`: the request `other` names, else the machine's own work.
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
    /// No call (and no shared/yielded interactive co-tenant) runs on `root`'s lane.
    fn between_steps(&self, root: &RootKey) -> bool {
        self.gpus
            .iter()
            .filter(|gpu| gpu.root.as_ref() == Some(root))
            .all(|gpu| !gpu.has_active_execution())
    }
    /// A higher-ranked root (or `Interactive` waiter) waits for `root`'s lane: it starts no new step.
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
    /// A call of `family` continues a step in flight: its family calls on a GPU.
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
        (entry.lane, entry.released, entry.started, entry.reported, entry.wait_ms) = (Some(lane), false, true, None, None);
    }
    fn note_soonest_recheck(&mut self, wait_ms: u64) {
        let delay = Duration::from_millis(wait_ms.max(SOONEST_RECHECK_MIN_MS));
        let due = Instant::now() + delay;
        self.soonest_recheck_at = Some(match self.soonest_recheck_at {
            Some(existing) => existing.min(due),
            None => due,
        });
    }
    /// Soonest-finish multi-GPU placement check (`xs-262`, 11-17 rule):
    /// when `free_lane` would pay a non-zero load cost (`cold_load_ms` / `ram_load_ms`),
    /// checks whether another in-service busy lane of `width` ALREADY holds the target warm in
    /// VRAM with a known estimated remaining time strictly shorter than `free_lane`'s load cost.
    /// Never stalls indefinitely: unknown remaining times are skipped (work-conserving fallback).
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
                    Some((best_rem, best_lane)) => {
                        (rem_ms, cand.start) < (*best_rem, best_lane.start)
                    }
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
        if let Some(wake) = self.wake.get() { wake() }
    }
    /// Clears transient per-pass interactive waiter tags and expired soonest-finish recheck
    /// deadlines at the start of a dispatch pass.
    pub(crate) fn begin_dispatch_pass(&self) {
        let mut table = self.table.lock().unwrap();
        table.interactive_waiters.clear();
        if table.soonest_recheck_at.is_some_and(|at| at <= Instant::now()) {
            table.soonest_recheck_at = None;
        }
    }
    /// `root` holds an allocation `width` GPUs wide, unbound until its first step, for as long
    /// as the hold lives.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn register(self: &Arc<Self>, root: RootKey, width: usize) -> Hold {
        self.register_with_priority(root, width, RequestPriority::Background, 0)
    }
    /// Like [`Self::register`], recording an explicit scheduling `priority` (`xs-262`) and
    /// `accepted_at_ms` for cross-scope seniority.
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
    /// Its lane while bound; `Some(None)` once released, `None` while not yet bound.
    pub(crate) fn bound(&self, root: &RootKey) -> Option<Option<Range<usize>>> {
        let table = self.table.lock().unwrap();
        let root = table.roots.get(root)?;
        match (&root.lane, root.released) {
            (Some(lane), _) => Some(Some(lane.clone())),
            (None, true) => Some(None),
            (None, false) => None,
        }
    }
    /// A registered root's width (0: none).
    pub(crate) fn width(&self, root: &RootKey) -> usize {
        self.table.lock().unwrap().roots.get(root).map_or(0, |r| r.width)
    }
    /// Envelope indices of GPUs currently in service and idle (neither held by a root nor running
    /// any exclusive, shared, or step-yielded interactive call), in ascending index order (`#4474`, `xs-262`).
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
    /// Snapshot of each physical GPU's `(out_of_service, busy, holder_root)` in envelope index
    /// order `0..N` for contiguous-range width estimation (`Codex §5`).
    pub(crate) fn device_states(&self) -> Vec<(bool, bool, Option<RootKey>)> {
        let table = self.table.lock().unwrap();
        table
            .gpus
            .iter()
            .map(|gpu| (gpu.out, !gpu.is_idle(), gpu.primary_holder()))
            .collect()
    }
    /// A registered root that has never held a lane: its width is still the machine's to choose (`choose`).
    pub(crate) fn open(&self, root: &RootKey) -> bool {
        self.table.lock().unwrap().roots.get(root).is_some_and(|r| !r.started && r.lane.is_none())
    }
    /// `root`'s width, while it is open, as its first step goes (cl-1187: the machine's packing, by the soonest finish), and about
    /// how long it waits for it. Either changed (the wait by a minute), its next wait is reported with it.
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
    /// When the soonest told wait of an open root says its next minute, counted down from when it was told (cl-1233): dispatch
    /// re-plans then, since nothing else wakes it while the runs ahead only compute. One already due is not again: a wait that
    /// didn't count down (a holder past its time) waits for an event. None: no root waits a known time of a minute or more.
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
    /// About how long open `root` waits for its GPUs, ms, as `choose` last said; None: not known.
    pub(crate) fn wait_ms(&self, root: &RootKey) -> Option<u64> {
        self.table.lock().unwrap().roots.get(root).and_then(|r| r.wait_ms)
    }
    /// Keep the lane `root` would take from later requests in this pass; the request it waits
    /// behind.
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
    /// Marks standalone `root` as an `Interactive` waiter for the remainder of this dispatch pass
    /// so lower-priority registered holders yield at their next step boundary (`xs-262`).
    pub(crate) fn mark_interactive_waiter(&self, root: &RootKey) {
        self.table.lock().unwrap().interactive_waiters.insert(root.clone());
    }
    /// Like [`Self::claim`], recording `Interactive` priority so lower-priority registered holders
    /// yield at their next step boundary (`xs-262`).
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
    /// Soonest-finish check for a standalone GPU call (`lane.is_none()`) before taking `free_lane`:
    /// returns `Some((warm_lane, wait_ms))` when a busy warm GPU finishes strictly sooner than
    /// `free_lane`'s load cost, claiming ONLY `warm_lane` so `free_lane` stays open for other models.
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
    /// `root`'s lane for its ready step, binding the first lane of its width whose GPUs are
    /// free and claimed by no older request. Else, for its first step, it waits for a lane no
    /// older root holds: its younger holders yield at their next step boundary (those between
    /// steps now: returned with the lanes that ended). Otherwise it waits behind the oldest
    /// blocker, keeping only free GPUs from later requests.
    #[cfg(test)]
    pub(crate) fn lane(&self, root: &RootKey, claims: &mut Claims) -> (Lane, Vec<(RootKey, Range<usize>)>) {
        self.lane_with_affinity(root, claims, &GpuAffinity::default())
    }
    /// Like [`Self::lane`], ranking free contiguous lanes by `affinity` (target VRAM > target host
    /// RAM > cold/empty > first free) and applying the soonest-finish rule (`xs-262`, 11-17 rule):
    /// when a busy GPU already has the target warm in VRAM and its known remaining time is strictly
    /// shorter than the best free lane's load cost, waits for the warm GPU (leaving the free GPU
    /// unclaimed for other models). Falls back immediately to the free GPU whenever remaining time
    /// is unknown or >= the load cost.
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
    /// End `root`'s lane now; a call in flight keeps its GPUs until it returns. The lane ended.
    pub(crate) fn release(&self, root: &RootKey) -> Option<Range<usize>> {
        self.release_when(root, false)
    }
    /// A child waiting on sources must not clear the lane of its still-running GPU parent.
    pub(crate) fn release_between_steps(&self, root: &RootKey) -> Option<Range<usize>> {
        self.release_when(root, true)
    }
    fn release_when(&self, root: &RootKey, idle_only: bool) -> Option<Range<usize>> {
        let mut table = self.table.lock().unwrap();
        if idle_only && !table.between_steps(root) { return None; }
        let entry = table.roots.get_mut(root)?;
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
    pub(crate) fn call(self: &Arc<Self>, root: Option<&RootKey>, family: Option<&RunKey>, devices: Range<usize>, claims: &Claims) -> Option<Permit> {
        self.call_with_priority(root, family, devices, RequestPriority::Background, claims).0
    }
    /// Like [`Self::call`], allowing a standalone `Interactive` request to take a lane held by a
    /// lower-priority registered root that is currently between steps (`xs-262`). Returns any
    /// yielded `(holder_root, ended_lane)` pairs alongside the granted `Permit`.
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
                    Some(holder) => {
                        table.priority_of(holder) < priority && table.between_steps(holder)
                    }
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
        let usable = !devices.is_empty() && devices.end <= table.gpus.len() && devices.clone().all(|d| {
            let gpu = &table.gpus[d];
            let placed = match registered {
                true => gpu.root.as_ref() == root,
                false => gpu.root.is_none() && claims.get(d).and_then(Option::as_ref).is_none_or(|c| Some(c) == root),
            };
            let shared = family.is_some() && gpu.caller.as_ref() == family;
            !gpu.out
                && placed
                && !gpu.has_interactive_tenant()
                && (gpu.calling == 0 || shared)
        }) && !(registered && root.is_some_and(|root| table.yielding(root, claims)) && !table.continuing(family));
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
    /// Tier 1 shared-GPU interactive VLM admission (`xs-262`, Owner decision 2026-12-18):
    /// admits a single concurrent interactive co-tenant (`root`) onto an already-busy **1-GPU**
    /// background render (`device..device+1`) without evicting or aborting it, strictly gated by
    /// [`SharedVramHeadroom::sufficient`], capped at 1 interactive co-tenant per GPU, and NEVER
    /// admitted onto any GPU participating in a multi-GPU gang (`cl-1414` SC-7).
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
        if gpu.out || gpu.has_interactive_tenant() {
            return None;
        }
        // Tier 1 is only for sharing a busy 1-GPU render; an idle GPU uses Tier 0 exclusive placement.
        if gpu.is_idle() {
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
    /// Tier 2 step-boundary yielded interactive VLM admission (`xs-262`, Owner decision 2026-12-18):
    /// admits a single interactive tenant (`root`) onto `device..device+1` while the background
    /// render (1-GPU `<44 GiB` OR multi-GPU gang) has paused at a step boundary and unmapped its
    /// `varena` VMM weights to pinned host RAM.
    pub(crate) fn call_yielded_interactive(
        self: &Arc<Self>,
        root: &RootKey,
        device: usize,
    ) -> Option<Permit> {
        let mut table = self.table.lock().unwrap();
        let gpu = table.gpus.get_mut(device)?;
        if gpu.out || gpu.has_interactive_tenant() {
            return None;
        }
        if gpu.is_idle() {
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
    /// Wake dispatch after an external state change (e.g. Tier 2 `Event::Yielded` received).
    pub(crate) fn notify_freed(&self) {
        self.freed();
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
    /// Whether request `root` still holds a lane or a call slot anywhere.
    pub(crate) fn holds(&self, root: &RootKey) -> bool {
        self.table
            .lock()
            .unwrap()
            .gpus
            .iter()
            .any(|gpu| gpu.holds(root))
    }
    /// Envelope indices of GPUs currently held by request `root` (its lane, active call slot,
    /// Tier 1 shared interactive slot, or Tier 2 yielded interactive slot), in ascending index order.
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
    /// Machine upkeep on `devices` (ending idle executors): no call or interactive co-tenant there.
    pub(crate) fn upkeep(self: &Arc<Self>, devices: Range<usize>) -> Option<Permit> {
        let mut table = self.table.lock().unwrap();
        if devices
            .clone()
            .any(|d| table.gpus.get(d).is_none_or(Gpu::has_active_execution))
        {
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
            table.gpus.iter_mut().filter(|gpu| gpu.root.as_ref() == Some(&self.root)).for_each(|gpu| gpu.root = None);
        }
        drop(table);
        self.table.freed();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rk(seq: u64) -> RootKey {
        RootKey::unscoped(seq)
    }

    fn fk(id: &str) -> RunKey {
        RunKey::unscoped(id)
    }

    #[test]
    fn prefers_vram_warm_gpu_over_first_free() {
        // 2-GPU machine: GPU 0 holds Model A (VRAM), GPU 1 holds Model B (VRAM), both free.
        // A new Model B root must land on GPU 1 rather than GPU 0.
        let allocs = Allocations::new(2);
        let _hold = allocs.register(rk(10), 1);
        let mut claims = vec![None; 2];
        let affinity = GpuAffinity {
            vram_lanes: vec![1..2],
            other_vram_lanes: vec![0..1],
            ..Default::default()
        };

        let (lane, yielded) = allocs.lane_with_affinity(&rk(10), &mut claims, &affinity);
        assert!(yielded.is_empty());
        assert_eq!(lane, Lane::Held { lane: 1..2, new: true });
    }

    #[test]
    fn prefers_cold_gpu_over_evicting_other_warm_vram() {
        // 2-GPU machine: GPU 0 holds Model A (VRAM), GPU 1 is empty/cold, both free.
        // A new Model C root must land on GPU 1, preserving Model A warm on GPU 0.
        let allocs = Allocations::new(2);
        let _hold = allocs.register(rk(20), 1);
        let mut claims = vec![None; 2];
        let affinity = GpuAffinity {
            other_vram_lanes: vec![0..1],
            ..Default::default()
        };

        let (lane, yielded) = allocs.lane_with_affinity(&rk(20), &mut claims, &affinity);
        assert!(yielded.is_empty());
        assert_eq!(lane, Lane::Held { lane: 1..2, new: true });
    }

    #[test]
    fn prefers_host_ram_warm_gpu_over_other_vram_and_vram_over_ram() {
        // 2-GPU machine: GPU 0 holds Model B (Host RAM), GPU 1 holds Model A (VRAM).
        // Model B prefers GPU 0 over evicting GPU 1's VRAM.
        let allocs = Allocations::new(2);
        let _hold_b = allocs.register(rk(30), 1);
        let mut claims = vec![None; 2];
        let ram_affinity = GpuAffinity {
            ram_lanes: vec![0..1],
            other_vram_lanes: vec![1..2],
            ..Default::default()
        };
        let (lane, _) = allocs.lane_with_affinity(&rk(30), &mut claims, &ram_affinity);
        assert_eq!(lane, Lane::Held { lane: 0..1, new: true });

        // Reversed indices: GPU 0 holds Model A (VRAM), GPU 1 holds Model B (Host RAM).
        // Model B still prefers GPU 1.
        let allocs = Allocations::new(2);
        let _hold_b = allocs.register(rk(31), 1);
        let mut claims = vec![None; 2];
        let ram_affinity_gpu1 = GpuAffinity {
            ram_lanes: vec![1..2],
            other_vram_lanes: vec![0..1],
            ..Default::default()
        };
        let (lane, _) = allocs.lane_with_affinity(&rk(31), &mut claims, &ram_affinity_gpu1);
        assert_eq!(lane, Lane::Held { lane: 1..2, new: true });

        // GPU 0 holds Model B (Host RAM), GPU 1 holds Model B (VRAM): VRAM beats Host RAM.
        let allocs = Allocations::new(2);
        let _hold_b = allocs.register(rk(32), 1);
        let mut claims = vec![None; 2];
        let vram_vs_ram = GpuAffinity {
            vram_lanes: vec![1..2],
            ram_lanes: vec![0..1],
            ..Default::default()
        };
        let (lane, _) = allocs.lane_with_affinity(&rk(32), &mut claims, &vram_vs_ram);
        assert_eq!(lane, Lane::Held { lane: 1..2, new: true });
    }

    #[test]
    fn work_conserving_uses_free_gpu_when_warm_gpu_is_busy() {
        // 2-GPU machine: GPU 1 (warm for Model B) is busy with root 1's active call,
        // GPU 0 is free. Root 2 (Model B) must start immediately on GPU 0 rather than waiting.
        let allocs = Allocations::new(2);
        let _hold_1 = allocs.register(rk(1), 1);
        let _hold_2 = allocs.register(rk(2), 1);
        let mut claims = vec![None; 2];

        // Bind root 1 onto GPU 1 and hold an active call permit there.
        let gpu1_affinity = GpuAffinity { vram_lanes: vec![1..2], ..Default::default() };
        let (lane1, _) = allocs.lane_with_affinity(&rk(1), &mut claims, &gpu1_affinity);
        assert_eq!(lane1, Lane::Held { lane: 1..2, new: true });
        let _active_call = allocs.call(Some(&rk(1)), Some(&fk("fam-1")), 1..2, &claims).expect("call permit on gpu 1");

        // Root 2 also wants Model B (warm on busy GPU 1), but GPU 0 is free -> binds GPU 0 immediately.
        let (lane2, yielded) = allocs.lane_with_affinity(&rk(2), &mut claims, &gpu1_affinity);
        assert!(yielded.is_empty());
        assert_eq!(lane2, Lane::Held { lane: 0..1, new: true });
    }

    #[test]
    fn four_gpu_width_two_prefers_warm_or_cold_contiguous_lane() {
        // 4-GPU machine, width=2: 0..2 holds Model A (VRAM), 2..4 holds Model B (VRAM).
        // Model B must bind 2..4 instead of 0..2.
        let allocs = Allocations::new(4);
        let _hold_b = allocs.register(rk(40), 2);
        let mut claims = vec![None; 4];
        let affinity_b = GpuAffinity {
            vram_lanes: vec![2..4],
            other_vram_lanes: vec![0..2],
            ..Default::default()
        };
        let (lane, _) = allocs.lane_with_affinity(&rk(40), &mut claims, &affinity_b);
        assert_eq!(lane, Lane::Held { lane: 2..4, new: true });

        // 4-GPU machine, width=2: 0..2 holds Model A (VRAM), 2..4 is cold/empty.
        // Model C must bind 2..4 (0 overlap with Model A) instead of 0..2 or 1..3.
        let allocs = Allocations::new(4);
        let _hold_c = allocs.register(rk(41), 2);
        let mut claims = vec![None; 4];
        let affinity_c = GpuAffinity {
            other_vram_lanes: vec![0..2],
            ..Default::default()
        };
        let (lane, _) = allocs.lane_with_affinity(&rk(41), &mut claims, &affinity_c);
        assert_eq!(lane, Lane::Held { lane: 2..4, new: true });

        // Exact width-2 VRAM match on 2..4 beats partial 1-GPU VRAM overlap on 0..1.
        let allocs = Allocations::new(4);
        let _hold_exact = allocs.register(rk(42), 2);
        let mut claims = vec![None; 4];
        let partial_vs_exact = GpuAffinity {
            vram_lanes: vec![0..1, 2..4],
            ..Default::default()
        };
        let (lane, _) = allocs.lane_with_affinity(&rk(42), &mut claims, &partial_vs_exact);
        assert_eq!(lane, Lane::Held { lane: 2..4, new: true });
    }

    #[test]
    fn preserves_out_exclusion_claims_family_sharing_and_default_first_free() {
        // Default lane() without affinity picks first free GPU (0..1).
        let allocs = Allocations::new(2);
        let _hold = allocs.register(rk(50), 1);
        let mut claims = vec![None; 2];
        let (lane, _) = allocs.lane(&rk(50), &mut claims);
        assert_eq!(lane, Lane::Held { lane: 0..1, new: true });

        // Out-of-service warm GPU 1 is never bound; falls back to healthy free GPU 0.
        let allocs = Allocations::new(2);
        allocs.set_out(&[1], true);
        let _hold = allocs.register(rk(51), 1);
        let mut claims = vec![None; 2];
        let gpu1_warm = GpuAffinity { vram_lanes: vec![1..2], ..Default::default() };
        let (lane, _) = allocs.lane_with_affinity(&rk(51), &mut claims, &gpu1_warm);
        assert_eq!(lane, Lane::Held { lane: 0..1, new: true });

        // Claims from an older root on GPU 1 prevent a younger root from taking GPU 1 even if warm.
        let allocs = Allocations::new(2);
        let _hold_younger = allocs.register(rk(60), 1);
        let mut claims = vec![None, Some(rk(10))]; // older root 10 claimed GPU 1
        let (lane, _) = allocs.lane_with_affinity(&rk(60), &mut claims, &gpu1_warm);
        assert_eq!(lane, Lane::Held { lane: 0..1, new: true });

        // Family-child GPU sharing works inside an affinity-bound lane.
        let allocs = Allocations::new(2);
        let _hold_parent = allocs.register(rk(70), 1);
        let mut claims = vec![None; 2];
        let (lane, _) = allocs.lane_with_affinity(&rk(70), &mut claims, &gpu1_warm);
        assert_eq!(lane, Lane::Held { lane: 1..2, new: true });
        let parent_call = allocs.call(Some(&rk(70)), Some(&fk("fam-70")), 1..2, &claims).expect("parent permit");
        let child_call = allocs.call(Some(&rk(70)), Some(&fk("fam-70")), 1..2, &claims).expect("family child shares GPU 1");
        assert!(allocs.call(Some(&rk(70)), Some(&fk("other-fam")), 1..2, &claims).is_none());
        drop((child_call, parent_call));
    }

    #[test]
    fn prefers_cold_gpu_over_other_ram_and_other_ram_over_other_vram() {
        // GPU 0 holds another model in host RAM, GPU 1 is completely cold -> Model C picks GPU 1.
        let allocs = Allocations::new(2);
        let _hold = allocs.register(rk(80), 1);
        let mut claims = vec![None; 2];
        let other_ram = GpuAffinity {
            other_ram_lanes: vec![0..1],
            ..Default::default()
        };
        let (lane, _) = allocs.lane_with_affinity(&rk(80), &mut claims, &other_ram);
        assert_eq!(lane, Lane::Held { lane: 1..2, new: true });

        // GPU 0 holds another model in VRAM, GPU 1 holds another model in host RAM -> Model C picks GPU 1.
        let allocs = Allocations::new(2);
        let _hold = allocs.register(rk(81), 1);
        let mut claims = vec![None; 2];
        let vram_vs_other_ram = GpuAffinity {
            other_vram_lanes: vec![0..1],
            other_ram_lanes: vec![1..2],
            ..Default::default()
        };
        let (lane, _) = allocs.lane_with_affinity(&rk(81), &mut claims, &vram_vs_other_ram);
        assert_eq!(lane, Lane::Held { lane: 1..2, new: true });
    }

    #[test]
    fn overlapping_affinity_ranges_deduplicate_per_gpu_and_clamp_width() {
        // Duplicate/overlapping ranges on GPU 0 must count as 1 distinct GPU, not 3,
        // so 2 distinct warm GPUs on 2..4 win over duplicated GPU 0 entries.
        let allocs = Allocations::new(4);
        let _hold = allocs.register(rk(90), 2);
        let mut claims = vec![None; 4];
        let dup_vs_distinct = GpuAffinity {
            vram_lanes: vec![0..1, 0..1, 0..1, 2..3, 3..4],
            ..Default::default()
        };
        let (lane, _) = allocs.lane_with_affinity(&rk(90), &mut claims, &dup_vs_distinct);
        assert_eq!(lane, Lane::Held { lane: 2..4, new: true });

        // Requesting width > gpus.len() clamps safely to the machine width (0..2).
        let allocs = Allocations::new(2);
        let _hold_wide = allocs.register(rk(91), 4);
        let mut claims = vec![None; 2];
        let affinity = GpuAffinity { vram_lanes: vec![1..2], ..Default::default() };
        let (lane, _) = allocs.lane_with_affinity(&rk(91), &mut claims, &affinity);
        assert_eq!(lane, Lane::Held { lane: 0..2, new: true });
    }

    #[test]
    fn preserves_slurm_oldest_root_step_boundary_yielding_under_lane_with_affinity() {
        // 1. Younger holders between steps yield immediately to an older root's first step.
        let allocs = Allocations::new(2);
        let _hold_young_a = allocs.register(rk(20), 1);
        let _hold_young_b = allocs.register(rk(30), 1);
        let mut claims = vec![None; 2];
        assert_eq!(allocs.lane(&rk(20), &mut claims).0, Lane::Held { lane: 0..1, new: true });
        assert_eq!(allocs.lane(&rk(30), &mut claims).0, Lane::Held { lane: 1..2, new: true });

        let _hold_old = allocs.register(rk(10), 1);
        let affinity = GpuAffinity { vram_lanes: vec![1..2], ..Default::default() };
        let (lane, yielded) = allocs.lane_with_affinity(&rk(10), &mut claims, &affinity);
        assert_eq!(lane, Lane::Held { lane: 0..1, new: true });
        assert_eq!(yielded, vec![(rk(20), 0..1)]);

        // 2. When younger holders are actively calling, older root waits and claims the lane,
        // blocking the younger holder from starting a new step while allowing its in-flight family.
        let allocs = Allocations::new(2);
        let _hold_20 = allocs.register(rk(20), 1);
        let _hold_30 = allocs.register(rk(30), 1);
        let mut claims = vec![None; 2];
        assert_eq!(allocs.lane(&rk(20), &mut claims).0, Lane::Held { lane: 0..1, new: true });
        assert_eq!(allocs.lane(&rk(30), &mut claims).0, Lane::Held { lane: 1..2, new: true });
        let _call_20 = allocs.call(Some(&rk(20)), Some(&fk("fam-20")), 0..1, &claims).expect("call 20");
        let _call_30 = allocs.call(Some(&rk(30)), Some(&fk("fam-30")), 1..2, &claims).expect("call 30");

        let _hold_10 = allocs.register(rk(10), 1);
        let (lane, yielded) = allocs.lane_with_affinity(&rk(10), &mut claims, &affinity);
        assert!(yielded.is_empty());
        assert_eq!(
            lane,
            Lane::Waiting {
                behind: Some(rk(20)),
                blocker: Blocker::Request { root: rk(20), hint: false },
                new: true,
            }
        );
        assert_eq!(claims[0], Some(rk(10)));
        // Continuing family call on yielding root 20 still succeeds; a new non-continuing step is blocked.
        let cont = allocs.call(Some(&rk(20)), Some(&fk("fam-20")), 0..1, &claims);
        assert!(cont.is_some(), "in-flight family call must continue");
        drop((cont, _call_20));
        assert!(
            allocs.call(Some(&rk(20)), Some(&fk("fam-20-next")), 0..1, &claims).is_none(),
            "yielding younger holder must not start a new step while older root claims its GPU"
        );
    }

    #[test]
    fn soonest_finish_waits_for_warm_gpu_finishing_in_1500ms_instead_of_30s_cold_load() {
        // 2-GPU machine (e.g. 2x RTX PRO 6000 hibiki):
        // GPU 0 holds Model A warm in VRAM and finishes in 1.5 s; GPU 1 is free & cold (30 s load).
        // Root 2 (Model A) must wait for warm GPU 0 and claim ONLY GPU 0, leaving GPU 1 free for
        // another model (Root 3, Model B) in the same dispatch pass!
        let allocs = Allocations::new(2);
        let _hold_1 = allocs.register(rk(1), 1);
        let _hold_2 = allocs.register(rk(2), 1);
        let _hold_3 = allocs.register(rk(3), 1);
        let mut claims = vec![None; 2];

        // Bind root 1 onto GPU 0 with an active call.
        assert_eq!(allocs.lane(&rk(1), &mut claims).0, Lane::Held { lane: 0..1, new: true });
        let active_1 = allocs.call(Some(&rk(1)), Some(&fk("fam-1")), 0..1, &claims).expect("call on gpu 0");

        let affinity_a = GpuAffinity {
            vram_lanes: vec![0..1],
            busy_remaining_ms: BTreeMap::from([(0usize, 1_500u64)]),
            cold_load_ms: 30_000,
            ram_load_ms: 2_500,
            ..Default::default()
        };
        let (lane2, yielded) = allocs.lane_with_affinity(&rk(2), &mut claims, &affinity_a);
        assert!(yielded.is_empty());
        assert_eq!(
            lane2,
            Lane::Waiting {
                behind: Some(rk(1)),
                blocker: Blocker::Request { root: rk(1), hint: false },
                new: true,
            },
            "1.5 s wait on warm GPU 0 must beat 30 s cold load on free GPU 1"
        );
        assert_eq!(claims, vec![Some(rk(2)), None], "must claim only warm GPU 0, leaving GPU 1 open");
        assert!(allocs.told_due().is_some(), "soonest-finish wait must arm overrun recheck deadline");

        // Another model (Root 3, Model B) still uses free GPU 1 immediately in the same pass.
        let affinity_b = GpuAffinity {
            other_vram_lanes: vec![0..1],
            cold_load_ms: 30_000,
            ..Default::default()
        };
        let (lane3, _) = allocs.lane_with_affinity(&rk(3), &mut claims, &affinity_b);
        assert_eq!(lane3, Lane::Held { lane: 1..2, new: true });

        // Once root 1 finishes and releases GPU 0, root 2 binds warm GPU 0 immediately.
        drop(active_1);
        drop(_hold_1);
        let mut next_claims = vec![None; 2];
        let (lane2_now, _) = allocs.lane_with_affinity(&rk(2), &mut next_claims, &affinity_a);
        assert_eq!(lane2_now, Lane::Held { lane: 0..1, new: true });
    }

    #[test]
    fn soonest_finish_uses_free_gpu_immediately_when_busy_warm_takes_120s_or_unknown() {
        // 2-GPU machine: GPU 0 holds Model A warm in VRAM with 120 s remaining; GPU 1 is free & cold (30 s load).
        // 120 s >= 30 s -> Root 2 must immediately bind free GPU 1.
        let allocs = Allocations::new(2);
        let _hold_1 = allocs.register(rk(1), 1);
        let _hold_2 = allocs.register(rk(2), 1);
        let mut claims = vec![None; 2];
        assert_eq!(allocs.lane(&rk(1), &mut claims).0, Lane::Held { lane: 0..1, new: true });
        let _active_1 = allocs.call(Some(&rk(1)), Some(&fk("fam-1")), 0..1, &claims).expect("call on gpu 0");

        let affinity_slow = GpuAffinity {
            vram_lanes: vec![0..1],
            busy_remaining_ms: BTreeMap::from([(0usize, 120_000u64)]),
            cold_load_ms: 30_000,
            ram_load_ms: 2_500,
            ..Default::default()
        };
        let (lane2, _) = allocs.lane_with_affinity(&rk(2), &mut claims, &affinity_slow);
        assert_eq!(
            lane2,
            Lane::Held { lane: 1..2, new: true },
            "120 s remaining on warm GPU 0 must immediately fall back to free GPU 1"
        );

        // Unknown remaining time (absent from busy_remaining_ms) must also fall back immediately
        // so we never stall indefinitely on an untimed or overrun run.
        let allocs_unknown = Allocations::new(2);
        let _h1 = allocs_unknown.register(rk(1), 1);
        let _h2 = allocs_unknown.register(rk(2), 1);
        let mut claims_unknown = vec![None; 2];
        assert_eq!(allocs_unknown.lane(&rk(1), &mut claims_unknown).0, Lane::Held { lane: 0..1, new: true });
        let _c1 = allocs_unknown.call(Some(&rk(1)), Some(&fk("fam-1")), 0..1, &claims_unknown).expect("call");
        let affinity_unknown = GpuAffinity {
            vram_lanes: vec![0..1],
            busy_remaining_ms: BTreeMap::new(),
            cold_load_ms: 30_000,
            ..Default::default()
        };
        let (lane_u, _) = allocs_unknown.lane_with_affinity(&rk(2), &mut claims_unknown, &affinity_unknown);
        assert_eq!(
            lane_u,
            Lane::Held { lane: 1..2, new: true },
            "unknown remaining time must use free GPU 1 (work-conserving fallback)"
        );

        // Standalone call parity via should_wait_for_warm_lane:
        // GPU 0 busy (root 1), GPU 1 free.
        let allocs_standalone = Allocations::new(2);
        let _hs1 = allocs_standalone.register(rk(1), 1);
        let mut s_claims = vec![None; 2];
        assert_eq!(allocs_standalone.lane(&rk(1), &mut s_claims).0, Lane::Held { lane: 0..1, new: true });
        let _cs1 = allocs_standalone.call(Some(&rk(1)), Some(&fk("fam-1")), 0..1, &s_claims).expect("call");

        let mut standalone_claims = vec![None; 2];
        assert_eq!(
            allocs_standalone.should_wait_for_warm_lane(
                Some(&rk(99)),
                1,
                &(1..2),
                &mut standalone_claims,
                &affinity_slow,
            ),
            None,
            "standalone call with 120 s warm wait must not defer"
        );
        let affinity_fast = GpuAffinity {
            vram_lanes: vec![0..1],
            busy_remaining_ms: BTreeMap::from([(0usize, 1_500u64)]),
            cold_load_ms: 30_000,
            ..Default::default()
        };
        assert_eq!(
            allocs_standalone.should_wait_for_warm_lane(
                Some(&rk(99)),
                1,
                &(1..2),
                &mut standalone_claims,
                &affinity_fast,
            ),
            Some((0..1, 1_500)),
            "standalone call with 1.5 s warm wait must defer to warm GPU 0"
        );
        assert_eq!(standalone_claims, vec![Some(rk(99)), None]);

        // When candidate lane 1..2 is ALSO busy (no free GPU), should_wait_for_warm_lane returns
        // None so Tier 1 shared-GPU admission is never bypassed.
        let mut busy_claims = vec![None; 2];
        assert_eq!(
            allocs.should_wait_for_warm_lane(Some(&rk(99)), 1, &(1..2), &mut busy_claims, &affinity_fast),
            None,
            "busy candidate lane must never trigger soonest-finish deferral"
        );
    }

    #[test]
    fn interactive_request_jumps_ahead_of_queued_background_runs_and_yields_at_step_boundary() {
        // 1. Registered Interactive root (seq 50) outranks older Background holder (seq 10)
        //    when Background is between steps, taking the lane immediately.
        let allocs = Allocations::new(1);
        let _hold_bg = allocs.register_with_priority(rk(10), 1, RequestPriority::Background, 0);
        let _hold_bg_queued = allocs.register_with_priority(rk(20), 1, RequestPriority::Background, 0);
        let _hold_interactive = allocs.register_with_priority(rk(50), 1, RequestPriority::Interactive, 0);
        let mut claims = vec![None; 1];

        assert_eq!(allocs.lane(&rk(10), &mut claims).0, Lane::Held { lane: 0..1, new: true });
        // Interactive (seq 50) is offered before queued Background (seq 20) and displaces
        // between-step Background (seq 10) despite having a higher seq number.
        let (lane_int, yielded) = allocs.lane(&rk(50), &mut claims);
        assert_eq!(lane_int, Lane::Held { lane: 0..1, new: true });
        assert_eq!(yielded, vec![(rk(10), 0..1)]);
        // Queued Background (seq 20) must wait behind Interactive (seq 50).
        let (lane_bg2, _) = allocs.lane(&rk(20), &mut claims);
        assert_eq!(
            lane_bg2,
            Lane::Waiting {
                behind: Some(rk(50)),
                blocker: Blocker::Request { root: rk(50), hint: false },
                new: true,
            }
        );

        // 2. Standalone Interactive call (seq 99) waiting on a busy Background holder (seq 10)
        //    lets the in-flight call finish, blocks new Background steps, and claims ahead of
        //    queued Background (seq 20).
        let allocs = Allocations::new(1);
        let _hold_bg = allocs.register_with_priority(rk(10), 1, RequestPriority::Background, 0);
        let mut claims = vec![None; 1];
        assert_eq!(allocs.lane(&rk(10), &mut claims).0, Lane::Held { lane: 0..1, new: true });
        let bg_step = allocs.call(Some(&rk(10)), Some(&fk("bg-step-1")), 0..1, &claims).expect("bg step 1");

        // Interactive (seq 99) claims GPU 0 with Interactive priority.
        allocs.claim_with_priority(&rk(99), 1, RequestPriority::Interactive, &mut claims);
        assert_eq!(claims[0], Some(rk(99)));
        // Continuing family call of in-flight bg step 1 still succeeds (never aborts).
        let cont = allocs.call(Some(&rk(10)), Some(&fk("bg-step-1")), 0..1, &claims);
        assert!(cont.is_some(), "in-flight background step must finish cleanly");
        drop((cont, bg_step));
        // Background holder cannot start a new step while Interactive claims GPU 0.
        assert!(
            allocs.call(Some(&rk(10)), Some(&fk("bg-step-2")), 0..1, &claims).is_none(),
            "background holder must yield at step boundary for waiting interactive request"
        );
        // Standalone Interactive (seq 99) immediately takes GPU 0 once bg step 1 finishes!
        let (permit, yielded) =
            allocs.call_with_priority(Some(&rk(99)), None, 0..1, RequestPriority::Interactive, &claims);
        assert!(permit.is_some(), "interactive call must take GPU 0 at step boundary");
        assert_eq!(yielded, vec![(rk(10), 0..1)]);
    }

    #[test]
    fn tier1_shared_gpu_interactive_vlm_admission_and_strict_oom_safety() {
        let allocs = Allocations::new(1);
        let _hold_bg = allocs.register_with_priority(rk(10), 1, RequestPriority::Background, 0);
        let mut claims = vec![None; 1];
        assert_eq!(allocs.lane(&rk(10), &mut claims).0, Lane::Held { lane: 0..1, new: true });
        let _bg_call = allocs.call(Some(&rk(10)), Some(&fk("video-render")), 0..1, &claims).expect("bg call");

        // 1. Tight 16 GB consumer GPU -> strictly refused (OOM safety).
        let tight_16g = SharedVramHeadroom {
            gpu_total_bytes: Some(16 * GIB),
            live_free_bytes: Some(10 * GIB),
            reclaimable_varena_bytes: 2 * GIB,
            vlm_footprint_bytes: 20 * GIB,
            vlm_already_warm: false,
        };
        assert!(!tight_16g.sufficient());
        assert!(allocs.call_shared_interactive(&rk(50), 0, tight_16g).is_none());

        // 2. 96 GB GPU during peak VAE decode (only 8 GiB free + 4 GiB reclaimable < 24 GiB) -> refused.
        let peak_vae = SharedVramHeadroom {
            gpu_total_bytes: Some(96 * GIB),
            live_free_bytes: Some(8 * GIB),
            reclaimable_varena_bytes: 4 * GIB,
            vlm_footprint_bytes: 20 * GIB,
            vlm_already_warm: false,
        };
        assert!(!peak_vae.sufficient());
        assert!(allocs.call_shared_interactive(&rk(50), 0, peak_vae).is_none());

        // 3. Unknown live free VRAM -> refused conservatively.
        let unknown_free = SharedVramHeadroom {
            gpu_total_bytes: Some(96 * GIB),
            live_free_bytes: None,
            reclaimable_varena_bytes: 40 * GIB,
            vlm_footprint_bytes: 20 * GIB,
            vlm_already_warm: false,
        };
        assert!(!unknown_free.sufficient());
        assert!(allocs.call_shared_interactive(&rk(50), 0, unknown_free).is_none());

        // 4. 96 GB RTX PRO 6000 with 18 GiB live free + 12 GiB reclaimable varena slabs = 30 GiB >= 24 GiB -> admitted!
        let spacious = SharedVramHeadroom {
            gpu_total_bytes: Some(96 * GIB),
            live_free_bytes: Some(18 * GIB),
            reclaimable_varena_bytes: 12 * GIB,
            vlm_footprint_bytes: 20 * GIB,
            vlm_already_warm: false,
        };
        assert!(spacious.sufficient());
        let shared = allocs
            .call_shared_interactive(&rk(50), 0, spacious)
            .expect("Tier 1 shared-GPU interactive VLM must be admitted");
        assert!(allocs.holds(&rk(50)));
        assert!(allocs.holds(&rk(10)), "background render lease must remain intact");

        // 5. Max 1 concurrent interactive co-tenant per GPU: second VLM (seq 51) is refused.
        assert!(
            allocs.call_shared_interactive(&rk(51), 0, spacious).is_none(),
            "at most 1 concurrent interactive co-tenant per GPU"
        );
        // Upkeep cannot tear down executors while shared interactive co-tenant is active.
        assert!(allocs.upkeep(0..1).is_none());

        // 6. Dropping the shared interactive permit clears only the co-tenant, never the background render.
        drop(shared);
        assert!(!allocs.holds(&rk(50)));
        assert!(allocs.holds(&rk(10)), "background render must stay active after interactive co-tenant finishes");
        assert!(allocs.free_devices().is_empty(), "GPU 0 is still held by background render");
    }

    #[test]
    fn multi_gpu_llm_prefers_high_gpu_and_diffusion_avoids_conflicting_llm_lane() {
        // 1. Cold 2-GPU host: standalone LLM (`prefer_high_gpu = true`) lands on GPU 1, while
        //    diffusion (`prefer_high_gpu = false`) lands on GPU 0.
        let allocs = Allocations::new(2);
        let _hold_llm = allocs.register(rk(101), 1);
        let mut claims = vec![None; 2];
        let llm_cold = GpuAffinity {
            prefer_high_gpu: true,
            ..Default::default()
        };
        assert_eq!(
            allocs.lane_with_affinity(&rk(101), &mut claims, &llm_cold).0,
            Lane::Held { lane: 1..2, new: true }
        );
        allocs.release(&rk(101));

        let _hold_diff = allocs.register(rk(102), 1);
        let mut claims = vec![None; 2];
        let diff_cold = GpuAffinity::default();
        assert_eq!(
            allocs.lane_with_affinity(&rk(102), &mut claims, &diff_cold).0,
            Lane::Held { lane: 0..1, new: true }
        );
        allocs.release(&rk(102));

        // 2. GPU 0 holds diffusion A (VRAM) + diffusion B (Host RAM) in `cozy-runtime`; GPU 1
        //    holds `qwen4/ask` (VRAM) in conflicting standalone `cozy-llama`. A new diffusion model
        //    C must stay on GPU 0 instead of evicting `qwen4/ask` on GPU 1 even though GPU 0 has
        //    `other_ram_lanes`.
        let _hold_diff_c = allocs.register(rk(103), 1);
        let mut claims = vec![None; 2];
        let diff_c = GpuAffinity {
            other_vram_lanes: vec![0..1, 1..2],
            other_ram_lanes: vec![0..1],
            conflicting_executor_lanes: vec![1..2],
            ..Default::default()
        };
        assert_eq!(
            allocs.lane_with_affinity(&rk(103), &mut claims, &diff_c).0,
            Lane::Held { lane: 0..1, new: true }
        );
        allocs.release(&rk(103));

        // 3. Ping-pong recovery: GPU 0 holds diffusion A (VRAM, conflicting for LLM) plus a
        //    demoted LLM in Host RAM; GPU 1 is empty. Incoming LLM picks empty GPU 1 instead of
        //    re-evicting diffusion A on GPU 0.
        let _hold_llm_recover = allocs.register(rk(104), 1);
        let mut claims = vec![None; 2];
        let llm_recover = GpuAffinity {
            ram_lanes: vec![0..1],
            other_vram_lanes: vec![0..1],
            conflicting_executor_lanes: vec![0..1],
            prefer_high_gpu: true,
            ..Default::default()
        };
        assert_eq!(
            allocs.lane_with_affinity(&rk(104), &mut claims, &llm_recover).0,
            Lane::Held { lane: 1..2, new: true }
        );
        allocs.release(&rk(104));
    }

    #[test]
    fn devices_held_reports_root_lane_standalone_call_and_shared_interactive() {
        let allocs = Allocations::new(4);
        assert!(allocs.devices_held(&rk(1)).is_empty());

        // Registered multi-GPU root lane on GPUs 0..2.
        let _hold_root = allocs.register(rk(1), 2);
        let mut claims = vec![None; 4];
        let (lane, _) = allocs.lane(&rk(1), &mut claims);
        assert_eq!(lane, Lane::Held { lane: 0..2, new: true });
        assert_eq!(allocs.devices_held(&rk(1)), vec![0, 1]);

        // Standalone single-GPU call on GPU 2.
        let (permit_standalone, _) =
            allocs.call_with_priority(Some(&rk(2)), None, 2..3, RequestPriority::Background, &claims);
        assert!(permit_standalone.is_some());
        assert_eq!(allocs.devices_held(&rk(2)), vec![2]);

        // Tier 1 shared interactive co-tenant on busy 1-GPU render (GPU 2) is admitted, while
        // multi-GPU gang GPU 0 rejects Tier 1 (SC-7, Owner decision 2026-12-18) and accepts Tier 2
        // step-boundary yielded co-tenancy instead.
        let spacious = SharedVramHeadroom {
            gpu_total_bytes: Some(80 * GIB),
            live_free_bytes: Some(32 * GIB),
            reclaimable_varena_bytes: 0,
            vlm_footprint_bytes: 20 * GIB,
            vlm_already_warm: false,
        };
        assert!(allocs.call_shared_interactive(&rk(3), 0, spacious).is_none());
        let permit_shared = allocs.call_shared_interactive(&rk(3), 2, spacious);
        assert!(permit_shared.is_some());
        assert_eq!(allocs.devices_held(&rk(3)), vec![2]);

        let permit_yielded = allocs.call_yielded_interactive(&rk(4), 0);
        assert!(permit_yielded.is_some());
        assert_eq!(allocs.devices_held(&rk(4)), vec![0]);

        // Unassigned queued request holds no GPUs.
        assert!(allocs.devices_held(&rk(99)).is_empty());

        // Dropping permits and releasing the root clears held devices.
        drop(permit_yielded);
        assert!(allocs.devices_held(&rk(4)).is_empty());
        drop(permit_shared);
        assert!(allocs.devices_held(&rk(3)).is_empty());
        drop(permit_standalone);
        assert!(allocs.devices_held(&rk(2)).is_empty());
        allocs.release(&rk(1));
        assert!(allocs.devices_held(&rk(1)).is_empty());
    }

    #[test]
    fn device_states_reports_tier2_yielded_interactive_gpu_as_busy_and_held() {
        let allocs = Allocations::new(2);
        let _hold_bg = allocs.register(rk(1), 1);
        let mut claims = vec![None; 2];
        let (lane, _) = allocs.lane(&rk(1), &mut claims);
        assert_eq!(lane, Lane::Held { lane: 0..1, new: true });
        let bg_call = allocs
            .call(Some(&rk(1)), Some(&fk("bg-1")), 0..1, &claims)
            .expect("background call permit");

        // Admit Tier 2 step-yielded interactive VLM on GPU 0.
        let yielded_permit = allocs
            .call_yielded_interactive(&rk(2), 0)
            .expect("tier2 yielded interactive permit");
        assert_eq!(
            allocs.device_states(),
            vec![(false, true, Some(rk(1))), (false, false, None)]
        );
        assert_eq!(allocs.free_devices(), vec![1]);

        // Even if the paused background render releases its lane and drops its call permit while
        // the Tier 2 interactive VLM is still running, `device_states()` MUST still report GPU 0
        // as busy and held by the Tier 2 interactive root (never idle/unheld!).
        allocs.release(&rk(1));
        drop(bg_call);
        assert_eq!(
            allocs.device_states(),
            vec![(false, true, Some(rk(2))), (false, false, None)],
            "Tier 2 yielded_interactive GPU must be reported as busy and held by the interactive root"
        );
        assert_eq!(allocs.free_devices(), vec![1]);
        assert!(allocs.holds(&rk(2)));
        assert_eq!(allocs.devices_held(&rk(2)), vec![0]);

        // Dropping the Tier 2 permit returns GPU 0 to idle across both `device_states()` and
        // `free_devices()`.
        drop(yielded_permit);
        assert_eq!(
            allocs.device_states(),
            vec![(false, false, None), (false, false, None)]
        );
        assert_eq!(allocs.free_devices(), vec![0, 1]);
    }
}
