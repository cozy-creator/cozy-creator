//! Unified GPU queue planner (`plan_queue`), scaling model, bounded warm-coalescing, and
//! priority/preemption-aware multi-GPU gang placement shared identically by Calcifer quoting and
//! `Engine::NodeScheduler` (`cl-1443`).
use crate::machine as v1;

use super::{
    later, plus, sooner,
    width::{
        AutoWidthInput, DEFAULT_TE_RECLAIM_PENALTY_MS, TePoolPolicy, best_contiguous_range,
        max_auto_width_for_interconnect, sanitize_ulysses_degrees, select_auto_width_with_policy,
    },
};

/// Maximum consecutive same-model jobs coalesced into one turn while another model waits.
pub const MAX_COALESCE_BATCH: usize = 4;
/// Maximum consecutive interactive overtakes while background work waits before a waiting
/// background job is guaranteed the next slot (`cl-1443` / `cl-1445`).
pub const MAX_INTERACTIVE_CONSECUTIVE: usize = 4;

/// One root's work. A time `None` is unknown: nothing measured relates to it.
#[derive(Clone, Debug)]
pub struct Job {
    /// The widths it runs at, smallest first; none: it holds no GPU.
    pub widths: Vec<u32>,
    /// Its time on one GPU, ms.
    pub one_ms: Option<f64>,
    pub scaling: Scaling,
    /// The soonest it can start, ms from now: when its preparation ends, and what it reads is made.
    pub ready_ms: Option<f64>,
    /// It runs: its width and the ms it has left.
    pub running: Option<(u32, Option<f64>)>,
}

impl Job {
    pub fn ms(&self, width: u32) -> Option<f64> {
        self.one_ms.map(|ms| ms * self.scaling.at(width))
    }
}

/// How a job goes faster with GPUs: the share of it that doesn't.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Scaling {
    pub serial: f64,
}

impl Scaling {
    /// Until two widths have run: 2 GPUs near 1.8x, 4 near 3x, about what fast-linked cards do.
    pub const PRIOR: Scaling = Scaling { serial: 0.1 };

    /// Interconnect-calibrated default scaling prior when no measured multi-width runs or
    /// hardware `KNOWN` rows exist yet.
    pub fn for_interconnect(interconnect: v1::InterconnectClass) -> Self {
        match interconnect {
            v1::InterconnectClass::NvSwitchFull => Self { serial: 0.10 },
            v1::InterconnectClass::NvLinkIslands { .. } => Self { serial: 0.16 },
            v1::InterconnectClass::PcieFast => Self { serial: 0.22 },
            v1::InterconnectClass::PcieSlow => Self { serial: 0.32 },
        }
    }

    /// From its times at two widths. Allows `serial > 1.0` so measured multi-GPU slowdowns
    /// are represented honestly instead of clamping to a 1.0 tie (`cr-396` UL-9).
    pub fn of((a, at_a): (u32, f64), (b, at_b): (u32, f64)) -> Self {
        let (a, b, r) = (f64::from(a), f64::from(b), at_a / at_b);
        let under = (1.0 - 1.0 / a) - r * (1.0 - 1.0 / b);
        match under.abs() > f64::EPSILON && a != b {
            true => {
                let s = (r / b - 1.0 / a) / under;
                if s.is_finite() {
                    Scaling { serial: s.clamp(0.0, 4.0) }
                } else {
                    Self::PRIOR
                }
            }
            false => Self::PRIOR,
        }
    }

    pub fn at(self, width: u32) -> f64 {
        self.serial + (1.0 - self.serial) / f64::from(width.max(1))
    }
}

/// Where a job goes.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Placed {
    pub width: u32,
    /// When it starts and ends, ms from now. None: unknown, as its own time is, or that of work it waits for.
    pub start_ms: Option<f64>,
    pub finish_ms: Option<f64>,
    /// Waiting jobs that start before it.
    pub position: usize,
}

/// Per-GPU state input to the unified [`plan_queue`] estimator (`cl-1443`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GpuPlanState {
    pub ordinal: usize,
    /// When this GPU becomes free (ms from now). `None`: untimed active work or out of service.
    pub free_ms: Option<f64>,
    /// True when this GPU is currently `Out(Evidence)` and excluded from placement.
    pub out_of_service: bool,
    /// True when this GPU can admit a 0 ms Tier 1 interactive co-resident call.
    pub tier1_capable: bool,
    /// Estimated Tier 2 cooperative step-boundary yield latency (ms) when preempting this GPU.
    pub tier2_yield_eta_ms: Option<u64>,
    /// Model/function keys currently warm in VRAM on this GPU.
    pub warm_keys: Vec<String>,
}

impl GpuPlanState {
    pub fn idle(ordinal: usize) -> Self {
        Self {
            ordinal,
            free_ms: Some(0.0),
            out_of_service: false,
            tier1_capable: false,
            tier2_yield_eta_ms: None,
            warm_keys: Vec::new(),
        }
    }
}

/// Machine topology & scheduling policy input to [`plan_queue`] (`cl-1443`).
#[derive(Clone, Debug, PartialEq)]
pub struct PlanTopology {
    pub interconnect: v1::InterconnectClass,
    pub max_coalesce_batch: usize,
    pub max_interactive_consecutive: usize,
    /// Prior consecutive interactive overtakes already committed before this planning pass.
    pub prior_interactive_overtakes: usize,
    /// When `true`, `gpu_states[d].free_ms` already reflects currently running jobs' occupancy.
    pub gpu_states_preseeded: bool,
}

impl Default for PlanTopology {
    fn default() -> Self {
        Self {
            interconnect: v1::InterconnectClass::PcieFast,
            max_coalesce_batch: MAX_COALESCE_BATCH,
            max_interactive_consecutive: MAX_INTERACTIVE_CONSECUTIVE,
            prior_interactive_overtakes: 0,
            gpu_states_preseeded: false,
        }
    }
}

/// One queued or running job input to [`plan_queue`] (`cl-1443`).
#[derive(Clone, Debug)]
pub struct PlanQueueJob {
    pub job: Job,
    pub priority: v1::RequestPriority,
    pub model_key: Option<String>,
    pub workload_tokens: usize,
}

impl PlanQueueJob {
    pub fn new(job: Job) -> Self {
        Self {
            job,
            priority: v1::RequestPriority::Background,
            model_key: None,
            workload_tokens: 0,
        }
    }
}

/// Unified placement result returned by [`plan_queue`] (`cl-1443`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PlannedPlacement {
    pub placed: Placed,
    /// Physical GPU ordinals assigned to this job.
    pub gpus: Vec<usize>,
    /// True if placed via Tier 1 co-residency or Tier 2 step-boundary yield preemption.
    pub preempted: bool,
}

/// When a GPU is free, ms from now. None: it is held by work of unknown length.
#[derive(Clone, Copy, Debug)]
struct Gpu {
    free_ms: Option<f64>,
}

/// Basic time-only GPU packing helper (`busy_ms` / download drain estimates).
pub fn pack(gpus: usize, jobs: &[Job]) -> Vec<Placed> {
    let mut free = vec![Gpu { free_ms: Some(0.0) }; gpus];
    let mut placed = vec![Placed::default(); jobs.len()];
    for (at, job) in jobs.iter().enumerate() {
        if let Some((width, left)) = job.running {
            let width = width.min(gpus as u32);
            take(&mut free, width, Some(0.0), left);
            placed[at] = Placed { width, start_ms: Some(0.0), finish_ms: left, position: 0 };
        }
    }
    let mut waiting: Vec<usize> = (0..jobs.len()).filter(|&at| jobs[at].running.is_none()).collect();
    waiting.sort_by(|&a, &b| sooner(jobs[a].ready_ms, jobs[b].ready_ms).then(a.cmp(&b)));
    for (position, &at) in waiting.iter().enumerate() {
        placed[at] = Placed { position, ..place(&mut free, &jobs[at]) };
    }
    placed
}

/// Single unified queue planner replacing `pack_warm_coalescing`, `pack_auto`, and
/// `pack_auto_on_devices` (`cl-1443`, `cl-1445`). Called identically by Calcifer quoting and
/// `Engine::NodeScheduler` so both agree on priorities, Tier 0/1/2 interactive preemption,
/// bounded warm coalescing, Ulysses widths, and physical GPU placement.
pub fn plan_queue(
    jobs: &[PlanQueueJob],
    gpu_states: &[GpuPlanState],
    topology: &PlanTopology,
) -> Vec<PlannedPlacement> {
    let gpus = gpu_states.len();
    if jobs.is_empty() {
        return Vec::new();
    }
    if gpus == 0 {
        return pack(0, &jobs.iter().map(|j| j.job.clone()).collect::<Vec<_>>())
            .into_iter()
            .map(|placed| PlannedPlacement {
                placed,
                gpus: Vec::new(),
                preempted: false,
            })
            .collect();
    }

    let max_coalesce_batch = topology.max_coalesce_batch.max(1);
    let max_interactive_consecutive = topology.max_interactive_consecutive.max(1);
    let out_of_service: Vec<bool> = gpu_states.iter().map(|g| g.out_of_service).collect();
    let mut free: Vec<Option<f64>> = gpu_states
        .iter()
        .map(|g| if g.out_of_service { None } else { g.free_ms })
        .collect();
    let max_cap = max_auto_width_for_interconnect(topology.interconnect, gpus).min(gpus as u32);
    let empty_policy = TePoolPolicy::resolve(gpus, max_cap, &[], &[], DEFAULT_TE_RECLAIM_PENALTY_MS);

    let mut out = vec![PlannedPlacement::default(); jobs.len()];
    let mut active_key: Option<&str> = None;
    let mut active_served: usize = 0;

    for (at, item) in jobs.iter().enumerate() {
        if let Some((width, left)) = item.job.running {
            let width = width.min(gpus as u32);
            let mut assigned = Vec::new();
            if !topology.gpu_states_preseeded && width > 0 {
                if let Some(sel) = best_contiguous_range(
                    &free,
                    &out_of_service,
                    &empty_policy,
                    Some(0.0),
                    width,
                    false,
                ) {
                    for d in sel.start..sel.start + width as usize {
                        free[d] = left;
                        assigned.push(gpu_states[d].ordinal);
                    }
                }
            }
            out[at] = PlannedPlacement {
                placed: Placed { width, start_ms: Some(0.0), finish_ms: left, position: 0 },
                gpus: assigned,
                preempted: false,
            };
            if gpus == 1 {
                if let Some(k) = item.model_key.as_deref() {
                    active_key = Some(k);
                    active_served = active_served.saturating_add(1);
                }
            }
        }
    }

    let mut remaining: Vec<usize> = (0..jobs.len())
        .filter(|&at| jobs[at].job.running.is_none())
        .collect();
    remaining.sort_by(|&a, &b| {
        sooner(jobs[a].job.ready_ms, jobs[b].job.ready_ms).then(a.cmp(&b))
    });

    let mut interactive_consecutive = topology.prior_interactive_overtakes;
    let mut position = 0usize;

    while !remaining.is_empty() {
        let has_waiting_non_interactive = remaining
            .iter()
            .any(|&idx| !jobs[idx].priority.is_interactive());

        // Fairness invariant (`cl-1445`): recheck interactive overtake budget BEFORE EVERY
        // committed start so committing a 4th overtake immediately hands the next slot to
        // waiting background work (never allowing 5 overtakes when max = 4).
        let pick_pos = if interactive_consecutive >= max_interactive_consecutive
            && has_waiting_non_interactive
        {
            pick_next_non_interactive(
                &remaining,
                jobs,
                &free,
                gpus,
                active_key,
                active_served,
                max_coalesce_batch,
            )
            .unwrap_or(0)
        } else if let Some(int_pos) = remaining.iter().position(|&idx| {
            jobs[idx].priority.is_interactive() && is_ready_now(&jobs[idx].job, &free)
        }) {
            int_pos
        } else if let Some(int_pos) = remaining
            .iter()
            .position(|&idx| jobs[idx].priority.is_interactive())
        {
            // Only let a future-ready interactive job ahead if no earlier ready job can run now,
            // or if it is already the earliest ready job.
            if int_pos == 0 {
                0
            } else {
                pick_next_non_interactive(
                    &remaining,
                    jobs,
                    &free,
                    gpus,
                    active_key,
                    active_served,
                    max_coalesce_batch,
                )
                .unwrap_or(0)
            }
        } else {
            pick_next_non_interactive(
                &remaining,
                jobs,
                &free,
                gpus,
                active_key,
                active_served,
                max_coalesce_batch,
            )
            .unwrap_or(0)
        };

        let at = remaining.remove(pick_pos);
        let item = &jobs[at];
        let is_interactive = item.priority.is_interactive();

        let placement = if gpus == 1 {
            place_single_gpu(item, &mut free[0], &gpu_states[0], position)
        } else {
            let ready_depth = 1 + remaining
                .iter()
                .filter(|&&idx| {
                    !jobs[idx].job.widths.is_empty()
                        && match (jobs[idx].job.ready_ms, item.job.ready_ms) {
                            (Some(r), Some(t)) => r <= t + 1_000.0,
                            _ => false,
                        }
                })
                .count();
            place_multi_gpu(
                item,
                &mut free,
                gpu_states,
                &out_of_service,
                topology.interconnect,
                max_cap,
                ready_depth,
                position,
            )
        };

        out[at] = placement;
        position += 1;

        if is_interactive {
            let still_has_bg = remaining
                .iter()
                .any(|&idx| !jobs[idx].priority.is_interactive());
            interactive_consecutive = if still_has_bg || has_waiting_non_interactive {
                interactive_consecutive.saturating_add(1)
            } else {
                0
            };
        } else {
            interactive_consecutive = 0;
            let next_key = item.model_key.as_deref();
            if next_key.is_some() && next_key == active_key {
                active_served = active_served.saturating_add(1);
            } else {
                active_key = next_key;
                active_served = usize::from(next_key.is_some());
            }
        }
    }

    out
}

fn is_ready_now(job: &Job, free: &[Option<f64>]) -> bool {
    let earliest_free = free
        .iter()
        .copied()
        .min_by(|a, b| sooner(*a, *b))
        .flatten();
    match (job.ready_ms, earliest_free) {
        (Some(r), Some(f)) => r <= f,
        (Some(_), None) => true,
        _ => false,
    }
}

fn pick_next_non_interactive(
    remaining: &[usize],
    jobs: &[PlanQueueJob],
    free: &[Option<f64>],
    gpus: usize,
    active_key: Option<&str>,
    active_served: usize,
    max_coalesce_batch: usize,
) -> Option<usize> {
    // Prefer Background (normal) over Speculative whenever any Background job waits.
    let highest_non_interactive_prio = remaining
        .iter()
        .filter(|&&idx| !jobs[idx].priority.is_interactive())
        .map(|&idx| jobs[idx].priority)
        .max()?;

    if gpus == 1 {
        let gpu_free_ms = free[0];
        let is_ready = |idx: usize| match (jobs[idx].job.ready_ms, gpu_free_ms) {
            (Some(r), Some(f)) => r <= f,
            (Some(_), None) => true,
            _ => false,
        };
        if let Some(turn_key) = active_key {
            let has_other = remaining.iter().any(|&idx| {
                jobs[idx].priority == highest_non_interactive_prio
                    && jobs[idx].model_key.as_deref() != Some(turn_key)
            });
            if !has_other || active_served < max_coalesce_batch {
                if let Some(pos) = remaining.iter().position(|&idx| {
                    jobs[idx].priority == highest_non_interactive_prio
                        && jobs[idx].model_key.as_deref() == Some(turn_key)
                        && is_ready(idx)
                }) {
                    return Some(pos);
                }
            } else if let Some(pos) = remaining.iter().position(|&idx| {
                jobs[idx].priority == highest_non_interactive_prio
                    && jobs[idx].model_key.as_deref() != Some(turn_key)
                    && is_ready(idx)
            }) {
                return Some(pos);
            }
        }
    }

    remaining
        .iter()
        .position(|&idx| jobs[idx].priority == highest_non_interactive_prio)
}

fn place_single_gpu(
    item: &PlanQueueJob,
    gpu_free: &mut Option<f64>,
    state: &GpuPlanState,
    position: usize,
) -> PlannedPlacement {
    let job = &item.job;
    if job.widths.is_empty() || state.out_of_service {
        return PlannedPlacement {
            placed: Placed {
                width: 0,
                start_ms: job.ready_ms,
                finish_ms: plus(job.ready_ms, job.ms(1)),
                position,
            },
            gpus: Vec::new(),
            preempted: false,
        };
    }

    // Tier 1 / Tier 2 interactive preemption latency modeling (`cl-1443`):
    // when GPU 0 is busy past `job.ready_ms`, an `Interactive` call can co-reside at 0 ms wait
    // (`tier1_capable`) or pause a yieldable render in `tier2_yield_eta_ms` (~0.5–2.5s)!
    let busy_beyond_ready = match (*gpu_free, job.ready_ms) {
        (Some(f), Some(r)) => f > r,
        (None, Some(_)) => true,
        _ => false,
    };
    if item.priority.is_interactive() && busy_beyond_ready {
        let ms = job.ms(1);
        if state.tier1_capable {
            let start_ms = job.ready_ms;
            let finish_ms = plus(start_ms, ms);
            return PlannedPlacement {
                placed: Placed { width: 1, start_ms, finish_ms, position },
                gpus: vec![state.ordinal],
                preempted: true,
            };
        }
        if let Some(eta_ms) = state.tier2_yield_eta_ms {
            let preempt_start = later(job.ready_ms, Some(eta_ms as f64));
            let natural_start = later(job.ready_ms, *gpu_free);
            if sooner(preempt_start, natural_start).is_lt() {
                let finish_ms = plus(preempt_start, ms);
                // Account for the interactive pause extending the yielded background job.
                if let (Some(prev_end), Some(run_ms)) = (*gpu_free, ms) {
                    *gpu_free = Some(prev_end + run_ms + eta_ms as f64);
                }
                return PlannedPlacement {
                    placed: Placed { width: 1, start_ms: preempt_start, finish_ms, position },
                    gpus: vec![state.ordinal],
                    preempted: true,
                };
            }
        }
    }

    let ms = job.ms(1);
    let start_ms = later(job.ready_ms, *gpu_free);
    let finish_ms = plus(start_ms, ms);
    *gpu_free = finish_ms;
    PlannedPlacement {
        placed: Placed { width: 1, start_ms, finish_ms, position },
        gpus: vec![state.ordinal],
        preempted: false,
    }
}

#[allow(clippy::too_many_arguments)]
fn place_multi_gpu(
    item: &PlanQueueJob,
    free: &mut [Option<f64>],
    gpu_states: &[GpuPlanState],
    out_of_service: &[bool],
    interconnect: v1::InterconnectClass,
    max_cap: u32,
    ready_depth: usize,
    position: usize,
) -> PlannedPlacement {
    let gpus = free.len();
    let job = &item.job;
    if job.widths.is_empty() {
        return PlannedPlacement {
            placed: Placed {
                width: 0,
                start_ms: job.ready_ms,
                finish_ms: plus(job.ready_ms, job.ms(1)),
                position,
            },
            gpus: Vec::new(),
            preempted: false,
        };
    }

    // For Interactive 1-GPU requests: check Tier 0 free GPU first, else Tier 1 (0 ms co-residency),
    // else Tier 2 (cooperative yield on highest yieldable ordinal `N-1`).
    if item.priority.is_interactive() && job.widths == [1] {
        let has_free_now = (0..gpus).any(|d| {
            !out_of_service[d]
                && matches!((free[d], job.ready_ms), (Some(f), Some(r)) if f <= r)
        });
        if !has_free_now {
            let ms = job.ms(1);
            // Tier 1: prefer highest-ordinal warm `tier1_capable` GPU.
            if let Some(d) = (0..gpus)
                .rev()
                .find(|&d| !out_of_service[d] && gpu_states[d].tier1_capable)
            {
                let start_ms = job.ready_ms;
                return PlannedPlacement {
                    placed: Placed { width: 1, start_ms, finish_ms: plus(start_ms, ms), position },
                    gpus: vec![gpu_states[d].ordinal],
                    preempted: true,
                };
            }
            // Tier 2: pick lowest-ETA yieldable GPU (breaking ties by highest ordinal `N-1`).
            if let Some((d, eta_ms)) = (0..gpus)
                .filter(|&d| !out_of_service[d])
                .filter_map(|d| gpu_states[d].tier2_yield_eta_ms.map(|eta| (d, eta)))
                .min_by_key(|&(d, eta)| (eta, std::cmp::Reverse(d)))
            {
                let preempt_start = later(job.ready_ms, Some(eta_ms as f64));
                let earliest_natural = (0..gpus)
                    .filter(|&i| !out_of_service[i])
                    .map(|i| later(job.ready_ms, free[i]))
                    .min_by(|a, b| sooner(*a, *b))
                    .flatten();
                if sooner(preempt_start, earliest_natural).is_lt() {
                    let finish_ms = plus(preempt_start, ms);
                    if let (Some(prev_end), Some(run_ms)) = (free[d], ms) {
                        free[d] = Some(prev_end + run_ms + eta_ms as f64);
                    }
                    return PlannedPlacement {
                        placed: Placed { width: 1, start_ms: preempt_start, finish_ms, position },
                        gpus: vec![gpu_states[d].ordinal],
                        preempted: true,
                    };
                }
            }
        }
    }

    let sanitized = sanitize_ulysses_degrees(&job.widths, max_cap);
    let policy = TePoolPolicy::resolve(gpus, max_cap, &sanitized, &[], DEFAULT_TE_RECLAIM_PENALTY_MS);

    let selection: Option<(u32, Vec<usize>, Option<f64>)> = if job.widths.len() > 1 {
        let input = AutoWidthInput {
            supported_degrees: &job.widths,
            workload_tokens: item.workload_tokens,
            one_gpu_ms: job.one_ms,
            scaling: Some(job.scaling),
            interconnect,
            total_gpus: gpus,
            dedicated_te_gpus: &[],
            ready_queue_depth: ready_depth.max(1),
            te_reclaim_penalty_ms: DEFAULT_TE_RECLAIM_PENALTY_MS,
            gpu_free_ms: free,
            ready_ms: job.ready_ms,
            min_tokens_nvlink: 0,
            min_tokens_pcie: 0,
        };
        if let Some((width, sel)) =
            select_auto_width_with_policy(&input, free, out_of_service, &sanitized, &policy)
        {
            // On NvSwitchFull, if an arbitrary non-contiguous set of `width` GPUs is free sooner
            // than the best contiguous range, Option B on-first-use NCCL communicators allow it!
            let contiguous_indices: Vec<usize> = (sel.start..sel.start + width as usize).collect();
            if interconnect == v1::InterconnectClass::NvSwitchFull {
                if let Some((arb_indices, arb_start)) =
                    best_arbitrary_gpu_set(free, out_of_service, job.ready_ms, width as usize)
                {
                    if sooner(arb_start, sel.raw_start_ms).is_lt() {
                        Some((width, arb_indices, arb_start))
                    } else {
                        Some((width, contiguous_indices, sel.raw_start_ms))
                    }
                } else {
                    Some((width, contiguous_indices, sel.raw_start_ms))
                }
            } else {
                Some((width, contiguous_indices, sel.raw_start_ms))
            }
        } else {
            None
        }
    } else {
        job.widths
            .first()
            .copied()
            .filter(|&w| w > 0 && w as usize <= gpus)
            .and_then(|w| {
                // For 1-GPU Interactive jobs with free GPUs, prefer highest ordinal (`N-1`).
                if w == 1 && item.priority.is_interactive() {
                    if let Some((idx, start)) = (0..gpus)
                        .rev()
                        .filter(|&d| !out_of_service[d])
                        .map(|d| (d, later(job.ready_ms, free[d])))
                        .min_by(|(da, sa), (db, sb)| sooner(*sa, *sb).then_with(|| db.cmp(da)))
                    {
                        return Some((1, vec![idx], start));
                    }
                }
                if interconnect == v1::InterconnectClass::NvSwitchFull {
                    best_arbitrary_gpu_set(free, out_of_service, job.ready_ms, w as usize)
                        .map(|(idxs, start)| (w, idxs, start))
                } else {
                    best_contiguous_range(free, out_of_service, &policy, job.ready_ms, w, true)
                        .map(|sel| {
                            (
                                w,
                                (sel.start..sel.start + w as usize).collect(),
                                sel.raw_start_ms,
                            )
                        })
                        .or_else(|| {
                            best_arbitrary_gpu_set(free, out_of_service, job.ready_ms, w as usize)
                                .map(|(idxs, start)| (w, idxs, start))
                        })
                }
            })
    };

    if let Some((width, indices, start_ms)) = selection {
        let ms = job.ms(width);
        let finish_ms = plus(start_ms, ms);
        let mut ordinals = Vec::with_capacity(indices.len());
        for d in indices {
            free[d] = finish_ms;
            ordinals.push(gpu_states[d].ordinal);
        }
        PlannedPlacement {
            placed: Placed { width, start_ms, finish_ms, position },
            gpus: ordinals,
            preempted: false,
        }
    } else {
        PlannedPlacement {
            placed: Placed {
                width: 0,
                start_ms: job.ready_ms,
                finish_ms: plus(job.ready_ms, job.ms(1)),
                position,
            },
            gpus: Vec::new(),
            preempted: false,
        }
    }
}

/// Select the `width` healthy GPUs that become free soonest (supporting arbitrary free sets like
/// `[1, 2]` when `0` and `3` are busy, or 7-rank sets on 8 GPUs under Option B, `cl-1444`).
fn best_arbitrary_gpu_set(
    free: &[Option<f64>],
    out_of_service: &[bool],
    ready_ms: Option<f64>,
    width: usize,
) -> Option<(Vec<usize>, Option<f64>)> {
    if width == 0 {
        return None;
    }
    let mut healthy: Vec<(usize, Option<f64>)> = free
        .iter()
        .enumerate()
        .filter(|&(d, _)| !out_of_service.get(d).copied().unwrap_or(false))
        .map(|(d, &f)| (d, f))
        .collect();
    if healthy.len() < width {
        return None;
    }
    healthy.sort_by(|(da, fa), (db, fb)| sooner(*fa, *fb).then_with(|| da.cmp(db)));
    let picked = &healthy[..width];
    let bottleneck = picked
        .iter()
        .map(|&(_, f)| f)
        .fold(Some(0.0), |acc, f| later(acc, f));
    let start_ms = later(ready_ms, bottleneck);
    let mut indices: Vec<usize> = picked.iter().map(|&(d, _)| d).collect();
    indices.sort_unstable();
    Some((indices, start_ms))
}

/// `job` on the GPUs of `free` free soonest, at the width `choose` gives it.
fn place(free: &mut [Gpu], job: &Job) -> Placed {
    let Some(width) = choose(free, job) else {
        return Placed { width: 0, start_ms: job.ready_ms, finish_ms: plus(job.ready_ms, job.ms(1)), position: 0 };
    };
    let ms = job.ms(width);
    let start_ms = take(free, width, job.ready_ms, ms);
    Placed { width, start_ms, finish_ms: plus(start_ms, ms), position: 0 }
}

/// The width of `job`'s that ends it soonest on `free` (cl-1187).
fn choose(free: &mut [Gpu], job: &Job) -> Option<u32> {
    free.sort_by(|a, b| sooner(a.free_ms, b.free_ms));
    let fits: Vec<u32> = job.widths.iter().copied().filter(|width| *width > 0 && *width as usize <= free.len()).collect();
    let start = |width: u32| later(job.ready_ms, free[width as usize - 1].free_ms);
    let end = |width: u32| plus(start(width), job.ms(width));
    let soonest = |widths: &mut dyn Iterator<Item = u32>| widths.min_by(|a, b| sooner(end(*a), end(*b)).then(sooner(start(*a), start(*b))).then(a.cmp(b)));
    let idle = free.iter().filter(|gpu| matches!((gpu.free_ms, job.ready_ms), (Some(free), Some(ready)) if free <= ready)).count();
    match fits.iter().copied().filter(|width| *width as usize <= idle).max() {
        Some(now) => soonest(&mut fits.iter().copied().filter(|width| *width == now || *width > now && end(*width).is_some())),
        None => soonest(&mut fits.iter().copied()),
    }
}

/// Holds the `width` GPUs of `free` free soonest, from `ready` or once they are, for `ms`: when it starts.
fn take(free: &mut [Gpu], width: u32, ready: Option<f64>, ms: Option<f64>) -> Option<f64> {
    let width = (width as usize).min(free.len());
    if width == 0 {
        return ready;
    }
    free.sort_by(|a, b| sooner(a.free_ms, b.free_ms));
    let start = later(ready, free[width - 1].free_ms);
    free.iter_mut().take(width).for_each(|gpu| gpu.free_ms = plus(start, ms));
    start
}

#[cfg(test)]
mod tests {
    use super::*;

    fn idle_gpus(n: usize) -> Vec<GpuPlanState> {
        (0..n).map(GpuPlanState::idle).collect()
    }

    #[test]
    fn plan_queue_rotates_to_other_model_at_coalesce_cap_even_when_more_same_model_precede_it() {
        let jobs = vec![
            PlanQueueJob {
                job: Job { widths: vec![1], one_ms: Some(40_000.0), scaling: Scaling::PRIOR, ready_ms: Some(0.0), running: Some((1, Some(30_000.0))) },
                priority: v1::RequestPriority::Background,
                model_key: Some("org/h3/generate".into()),
                workload_tokens: 0,
            },
            PlanQueueJob {
                job: Job { widths: vec![1], one_ms: Some(40_000.0), scaling: Scaling::PRIOR, ready_ms: Some(0.0), running: None },
                priority: v1::RequestPriority::Background,
                model_key: Some("org/h3/generate".into()),
                workload_tokens: 0,
            },
            PlanQueueJob {
                job: Job { widths: vec![1], one_ms: Some(40_000.0), scaling: Scaling::PRIOR, ready_ms: Some(0.0), running: None },
                priority: v1::RequestPriority::Background,
                model_key: Some("org/h3/generate".into()),
                workload_tokens: 0,
            },
            PlanQueueJob {
                job: Job { widths: vec![1], one_ms: Some(40_000.0), scaling: Scaling::PRIOR, ready_ms: Some(0.0), running: None },
                priority: v1::RequestPriority::Background,
                model_key: Some("org/h3/generate".into()),
                workload_tokens: 0,
            },
            PlanQueueJob {
                job: Job { widths: vec![1], one_ms: Some(40_000.0), scaling: Scaling::PRIOR, ready_ms: Some(0.0), running: None },
                priority: v1::RequestPriority::Background,
                model_key: Some("org/h3/generate".into()),
                workload_tokens: 0,
            },
            PlanQueueJob {
                job: Job { widths: vec![1], one_ms: Some(150_000.0), scaling: Scaling::PRIOR, ready_ms: Some(0.0), running: None },
                priority: v1::RequestPriority::Background,
                model_key: Some("org/qwen/generate".into()),
                workload_tokens: 0,
            },
        ];

        let res = plan_queue(&jobs, &idle_gpus(1), &PlanTopology::default());
        assert_eq!(res[1].placed.position, 0);
        assert_eq!(res[2].placed.position, 1);
        assert_eq!(res[3].placed.position, 2);
        assert_eq!(res[5].placed.position, 3, "qwen-1 must rotate in at MAX_COALESCE_BATCH");
        assert_eq!(res[5].placed.start_ms, Some(150_000.0));
        assert_eq!(res[4].placed.position, 4, "h3-5 must wait behind qwen-1 after batch cap");
        assert_eq!(res[4].placed.start_ms, Some(300_000.0));
    }

    #[test]
    fn plan_queue_schedules_video_shots_latency_first_on_two_and_four_gpu_nodes() {
        for interconnect in [
            v1::InterconnectClass::PcieFast,
            v1::InterconnectClass::NvSwitchFull,
            v1::InterconnectClass::PcieSlow,
        ] {
            let scaling = Scaling::for_interconnect(interconnect);
            let one_ms = 260_000.0;
            let jobs = vec![
                PlanQueueJob {
                    job: Job { widths: vec![1, 2], one_ms: Some(one_ms), scaling, ready_ms: Some(0.0), running: None },
                    priority: v1::RequestPriority::Background,
                    model_key: None,
                    workload_tokens: 92_000,
                },
                PlanQueueJob {
                    job: Job { widths: vec![1, 2], one_ms: Some(one_ms), scaling, ready_ms: Some(0.0), running: None },
                    priority: v1::RequestPriority::Background,
                    model_key: None,
                    workload_tokens: 92_000,
                },
            ];
            let topo = PlanTopology { interconnect, ..PlanTopology::default() };
            let res = plan_queue(&jobs, &idle_gpus(2), &topo);
            assert_eq!(res[0].placed.width, 2);
            assert_eq!(res[0].placed.start_ms, Some(0.0));
            assert_eq!(res[1].placed.width, 2);
            assert_eq!(res[1].placed.start_ms, res[0].placed.finish_ms);
        }

        // 4x NvSwitch latency-first width=4.
        let scaling = Scaling::for_interconnect(v1::InterconnectClass::NvSwitchFull);
        let jobs4 = vec![
            PlanQueueJob {
                job: Job { widths: vec![1, 2, 4], one_ms: Some(170_000.0), scaling, ready_ms: Some(0.0), running: None },
                priority: v1::RequestPriority::Background,
                model_key: None,
                workload_tokens: 50_000,
            },
            PlanQueueJob {
                job: Job { widths: vec![1, 2, 4], one_ms: Some(170_000.0), scaling, ready_ms: Some(0.0), running: None },
                priority: v1::RequestPriority::Background,
                model_key: None,
                workload_tokens: 50_000,
            },
        ];
        let topo = PlanTopology { interconnect: v1::InterconnectClass::NvSwitchFull, ..PlanTopology::default() };
        let res4 = plan_queue(&jobs4, &idle_gpus(4), &topo);
        assert_eq!(res4[0].placed.width, 4);
        assert_eq!(res4[1].placed.width, 4);
        assert_eq!(res4[1].placed.start_ms, res4[0].placed.finish_ms);
    }

    #[test]
    fn plan_queue_prices_interactive_tier1_and_tier2_preemption_and_fairness_cap() {
        // Warm busy 1-GPU pod with Tier 2 yield ETA 1200ms lets interactive ask start in 1.2s
        // instead of waiting 45s behind a running video render!
        let mut gpus = idle_gpus(1);
        gpus[0].free_ms = Some(45_000.0);
        gpus[0].tier2_yield_eta_ms = Some(1_200);
        let topo = PlanTopology { gpu_states_preseeded: true, ..PlanTopology::default() };
        let ask = PlanQueueJob {
            job: Job { widths: vec![1], one_ms: Some(1_500.0), scaling: Scaling::PRIOR, ready_ms: Some(0.0), running: None },
            priority: v1::RequestPriority::Interactive,
            model_key: Some("qwen4/ask".into()),
            workload_tokens: 512,
        };
        let res = plan_queue(&[ask], &gpus, &topo);
        assert!(res[0].preempted);
        assert_eq!(res[0].placed.start_ms, Some(1_200.0));
        assert_eq!(res[0].placed.finish_ms, Some(2_700.0));

        // Fairness invariant (`cl-1445`): at 3 prior overtakes and 2 free slots, the 4th
        // interactive start leaves the 2nd free slot strictly for waiting background work!
        let topo_fair = PlanTopology {
            prior_interactive_overtakes: 3,
            max_interactive_consecutive: 4,
            ..PlanTopology::default()
        };
        let jobs = vec![
            PlanQueueJob {
                job: Job { widths: vec![1], one_ms: Some(10_000.0), scaling: Scaling::PRIOR, ready_ms: Some(0.0), running: None },
                priority: v1::RequestPriority::Background,
                model_key: Some("bg".into()),
                workload_tokens: 0,
            },
            PlanQueueJob {
                job: Job { widths: vec![1], one_ms: Some(1_000.0), scaling: Scaling::PRIOR, ready_ms: Some(0.0), running: None },
                priority: v1::RequestPriority::Interactive,
                model_key: Some("int1".into()),
                workload_tokens: 0,
            },
            PlanQueueJob {
                job: Job { widths: vec![1], one_ms: Some(1_000.0), scaling: Scaling::PRIOR, ready_ms: Some(0.0), running: None },
                priority: v1::RequestPriority::Interactive,
                model_key: Some("int2".into()),
                workload_tokens: 0,
            },
        ];
        let fair_res = plan_queue(&jobs, &idle_gpus(2), &topo_fair);
        assert_eq!(fair_res[1].placed.position, 0, "4th interactive takes slot 0");
        assert_eq!(fair_res[0].placed.position, 1, "background MUST take slot 1 after 4th interactive");
        assert_eq!(fair_res[2].placed.position, 2, "5th interactive must NOT overtake background");
    }

    #[test]
    fn plan_queue_supports_arbitrary_free_rank_sets_on_nvswitch() {
        // GPUs 0 and 3 busy for 100s; GPUs [1, 2] free -> width-2 gang places immediately on [1, 2]!
        let mut gpus = idle_gpus(4);
        gpus[0].free_ms = Some(100_000.0);
        gpus[3].free_ms = Some(100_000.0);
        let topo = PlanTopology {
            interconnect: v1::InterconnectClass::NvSwitchFull,
            gpu_states_preseeded: true,
            ..PlanTopology::default()
        };
        let gang2 = PlanQueueJob {
            job: Job { widths: vec![2], one_ms: Some(40_000.0), scaling: Scaling::PRIOR, ready_ms: Some(0.0), running: None },
            priority: v1::RequestPriority::Background,
            model_key: None,
            workload_tokens: 32_000,
        };
        let res = plan_queue(&[gang2], &gpus, &topo);
        assert_eq!(res[0].placed.width, 2);
        assert_eq!(res[0].placed.start_ms, Some(0.0));
        assert_eq!(res[0].gpus, vec![1, 2]);
    }
}
