//! Pure deterministic unified GPU allocator (`cr-497`).
//!
//! Replaces both `preempt.rs` and `elastic.rs` with ONE pure allocation pass (`BTreeMap`/`BTreeSet`
//! ONLY, ZERO `HashMap`, ZERO `Instant`, ZERO I/O) built around:
//! - 3 priority tiers (`Interactive`, `Normal`, `Batch`) plus deadlock-prevention boost for parked-parent children,
//! - unified gang resizing `G -> G'` (`|G'| ∈ {0} ∪ allowed_widths`, where pause = `0`),
//! - strict anti-thrash (`< 2` remaining steps, `< PAUSE_MIN_REMAINING_MS`, `MAX_CONSECUTIVE_INTERACTIVE`,
//!   `EXPAND_HYSTERESIS_MS`),
//! - warm-model & rank-0 stickiness.

use std::cell::RefCell;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Bound;

use api::estimate::{Scaling, min_tokens_for_width, sanitize_ulysses_degrees};
use executor_api::{JobId, PhysicalGpuId, StagePhase};

use super::types::{CommKey, PairwiseTopology, Priority, Tick};

/// Minimum remaining duration (ms) before a running job may be yielded for pause/shrink/expand.
pub const PAUSE_MIN_REMAINING_MS: u64 = 8_000;
/// Minimum remaining denoising steps before a running job may be yielded.
pub const MIN_YIELD_REMAINING_STEPS: u32 = 2;
/// Minimum steps a previously paused/resized job must complete before being yielded again.
pub const MIN_RUN_STEPS_BEFORE_REPAUSE: u32 = 1;
/// Maximum consecutive `Interactive` dispatches/overtakes before `Normal` is guaranteed a turn.
pub const MAX_CONSECUTIVE_INTERACTIVE: usize = api::estimate::MAX_INTERACTIVE_CONSECUTIVE;
/// Net time-savings margin (ms) above attach overhead required before opportunistically expanding.
pub const EXPAND_HYSTERESIS_MS: u64 = 1_500;
/// Maximum total yield/resize transitions permitted for one job.
pub const MAX_RESIZES_PER_JOB: u32 = 8;
/// Age threshold (ms) after which a waiting `Batch` job receives a starvation boost.
pub const BATCH_STARVE_AGE_MS: u64 = 120_000;

const DEFAULT_ATTACH_VRAM_WARM_MS: u64 = 150;
const DEFAULT_ATTACH_HOST_WARM_MS: u64 = 1_200;
const DEFAULT_ATTACH_COLD_MS: u64 = 8_000;

/// Live physical GPU slot passed into [`plan_allocation`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuSlot {
    pub gpu: PhysicalGpuId,
    pub ordinal: u32,
    pub total_vram_bytes: u64,
    /// A busy one's: what it had when the job on it was sent there.
    pub avail_vram_bytes: u64,
    pub step_yield: bool,
    pub warm_models: BTreeSet<String>,
    pub has_parked_parent: bool,
    /// True when the GPU is free right now (`Healthy` or soft non-comm `DrainingForGang`).
    pub idle: bool,
    /// If currently `DrainingForGang { target_job }`, names `target_job`.
    pub draining_for: Option<JobId>,
    /// Observed worker host RAM usage (bytes); reclaimed when an idle GPU is allocated.
    pub observed_host_used_bytes: u64,
}

/// Lifecycle state of a runnable job inside [`plan_allocation`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum JobRunState {
    Queued,
    Paused {
        next_step: u32,
        total_steps: u32,
        paused_at: Tick,
    },
    Running {
        current_gpus: Vec<PhysicalGpuId>,
        phase: StagePhase,
        yielding: bool,
        yielding_expand_target: Option<Vec<PhysicalGpuId>>,
        step_ms: Option<u64>,
        remaining_ms: Option<u64>,
        completed_steps: u32,
        /// False when canceling, parked parent, standalone/coresident, or any rank lacks `step_yield`.
        yieldable: bool,
    },
}

/// Pure runnable job snapshot (Active, Paused, or Queued) for [`plan_allocation`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RunnableJob {
    pub id: JobId,
    pub priority: Priority,
    pub has_parked_gpu_ancestor: bool,
    pub enqueued_at: Tick,
    pub model_key: String,
    pub allowed_widths: Vec<u32>,
    pub is_gang_capable: bool,
    pub explicit_width: bool,
    pub workload_tokens: usize,
    pub estimated_one_gpu_ms: Option<u64>,
    pub cold_load_ms: u64,
    pub per_rank_vram_bytes: u64,
    /// What an idle GPU must have available for it now (`Core::asks`).
    pub free_vram_bytes: u64,
    pub per_rank_host_ram_bytes: u64,
    /// Computer RAM it takes while it's paused, or would take.
    pub paused_state_bytes: u64,
    pub shared_slab_key: Option<String>,
    pub shared_slab_bytes: u64,
    /// What its files take of the computer's RAM once it starts, whatever its width.
    pub files_bytes: u64,
    pub preferred_gpus: Vec<PhysicalGpuId>,
    pub total_steps: Option<u32>,
    /// What it last cost to give a job of this model GPUs that had the model loaded, and GPUs of which one had to load it.
    pub join_ms: [Option<u64>; 2],
    pub yield_count: u32,
    pub skips: usize,
    pub waiting_comm_init: bool,
    pub state: JobRunState,
}

/// Cluster-wide policy and fairness context for [`plan_allocation`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AllocationContext {
    pub topology: PairwiseTopology,
    pub total_cluster_gpus: u32,
    pub interactive_consecutive: usize,
    pub host_budget_limit_bytes: u64,
    /// Host RAM committed by parked parents + jobs mid-`CommInit` (excluding runnable jobs placed in this pass).
    pub fixed_host_ram_bytes: u64,
    /// Shared slabs already accounted for in `fixed_host_ram_bytes`.
    pub fixed_slabs: BTreeSet<String>,
    /// What the folder of runs' files still has room for.
    pub files_room_bytes: u64,
    /// Nothing fits (`Event::HostRam`).
    pub ram_is_gone: bool,
    pub ready_comms: BTreeSet<CommKey>,
    pub aborting_comms: BTreeSet<CommKey>,
    pub last_non_interactive_model: Option<String>,
    pub per_model_served: BTreeMap<String, usize>,
    pub max_coalesce_batch: usize,
    pub max_starve_skips: usize,
    pub max_starve_age_ms: u64,
    /// GPUs whose last ask has more to come (`Event::HoldOpened`): only interactive jobs start there.
    pub kept: BTreeSet<PhysicalGpuId>,
}

/// Stands for no job, where a kept GPU is closed to all that aren't interactive.
const KEPT: JobId = JobId(u64::MAX);

/// Reason a running job is asked to yield at its next step boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum YieldReason {
    PauseForHigherPriority,
    ShrinkForHigherPriority,
    ExpandIntoIdleGpus,
}
impl YieldReason {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PauseForHigherPriority => "pause_for_higher_priority",
            Self::ShrinkForHigherPriority => "shrink_for_higher_priority",
            Self::ExpandIntoIdleGpus => "expand_into_idle_gpus",
        }
    }
}

/// Cooperative step-boundary yield action emitted when a running job's desired GPUs differ from its current GPUs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct YieldDecision {
    pub job_id: JobId,
    pub current_gpus: Vec<PhysicalGpuId>,
    pub target_gpus: Vec<PhysicalGpuId>,
    pub reason: YieldReason,
}

/// Complete deterministic allocation diff returned by [`plan_allocation`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AllocationPlan {
    pub desired: BTreeMap<JobId, Vec<PhysicalGpuId>>,
    pub yields: Vec<YieldDecision>,
    pub dispatches: Vec<(JobId, Vec<PhysicalGpuId>)>,
    pub drains: BTreeMap<PhysicalGpuId, JobId>,
    /// Waiting jobs that a GPU would have had if the computer had more RAM free.
    pub short_of_ram: BTreeSet<JobId>,
    /// Jobs kept from another GPU by nothing but what the last join cost: whether it would load the model, and what
    /// that is estimated to cost.
    pub kept_by_cost: BTreeMap<JobId, (bool, u64)>,
}

/// Returns `(remaining_steps, remaining_ms)` for a running job when derivable.
pub fn remaining_steps_and_ms(job: &RunnableJob) -> (Option<u32>, Option<u64>) {
    let JobRunState::Running { step_ms, remaining_ms, completed_steps, .. } = &job.state else {
        return (None, None);
    };
    let rem_steps = match job.total_steps {
        Some(tot) => Some(tot.saturating_sub(*completed_steps)),
        None => match (*remaining_ms, *step_ms) {
            (Some(rem), Some(ms)) if ms > 0 => Some((rem / ms).min(u64::from(u32::MAX)) as u32),
            _ => None,
        },
    };
    let eff_rem_ms = (*remaining_ms).or_else(|| match (rem_steps, *step_ms) {
        (Some(s), Some(ms)) if ms > 0 => Some(u64::from(s).saturating_mul(ms)),
        _ => None,
    });
    (rem_steps, eff_rem_ms)
}

/// Whether a running job has enough left for a pause to be worth it. Before its first step what's known is the time for all of it, its loading
/// and decoding too, where it can't pause: then it takes twice as much.
pub fn worth_pausing(job: &RunnableJob) -> bool {
    let (steps, ms) = remaining_steps_and_ms(job);
    let whole = matches!(&job.state, JobRunState::Running { step_ms: None, .. });
    let least = if whole { 2 * PAUSE_MIN_REMAINING_MS } else { PAUSE_MIN_REMAINING_MS };
    steps.is_none_or(|steps| steps >= MIN_YIELD_REMAINING_STEPS) && ms.is_none_or(|ms| ms >= least)
}

/// Which waiting jobs get a GPU of which running one before that ends: `(waiting, running)`. The running one is less urgent, and
/// leaves now or can at a step to come; its GPU and the host then have the memory the waiting one asks, as in `choose_placement`.
pub fn pauses(gpus: &[GpuSlot], jobs: &[RunnableJob], ctx: &AllocationContext) -> BTreeSet<(JobId, JobId)> {
    let gpu_by_id: BTreeMap<PhysicalGpuId, &GpuSlot> = gpus.iter().map(|s| (s.gpu.clone(), s)).collect();
    let running: Vec<(&RunnableJob, &Vec<PhysicalGpuId>, bool, bool)> = jobs
        .iter()
        .filter_map(|job| match &job.state {
            JobRunState::Running { current_gpus, phase, yielding, yieldable, .. } => {
                Some((job, current_gpus, *yielding, *yieldable && !phase.is_peak() && worth_pausing(job)))
            }
            _ => None,
        })
        .collect();
    let levels: BTreeSet<Priority> = jobs.iter().filter(|job| is_waiting(job)).map(|job| job.priority).collect();
    let mut found = BTreeSet::new();
    for (holder, held, ..) in running.iter().filter(|(_, _, leaves, can)| *leaves || *can) {
        for &level in levels.range((Bound::Excluded(holder.priority), Bound::Unbounded)) {
            let mut host = HostAccounting::new(gpus, jobs, ctx);
            for (other, on, leaves, can) in running.iter().filter(|(other, ..)| other.id != holder.id) {
                if *leaves || !*can {
                    host.commit_pinned(other, on, &gpu_by_id);
                } else if other.priority >= level {
                    host.commit(other, on);
                }
            }
            for job in jobs.iter().filter(|job| is_waiting(job) && job.priority == level) {
                let room = |g: &PhysicalGpuId| {
                    gpu_by_id.get(g).is_some_and(|s| s.total_vram_bytes >= job.per_rank_vram_bytes && s.avail_vram_bytes >= job.free_vram_bytes)
                        && host.fits(job, std::slice::from_ref(g))
                };
                if held.iter().any(room) {
                    found.insert((job.id, holder.id));
                }
            }
        }
    }
    found
}

/// Whether a running job has a step to come at which it can pause. It looks after each step, so one asked before its first, or as it goes on
/// again, does that one and then pauses.
fn has_a_step_to_pause_at(job: &RunnableJob) -> bool {
    matches!(&job.state, JobRunState::Running { phase, yielding: false, yieldable: true, .. } if !phase.is_peak()) && !job.has_parked_gpu_ancestor
}

/// Whether a running job may be asked now to pause.
pub fn can_yield_job(job: &RunnableJob) -> bool {
    has_a_step_to_pause_at(job) && worth_pausing(job)
}

/// Pure deterministic unified allocator (`BTreeMap`/`BTreeSet` ONLY, zero I/O, zero `Instant`).
pub fn plan_allocation(
    gpus: &[GpuSlot],
    jobs: &[RunnableJob],
    ctx: &AllocationContext,
    now: Tick,
) -> AllocationPlan {
    let mut plan = AllocationPlan::default();
    if gpus.is_empty() || jobs.is_empty() {
        return plan;
    }

    let gpu_by_id: BTreeMap<PhysicalGpuId, &GpuSlot> =
        gpus.iter().map(|s| (s.gpu.clone(), s)).collect();
    let mut ordered_gpus: Vec<PhysicalGpuId> = gpus.iter().map(|s| s.gpu.clone()).collect();
    ordered_gpus.sort_by(|a, b| gpu_by_id[a].ordinal.cmp(&gpu_by_id[b].ordinal).then_with(|| a.cmp(b)));
    let job_by_id: BTreeMap<JobId, &RunnableJob> = jobs.iter().map(|j| (j.id, j)).collect();
    let total_gpus = ctx.total_cluster_gpus.max(gpus.len() as u32);

    // Track per-GPU current running owner for disruption-minimizing reclamation scoring.
    let mut running_owner: BTreeMap<PhysicalGpuId, (JobId, Priority, usize, bool)> = BTreeMap::new();
    let mut yielding_owner: BTreeMap<PhysicalGpuId, (JobId, Priority)> = BTreeMap::new();
    let mut pinned: BTreeSet<JobId> = BTreeSet::new();
    let mut yieldable_running: BTreeSet<JobId> = BTreeSet::new();
    let mut yielding_now: BTreeSet<JobId> = BTreeSet::new();

    for job in jobs {
        if let JobRunState::Running { current_gpus, yielding, .. } = &job.state {
            if *yielding {
                yielding_now.insert(job.id);
                for g in current_gpus {
                    yielding_owner.insert(g.clone(), (job.id, job.priority));
                }
            } else if can_yield_job(job) || ctx.ram_is_gone && has_a_step_to_pause_at(job) {
                yieldable_running.insert(job.id);
                let widths = effective_widths(job, total_gpus);
                let can_shrink = widths.iter().any(|&w| w > 0 && (w as usize) < current_gpus.len());
                for (rank_idx, g) in current_gpus.iter().enumerate() {
                    running_owner.insert(g.clone(), (job.id, job.priority, rank_idx, can_shrink));
                }
            } else {
                pinned.insert(job.id);
            }
        }
    }

    let mut gpu_owner: BTreeMap<PhysicalGpuId, JobId> = BTreeMap::new();
    let mut placed: BTreeSet<JobId> = BTreeSet::new();
    let mut placement_order: Vec<JobId> = Vec::new();
    let mut host = HostAccounting::new(gpus, jobs, ctx);

    // Step 1: Lock pinned running jobs, in-flight yielding jobs' live host RAM, and CommInit reservations.
    for job in jobs {
        if pinned.contains(&job.id) {
            if let JobRunState::Running { current_gpus, .. } = &job.state {
                plan.desired.insert(job.id, current_gpus.clone());
                for g in current_gpus {
                    gpu_owner.insert(g.clone(), job.id);
                }
                host.commit_pinned(job, current_gpus, &gpu_by_id);
                placed.insert(job.id);
            }
        } else if yielding_now.contains(&job.id) {
            if let JobRunState::Running { current_gpus, .. } = &job.state {
                // Still running until `JobPaused`/`JobFinished`: commit its live host RAM so
                // concurrent dispatches onto OTHER idle GPUs cannot overcommit host memory!
                host.commit_pinned(job, current_gpus, &gpu_by_id);
                placed.insert(job.id);
            }
        } else if job.waiting_comm_init {
            placed.insert(job.id);
            for slot in gpus {
                if slot.draining_for == Some(job.id) {
                    gpu_owner.insert(slot.gpu.clone(), job.id);
                }
            }
        }
    }

    let mut sim_interactive_consecutive = ctx.interactive_consecutive;
    let mut sim_last_model = ctx.last_non_interactive_model.clone();
    let mut sim_per_model = ctx.per_model_served.clone();
    let mut drained_for_same_or_lower: BTreeMap<PhysicalGpuId, (JobId, Priority)> = BTreeMap::new();
    for job in jobs {
        if yielding_now.contains(&job.id) {
            for slot in gpus {
                if slot.idle && slot.draining_for == Some(job.id) && !gpu_owner.contains_key(&slot.gpu) {
                    // Idle until this job's step ends: anything but batch may take it, and the job goes on without it (cr-597).
                    drained_for_same_or_lower.insert(slot.gpu.clone(), (job.id, Priority::Batch));
                }
            }
        }
    }

    for gpu in ctx.kept.iter().filter(|gpu| gpu_by_id.get(*gpu).is_some_and(|slot| slot.idle) && !gpu_owner.contains_key(*gpu)) {
        drained_for_same_or_lower.insert(gpu.clone(), (KEPT, Priority::Normal));
    }

    // Helper: check if GPU `g` is free for a job of tier `prio` (respecting drain barriers from same/higher tier).
    let is_unclaimed_and_undrained = |g: &PhysicalGpuId,
                                      job_id: JobId,
                                      prio: Priority,
                                      bypass_drain: bool,
                                      gpu_owner: &BTreeMap<PhysicalGpuId, JobId>,
                                      drains: &BTreeMap<PhysicalGpuId, (JobId, Priority)>| {
        if gpu_owner.contains_key(g) {
            return false;
        }
        if !bypass_drain {
            if let Some(&(dj, dprio)) = drains.get(g) {
                if dj != job_id && dprio >= prio {
                    return false;
                }
            }
        }
        true
    };

    // Helper: lock running yieldable jobs of tier `tier` onto their surviving GPUs (shrinking if needed).
    let lock_running_tier = |tier: Priority,
                             placed: &mut BTreeSet<JobId>,
                             gpu_owner: &mut BTreeMap<PhysicalGpuId, JobId>,
                             desired: &mut BTreeMap<JobId, Vec<PhysicalGpuId>>,
                             host: &mut HostAccounting| {
        let mut tier_running: Vec<&RunnableJob> = jobs
            .iter()
            .filter(|j| {
                j.priority == tier
                    && yieldable_running.contains(&j.id)
                    && !placed.contains(&j.id)
            })
            .collect();
        tier_running.sort_by_key(|j| (j.enqueued_at, j.id));
        for job in tier_running {
            placed.insert(job.id);
            let JobRunState::Running { current_gpus, .. } = &job.state else { continue };
            let surviving: Vec<PhysicalGpuId> = current_gpus
                .iter()
                .filter(|g| !gpu_owner.contains_key(*g) && gpu_by_id.contains_key(*g))
                .cloned()
                .collect();
            if surviving.len() == current_gpus.len()
                && host.fits(job, current_gpus)
            {
                desired.insert(job.id, current_gpus.clone());
                for g in current_gpus {
                    gpu_owner.insert(g.clone(), job.id);
                }
                host.commit(job, current_gpus);
                continue;
            }
            if let Some(shrunk) = shrink_running_job(job, current_gpus, &surviving, ctx, total_gpus, host) {
                desired.insert(job.id, shrunk.clone());
                for g in &shrunk {
                    gpu_owner.insert(g.clone(), job.id);
                }
                host.commit(job, &shrunk);
            }
            // Else: desired has no entry -> Pause (`[]`)!
        }
    };

    // Step 2a: Parked-parent children run first (deadlock prevention).
    let mut parked_children: Vec<&RunnableJob> = jobs
        .iter()
        .filter(|j| is_waiting(j) && !placed.contains(&j.id) && j.has_parked_gpu_ancestor)
        .collect();
    parked_children.sort_by_key(|j| (j.enqueued_at, j.id));
    for job in parked_children {
        if let Some(target) = choose_placement(
            job,
            &ordered_gpus,
            &gpu_by_id,
            &gpu_owner,
            &running_owner,
            &yielding_owner,
            &drained_for_same_or_lower,
            ctx,
            total_gpus,
            &host,
            ReclaimPolicy::AllowUpTo(Priority::Batch),
            true,
        ) {
            commit_waiting(job, target, &mut placed, &mut gpu_owner, &mut plan.desired, &mut placement_order, &mut host);
        }
    }

    // Step 2b: Starved Batch jobs (`>= BATCH_STARVE_AGE_MS`) run ahead of normal queue.
    let mut starved_batch: Vec<&RunnableJob> = jobs
        .iter()
        .filter(|j| {
            is_waiting(j)
                && !placed.contains(&j.id)
                && j.priority == Priority::Batch
                && now.elapsed_since(j.enqueued_at) >= BATCH_STARVE_AGE_MS
        })
        .collect();
    starved_batch.sort_by_key(|j| (j.enqueued_at, j.id));
    for job in starved_batch {
        if let Some(target) = choose_placement(
            job,
            &ordered_gpus,
            &gpu_by_id,
            &gpu_owner,
            &running_owner,
            &yielding_owner,
            &drained_for_same_or_lower,
            ctx,
            total_gpus,
            &host,
            ReclaimPolicy::FreeOnly,
            true,
        ) {
            commit_waiting(job, target, &mut placed, &mut gpu_owner, &mut plan.desired, &mut placement_order, &mut host);
            sim_interactive_consecutive = 0;
        }
    }

    // Step 2c: Running `Interactive` jobs ALWAYS keep their GPUs (never preempted by other jobs).
    lock_running_tier(Priority::Interactive, &mut placed, &mut gpu_owner, &mut plan.desired, &mut host);

    // Step 2d: Interleaved `Interactive` vs `Normal` scheduling obeying `MAX_CONSECUTIVE_INTERACTIVE` per slot!
    let mut tried: BTreeSet<JobId> = BTreeSet::new();
    let mut normal_running_locked = false;

    loop {
        let has_waiting_interactive = jobs.iter().any(|j| {
            is_waiting(j) && j.priority == Priority::Interactive && !placed.contains(&j.id) && !tried.contains(&j.id)
        });
        let has_waiting_normal = jobs.iter().any(|j| {
            is_waiting(j) && j.priority == Priority::Normal && !placed.contains(&j.id) && !tried.contains(&j.id)
        });
        let any_other_waiting_or_paused = jobs.iter().any(|j| {
            is_waiting(j) && j.priority != Priority::Interactive && !placed.contains(&j.id)
        }) || yieldable_running.iter().any(|id| {
            let j = job_by_id[id];
            j.priority != Priority::Interactive && !placed.contains(id)
        });

        let interactive_turn = has_waiting_interactive && (!has_waiting_normal || sim_interactive_consecutive < MAX_CONSECUTIVE_INTERACTIVE);
        if interactive_turn {
            let warm_free: BTreeSet<&str> = ordered_gpus
                .iter()
                .filter(|g| !gpu_owner.contains_key(*g) && !running_owner.contains_key(*g))
                .flat_map(|g| gpu_by_id[g].warm_models.iter().map(String::as_str))
                .collect();
            let next_interactive = jobs
                .iter()
                .filter(|j| {
                    is_waiting(j) && j.priority == Priority::Interactive && !placed.contains(&j.id) && !tried.contains(&j.id)
                })
                .min_by_key(|j| (
                    !warm_free.contains(j.model_key.as_str()),
                    !matches!(j.state, JobRunState::Paused { .. }),
                    j.enqueued_at,
                    j.id,
                ));
            let Some(job) = next_interactive else { break };

            // Attempt 1: Free GPUs only -> Attempt 2: Free ∪ Batch -> Attempt 3: Free ∪ Batch ∪ Normal (if under cap).
            let mut chosen = choose_placement(
                job,
                &ordered_gpus,
                &gpu_by_id,
                &gpu_owner,
                &running_owner,
                &yielding_owner,
                &drained_for_same_or_lower,
                ctx,
                total_gpus,
                &host,
                ReclaimPolicy::FreeOnly,
                true,
            );
            if chosen.is_none() {
                chosen = choose_placement(
                    job,
                    &ordered_gpus,
                    &gpu_by_id,
                    &gpu_owner,
                    &running_owner,
                    &yielding_owner,
                    &drained_for_same_or_lower,
                    ctx,
                    total_gpus,
                    &host,
                    ReclaimPolicy::AllowUpTo(Priority::Batch),
                    true,
                );
            }
            if chosen.is_none() && !normal_running_locked && sim_interactive_consecutive < MAX_CONSECUTIVE_INTERACTIVE {
                chosen = choose_placement(
                    job,
                    &ordered_gpus,
                    &gpu_by_id,
                    &gpu_owner,
                    &running_owner,
                    &yielding_owner,
                    &drained_for_same_or_lower,
                    ctx,
                    total_gpus,
                    &host,
                    ReclaimPolicy::AllowUpTo(Priority::Normal),
                    true,
                );
            }
            if let Some(target) = chosen {
                commit_waiting(job, target, &mut placed, &mut gpu_owner, &mut plan.desired, &mut placement_order, &mut host);
                sim_interactive_consecutive = if any_other_waiting_or_paused {
                    sim_interactive_consecutive.saturating_add(1)
                } else {
                    0
                };
            } else {
                // Interactive job couldn't fit -> reserve drain target if multi-GPU and blocked by pinned/yielding jobs.
                if let Some(drain_gpus) = find_drain_target(job, &ordered_gpus, &gpu_by_id, ctx, total_gpus, !pinned.is_empty() || !yielding_now.is_empty()) {
                    for g in drain_gpus {
                        if is_unclaimed_and_undrained(&g, job.id, Priority::Interactive, true, &gpu_owner, &drained_for_same_or_lower)
                            && gpu_by_id[&g].idle
                        {
                            drained_for_same_or_lower.insert(g, (job.id, Priority::Interactive));
                        }
                    }
                }
                // It may lack what a paused job holds, which goes on only where nothing is kept.
                drained_for_same_or_lower.retain(|_, (job, _)| *job != KEPT);
                tried.insert(job.id);
            }
            continue;
        }

        // Before placing any waiting `Normal` job, lock all surviving running `Normal` jobs
        // (FIFO finish-first: zero peer shrink churn between same-tier `Normal` jobs!).
        if !normal_running_locked {
            lock_running_tier(Priority::Normal, &mut placed, &mut gpu_owner, &mut plan.desired, &mut host);
            normal_running_locked = true;
        }

        if !has_waiting_normal {
            break;
        }

        let warm_free: BTreeSet<&str> = ordered_gpus
            .iter()
            .filter(|g| !gpu_owner.contains_key(*g) && !running_owner.contains_key(*g))
            .flat_map(|g| gpu_by_id[g].warm_models.iter().map(String::as_str))
            .collect();
        let next_normal = pick_next_in_tier(
            jobs,
            Priority::Normal,
            &placed,
            &tried,
            &warm_free,
            sim_last_model.as_deref(),
            &sim_per_model,
            ctx,
            now,
        );
        let Some(job) = next_normal else { break };

        if let Some(target) = choose_placement(
            job,
            &ordered_gpus,
            &gpu_by_id,
            &gpu_owner,
            &running_owner,
            &yielding_owner,
            &drained_for_same_or_lower,
            ctx,
            total_gpus,
            &host,
            ReclaimPolicy::AllowUpTo(Priority::Batch),
            false,
        ) {
            commit_waiting(job, target, &mut placed, &mut gpu_owner, &mut plan.desired, &mut placement_order, &mut host);
            sim_interactive_consecutive = 0;
            if sim_last_model.as_deref() == Some(job.model_key.as_str()) {
                *sim_per_model.entry(job.model_key.clone()).or_insert(0) += 1;
            } else {
                sim_per_model.clear();
                sim_per_model.insert(job.model_key.clone(), 1);
            }
            sim_last_model = Some(job.model_key.clone());
        } else {
            let any_busy = !pinned.is_empty() || !yielding_now.is_empty() || !gpu_owner.is_empty();
            if let Some(drain_gpus) = find_drain_target(job, &ordered_gpus, &gpu_by_id, ctx, total_gpus, any_busy) {
                for g in drain_gpus {
                    if is_unclaimed_and_undrained(&g, job.id, Priority::Normal, false, &gpu_owner, &drained_for_same_or_lower)
                        && gpu_by_id[&g].idle
                    {
                        drained_for_same_or_lower.insert(g, (job.id, Priority::Normal));
                    }
                }
            }
            tried.insert(job.id);
        }
    }

    if !normal_running_locked {
        lock_running_tier(Priority::Normal, &mut placed, &mut gpu_owner, &mut plan.desired, &mut host);
    }

    // Reserve idle GPUs already targeted by an in-flight `Normal`/`Interactive` expand yield so `Batch`
    // does not steal them during the 1-step yield window.
    for &jid in &yielding_now {
        let job = job_by_id[&jid];
        if job.priority > Priority::Batch {
            if let JobRunState::Running { yielding_expand_target: Some(ref tgt), .. } = job.state {
                for g in tgt {
                    if !gpu_owner.contains_key(g) && gpu_by_id.get(g).is_some_and(|s| s.idle) {
                        drained_for_same_or_lower.entry(g.clone()).or_insert((jid, job.priority));
                    }
                }
            }
        }
    }

    // Step 2e: Lock surviving running `Batch` jobs, then fill leftover free GPUs with waiting `Batch` jobs.
    lock_running_tier(Priority::Batch, &mut placed, &mut gpu_owner, &mut plan.desired, &mut host);
    loop {
        let warm_free: BTreeSet<&str> = ordered_gpus
            .iter()
            .filter(|g| !gpu_owner.contains_key(*g) && !running_owner.contains_key(*g))
            .flat_map(|g| gpu_by_id[g].warm_models.iter().map(String::as_str))
            .collect();
        let next_batch = pick_next_in_tier(
            jobs,
            Priority::Batch,
            &placed,
            &tried,
            &warm_free,
            sim_last_model.as_deref(),
            &sim_per_model,
            ctx,
            now,
        );
        let Some(job) = next_batch else { break };
        if let Some(target) = choose_placement(
            job,
            &ordered_gpus,
            &gpu_by_id,
            &gpu_owner,
            &running_owner,
            &yielding_owner,
            &drained_for_same_or_lower,
            ctx,
            total_gpus,
            &host,
            ReclaimPolicy::FreeOnly,
            false,
        ) {
            commit_waiting(job, target, &mut placed, &mut gpu_owner, &mut plan.desired, &mut placement_order, &mut host);
        } else {
            tried.insert(job.id);
        }
    }

    // Step 2f: Opportunistically expand running yieldable jobs onto leftover idle GPUs when
    // `estimated_time_saved > attach_overhead_ms + EXPAND_HYSTERESIS_MS`!
    let mut leftover_idle: Vec<PhysicalGpuId> = ordered_gpus
        .iter()
        .filter(|g| {
            !gpu_owner.contains_key(*g)
                && !drained_for_same_or_lower.contains_key(*g)
                && gpu_by_id[*g].idle
                && gpu_by_id[*g].step_yield
                && !gpu_by_id[*g].has_parked_parent
        })
        .cloned()
        .collect();
    if !leftover_idle.is_empty() {
        let ic = ctx.topology.to_interconnect_class();
        let scaling = Scaling::for_interconnect(ic);
        loop {
            plan.kept_by_cost.clear();
            let mut best_expand: Option<(Priority, u64, Reverse<JobId>, JobId, Vec<PhysicalGpuId>)> = None;
            for &jid in &yieldable_running {
                let job = job_by_id[&jid];
                if job.yield_count >= MAX_RESIZES_PER_JOB {
                    continue;
                }
                let JobRunState::Running { current_gpus, .. } = &job.state else { continue };
                if plan.desired.get(&jid) != Some(current_gpus) {
                    continue;
                }
                let (rem_steps, Some(rem_ms)) = remaining_steps_and_ms(job) else { continue };
                if rem_steps.is_some_and(|s| s < MIN_YIELD_REMAINING_STEPS) || rem_ms == 0 {
                    continue;
                }
                let cur_w = current_gpus.len() as u32;
                let eligible_extra: Vec<PhysicalGpuId> = leftover_idle
                    .iter()
                    .filter(|g| {
                        let s = gpu_by_id[*g];
                        s.total_vram_bytes >= job.per_rank_vram_bytes
                            && s.avail_vram_bytes >= job.per_rank_vram_bytes
                    })
                    .cloned()
                    .collect();
                for w_new in effective_widths(job, total_gpus).into_iter().filter(|&w| w > cur_w) {
                    if !job.explicit_width
                        && job.workload_tokens > 0
                        && job.workload_tokens < min_tokens_for_width(ic, w_new, 0, 0)
                    {
                        continue;
                    }
                    let Some(target) = find_expand_target(job, current_gpus, w_new as usize, &eligible_extra, &gpu_by_id, ctx) else {
                        continue;
                    };
                    let joining: Vec<PhysicalGpuId> = target
                        .iter()
                        .filter(|g| !current_gpus.contains(g))
                        .cloned()
                        .collect();
                    if !host.fits_delta(job, current_gpus, &target) {
                        continue;
                    }
                    let est_rem_new = ((rem_ms as f64) * (scaling.at(w_new) / scaling.at(cur_w))).round() as u64;
                    let savings_ms = rem_ms.saturating_sub(est_rem_new);
                    let pays = |cost: u64| savings_ms > cost.saturating_add(EXPAND_HYSTERESIS_MS);
                    let cold = joining.iter().any(|g| !gpu_by_id[g].warm_models.contains(&job.model_key));
                    let estimate = estimate_attach_ms(job, &joining, &gpu_by_id);
                    let attach_ms = job.join_ms[usize::from(cold)].unwrap_or(estimate);
                    if !pays(attach_ms) {
                        if pays(estimate) {
                            plan.kept_by_cost.insert(jid, (cold, estimate));
                        }
                        continue;
                    }
                    let net_gain = savings_ms.saturating_sub(attach_ms);
                    let key = (job.priority, net_gain, Reverse(jid));
                    if best_expand.as_ref().is_none_or(|b| key > (b.0, b.1, b.2)) {
                        best_expand = Some((key.0, key.1, key.2, jid, target));
                    }
                }
            }
            let Some((_, _, _, jid, target)) = best_expand else { break };
            let job = job_by_id[&jid];
            let JobRunState::Running { current_gpus, .. } = &job.state else { break };
            host.commit(job, &target);
            for g in &target {
                gpu_owner.insert(g.clone(), jid);
                if !current_gpus.contains(g) {
                    plan.drains.insert(g.clone(), jid);
                }
            }
            leftover_idle.retain(|g| !target.contains(g));
            plan.desired.insert(jid, target);
        }
    }

    plan.short_of_ram = host.refused.take();
    plan.short_of_ram.retain(|id| !placed.contains(id));

    // Copy soft drains from Step 2d/2e.
    for (g, (jid, _)) in drained_for_same_or_lower.into_iter().filter(|(_, (job, _))| *job != KEPT) {
        plan.drains.entry(g).or_insert(jid);
    }

    // Step 3: Diff current vs desired -> emit minimal yields & immediately-ready dispatches.
    for &jid in &yieldable_running {
        let job = job_by_id[&jid];
        let JobRunState::Running { current_gpus, .. } = &job.state else { continue };
        let target = plan.desired.get(&jid).cloned().unwrap_or_default();
        let cur_set: BTreeSet<&PhysicalGpuId> = current_gpus.iter().collect();
        let tgt_set: BTreeSet<&PhysicalGpuId> = target.iter().collect();
        if cur_set == tgt_set {
            continue;
        }
        if target.is_empty() {
            plan.yields.push(YieldDecision {
                job_id: jid,
                current_gpus: current_gpus.clone(),
                target_gpus: Vec::new(),
                reason: YieldReason::PauseForHigherPriority,
            });
        } else if target.len() < current_gpus.len() {
            plan.yields.push(YieldDecision {
                job_id: jid,
                current_gpus: current_gpus.clone(),
                target_gpus: target,
                reason: YieldReason::ShrinkForHigherPriority,
            });
        } else if target.len() > current_gpus.len() {
            plan.yields.push(YieldDecision {
                job_id: jid,
                current_gpus: current_gpus.clone(),
                target_gpus: target,
                reason: YieldReason::ExpandIntoIdleGpus,
            });
        } else {
            // Same width on different GPUs -> keep current_gpus to avoid lateral churn.
            plan.desired.insert(jid, current_gpus.clone());
        }
    }

    // Emit dispatches in exact placement order when ALL assigned GPUs are currently idle;
    // hold any already-idle GPUs of a waiting multi-GPU job in `drains` while victims yield.
    for jid in placement_order {
        let Some(target) = plan.desired.get(&jid) else { continue };
        if target.is_empty() {
            continue;
        }
        let all_idle = target.iter().all(|g| gpu_by_id.get(g).is_some_and(|s| s.idle));
        if all_idle {
            plan.dispatches.push((jid, target.clone()));
            for g in target {
                plan.drains.remove(g);
            }
        } else {
            for g in target {
                if gpu_by_id.get(g).is_some_and(|s| s.idle) {
                    plan.drains.insert(g.clone(), jid);
                }
            }
        }
    }

    plan
}

fn is_waiting(job: &RunnableJob) -> bool {
    matches!(job.state, JobRunState::Queued | JobRunState::Paused { .. })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ReclaimPolicy {
    FreeOnly,
    AllowUpTo(Priority),
}

struct PausedState {
    job: JobId,
    bytes: u64,
    /// While it still runs: its GPUs, and the RAM it keeps with them.
    held: Option<(Vec<PhysicalGpuId>, u64)>,
}

struct HostAccounting {
    limit: u64,
    fixed: u64,
    fixed_slabs: BTreeSet<String>,
    idle_host: BTreeMap<PhysicalGpuId, u64>,
    claimed: BTreeSet<PhysicalGpuId>,
    assigned_rank_bytes: BTreeMap<JobId, u64>,
    assigned_slabs: BTreeMap<String, u64>,
    /// What each job without a GPU takes, or would take. It's never written out, so whoever displaces a job must leave room for it.
    paused_states: Vec<PausedState>,
    refused: RefCell<BTreeSet<JobId>>,
    ram_is_gone: bool,
    files_room: u64,
    assigned_files: BTreeMap<JobId, u64>,
}

impl HostAccounting {
    fn new(gpus: &[GpuSlot], jobs: &[RunnableJob], ctx: &AllocationContext) -> Self {
        let idle_host = gpus
            .iter()
            .filter(|s| s.idle)
            .map(|s| (s.gpu.clone(), s.observed_host_used_bytes))
            .collect();
        Self {
            limit: ctx.host_budget_limit_bytes,
            fixed: ctx.fixed_host_ram_bytes,
            fixed_slabs: ctx.fixed_slabs.clone(),
            idle_host,
            claimed: BTreeSet::new(),
            assigned_rank_bytes: BTreeMap::new(),
            assigned_slabs: BTreeMap::new(),
            paused_states: jobs
                .iter()
                .filter(|j| j.paused_state_bytes > 0)
                .map(|j| PausedState {
                    job: j.id,
                    bytes: j.paused_state_bytes,
                    held: match &j.state {
                        JobRunState::Running { current_gpus, .. } => {
                            Some((current_gpus.clone(), j.per_rank_host_ram_bytes.saturating_mul(current_gpus.len() as u64)))
                        }
                        _ => None,
                    },
                })
                .collect(),
            refused: RefCell::default(),
            ram_is_gone: ctx.ram_is_gone,
            files_room: ctx.files_room_bytes,
            assigned_files: BTreeMap::new(),
        }
    }

    fn files(&self) -> u64 {
        self.assigned_files.values().copied().fold(0, u64::saturating_add)
    }

    fn current_committed(&self, job: JobId, target: &[PhysicalGpuId]) -> u64 {
        let assigned: u64 = self.assigned_rank_bytes.values().copied().fold(0, u64::saturating_add);
        let slabs: u64 = self.assigned_slabs.values().copied().fold(0, u64::saturating_add);
        let unclaimed_idle: u64 = self
            .idle_host
            .iter()
            .filter(|(g, _)| !self.claimed.contains(*g) && !target.contains(*g))
            .map(|(_, b)| *b)
            .fold(0, u64::saturating_add);
        let paused: u64 = self
            .paused_states
            .iter()
            .filter(|state| state.job != job && !self.assigned_rank_bytes.contains_key(&state.job))
            .map(|state| match &state.held {
                Some((gpus, kept)) if !gpus.iter().any(|g| self.claimed.contains(g) || target.contains(g)) => state.bytes.min(*kept),
                _ => state.bytes,
            })
            .fold(0, u64::saturating_add);
        self.fixed.saturating_add(assigned).saturating_add(slabs).saturating_add(self.files()).saturating_add(unclaimed_idle).saturating_add(paused)
    }

    fn slab_delta(&self, job: &RunnableJob) -> u64 {
        match job.shared_slab_key.as_ref() {
            Some(k) if job.shared_slab_bytes > 0 && !self.fixed_slabs.contains(k) && !self.assigned_slabs.contains_key(k) => {
                job.shared_slab_bytes
            }
            _ => 0,
        }
    }

    fn fits(&self, job: &RunnableJob, target: &[PhysicalGpuId]) -> bool {
        if self.ram_is_gone {
            self.refused.borrow_mut().insert(job.id);
            return false;
        }
        if job.files_bytes > 0 && self.files().saturating_add(job.files_bytes) > self.files_room {
            return false;
        }
        if self.limit == 0 {
            return true;
        }
        let need = job
            .per_rank_host_ram_bytes
            .saturating_mul(target.len() as u64)
            .saturating_add(self.slab_delta(job))
            .saturating_add(job.files_bytes);
        let fits = self.current_committed(job.id, target).saturating_add(need) <= self.limit;
        if !fits {
            self.refused.borrow_mut().insert(job.id);
        }
        fits
    }

    fn fits_delta(&self, job: &RunnableJob, current: &[PhysicalGpuId], target: &[PhysicalGpuId]) -> bool {
        if self.limit == 0 {
            return true;
        }
        let extra_ranks = target.len().saturating_sub(current.len()) as u64;
        let extra_bytes = job.per_rank_host_ram_bytes.saturating_mul(extra_ranks);
        self.current_committed(job.id, target).saturating_add(extra_bytes) <= self.limit
    }

    fn commit(&mut self, job: &RunnableJob, target: &[PhysicalGpuId]) {
        self.assigned_rank_bytes.insert(
            job.id,
            job.per_rank_host_ram_bytes.saturating_mul(target.len() as u64),
        );
        self.assigned_files.insert(job.id, job.files_bytes);
        if let Some(ref k) = job.shared_slab_key {
            if job.shared_slab_bytes > 0 && !self.fixed_slabs.contains(k) {
                self.assigned_slabs.entry(k.clone()).or_insert(job.shared_slab_bytes);
            }
        }
        self.claimed.extend(target.iter().cloned());
    }

    fn commit_pinned(&mut self, job: &RunnableJob, target: &[PhysicalGpuId], gpu_by_id: &BTreeMap<PhysicalGpuId, &GpuSlot>) {
        let rank_bytes = target
            .iter()
            .map(|g| {
                let obs = gpu_by_id.get(g).map_or(0, |s| s.observed_host_used_bytes);
                job.per_rank_host_ram_bytes.max(obs)
            })
            .fold(0u64, u64::saturating_add);
        self.assigned_rank_bytes.insert(job.id, rank_bytes);
        if let Some(ref k) = job.shared_slab_key {
            if job.shared_slab_bytes > 0 && !self.fixed_slabs.contains(k) {
                self.assigned_slabs.entry(k.clone()).or_insert(job.shared_slab_bytes);
            }
        }
    }
}

fn commit_waiting(
    job: &RunnableJob,
    target: Vec<PhysicalGpuId>,
    placed: &mut BTreeSet<JobId>,
    gpu_owner: &mut BTreeMap<PhysicalGpuId, JobId>,
    desired: &mut BTreeMap<JobId, Vec<PhysicalGpuId>>,
    placement_order: &mut Vec<JobId>,
    host: &mut HostAccounting,
) {
    for g in &target {
        gpu_owner.insert(g.clone(), job.id);
    }
    host.commit(job, &target);
    desired.insert(job.id, target);
    placed.insert(job.id);
    placement_order.push(job.id);
}

fn effective_widths(job: &RunnableJob, total_gpus: u32) -> Vec<u32> {
    let raw = if job.allowed_widths.is_empty() {
        vec![1]
    } else {
        job.allowed_widths.clone()
    };
    sanitize_ulysses_degrees(
        &raw.into_iter()
            .filter(|&w| job.is_gang_capable || w == 1)
            .collect::<Vec<_>>(),
        total_gpus,
    )
}

fn feasible_widths(
    job: &RunnableJob,
    all_gpus: &[PhysicalGpuId],
    gpu_by_id: &BTreeMap<PhysicalGpuId, &GpuSlot>,
    ctx: &AllocationContext,
    total_gpus: u32,
) -> Vec<u32> {
    let fitting: Vec<PhysicalGpuId> = all_gpus
        .iter()
        .filter(|g| {
            let s = gpu_by_id[*g];
            s.total_vram_bytes >= job.per_rank_vram_bytes
                && s.avail_vram_bytes >= job.free_vram_bytes
        })
        .cloned()
        .collect();
    let hw: Vec<u32> = effective_widths(job, total_gpus)
        .into_iter()
        .filter(|&w| {
            (ctx.host_budget_limit_bytes == 0
                || job
                    .per_rank_host_ram_bytes
                    .saturating_mul(u64::from(w))
                    .saturating_add(job.shared_slab_bytes)
                    .saturating_add(job.files_bytes)
                    <= ctx.host_budget_limit_bytes)
                && has_topology_subset(
                    &ctx.topology,
                    w as usize,
                    &fitting
                        .iter()
                        .filter(|g| w == 1 || !gpu_by_id[*g].has_parked_parent)
                        .cloned()
                        .collect(),
                )
        })
        .collect();
    if hw.is_empty() || job.explicit_width || job.workload_tokens == 0 {
        return hw;
    }
    let ic = ctx.topology.to_interconnect_class();
    let efficient: Vec<u32> = hw
        .iter()
        .copied()
        .filter(|&w| w <= 1 || job.workload_tokens >= min_tokens_for_width(ic, w, 0, 0))
        .collect();
    if efficient.is_empty() { hw } else { efficient }
}

pub(super) fn has_topology_subset(
    topology: &PairwiseTopology,
    width: usize,
    capable: &BTreeSet<PhysicalGpuId>,
) -> bool {
    if width == 0 || capable.len() < width {
        return false;
    }
    if width == 1 {
        return true;
    }
    match topology {
        PairwiseTopology::SingleGpu => false,
        PairwiseTopology::NvSwitchFull | PairwiseTopology::PcieOnly => true,
        PairwiseTopology::NvLinkIslands { islands } => {
            if width <= islands.iter().map(Vec::len).max().unwrap_or(0) {
                islands.iter().any(|isl| {
                    isl.len() >= width
                        && isl
                            .windows(width)
                            .any(|w| w.iter().all(|g| capable.contains(g)))
                })
            } else {
                (0..islands.len()).any(|s| {
                    let mut acc = 0usize;
                    for isl in &islands[s..] {
                        if !isl.iter().all(|g| capable.contains(g)) {
                            break;
                        }
                        acc += isl.len();
                        if acc >= width {
                            return acc == width;
                        }
                    }
                    false
                })
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn pick_next_in_tier<'a>(
    jobs: &'a [RunnableJob],
    tier: Priority,
    placed: &BTreeSet<JobId>,
    tried: &BTreeSet<JobId>,
    warm_free: &BTreeSet<&str>,
    last_model: Option<&str>,
    per_model: &BTreeMap<String, usize>,
    ctx: &AllocationContext,
    now: Tick,
) -> Option<&'a RunnableJob> {
    let elig: Vec<&RunnableJob> = jobs
        .iter()
        .filter(|j| is_waiting(j) && j.priority == tier && !placed.contains(&j.id) && !tried.contains(&j.id))
        .collect();
    if elig.is_empty() {
        return None;
    }
    let fifo = |j: &&RunnableJob| (j.enqueued_at, j.id);
    if let Some(s) = elig
        .iter()
        .copied()
        .filter(|j| {
            (ctx.max_starve_skips > 0 && j.skips >= ctx.max_starve_skips)
                || (ctx.max_starve_age_ms > 0 && now.elapsed_since(j.enqueued_at) >= ctx.max_starve_age_ms)
        })
        .min_by_key(|j| fifo(j))
    {
        return Some(s);
    }
    if let Some(p) = elig
        .iter()
        .copied()
        .filter(|j| matches!(j.state, JobRunState::Paused { .. }))
        .min_by_key(|j| fifo(j))
    {
        return Some(p);
    }
    let multi = elig
        .iter()
        .map(|j| j.model_key.as_str())
        .collect::<BTreeSet<_>>()
        .len()
        > 1;
    let max_batch = ctx.max_coalesce_batch.max(1);
    let under = |m: &str| !multi || per_model.get(m).copied().unwrap_or(0) < max_batch;
    last_model
        .filter(|m| under(m) && warm_free.contains(m))
        .and_then(|m| elig.iter().copied().filter(|j| j.model_key == m).min_by_key(|j| fifo(j)))
        .or_else(|| {
            elig.iter()
                .copied()
                .filter(|j| warm_free.contains(j.model_key.as_str()) && under(&j.model_key))
                .min_by_key(|j| fifo(j))
        })
        .or_else(|| {
            last_model
                .filter(|m| multi && !under(m))
                .and_then(|m| elig.iter().copied().filter(|j| j.model_key != m).min_by_key(|j| fifo(j)))
        })
        .or_else(|| elig.iter().copied().min_by_key(|j| fifo(j)))
}

#[allow(clippy::too_many_arguments)]
fn choose_placement(
    job: &RunnableJob,
    ordered_gpus: &[PhysicalGpuId],
    gpu_by_id: &BTreeMap<PhysicalGpuId, &GpuSlot>,
    gpu_owner: &BTreeMap<PhysicalGpuId, JobId>,
    running_owner: &BTreeMap<PhysicalGpuId, (JobId, Priority, usize, bool)>,
    yielding_owner: &BTreeMap<PhysicalGpuId, (JobId, Priority)>,
    drains: &BTreeMap<PhysicalGpuId, (JobId, Priority)>,
    ctx: &AllocationContext,
    total_gpus: u32,
    host: &HostAccounting,
    reclaim: ReclaimPolicy,
    bypass_drain: bool,
) -> Option<Vec<PhysicalGpuId>> {
    let widths = feasible_widths(job, ordered_gpus, gpu_by_id, ctx, total_gpus);
    if widths.is_empty() {
        return None;
    }
    let candidates: Vec<PhysicalGpuId> = ordered_gpus
        .iter()
        .filter(|g| {
            if gpu_owner.contains_key(*g) {
                return false;
            }
            if !bypass_drain {
                if let Some(&(dj, dprio)) = drains.get(*g) {
                    if dj != job.id && dprio >= job.priority {
                        return false;
                    }
                }
            }
            let s = gpu_by_id[*g];
            // A job is paused only for one that its GPU then has room for.
            if s.total_vram_bytes < job.per_rank_vram_bytes || s.avail_vram_bytes < job.free_vram_bytes {
                return false;
            }
            match running_owner.get(*g) {
                None => {
                    if let Some(&(_, yprio)) = yielding_owner.get(*g) {
                        match reclaim {
                            ReclaimPolicy::FreeOnly => false,
                            ReclaimPolicy::AllowUpTo(limit) => yprio <= limit,
                        }
                    } else {
                        s.idle
                    }
                }
                Some(&(_, vprio, _, _)) => match reclaim {
                    ReclaimPolicy::FreeOnly => false,
                    ReclaimPolicy::AllowUpTo(limit) => vprio <= limit,
                },
            }
        })
        .cloned()
        .collect();
    if candidates.is_empty() {
        return None;
    }

    let ic = ctx.topology.to_interconnect_class();
    let scaling = Scaling::for_interconnect(ic);
    let mut viable: Vec<(u32, Vec<PhysicalGpuId>, Option<f64>, usize)> = widths
        .into_iter()
        .filter_map(|w| {
            let sub = if w == 1 {
                let host_ok: Vec<PhysicalGpuId> = candidates
                    .iter()
                    .filter(|g| host.fits(job, std::slice::from_ref(g)))
                    .cloned()
                    .collect();
                find_best_subset(1, &host_ok, job, running_owner, gpu_by_id, ctx)?
            } else {
                let sub = find_best_subset(w as usize, &candidates, job, running_owner, gpu_by_id, ctx)?;
                if !host.fits(job, &sub) {
                    return None;
                }
                sub
            };
            if w > 1 && ctx.aborting_comms.contains(&CommKey::new(sub.clone())) {
                return None;
            }
            let eta = job.estimated_one_gpu_ms.map(|m| {
                let cold = if sub.iter().any(|g| !gpu_by_id[g].warm_models.contains(&job.model_key)) {
                    job.cold_load_ms as f64
                } else {
                    0.0
                };
                cold + (m as f64) * scaling.at(w)
            });
            let reclaimed_count = sub.iter().filter(|g| !gpu_by_id[*g].idle).count();
            Some((w, sub, eta, reclaimed_count))
        })
        .collect();
    if viable.is_empty() {
        return None;
    }
    viable.sort_by(|a, b| {
        a.2.unwrap_or(f64::INFINITY)
            .total_cmp(&b.2.unwrap_or(f64::INFINITY))
            .then_with(|| b.0.cmp(&a.0))
            .then_with(|| a.3.cmp(&b.3))
    });
    Some(viable.swap_remove(0).1)
}

fn gpu_pick_score(
    gpu: &PhysicalGpuId,
    job: &RunnableJob,
    running_owner: &BTreeMap<PhysicalGpuId, (JobId, Priority, usize, bool)>,
    gpu_by_id: &BTreeMap<PhysicalGpuId, &GpuSlot>,
) -> (u8, bool, bool, bool, bool, i64) {
    let s = gpu_by_id[gpu];
    let (free_tier, shrink_friendly, non_rank0, ord_tie) = match running_owner.get(gpu) {
        None => {
            let tier_score = if s.idle { 3u8 } else { 2u8 };
            let tie = if job.priority == Priority::Interactive {
                i64::from(s.ordinal)
            } else {
                -i64::from(s.ordinal)
            };
            (tier_score, true, true, tie)
        }
        Some(&(_, vprio, rank_idx, can_shrink)) => {
            let tier_score = if vprio == Priority::Batch { 1u8 } else { 0u8 };
            (tier_score, can_shrink, rank_idx > 0, rank_idx as i64)
        }
    };
    (
        free_tier,
        job.preferred_gpus.contains(gpu),
        !job.model_key.is_empty() && s.warm_models.contains(&job.model_key),
        shrink_friendly && non_rank0,
        s.warm_models.is_empty(),
        ord_tie,
    )
}

fn find_best_subset(
    width: usize,
    eligible: &[PhysicalGpuId],
    job: &RunnableJob,
    running_owner: &BTreeMap<PhysicalGpuId, (JobId, Priority, usize, bool)>,
    gpu_by_id: &BTreeMap<PhysicalGpuId, &GpuSlot>,
    ctx: &AllocationContext,
) -> Option<Vec<PhysicalGpuId>> {
    if width == 0 || eligible.len() < width {
        return None;
    }
    if width == 1 {
        return eligible
            .iter()
            .max_by_key(|g| gpu_pick_score(g, job, running_owner, gpu_by_id))
            .map(|g| vec![g.clone()]);
    }
    let eset: BTreeSet<&PhysicalGpuId> = eligible
        .iter()
        .filter(|g| !gpu_by_id[*g].has_parked_parent)
        .collect();
    if eset.len() < width {
        return None;
    }
    let sub_score = |sub: &[PhysicalGpuId]| {
        (
            sub.iter().filter(|g| gpu_by_id[*g].idle).count(),
            sub.iter().filter(|g| !running_owner.contains_key(*g)).count(),
            sub.iter().filter(|g| job.preferred_gpus.contains(g)).count(),
            sub.iter()
                .filter(|g| !job.model_key.is_empty() && gpu_by_id[*g].warm_models.contains(&job.model_key))
                .count(),
            sub.iter()
                .filter(|g| running_owner.get(*g).is_none_or(|&(_, _, idx, sh)| sh && idx > 0))
                .count(),
            ctx.ready_comms.contains(&CommKey::new(sub.to_vec())),
            sub.iter().filter(|g| gpu_by_id[*g].warm_models.is_empty()).count(),
            if job.priority == Priority::Interactive {
                i64::from(sub.iter().map(|g| gpu_by_id[g].ordinal).min().unwrap_or(0))
            } else {
                -i64::from(sub.iter().map(|g| gpu_by_id[g].ordinal).min().unwrap_or(0))
            },
        )
    };
    match &ctx.topology {
        PairwiseTopology::SingleGpu => None,
        PairwiseTopology::NvLinkIslands { islands } => {
            let mut cands = Vec::new();
            if width <= islands.iter().map(Vec::len).max().unwrap_or(0) {
                for isl in islands.iter().filter(|i| i.len() >= width) {
                    cands.extend(
                        isl.windows(width)
                            .filter(|w| w.iter().all(|g| eset.contains(g)))
                            .map(<[PhysicalGpuId]>::to_vec),
                    );
                }
            } else {
                for s in 0..islands.len() {
                    let mut acc = Vec::new();
                    for isl in &islands[s..] {
                        if !isl.iter().all(|g| eset.contains(g)) {
                            break;
                        }
                        acc.extend(isl.iter().cloned());
                        if acc.len() >= width {
                            if acc.len() == width {
                                cands.push(acc);
                            }
                            break;
                        }
                    }
                }
            }
            cands.into_iter().max_by_key(|s| sub_score(s)).map(|s| CommKey::new(s).0)
        }
        PairwiseTopology::NvSwitchFull | PairwiseTopology::PcieOnly => {
            let mut ranked: Vec<PhysicalGpuId> = eligible
                .iter()
                .filter(|g| eset.contains(g))
                .cloned()
                .collect();
            ranked.sort_by(|a, b| {
                gpu_pick_score(b, job, running_owner, gpu_by_id)
                    .cmp(&gpu_pick_score(a, job, running_owner, gpu_by_id))
            });
            let mut best = CommKey::new(ranked[..width].to_vec()).0;
            for k in &ctx.ready_comms {
                if k.len() == width
                    && k.0.iter().all(|g| eset.contains(g))
                    && sub_score(&k.0) > sub_score(&best)
                {
                    best = k.0.clone();
                }
            }
            Some(best)
        }
    }
}

fn shrink_running_job(
    job: &RunnableJob,
    current_gpus: &[PhysicalGpuId],
    surviving: &[PhysicalGpuId],
    ctx: &AllocationContext,
    total_gpus: u32,
    host: &HostAccounting,
) -> Option<Vec<PhysicalGpuId>> {
    if surviving.is_empty() {
        return None;
    }
    let rank0 = current_gpus.first();
    let surv_set: BTreeSet<PhysicalGpuId> = surviving.iter().cloned().collect();
    for w in effective_widths(job, total_gpus)
        .into_iter()
        .rev()
        .filter(|&w| w > 0 && (w as usize) <= surviving.len())
    {
        let w_us = w as usize;
        let chosen: Option<Vec<PhysicalGpuId>> = if w_us == 1 {
            let pick = rank0
                .filter(|r0| surv_set.contains(*r0))
                .cloned()
                .unwrap_or_else(|| surviving[0].clone());
            Some(vec![pick])
        } else if !has_topology_subset(&ctx.topology, w_us, &surv_set) {
            None
        } else {
            match &ctx.topology {
                PairwiseTopology::SingleGpu => None,
                PairwiseTopology::NvLinkIslands { islands } => {
                    let mut cands: Vec<Vec<PhysicalGpuId>> = Vec::new();
                    if w_us <= islands.iter().map(Vec::len).max().unwrap_or(0) {
                        for isl in islands.iter().filter(|i| i.len() >= w_us) {
                            for win in isl.windows(w_us) {
                                if win.iter().all(|g| surv_set.contains(g)) {
                                    let key = CommKey::new(win.to_vec());
                                    if !ctx.aborting_comms.contains(&key) {
                                        cands.push(key.0);
                                    }
                                }
                            }
                        }
                    } else {
                        for s in 0..islands.len() {
                            let mut acc = Vec::new();
                            for isl in &islands[s..] {
                                if !isl.iter().all(|g| surv_set.contains(g)) {
                                    break;
                                }
                                acc.extend(isl.iter().cloned());
                                if acc.len() >= w_us {
                                    if acc.len() == w_us {
                                        let key = CommKey::new(acc);
                                        if !ctx.aborting_comms.contains(&key) {
                                            cands.push(key.0);
                                        }
                                    }
                                    break;
                                }
                            }
                        }
                    }
                    cands
                        .into_iter()
                        .max_by_key(|sub| (rank0.is_some_and(|r0| sub.contains(r0)), ctx.ready_comms.contains(&CommKey::new(sub.clone()))))
                }
                PairwiseTopology::NvSwitchFull | PairwiseTopology::PcieOnly => {
                    let mut cand = surviving[..w_us].to_vec();
                    if let Some(r0) = rank0 {
                        if surv_set.contains(r0) && !cand.contains(r0) {
                            cand[0] = r0.clone();
                        }
                    }
                    let key = CommKey::new(cand);
                    (!ctx.aborting_comms.contains(&key)).then_some(key.0)
                }
            }
        };
        if let Some(sub) = chosen {
            if host.fits(job, &sub) {
                return Some(sub);
            }
        }
    }
    None
}

fn find_drain_target(
    job: &RunnableJob,
    ordered_gpus: &[PhysicalGpuId],
    gpu_by_id: &BTreeMap<PhysicalGpuId, &GpuSlot>,
    ctx: &AllocationContext,
    total_gpus: u32,
    any_busy: bool,
) -> Option<Vec<PhysicalGpuId>> {
    if !any_busy {
        return None;
    }
    let fitting: Vec<PhysicalGpuId> = ordered_gpus
        .iter()
        .filter(|g| {
            let s = gpu_by_id[*g];
            s.total_vram_bytes >= job.per_rank_vram_bytes
                && s.avail_vram_bytes >= job.free_vram_bytes
        })
        .cloned()
        .collect();
    let empty_running = BTreeMap::new();
    feasible_widths(job, ordered_gpus, gpu_by_id, ctx, total_gpus)
        .into_iter()
        .filter(|&w| w > 1)
        .find_map(|w| find_best_subset(w as usize, &fitting, job, &empty_running, gpu_by_id, ctx))
}

fn find_expand_target(
    job: &RunnableJob,
    current_gpus: &[PhysicalGpuId],
    target_width: usize,
    idle: &[PhysicalGpuId],
    gpu_by_id: &BTreeMap<PhysicalGpuId, &GpuSlot>,
    ctx: &AllocationContext,
) -> Option<Vec<PhysicalGpuId>> {
    let need = target_width.checked_sub(current_gpus.len())?;
    if need == 0 || idle.len() < need {
        return None;
    }
    let idle_set: BTreeSet<&PhysicalGpuId> = idle.iter().collect();
    let score = |g: &PhysicalGpuId| {
        let s = gpu_by_id[g];
        (
            !job.model_key.is_empty() && s.warm_models.contains(&job.model_key),
            s.warm_models.is_empty(),
            -i64::from(s.ordinal),
        )
    };
    let build = |mut extra: Vec<PhysicalGpuId>| -> Option<Vec<PhysicalGpuId>> {
        if extra.len() != need {
            return None;
        }
        let mut tgt = current_gpus.to_vec();
        tgt.append(&mut extra);
        let key = CommKey::new(tgt);
        (!ctx.aborting_comms.contains(&key)).then_some(key.0)
    };
    match &ctx.topology {
        PairwiseTopology::SingleGpu => None,
        PairwiseTopology::NvSwitchFull | PairwiseTopology::PcieOnly => {
            let mut ranked = idle.to_vec();
            ranked.sort_by(|a, b| score(b).cmp(&score(a)));
            let mut best = build(ranked[..need].to_vec())?;
            for k in &ctx.ready_comms {
                if k.len() == target_width
                    && current_gpus.iter().all(|g| k.contains(g))
                    && k.0.iter().filter(|g| !current_gpus.contains(g)).all(|g| idle_set.contains(g))
                {
                    if let Some(cand) = build(k.0.iter().filter(|g| !current_gpus.contains(g)).cloned().collect()) {
                        best = cand;
                        break;
                    }
                }
            }
            Some(best)
        }
        PairwiseTopology::NvLinkIslands { islands } => {
            if target_width <= islands.iter().map(Vec::len).max().unwrap_or(0) {
                let isl = islands.iter().find(|i| current_gpus.iter().all(|g| i.contains(g)))?;
                let mut extra: Vec<PhysicalGpuId> = isl
                    .iter()
                    .filter(|g| !current_gpus.contains(g) && idle_set.contains(g))
                    .cloned()
                    .collect();
                extra.sort_by(|a, b| score(b).cmp(&score(a)));
                extra.truncate(need);
                let cand = build(extra)?;
                has_topology_subset(&ctx.topology, target_width, &cand.iter().cloned().collect()).then_some(cand)
            } else {
                (0..islands.len()).find_map(|s| {
                    let mut u = Vec::new();
                    for isl in &islands[s..] {
                        u.extend(isl.iter().cloned());
                        if u.len() >= target_width {
                            return (u.len() == target_width
                                && current_gpus.iter().all(|g| u.contains(g))
                                && u.iter().filter(|g| !current_gpus.contains(g)).all(|g| idle_set.contains(g)))
                            .then(|| {
                                build(u.into_iter().filter(|g| !current_gpus.contains(g)).collect())
                            })
                            .flatten();
                        }
                    }
                    None
                })
            }
        }
    }
}

fn estimate_attach_ms(
    job: &RunnableJob,
    joining: &[PhysicalGpuId],
    gpu_by_id: &BTreeMap<PhysicalGpuId, &GpuSlot>,
) -> u64 {
    joining
        .iter()
        .map(|g| {
            if !job.model_key.is_empty() && gpu_by_id.get(g).is_some_and(|s| s.warm_models.contains(&job.model_key)) {
                DEFAULT_ATTACH_VRAM_WARM_MS
            } else if job.shared_slab_key.is_some() {
                DEFAULT_ATTACH_HOST_WARM_MS
            } else if job.cold_load_ms > 0 {
                job.cold_load_ms
            } else {
                DEFAULT_ATTACH_COLD_MS
            }
        })
        .max()
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;
    fn gpu(i: u32) -> PhysicalGpuId {
        PhysicalGpuId::new(format!("GPU-{i}"))
    }
    fn slot(i: u32, idle: bool, warm: &[&str]) -> GpuSlot {
        GpuSlot {
            gpu: gpu(i),
            ordinal: i,
            total_vram_bytes: 48 * GIB,
            avail_vram_bytes: 48 * GIB,
            step_yield: true,
            warm_models: warm.iter().map(|s| (*s).to_owned()).collect(),
            has_parked_parent: false,
            idle,
            draining_for: None,
            observed_host_used_bytes: 0,
        }
    }
    fn queued(id: u64, priority: Priority, widths: Vec<u32>, enq: u64) -> RunnableJob {
        RunnableJob {
            id: JobId(id),
            priority,
            has_parked_gpu_ancestor: false,
            enqueued_at: Tick(enq),
            model_key: "minimax-h3".into(),
            is_gang_capable: widths.iter().any(|&w| w > 1),
            allowed_widths: widths,
            explicit_width: false,
            workload_tokens: 60_000,
            estimated_one_gpu_ms: Some(120_000),
            cold_load_ms: 4_000,
            per_rank_vram_bytes: 16 * GIB,
            free_vram_bytes: 16 * GIB,
            per_rank_host_ram_bytes: 4 * GIB,
            paused_state_bytes: 0,
            shared_slab_key: None,
            shared_slab_bytes: 0,
            files_bytes: 0,
            preferred_gpus: Vec::new(),
            total_steps: Some(20),
            join_ms: [None; 2],
            yield_count: 0,
            skips: 0,
            waiting_comm_init: false,
            state: JobRunState::Queued,
        }
    }
    fn running(id: u64, priority: Priority, current: Vec<PhysicalGpuId>, widths: Vec<u32>, rem_steps: u32, step_ms: u64) -> RunnableJob {
        let mut j = queued(id, priority, widths, id);
        let tot = 20u32;
        j.total_steps = Some(tot);
        j.state = JobRunState::Running {
            current_gpus: current,
            phase: StagePhase::Denoise,
            yielding: false,
            yielding_expand_target: None,
            step_ms: Some(step_ms),
            remaining_ms: Some(u64::from(rem_steps) * step_ms),
            completed_steps: tot.saturating_sub(rem_steps),
            yieldable: true,
        };
        j
    }
    fn ctx(n: u32) -> AllocationContext {
        AllocationContext {
            topology: if n > 1 { PairwiseTopology::NvSwitchFull } else { PairwiseTopology::SingleGpu },
            total_cluster_gpus: n,
            host_budget_limit_bytes: 256 * GIB,
            max_coalesce_batch: 4,
            max_starve_skips: 4,
            max_starve_age_ms: 60_000,
            kept: BTreeSet::new(),
            ..Default::default()
        }
    }

    #[test]
    fn single_gpu_regular_pauses_for_high_and_resumes_when_high_done() {
        let gpus = vec![slot(0, false, &["minimax-h3"])];
        let reg = running(1, Priority::Normal, vec![gpu(0)], vec![1], 15, 1_500);
        let mut high = queued(2, Priority::Interactive, vec![1], 50);
        high.model_key = "qwen35".into();
        let p = plan_allocation(&gpus, &[reg, high], &ctx(1), Tick(100));
        assert_eq!(p.yields.len(), 1);
        assert_eq!(p.yields[0].job_id, JobId(1));
        assert!(p.yields[0].target_gpus.is_empty());
        assert_eq!(p.yields[0].reason, YieldReason::PauseForHigherPriority);
        assert_eq!(p.desired.get(&JobId(2)), Some(&vec![gpu(0)]));
        assert!(p.dispatches.is_empty(), "GPU 0 not idle yet");

        // After Normal pauses and Interactive finishes, Paused Normal resumes on GPU 0.
        let idle_gpu = vec![slot(0, true, &["minimax-h3"])];
        let mut paused = queued(1, Priority::Normal, vec![1], 1);
        paused.state = JobRunState::Paused { next_step: 5, total_steps: 20, paused_at: Tick(120) };
        let p2 = plan_allocation(&idle_gpu, &[paused], &ctx(1), Tick(200));
        assert_eq!(p2.dispatches, vec![(JobId(1), vec![gpu(0)])]);
    }

    /// A job of the waiting one's own level keeps its host memory, so the batch job beside it is paused only if both have room.
    #[test]
    fn a_batch_job_pauses_only_with_host_memory_for_who_stays() {
        let gpus = vec![slot(0, false, &[]), slot(1, false, &[])];
        let peer = running(1, Priority::Normal, vec![gpu(0)], vec![1], 15, 1_500);
        let batch = running(2, Priority::Batch, vec![gpu(1)], vec![1], 15, 1_500);
        let mut waits = queued(3, Priority::Normal, vec![1], 50);
        waits.per_rank_host_ram_bytes = 6 * GIB;
        let jobs = [peer, batch, waits];
        for (limit, pauses_it) in [(8 * GIB, false), (10 * GIB, true)] {
            let ctx = AllocationContext { host_budget_limit_bytes: limit, ..ctx(2) };
            assert_eq!(pauses(&gpus, &jobs, &ctx).contains(&(JobId(3), JobId(2))), pauses_it);
            assert_eq!(plan_allocation(&gpus, &jobs, &ctx, Tick(100)).yields.iter().any(|y| y.job_id == JobId(2)), pauses_it);
        }
    }

    #[test]
    fn four_gpu_regular_shrinks_keeping_rank0_for_high_and_reexpands_after() {
        let gpus: Vec<_> = (0..4).map(|i| slot(i, false, &["minimax-h3"])).collect();
        let reg = running(1, Priority::Normal, (0..4).map(gpu).collect(), vec![1, 2, 4], 16, 1_500);
        let high = queued(2, Priority::Interactive, vec![2], 50);
        let p = plan_allocation(&gpus, &[reg, high], &ctx(4), Tick(100));
        assert_eq!(p.yields.len(), 1);
        assert_eq!(p.yields[0].reason, YieldReason::ShrinkForHigherPriority);
        assert_eq!(p.yields[0].target_gpus, vec![gpu(0), gpu(1)], "must keep rank 0 & GPU 1 warm");
        assert_eq!(p.desired.get(&JobId(2)), Some(&vec![gpu(2), gpu(3)]));

        // Once Interactive finishes, GPUs 2,3 are idle -> Normal on [0,1] expands back to [0,1,2,3]!
        let gpus_after = vec![
            slot(0, false, &["minimax-h3"]),
            slot(1, false, &["minimax-h3"]),
            slot(2, true, &["minimax-h3"]),
            slot(3, true, &["minimax-h3"]),
        ];
        let mut reg_shrunk = running(1, Priority::Normal, vec![gpu(0), gpu(1)], vec![1, 2, 4], 14, 2_500);
        reg_shrunk.yield_count = 1;
        let p2 = plan_allocation(&gpus_after, &[reg_shrunk], &ctx(4), Tick(500));
        assert_eq!(p2.yields.len(), 1);
        assert_eq!(p2.yields[0].reason, YieldReason::ExpandIntoIdleGpus);
        assert_eq!(p2.yields[0].target_gpus, vec![gpu(0), gpu(1), gpu(2), gpu(3)]);
    }

    #[test]
    fn four_gpu_regular_full_pause_for_four_gpu_high() {
        let gpus: Vec<_> = (0..4).map(|i| slot(i, false, &["minimax-h3"])).collect();
        let reg = running(1, Priority::Normal, (0..4).map(gpu).collect(), vec![1, 2, 4], 16, 1_500);
        let high4 = queued(2, Priority::Interactive, vec![4], 50);
        let p = plan_allocation(&gpus, &[reg, high4], &ctx(4), Tick(100));
        assert_eq!(p.yields.len(), 1);
        assert_eq!(p.yields[0].reason, YieldReason::PauseForHigherPriority);
        assert!(p.yields[0].target_gpus.is_empty());
        assert_eq!(p.desired.get(&JobId(2)), Some(&vec![gpu(0), gpu(1), gpu(2), gpu(3)]));
    }

    #[test]
    fn two_gpu_opportunistic_expand_from_gpu1_to_01_when_gpu0_frees() {
        let gpus = vec![slot(0, true, &["minimax-h3"]), slot(1, false, &["minimax-h3"])];
        let reg = running(1, Priority::Normal, vec![gpu(1)], vec![1, 2], 15, 2_000);
        let p = plan_allocation(&gpus, &[reg], &ctx(2), Tick(100));
        assert_eq!(p.yields.len(), 1);
        assert_eq!(p.yields[0].reason, YieldReason::ExpandIntoIdleGpus);
        assert_eq!(p.yields[0].target_gpus, vec![gpu(0), gpu(1)]);
        assert_eq!(p.drains.get(&gpu(0)), Some(&JobId(1)));
    }

    #[test]
    fn flex_yields_to_regular_while_same_tier_regular_is_fifo_no_peer_churn() {
        // Batch on [0,1] yields immediately when Normal (width 2) arrives.
        let gpus = vec![slot(0, false, &[]), slot(1, false, &[])];
        let flex = running(1, Priority::Batch, vec![gpu(0), gpu(1)], vec![1, 2], 15, 1_500);
        let reg = queued(2, Priority::Normal, vec![1, 2], 50);
        let p = plan_allocation(&gpus, &[flex, reg], &ctx(2), Tick(100));
        assert_eq!(p.yields.len(), 1);
        assert_eq!(p.yields[0].job_id, JobId(1));
        assert_eq!(p.yields[0].reason, YieldReason::PauseForHigherPriority);

        // Same-tier Normal #1 on [0,1] NEVER shrinks or pauses for Normal #2!
        let reg1 = running(1, Priority::Normal, vec![gpu(0), gpu(1)], vec![1, 2], 15, 1_500);
        let reg2 = queued(2, Priority::Normal, vec![1, 2], 50);
        let p2 = plan_allocation(&gpus, &[reg1, reg2], &ctx(2), Tick(100));
        assert!(p2.yields.is_empty(), "a Normal job must never shrink peer: {p2:?}");
        assert_eq!(p2.desired.get(&JobId(1)), Some(&vec![gpu(0), gpu(1)]));
        assert!(!p2.desired.contains_key(&JobId(2)));
    }

    #[test]
    fn a_job_near_its_end_is_not_asked_to_pause_and_one_that_goes_on_again_is() {
        let gpus = vec![slot(0, false, &[])];
        // 1. `< 2` remaining steps never yields even with large remaining_ms.
        let near_done = running(1, Priority::Normal, vec![gpu(0)], vec![1], 1, 15_000);
        let high = queued(2, Priority::Interactive, vec![1], 50);
        assert!(plan_allocation(&gpus, &[near_done, high.clone()], &ctx(1), Tick(100)).yields.is_empty());

        // 2. `< PAUSE_MIN_REMAINING_MS` never yields even with >= 2 steps.
        let short_rem = running(1, Priority::Normal, vec![gpu(0)], vec![1], 3, 2_000);
        assert!(plan_allocation(&gpus, &[short_rem, high.clone()], &ctx(1), Tick(100)).yields.is_empty());

        // 3. One that just goes on again is asked at once: it does a step before it looks.
        let mut fresh_resume = running(1, Priority::Normal, vec![gpu(0)], vec![1], 15, 1_500);
        fresh_resume.yield_count = 1;
        if let JobRunState::Running { ref mut phase, .. } = fresh_resume.state {
            *phase = StagePhase::Encode;
        }
        assert_eq!(plan_allocation(&gpus, &[fresh_resume, high.clone()], &ctx(1), Tick(100)).yields.len(), 1);

        // 4. `MAX_CONSECUTIVE_INTERACTIVE` blocks Interactive from preempting Normal!
        let reg = running(1, Priority::Normal, vec![gpu(0)], vec![1], 15, 1_500);
        let mut capped_ctx = ctx(1);
        capped_ctx.interactive_consecutive = MAX_CONSECUTIVE_INTERACTIVE;
        assert!(plan_allocation(&gpus, &[reg, high], &capped_ctx, Tick(100)).yields.is_empty());
    }

    #[test]
    fn a_job_is_only_paused_with_room_for_its_state() {
        let gpus = vec![slot(0, false, &[])];
        let paused_for = |high_gib: u64, state_bytes: u64| {
            let mut regular = running(1, Priority::Normal, vec![gpu(0)], vec![1], 15, 1_500);
            regular.paused_state_bytes = state_bytes;
            let mut high = queued(2, Priority::Interactive, vec![1], 50);
            high.per_rank_host_ram_bytes = high_gib * GIB;
            let mut tight = ctx(1);
            tight.host_budget_limit_bytes = 64 * GIB;
            let jobs = [regular, high];
            let plan = plan_allocation(&gpus, &jobs, &tight, Tick(100));
            assert_eq!(pauses(&gpus, &jobs, &tight).len(), plan.yields.len(), "what the waiting job is told");
            (plan.yields.len(), plan.short_of_ram.contains(&JobId(2)))
        };
        assert_eq!(paused_for(63, GIB), (1, false));
        assert_eq!(paused_for(64, GIB), (0, true), "no room for the state: the job goes on running, the other waits for RAM");

        // What two running jobs would take paused never costs one of them its GPU.
        let two: Vec<RunnableJob> = [(1, 63 * GIB), (2, GIB / 2)]
            .map(|(id, ram)| {
                let mut job = running(id, Priority::Normal, vec![gpu(id as u32 - 1)], vec![1], 15, 1_500);
                (job.per_rank_host_ram_bytes, job.paused_state_bytes) = (ram, GIB);
                job
            })
            .into();
        let mut tight = ctx(2);
        tight.host_budget_limit_bytes = 63 * GIB + GIB / 2;
        assert!(plan_allocation(&[slot(0, false, &[]), slot(1, false, &[])], &two, &tight, Tick(100)).yields.is_empty());

        // Its own state never keeps a paused job from going on.
        let mut paused = queued(1, Priority::Normal, vec![1], 10);
        paused.state = JobRunState::Paused { next_step: 3, total_steps: 20, paused_at: Tick(50) };
        (paused.per_rank_host_ram_bytes, paused.paused_state_bytes) = (64 * GIB, GIB);
        let mut tight = ctx(1);
        tight.host_budget_limit_bytes = 64 * GIB;
        assert_eq!(plan_allocation(&[slot(0, true, &[])], &[paused], &tight, Tick(100)).dispatches.len(), 1);
    }

    #[test]
    fn yielding_job_holds_host_ram_and_blocks_flex_from_claiming_or_draining_for_yielding_gpu() {
        // 1. Live host RAM of a `yielding == true` job MUST stay committed so a concurrent job on
        //    another idle GPU cannot overcommit host RAM before `JobPaused` releases it!
        let gpus = vec![slot(0, false, &[]), slot(1, true, &[])];
        let mut yielding_reg = running(1, Priority::Normal, vec![gpu(0)], vec![1], 15, 1_500);
        yielding_reg.per_rank_host_ram_bytes = 48 * GIB;
        if let JobRunState::Running { ref mut yielding, .. } = yielding_reg.state {
            *yielding = true;
        }
        let mut other = queued(2, Priority::Normal, vec![1], 50);
        other.per_rank_host_ram_bytes = 32 * GIB;
        let mut tight_ctx = ctx(2);
        tight_ctx.host_budget_limit_bytes = 64 * GIB;
        let p_host = plan_allocation(&gpus, &[yielding_reg.clone(), other], &tight_ctx, Tick(100));
        assert!(
            p_host.dispatches.is_empty(),
            "48 GiB yielding job + 32 GiB queued job exceeds 64 GiB host RAM and must not dispatch: {p_host:?}"
        );

        // 2. Batch (`FreeOnly`) MUST NOT claim a still-busy `yielding == true` GPU or place a
        //    spurious `DrainingForGang` barrier on idle GPU 1 waiting for it!
        let mut flex2 = queued(3, Priority::Batch, vec![2], 60);
        flex2.is_gang_capable = true;
        flex2.per_rank_host_ram_bytes = 4 * GIB;
        let p_flex = plan_allocation(&gpus, &[yielding_reg, flex2], &ctx(2), Tick(100));
        assert!(!p_flex.desired.contains_key(&JobId(3)), "Batch must never claim a yielding GPU: {p_flex:?}");
        assert!(p_flex.drains.is_empty(), "Batch must not drain idle GPU 1 for a yielding GPU: {p_flex:?}");
    }
}
