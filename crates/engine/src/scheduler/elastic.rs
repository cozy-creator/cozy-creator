//! Pure deterministic elastic mid-run gang scaling (`cr-468`, Owner decision 2026-12-23):
//! dynamic **Expand** (`W -> W'`, `W' > W`) with zero-stall pre-staging and **Contract**
//! (`W -> W'`, `0 < W' < W`) at fenced step boundaries inside `Engine::NodeScheduler`.
//! ZERO I/O, ZERO `Instant`, ZERO `HashMap` (`BTreeMap`/`BTreeSet` only); hashed into `Core::state_hash()`.

use std::collections::{BTreeMap, BTreeSet};

use api::estimate::{Scaling, min_tokens_for_width, sanitize_ulysses_degrees};
use executor_api::{AttemptId, GangControlStamp, JobId, PhysicalGpuId, StagePhase};
use serde::{Deserialize, Serialize};

use super::core::{
    BACKGROUND_STARVE_AGE_MS, Core, MAX_INTERACTIVE_CONSECUTIVE, MAX_STARVE_AGE_MS,
    MAX_STARVE_SKIPS, NotYieldableGuard, PendingCommInit, RunningJob, slab_key_for,
};
use super::preempt::AbortingRound;
use super::types::{CommKey, CommState, Command, GpuState, JobPriority, JobSpec, PairwiseTopology, Tick};

pub const MIN_EXPAND_REMAINING_STEPS: u64 = 2;
pub const EXPAND_SAFETY_MARGIN_MS: u64 = 1_500;
pub const MIN_RECONFIG_COOLDOWN_MS: u64 = 3_000;
pub const MAX_RECONFIGS_PER_JOB: u32 = 4;
const DEFAULT_ATTACH_VRAM_WARM_MS: u64 = 150;
const DEFAULT_ATTACH_HOST_WARM_MS: u64 = 1_200;
const DEFAULT_ATTACH_COLD_MS: u64 = 8_000;

/// Direction of an in-flight elastic gang reconfiguration round.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ElasticDirection { Expand, Contract }

/// Lifecycle phase of an active [`ElasticReconfigRound`].
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ElasticReconfigPhase {
    StagingNewRanks { staged_ranks: BTreeSet<PhysicalGpuId>, comm_ready: bool },
    FencingStepBoundary { stopped: BTreeMap<PhysicalGpuId, u64> },
    ApplyingReconfig { step_idx: u64, resumed: BTreeSet<PhysicalGpuId> },
}

/// Full deterministic state of one active elastic gang reconfiguration, hashed into `Core::state_hash()`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ElasticReconfigRound {
    pub job_id: JobId, pub attempt_id: AttemptId, pub direction: ElasticDirection,
    pub group_generation: u64, pub reconfig_epoch: u64,
    pub current_gpus: Vec<PhysicalGpuId>, pub target_gpus: Vec<PhysicalGpuId>,
    pub target_comm: Option<(u64, u64)>, pub rank_incarnations: BTreeMap<PhysicalGpuId, u64>,
    pub phase: ElasticReconfigPhase,
}
impl ElasticReconfigRound {
    pub(crate) fn stamp_for(&self, gpu: &PhysicalGpuId) -> GangControlStamp {
        GangControlStamp { job_id: self.job_id, attempt_id: self.attempt_id, worker_incarnation: self.rank_incarnations.get(gpu).copied().unwrap_or(0), group_generation: self.group_generation, pause_epoch: self.reconfig_epoch }
    }
    pub(crate) fn matches_stamp(&self, gpu: &PhysicalGpuId, s: GangControlStamp) -> bool {
        s.job_id == self.job_id && s.attempt_id == self.attempt_id && s.group_generation == self.group_generation && s.pause_epoch == self.reconfig_epoch && self.rank_incarnations.get(gpu).copied() == Some(s.worker_incarnation)
    }
    pub(super) fn joining_gpus(&self) -> Vec<&PhysicalGpuId> { self.target_gpus.iter().filter(|g| !self.current_gpus.contains(g)).collect() }
    pub(super) fn detached_gpus(&self) -> Vec<&PhysicalGpuId> { self.current_gpus.iter().filter(|g| !self.target_gpus.contains(g)).collect() }
    pub(super) fn has_staging_ranks(&self) -> bool { matches!(self.phase, ElasticReconfigPhase::StagingNewRanks { .. } | ElasticReconfigPhase::FencingStepBoundary { .. }) }
    pub(super) fn target_comm_key(&self) -> Option<CommKey> { (self.target_gpus.len() > 1).then(|| CommKey::new(self.target_gpus.clone())) }
    pub(super) fn needs_comm_key(&self, key: &CommKey) -> bool { matches!(self.phase, ElasticReconfigPhase::StagingNewRanks { comm_ready: false, .. }) && self.target_comm_key().as_ref() == Some(key) }
    pub(super) fn uses_comm(&self, key: &CommKey, cid: u64, cgen: u64) -> bool {
        self.target_comm == Some((cid, cgen)) || self.target_comm_key().as_ref() == Some(key) || (self.current_gpus.len() > 1 && CommKey::new(self.current_gpus.clone()) == *key)
    }
}

impl Core {
    pub fn elastic_reconfig_round(&self, job_id: JobId) -> Option<&ElasticReconfigRound> { self.elastic_reconfigs.get(&job_id) }
    pub fn active_elastic_reconfigs(&self) -> &BTreeMap<JobId, ElasticReconfigRound> { &self.elastic_reconfigs }
    fn matching_elastic_round(&self, gpu: &PhysicalGpuId, stamp: GangControlStamp) -> Option<JobId> {
        self.live_inc(gpu, stamp.worker_incarnation).then(|| self.elastic_reconfigs.get(&stamp.job_id)?.matches_stamp(gpu, stamp).then_some(stamp.job_id)).flatten()
    }
    fn running_allowed_widths(&self, run: &RunningJob) -> Vec<u32> {
        let raw = if run.allowed_widths.is_empty() { vec![1] } else { run.allowed_widths.clone() };
        sanitize_ulysses_degrees(&raw.into_iter().filter(|&w| run.is_gang_capable || w == 1).collect::<Vec<_>>(), self.gpus.len() as u32)
    }
    fn job_eligible_for_elastic(&self, at: Tick, job_id: JobId, run: &RunningJob) -> bool {
        run.elastic_gang_capable && run.canceling.is_none() && !run.is_not_yieldable(at)
            && run.borrowed_from_victim.is_none() && run.coresident_on.is_none() && run.standalone_on_gpu.is_none()
            && !self.preemptions.contains_key(&job_id) && !self.elastic_reconfigs.contains_key(&job_id)
            && !self.parent_suspended.contains_key(&job_id) && !run.gang_gpus.is_empty()
            && run.gang_gpus.iter().all(|g| !self.coresident_by_gpu.contains_key(g) && self.gpus.get(g).is_some_and(|r| r.is_live() && r.step_yield && matches!(r.state, GpuState::Busy { job_id: jid, phase: StagePhase::Denoise, .. } if jid == job_id)))
    }
    fn remaining_steps_and_ms(&self, run: &RunningJob) -> Option<(u64, u64)> {
        let r0 = self.gpus.get(run.gang_gpus.first()?)?;
        let step_ms = r0.last_step_ms.filter(|&m| m > 0);
        let rem_steps = match run.total_steps { Some(tot) => tot.saturating_sub(run.current_step), None => r0.remaining_ms? / step_ms? };
        Some((rem_steps, step_ms.map_or_else(|| r0.remaining_ms.unwrap_or(0), |ms| rem_steps.saturating_mul(ms))))
    }
    fn est_attach_ms(&self, run: &RunningJob, joining: &[PhysicalGpuId]) -> u64 {
        joining.iter().map(|g| {
            if !run.model_key.is_empty() && self.gpus.get(g).is_some_and(|r| r.warm_models.contains(&run.model_key)) { run.est_attach_warm_ms.unwrap_or(DEFAULT_ATTACH_VRAM_WARM_MS) }
            else if run.slab_id.is_some() { run.est_attach_warm_ms.unwrap_or(DEFAULT_ATTACH_HOST_WARM_MS) }
            else { run.est_attach_cold_ms.unwrap_or(if run.cold_load_ms > 0 { run.cold_load_ms } else { DEFAULT_ATTACH_COLD_MS }) }
        }).max().unwrap_or(0)
    }
    fn find_expand_target_gpus(&self, run: &RunningJob, target_width: usize, idle: &[PhysicalGpuId]) -> Option<Vec<PhysicalGpuId>> {
        let (cur, need) = (&run.gang_gpus, target_width.checked_sub(run.gang_gpus.len())?);
        if need == 0 || idle.len() < need { return None; }
        let idle_set: BTreeSet<&PhysicalGpuId> = idle.iter().collect();
        let score = |g: &PhysicalGpuId| { let r = &self.gpus[g]; (!run.model_key.is_empty() && r.warm_models.contains(&run.model_key), r.warm_models.is_empty(), -i64::from(r.ordinal)) };
        let build = |mut extra: Vec<PhysicalGpuId>| -> Option<Vec<PhysicalGpuId>> {
            if extra.len() != need { return None; }
            let mut tgt = cur.clone(); tgt.append(&mut extra);
            (!matches!(self.comms.get(&CommKey::new(tgt.clone())), Some(CommState::Aborting { .. }))).then_some(tgt)
        };
        match &self.topology {
            PairwiseTopology::SingleGpu => None,
            PairwiseTopology::NvSwitchFull | PairwiseTopology::PcieOnly => {
                let mut ranked = idle.to_vec(); ranked.sort_by(|a, b| score(b).cmp(&score(a)));
                let mut best = build(ranked[..need].to_vec())?;
                for (k, st) in &self.comms {
                    if matches!(st, CommState::Ready { .. }) && k.len() == target_width && cur.iter().all(|g| k.contains(g)) && k.0.iter().filter(|g| !cur.contains(g)).all(|g| idle_set.contains(g)) {
                        if let Some(cand) = build(k.0.iter().filter(|g| !cur.contains(g)).cloned().collect()) { best = cand; break; }
                    }
                }
                Some(best)
            }
            PairwiseTopology::NvLinkIslands { islands } => {
                if target_width <= islands.iter().map(Vec::len).max().unwrap_or(0) {
                    let isl = islands.iter().find(|i| cur.iter().all(|g| i.contains(g)))?;
                    let mut extra: Vec<_> = isl.iter().filter(|g| !cur.contains(g) && idle_set.contains(g)).cloned().collect();
                    extra.sort_by(|a, b| score(b).cmp(&score(a))); extra.truncate(need);
                    let cand = build(extra)?;
                    self.has_gang_subset_in(target_width, &cand.iter().cloned().collect()).then_some(cand)
                } else {
                    (0..islands.len()).find_map(|s| {
                        let mut u = Vec::new();
                        for isl in &islands[s..] {
                            u.extend(isl.iter().cloned());
                            if u.len() >= target_width {
                                return (u.len() == target_width && cur.iter().all(|g| u.contains(g)) && u.iter().filter(|g| !cur.contains(g)).all(|g| idle_set.contains(g)))
                                    .then(|| build(u.into_iter().filter(|g| !cur.contains(g)).collect())).flatten();
                            }
                        }
                        None
                    })
                }
            }
        }
    }
    fn enqueue_elastic_comm_init(&mut self, at: Tick, job_id: JobId, key: CommKey, cmds: &mut Vec<Command>) {
        if self.comms.get(&key).is_none() && !self.pending_comm_inits.iter().any(|p| p.job_id == job_id && p.key == key) {
            self.pending_comm_inits.push_back(PendingCommInit { key, job_id });
            self.pump_pending_comm_inits(at, cmds);
        }
    }

    pub(super) fn try_elastic_expand(&mut self, at: Tick, cmds: &mut Vec<Command>) {
        loop {
            let (ic, scaling) = (self.topology.to_interconnect_class(), Scaling::for_interconnect(self.topology.to_interconnect_class()));
            let mut best: Option<(u64, std::cmp::Reverse<JobId>, Vec<PhysicalGpuId>)> = None;
            for (&job_id, run) in &self.running {
                if !self.job_eligible_for_elastic(at, job_id, run) || run.reconfig_count >= MAX_RECONFIGS_PER_JOB || run.last_reconfig_at.is_some_and(|p| at.elapsed_since(p) < MIN_RECONFIG_COOLDOWN_MS) { continue; }
                let Some((rem_steps, rem_ms_w)) = self.remaining_steps_and_ms(run).filter(|&(s, ms)| s >= MIN_EXPAND_REMAINING_STEPS && ms > 0) else { continue };
                let _ = rem_steps;
                let cur_w = run.gang_gpus.len() as u32;
                let idle: Vec<_> = self.ordered_gpus().into_iter().filter(|g| {
                    let r = &self.gpus[g];
                    r.registered && r.step_yield && matches!(r.state, GpuState::Healthy { .. }) && !self.aborting_init_gpus.contains_key(g) && !self.has_suspended_parent_on_gpu(g) && r.total_vram >= run.per_rank_vram_bytes && r.avail_vram() >= run.per_rank_vram_bytes
                }).collect();
                for w_new in self.running_allowed_widths(run).into_iter().filter(|&w| w > cur_w) {
                    if !run.explicit_width && run.workload_tokens > 0 && run.workload_tokens < min_tokens_for_width(ic, w_new, 0, 0) { continue; }
                    let Some(target_gpus) = self.find_expand_target_gpus(run, w_new as usize, &idle) else { continue };
                    let joining: Vec<_> = target_gpus.iter().filter(|g| !run.gang_gpus.contains(g)).cloned().collect();
                    if self.host_budget_limit_bytes > 0 && self.committed_host_ram_excluding(None, &joining).saturating_add(run.per_rank_host_ram_bytes.saturating_mul(joining.len() as u64)) > self.host_budget_limit_bytes { continue; }
                    let est_rem_new = ((rem_ms_w as f64) * (scaling.at(w_new) / scaling.at(cur_w))).round() as u64;
                    let (savings_ms, attach_ms) = (rem_ms_w.saturating_sub(est_rem_new), self.est_attach_ms(run, &joining));
                    if savings_ms <= attach_ms.saturating_add(EXPAND_SAFETY_MARGIN_MS) { continue; }
                    let key = (savings_ms.saturating_sub(attach_ms), std::cmp::Reverse(job_id), target_gpus);
                    if best.as_ref().is_none_or(|b| (key.0, key.1) > (b.0, b.1)) { best = Some(key); }
                }
            }
            let Some((_, std::cmp::Reverse(job_id), target_gpus)) = best else { break };
            self.start_elastic_expand(at, job_id, target_gpus, cmds);
        }
    }

    fn start_elastic_expand(&mut self, at: Tick, job_id: JobId, target_gpus: Vec<PhysicalGpuId>, cmds: &mut Vec<Command>) {
        let Some(run) = self.running.get(&job_id) else { return };
        if target_gpus.len() <= run.gang_gpus.len() || target_gpus.first() != run.gang_gpus.first() { return; }
        let (attempt_id, scope_id, current_gpus, group_generation, vram_budget_bytes, per_rank_host, credit_ceil, slab_id, slab_bytes) = (run.attempt_id, run.scope_id, run.gang_gpus.clone(), run.comm.map_or(0, |(_, g)| g), run.per_rank_vram_bytes, run.per_rank_host_ram_bytes, run.effective_host_ram_credit_bytes(), run.slab_id.clone(), run.shared_slab_bytes);
        let joining: Vec<_> = target_gpus.iter().filter(|g| !current_gpus.contains(g)).cloned().collect();
        let host_ram_credit_bytes = if self.host_budget_limit_bytes == 0 { 0 } else { credit_ceil.min(self.host_budget_limit_bytes.saturating_sub(self.committed_host_ram_excluding(None, &joining)) / (joining.len().max(1) as u64)).max(per_rank_host) };
        self.next_pause_epoch = self.next_pause_epoch.saturating_add(1);
        let rank_incarnations: BTreeMap<_, _> = target_gpus.iter().map(|g| (g.clone(), self.gpus[g].incarnation)).collect();
        let key = CommKey::new(target_gpus.clone());
        let target_comm = match self.comms.get(&key) { Some(CommState::Ready { comm_id, comm_generation, .. }) => Some((*comm_id, *comm_generation)), _ => None };
        let comm_ready = target_comm.is_some();
        let round = ElasticReconfigRound { job_id, attempt_id, direction: ElasticDirection::Expand, group_generation, reconfig_epoch: self.next_pause_epoch, current_gpus, target_gpus: target_gpus.clone(), target_comm, rank_incarnations, phase: ElasticReconfigPhase::StagingNewRanks { staged_ranks: BTreeSet::new(), comm_ready } };
        self.host_ram_by_job.insert(job_id, per_rank_host.saturating_mul(target_gpus.len() as u64));
        for g in &joining {
            if let Some(ref sid) = slab_id {
                let cnt = self.gpu_attached_slabs.entry(g.clone()).or_default().entry(sid.clone()).or_insert(0);
                if *cnt == 0 { cmds.push(Command::AttachSharedSlab { gpu: g.clone(), worker_incarnation: self.gpus[g].incarnation, slab_id: sid.clone(), byte_len: slab_bytes }); }
                *cnt += 1;
            }
            if let Some(r) = self.gpus.get_mut(g) { r.state = GpuState::StagingForExpand { target_job: job_id }; }
            cmds.push(Command::StageExpandRank { stamp: round.stamp_for(g), job_id, attempt_id, scope_id, gpu: g.clone(), worker_incarnation: round.rank_incarnations[g], target_gpus: target_gpus.clone(), target_comm_id: target_comm.map(|(c, _)| c), target_comm_gen: target_comm.map(|(_, g)| g), vram_budget_bytes, host_ram_credit_bytes });
        }
        self.elastic_reconfigs.insert(job_id, round);
        if !comm_ready { self.enqueue_elastic_comm_init(at, job_id, key, cmds); }
    }

    fn host_ram_fits_with_contract(&self, spec: &JobSpec, victim_id: JobId, detached: &[PhysicalGpuId], spec_w: usize) -> bool {
        if self.host_budget_limit_bytes == 0 { return true; }
        let released = self.running.get(&victim_id).map_or(0, |v| detached.iter().map(|g| v.per_rank_host_ram_bytes.max(self.gpus.get(g).filter(|r| r.nvml_free.is_some()).map_or(0, |r| r.host_used))).fold(0u64, u64::saturating_add));
        let delta_slab = slab_key_for(spec).filter(|k| !self.shared_slabs.contains_key(k)).map_or(0, |_| spec.shared_slab_bytes);
        self.committed_host_ram_excluding(Some(spec.id), detached).saturating_sub(released).saturating_add(spec.per_rank_host_ram_bytes.saturating_mul(spec_w as u64)).saturating_add(delta_slab) <= self.host_budget_limit_bytes
    }
    fn spec_fits_after_release(&self, spec: &JobSpec, victim_id: JobId, detached: &[PhysicalGpuId]) -> bool {
        let mut avail: BTreeSet<PhysicalGpuId> = self.ordered_gpus().into_iter().filter(|g| {
            let r = &self.gpus[g];
            r.registered && !self.aborting_init_gpus.contains_key(g) && (matches!(r.state, GpuState::Healthy { .. }) || matches!(r.state, GpuState::DrainingForGang { target_job } if target_job == spec.id)) && r.total_vram >= spec.per_rank_vram_bytes && r.avail_vram() >= spec.per_rank_vram_bytes
        }).collect();
        for g in detached { if self.gpus.get(g).is_some_and(|r| r.is_live() && r.total_vram >= spec.per_rank_vram_bytes) { avail.insert(g.clone()); } }
        self.feasible_widths(spec).into_iter().any(|w| (w == 1 || avail.iter().filter(|g| !self.has_suspended_parent_on_gpu(g)).count() >= w as usize) && self.has_gang_subset_in(w as usize, &avail) && self.host_ram_fits_with_contract(spec, victim_id, detached, w as usize))
    }

    pub(super) fn try_elastic_contract_for(&mut self, at: Tick, spec: &JobSpec, cmds: &mut Vec<Command>) -> bool {
        let (spec_prio, has_parked) = (spec.priority.scheduling_class(), self.has_parked_gpu_ancestor(spec));
        let spec_starved = self.queued.get(&spec.id).is_some_and(|e| (spec_prio == JobPriority::Background && at.elapsed_since(spec.enqueued_at) >= BACKGROUND_STARVE_AGE_MS) || (spec_prio.is_non_interactive() && (e.skips >= MAX_STARVE_SKIPS || at.elapsed_since(spec.enqueued_at) >= MAX_STARVE_AGE_MS)));
        if spec_prio == JobPriority::Interactive && !has_parked && self.interactive_consecutive >= MAX_INTERACTIVE_CONSECUTIVE { return false; }
        if self.elastic_reconfigs.values().any(|r| r.direction == ElasticDirection::Contract && { let det: Vec<_> = r.detached_gpus().into_iter().cloned().collect(); !det.is_empty() && self.spec_fits_after_release(spec, r.job_id, &det) }) { return true; }
        let mut best: Option<(bool, usize, std::cmp::Reverse<JobId>, JobId, Vec<PhysicalGpuId>)> = None;
        for (&vid, run) in &self.running {
            if run.gang_gpus.len() <= 1 || !self.job_eligible_for_elastic(at, vid, run) || self.running_has_parked_gpu_ancestor(vid) { continue; }
            let run_prio = run.priority.scheduling_class();
            if !(has_parked || spec_prio > run_prio || spec_starved || spec_prio == JobPriority::Interactive) { continue; }
            let cur_w = run.gang_gpus.len() as u32;
            for w_new in self.running_allowed_widths(run).into_iter().rev().filter(|&w| w > 0 && w < cur_w) {
                let (target_gpus, detached) = (run.gang_gpus[..w_new as usize].to_vec(), run.gang_gpus[w_new as usize..].to_vec());
                if w_new > 1 && (!self.has_gang_subset_in(w_new as usize, &target_gpus.iter().cloned().collect()) || matches!(self.comms.get(&CommKey::new(target_gpus.clone())), Some(CommState::Aborting { .. }))) { continue; }
                if !self.spec_fits_after_release(spec, vid, &detached) { continue; }
                let cand = (run_prio == JobPriority::Background, run.gang_gpus.len(), std::cmp::Reverse(vid), vid, target_gpus);
                if best.as_ref().is_none_or(|b| (cand.0, cand.1, cand.2) > (b.0, b.1, b.2)) { best = Some(cand); }
                break;
            }
        }
        let Some((_, _, _, vid, target_gpus)) = best else { return false };
        self.start_elastic_contract(at, vid, target_gpus, cmds);
        true
    }

    fn start_elastic_contract(&mut self, at: Tick, job_id: JobId, target_gpus: Vec<PhysicalGpuId>, cmds: &mut Vec<Command>) {
        let Some(run) = self.running.get(&job_id) else { return };
        if target_gpus.is_empty() || target_gpus.len() >= run.gang_gpus.len() || target_gpus.first() != run.gang_gpus.first() { return; }
        let (attempt_id, current_gpus, group_generation) = (run.attempt_id, run.gang_gpus.clone(), run.comm.map_or(0, |(_, g)| g));
        self.next_pause_epoch = self.next_pause_epoch.saturating_add(1);
        let rank_incarnations: BTreeMap<_, _> = current_gpus.iter().map(|g| (g.clone(), self.gpus[g].incarnation)).collect();
        let target_comm_key = (target_gpus.len() > 1).then(|| CommKey::new(target_gpus.clone()));
        let target_comm = target_comm_key.as_ref().and_then(|k| match self.comms.get(k) { Some(CommState::Ready { comm_id, comm_generation, .. }) => Some((*comm_id, *comm_generation)), _ => None });
        let comm_ready = target_gpus.len() == 1 || target_comm.is_some();
        let round = ElasticReconfigRound { job_id, attempt_id, direction: ElasticDirection::Contract, group_generation, reconfig_epoch: self.next_pause_epoch, current_gpus, target_gpus, target_comm, rank_incarnations, phase: if comm_ready { ElasticReconfigPhase::FencingStepBoundary { stopped: BTreeMap::new() } } else { ElasticReconfigPhase::StagingNewRanks { staged_ranks: BTreeSet::new(), comm_ready: false } } };
        self.elastic_reconfigs.insert(job_id, round);
        if comm_ready { self.emit_fence_commands(job_id, cmds); }
        else if let Some(key) = target_comm_key { self.enqueue_elastic_comm_init(at, job_id, key, cmds); }
    }

    fn emit_fence_commands(&self, job_id: JobId, cmds: &mut Vec<Command>) {
        let Some(round) = self.elastic_reconfigs.get(&job_id) else { return };
        let tag = match round.direction { ElasticDirection::Expand => "elastic_expand", ElasticDirection::Contract => "elastic_contract" };
        let (reason, anchor) = (format!("{tag}:{}->{}", round.current_gpus.len(), round.target_gpus.len()), round.current_gpus[0].clone());
        for g in &round.current_gpus { cmds.push(Command::SuspendGang { stamp: round.stamp_for(g), job_id, gpu: g.clone(), worker_incarnation: round.rank_incarnations[g], lending_gpu: anchor.clone(), is_lender: false, reason: reason.clone() }); }
    }
    fn try_advance_staging_to_fence(&mut self, job_id: JobId, cmds: &mut Vec<Command>) {
        if !self.elastic_reconfigs.get(&job_id).is_some_and(|r| matches!(&r.phase, ElasticReconfigPhase::StagingNewRanks { staged_ranks, comm_ready } if *comm_ready && staged_ranks.len() == r.joining_gpus().len())) { return; }
        if let Some(round) = self.elastic_reconfigs.get_mut(&job_id) { round.phase = ElasticReconfigPhase::FencingStepBoundary { stopped: BTreeMap::new() }; }
        self.emit_fence_commands(job_id, cmds);
    }
    fn detach_slab_on_gpus(&mut self, gpus: &[PhysicalGpuId], slab_id: Option<&str>, cmds: &mut Vec<Command>) {
        let Some(sid) = slab_id else { return };
        for gpu in gpus {
            if self.gpu_attached_slabs.get_mut(gpu).and_then(|m| { let c = m.get_mut(sid)?; *c = c.saturating_sub(1); if *c == 0 { m.remove(sid); Some(true) } else { Some(false) } }).unwrap_or(false) {
                if let Some(r) = self.gpus.get(gpu).filter(|r| r.is_live()) { cmds.push(Command::DetachSharedSlab { gpu: gpu.clone(), worker_incarnation: r.incarnation, slab_id: sid.to_owned() }); }
            }
        }
    }
    fn cleanup_unused_elastic_comm(&mut self, key: &CommKey, reason: &str, cmds: &mut Vec<Command>) {
        if self.elastic_reconfigs.values().any(|r| r.needs_comm_key(key)) { return; }
        let act = match self.comms.get(key) { Some(CommState::Minting { comm_id, comm_generation, waiting_jobs }) if waiting_jobs.is_empty() => Some((false, *comm_id, *comm_generation)), Some(CommState::Initializing { comm_id, comm_generation, waiting_jobs, .. }) if waiting_jobs.is_empty() => Some((true, *comm_id, *comm_generation)), _ => None };
        if let Some((was_init, cid, cgen)) = act {
            if self.active_comm_init.as_ref() == Some(key) { self.active_comm_init = None; }
            if was_init { self.abort_comm_peers(key, cid, cgen, None, reason, cmds); } else { self.comms.remove(key); self.comm_last_used.remove(key); }
        }
    }
    fn release_joining_ranks(&mut self, at: Tick, round: &ElasticReconfigRound, slab_id: Option<&str>, exclude_dead: Option<&PhysicalGpuId>, reason: &str, cmds: &mut Vec<Command>) {
        let joining: Vec<_> = round.joining_gpus().into_iter().cloned().collect();
        if !round.has_staging_ranks() || joining.is_empty() { return; }
        self.detach_slab_on_gpus(&joining, slab_id, cmds);
        for g in &joining {
            if exclude_dead == Some(g) { continue; }
            if let Some(r) = self.gpus.get(g).filter(|r| r.is_live()) { cmds.push(Command::CancelExpandStage { stamp: round.stamp_for(g), job_id: round.job_id, gpu: g.clone(), worker_incarnation: r.incarnation, reason: reason.to_owned() }); }
            if let Some(r) = self.gpus.get_mut(g).filter(|r| matches!(r.state, GpuState::StagingForExpand { target_job } if target_job == round.job_id)) { r.state = GpuState::Healthy { idle_since: at }; }
        }
    }
    fn cancel_elastic_round_keep_job(&mut self, at: Tick, job_id: JobId, exclude_dead: Option<&PhysicalGpuId>, resume_stopped: bool, reason: &str, cmds: &mut Vec<Command>) {
        let Some(round) = self.elastic_reconfigs.remove(&job_id) else { return };
        self.pending_comm_inits.retain(|p| !(p.job_id == job_id && round.target_comm_key().as_ref() == Some(&p.key)));
        let slab = self.running.get(&job_id).and_then(|r| r.slab_id.clone());
        self.release_joining_ranks(at, &round, slab.as_deref(), exclude_dead, reason, cmds);
        if round.has_staging_ranks() && !round.joining_gpus().is_empty() {
            if let Some(run) = self.running.get(&job_id) { self.host_ram_by_job.insert(job_id, run.per_rank_host_ram_bytes.saturating_mul(round.current_gpus.len() as u64)); }
        }
        if resume_stopped {
            if let ElasticReconfigPhase::FencingStepBoundary { stopped } = &round.phase {
                if self.running.get(&job_id).is_some_and(|r| r.canceling.is_none()) {
                    let (mut awaiting_ack, mut awaiting_resume) = (BTreeSet::new(), BTreeMap::new());
                    for (peer, &step_idx) in stopped {
                        let inc = round.rank_incarnations[peer];
                        if self.live_inc(peer, inc) { cmds.push(Command::ResumeGang { stamp: round.stamp_for(peer), job_id, gpu: peer.clone(), worker_incarnation: inc, step_idx }); awaiting_resume.insert(peer.clone(), step_idx); }
                    }
                    for peer in &round.current_gpus { if !stopped.contains_key(peer) && exclude_dead != Some(peer) && self.live_inc(peer, round.rank_incarnations[peer]) { awaiting_ack.insert(peer.clone()); } }
                    if !awaiting_ack.is_empty() || !awaiting_resume.is_empty() { self.aborting_reconfigs.insert((job_id, round.reconfig_epoch), AbortingRound { victim_job_id: job_id, attempt_id: round.attempt_id, group_generation: round.group_generation, pause_epoch: round.reconfig_epoch, gang_gpus: round.current_gpus.clone(), rank_incarnations: round.rank_incarnations.clone(), awaiting_ack, awaiting_resume }); }
                }
            }
        }
        if let Some(key) = round.target_comm_key() { self.cleanup_unused_elastic_comm(&key, reason, cmds); }
    }
    fn abort_elastic_job_fail_closed(&mut self, at: Tick, job_id: JobId, reason: String, cmds: &mut Vec<Command>) {
        self.aborting_reconfigs.retain(|&(jid, _), _| jid != job_id);
        let Some(round) = self.elastic_reconfigs.remove(&job_id) else { return };
        self.pending_comm_inits.retain(|p| p.job_id != job_id);
        let run = self.running.remove(&job_id);
        let slab = run.as_ref().and_then(|r| r.slab_id.as_deref());
        self.release_joining_ranks(at, &round, slab, None, &reason, cmds);
        let active_gpus = run.as_ref().map_or_else(|| round.current_gpus.clone(), |r| r.gang_gpus.clone());
        self.release_job_resources(job_id, &active_gpus, slab, cmds);
        if active_gpus.len() > 1 {
            let key = CommKey::new(active_gpus.clone());
            if let Some(st @ (CommState::Ready { .. } | CommState::Initializing { .. })) = self.comms.get(&key).cloned() {
                let (cid, cgen) = st.ids();
                if self.active_comm_init.as_ref() == Some(&key) { self.active_comm_init = None; }
                self.abort_comm_peers(&key, cid, cgen, None, &reason, cmds);
            }
        }
        for g in &active_gpus {
            if let Some(r) = self.gpus.get_mut(g) {
                if r.is_live() { cmds.push(Command::CancelWorkerJob { job_id, gpu: g.clone(), worker_incarnation: r.incarnation, reason: reason.clone() }); }
                if matches!(r.state, GpuState::Busy { job_id: jid, .. } if jid == job_id) { r.busy_report_received = false; (r.state, r.remaining_ms, r.last_step_ms) = (GpuState::Healthy { idle_since: at }, None, None); }
            }
        }
        cmds.push(Command::FailJob { job_id, reason });
        self.prune_fairness_state(); self.pump_all(at, cmds);
    }

    pub(super) fn on_expand_rank_staged(&mut self, at: Tick, stamp: GangControlStamp, gpu: PhysicalGpuId, ready: bool, detail: Option<String>, cmds: &mut Vec<Command>) {
        let Some(job_id) = self.matching_elastic_round(&gpu, stamp) else { return };
        if !self.elastic_reconfigs.get(&job_id).is_some_and(|r| matches!(r.phase, ElasticReconfigPhase::StagingNewRanks { .. }) && r.target_gpus.contains(&gpu) && !r.current_gpus.contains(&gpu)) { return; }
        if !ready || self.running.get(&job_id).is_none_or(|r| r.canceling.is_some()) {
            self.cancel_elastic_round_keep_job(at, job_id, None, false, &detail.unwrap_or_else(|| "expand_rank_stage_failed".into()), cmds);
            if let Some(run) = self.running.get_mut(&job_id) { run.last_reconfig_at = Some(at); }
            self.pump_all(at, cmds); return;
        }
        if let Some(ElasticReconfigRound { phase: ElasticReconfigPhase::StagingNewRanks { staged_ranks, .. }, .. }) = self.elastic_reconfigs.get_mut(&job_id) { staged_ranks.insert(gpu); }
        self.try_advance_staging_to_fence(job_id, cmds);
    }
    pub(super) fn on_elastic_comm_ready(&mut self, _at: Tick, key: &CommKey, comm_id: u64, comm_generation: u64, cmds: &mut Vec<Command>) {
        for job_id in self.elastic_reconfigs.iter().filter(|(_, r)| r.needs_comm_key(key)).map(|(&id, _)| id).collect::<Vec<_>>() {
            if let Some(round) = self.elastic_reconfigs.get_mut(&job_id) { round.target_comm = Some((comm_id, comm_generation)); if let ElasticReconfigPhase::StagingNewRanks { comm_ready, .. } = &mut round.phase { *comm_ready = true; } }
            self.try_advance_staging_to_fence(job_id, cmds);
        }
    }
    pub(super) fn on_elastic_comm_failed(&mut self, at: Tick, key: &CommKey, reason: &str, cmds: &mut Vec<Command>) {
        for job_id in self.elastic_reconfigs.iter().filter(|(_, r)| r.needs_comm_key(key)).map(|(&id, _)| id).collect::<Vec<_>>() {
            self.cancel_elastic_round_keep_job(at, job_id, None, false, reason, cmds);
            if let Some(run) = self.running.get_mut(&job_id) { run.last_reconfig_at = Some(at); }
        }
    }
    pub(super) fn on_gang_reconfig_stopped(&mut self, at: Tick, stamp: GangControlStamp, gpu: PhysicalGpuId, step_idx: u64, collectives_drained: bool, cmds: &mut Vec<Command>) {
        if let Some(job_id) = self.matching_elastic_round(&gpu, stamp) {
            if !self.elastic_reconfigs.get(&job_id).is_some_and(|r| matches!(r.phase, ElasticReconfigPhase::FencingStepBoundary { .. }) && r.current_gpus.contains(&gpu)) { return; }
            if self.running.get(&job_id).is_none_or(|r| r.canceling.is_some()) {
                let why = self.running.get(&job_id).and_then(|r| r.canceling.clone()).unwrap_or_else(|| "canceled".into());
                self.cancel_elastic_round_keep_job(at, job_id, None, false, &why, cmds); self.pump_all(at, cmds); return;
            }
            if !collectives_drained { self.abort_elastic_job_fail_closed(at, job_id, format!("gang reconfig stopped at step {step_idx} without collectives_drained proof"), cmds); return; }
            let (skewed, done) = {
                let Some(round) = self.elastic_reconfigs.get_mut(&job_id) else { return };
                let ElasticReconfigPhase::FencingStepBoundary { stopped } = &mut round.phase else { return };
                let skew = stopped.values().any(|&s| s != step_idx);
                stopped.insert(gpu, step_idx);
                let done = !skew && stopped.len() == round.current_gpus.len();
                if done { round.phase = ElasticReconfigPhase::ApplyingReconfig { step_idx, resumed: BTreeSet::new() }; }
                (skew, done)
            };
            if skewed { self.abort_elastic_job_fail_closed(at, job_id, format!("gang step_idx skew during elastic reconfig at step {step_idx}"), cmds); }
            else if done { self.apply_elastic_reconfig(at, job_id, step_idx, cmds); }
            return;
        }
        if !self.live_inc(&gpu, stamp.worker_incarnation) { return; }
        let key = (stamp.job_id, stamp.pause_epoch);
        if self.running.get(&stamp.job_id).is_none_or(|r| r.canceling.is_some()) { self.aborting_reconfigs.remove(&key); return; }
        if let Some(ab) = self.aborting_reconfigs.get_mut(&key).filter(|ab| ab.matches_stamp(&gpu, stamp)) {
            ab.awaiting_ack.remove(&gpu); ab.awaiting_resume.insert(gpu.clone(), step_idx);
            cmds.push(Command::ResumeGang { stamp: ab.stamp_for(&gpu), job_id: stamp.job_id, gpu: gpu.clone(), worker_incarnation: ab.rank_incarnations[&gpu], step_idx });
        }
    }
    fn apply_elastic_reconfig(&mut self, at: Tick, job_id: JobId, step_idx: u64, cmds: &mut Vec<Command>) {
        let Some(round) = self.elastic_reconfigs.get(&job_id).cloned() else { return };
        let (target_gpus, target_comm, new_w, old_w) = (round.target_gpus.clone(), round.target_comm, round.target_gpus.len() as u32, round.current_gpus.len() as u32);
        let (detached, cid, cgen, slab) = (round.detached_gpus().into_iter().cloned().collect::<Vec<_>>(), target_comm.map(|(c, _)| c), target_comm.map(|(_, g)| g), self.running.get(&job_id).and_then(|r| r.slab_id.clone()));
        if !detached.is_empty() {
            self.detach_slab_on_gpus(&detached, slab.as_deref(), cmds);
            for g in &detached {
                cmds.push(Command::ReconfigGang { stamp: round.stamp_for(g), job_id, gpu: g.clone(), worker_incarnation: round.rank_incarnations[g], target_gpus: target_gpus.clone(), new_rank: 0, new_world_size: new_w, target_comm_id: cid, target_comm_gen: cgen, step_idx, detach: true });
                if let Some(r) = self.gpus.get_mut(g) { if r.busy_report_received { r.nvml_free = None; } r.busy_report_received = false; (r.state, r.remaining_ms, r.last_step_ms) = (GpuState::Healthy { idle_since: at }, None, None); }
            }
        }
        let sc = Scaling::for_interconnect(self.topology.to_interconnect_class());
        let ratio = sc.at(new_w) / sc.at(old_w);
        let (anchor_step, anchor_rem) = self.gpus.get(&target_gpus[0]).map_or((None, None), |r| (r.last_step_ms.map(|m| ((m as f64) * ratio).round().max(1.0) as u64), r.remaining_ms.map(|m| ((m as f64) * ratio).round() as u64)));
        if let Some(run) = self.running.get_mut(&job_id) { (run.gang_gpus, run.comm, run.current_step) = (target_gpus.clone(), target_comm, step_idx); self.host_ram_by_job.insert(job_id, run.per_rank_host_ram_bytes.saturating_mul(u64::from(new_w))); }
        if target_comm.is_some() && target_gpus.len() > 1 { self.touch_comm_used(&CommKey::new(target_gpus.clone())); }
        for (new_rank, g) in target_gpus.iter().enumerate() {
            if let Some(r) = self.gpus.get_mut(g) { if !round.current_gpus.contains(g) { r.busy_report_received = false; } (r.state, r.last_step_ms, r.remaining_ms) = (GpuState::Busy { job_id, gang_gpus: target_gpus.clone(), phase: StagePhase::Denoise }, anchor_step, anchor_rem); }
            cmds.push(Command::ReconfigGang { stamp: round.stamp_for(g), job_id, gpu: g.clone(), worker_incarnation: round.rank_incarnations[g], target_gpus: target_gpus.clone(), new_rank: new_rank as u32, new_world_size: new_w, target_comm_id: cid, target_comm_gen: cgen, step_idx, detach: false });
        }
        if !detached.is_empty() { self.pump_all(at, cmds); }
    }
    pub(super) fn on_gang_reconfig_resumed(&mut self, at: Tick, stamp: GangControlStamp, gpu: PhysicalGpuId, step_idx: u64, new_world_size: u32, cmds: &mut Vec<Command>) {
        if let Some(job_id) = self.matching_elastic_round(&gpu, stamp) {
            let done = {
                let Some(round) = self.elastic_reconfigs.get_mut(&job_id) else { return };
                let ElasticReconfigPhase::ApplyingReconfig { step_idx: exp, resumed } = &mut round.phase else { return };
                if step_idx != *exp || new_world_size != round.target_gpus.len() as u32 || !round.target_gpus.contains(&gpu) { return; }
                resumed.insert(gpu); resumed.len() == round.target_gpus.len()
            };
            if !done { return; }
            self.elastic_reconfigs.remove(&job_id);
            if let Some(run) = self.running.get_mut(&job_id) { run.reconfig_count = run.reconfig_count.saturating_add(1); run.last_reconfig_at = Some(at); run.current_step = step_idx; }
            self.pump_all(at, cmds); return;
        }
        self.on_aborting_reconfig_resumed(&gpu, stamp, step_idx);
    }
    pub(super) fn on_aborting_reconfig_resumed(&mut self, gpu: &PhysicalGpuId, stamp: GangControlStamp, step_idx: u64) {
        if !self.live_inc(gpu, stamp.worker_incarnation) { return; }
        let key = (stamp.job_id, stamp.pause_epoch);
        if self.aborting_reconfigs.get_mut(&key).filter(|ab| ab.matches_stamp(gpu, stamp)).is_some_and(|ab| { ab.awaiting_ack.remove(gpu); if ab.awaiting_resume.get(gpu).copied() == Some(step_idx) { ab.awaiting_resume.remove(gpu); } ab.is_settled() }) { self.aborting_reconfigs.remove(&key); }
    }
    pub(super) fn on_gang_reconfig_rejected(&mut self, at: Tick, stamp: GangControlStamp, gpu: PhysicalGpuId, reason: String, cmds: &mut Vec<Command>) {
        if let Some(job_id) = self.matching_elastic_round(&gpu, stamp) {
            match self.elastic_reconfigs[&job_id].phase {
                ElasticReconfigPhase::StagingNewRanks { .. } | ElasticReconfigPhase::FencingStepBoundary { .. } => {
                    self.cancel_elastic_round_keep_job(at, job_id, Some(&gpu), true, &reason, cmds);
                    if let Some(run) = self.running.get_mut(&job_id) { run.last_reconfig_at = Some(at); run.not_yieldable = Some(NotYieldableGuard { until: None }); }
                    self.pump_all(at, cmds);
                }
                ElasticReconfigPhase::ApplyingReconfig { .. } => self.abort_elastic_job_fail_closed(at, job_id, format!("gang reconfig rejected during apply: {reason}"), cmds),
            }
            return;
        }
        if !self.live_inc(&gpu, stamp.worker_incarnation) { return; }
        let key = (stamp.job_id, stamp.pause_epoch);
        if self.aborting_reconfigs.get_mut(&key).filter(|ab| ab.matches_stamp(&gpu, stamp)).is_some_and(|ab| { ab.awaiting_ack.remove(&gpu); ab.is_settled() }) { self.aborting_reconfigs.remove(&key); }
    }
    pub(super) fn on_job_canceled_for_elastic(&mut self, at: Tick, job_id: JobId, reason: &str, cmds: &mut Vec<Command>) {
        self.aborting_reconfigs.retain(|&(jid, _), _| jid != job_id);
        let had_staging = self.elastic_reconfigs.get(&job_id).is_some_and(|r| r.has_staging_ranks() && !r.joining_gpus().is_empty());
        self.cancel_elastic_round_keep_job(at, job_id, None, false, reason, cmds);
        if had_staging { self.pump_all(at, cmds); }
    }
    pub(super) fn on_non_yieldable_phase_for_elastic(&mut self, at: Tick, job_id: JobId, cmds: &mut Vec<Command>) {
        if matches!(self.elastic_reconfigs.get(&job_id).map(|r| &r.phase), Some(ElasticReconfigPhase::StagingNewRanks { .. })) {
            self.cancel_elastic_round_keep_job(at, job_id, None, false, "entered_non_yieldable_phase", cmds); self.pump_all(at, cmds);
        }
    }
    pub(super) fn on_job_finished_for_elastic(&mut self, at: Tick, job_id: JobId, slab_id: Option<&str>, cmds: &mut Vec<Command>) {
        self.aborting_reconfigs.retain(|&(jid, _), _| jid != job_id);
        let Some(round) = self.elastic_reconfigs.remove(&job_id) else { return };
        self.pending_comm_inits.retain(|p| p.job_id != job_id);
        self.release_joining_ranks(at, &round, slab_id, None, "job_finished", cmds);
        if let Some(key) = round.target_comm_key() { self.cleanup_unused_elastic_comm(&key, "job_finished", cmds); }
    }
    pub(super) fn on_gpu_down_for_elastic(&mut self, at: Tick, dead: &PhysicalGpuId, msg: &str, cmds: &mut Vec<Command>) {
        self.aborting_reconfigs.retain(|_, ab| !ab.gang_gpus.contains(dead));
        let affected: Vec<_> = self.elastic_reconfigs.iter().filter_map(|(&jid, r)| (r.current_gpus.contains(dead) || r.target_gpus.contains(dead)).then_some((jid, !r.current_gpus.contains(dead) && r.has_staging_ranks()))).collect();
        for (job_id, joining_only) in affected { self.cancel_elastic_round_keep_job(at, job_id, Some(dead), joining_only, msg, cmds); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scheduler::types::{Event, GpuDeviceInfo};
    use executor_api::{GpuResidency, ResidentModel, ResidencyTier};

    const GIB: u64 = 1 << 30;
    fn gpu(n: u32) -> PhysicalGpuId { PhysicalGpuId::new(format!("GPU-{n}")) }
    fn boot(n: u32, topo: PairwiseTopology, vram_gib: u64, host_gib: u64) -> Core {
        let mut c = Core::new();
        let _ = c.apply(Tick(0), Event::BootTopology { gpus: (0..n).map(|i| GpuDeviceInfo { gpu: gpu(i), ordinal: i, total_vram_bytes: vram_gib * GIB }).collect(), topology: topo, host_budget_limit_bytes: host_gib * GIB });
        for i in 0..n { let _ = c.apply(Tick(1), Event::WorkerRegistered { gpu: gpu(i), worker_incarnation: 1, step_yield: true, nccl_version: 23203, can_serve_concurrent_borrower: false }); }
        c
    }
    fn elastic_job(id: u64, widths: Vec<u32>, steps: u64, slab_gib: u64) -> JobSpec {
        JobSpec { id: JobId(id), priority: JobPriority::Normal, model_key: "minimax-h3".into(), allowed_widths: widths, is_gang_capable: true, elastic_gang_capable: true, total_steps: Some(steps), per_rank_vram_bytes: 16 * GIB, per_rank_host_ram_bytes: 2 * GIB, shared_slab_bytes: slab_gib * GIB, cold_load_ms: 8_000, ..JobSpec::default() }
    }
    fn interactive_job(id: u64, vram_gib: u64) -> JobSpec {
        JobSpec { id: JobId(id), priority: JobPriority::Interactive, model_key: "qwen4".into(), allowed_widths: vec![1], per_rank_vram_bytes: vram_gib * GIB, per_rank_host_ram_bytes: 2 * GIB, ..JobSpec::default() }
    }
    fn denoise(c: &mut Core, t: u64, id: u64, g: PhysicalGpuId, step_ms: u64, rem_ms: u64) -> Vec<Command> {
        c.apply(Tick(t), Event::JobProgress { job_id: JobId(id), gpu: g, phase: StagePhase::Denoise, step_ms: Some(step_ms), remaining_ms: Some(rem_ms) })
    }
    fn warm_gpu(c: &mut Core, t: u64, n: u32, model: &str) {
        let _ = c.apply(Tick(t), Event::ResidencyReport { gpu: gpu(n), worker_incarnation: 1, residency: GpuResidency { gpu: gpu(n), local_ordinal: n, worker_incarnation: 1, nvml_free_bytes: 40 * GIB, varena_reclaimable_bytes: 8 * GIB, quiescent: true, resident_models: vec![ResidentModel { construction: model.into(), gpu: n, tier: ResidencyTier::Gpu, ..Default::default() }], ..Default::default() } });
    }
    fn complete_mint(c: &mut Core, t: u64, cmds: &[Command]) -> Vec<Command> {
        let Some((cid, cgen, gpus)) = cmds.iter().find_map(|x| match x { Command::MintNcclUniqueId { comm_id, comm_generation, gang_gpus, .. } => Some((*comm_id, *comm_generation, gang_gpus.clone())), _ => None }) else { return Vec::new() };
        let _ = c.apply(Tick(t), Event::NcclUniqueIdMinted { comm_id: cid, comm_generation: cgen, gang_gpus: gpus.clone(), unique_id_b64: "U".into(), worker_incarnation: 1 });
        gpus.iter().flat_map(|g| c.apply(Tick(t + 1), Event::NcclCommReady { comm_id: cid, comm_generation: cgen, gang_gpus: gpus.clone(), gpu: g.clone(), worker_incarnation: 1, comm_vram_bytes: 64 << 20 })).collect()
    }
    fn start_elastic_gang(c: &mut Core, spec: JobSpec, t: u64) -> Vec<Command> {
        let id = spec.id; let c1 = c.apply(Tick(t), Event::SubmitJob(spec)); let _ = complete_mint(c, t + 1, &c1);
        let r0 = c.running[&id].gang_gpus[0].clone(); denoise(c, t + 5, id.0, r0, 2_000, 16_000)
    }
    fn fence_stamps(cmds: &[Command]) -> BTreeMap<PhysicalGpuId, GangControlStamp> {
        cmds.iter().filter_map(|x| match x { Command::SuspendGang { stamp, gpu, .. } => Some((gpu.clone(), *stamp)), _ => None }).collect()
    }

    #[test]
    fn expand_one_to_two_pre_staging_rank0_anchor_comm_init_and_determinism() {
        let run = || {
            let mut c = boot(2, PairwiseTopology::NvSwitchFull, 48, 64);
            let mut j1 = interactive_job(1, 16); j1.preferred_gpus = vec![gpu(0)];
            let _ = c.apply(Tick(10), Event::SubmitJob(j1));
            let _ = c.apply(Tick(11), Event::SubmitJob(elastic_job(2, vec![1, 2], 10, 4)));
            assert_eq!(c.running[&JobId(2)].gang_gpus, vec![gpu(1)]);
            let _ = denoise(&mut c, 12, 2, gpu(1), 2_000, 16_000);
            let fin = c.apply(Tick(20), Event::JobFinished { job_id: JobId(1), ok: true, detail: String::new() });
            assert_eq!(c.gpu_state(&gpu(0)), Some(&GpuState::StagingForExpand { target_job: JobId(2) }));
            assert!(matches!(c.gpu_state(&gpu(1)), Some(GpuState::Busy { job_id: JobId(2), gang_gpus, .. }) if *gang_gpus == vec![gpu(1)]));
            assert!(fin.iter().any(|x| matches!(x, Command::AttachSharedSlab { gpu: g, .. } if *g == gpu(0))));
            let st0 = fin.iter().find_map(|x| match x { Command::StageExpandRank { stamp, job_id: JobId(2), gpu: g, target_gpus, .. } if *g == gpu(0) && *target_gpus == vec![gpu(1), gpu(0)] => Some(*stamp), _ => None }).expect("StageExpandRank");
            assert!(complete_mint(&mut c, 21, &fin).is_empty(), "wait for ExpandRankStaged before fencing");
            let st1 = fence_stamps(&c.apply(Tick(25), Event::ExpandRankStaged { stamp: st0, gpu: gpu(0), ready: true, detail: None }))[&gpu(1)];
            let apply = c.apply(Tick(26), Event::GangReconfigStopped { stamp: st1, gpu: gpu(1), step_idx: 3, collectives_drained: true });
            assert!(apply.iter().any(|x| matches!(x, Command::ReconfigGang { gpu: g, new_rank: 0, new_world_size: 2, detach: false, target_gpus, target_comm_id: Some(_), .. } if *g == gpu(1) && *target_gpus == vec![gpu(1), gpu(0)])));
            assert!(apply.iter().any(|x| matches!(x, Command::ReconfigGang { gpu: g, new_rank: 1, new_world_size: 2, detach: false, target_gpus, target_comm_id: Some(_), .. } if *g == gpu(0) && *target_gpus == vec![gpu(1), gpu(0)])));
            for (t, g, s) in [(27, gpu(1), st1), (28, gpu(0), st0)] { let _ = c.apply(Tick(t), Event::GangReconfigResumed { stamp: s, gpu: g, step_idx: 3, new_world_size: 2 }); }
            assert!(c.elastic_reconfig_round(JobId(2)).is_none() && c.running[&JobId(2)].gang_gpus == vec![gpu(1), gpu(0)] && c.running[&JobId(2)].reconfig_count == 1);
            c.state_hash()
        };
        assert_eq!(run(), run());
    }

    #[test]
    fn expand_cost_benefit_hysteresis_islands_and_opt_in_gates() {
        let mut blk = interactive_job(1, 16); blk.preferred_gpus = vec![gpu(0)];
        // 1. Too few remaining steps (< 2) -> rejects.
        let mut c1 = boot(2, PairwiseTopology::NvSwitchFull, 48, 64);
        let _ = c1.apply(Tick(10), Event::SubmitJob(blk.clone())); let _ = c1.apply(Tick(11), Event::SubmitJob(elastic_job(2, vec![1, 2], 10, 4)));
        let _ = denoise(&mut c1, 12, 2, gpu(1), 4_000, 4_000);
        assert!(c1.apply(Tick(20), Event::JobFinished { job_id: JobId(1), ok: true, detail: String::new() }).iter().all(|x| !matches!(x, Command::StageExpandRank { .. })));
        // 2. Cold attach (8000+1500 >= 9000) rejects; VRAM-warm (150+1500 < 9000) expands!
        let mut c2 = boot(2, PairwiseTopology::NvSwitchFull, 48, 64);
        let _ = c2.apply(Tick(10), Event::SubmitJob(blk.clone())); let _ = c2.apply(Tick(11), Event::SubmitJob(elastic_job(2, vec![1, 2], 10, 0)));
        let _ = denoise(&mut c2, 12, 2, gpu(1), 2_000, 20_000);
        assert!(c2.apply(Tick(20), Event::JobFinished { job_id: JobId(1), ok: true, detail: String::new() }).iter().all(|x| !matches!(x, Command::StageExpandRank { .. })));
        warm_gpu(&mut c2, 21, 0, "minimax-h3");
        assert!(c2.elastic_reconfig_round(JobId(2)).is_some());
        // 3. Disjoint NVLink islands: GPU-0 on [0,1] refuses width-2 expand onto GPU-2 on [2,3].
        let mut ci = boot(4, PairwiseTopology::NvLinkIslands { islands: vec![vec![gpu(0), gpu(1)], vec![gpu(2), gpu(3)]] }, 48, 128);
        for (id, g) in [(1, gpu(1)), (2, gpu(3))] { let mut b = interactive_job(id, 16); b.preferred_gpus = vec![g]; let _ = ci.apply(Tick(5), Event::SubmitJob(b)); }
        let mut e = elastic_job(3, vec![1, 2], 10, 4); e.preferred_gpus = vec![gpu(0)];
        let _ = ci.apply(Tick(6), Event::SubmitJob(e)); let _ = denoise(&mut ci, 7, 3, gpu(0), 2_000, 16_000);
        assert!(ci.elastic_reconfig_round(JobId(3)).is_none());
        // 4. Opt-in gate & MAX_RECONFIGS_PER_JOB cap both suppress expand.
        let mut co = boot(2, PairwiseTopology::NvSwitchFull, 48, 64);
        let _ = co.apply(Tick(5), Event::SubmitJob(blk));
        let mut sj = elastic_job(2, vec![1, 2], 10, 4); sj.elastic_gang_capable = false;
        let _ = co.apply(Tick(6), Event::SubmitJob(sj)); let _ = denoise(&mut co, 7, 2, gpu(1), 2_000, 16_000);
        let _ = co.apply(Tick(10), Event::JobFinished { job_id: JobId(1), ok: true, detail: String::new() });
        assert!(co.elastic_reconfig_round(JobId(2)).is_none());
        let r = co.running.get_mut(&JobId(2)).unwrap(); (r.elastic_gang_capable, r.reconfig_count) = (true, MAX_RECONFIGS_PER_JOB);
        let _ = denoise(&mut co, 10_000, 2, gpu(1), 2_000, 16_000);
        assert!(co.elastic_reconfig_round(JobId(2)).is_none());
    }

    #[test]
    fn contract_two_to_one_full_cycle_re_expand_and_four_to_two() {
        let mut c = boot(2, PairwiseTopology::NvSwitchFull, 48, 64);
        let _ = start_elastic_gang(&mut c, elastic_job(1, vec![1, 2], 12, 4), 10);
        let st = fence_stamps(&c.apply(Tick(20), Event::SubmitJob(interactive_job(2, 16))));
        assert!(st.len() == 2 && c.apply(Tick(25), Event::GangReconfigStopped { stamp: st[&gpu(0)], gpu: gpu(0), step_idx: 2, collectives_drained: true }).is_empty());
        let apply = c.apply(Tick(26), Event::GangReconfigStopped { stamp: st[&gpu(1)], gpu: gpu(1), step_idx: 2, collectives_drained: true });
        assert!(apply.iter().any(|x| matches!(x, Command::ReconfigGang { job_id: JobId(1), gpu: g, detach: true, new_world_size: 1, .. } if *g == gpu(1))) && apply.iter().any(|x| matches!(x, Command::DispatchGangRank { job_id: JobId(2), gpu: g, .. } if *g == gpu(1))));
        let _ = c.apply(Tick(30), Event::GangReconfigResumed { stamp: st[&gpu(0)], gpu: gpu(0), step_idx: 2, new_world_size: 1 });
        assert!(c.elastic_reconfig_round(JobId(1)).is_none() && c.running[&JobId(1)].gang_gpus == vec![gpu(0)] && c.running[&JobId(1)].reconfig_count == 1);
        assert!(c.apply(Tick(500), Event::JobFinished { job_id: JobId(2), ok: true, detail: String::new() }).iter().all(|x| !matches!(x, Command::StageExpandRank { .. })), "cooldown active");
        let re = denoise(&mut c, 3_500, 1, gpu(0), 2_000, 18_000);
        assert!(!re.iter().any(|x| matches!(x, Command::MintNcclUniqueId { .. })), "reuses cached comm");
        let st1 = re.iter().find_map(|x| match x { Command::StageExpandRank { stamp, gpu: g, target_comm_id: Some(_), .. } if *g == gpu(1) => Some(*stamp), _ => None }).unwrap();
        let st0 = fence_stamps(&c.apply(Tick(3_510), Event::ExpandRankStaged { stamp: st1, gpu: gpu(1), ready: true, detail: None }))[&gpu(0)];
        assert_eq!(c.apply(Tick(3_520), Event::GangReconfigStopped { stamp: st0, gpu: gpu(0), step_idx: 3, collectives_drained: true }).iter().filter(|x| matches!(x, Command::ReconfigGang { new_world_size: 2, detach: false, .. })).count(), 2);
        for (t, g, s) in [(3_525, gpu(0), st0), (3_526, gpu(1), st1)] { let _ = c.apply(Tick(t), Event::GangReconfigResumed { stamp: s, gpu: g, step_idx: 3, new_world_size: 2 }); }
        assert_eq!((c.running[&JobId(1)].gang_gpus.len(), c.running[&JobId(1)].reconfig_count), (2, 2));
        // 4 -> 2 contract picks largest valid smaller width (2), warms 2-GPU comm without stalling, then fences all 4 ranks.
        let mut c4 = boot(4, PairwiseTopology::NvSwitchFull, 48, 128);
        let mut j4 = elastic_job(1, vec![1, 2, 4], 12, 4); j4.estimated_one_gpu_ms = Some(60_000);
        let _ = start_elastic_gang(&mut c4, j4, 10);
        let cmds = c4.apply(Tick(20), Event::SubmitJob(interactive_job(2, 16)));
        assert_eq!(c4.elastic_reconfig_round(JobId(1)).map(|r| (r.direction, r.target_gpus.len())), Some((ElasticDirection::Contract, 2)));
        assert_eq!(complete_mint(&mut c4, 21, &cmds).iter().filter(|x| matches!(x, Command::SuspendGang { job_id: JobId(1), .. })).count(), 4);
    }

    #[test]
    fn fault_cancel_skew_undrained_reject_and_stale_stamp_safety_m09() {
        let setup_staging = || {
            let mut c = boot(2, PairwiseTopology::NvSwitchFull, 48, 64);
            let mut b = interactive_job(1, 16); b.preferred_gpus = vec![gpu(1)];
            let _ = c.apply(Tick(5), Event::SubmitJob(b)); let _ = c.apply(Tick(6), Event::SubmitJob(elastic_job(2, vec![1, 2], 10, 4)));
            let _ = denoise(&mut c, 7, 2, gpu(0), 2_000, 16_000);
            let fin = c.apply(Tick(10), Event::JobFinished { job_id: JobId(1), ok: true, detail: String::new() });
            (c, fin)
        };
        let (mut c1, _) = setup_staging();
        let crash = c1.apply(Tick(12), Event::WorkerExited { gpu: gpu(1), worker_incarnation: 1, reason: "sigkill".into() });
        assert!(!crash.iter().any(|x| matches!(x, Command::FailJob { job_id: JobId(2), .. })) && c1.elastic_reconfig_round(JobId(2)).is_none() && matches!(c1.gpu_state(&gpu(0)), Some(GpuState::Busy { job_id: JobId(2), .. })));
        let (mut c2, fin2) = setup_staging();
        let st1 = fin2.iter().find_map(|x| match x { Command::StageExpandRank { stamp, .. } => Some(*stamp), _ => None }).unwrap();
        let _ = c2.apply(Tick(12), Event::ExpandRankStaged { stamp: st1, gpu: gpu(1), ready: false, detail: Some("oom".into()) });
        assert!(c2.elastic_reconfig_round(JobId(2)).is_none() && matches!(c2.gpu_state(&gpu(1)), Some(GpuState::Healthy { .. })) && matches!(c2.gpu_state(&gpu(0)), Some(GpuState::Busy { job_id: JobId(2), .. })));
        for mid_fence in [false, true] {
            let (mut cc, fin) = setup_staging();
            let st1 = fin.iter().find_map(|x| match x { Command::StageExpandRank { stamp, .. } => Some(*stamp), _ => None }).unwrap();
            if mid_fence { let _ = complete_mint(&mut cc, 11, &fin); let _ = cc.apply(Tick(13), Event::ExpandRankStaged { stamp: st1, gpu: gpu(1), ready: true, detail: None }); }
            let can = cc.apply(Tick(15), Event::CancelJob { job_id: JobId(2), reason: "user_cancel".into() });
            assert!(can.iter().any(|x| matches!(x, Command::CancelExpandStage { job_id: JobId(2), gpu: g, .. } if *g == gpu(1))) && matches!(cc.gpu_state(&gpu(1)), Some(GpuState::Healthy { .. })) && cc.elastic_reconfig_round(JobId(2)).is_none());
        }
        for undrained in [false, true] {
            let mut cs = boot(2, PairwiseTopology::NvSwitchFull, 48, 64);
            let _ = start_elastic_gang(&mut cs, elastic_job(1, vec![1, 2], 12, 4), 10);
            let st = fence_stamps(&cs.apply(Tick(20), Event::SubmitJob(interactive_job(2, 16))));
            let h0 = cs.state_hash();
            for bad in [GangControlStamp { pause_epoch: 99, ..st[&gpu(0)] }, GangControlStamp { attempt_id: AttemptId(99), ..st[&gpu(0)] }, GangControlStamp { worker_incarnation: 99, ..st[&gpu(0)] }] {
                assert!(cs.apply(Tick(21), Event::GangReconfigStopped { stamp: bad, gpu: gpu(0), step_idx: 2, collectives_drained: true }).is_empty() && cs.state_hash() == h0);
            }
            let out = if undrained { cs.apply(Tick(22), Event::GangReconfigStopped { stamp: st[&gpu(0)], gpu: gpu(0), step_idx: 2, collectives_drained: false }) } else {
                let _ = cs.apply(Tick(22), Event::GangReconfigStopped { stamp: st[&gpu(0)], gpu: gpu(0), step_idx: 2, collectives_drained: true });
                cs.apply(Tick(23), Event::GangReconfigStopped { stamp: st[&gpu(1)], gpu: gpu(1), step_idx: 3, collectives_drained: true })
            };
            assert!(!out.iter().any(|x| matches!(x, Command::ReconfigGang { .. } | Command::ResumeGang { .. })) && out.iter().any(|x| matches!(x, Command::FailJob { job_id: JobId(1), .. })));
        }
        let mut cr = boot(2, PairwiseTopology::NvSwitchFull, 48, 64);
        let _ = start_elastic_gang(&mut cr, elastic_job(1, vec![1, 2], 12, 4), 10);
        let st = fence_stamps(&cr.apply(Tick(20), Event::SubmitJob(interactive_job(2, 16))));
        assert!(cr.apply(Tick(21), Event::GangReconfigRejected { stamp: st[&gpu(1)], gpu: gpu(1), reason: "peak_decode".into() }).is_empty() && cr.elastic_reconfig_round(JobId(1)).is_none());
        assert!(cr.apply(Tick(22), Event::GangReconfigStopped { stamp: st[&gpu(0)], gpu: gpu(0), step_idx: 2, collectives_drained: true }).iter().any(|x| matches!(x, Command::ResumeGang { job_id: JobId(1), gpu: g, step_idx: 2, .. } if *g == gpu(0))));
        let _ = cr.apply(Tick(23), Event::GangResumed { stamp: st[&gpu(0)], gpu: gpu(0), step_idx: 2 });
        assert!(cr.aborting_reconfigs.is_empty());
    }
}
