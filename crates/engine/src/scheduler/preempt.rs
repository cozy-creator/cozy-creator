//! Pure deterministic 8-step cross-process gang preemption (`M07`, `cl-1445`) & nonzero-rank
//! fault isolation (`M09`) state machine for `Engine::NodeScheduler`.
//! ZERO I/O, ZERO `Instant`, ZERO `HashMap` (`BTreeMap`/`BTreeSet` only); hashed into `Core::state_hash()`.

use std::collections::{BTreeMap, BTreeSet};
use executor_api::{AttemptId, GangControlStamp, JobId, PhysicalGpuId, StagePhase};
use serde::{Deserialize, Serialize};

use super::core::{
    BACKGROUND_STARVE_AGE_MS, Core, DispatchMode, MAX_INTERACTIVE_CONSECUTIVE, NotYieldableGuard,
    SHARED_INTERACTIVE_MIN_AVAIL_BYTES, SHARED_INTERACTIVE_MIN_GPU_BYTES,
};
use super::types::{CommKey, CommState, Command, GpuState, JobPriority, JobSpec, Tick};

/// Safety headroom above an interactive job's VRAM footprint required for Tier 1 co-residency.
pub const TIER1_HEADROOM_BYTES: u64 = 2 << 30;

/// Deterministic lease granting interactive width-1 execution on a yielded `lending_gpu`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SuspendLease {
    pub victim_job_id: JobId, pub lending_gpu: PhysicalGpuId, pub pause_epoch: u64,
    pub active_borrower: Option<JobId>, pub borrowed_count: usize, pub granted_at: Tick,
}
/// Phase of an active 8-step cross-process preemption round (`cl-1445`).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PreemptPhase {
    SuspendingRanks { stopped: BTreeMap<PhysicalGpuId, u64> },
    AwaitingLenderYield { step_idx: u64 },
    Leased { step_idx: u64, lease: SuspendLease },
    RestoringLender { step_idx: u64 },
    ResumingRanks { step_idx: u64, resumed: BTreeSet<PhysicalGpuId> },
}
/// Full deterministic state of one active preemption round, included in `Core::state_hash()`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PreemptRound {
    pub victim_job_id: JobId, pub attempt_id: AttemptId, pub group_generation: u64, pub pause_epoch: u64,
    pub gang_gpus: Vec<PhysicalGpuId>, pub lending_gpu: PhysicalGpuId,
    pub rank_incarnations: BTreeMap<PhysicalGpuId, u64>, pub saved_phase: StagePhase,
    pub host_ram_credit_bytes: u64, pub phase: PreemptPhase,
}
impl PreemptRound {
    pub(crate) fn stamp_for(&self, gpu: &PhysicalGpuId) -> GangControlStamp {
        GangControlStamp { job_id: self.victim_job_id, attempt_id: self.attempt_id, worker_incarnation: self.rank_incarnations.get(gpu).copied().unwrap_or(0), group_generation: self.group_generation, pause_epoch: self.pause_epoch }
    }
    pub(crate) fn matches_stamp(&self, gpu: &PhysicalGpuId, s: GangControlStamp) -> bool {
        s.job_id == self.victim_job_id && s.attempt_id == self.attempt_id && s.group_generation == self.group_generation && s.pause_epoch == self.pause_epoch && self.rank_incarnations.get(gpu).copied() == Some(s.worker_incarnation)
    }
    pub(crate) fn step_idx(&self) -> Option<u64> {
        match &self.phase {
            PreemptPhase::SuspendingRanks { stopped } => stopped.values().next().copied(),
            PreemptPhase::AwaitingLenderYield { step_idx } | PreemptPhase::Leased { step_idx, .. }
            | PreemptPhase::RestoringLender { step_idx } | PreemptPhase::ResumingRanks { step_idx, .. } => Some(*step_idx),
        }
    }
}

/// Retained aborting pause epoch (`B2`) so late `GangStepStopped` arrivals after a peer's
/// `AckNotYieldable` receive idempotent `ResumeGang` until all targeted ranks settle or exit.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AbortingRound {
    pub victim_job_id: JobId, pub attempt_id: AttemptId, pub group_generation: u64, pub pause_epoch: u64,
    pub gang_gpus: Vec<PhysicalGpuId>, pub rank_incarnations: BTreeMap<PhysicalGpuId, u64>,
    pub awaiting_ack: BTreeSet<PhysicalGpuId>, pub awaiting_resume: BTreeMap<PhysicalGpuId, u64>,
}
impl AbortingRound {
    pub(crate) fn stamp_for(&self, gpu: &PhysicalGpuId) -> GangControlStamp {
        GangControlStamp { job_id: self.victim_job_id, attempt_id: self.attempt_id, worker_incarnation: self.rank_incarnations.get(gpu).copied().unwrap_or(0), group_generation: self.group_generation, pause_epoch: self.pause_epoch }
    }
    pub(crate) fn matches_stamp(&self, gpu: &PhysicalGpuId, s: GangControlStamp) -> bool {
        s.job_id == self.victim_job_id && s.attempt_id == self.attempt_id && s.group_generation == self.group_generation && s.pause_epoch == self.pause_epoch && self.rank_incarnations.get(gpu).copied() == Some(s.worker_incarnation)
    }
    pub(crate) fn is_settled(&self) -> bool { self.awaiting_ack.is_empty() && self.awaiting_resume.is_empty() }
}

impl Core {
    pub fn preempt_round(&self, victim_job_id: JobId) -> Option<&PreemptRound> { self.preemptions.get(&victim_job_id) }
    pub fn active_preemptions(&self) -> &BTreeMap<JobId, PreemptRound> { &self.preemptions }
    pub fn aborting_preemptions(&self) -> &BTreeMap<(JobId, u64), AbortingRound> { &self.aborting_preemptions }
    pub fn is_job_suspended(&self, job_id: JobId) -> bool { self.preemptions.contains_key(&job_id) }
    pub(super) fn clear_aborting_preemptions_for_job(&mut self, job_id: JobId) { self.aborting_preemptions.retain(|&(jid, _), _| jid != job_id); }
    pub fn coresident_job(&self, gpu: &PhysicalGpuId) -> Option<JobId> { self.coresident_by_gpu.get(gpu).copied() }
    pub(super) fn has_suspended_non_interactive_victim(&self) -> bool {
        self.preemptions.keys().any(|jid| self.running.get(jid).is_some_and(|r| r.priority.is_non_interactive()))
    }
    fn has_starved_background(&self, at: Tick) -> bool {
        self.queued.values().any(|e| e.spec.priority == JobPriority::Background && !self.job_already_waiting_comm_init(e.spec.id) && at.elapsed_since(e.spec.enqueued_at) >= BACKGROUND_STARVE_AGE_MS)
    }
    fn matching_preempt_round(&self, gpu: &PhysicalGpuId, stamp: GangControlStamp) -> Option<JobId> {
        self.live_inc(gpu, stamp.worker_incarnation).then(|| self.preemptions.get(&stamp.job_id)?.matches_stamp(gpu, stamp).then_some(stamp.job_id)).flatten()
    }
    fn dispatch_borrowed(&mut self, victim_id: JobId, bid: JobId, lg: PhysicalGpuId, cmds: &mut Vec<Command>) -> bool {
        let Some(e) = self.queued.remove(&bid) else { return false };
        self.record_commit_fairness(&e.spec);
        if let Some(PreemptRound { phase: PreemptPhase::Leased { lease, .. }, .. }) = self.preemptions.get_mut(&victim_id) { lease.active_borrower = Some(bid); lease.borrowed_count = lease.borrowed_count.saturating_add(1); }
        self.dispatch_job_with_mode(e.spec, vec![lg], None, DispatchMode::Borrowed { victim_job_id: victim_id }, cmds); true
    }
    fn release_suspended_ranks(&mut self, at: Tick, round: &PreemptRound, exclude_dead: Option<&PhysicalGpuId>, cancel_reason: Option<&str>, cmds: &mut Vec<Command>) {
        let borrower = match &round.phase { PreemptPhase::Leased { lease, .. } => lease.active_borrower, _ => None };
        for peer in round.gang_gpus.iter().filter(|p| exclude_dead != Some(*p)) {
            if let Some(r) = self.gpus.get_mut(peer) {
                if let Some(reason) = cancel_reason.filter(|_| r.is_live()) { cmds.push(Command::CancelWorkerJob { job_id: round.victim_job_id, gpu: peer.clone(), worker_incarnation: r.incarnation, reason: reason.to_owned() }); }
                if let Some(bid) = borrower.filter(|_| *peer == round.lending_gpu) {
                    r.state = GpuState::Busy { job_id: bid, gang_gpus: vec![peer.clone()], phase: StagePhase::Encode };
                    if let Some(brun) = self.running.get_mut(&bid) { brun.borrowed_from_victim = None; }
                } else if matches!(r.state, GpuState::Suspended { victim_job_id, .. } if victim_job_id == round.victim_job_id) || matches!(r.state, GpuState::Busy { job_id, .. } if job_id == round.victim_job_id) {
                    (r.state, r.remaining_ms, r.last_step_ms) = (GpuState::Healthy { idle_since: at }, None, None);
                }
            }
        }
    }
    pub(super) fn try_preempt_or_coreside(&mut self, at: Tick, spec: &JobSpec, cmds: &mut Vec<Command>) -> bool {
        if self.interactive_consecutive >= MAX_INTERACTIVE_CONSECUTIVE || self.has_starved_background(at) || !self.host_ram_fits_now(spec, 1) { return false; }
        let need = spec.per_rank_vram_bytes.saturating_add(TIER1_HEADROOM_BYTES);
        if let Some(gpu) = self.ordered_gpus().into_iter().filter(|g| {
            let r = &self.gpus[g];
            let vram_ok = r.nvml_free.is_some_and(|free| {
                let avail = free.saturating_add(r.reclaimable);
                if spec.per_rank_vram_bytes > 0 { avail >= need } else { r.total_vram >= SHARED_INTERACTIVE_MIN_GPU_BYTES && avail >= SHARED_INTERACTIVE_MIN_AVAIL_BYTES }
            });
            r.is_live() && self.can_borrow_gpu(spec, g) && vram_ok && !self.coresident_by_gpu.contains_key(g)
                && matches!(&r.state, GpuState::Busy { job_id, gang_gpus, phase } if gang_gpus.len() == 1 && !phase.is_peak() && self.running.get(job_id).is_some_and(|run| run.priority.is_non_interactive() && run.canceling.is_none()))
        }).max_by_key(|g| { let r = &self.gpus[g]; (spec.preferred_gpus.contains(g), !spec.model_key.is_empty() && r.warm_models.contains(&spec.model_key), r.ordinal) }) {
            if let Some(e) = self.queued.remove(&spec.id) { self.record_commit_fairness(&e.spec); self.dispatch_job_with_mode(e.spec, vec![gpu], None, DispatchMode::Tier1Coresident, cmds); return true; }
        }
        if let Some((vid, lg)) = self.preemptions.iter().find_map(|(&vid, r)| match &r.phase {
            PreemptPhase::Leased { lease, .. } if lease.active_borrower.is_none() && self.can_borrow_gpu(spec, &r.lending_gpu) && self.gpus.get(&r.lending_gpu).is_some_and(|g| g.is_live() && g.avail_vram() >= spec.per_rank_vram_bytes) => Some((vid, r.lending_gpu.clone())),
            _ => None,
        }) { return self.dispatch_borrowed(vid, spec.id, lg, cmds); }
        if self.preemptions.values().any(|r| matches!(r.phase, PreemptPhase::SuspendingRanks { .. } | PreemptPhase::AwaitingLenderYield { .. }) && self.can_borrow_gpu(spec, &r.lending_gpu) && self.gpus.get(&r.lending_gpu).is_some_and(|g| g.is_live() && g.total_vram >= spec.per_rank_vram_bytes)) { return false; }
        // Tier 2 victim selection: prefer highest-ordinal `lending_gpu` in victim's `gang_gpus` (NEVER assuming `GPU N-1`)
        // and NEVER preempt unless the borrower has an independently serviceable execution path (`B1`).
        let victim = self.running.iter().filter_map(|(&vid, run)| {
            if !run.priority.is_non_interactive() || run.canceling.is_some() || run.is_not_yieldable(at) || self.preemptions.contains_key(&vid) || run.gang_gpus.is_empty() { return None; }
            let lg = run.gang_gpus.iter().filter(|g| self.can_borrow_gpu(spec, g)).max_by_key(|g| self.gpus.get(*g).map_or(0, |r| r.ordinal))?.clone();
            if self.gpus.get(&lg)?.total_vram < spec.per_rank_vram_bytes || self.coresident_by_gpu.contains_key(&lg) { return None; }
            run.gang_gpus.iter().all(|g| self.gpus.get(g).is_some_and(|r| r.is_live() && r.step_yield && matches!(r.state, GpuState::Busy { job_id, phase, .. } if job_id == vid && phase.is_yieldable()))).then_some((vid, lg, run.priority))
        }).max_by_key(|(vid, lg, p)| { let r = &self.gpus[lg]; (spec.preferred_gpus.contains(lg), !spec.model_key.is_empty() && r.warm_models.contains(&spec.model_key), *p == JobPriority::Background, r.ordinal, std::cmp::Reverse(*vid)) });
        if let Some((vid, lg, _)) = victim { self.start_preemption_round(vid, lg, spec.id, cmds); }
        false
    }

    fn start_preemption_round(&mut self, victim_id: JobId, lending_gpu: PhysicalGpuId, trigger_job: JobId, cmds: &mut Vec<Command>) {
        let Some(run) = self.running.get(&victim_id) else { return };
        let (gang_gpus, attempt_id, group_generation, host_ram_credit_bytes) = (run.gang_gpus.clone(), run.attempt_id, run.comm.map_or(0, |(_, g)| g), run.effective_host_ram_credit_bytes());
        self.next_pause_epoch = self.next_pause_epoch.saturating_add(1);
        let rank_incarnations: BTreeMap<PhysicalGpuId, u64> = gang_gpus.iter().map(|g| (g.clone(), self.gpus[g].incarnation)).collect();
        let saved_phase = match self.gpus.get(&lending_gpu).map(|r| &r.state) { Some(GpuState::Busy { phase, .. }) => *phase, _ => StagePhase::Denoise };
        let round = PreemptRound { victim_job_id: victim_id, attempt_id, group_generation, pause_epoch: self.next_pause_epoch, gang_gpus: gang_gpus.clone(), lending_gpu: lending_gpu.clone(), rank_incarnations, saved_phase, host_ram_credit_bytes, phase: PreemptPhase::SuspendingRanks { stopped: BTreeMap::new() } };
        let reason = format!("interactive_preempt:job-{}", trigger_job.0);
        for g in &gang_gpus {
            if let Some(r) = self.gpus.get_mut(g) { r.state = GpuState::Suspended { victim_job_id: victim_id, lending_gpu: lending_gpu.clone(), borrower_job_id: None }; }
            cmds.push(Command::SuspendGang { stamp: round.stamp_for(g), job_id: victim_id, gpu: g.clone(), worker_incarnation: round.rank_incarnations[g], lending_gpu: lending_gpu.clone(), is_lender: *g == lending_gpu, reason: reason.clone() });
        }
        self.preemptions.insert(victim_id, round);
    }

    pub(super) fn on_gang_step_stopped(&mut self, at: Tick, stamp: GangControlStamp, gpu: PhysicalGpuId, step_idx: u64, collectives_drained: bool, cmds: &mut Vec<Command>) {
        if let Some(vid) = self.matching_preempt_round(&gpu, stamp) {
            if !matches!(self.preemptions.get(&vid).map(|r| &r.phase), Some(PreemptPhase::SuspendingRanks { .. })) { return; }
            if self.running.get(&vid).is_none_or(|r| r.canceling.is_some()) {
                let reason = self.running.get(&vid).and_then(|r| r.canceling.clone()).unwrap_or_else(|| "victim canceled during suspend".into());
                self.abort_victim_round_without_resume(at, vid, None, reason, cmds); self.pump_all(at, cmds); return;
            }
            if !collectives_drained {
                self.abort_victim_round_without_resume(at, vid, None, format!("gang step stopped at step {step_idx} without collectives_drained proof"), cmds); self.pump_all(at, cmds); return;
            }
            let (skewed, done, lg, inc, ls) = {
                let Some(round) = self.preemptions.get_mut(&vid) else { return };
                let PreemptPhase::SuspendingRanks { stopped } = &mut round.phase else { return };
                let skew = stopped.values().any(|&s| s != step_idx);
                stopped.insert(gpu, step_idx);
                let done = !skew && stopped.len() == round.gang_gpus.len();
                let lg = round.lending_gpu.clone();
                let (inc, ls) = (round.rank_incarnations[&lg], round.stamp_for(&lg));
                if done { round.phase = PreemptPhase::AwaitingLenderYield { step_idx }; }
                (skew, done, lg, inc, ls)
            };
            if skewed { self.abort_victim_round_without_resume(at, vid, None, format!("gang step_idx skew during suspend at step {step_idx}"), cmds); self.pump_all(at, cmds); }
            else if done { cmds.push(Command::YieldLenderVram { stamp: ls, job_id: vid, gpu: lg.clone(), worker_incarnation: inc, lending_gpu: lg, step_idx }); }
            return;
        }
        // Late `GangStepStopped` for an already-aborting pause epoch (`B2`): idempotently emit `ResumeGang` so no rank is ever stranded.
        if !self.live_inc(&gpu, stamp.worker_incarnation) { return; }
        let key = (stamp.job_id, stamp.pause_epoch);
        if self.running.get(&stamp.job_id).is_none_or(|r| r.canceling.is_some()) {
            self.aborting_preemptions.remove(&key); return;
        }
        if let Some(ab) = self.aborting_preemptions.get_mut(&key).filter(|ab| ab.matches_stamp(&gpu, stamp)) {
            ab.awaiting_ack.remove(&gpu);
            ab.awaiting_resume.insert(gpu.clone(), step_idx);
            let (rs, inc) = (ab.stamp_for(&gpu), ab.rank_incarnations[&gpu]);
            cmds.push(Command::ResumeGang { stamp: rs, job_id: stamp.job_id, gpu, worker_incarnation: inc, step_idx });
        }
    }

    pub(super) fn on_ack_not_yieldable(&mut self, at: Tick, stamp: GangControlStamp, gpu: PhysicalGpuId, eta_ms: Option<u64>, reason: String, cmds: &mut Vec<Command>) {
        if let Some(vid) = self.matching_preempt_round(&gpu, stamp) {
            match &self.preemptions[&vid].phase {
                PreemptPhase::SuspendingRanks { .. } => {
                    let Some(round) = self.preemptions.remove(&vid) else { return };
                    let canceling = self.running.get(&vid).is_none_or(|r| r.canceling.is_some());
                    let (mut awaiting_ack, mut awaiting_resume) = (BTreeSet::new(), BTreeMap::new());
                    if !canceling {
                        if let PreemptPhase::SuspendingRanks { stopped } = &round.phase {
                            for (peer, step_idx) in stopped {
                                let inc = round.rank_incarnations[peer];
                                if self.live_inc(peer, inc) {
                                    cmds.push(Command::ResumeGang { stamp: round.stamp_for(peer), job_id: vid, gpu: peer.clone(), worker_incarnation: inc, step_idx: *step_idx });
                                    awaiting_resume.insert(peer.clone(), *step_idx);
                                }
                            }
                            for peer in &round.gang_gpus {
                                if *peer != gpu && !stopped.contains_key(peer) && self.live_inc(peer, round.rank_incarnations[peer]) {
                                    awaiting_ack.insert(peer.clone());
                                }
                            }
                        }
                        if !awaiting_ack.is_empty() || !awaiting_resume.is_empty() {
                            self.aborting_preemptions.insert((vid, round.pause_epoch), AbortingRound {
                                victim_job_id: vid, attempt_id: round.attempt_id, group_generation: round.group_generation,
                                pause_epoch: round.pause_epoch, gang_gpus: round.gang_gpus.clone(),
                                rank_incarnations: round.rank_incarnations.clone(), awaiting_ack, awaiting_resume,
                            });
                        }
                    }
                    for g in &round.gang_gpus { if let Some(r) = self.gpus.get_mut(g).filter(|r| matches!(r.state, GpuState::Suspended { victim_job_id, .. } if victim_job_id == vid)) { r.state = GpuState::Busy { job_id: vid, gang_gpus: round.gang_gpus.clone(), phase: round.saved_phase }; } }
                    if let Some(run) = self.running.get_mut(&vid) { run.not_yieldable = Some(NotYieldableGuard { until: eta_ms.filter(|&m| m > 0).map(|m| Tick(at.0.saturating_add(m))) }); }
                    self.pump(at, cmds);
                }
                PreemptPhase::AwaitingLenderYield { .. } if gpu == self.preemptions[&vid].lending_gpu => { self.abort_victim_round_without_resume(at, vid, None, format!("lender yield rejected: {reason}"), cmds); self.pump_all(at, cmds); }
                _ => {}
            }
            return;
        }
        if !self.live_inc(&gpu, stamp.worker_incarnation) { return; }
        let key = (stamp.job_id, stamp.pause_epoch);
        let settled = self.aborting_preemptions.get_mut(&key).filter(|ab| ab.matches_stamp(&gpu, stamp)).is_some_and(|ab| { ab.awaiting_ack.remove(&gpu); ab.is_settled() });
        if settled { self.aborting_preemptions.remove(&key); }
    }
    pub(super) fn on_ack_yielded(&mut self, at: Tick, stamp: GangControlStamp, gpu: PhysicalGpuId, _freed: u64, post_reclaim_free_bytes: u64, cmds: &mut Vec<Command>) {
        let Some(vid) = self.matching_preempt_round(&gpu, stamp) else { return };
        let Some(round) = self.preemptions.get_mut(&vid).filter(|r| r.lending_gpu == gpu) else { return };
        let PreemptPhase::AwaitingLenderYield { step_idx } = round.phase else { return };
        let (lg, pause_epoch) = (round.lending_gpu.clone(), round.pause_epoch);
        round.phase = PreemptPhase::Leased { step_idx, lease: SuspendLease { victim_job_id: vid, lending_gpu: lg.clone(), pause_epoch, active_borrower: None, borrowed_count: 0, granted_at: at } };
        if let Some(r) = self.gpus.get_mut(&lg) { (r.nvml_free, r.reclaimable) = (Some(post_reclaim_free_bytes), 0); }
        self.try_dispatch_or_restore_lease(at, vid, cmds);
    }
    pub(super) fn on_borrower_finished(&mut self, at: Tick, victim_id: JobId, borrower_id: JobId, cmds: &mut Vec<Command>) {
        if let Some(lg) = match self.preemptions.get_mut(&victim_id) {
            Some(PreemptRound { lending_gpu, phase: PreemptPhase::Leased { lease, .. }, .. }) if lease.active_borrower == Some(borrower_id) => { lease.active_borrower = None; Some(lending_gpu.clone()) }
            _ => None,
        } {
            if let Some(r) = self.gpus.get_mut(&lg).filter(|r| matches!(r.state, GpuState::Suspended { victim_job_id, .. } if victim_job_id == victim_id)) { r.state = GpuState::Suspended { victim_job_id: victim_id, lending_gpu: lg, borrower_job_id: None }; }
            self.try_dispatch_or_restore_lease(at, victim_id, cmds);
        }
    }
    fn try_dispatch_or_restore_lease(&mut self, at: Tick, victim_id: JobId, cmds: &mut Vec<Command>) {
        if self.running.get(&victim_id).is_none_or(|r| r.canceling.is_some()) {
            let reason = self.running.get(&victim_id).and_then(|r| r.canceling.clone()).unwrap_or_else(|| "victim canceled while leased".into());
            self.abort_victim_round_without_resume(at, victim_id, None, reason, cmds); return;
        }
        let Some(round) = self.preemptions.get(&victim_id) else { return };
        let PreemptPhase::Leased { step_idx, lease } = &round.phase else { return };
        if lease.active_borrower.is_some() { return; }
        let (step_idx, borrowed_count, lg) = (*step_idx, lease.borrowed_count, round.lending_gpu.clone());
        let can_borrow = self.interactive_consecutive < MAX_INTERACTIVE_CONSECUTIVE && !self.has_starved_background(at) && self.gpus.get(&lg).is_some_and(super::core::GpuRecord::is_live);
        if let Some(bid) = can_borrow.then(|| {
            let r = &self.gpus[&lg];
            self.queued.values().filter(|e| e.spec.priority == JobPriority::Interactive && !self.job_already_waiting_comm_init(e.spec.id) && self.effective_widths(&e.spec).contains(&1) && self.can_borrow_gpu(&e.spec, &lg) && r.avail_vram() >= e.spec.per_rank_vram_bytes && self.host_ram_fits_now(&e.spec, 1))
                .min_by_key(|e| (!(!e.spec.model_key.is_empty() && r.warm_models.contains(&e.spec.model_key)), e.spec.enqueued_at, e.spec.id)).map(|e| e.spec.id)
        }).flatten() { let _ = self.dispatch_borrowed(victim_id, bid, lg, cmds); return; }
        if borrowed_count == 0 && can_borrow && self.queued.values().any(|e| e.spec.priority == JobPriority::Interactive && self.effective_widths(&e.spec).contains(&1) && self.can_borrow_gpu(&e.spec, &lg)) {
            if let Some(run) = self.running.get_mut(&victim_id) { run.not_yieldable = Some(NotYieldableGuard { until: None }); }
        }
        let credit = self.compute_lender_restore_credit(victim_id, &lg);
        let Some(round) = self.preemptions.get_mut(&victim_id) else { return };
        round.phase = PreemptPhase::RestoringLender { step_idx };
        let (stamp, inc) = (round.stamp_for(&lg), round.rank_incarnations[&lg]);
        cmds.push(Command::RestoreLender { stamp, job_id: victim_id, gpu: lg.clone(), worker_incarnation: inc, lending_gpu: lg, host_ram_credit_bytes: credit });
    }
    pub(super) fn on_lender_restored(&mut self, at: Tick, stamp: GangControlStamp, gpu: PhysicalGpuId, ok: bool, registration_valid: bool, cmds: &mut Vec<Command>) {
        let Some(vid) = self.matching_preempt_round(&gpu, stamp) else { return };
        let step_idx = match self.preemptions.get(&vid) { Some(r) if r.lending_gpu == gpu => match r.phase { PreemptPhase::RestoringLender { step_idx } => step_idx, _ => return }, _ => return };
        if !ok || !registration_valid { self.abort_victim_round_without_resume(at, vid, None, format!("lender_restore_failed: ok={ok}, registration_valid={registration_valid}"), cmds); self.pump_all(at, cmds); return; }
        let Some(round) = self.preemptions.get_mut(&vid) else { return };
        round.phase = PreemptPhase::ResumingRanks { step_idx, resumed: BTreeSet::new() };
        for g in &round.gang_gpus { cmds.push(Command::ResumeGang { stamp: round.stamp_for(g), job_id: vid, gpu: g.clone(), worker_incarnation: round.rank_incarnations[g], step_idx }); }
    }
    pub(super) fn on_gang_resumed(&mut self, at: Tick, stamp: GangControlStamp, gpu: PhysicalGpuId, step_idx: u64, cmds: &mut Vec<Command>) {
        if let Some(vid) = self.matching_preempt_round(&gpu, stamp) {
            let done = { let Some(r) = self.preemptions.get_mut(&vid) else { return }; let PreemptPhase::ResumingRanks { step_idx: exp, resumed } = &mut r.phase else { return }; if step_idx != *exp { return; } resumed.insert(gpu); resumed.len() == r.gang_gpus.len() };
            if !done { return; }
            let Some(round) = self.preemptions.remove(&vid) else { return };
            for g in &round.gang_gpus { if let Some(r) = self.gpus.get_mut(g).filter(|r| matches!(r.state, GpuState::Suspended { victim_job_id, .. } if victim_job_id == vid)) { r.state = GpuState::Busy { job_id: vid, gang_gpus: round.gang_gpus.clone(), phase: round.saved_phase }; } }
            if self.interactive_consecutive >= MAX_INTERACTIVE_CONSECUTIVE { if let Some(run) = self.running.get_mut(&vid) { run.resumed_awaiting_progress = true; } }
            self.prune_fairness_state(); self.pump_all(at, cmds);
            return;
        }
        if !self.live_inc(&gpu, stamp.worker_incarnation) { return; }
        let key = (stamp.job_id, stamp.pause_epoch);
        let settled = self.aborting_preemptions.get_mut(&key).filter(|ab| ab.matches_stamp(&gpu, stamp)).is_some_and(|ab| {
            ab.awaiting_ack.remove(&gpu);
            if ab.awaiting_resume.get(&gpu).copied() == Some(step_idx) { ab.awaiting_resume.remove(&gpu); }
            ab.is_settled()
        });
        if settled { self.aborting_preemptions.remove(&key); }
    }

    pub(super) fn on_victim_finished_early(&mut self, at: Tick, victim_id: JobId) {
        self.clear_aborting_preemptions_for_job(victim_id);
        if let Some(round) = self.preemptions.remove(&victim_id) { self.release_suspended_ranks(at, &round, None, None, &mut Vec::new()); }
    }
    pub(super) fn abort_preemptions_for_dead_gpu(&mut self, at: Tick, dead: &PhysicalGpuId, msg: &str, cmds: &mut Vec<Command>) {
        self.aborting_preemptions.retain(|_, ab| !ab.gang_gpus.contains(dead));
        for vid in self.preemptions.iter().filter(|(_, r)| r.gang_gpus.contains(dead)).map(|(id, _)| *id).collect::<Vec<_>>() {
            self.abort_victim_round_without_resume(at, vid, Some(dead), msg.to_owned(), cmds);
        }
    }
    /// Critical safety invariant: abort a victim gang round cleanly (`AbortNcclComm` +
    /// `CancelWorkerJob` to every surviving rank; emit **ZERO** `ResumeGang`!).
    pub(super) fn abort_victim_round_without_resume(&mut self, at: Tick, victim_id: JobId, exclude_dead: Option<&PhysicalGpuId>, reason: String, cmds: &mut Vec<Command>) {
        self.clear_aborting_preemptions_for_job(victim_id);
        let Some(round) = self.preemptions.remove(&victim_id) else { return };
        let run = self.running.remove(&victim_id);
        self.release_job_resources(victim_id, &round.gang_gpus, run.as_ref().and_then(|r| r.slab_id.as_deref()), cmds);
        if round.gang_gpus.len() > 1 {
            let key = CommKey::new(round.gang_gpus.clone());
            if let Some(st @ (CommState::Ready { .. } | CommState::Initializing { .. })) = self.comms.get(&key).cloned() {
                let (cid, cgen) = st.ids();
                if self.active_comm_init.as_ref() == Some(&key) { self.active_comm_init = None; }
                self.abort_comm_peers(&key, cid, cgen, exclude_dead, &reason, cmds);
            }
        }
        self.release_suspended_ranks(at, &round, exclude_dead, Some(&reason), cmds);
        cmds.push(Command::FailJob { job_id: victim_id, reason });
        self.prune_fairness_state();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scheduler::types::{Event, GpuDeviceInfo, PairwiseTopology};
    use executor_api::GpuResidency;

    const GIB: u64 = 1 << 30;
    fn gpu(n: u32) -> PhysicalGpuId { PhysicalGpuId::new(format!("GPU-{n}")) }
    fn boot(n: u32, vram_gib: u64, host_gib: u64) -> Core {
        let mut c = Core::new();
        let gpus = (0..n).map(|i| GpuDeviceInfo { gpu: gpu(i), ordinal: i, total_vram_bytes: vram_gib * GIB }).collect();
        let _ = c.apply(Tick(0), Event::BootTopology { gpus, topology: if n > 1 { PairwiseTopology::NvSwitchFull } else { PairwiseTopology::SingleGpu }, host_budget_limit_bytes: host_gib * GIB });
        for i in 0..n { let _ = c.apply(Tick(1), Event::WorkerRegistered { gpu: gpu(i), worker_incarnation: 1, step_yield: true, nccl_version: 23203, can_serve_concurrent_borrower: false }); }
        c
    }
    fn job(id: u64, priority: JobPriority, model: &str, widths: Vec<u32>, vram_gib: u64) -> JobSpec {
        JobSpec { id: JobId(id), priority, model_key: model.into(), allowed_widths: widths.clone(), is_gang_capable: widths.iter().any(|&w| w > 1), independent_borrower_path: priority == JobPriority::Interactive, per_rank_vram_bytes: vram_gib * GIB, per_rank_host_ram_bytes: 2 * GIB, ..JobSpec::default() }
    }
    fn start_gang(c: &mut Core, id: u64, gpus: Vec<PhysicalGpuId>, t: u64, denoise: bool) -> Vec<Command> {
        let mut s = job(id, JobPriority::Normal, "minimax-h3", vec![gpus.len() as u32], 16); s.preferred_gpus = gpus.clone();
        let c1 = c.apply(Tick(t), Event::SubmitJob(s));
        if gpus.len() > 1 {
            let (cid, cgen) = match &c1[0] { Command::MintNcclUniqueId { comm_id, comm_generation, .. } => (*comm_id, *comm_generation), o => panic!("expected Mint: {o:?}") };
            let _ = c.apply(Tick(t + 1), Event::NcclUniqueIdMinted { comm_id: cid, comm_generation: cgen, gang_gpus: gpus.clone(), unique_id_b64: "U".into(), worker_incarnation: 1 });
            for g in &gpus { let _ = c.apply(Tick(t + 2), Event::NcclCommReady { comm_id: cid, comm_generation: cgen, gang_gpus: gpus.clone(), gpu: g.clone(), worker_incarnation: 1, comm_vram_bytes: 64 << 20 }); }
        }
        if denoise { c.apply(Tick(t + 3), Event::JobProgress { job_id: JobId(id), gpu: gpus[0].clone(), phase: StagePhase::Denoise, step_ms: Some(800), remaining_ms: Some(12_000) }) } else { vec![] }
    }
    fn suspends(cmds: &[Command]) -> BTreeMap<PhysicalGpuId, (GangControlStamp, bool, PhysicalGpuId)> {
        cmds.iter().filter_map(|x| match x { Command::SuspendGang { stamp, gpu, is_lender, lending_gpu, .. } => Some((gpu.clone(), (*stamp, *is_lender, lending_gpu.clone()))), _ => None }).collect()
    }

    #[test]
    fn full_eight_step_saturated_four_gpu_m07_burst_capped_at_four_and_recovered() {
        let mut c = boot(4, 48, 128);
        let _ = start_gang(&mut c, 1, vec![gpu(0), gpu(1), gpu(2), gpu(3)], 10, true);
        let s1 = c.apply(Tick(20), Event::SubmitJob(job(101, JobPriority::Interactive, "qwen4", vec![1], 12)));
        for i in 102..=105 { assert!(c.apply(Tick(20 + i - 100), Event::SubmitJob(job(i, JobPriority::Interactive, "qwen4", vec![1], 12))).is_empty()); }
        let st = suspends(&s1);
        assert_eq!(st.len(), 4);
        for i in 0..4 { assert_eq!((st[&gpu(i)].2.clone(), st[&gpu(i)].1), (gpu(3), i == 3)); }
        let y: Vec<_> = (0..4).flat_map(|i| c.apply(Tick(30 + u64::from(i)), Event::GangStepStopped { stamp: st[&gpu(i)].0, gpu: gpu(i), step_idx: 7, collectives_drained: true })).collect();
        assert_eq!(y.len(), 1);
        assert!(matches!(&y[0], Command::YieldLenderVram { job_id: JobId(1), gpu: g, lending_gpu: lg, step_idx: 7, .. } if *g == gpu(3) && *lg == gpu(3)));
        let ls = st[&gpu(3)].0;
        let d1 = c.apply(Tick(40), Event::AckYielded { stamp: ls, gpu: gpu(3), freed_vram_bytes: 28 * GIB, post_reclaim_free_bytes: 36 * GIB });
        assert!(d1.iter().any(|x| matches!(x, Command::DispatchGangRank { job_id: JobId(101), gpu: g, .. } if *g == gpu(3))));
        for (idx, jid) in [101u64, 102, 103].into_iter().enumerate() {
            let nxt = c.apply(Tick(50 + idx as u64), Event::JobFinished { job_id: JobId(jid), ok: true, detail: String::new() });
            assert!(nxt.iter().any(|x| matches!(x, Command::DispatchGangRank { job_id, gpu: g, .. } if *job_id == JobId(jid + 1) && *g == gpu(3))) && !nxt.iter().any(|x| matches!(x, Command::RestoreLender { .. })));
        }
        let rest = c.apply(Tick(60), Event::JobFinished { job_id: JobId(104), ok: true, detail: String::new() });
        assert!(!rest.iter().any(|x| matches!(x, Command::DispatchGangRank { .. } | Command::ResumeGang { .. })));
        assert_eq!(rest.iter().filter(|x| matches!(x, Command::RestoreLender { job_id: JobId(1), gpu: g, lending_gpu: lg, host_ram_credit_bytes, .. } if *g == gpu(3) && *lg == gpu(3) && *host_ram_credit_bytes == 2 * GIB)).count(), 1);
        let res = c.apply(Tick(70), Event::LenderRestored { stamp: ls, gpu: gpu(3), ok: true, registration_valid: true });
        assert_eq!(res.iter().filter(|x| matches!(x, Command::ResumeGang { job_id: JobId(1), step_idx: 7, .. })).count(), 4);
        for i in 0..4 { assert!(!c.apply(Tick(80 + u64::from(i)), Event::GangResumed { stamp: st[&gpu(i)].0, gpu: gpu(i), step_idx: 7 }).iter().any(|x| matches!(x, Command::SuspendGang { .. }))); }
        assert!(c.preempt_round(JobId(1)).is_none() && c.queued_len() == 1 && (0..4).all(|i| matches!(c.gpu_state(&gpu(i)), Some(GpuState::Busy { job_id: JobId(1), phase: StagePhase::Denoise, .. }))));
        let r2 = c.apply(Tick(90), Event::JobProgress { job_id: JobId(1), gpu: gpu(0), phase: StagePhase::Denoise, step_ms: Some(800), remaining_ms: Some(11_000) });
        assert_eq!(suspends(&r2).values().next().unwrap().0.pause_epoch, 2);
    }

    #[test]
    fn stale_stamp_ack_not_yieldable_eta_and_denoise_clear_without_magic_timer() {
        let mut c = boot(4, 48, 128);
        let _ = start_gang(&mut c, 1, vec![gpu(0), gpu(1)], 10, true);
        for (id, g) in [(2, gpu(2)), (3, gpu(3))] {
            let mut s = job(id, JobPriority::Normal, "vae", vec![1], 16); s.preferred_gpus = vec![g.clone()];
            let _ = c.apply(Tick(15), Event::SubmitJob(s));
            let _ = c.apply(Tick(16), Event::JobProgress { job_id: JobId(id), gpu: g, phase: StagePhase::PeakDecode, step_ms: None, remaining_ms: Some(5_000) });
        }
        let st = suspends(&c.apply(Tick(20), Event::SubmitJob(job(10, JobPriority::Interactive, "q", vec![1], 8))));
        assert_eq!((st.len(), st[&gpu(1)].2.clone(), st[&gpu(1)].1, st[&gpu(0)].1), (2, gpu(1), true, false));
        let h0 = c.state_hash();
        for bad in [GangControlStamp { pause_epoch: 99, ..st[&gpu(0)].0 }, GangControlStamp { attempt_id: AttemptId(99), ..st[&gpu(0)].0 }, GangControlStamp { group_generation: 99, ..st[&gpu(0)].0 }, GangControlStamp { worker_incarnation: 99, ..st[&gpu(0)].0 }] {
            assert!(c.apply(Tick(21), Event::GangStepStopped { stamp: bad, gpu: gpu(0), step_idx: 3, collectives_drained: true }).is_empty() && c.state_hash() == h0);
        }
        assert!(c.apply(Tick(22), Event::GangStepStopped { stamp: st[&gpu(0)].0, gpu: gpu(0), step_idx: 3, collectives_drained: true }).is_empty());
        let ny = c.apply(Tick(23), Event::AckNotYieldable { stamp: st[&gpu(1)].0, gpu: gpu(1), eta_ms: None, reason: "mid_step".into() });
        assert_eq!(ny.len(), 1);
        assert!(matches!(&ny[0], Command::ResumeGang { job_id: JobId(1), gpu: g, step_idx: 3, .. } if *g == gpu(0)));
        assert!(c.apply(Tick(10_023), Event::SubmitJob(job(11, JobPriority::Interactive, "q", vec![1], 8))).is_empty());
        let st2 = suspends(&c.apply(Tick(10_050), Event::JobProgress { job_id: JobId(1), gpu: gpu(0), phase: StagePhase::Denoise, step_ms: Some(700), remaining_ms: Some(9_000) }));
        assert_eq!(st2.len(), 2);
        let _ = c.apply(Tick(10_060), Event::AckNotYieldable { stamp: st2[&gpu(1)].0, gpu: gpu(1), eta_ms: Some(500), reason: "busy".into() });
        assert!(c.apply(Tick(10_559), Event::SubmitJob(job(12, JobPriority::Interactive, "q", vec![1], 8))).is_empty());
        assert_eq!(suspends(&c.apply(Tick(10_560), Event::SubmitJob(job(13, JobPriority::Interactive, "q", vec![1], 8)))).len(), 2);
    }

    #[test]
    fn skew_lender_yield_failure_and_restore_failure_abort_without_resume_gang() {
        let assert_aborted = |cmds: &[Command]| {
            assert!(!cmds.iter().any(|x| matches!(x, Command::ResumeGang { .. })));
            assert_eq!(cmds.iter().filter(|x| matches!(x, Command::AbortNcclComm { .. })).count(), 2);
            assert_eq!(cmds.iter().filter(|x| matches!(x, Command::CancelWorkerJob { job_id: JobId(1), .. })).count(), 2);
            assert!(cmds.iter().any(|x| matches!(x, Command::FailJob { job_id: JobId(1), .. })));
        };
        let mut c1 = boot(2, 48, 64); let _ = start_gang(&mut c1, 1, vec![gpu(0), gpu(1)], 10, true);
        let st1 = suspends(&c1.apply(Tick(20), Event::SubmitJob(job(10, JobPriority::Interactive, "q", vec![1], 8))));
        assert!(c1.apply(Tick(21), Event::GangStepStopped { stamp: st1[&gpu(0)].0, gpu: gpu(0), step_idx: 4, collectives_drained: true }).is_empty());
        assert_aborted(&c1.apply(Tick(22), Event::GangStepStopped { stamp: st1[&gpu(1)].0, gpu: gpu(1), step_idx: 5, collectives_drained: true }));

        let mut c2 = boot(2, 48, 64); let _ = start_gang(&mut c2, 1, vec![gpu(0), gpu(1)], 10, true);
        let st2 = suspends(&c2.apply(Tick(20), Event::SubmitJob(job(10, JobPriority::Interactive, "q", vec![1], 8))));
        for g in [gpu(0), gpu(1)] { let _ = c2.apply(Tick(21), Event::GangStepStopped { stamp: st2[&g].0, gpu: g, step_idx: 4, collectives_drained: true }); }
        assert_aborted(&c2.apply(Tick(23), Event::AckNotYieldable { stamp: st2[&gpu(1)].0, gpu: gpu(1), eta_ms: Some(1000), reason: "unmap_oom".into() }));

        for (ok, reg) in [(false, true), (true, false)] {
            let mut c3 = boot(2, 48, 64); let _ = start_gang(&mut c3, 1, vec![gpu(0), gpu(1)], 10, true);
            let st3 = suspends(&c3.apply(Tick(20), Event::SubmitJob(job(10, JobPriority::Interactive, "q", vec![1], 8))));
            for g in [gpu(0), gpu(1)] { let _ = c3.apply(Tick(21), Event::GangStepStopped { stamp: st3[&g].0, gpu: g, step_idx: 4, collectives_drained: true }); }
            let _ = c3.apply(Tick(23), Event::AckYielded { stamp: st3[&gpu(1)].0, gpu: gpu(1), freed_vram_bytes: 20 * GIB, post_reclaim_free_bytes: 30 * GIB });
            let _ = c3.apply(Tick(24), Event::JobFinished { job_id: JobId(10), ok: true, detail: String::new() });
            assert_aborted(&c3.apply(Tick(25), Event::LenderRestored { stamp: st3[&gpu(1)].0, gpu: gpu(1), ok, registration_valid: reg }));
        }
    }

    #[test]
    fn m09_nonzero_rank_worker_exited_mid_preemption_isolates_fault_and_preserves_disjoint_gang() {
        let mut c = boot(4, 48, 128);
        let _ = start_gang(&mut c, 1, vec![gpu(0), gpu(1)], 10, true);
        let _ = start_gang(&mut c, 2, vec![gpu(2), gpu(3)], 15, false);
        let st = suspends(&c.apply(Tick(20), Event::SubmitJob(job(10, JobPriority::Interactive, "q", vec![1], 8))));
        for g in [gpu(0), gpu(1)] { let _ = c.apply(Tick(21), Event::GangStepStopped { stamp: st[&g].0, gpu: g, step_idx: 2, collectives_drained: true }); }
        let dead = c.apply(Tick(25), Event::WorkerExited { gpu: gpu(1), worker_incarnation: 1, reason: "sigkill".into() });
        assert!(!dead.iter().any(|x| matches!(x, Command::ResumeGang { .. })));
        assert!(dead.iter().any(|x| matches!(x, Command::AbortNcclComm { gpu: g, .. } if *g == gpu(0))) && dead.iter().any(|x| matches!(x, Command::CancelWorkerJob { job_id: JobId(1), gpu: g, .. } if *g == gpu(0))));
        assert!(dead.iter().any(|x| matches!(x, Command::FailJob { job_id: JobId(1), .. })) && dead.iter().any(|x| matches!(x, Command::SpawnWorker { gpu: g, next_incarnation: 2 } if *g == gpu(1))));
        assert!(!dead.iter().any(|x| matches!(x, Command::AbortNcclComm { gpu: g, .. } | Command::CancelWorkerJob { gpu: g, .. } if *g == gpu(2) || *g == gpu(3))));
        assert!(matches!(c.comm_state(&CommKey::new(vec![gpu(2), gpu(3)])), Some(CommState::Ready { .. })) && matches!(c.gpu_state(&gpu(2)), Some(GpuState::Busy { job_id: JobId(2), .. })) && c.preempt_round(JobId(1)).is_none());
        assert!(c.apply(Tick(40), Event::JobFinished { job_id: JobId(2), ok: true, detail: String::new() }).iter().any(|x| matches!(x, Command::CompleteJob { job_id: JobId(2) })));

        let mut c2 = boot(2, 48, 64); let _ = start_gang(&mut c2, 1, vec![gpu(0), gpu(1)], 10, true);
        let st2 = suspends(&c2.apply(Tick(20), Event::SubmitJob(job(10, JobPriority::Interactive, "q", vec![1], 8))));
        for g in [gpu(0), gpu(1)] { let _ = c2.apply(Tick(21), Event::GangStepStopped { stamp: st2[&g].0, gpu: g, step_idx: 2, collectives_drained: true }); }
        let _ = c2.apply(Tick(22), Event::AckYielded { stamp: st2[&gpu(1)].0, gpu: gpu(1), freed_vram_bytes: 20 * GIB, post_reclaim_free_bytes: 30 * GIB });
        let d0 = c2.apply(Tick(25), Event::WorkerExited { gpu: gpu(0), worker_incarnation: 1, reason: "oom".into() });
        assert!(!d0.iter().any(|x| matches!(x, Command::ResumeGang { .. })) && d0.iter().any(|x| matches!(x, Command::FailJob { job_id: JobId(1), .. })) && matches!(c2.gpu_state(&gpu(1)), Some(GpuState::Busy { job_id: JobId(10), .. })));
        assert!(c2.apply(Tick(30), Event::JobFinished { job_id: JobId(10), ok: true, detail: String::new() }).iter().any(|x| matches!(x, Command::CompleteJob { job_id: JobId(10) })));
    }

    #[test]
    fn tier1_coresidency_guard_strictly_1gpu_non_peak_with_live_residency_never_gangs() {
        let mut g = boot(2, 80, 128); let _ = start_gang(&mut g, 1, vec![gpu(0), gpu(1)], 10, true);
        for i in 0..2 { let _ = g.apply(Tick(15), Event::ResidencyReport { gpu: gpu(i), worker_incarnation: 1, residency: GpuResidency { gpu: gpu(i), local_ordinal: i, worker_incarnation: 1, nvml_free_bytes: 50 * GIB, varena_reclaimable_bytes: 10 * GIB, ..Default::default() } }); }
        assert!(!g.gpu_status_overlays()[&gpu(0)].tier1_capable);
        let gc = g.apply(Tick(20), Event::SubmitJob(job(10, JobPriority::Interactive, "q", vec![1], 8)));
        assert!(gc.iter().any(|x| matches!(x, Command::SuspendGang { .. })) && !gc.iter().any(|x| matches!(x, Command::DispatchGangRank { job_id: JobId(10), .. })));

        let mut s = boot(1, 80, 128); let _ = s.apply(Tick(10), Event::SubmitJob(job(1, JobPriority::Normal, "h3", vec![1], 16)));
        let _ = s.apply(Tick(11), Event::ResidencyReport { gpu: gpu(0), worker_incarnation: 1, residency: GpuResidency { gpu: gpu(0), local_ordinal: 0, worker_incarnation: 1, nvml_free_bytes: 20 * GIB, varena_reclaimable_bytes: 10 * GIB, ..Default::default() } });
        assert!(s.gpu_status_overlays()[&gpu(0)].tier1_capable);
        let co = s.apply(Tick(12), Event::SubmitJob(job(2, JobPriority::Interactive, "q", vec![1], 8)));
        assert!(co.iter().any(|x| matches!(x, Command::DispatchGangRank { job_id: JobId(2), gpu: g, .. } if *g == gpu(0))) && !co.iter().any(|x| matches!(x, Command::SuspendGang { .. })) && s.coresident_job(&gpu(0)) == Some(JobId(2)));
        let _ = s.apply(Tick(15), Event::JobFinished { job_id: JobId(2), ok: true, detail: String::new() });
        assert!(s.coresident_job(&gpu(0)).is_none() && matches!(s.gpu_state(&gpu(0)), Some(GpuState::Busy { job_id: JobId(1), .. })));
        let _ = s.apply(Tick(16), Event::JobProgress { job_id: JobId(1), gpu: gpu(0), phase: StagePhase::PeakDecode, step_ms: None, remaining_ms: Some(1_000) });
        assert!(!s.gpu_status_overlays()[&gpu(0)].tier1_capable && s.apply(Tick(17), Event::SubmitJob(job(3, JobPriority::Interactive, "q", vec![1], 8))).is_empty());
    }

    #[test]
    fn b1_same_worker_borrower_queues_and_committed_host_ram_preserves_resume_headroom() {
        let mut c = boot(4, 48, 128);
        let mut gang = job(1, JobPriority::Normal, "minimax-h3", vec![4], 0);
        (gang.per_rank_host_ram_bytes, gang.per_rank_host_ram_credit_bytes) = (2 * GIB, 32 * GIB);
        let m = c.apply(Tick(10), Event::SubmitJob(gang));
        let (cid, cgen) = match &m[0] { Command::MintNcclUniqueId { comm_id, comm_generation, .. } => (*comm_id, *comm_generation), o => panic!("{o:?}") };
        let gpus = vec![gpu(0), gpu(1), gpu(2), gpu(3)];
        let _ = c.apply(Tick(11), Event::NcclUniqueIdMinted { comm_id: cid, comm_generation: cgen, gang_gpus: gpus.clone(), unique_id_b64: "U".into(), worker_incarnation: 1 });
        let disp: Vec<_> = gpus.iter().flat_map(|g| c.apply(Tick(12), Event::NcclCommReady { comm_id: cid, comm_generation: cgen, gang_gpus: gpus.clone(), gpu: g.clone(), worker_incarnation: 1, comm_vram_bytes: 64 << 20 })).collect();
        // Full 32 GiB optional credit granted per rank, while committed host RAM is 4 * 2 GiB = 8 GiB (NOT 128 GiB!).
        assert!(disp.iter().all(|cmd| matches!(cmd, Command::DispatchGangRank { host_ram_credit_bytes, .. } if *host_ram_credit_bytes == 32 * GIB)));
        assert_eq!(c.committed_host_ram_bytes(), 8 * GIB);
        let _ = c.apply(Tick(13), Event::JobProgress { job_id: JobId(1), gpu: gpu(0), phase: StagePhase::Denoise, step_ms: Some(500), remaining_ms: Some(10_000) });

        // (a) Non-LLM same-worker interactive borrower (`independent_borrower_path: false`) MUST queue, NEVER suspend!
        let mut same_worker = job(2, JobPriority::Interactive, "flux2", vec![1], 0);
        (same_worker.independent_borrower_path, same_worker.per_rank_host_ram_bytes) = (false, 1 << 20);
        assert!(c.apply(Tick(14), Event::SubmitJob(same_worker)).is_empty() && !c.is_job_suspended(JobId(1)));
        // (b) Ordinary Normal job queues without preempting.
        assert!(c.apply(Tick(15), Event::SubmitJob(job(3, JobPriority::Normal, "flux2", vec![1], 0))).is_empty() && !c.is_job_suspended(JobId(1)));
        // (c) Genuine host RAM exhaustion (125 GiB > 120 GiB remaining) refuses preemption cleanly, preserving victim resume floor.
        let mut huge_llm = job(4, JobPriority::Interactive, "qwen4-huge", vec![1], 0);
        (huge_llm.independent_borrower_path, huge_llm.per_rank_host_ram_bytes) = (true, 125 * GIB);
        assert!(c.apply(Tick(16), Event::SubmitJob(huge_llm)).is_empty() && !c.is_job_suspended(JobId(1)));
        // (d) Live reported host RAM exhaustion across all 4 ranks (4 * 30 GiB = 120 GiB) blocks a 16 GiB interactive LLM.
        for i in 0..4 {
            let _ = c.apply(Tick(17), Event::ResidencyReport { gpu: gpu(i), worker_incarnation: 1, residency: GpuResidency { gpu: gpu(i), local_ordinal: i, worker_incarnation: 1, nvml_free_bytes: 20 * GIB, host_ram_used_bytes: 30 * GIB, ..Default::default() } });
        }
        let mut llm16 = job(5, JobPriority::Interactive, "qwen4", vec![1], 0);
        (llm16.independent_borrower_path, llm16.per_rank_host_ram_bytes) = (true, 16 * GIB);
        assert!(c.apply(Tick(18), Event::SubmitJob(llm16)).is_empty() && !c.is_job_suspended(JobId(1)));
        // Once live host RAM drops back to 2 GiB/rank, the 16 GiB independent LLM preempts and completes before restoration!
        let mut trig = Vec::new();
        for i in 0..4 {
            trig.extend(c.apply(Tick(19), Event::ResidencyReport { gpu: gpu(i), worker_incarnation: 1, residency: GpuResidency { gpu: gpu(i), local_ordinal: i, worker_incarnation: 1, nvml_free_bytes: 20 * GIB, host_ram_used_bytes: 2 * GIB, ..Default::default() } }));
        }
        let st = suspends(&trig);
        assert_eq!(st.len(), 4);
        let y: Vec<_> = (0..4).flat_map(|i| c.apply(Tick(20), Event::GangStepStopped { stamp: st[&gpu(i)].0, gpu: gpu(i), step_idx: 2, collectives_drained: true })).collect();
        assert!(matches!(y.as_slice(), [Command::YieldLenderVram { .. }]));
        let d = c.apply(Tick(21), Event::AckYielded { stamp: st[&gpu(3)].0, gpu: gpu(3), freed_vram_bytes: 24 * GIB, post_reclaim_free_bytes: 36 * GIB });
        assert!(d.iter().any(|x| matches!(x, Command::DispatchGangRank { job_id: JobId(5), gpu: g, .. } if *g == gpu(3))));
        // Note: same-worker borrower JobId(2) MUST NOT be dispatched onto the suspended lender!
        let rest = c.apply(Tick(22), Event::JobFinished { job_id: JobId(5), ok: true, detail: String::new() });
        assert!(!rest.iter().any(|x| matches!(x, Command::DispatchGangRank { job_id: JobId(2), .. })));
        assert!(rest.iter().any(|x| matches!(x, Command::RestoreLender { job_id: JobId(1), host_ram_credit_bytes, .. } if *host_ram_credit_bytes == 32 * GIB)));
    }

    #[test]
    fn b2_aborting_pause_epoch_handles_both_orders_cancel_exit_stale_and_undrained_collectives() {
        // Order A: rank 0 sends `AckNotYieldable` BEFORE rank 1 sends late `GangStepStopped`!
        let mut c = boot(2, 48, 64);
        let _ = start_gang(&mut c, 1, vec![gpu(0), gpu(1)], 10, true);
        let st = suspends(&c.apply(Tick(20), Event::SubmitJob(job(10, JobPriority::Interactive, "q", vec![1], 8))));
        assert!(c.apply(Tick(21), Event::AckNotYieldable { stamp: st[&gpu(0)].0, gpu: gpu(0), eta_ms: Some(1_000), reason: "busy".into() }).is_empty());
        assert_eq!(c.aborting_preemptions().len(), 1);
        let late = c.apply(Tick(22), Event::GangStepStopped { stamp: st[&gpu(1)].0, gpu: gpu(1), step_idx: 6, collectives_drained: true });
        assert!(matches!(late.as_slice(), [Command::ResumeGang { job_id: JobId(1), gpu: g, step_idx: 6, .. }] if *g == gpu(1)));
        // Duplicate late stop is idempotent; GangResumed settles and prunes the epoch; stale ack afterward is ignored.
        let dup = c.apply(Tick(23), Event::GangStepStopped { stamp: st[&gpu(1)].0, gpu: gpu(1), step_idx: 6, collectives_drained: true });
        assert!(matches!(dup.as_slice(), [Command::ResumeGang { gpu: g, step_idx: 6, .. }] if *g == gpu(1)));
        assert!(c.apply(Tick(24), Event::GangResumed { stamp: st[&gpu(1)].0, gpu: gpu(1), step_idx: 6 }).is_empty() && c.aborting_preemptions().is_empty());
        let h = c.state_hash();
        assert!(c.apply(Tick(25), Event::GangStepStopped { stamp: st[&gpu(1)].0, gpu: gpu(1), step_idx: 6, collectives_drained: true }).is_empty() && c.state_hash() == h);

        // Order B (4 ranks): rank 0 stops -> rank 1 refuses -> rank 0 resumed immediately, rank 2 late stops & resumes, rank 3 late disarms!
        let mut c4 = boot(4, 48, 64);
        let _ = start_gang(&mut c4, 1, vec![gpu(0), gpu(1), gpu(2), gpu(3)], 10, true);
        let st4 = suspends(&c4.apply(Tick(20), Event::SubmitJob(job(10, JobPriority::Interactive, "q", vec![1], 8))));
        assert!(c4.apply(Tick(21), Event::GangStepStopped { stamp: st4[&gpu(0)].0, gpu: gpu(0), step_idx: 4, collectives_drained: true }).is_empty());
        let r0 = c4.apply(Tick(22), Event::AckNotYieldable { stamp: st4[&gpu(1)].0, gpu: gpu(1), eta_ms: None, reason: "mid".into() });
        assert!(matches!(r0.as_slice(), [Command::ResumeGang { gpu: g, step_idx: 4, .. }] if *g == gpu(0)) && c4.aborting_preemptions().len() == 1);
        let r2 = c4.apply(Tick(23), Event::GangStepStopped { stamp: st4[&gpu(2)].0, gpu: gpu(2), step_idx: 4, collectives_drained: true });
        assert!(matches!(r2.as_slice(), [Command::ResumeGang { gpu: g, step_idx: 4, .. }] if *g == gpu(2)));
        assert!(c4.apply(Tick(24), Event::AckNotYieldable { stamp: st4[&gpu(3)].0, gpu: gpu(3), eta_ms: None, reason: "disarm".into() }).is_empty());
        let _ = c4.apply(Tick(25), Event::GangResumed { stamp: st4[&gpu(0)].0, gpu: gpu(0), step_idx: 4 });
        assert!(!c4.aborting_preemptions().is_empty());
        let _ = c4.apply(Tick(26), Event::GangResumed { stamp: st4[&gpu(2)].0, gpu: gpu(2), step_idx: 4 });
        assert!(c4.aborting_preemptions().is_empty());

        // Cancellation mid-abort suppresses late ResumeGang; worker exit mid-abort cleans up cleanly.
        let mut cc = boot(2, 48, 64);
        let _ = start_gang(&mut cc, 1, vec![gpu(0), gpu(1)], 10, true);
        let stc = suspends(&cc.apply(Tick(20), Event::SubmitJob(job(10, JobPriority::Interactive, "q", vec![1], 8))));
        let _ = cc.apply(Tick(21), Event::AckNotYieldable { stamp: stc[&gpu(0)].0, gpu: gpu(0), eta_ms: None, reason: "busy".into() });
        let _ = cc.apply(Tick(22), Event::CancelJob { job_id: JobId(1), reason: "user_cancel".into() });
        assert!(cc.aborting_preemptions().is_empty() && cc.apply(Tick(23), Event::GangStepStopped { stamp: stc[&gpu(1)].0, gpu: gpu(1), step_idx: 5, collectives_drained: true }).is_empty());

        let mut ce = boot(2, 48, 64);
        let _ = start_gang(&mut ce, 1, vec![gpu(0), gpu(1)], 10, true);
        let ste = suspends(&ce.apply(Tick(20), Event::SubmitJob(job(10, JobPriority::Interactive, "q", vec![1], 8))));
        let _ = ce.apply(Tick(21), Event::AckNotYieldable { stamp: ste[&gpu(0)].0, gpu: gpu(0), eta_ms: None, reason: "busy".into() });
        let _ = ce.apply(Tick(22), Event::WorkerExited { gpu: gpu(1), worker_incarnation: 1, reason: "died".into() });
        assert!(ce.aborting_preemptions().is_empty());

        // Missing `collectives_drained: true` proof fails closed with ZERO YieldLenderVram or ResumeGang!
        let mut cu = boot(2, 48, 64);
        let _ = start_gang(&mut cu, 1, vec![gpu(0), gpu(1)], 10, true);
        let stu = suspends(&cu.apply(Tick(20), Event::SubmitJob(job(10, JobPriority::Interactive, "q", vec![1], 8))));
        let fail = cu.apply(Tick(21), Event::GangStepStopped { stamp: stu[&gpu(0)].0, gpu: gpu(0), step_idx: 3, collectives_drained: false });
        assert!(!fail.iter().any(|x| matches!(x, Command::YieldLenderVram { .. } | Command::ResumeGang { .. })));
        assert!(fail.iter().any(|x| matches!(x, Command::FailJob { job_id: JobId(1), .. })));
    }
}
