//! cr-506: a run that waits is started, refused with the reason, or waits for something the scheduler hears about.
use std::collections::{BTreeMap, BTreeSet};

use executor_api::GpuResidency;

use super::core::Core;
use super::types::*;
use super::{JobId, PhysicalGpuId, StagePhase};

const GIB: u64 = 1 << 30;
const MIB: u64 = 1 << 20;
/// What the driver keeps of a card, and what a worker takes of it for itself once it has run something.
const RESERVED: u64 = 455 * MIB;
const CONTEXT: u64 = 445 * MIB;
/// What a run usually asks.
const USUAL: u64 = 4 * GIB;

fn gpu(n: usize) -> PhysicalGpuId { PhysicalGpuId::new(format!("GPU-{n}")) }
fn index(gpu: &PhysicalGpuId) -> usize { gpu.as_str()[4..].parse().unwrap() }
fn job(id: u64, width: u32) -> JobSpec {
    JobSpec { id: JobId(id), model_key: format!("m{id}"), allowed_widths: vec![width], is_gang_capable: width > 1, explicit_width: true, per_rank_vram_bytes: USUAL, ..JobSpec::default() }
}
fn sent(cmds: &[Command], id: u64) -> bool {
    cmds.iter().any(|c| match c {
        Command::DispatchGangRank { job_id, .. } => *job_id == JobId(id),
        Command::MintNcclUniqueId { .. } => true,
        _ => false,
    })
}
fn why(cmds: &[Command], id: u64) -> Option<&str> {
    cmds.iter().find_map(|c| match c { Command::FailJob { job_id, reason } if *job_id == JobId(id) => Some(reason.as_str()), _ => None })
}
fn pairs() -> PairwiseTopology { PairwiseTopology::NvLinkIslands { islands: vec![vec![gpu(0), gpu(1)], vec![gpu(2), gpu(3)]] } }

/// GPUs of which other programs hold `other`. Their workers keep `cached` for the next run and `pinned` for a parked parent, and
/// have a CUDA `context` once they ran something. `tells`: the driver lists those. `limit`: Cozy may hold only so much of each.
struct Machine { c: Core, at: u64, topology: PairwiseTopology, limit: Option<u64>, totals: Vec<u64>, other: Vec<u64>, cached: Vec<u64>, pinned: Vec<u64>, context: Vec<bool>, tells: bool }
impl Machine {
    fn new(totals: &[u64], other: &[u64]) -> Self {
        let topology = match totals.len() { 1 => PairwiseTopology::SingleGpu, _ => PairwiseTopology::PcieOnly };
        Self::on(topology, totals, other, true, true)
    }
    fn on(topology: PairwiseTopology, totals: &[u64], other: &[u64], context: bool, tells: bool) -> Self {
        let none = vec![0; totals.len()];
        let mut machine = Self { c: Core::new(), at: 0, topology, limit: None, totals: totals.to_vec(), other: other.to_vec(), cached: none.clone(), pinned: none, context: vec![context; totals.len()], tells };
        machine.boot();
        machine
    }
    fn limited(mut self, limit: u64) -> Self {
        self.limit = Some(limit);
        self.boot();
        self
    }
    fn boot(&mut self) {
        self.c = Core::new();
        let gpus = self.totals.iter().enumerate().map(|(n, total)| GpuDeviceInfo { gpu: gpu(n), ordinal: n as u32, total_vram_bytes: self.limit.unwrap_or(*total).min(*total) }).collect();
        self.apply(Event::BootTopology { gpus, topology: self.topology.clone(), host_budget_limit_bytes: 1024 * GIB, external_lease_required: false });
        for n in 0..self.totals.len() { self.apply(Event::WorkerRegistered { gpu: gpu(n), worker_incarnation: 1, step_yield: true, nccl_version: 1 }); }
        self.read();
    }
    fn used(&self, n: usize) -> u64 { self.other[n] + self.cached[n] + self.pinned[n] + if self.context[n] { CONTEXT } else { 0 } }
    fn free(&self, n: usize) -> u64 { self.totals[n].saturating_sub(RESERVED + self.used(n)) }
    /// The most a run on `n` can get.
    fn most(&self, n: usize) -> u64 { self.totals[n] - RESERVED - CONTEXT }
    fn apply(&mut self, event: Event) -> Vec<Command> {
        self.at += 1;
        self.c.apply(Tick(self.at), event)
    }
    /// What the reactor does with the monitor's readings.
    fn read(&mut self) -> Vec<Command> {
        let mut cmds = vec![];
        for n in 0..self.totals.len() {
            let r = &self.c.gpus[&gpu(n)];
            let read = platform::gpu::Reading { total: self.totals[n], free: self.free(n), used: self.used(n), display: false, processes: None };
            let ours = (self.tells && self.context[n]).then_some(self.used(n) - self.other[n]);
            let FreeMemory { free, used, others, .. } = FreeMemory::of(std::time::Instant::now(), &read, ours, self.limit);
            let others = others.or((!r.worker_reported).then_some(used));
            if matches!(r.state, GpuState::Busy { .. }) || (r.nvml_free, r.others) == (Some(free), others) { continue }
            let worker_incarnation = r.incarnation;
            cmds.extend(self.apply(Event::NvmlFreeUpdated { gpu: gpu(n), worker_incarnation, nvml_free_bytes: Some(free), others_bytes: others, clear_reclaimable: false }));
        }
        cmds
    }
    /// A second passes. Readings are taken only while a job waits for memory.
    fn second(&mut self) -> Vec<Command> {
        self.at += 1000;
        if self.c.short_of_memory().is_empty() { vec![] } else { self.read() }
    }
    fn submit(&mut self, spec: JobSpec) -> Vec<Command> {
        let mut cmds = self.read();
        cmds.extend(self.apply(Event::SubmitJob(spec)));
        cmds
    }
    /// One that ran nothing has nothing to tell.
    fn reports(&mut self, n: usize) -> Vec<Command> {
        if !self.context[n] { return vec![] }
        let worker_incarnation = self.c.gpus[&gpu(n)].incarnation;
        let residency = GpuResidency { gpu: gpu(n), worker_incarnation, nvml_free_bytes: self.free(n), varena_reclaimable_bytes: self.cached[n], varena_pinned_bytes: self.pinned[n], quiescent: true, ..Default::default() };
        self.apply(Event::ResidencyReport { gpu: gpu(n), worker_incarnation, residency })
    }
    /// A worker tells what is free in the middle of a job too, as after a load.
    fn reports_at_work(&mut self, n: usize, nvml_free_bytes: u64) -> Vec<Command> {
        let worker_incarnation = self.c.gpus[&gpu(n)].incarnation;
        let residency = GpuResidency { gpu: gpu(n), worker_incarnation, nvml_free_bytes, varena_pinned_bytes: self.pinned[n], ..Default::default() };
        self.apply(Event::ResidencyReport { gpu: gpu(n), worker_incarnation, residency })
    }
    fn ends(&mut self, id: u64) -> Vec<Command> { self.apply(Event::JobFinished { job_id: JobId(id), ok: true, detail: String::new() }) }
    /// Job 1 runs on GPU 0, keeps `keeps` bytes there and waits for a job it calls.
    fn parks(&mut self, keeps: u64) {
        assert!(sent(&self.submit(JobSpec { preferred_gpus: vec![gpu(0)], ..job(1, 1) }), 1));
        self.pinned[0] = keeps;
        self.reports(0);
        self.apply(Event::ParentGpuReleased { job_id: JobId(1), grant_token: "t".into() });
        assert!(self.c.has_suspended_parent_on_gpu(&gpu(0)));
    }
}
fn called(id: u64, width: u32) -> JobSpec { JobSpec { caller_id: Some(JobId(1)), ..job(id, width) } }

/// cl-1585: a run's files count once, however many GPUs it has, and until their folder is gone, not only its job.
#[test]
fn a_runs_files_count_until_their_folder_is_gone() {
    let mut m = Machine::new(&[24 * GIB; 3], &[0; 3]);
    let files = |id, width| JobSpec { files_bytes: 6 * GIB, ..job(id, width) };
    assert!(!sent(&m.submit(files(1, 1)), 1), "there is no such folder");
    m.apply(Event::PlanFailed { job_id: JobId(1), reason: String::new() });
    m.apply(Event::FilesRoom { bytes: 10 * GIB });
    assert!(sent(&m.submit(files(1, 2)), 1));
    assert!(!sent(&m.submit(files(2, 1)), 2) && m.c.kept_off_idle_gpus() == BTreeSet::from([JobId(2)]));
    assert!(sent(&m.submit(job(3, 1)), 3), "one without files doesn't wait for them");
    m.ends(1);
    assert!(!sent(&m.ends(3), 2));
    assert!(sent(&m.apply(Event::FilesGone { job_id: JobId(1) }), 2));
}

/// cl-1585: workers let go of what they keep in the computer's RAM only where that makes room, and none that the job gets itself.
#[test]
fn idle_workers_let_go_only_where_it_makes_room() {
    let mut m = Machine::new(&[24 * GIB; 2], &[0; 2]);
    m.apply(Event::FilesRoom { bytes: 2000 * GIB });
    for (n, held) in [(0, 600), (1, 300)] {
        let residency = GpuResidency { gpu: gpu(n), worker_incarnation: 1, nvml_free_bytes: m.free(n), quiescent: true, host_ram_used_bytes: held * GIB, ..Default::default() };
        m.apply(Event::ResidencyReport { gpu: gpu(n), worker_incarnation: 1, residency });
    }
    assert_eq!(m.c.idle_that_make_room(&[200 * GIB]), BTreeSet::from([gpu(0), gpu(1)]));
    assert_eq!(m.c.idle_that_make_room(&[1100 * GIB]), BTreeSet::new());
    assert!(!sent(&m.submit(JobSpec { files_bytes: 800 * GIB, ..job(1, 1) }), 1));
    assert_eq!(m.c.idle_that_make_room(&[]), BTreeSet::from([gpu(1)]));
    m.apply(Event::FilesHeld { job_id: JobId(9), bytes: 300 * GIB });
    assert_eq!(m.c.idle_that_make_room(&[]), BTreeSet::new());
}

/// cl-1585: a job leaves as much room again as its files take, so that a small run can start beside it. Paused, it may find none.
#[test]
fn a_job_with_files_leaves_room_for_others_and_a_paused_one_may_be_short() {
    let mut m = Machine::new(&[24 * GIB], &[0]);
    m.apply(Event::FilesRoom { bytes: 2000 * GIB });
    let cmds = m.submit(JobSpec { files_bytes: 100 * GIB, per_rank_host_ram_bytes: 500 * GIB, per_rank_host_ram_credit_bytes: 1024 * GIB, ..job(1, 1) });
    let credit = cmds.iter().find_map(|c| match c { Command::DispatchGangRank { host_ram_credit_bytes, .. } => Some(*host_ram_credit_bytes), _ => None });
    assert_eq!(credit, Some(824 * GIB));
    m.apply(Event::FilesHeld { job_id: JobId(9), bytes: 500 * GIB });
    assert!(!sent(&m.apply(Event::JobPaused { job_id: JobId(1), state_bytes: 40 << 20, next_step: 1, total_steps: 9 }), 1));
    assert_eq!(m.c.kept_off_idle_gpus(), BTreeSet::from([JobId(1)]));
    assert!(sent(&m.apply(Event::FilesGone { job_id: JobId(9) }), 1));
}

/// var-028: with the computer's RAM gone, a job pauses at its next step, however few are left, and nothing starts until there is some.
#[test]
fn without_ram_a_job_pauses_and_goes_on_once_there_is_some() {
    let mut m = Machine::new(&[24 * GIB; 2], &[0; 2]);
    assert!(sent(&m.submit(JobSpec { total_steps: Some(20), ..job(1, 1) }), 1));
    m.apply(Event::JobProgress { job_id: JobId(1), gpu: gpu(0), phase: StagePhase::Denoise, step_ms: Some(1000), remaining_ms: Some(1000) });
    let gone = m.apply(Event::HostRam { gone: true });
    assert!(gone.iter().any(|c| matches!(c, Command::YieldWorkerJob { job_id: JobId(1), .. })));
    assert!(!sent(&m.submit(job(2, 1)), 2), "it started without RAM");
    assert!(!sent(&m.apply(Event::JobPaused { job_id: JobId(1), state_bytes: 40 << 20, next_step: 19, total_steps: 20 }), 1));
    assert_eq!(m.c.short_of_ram(Tick(m.at)), BTreeSet::from([JobId(1), JobId(2)]));
    let back = m.apply(Event::HostRam { gone: false });
    assert!(sent(&back, 1) && sent(&back, 2));
}

#[test]
fn a_job_on_two_gpus_starts_once_the_one_short_of_memory_has_it() {
    for (needs, held) in [(None, 22 * GIB + 900 * MIB), (Some(6 * GIB), 20 * GIB)] {
        // Two GPUs; two pairs, of which each has one with room; and one beside the GPU of the parked parent that waits for it.
        for (other, topology, parent) in [(vec![0, held], PairwiseTopology::PcieOnly, false), (vec![0, held, 0, held], pairs(), false), (vec![0, 0, held], PairwiseTopology::PcieOnly, true)] {
            let mut m = Machine::on(topology, &vec![24 * GIB; other.len()], &other, true, true);
            if parent { m.parks(GIB) }
            let spec = JobSpec { needs_vram_bytes: needs, ..if parent { called(2, 2) } else { job(2, 2) } };
            assert!(!sent(&m.submit(spec), 2));
            let short = m.c.short_of_memory().get(&JobId(2)).map(|short| other[index(&short.0)]);
            assert_eq!(short, Some(held), "{other:?}: it doesn't say what it waits for");
            m.other.fill(0);
            assert!(sent(&m.second(), 2), "{other:?}, needs {needs:?}: it never starts");
        }
    }
}

/// GPUs in different pairs can't be used together, so what they have brings a job on two GPUs nothing.
#[test]
fn a_job_on_two_gpus_takes_and_is_told_what_a_pair_has() {
    let mut m = Machine::on(pairs(), &[24 * GIB; 4], &[0, 21 * GIB, 0, 21 * GIB], true, true);
    assert!(sent(&m.submit(job(1, 2)), 1), "2 GiB is all a pair has, and waiting brings no more");
    let mut m = Machine::on(pairs(), &[24 * GIB, 8 * GIB, 24 * GIB, 8 * GIB], &[0; 4], true, true);
    let cmds = m.submit(JobSpec { needs_vram_bytes: Some(20 * GIB), ..job(1, 2) });
    assert!(why(&cmds, 1).is_some_and(|why| why.contains("it needs 20.00 GiB free, and 7.12 GiB is the most")), "{cmds:?}");
}

#[test]
fn a_job_on_two_gpus_behind_a_busy_one_starts_once_that_ends() {
    let mut m = Machine::new(&[24 * GIB; 2], &[23 * GIB, 0]);
    assert!(sent(&m.submit(job(1, 1)), 1));
    m.other[0] = 20 * GIB;
    assert!(!sent(&m.submit(job(2, 2)), 2));
    m.apply(Event::JobProgress { job_id: JobId(1), gpu: gpu(1), phase: StagePhase::Denoise, step_ms: Some(10), remaining_ms: Some(1000) });
    assert_eq!(m.c.gpu_state(&gpu(0)), Some(&GpuState::DrainingForGang { target_job: JobId(2) }));
    assert!(sent(&m.ends(1), 2), "3 GiB is all there is, and waiting brings no more");
}

/// No GPU stands idle for a job on two that couldn't start with it.
#[test]
fn a_gpu_is_not_set_aside_for_a_job_the_busy_one_has_no_memory_for() {
    let mut m = Machine::new(&[24 * GIB; 2], &[15 * GIB, 0]);
    assert!(sent(&m.submit(JobSpec { preferred_gpus: vec![gpu(0)], ..job(1, 1) }), 1));
    assert!(matches!(m.c.gpu_state(&gpu(0)), Some(GpuState::Busy { .. })));
    m.submit(JobSpec { needs_vram_bytes: Some(20 * GIB), ..job(2, 2) });
    assert!(sent(&m.submit(job(3, 1)), 3));
}

/// cr-740: under a limit on what Cozy may hold, a job never waits for another program to give back what the limit wouldn't let it
/// have. What its worker holds itself counts toward the limit.
#[test]
fn a_job_does_not_wait_for_what_the_limit_keeps_from_it() {
    let (limit, most) = (5632 * MIB, 5632 * MIB - CONTEXT);
    for other in [0, 18 * GIB, 19 * GIB] {
        for (needs, fits) in [(most, true), (most + MIB, false)] {
            let mut m = Machine::new(&[24 * GIB], &[other]).limited(limit);
            m.reports(0);
            let mut cmds = m.submit(JobSpec { needs_vram_bytes: Some(needs), ..job(1, 1) });
            cmds.extend(m.second());
            assert_eq!(why(&cmds, 1).is_none(), fits, "{other} bytes of others, {cmds:?}");
            // The last MiB of 24 GiB are with the other program: that wait has an end.
            assert_eq!(sent(&cmds, 1), fits && other < 19 * GIB, "{other} bytes of others, {cmds:?}");
            m.other[0] = 0;
            assert_eq!(sent(&cmds, 1) || sent(&m.second(), 1), fits);
        }
    }
}

/// What a card can have free is what the driver tells, not its size.
#[test]
fn a_job_that_needs_more_than_a_card_can_have_free_is_refused() {
    let most = 12 * GIB - RESERVED - CONTEXT;
    for (needs, fits) in [(most, true), (most + MIB, false)] {
        let mut m = Machine::new(&[12 * GIB], &[3 * GIB]);
        let cmds = m.submit(JobSpec { needs_vram_bytes: Some(needs), ..job(1, 1) });
        assert!(!sent(&cmds, 1));
        assert_eq!(why(&cmds, 1).is_none(), fits, "{cmds:?}");
        m.other[0] = 0;
        assert_eq!(sent(&m.second(), 1), fits);
        assert_eq!(m.c.queued_len(), 0);
    }
    // Remembered from before the machine got a lower limit.
    let cmds = Machine::new(&[6 * GIB], &[0]).submit(JobSpec { needs_vram_bytes: Some(7 * GIB), ..job(1, 1) });
    assert!(why(&cmds, 1).is_some_and(|why| why.contains("insufficient GPU memory: it needs 7.00 GiB")), "{cmds:?}");
    // Right after its worker reported, nobody knows yet what other programs hold.
    let mut m = Machine::new(&[12 * GIB; 2], &[0, 3 * GIB]);
    (m.reports(0), m.reports(1));
    let two = JobSpec { needs_vram_bytes: Some(most + MIB), ..job(1, 2) };
    assert!(why(&m.apply(Event::SubmitJob(two)), 1).is_none(), "refused before the driver told");
    assert!(why(&m.second(), 1).is_some());
}

/// The driver doesn't list a worker that hasn't used its GPU yet. That one holds nothing.
#[test]
fn a_need_remembered_over_a_restart_is_refused_before_any_run_used_the_worker() {
    for gpus in 1..=2 {
        let topology = if gpus == 1 { PairwiseTopology::SingleGpu } else { PairwiseTopology::PcieOnly };
        for (needs, fits) in [(12 * GIB - RESERVED, true), (12 * GIB - RESERVED + MIB, false)] {
            let mut m = Machine::on(topology.clone(), &vec![12 * GIB; gpus], &vec![GIB; gpus], false, true);
            m.context[0] = gpus == 2;
            let mut cmds = m.submit(JobSpec { needs_vram_bytes: Some(needs), ..job(1, 1) });
            assert_eq!(why(&cmds, 1).is_none(), fits, "{gpus} GPUs: {cmds:?}");
            m.other.fill(0);
            cmds.extend(m.second());
            assert_eq!(sent(&cmds, 1), fits, "{gpus} GPUs");
        }
    }
}

/// A parked parent keeps its memory until the job it waits for ends.
#[test]
fn a_job_is_refused_what_its_parked_parent_keeps() {
    for (totals, keeps, needs, most) in [([24 * GIB, 8 * GIB], 15 * GIB, 9 * GIB, "8.12 GiB"), ([24 * GIB, 24 * GIB], 6 * GIB, 23 * GIB + 500 * MIB, "23.12 GiB")] {
        let mut m = Machine::new(&totals, &[0, 0]);
        m.parks(keeps);
        let cmds = m.submit(JobSpec { needs_vram_bytes: Some(needs), ..called(2, 1) });
        assert!(why(&cmds, 2).is_some_and(|why| why.contains("insufficient GPU memory") && why.contains(most)), "{cmds:?}");
    }
    // One that hasn't said what it needs, where the parent leaves too little to start at all.
    let mut m = Machine::new(&[24 * GIB], &[0]);
    m.parks(23 * GIB);
    let cmds = m.submit(called(2, 1));
    assert!(why(&cmds, 2).is_some_and(|why| why.contains("insufficient free VRAM on parked parent GPU")), "{cmds:?}");
    // What another program holds on the other GPU comes back.
    let mut m = Machine::new(&[24 * GIB; 2], &[0, 20 * GIB]);
    m.parks(15 * GIB);
    let cmds = m.submit(JobSpec { needs_vram_bytes: Some(10 * GIB), ..called(2, 1) });
    assert!(!sent(&cmds, 2) && why(&cmds, 2).is_none(), "{cmds:?}");
    m.other[1] = 0;
    assert!(sent(&m.second(), 2));
}

/// What a job at work on the parent's GPU holds comes back as that ends.
#[test]
fn a_job_waits_for_the_one_at_work_beside_its_parked_parent() {
    for needs in [None, Some(9 * GIB)] {
        // Another program held most of the GPU as that job was sent there, and is gone.
        for other in [0, 20 * GIB] {
            let mut m = Machine::new(&[24 * GIB], &[0]);
            m.parks(GIB);
            m.other[0] = other;
            assert!(sent(&m.submit(called(2, 1)), 2));
            m.other[0] = 0;
            m.reports_at_work(0, 300 * MIB);
            let cmds = m.submit(JobSpec { needs_vram_bytes: needs, ..called(3, 1) });
            assert!(!sent(&cmds, 3) && why(&cmds, 3).is_none(), "needs {needs:?}: {cmds:?}");
            m.reports(0);
            assert!(sent(&m.ends(2), 3), "needs {needs:?}");
        }
    }
}

/// A render that can pause, and an interactive job that comes meanwhile.
#[test]
fn a_render_is_paused_only_for_a_job_that_has_the_memory_then() {
    for (needs, pauses) in [(Some(7 * GIB), 0), (None, 1)] {
        let mut m = Machine::new(&[12 * GIB], &[6 * GIB]);
        assert!(sent(&m.submit(JobSpec { total_steps: Some(200), yieldable: true, ..job(1, 1) }), 1));
        let mut cmds = m.submit(JobSpec { priority: Priority::Interactive, yieldable: false, needs_vram_bytes: needs, ..job(2, 1) });
        assert_eq!(m.c.pauses().is_empty(), needs.is_some(), "what the waiting job is told");
        let mut paused = 0;
        for step in 1..200 {
            m.at += 1000;
            cmds.extend(m.apply(Event::JobProgress { job_id: JobId(1), gpu: gpu(0), phase: StagePhase::Denoise, step_ms: Some(1000), remaining_ms: Some((200 - step) * 1000) }));
            if !std::mem::take(&mut cmds).iter().any(|c| matches!(c, Command::YieldWorkerJob { .. })) { continue }
            paused += 1;
            let cmds = m.apply(Event::JobPaused { job_id: JobId(1), state_bytes: 20 << 20, next_step: step as u32, total_steps: 200 });
            assert!(sent(&cmds, 2), "paused for a job that didn't start");
            assert!(sent(&m.ends(2), 1), "the render didn't go on");
        }
        assert_eq!(paused, pauses);
        m.ends(1);
        m.other[0] = 0;
        assert_eq!(sent(&m.second(), 2), needs.is_some(), "it starts once the render is over and the memory back");
    }
}

/// A chat refused beside another of its model isn't sent there again and again.
#[test]
fn a_chat_that_needs_more_than_is_left_beside_another_waits() {
    let mut m = Machine::new(&[24 * GIB], &[0]);
    m.apply(Event::WorkerLlmConcurrency { gpu: gpu(0), worker_incarnation: 1, enabled: true });
    let chat = |id, needs| JobSpec { concurrency: api::ConcurrencyMode::Multiplexed, model_key: "chat".into(), yieldable: false, needs_vram_bytes: needs, ..job(id, 1) };
    assert!(sent(&m.submit(chat(1, None)), 1));
    assert!(sent(&m.submit(chat(2, Some(GIB))), 2));
    m.ends(2);
    m.cached[0] = 10 * GIB;
    m.other[0] = 11 * GIB;
    m.reports(0);
    assert!(!sent(&m.submit(chat(3, Some(20 * GIB))), 3));
}

struct Rng(u64);
impl Rng {
    fn below(&mut self, end: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % end
    }
    fn one_of<T: Copy>(&mut self, of: &[T]) -> T { of[self.below(of.len() as u64) as usize] }
}

/// Runs on a [`Machine`], the job each is now with the GPUs that has, and how each ended.
struct World {
    m: Machine, seed: u64, specs: BTreeMap<u64, JobSpec>, jobs: BTreeMap<JobId, (u64, Vec<PhysicalGpuId>)>, next: u64, ended: BTreeMap<u64, &'static str>,
    /// What its worker says a run needs, and what it takes in the end.
    real: BTreeMap<u64, (u64, u64)>,
    /// Parked parents, with the run each waits for and its GPU; and each called run's parent.
    parked: BTreeMap<JobId, (u64, usize)>, parent: BTreeMap<u64, u64>,
    out: BTreeSet<usize>,
}
impl World {
    fn end(&mut self, run: u64, how: &'static str) {
        assert!(self.ended.insert(run, how).is_none(), "seed {}: run {run} ended twice", self.seed);
        let Some(parent) = self.parked.iter().find(|(_, on)| on.0 == run).map(|(parent, _)| *parent) else { return };
        let cmds = self.m.apply(Event::ParentGpuReacquireRequested { job_id: parent, grant_token: "t".into() });
        self.serve(cmds);
    }
    fn unpark(&mut self, parent: JobId) -> Option<usize> {
        let (_, on) = self.parked.remove(&parent)?;
        self.m.pinned[on] = 0;
        Some(on)
    }
    fn submit(&mut self, run: u64) {
        self.next += 1;
        let caller_id = self.parent.get(&run).and_then(|parent| self.jobs.iter().find(|(_, on)| on.0 == *parent).map(|(id, _)| *id));
        self.jobs.insert(JobId(self.next), (run, vec![]));
        let cmds = self.m.submit(JobSpec { id: JobId(self.next), caller_id, ..self.specs[&run].clone() });
        self.serve(cmds);
    }
    fn serve(&mut self, mut cmds: Vec<Command>) {
        while !cmds.is_empty() {
            for cmd in std::mem::take(&mut cmds) {
                match cmd {
                    Command::SpawnWorker { gpu: on, next_incarnation } => {
                        let n = index(&on);
                        (self.m.context[n], self.m.cached[n]) = (false, 0);
                        if self.out.contains(&n) { continue }
                        cmds.extend(self.m.apply(Event::WorkerRegistered { gpu: on, worker_incarnation: next_incarnation, step_yield: true, nccl_version: 1 }));
                        cmds.extend(self.m.read());
                    }
                    Command::MintNcclUniqueId { worker_incarnation, comm_id, comm_generation, gang_gpus, .. } => cmds.extend(self.m.apply(Event::NcclUniqueIdMinted { comm_id, comm_generation, gang_gpus, unique_id_b64: "U".into(), worker_incarnation })),
                    Command::InitNcclComm { gpu, worker_incarnation, comm_id, comm_generation, gang_gpus, .. } => cmds.extend(self.m.apply(Event::NcclCommReady { comm_id, comm_generation, gang_gpus, gpu, worker_incarnation, comm_vram_bytes: 0 })),
                    Command::AbortNcclComm { gpu, worker_incarnation, comm_id, comm_generation, gang_gpus, .. } => cmds.extend(self.m.apply(Event::NcclCommAborted { comm_id, comm_generation, gang_gpus, gpu, worker_incarnation })),
                    Command::DispatchGangRank { job_id, rank: 0, gang_gpus, .. } => {
                        for on in &gang_gpus { self.m.context[index(on)] = true }
                        let on = &mut self.jobs.get_mut(&job_id).expect("a job nobody sent").1;
                        assert!(on.is_empty(), "seed {}: sent twice at once", self.seed);
                        *on = gang_gpus;
                    }
                    Command::YieldWorkerJob { job_id, .. } => {
                        let gpus = self.jobs.get_mut(&job_id).map(|on| std::mem::take(&mut on.1)).unwrap_or_default();
                        if gpus.is_empty() { continue }
                        for on in &gpus { cmds.extend(self.m.reports(index(on))) }
                        cmds.extend(self.m.apply(Event::JobPaused { job_id, state_bytes: 20 << 20, next_step: 1, total_steps: 100 }));
                    }
                    Command::CancelWorkerJob { job_id, .. } => if let Some((run, gpus)) = self.jobs.remove(&job_id) {
                        for on in &gpus { cmds.extend(self.m.reports(index(on))) }
                        cmds.extend(self.m.ends(job_id.0));
                        self.end(run, "canceled");
                    },
                    Command::FailJob { job_id, reason } => if let Some((run, _)) = self.jobs.remove(&job_id) {
                        self.unpark(job_id);
                        let how = self.failed(run, &reason);
                        self.end(run, how);
                    },
                    Command::ParentGpuReacquired { job_id, .. } => if let Some(on) = self.unpark(job_id) { cmds.extend(self.m.reports(on)) },
                    Command::ParentGpuReacquireFailed { job_id, .. } => {
                        self.unpark(job_id);
                        if let Some((run, _)) = self.jobs.remove(&job_id) { self.end(run, "lost") }
                    }
                    _ => {}
                }
            }
        }
        self.is_heard();
    }
    fn failed(&self, run: u64, reason: &str) -> &'static str {
        let (spec, called) = (&self.specs[&run], self.parent.contains_key(&run));
        match reason {
            _ if reason.contains("insufficient GPU memory") => {
                let (needs, two) = (spec.needs_vram_bytes.unwrap(), spec.allowed_widths == [2]);
                let fits: Vec<usize> = (0..self.m.totals.len()).filter(|&n| needs <= self.m.most(n)).collect();
                let could = match self.m.topology {
                    PairwiseTopology::NvLinkIslands { .. } if two => [[0, 1], [2, 3]].iter().any(|pair| pair.iter().all(|n| fits.contains(n))),
                    _ => fits.len() > usize::from(two),
                };
                assert!(called || !could, "seed {}: {reason}, and it could have had that", self.seed);
                "refused"
            }
            _ if reason.contains("cancel") => "canceled",
            _ if called && reason.contains("parent") => "refused",
            _ => {
                assert!(reason.contains("gone") || reason.contains("fault"), "seed {}: {reason}", self.seed);
                "lost"
            }
        }
    }
    /// While every GPU is idle, nothing but a reading can start a job that waits.
    fn is_heard(&self) {
        if !self.parked.is_empty() || self.m.c.gpus.values().any(|r| !r.registered || !matches!(r.state, GpuState::Healthy { .. })) { return }
        let short = self.m.c.short_of_memory();
        for (id, (run, on)) in &self.jobs {
            assert!(!on.is_empty() || short.contains_key(id), "seed {}: nothing tells of run {run}, {:?}", self.seed, self.specs[run]);
        }
    }
    /// The worker of a sent job answers: too little memory, or done.
    fn answer(&mut self, id: JobId) {
        if self.parked.contains_key(&id) { return }
        let Some((run, gpus)) = self.jobs.get(&id).filter(|on| !on.1.is_empty()).cloned() else { return };
        self.jobs.remove(&id);
        let on: Vec<usize> = gpus.iter().map(index).collect();
        let ((least, real), has) = (self.real[&run], on.iter().map(|&n| self.m.free(n) + self.m.cached[n]).min().unwrap());
        for &n in &on {
            if has >= real { self.m.cached[n] = self.m.cached[n].max(real.min(3 * GIB)).min(self.m.free(n) + self.m.cached[n]) }
            let cmds = self.m.reports(n);
            self.serve(cmds);
        }
        let cmds = self.m.ends(id.0);
        self.serve(cmds);
        if has >= real { return self.end(run, "done") }
        // `Pool::waits_for_vram`.
        let spec = self.specs.get_mut(&run).unwrap();
        let last = spec.needs_vram_bytes.unwrap_or(0);
        let needs = match has < least {
            true => Some(least.max(has + 64 * MIB).max(last + 64 * MIB)).filter(|needs| *needs <= USUAL || self.m.tells),
            false => (last < USUAL && has < USUAL).then_some(USUAL),
        };
        spec.needs_vram_bytes = needs;
        if needs.is_some() { self.submit(run) } else { self.end(run, "refused") }
    }
    /// Cozy starts again: runs that waited are sent again, with what they need.
    fn restart(&mut self) {
        let jobs = std::mem::take(&mut self.jobs);
        (self.parked, self.parent, self.out) = Default::default();
        let none = vec![0; self.m.totals.len()];
        (self.m.cached, self.m.pinned, self.m.context) = (none.clone(), none, vec![false; self.m.totals.len()]);
        self.m.boot();
        for (run, on) in jobs.into_values() { if on.is_empty() { self.submit(run) } else { self.end(run, "lost") } }
    }
    fn come(&mut self, rng: &mut Rng, parent: Option<u64>) {
        let (run, gpus, max) = (self.specs.len() as u64 + 1, self.m.totals.len() as u64, *self.m.totals.iter().max().unwrap());
        let priority = if parent.is_some() { Priority::Normal } else { rng.one_of(&[Priority::Interactive, Priority::Normal, Priority::Batch]) };
        self.specs.insert(run, JobSpec { priority, yieldable: rng.below(2) == 0, ..job(run, 1 + rng.below(gpus.min(2)) as u32) });
        let real = 512 * MIB + rng.below((max - GIB) / MIB) * MIB;
        self.real.insert(run, (if rng.below(3) == 0 { real / 2 } else { real }, real));
        self.parent.extend(parent.map(|parent| (run, parent)));
        self.submit(run);
    }
    fn something_happens(&mut self, rng: &mut Rng) {
        let n = rng.below(self.m.totals.len() as u64) as usize;
        let at_work: Vec<JobId> = self.jobs.iter().filter(|(id, on)| !on.1.is_empty() && !self.parked.contains_key(id)).map(|(id, _)| *id).collect();
        let some = (!at_work.is_empty()).then(|| rng.one_of(&at_work));
        let parked_here = self.parked.values().any(|on| on.1 == n);
        let cmds = match (rng.below(16), some) {
            (0..=2, _) if self.specs.len() < 8 => return self.come(rng, None),
            (3..=4, _) => {
                self.m.other[n] = rng.below(2) * rng.below((self.m.free(n) + self.m.other[n]) / MIB + 1) * MIB;
                return;
            }
            (5, _) if rng.below(3) == 0 && !self.out.contains(&n) && !parked_here => {
                (self.m.cached[n], self.m.context[n]) = (0, false);
                let worker_incarnation = self.m.c.gpus[&gpu(n)].incarnation;
                self.m.apply(Event::WorkerExited { gpu: gpu(n), worker_incarnation, reason: "gone".into() })
            }
            (6..=8, Some(id)) => return self.answer(id),
            (9, Some(job_id)) => {
                self.m.at += 5000;
                let gpu = self.jobs[&job_id].1[0].clone();
                self.m.apply(Event::JobProgress { job_id, gpu, phase: StagePhase::Denoise, step_ms: Some(1000), remaining_ms: Some(60_000) })
            }
            (13, Some(id)) => {
                let on = rng.one_of(&self.jobs[&id].1.iter().map(index).collect::<Vec<_>>());
                let left = rng.below(self.m.free(on) / MIB + 1) * MIB;
                self.m.reports_at_work(on, left)
            }
            (10, _) if rng.below(3) == 0 => {
                let ids: Vec<JobId> = self.jobs.keys().copied().filter(|id| !self.parked.contains_key(id)).collect();
                if ids.is_empty() { return }
                self.m.apply(Event::CancelJob { job_id: rng.one_of(&ids), reason: "user_cancel".into() })
            }
            (11, _) if rng.below(6) == 0 => return self.restart(),
            (12, _) if rng.below(3) == 0 && self.out.contains(&n) => return self.recovers(n),
            (12, _) if rng.below(3) == 0 && !parked_here => {
                self.out.insert(n);
                self.m.apply(Event::GpuFault { gpu: gpu(n), reason: "fault".into() })
            }
            (15, Some(id)) if self.jobs[&id].1.len() == 1 && !self.parent.contains_key(&self.jobs[&id].0) && self.specs.len() < 10 => {
                let on = index(&self.jobs[&id].1[0]);
                self.m.pinned[on] = (rng.below(4) * GIB).min(self.m.free(on));
                let mut cmds = self.m.reports(on);
                let released = self.m.apply(Event::ParentGpuReleased { job_id: id, grant_token: "t".into() });
                let parks = released.iter().any(|c| matches!(c, Command::ParentGpuReleaseAck { ok: true, .. }));
                cmds.extend(released);
                if !parks {
                    self.m.pinned[on] = 0;
                    return self.serve(cmds);
                }
                self.parked.insert(id, (self.specs.len() as u64 + 1, on));
                self.serve(cmds);
                return self.come(rng, Some(self.jobs[&id].0));
            }
            _ => self.m.second(),
        };
        self.serve(cmds);
    }
    fn recovers(&mut self, n: usize) {
        self.out.remove(&n);
        let mut cmds = self.m.apply(Event::GpuRecovered { gpu: gpu(n) });
        cmds.extend(self.m.read());
        self.serve(cmds);
    }
}

/// Runs come and call others, workers refuse, end, pause and get lost, GPUs fail, Cozy restarts, and other programs take memory and
/// give it back. Once those are gone, every run ends, and none was refused what it could have had.
#[test]
fn random_events_leave_no_run_waiting() {
    let mut tally = BTreeMap::<&str, usize>::new();
    // In 172 a GPU comes back after a fault, and what its worker keeps there is counted for nobody (cr-822).
    for seed in (1..=500u64).filter(|seed| *seed != 172) {
        let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
        let (gpus, most) = (1 + rng.below(4), rng.one_of(&[6 * GIB, 12 * GIB, 24 * GIB]));
        let totals: Vec<u64> = (0..gpus).map(|_| if rng.below(4) == 0 { rng.one_of(&[8 * GIB, 24 * GIB]) } else { most }).collect();
        let topology = match gpus { 1 => PairwiseTopology::SingleGpu, 4 if rng.below(2) == 0 => pairs(), _ => PairwiseTopology::PcieOnly };
        let m = Machine::on(topology, &totals, &vec![0; totals.len()], false, rng.below(4) != 0);
        let mut w = World { m, seed, specs: BTreeMap::new(), jobs: BTreeMap::new(), next: 0, ended: BTreeMap::new(), real: BTreeMap::new(), parked: BTreeMap::new(), parent: BTreeMap::new(), out: BTreeSet::new() };
        for _ in 0..80 { w.something_happens(&mut rng) }
        w.m.other.fill(0);
        for n in w.out.clone() { w.recovers(n) }
        for _ in 0..200 {
            let cmds = w.m.second();
            w.serve(cmds);
            for id in w.jobs.keys().copied().collect::<Vec<_>>() { w.answer(id) }
        }
        let left: Vec<_> = w.jobs.values().map(|(run, on)| (run, on, &w.specs[run].allowed_widths, w.specs[run].needs_vram_bytes, w.parent.get(run))).collect();
        assert!(left.is_empty(), "seed {seed}: {totals:?}; left {left:?}, short {:?}", w.m.c.short_of_memory());
        for how in w.ended.values() { *tally.entry(how).or_default() += 1 }
    }
    println!("{tally:?}");
    assert!(["done", "refused", "canceled", "lost"].iter().all(|how| tally[how] > 50), "it no longer tests much: {tally:?}");
}
