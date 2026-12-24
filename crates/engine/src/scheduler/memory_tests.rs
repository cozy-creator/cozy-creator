//! cr-506: a run that waits is started, refused with the reason, or waits for something the scheduler hears about.
use std::collections::{BTreeMap, BTreeSet};

use executor_api::GpuResidency;

use super::core::Core;
use super::types::*;
use super::{JobId, PhysicalGpuId, StagePhase};

const GIB: u64 = 1 << 30;
const MIB: u64 = 1 << 20;
/// What a card never has free: the driver's reserve, and its idle worker.
const TAKEN: u64 = 900 * MIB;

fn gpu(n: usize) -> PhysicalGpuId { PhysicalGpuId::new(format!("GPU-{n}")) }
fn job(id: u64, width: u32) -> JobSpec {
    JobSpec { id: JobId(id), model_key: format!("m{id}"), allowed_widths: vec![width], is_gang_capable: width > 1, explicit_width: true, per_rank_vram_bytes: 4 * GIB, least_vram_bytes: Some(512 * MIB), ..JobSpec::default() }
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
fn ends(c: &mut Core, at: u64, id: u64) -> Vec<Command> { c.apply(Tick(at), Event::JobFinished { job_id: JobId(id), ok: true, detail: String::new() }) }

/// GPUs of `total` bytes of which other programs hold `other`, and their workers keep `cached` for the next run.
struct Machine { c: Core, at: u64, total: u64, other: Vec<u64>, cached: Vec<u64> }
impl Machine {
    fn new(total: u64, other: &[u64]) -> Self {
        let mut c = Core::new();
        let gpus = (0..other.len()).map(|n| GpuDeviceInfo { gpu: gpu(n), ordinal: n as u32, total_vram_bytes: total }).collect();
        let topology = if other.len() == 1 { PairwiseTopology::SingleGpu } else { PairwiseTopology::PcieOnly };
        c.apply(Tick(0), Event::BootTopology { gpus, topology, host_budget_limit_bytes: 1024 * GIB });
        for n in 0..other.len() {
            c.apply(Tick(1), Event::WorkerRegistered { gpu: gpu(n), worker_incarnation: 1, step_yield: true, nccl_version: 1 });
        }
        let mut machine = Self { c, at: 10, total, other: other.to_vec(), cached: vec![0; other.len()] };
        machine.read();
        machine
    }
    fn free(&self, n: usize) -> u64 { self.total.saturating_sub(self.other[n] + self.cached[n] + TAKEN) }
    fn apply(&mut self, event: Event) -> Vec<Command> {
        self.at += 1;
        self.c.apply(Tick(self.at), event)
    }
    /// What the reactor does with the monitor's readings.
    fn read(&mut self) -> Vec<Command> {
        let mut cmds = vec![];
        for n in 0..self.other.len() {
            let (free, others, r) = (self.free(n), Some(self.other[n]), &self.c.gpus[&gpu(n)]);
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
    fn reports(&mut self, n: usize) -> Vec<Command> {
        let worker_incarnation = self.c.gpus[&gpu(n)].incarnation;
        let residency = GpuResidency { gpu: gpu(n), worker_incarnation, nvml_free_bytes: self.free(n), varena_reclaimable_bytes: self.cached[n], quiescent: true, ..Default::default() };
        self.apply(Event::ResidencyReport { gpu: gpu(n), worker_incarnation, residency })
    }
}

#[test]
fn a_job_on_two_gpus_starts_once_the_one_short_of_memory_has_it() {
    for (needs, held) in [(None, 22 * GIB + 900 * MIB), (Some(6 * GIB), 20 * GIB)] {
        let mut m = Machine::new(24 * GIB, &[0, held]);
        assert!(!sent(&m.apply(Event::SubmitJob(JobSpec { needs_vram_bytes: needs, ..job(1, 2) })), 1));
        assert_eq!(m.c.short_of_memory()[&JobId(1)].0, gpu(1), "it doesn't say what it waits for");
        m.other[1] = 0;
        assert!(sent(&m.second(), 1), "needs {needs:?}: it never starts");
    }
}

#[test]
fn a_job_on_two_gpus_behind_a_busy_one_starts_once_that_ends() {
    let mut m = Machine::new(24 * GIB, &[23 * GIB, 0]);
    assert!(sent(&m.apply(Event::SubmitJob(job(1, 1))), 1));
    m.other[0] = 20 * GIB;
    m.read();
    assert!(!sent(&m.apply(Event::SubmitJob(job(2, 2))), 2));
    m.apply(Event::JobProgress { job_id: JobId(1), gpu: gpu(1), phase: StagePhase::Denoise, step_ms: Some(10), remaining_ms: Some(1000) });
    assert_eq!(m.c.gpu_state(&gpu(0)), Some(&GpuState::DrainingForGang { target_job: JobId(2) }));
    let at = m.at + 1;
    assert!(sent(&ends(&mut m.c, at, 1), 2), "3 GiB is all there is, and waiting brings no more");
}

/// What a card can have free is what the driver tells, not its size.
#[test]
fn a_job_that_needs_more_than_a_card_can_have_free_is_refused() {
    let most = 12 * GIB - TAKEN;
    for (needs, fits) in [(most, true), (most + MIB, false)] {
        let mut m = Machine::new(12 * GIB, &[3 * GIB]);
        let cmds = m.apply(Event::SubmitJob(JobSpec { needs_vram_bytes: Some(needs), ..job(1, 1) }));
        assert!(!sent(&cmds, 1));
        assert_eq!(why(&cmds, 1).is_none(), fits, "{cmds:?}");
        m.other[0] = 0;
        assert_eq!(sent(&m.second(), 1), fits);
        assert_eq!(m.c.queued_len(), 0);
    }
    // Remembered from before the machine got a lower limit.
    let mut m = Machine::new(6 * GIB, &[0]);
    let cmds = m.apply(Event::SubmitJob(JobSpec { needs_vram_bytes: Some(7 * GIB), ..job(1, 1) }));
    assert!(why(&cmds, 1).is_some_and(|why| why.contains("insufficient GPU memory: it needs 7.00 GiB")), "{cmds:?}");
    // Right after its worker reported, nobody knows yet what other programs hold.
    let mut m = Machine::new(12 * GIB, &[0, 3 * GIB]);
    m.reports(0);
    m.reports(1);
    let two = JobSpec { needs_vram_bytes: Some(most + MIB), ..job(1, 2) };
    assert!(why(&m.apply(Event::SubmitJob(two)), 1).is_none(), "refused before the driver told");
    assert!(why(&m.second(), 1).is_some());
}

/// A render that can pause, and an interactive job that comes meanwhile.
#[test]
fn a_render_is_paused_only_for_a_job_that_has_the_memory_then() {
    for (needs, pauses) in [(Some(7 * GIB), 0), (None, 1)] {
        let mut m = Machine::new(12 * GIB, &[6 * GIB]);
        assert!(sent(&m.apply(Event::SubmitJob(JobSpec { total_steps: Some(200), priority: JobPriority::Normal, yieldable: true, ..job(1, 1) })), 1));
        m.apply(Event::SubmitJob(JobSpec { priority: JobPriority::Interactive, yieldable: false, needs_vram_bytes: needs, ..job(2, 1) }));
        let mut paused = 0;
        for step in 1..200 {
            m.at += 1000;
            let steps = Event::JobProgress { job_id: JobId(1), gpu: gpu(0), phase: StagePhase::Denoise, step_ms: Some(1000), remaining_ms: Some((200 - step) * 1000) };
            if !m.apply(steps).iter().any(|c| matches!(c, Command::YieldWorkerJob { .. })) { continue }
            paused += 1;
            let cmds = m.apply(Event::JobPaused { job_id: JobId(1), checkpoint_path: Some("/x".into()), next_step: step as u32, total_steps: 200 });
            assert!(sent(&cmds, 2), "paused for a job that didn't start");
            let at = m.at + 1;
            assert!(sent(&ends(&mut m.c, at, 2), 1), "the render didn't go on");
        }
        assert_eq!(paused, pauses);
        let at = m.at + 1;
        ends(&mut m.c, at, 1);
        m.other[0] = 0;
        assert_eq!(sent(&m.second(), 2), needs.is_some(), "it starts once the render is over and the memory back");
    }
}

/// A chat refused beside another of its model isn't sent there again and again.
#[test]
fn a_chat_that_needs_more_than_is_left_beside_another_waits() {
    let mut m = Machine::new(24 * GIB, &[0]);
    m.apply(Event::WorkerLlmConcurrency { gpu: gpu(0), worker_incarnation: 1, enabled: true });
    let chat = |id, needs| JobSpec { concurrency: api::ConcurrencyMode::Multiplexed, model_key: "chat".into(), yieldable: false, needs_vram_bytes: needs, ..job(id, 1) };
    assert!(sent(&m.apply(Event::SubmitJob(chat(1, None))), 1));
    assert!(sent(&m.apply(Event::SubmitJob(chat(2, Some(GIB)))), 2));
    let at = m.at + 1;
    ends(&mut m.c, at, 2);
    m.cached[0] = 10 * GIB;
    m.other[0] = 11 * GIB;
    m.reports(0);
    assert!(!sent(&m.apply(Event::SubmitJob(chat(3, Some(20 * GIB)))), 3));
}

struct Rng(u64);
impl Rng {
    fn below(&mut self, end: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % end
    }
}

/// Runs on a [`Machine`]: what each really needs, and the job it is now with the GPUs that has.
struct World { m: Machine, specs: BTreeMap<u64, JobSpec>, real: BTreeMap<u64, u64>, jobs: BTreeMap<JobId, (u64, Vec<PhysicalGpuId>)>, next: u64, done: BTreeSet<u64>, refused: BTreeSet<u64> }
impl World {
    fn most(&self) -> u64 { self.m.total - TAKEN }
    fn submit(&mut self, run: u64) {
        self.next += 1;
        self.jobs.insert(JobId(self.next), (run, vec![]));
        let mut cmds = self.m.read();
        cmds.extend(self.m.apply(Event::SubmitJob(JobSpec { id: JobId(self.next), ..self.specs[&run].clone() })));
        self.serve(cmds);
    }
    fn serve(&mut self, mut cmds: Vec<Command>) {
        while !cmds.is_empty() {
            for cmd in std::mem::take(&mut cmds) {
                cmds.extend(match cmd {
                    Command::SpawnWorker { gpu, next_incarnation } => self.m.apply(Event::WorkerRegistered { gpu, worker_incarnation: next_incarnation, step_yield: true, nccl_version: 1 }),
                    Command::MintNcclUniqueId { worker_incarnation, comm_id, comm_generation, gang_gpus, .. } => self.m.apply(Event::NcclUniqueIdMinted { comm_id, comm_generation, gang_gpus, unique_id_b64: "U".into(), worker_incarnation }),
                    Command::InitNcclComm { gpu, worker_incarnation, comm_id, comm_generation, gang_gpus, .. } => self.m.apply(Event::NcclCommReady { comm_id, comm_generation, gang_gpus, gpu, worker_incarnation, comm_vram_bytes: 0 }),
                    Command::AbortNcclComm { gpu, worker_incarnation, comm_id, comm_generation, gang_gpus, .. } => self.m.apply(Event::NcclCommAborted { comm_id, comm_generation, gang_gpus, gpu, worker_incarnation }),
                    Command::DispatchGangRank { job_id, rank: 0, gang_gpus, .. } => {
                        self.jobs.get_mut(&job_id).expect("a job nobody sent").1 = gang_gpus;
                        vec![]
                    }
                    Command::YieldWorkerJob { job_id, .. } => match self.jobs.get_mut(&job_id).map(|on| std::mem::take(&mut on.1)) {
                        Some(gpus) if !gpus.is_empty() => {
                            let mut out: Vec<Command> = gpus.iter().flat_map(|on| self.m.reports(on.as_str()[4..].parse().unwrap())).collect();
                            out.extend(self.m.apply(Event::JobPaused { job_id, checkpoint_path: Some("/x".into()), next_step: 1, total_steps: 100 }));
                            out
                        }
                        _ => vec![],
                    },
                    Command::FailJob { job_id, reason } => {
                        if let Some((run, _)) = self.jobs.remove(&job_id) {
                            assert!(reason.contains("insufficient GPU memory"), "{reason}");
                            assert!(self.specs[&run].needs_vram_bytes.unwrap() > self.most(), "refused, and it fits");
                            self.refused.insert(run);
                        }
                        vec![]
                    }
                    _ => vec![],
                });
            }
        }
    }
    /// The worker of a sent job answers: too little memory, or done.
    fn answer(&mut self, job: JobId) {
        let Some((run, gpus)) = self.jobs.get(&job).filter(|on| !on.1.is_empty()).cloned() else { return };
        self.jobs.remove(&job);
        let on: Vec<usize> = gpus.iter().map(|gpu| gpu.as_str()[4..].parse().unwrap()).collect();
        let (real, has) = (self.real[&run], on.iter().map(|&n| self.m.free(n) + self.m.cached[n]).min().unwrap());
        for &n in &on {
            if has >= real { self.m.cached[n] = self.m.cached[n].max(real.min(3 * GIB)).min(self.m.total.saturating_sub(self.m.other[n] + TAKEN)) }
            let cmds = self.m.reports(n);
            self.serve(cmds);
        }
        let cmds = self.m.apply(Event::JobFinished { job_id: job, ok: true, detail: String::new() });
        self.serve(cmds);
        if has >= real {
            assert!(self.done.insert(run), "done twice");
            return;
        }
        let spec = self.specs.get_mut(&run).unwrap();
        spec.needs_vram_bytes = Some(real.max(has + 64 * MIB).max(spec.needs_vram_bytes.unwrap_or(0) + 64 * MIB));
        self.submit(run);
    }
}

/// Runs come, workers refuse, end and pause, and other programs take memory and give it back. Once those are gone, every run ends.
#[test]
fn random_events_leave_no_run_waiting() {
    let (mut done, mut refused) = (0, 0);
    for seed in 1..=500u64 {
        let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
        let (gpus, total) = (1 + rng.below(3) as usize, [6 * GIB, 12 * GIB, 24 * GIB][rng.below(3) as usize]);
        let mut w = World { m: Machine::new(total, &vec![0; gpus]), specs: BTreeMap::new(), real: BTreeMap::new(), jobs: BTreeMap::new(), next: 0, done: BTreeSet::new(), refused: BTreeSet::new() };
        for _ in 0..60 {
            let n = rng.below(gpus as u64) as usize;
            let jobs: Vec<JobId> = w.jobs.iter().filter(|(_, on)| !on.1.is_empty()).map(|(id, _)| *id).collect();
            let some = (!jobs.is_empty()).then(|| jobs[rng.below(jobs.len().max(1) as u64) as usize]);
            match rng.below(11) {
                0..=2 if w.specs.len() < 8 => {
                    let run = w.specs.len() as u64 + 1;
                    let priority = [JobPriority::Interactive, JobPriority::Normal, JobPriority::Background][rng.below(3) as usize];
                    w.specs.insert(run, JobSpec { priority, yieldable: rng.below(2) == 0, ..job(run, 1 + rng.below(gpus.min(2) as u64) as u32) });
                    w.real.insert(run, 512 * MIB + rng.below((total - GIB) / MIB) * MIB);
                    w.submit(run);
                }
                3..=4 => w.m.other[n] = rng.below(2) * rng.below((w.most() - w.m.cached[n]) / MIB + 1) * MIB,
                5 if rng.below(4) == 0 && !matches!(w.m.c.gpus[&gpu(n)].state, GpuState::Busy { .. }) => {
                    w.m.cached[n] = 0;
                    let worker_incarnation = w.m.c.gpus[&gpu(n)].incarnation;
                    let cmds = w.m.apply(Event::WorkerExited { gpu: gpu(n), worker_incarnation, reason: "gone".into() });
                    w.serve(cmds);
                }
                6..=7 => if let Some(job) = some { w.answer(job) },
                8 => if let Some(job_id) = some {
                    w.m.at += 5000;
                    let gpu = w.jobs[&job_id].1[0].clone();
                    let cmds = w.m.apply(Event::JobProgress { job_id, gpu, phase: StagePhase::Denoise, step_ms: Some(1000), remaining_ms: Some(60_000) });
                    w.serve(cmds);
                },
                _ => {
                    let cmds = w.m.second();
                    w.serve(cmds);
                }
            }
        }
        w.m.other.fill(0);
        for _ in 0..100 {
            let cmds = w.m.second();
            w.serve(cmds);
            for job in w.jobs.keys().copied().collect::<Vec<_>>() { w.answer(job) }
        }
        let left: Vec<_> = w.jobs.values().map(|(run, _)| (run, &w.specs[run].allowed_widths, w.specs[run].needs_vram_bytes)).collect();
        assert!(left.is_empty(), "seed {seed}: {gpus} GPUs of {} GiB; left {left:?}, short {:?}", total / GIB, w.m.c.short_of_memory());
        for run in &w.refused { assert!(w.real[run] + 64 * MIB * 60 > w.most(), "seed {seed}") }
        done += w.done.len();
        refused += w.refused.len();
    }
    assert!(done > 1000 && refused > 20, "{done} done, {refused} refused: it no longer tests much");
}
