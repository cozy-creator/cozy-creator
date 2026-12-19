//! Comprehensive deterministic unit & replay simulation tests for `Engine::NodeScheduler`
//! (`cl-1443`, `cl-1444`, `cl-1445`, Owner decision D2 2026-12-18).

use std::collections::{BTreeMap, BTreeSet, HashSet};

use api::machine::RequestPriority;

use super::allocation::{QueuedRun, Queue};
use super::core::Core;
use super::event_log::{SchedulerEventLog, replay_from_path};
use super::shell::NodeScheduler;
use super::types::*;
use crate::journal::{Execution, Invocation, State};

const GIB: u64 = 1 << 30;

fn gpu(n: u32) -> PhysicalGpuId {
    PhysicalGpuId(format!("GPU-{n:04}"))
}

/// Small deterministic LCG PRNG so randomized adversarial interleavings are 100% reproducible.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0
    }

    fn usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound.max(1)
    }

    fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.usize(i + 1);
            slice.swap(i, j);
        }
    }
}

fn boot_n_gpus(core: &mut Core, n: u32, vram_gib: u64) {
    for i in 0..n {
        let cmds = core.apply(
            Tick(10 + i as u64),
            Event::WorkerRegistered {
                gpu: gpu(i),
                local_ordinal: i,
                worker_incarnation: 1,
                vram_capacity_bytes: vram_gib * GIB,
            },
        );
        assert!(cmds.is_empty());
    }
    for i in 0..n {
        for j in (i + 1)..n {
            core.apply(
                Tick(20),
                Event::TopologyLink {
                    gpu_a: gpu(i),
                    gpu_b: gpu(j),
                    link: LinkClass::NvSwitch,
                },
            );
        }
    }
}

/// Helper: complete a serialized `MintNcclUniqueId` -> `InitNcclComm` -> `NcclCommReady` handshake.
fn drive_comm_init_from_cmds(core: &mut Core, tick: &mut u64, cmds: &[Command]) -> Vec<Command> {
    let mut emitted = Vec::new();
    for cmd in cmds {
        if let Command::MintNcclUniqueId {
            gang_gpus,
            comm_generation,
            rank0_gpu,
            worker_incarnation,
        } = cmd
        {
            *tick += 5;
            let init_cmds = core.apply(
                Tick(*tick),
                Event::NcclUniqueIdMinted {
                    gang_gpus: gang_gpus.clone(),
                    comm_generation: *comm_generation,
                    rank0_gpu: rank0_gpu.clone(),
                    worker_incarnation: *worker_incarnation,
                    unique_id_b64: format!("uid-gen-{comm_generation}"),
                },
            );
            assert_eq!(
                init_cmds
                    .iter()
                    .filter(|c| matches!(c, Command::InitNcclComm { .. }))
                    .count(),
                gang_gpus.len(),
                "scheduler must distribute InitNcclComm to every gang rank"
            );
            for ic in &init_cmds {
                if let Command::InitNcclComm {
                    gang_gpus: g,
                    comm_generation: gen,
                    target_gpu,
                    worker_incarnation: inc,
                    ..
                } = ic
                {
                    *tick += 5;
                    emitted.extend(core.apply(
                        Tick(*tick),
                        Event::NcclCommReady {
                            gang_gpus: g.clone(),
                            comm_generation: *gen,
                            gpu: target_gpu.clone(),
                            worker_incarnation: *inc,
                            comm_vram_bytes: 512 << 20, // 512 MiB per comm
                        },
                    ));
                }
            }
        }
    }
    emitted
}

fn find_dispatch(cmds: &[Command], job_id: JobId) -> Option<&Command> {
    cmds.iter()
        .find(|c| matches!(c, Command::DispatchJob { job_id: j, .. } if *j == job_id))
}

// =========================================================================
// 1. Fairness Invariant (`cl-1445`): NEVER 5 overtakes when max == 4!
// =========================================================================

#[test]
fn fairness_rechecked_after_every_committed_start_never_five_overtakes() {
    let mut cfg = CoreConfig::default();
    cfg.max_interactive_consecutive = 4;
    let mut core = Core::new(cfg);
    boot_n_gpus(&mut core, 2, 80);

    // Pre-seed 3 prior interactive overtakes while background was waiting.
    core.interactive_consecutive = 3;

    // Submit 1 waiting background job FIRST, then 2 interactive jobs while GPUs are idle.
    // To queue all 3 together before freeing slots, first occupy both GPUs with running jobs.
    let mut b1 = JobSpec::new(JobId(1), ScopeId(1), Priority::Normal, "ltx25", 1);
    b1.enqueued_at = Tick(100);
    let mut b2 = JobSpec::new(JobId(2), ScopeId(1), Priority::Normal, "ltx25", 1);
    b2.enqueued_at = Tick(101);
    core.apply(Tick(100), Event::SubmitJob(b1));
    core.apply(Tick(101), Event::SubmitJob(b2));
    assert_eq!(core.active_jobs.len(), 2);

    // Re-seed 3 prior interactive overtakes right before the 2 free slots open up.
    core.interactive_consecutive = 3;

    // Enqueue 1 background job + 2 interactive jobs (non-tier1 so they wait for free GPUs).
    let mut bg = JobSpec::new(JobId(10), ScopeId(2), Priority::Normal, "wan22", 1);
    bg.enqueued_at = Tick(200);
    let mut i1 = JobSpec::new(JobId(11), ScopeId(3), Priority::Interactive, "qwen4", 1);
    i1.tier1_eligible = false;
    i1.enqueued_at = Tick(201);
    let mut i2 = JobSpec::new(JobId(12), ScopeId(4), Priority::Interactive, "qwen4", 1);
    i2.tier1_eligible = false;
    i2.enqueued_at = Tick(202);

    core.apply(Tick(200), Event::SubmitJob(bg));
    core.apply(Tick(201), Event::SubmitJob(i1));
    core.apply(Tick(202), Event::SubmitJob(i2));
    assert_eq!(core.queue.len(), 3);

    // Free slot 1 (GPU-1) -> 4th interactive start (i1) commits, interactive_consecutive hits 4!
    let a1 = core.active_jobs[&JobId(1)].attempt_id;
    let g1 = core.active_jobs[&JobId(1)].gpus[0].clone();
    let cmds1 = core.apply(
        Tick(300),
        Event::JobFinished {
            job_id: JobId(1),
            attempt_id: a1,
            gpu: g1,
            worker_incarnation: 1,
            ok: true,
            detail: "done".into(),
        },
    );
    assert!(
        find_dispatch(&cmds1, JobId(11)).is_some(),
        "4th interactive overtake must commit on slot 1"
    );
    assert_eq!(core.interactive_consecutive, 4);

    // Free slot 2 (GPU-0) -> fairness floor MUST pick background Job(10), NOT 5th interactive Job(12)!
    let a2 = core.active_jobs[&JobId(2)].attempt_id;
    let g2 = core.active_jobs[&JobId(2)].gpus[0].clone();
    let cmds2 = core.apply(
        Tick(305),
        Event::JobFinished {
            job_id: JobId(2),
            attempt_id: a2,
            gpu: g2,
            worker_incarnation: 1,
            ok: true,
            detail: "done".into(),
        },
    );
    assert!(
        find_dispatch(&cmds2, JobId(10)).is_some(),
        "slot 2 MUST go strictly to background job after 4th overtake (never 5 overtakes!)"
    );
    assert!(
        find_dispatch(&cmds2, JobId(12)).is_none(),
        "5th interactive overtake MUST be blocked until background runs"
    );
    assert_eq!(core.interactive_consecutive, 0);
}

#[test]
fn fairness_two_free_slots_same_tick_never_grants_fifth_overtake() {
    // Also prove simultaneous 2-free-slot scheduling in BOTH Core AND Queue::order_multi_gpu_scoped!
    let mut cfg = CoreConfig::default();
    cfg.max_interactive_consecutive = 4;
    let mut core = Core::new(cfg);
    boot_n_gpus(&mut core, 2, 80);

    // Directly insert 1 background + 2 interactive jobs into queue with 2 idle GPUs and 3 prior overtakes.
    core.interactive_consecutive = 3;
    let mut bg = JobSpec::new(JobId(20), ScopeId(1), Priority::Normal, "wan22", 1);
    bg.enqueued_at = Tick(100);
    let mut i1 = JobSpec::new(JobId(21), ScopeId(2), Priority::Interactive, "qwen4", 1);
    i1.enqueued_at = Tick(101);
    let mut i2 = JobSpec::new(JobId(22), ScopeId(3), Priority::Interactive, "qwen4", 1);
    i2.enqueued_at = Tick(102);
    // Disable Tier 1 co-residency so strictly 2 physical GPU slots exist for the 3 queued jobs.
    i2.tier1_eligible = false;
    core.queue.extend([bg, i1, i2]);

    let cmds = core.apply(Tick(150), Event::Tick);
    let dispatched: Vec<JobId> = cmds
        .iter()
        .filter_map(|c| match c {
            Command::DispatchJob { job_id, .. } => Some(*job_id),
            _ => None,
        })
        .collect();
    assert_eq!(
        dispatched,
        vec![JobId(21), JobId(20)],
        "simultaneous 2-slot pass must commit 4th interactive (21) then background (20), NEVER 5th interactive (22)!"
    );

    // Now test the exact same invariant on `scheduler::allocation::Queue::order_multi_gpu_scoped`!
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

    // Now 2 free GPUs open up with [bg-wait, inter-4, inter-5] queued!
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
        "allocation::Queue must recheck fairness after every committed slot (never 5 overtakes!)"
    );
}

// =========================================================================
// 2. Per-run `PlanFailed` isolation (`cl-1443`)
// =========================================================================

#[test]
fn plan_failed_isolated_to_single_scope_healthy_runs_dispatch_unimpeded() {
    let mut core = Core::new(CoreConfig::default());
    boot_n_gpus(&mut core, 2, 80);

    // Queue a broken job in Scope 1 plus two healthy jobs in Scopes 2 & 3 on the same batch.
    core.queue
        .push(JobSpec::new(JobId(1), ScopeId(1), Priority::Normal, "broken", 1));
    core.queue
        .push(JobSpec::new(JobId(2), ScopeId(2), Priority::Normal, "ltx25", 1));
    core.queue
        .push(JobSpec::new(JobId(3), ScopeId(3), Priority::Normal, "flux2", 1));

    let cmds = core.apply(
        Tick(100),
        Event::PlanFailed {
            job_id: JobId(1),
            scope_id: ScopeId(1),
            code: "missing_checkpoint".into(),
            reason: "project 1 artifact missing".into(),
        },
    );

    assert!(cmds.iter().any(|c| matches!(
        c,
        Command::FailJob { job_id: JobId(1), scope_id: ScopeId(1), .. }
    )));
    assert!(
        find_dispatch(&cmds, JobId(2)).is_some(),
        "healthy Scope 2 job must dispatch unimpeded"
    );
    assert!(
        find_dispatch(&cmds, JobId(3)).is_some(),
        "healthy Scope 3 job must dispatch unimpeded"
    );
    assert!(core.queue.is_empty());
    assert_eq!(core.active_jobs.len(), 2);
}

// =========================================================================
// 3. On-First-Use Arbitrary Rank Sets, Serialized Comm Init, Host Credits &
//    Rank-Death Recovery (`cl-1444`, Owner decision D2)
// =========================================================================

#[test]
fn arbitrary_rank_sets_1_2_and_7_of_8_and_serialized_comm_init() {
    let mut core = Core::new(CoreConfig::default());
    boot_n_gpus(&mut core, 4, 80);
    let mut tick = 100;

    // Occupy GPU-0 and GPU-3 with single-GPU jobs so ONLY `[GPU-1, GPU-2]` remain free!
    // Force exact GPUs by making GPU-0 & GPU-3 warm on their respective models.
    core.apply(
        Tick(50),
        Event::ResidencyUpdated {
            gpu: gpu(0),
            worker_incarnation: 1,
            nvml_free_bytes: 80 * GIB,
            varena_reclaimable_bytes: 0,
            varena_pinned_bytes: 0,
            nccl_comm_bytes: 0,
            host_ram_used_bytes: 0,
            vram_models: BTreeSet::from(["solo-a".into()]),
            ram_models: BTreeSet::new(),
        },
    );
    core.apply(
        Tick(51),
        Event::ResidencyUpdated {
            gpu: gpu(3),
            worker_incarnation: 1,
            nvml_free_bytes: 80 * GIB,
            varena_reclaimable_bytes: 0,
            varena_pinned_bytes: 0,
            nccl_comm_bytes: 0,
            host_ram_used_bytes: 0,
            vram_models: BTreeSet::from(["solo-b".into()]),
            ram_models: BTreeSet::new(),
        },
    );
    let c1 = core.apply(
        Tick(60),
        Event::SubmitJob(JobSpec::new(JobId(1), ScopeId(1), Priority::Normal, "solo-a", 1)),
    );
    let c2 = core.apply(
        Tick(61),
        Event::SubmitJob(JobSpec::new(JobId(2), ScopeId(1), Priority::Normal, "solo-b", 1)),
    );
    assert!(matches!(
        find_dispatch(&c1, JobId(1)),
        Some(Command::DispatchJob { gpus, .. }) if *gpus == vec![gpu(0)]
    ));
    assert!(matches!(
        find_dispatch(&c2, JobId(2)),
        Some(Command::DispatchJob { gpus, .. }) if *gpus == vec![gpu(3)]
    ));

    // Now submit a 2-GPU gang! Must dynamically pick arbitrary free set `[GPU-1, GPU-2]`
    // and ask rank-0 worker (`GPU-1`) to mint `ncclUniqueId` (zero-CUDA scheduler!).
    let c3 = core.apply(
        Tick(100),
        Event::SubmitJob(JobSpec::new(JobId(3), ScopeId(2), Priority::Normal, "ltx25", 2)),
    );
    let expected_key = CommKey::new(vec![gpu(1), gpu(2)]);
    assert!(c3.iter().any(|c| matches!(
        c,
        Command::MintNcclUniqueId { gang_gpus, rank0_gpu, comm_generation: 1, .. }
            if *gang_gpus == expected_key && *rank0_gpu == gpu(1)
    )));
    let dispatch_cmds = drive_comm_init_from_cmds(&mut core, &mut tick, &c3);
    assert!(matches!(
        find_dispatch(&dispatch_cmds, JobId(3)),
        Some(Command::DispatchJob { gpus, comm_generation: 1, .. }) if *gpus == vec![gpu(1), gpu(2)]
    ));

    // Now test 7-rank arbitrary placement on an 8-GPU node AND serialized overlapping comm inits!
    let mut core8 = Core::new(CoreConfig::default());
    boot_n_gpus(&mut core8, 8, 80);
    let mut t8 = 100;

    // Submit TWO 2-GPU gangs simultaneously: comm init MUST serialize strictly ONE AT A TIME!
    let mut g_a = JobSpec::new(JobId(100), ScopeId(1), Priority::Normal, "model-a", 2);
    g_a.enqueued_at = Tick(100);
    let mut g_b = JobSpec::new(JobId(101), ScopeId(2), Priority::Normal, "model-b", 2);
    g_b.enqueued_at = Tick(101);
    core8.queue.push(g_a);
    core8.queue.push(g_b);
    let init_batch = core8.apply(Tick(102), Event::Tick);

    let mint_count = init_batch
        .iter()
        .filter(|c| matches!(c, Command::MintNcclUniqueId { .. }))
        .count();
    assert_eq!(
        mint_count, 1,
        "communicator initialization MUST be serialized strictly one gang at a time!"
    );
    assert!(core8.active_comm_init.is_some());
    assert_eq!(core8.pending_comm_inits.len(), 1);

    // Completing gang A's comm init must automatically kick off gang B's `MintNcclUniqueId`!
    let after_a = drive_comm_init_from_cmds(&mut core8, &mut t8, &init_batch);
    assert!(find_dispatch(&after_a, JobId(100)).is_some());
    assert_eq!(
        after_a
            .iter()
            .filter(|c| matches!(c, Command::MintNcclUniqueId { .. }))
            .count(),
        1,
        "gang B comm init must start only AFTER gang A finishes"
    );
    let after_b = drive_comm_init_from_cmds(&mut core8, &mut t8, &after_a);
    assert!(find_dispatch(&after_b, JobId(101)).is_some());

    // Finish both 2-GPU jobs, then mark GPU-7 Out and verify 7-GPU arbitrary gang succeeds!
    for jid in [JobId(100), JobId(101)] {
        let j = core8.active_jobs[&jid].clone();
        for g in j.gpus {
            t8 += 5;
            core8.apply(
                Tick(t8),
                Event::JobFinished {
                    job_id: jid,
                    attempt_id: j.attempt_id,
                    gpu: g,
                    worker_incarnation: 1,
                    ok: true,
                    detail: "ok".into(),
                },
            );
        }
    }
    core8.config.auto_respawn_workers = false;
    core8.apply(
        Tick(t8 + 10),
        Event::WorkerExited {
            gpu: gpu(7),
            worker_incarnation: 1,
            evidence: FaultEvidence::WorkerEof {
                pid: Some(777),
                detail: "test gpu7 offline".into(),
            },
        },
    );
    let c7 = core8.apply(
        Tick(t8 + 20),
        Event::SubmitJob(JobSpec::new(JobId(102), ScopeId(3), Priority::Normal, "big7", 7)),
    );
    let d7 = drive_comm_init_from_cmds(&mut core8, &mut t8, &c7);
    assert!(matches!(
        find_dispatch(&d7, JobId(102)),
        Some(Command::DispatchJob { gpus, .. }) if gpus.len() == 7 && !gpus.contains(&gpu(7))
    ));
}

#[test]
fn shared_host_ram_budget_exceeds_static_per_worker_split_and_caps_total() {
    // 4 GPUs sharing 64 GiB node budget: a single 2-GPU job can get 48 GiB (> (50% RAM)/4 = 8 GiB!),
    // while a concurrent second job asking for 24 GiB waits until the 48 GiB job finishes.
    let mut cfg = CoreConfig::default();
    cfg.node_host_ram_budget_bytes = 64 * GIB;
    let mut core = Core::new(cfg);
    boot_n_gpus(&mut core, 4, 80);

    let mut big = JobSpec::new(JobId(1), ScopeId(1), Priority::Normal, "ltx25", 1);
    big.host_ram_need_bytes = 48 * GIB;
    let mut second = JobSpec::new(JobId(2), ScopeId(2), Priority::Normal, "flux2", 1);
    second.host_ram_need_bytes = 24 * GIB;

    let c1 = core.apply(Tick(100), Event::SubmitJob(big));
    assert!(matches!(
        find_dispatch(&c1, JobId(1)),
        Some(Command::DispatchJob { host_ram_credit_bytes, .. }) if *host_ram_credit_bytes == 48 * GIB
    ));
    assert_eq!(core.host_budget.available_bytes(), 16 * GIB);

    // 24 GiB > 16 GiB remaining -> must queue cleanly even though 3 GPUs are idle!
    let c2 = core.apply(Tick(105), Event::SubmitJob(second));
    assert!(find_dispatch(&c2, JobId(2)).is_none());
    assert_eq!(core.queue.len(), 1);

    // Once Job(1) finishes, 48 GiB credit returns to the shared pool and Job(2) dispatches immediately!
    let j1 = core.active_jobs[&JobId(1)].clone();
    let c3 = core.apply(
        Tick(200),
        Event::JobFinished {
            job_id: JobId(1),
            attempt_id: j1.attempt_id,
            gpu: j1.gpus[0].clone(),
            worker_incarnation: 1,
            ok: true,
            detail: "ok".into(),
        },
    );
    assert!(matches!(
        find_dispatch(&c3, JobId(2)),
        Some(Command::DispatchJob { host_ram_credit_bytes, .. }) if *host_ram_credit_bytes == 24 * GIB
    ));
}

#[test]
fn nonzero_rank_death_aborts_affected_group_preserves_disjoint_and_recovers_with_new_generation() {
    let mut core = Core::new(CoreConfig::default());
    boot_n_gpus(&mut core, 4, 80);
    let mut tick = 100;

    // Launch gang A on [GPU-0, GPU-1] and disjoint gang B on [GPU-2, GPU-3].
    let c_a = core.apply(
        Tick(100),
        Event::SubmitJob(JobSpec::new(JobId(1), ScopeId(1), Priority::Normal, "vid-a", 2)),
    );
    let d_a = drive_comm_init_from_cmds(&mut core, &mut tick, &c_a);
    assert!(find_dispatch(&d_a, JobId(1)).is_some());

    let c_b = core.apply(
        Tick(150),
        Event::SubmitJob(JobSpec::new(JobId(2), ScopeId(2), Priority::Normal, "vid-b", 2)),
    );
    let d_b = drive_comm_init_from_cmds(&mut core, &mut tick, &c_b);
    assert!(find_dispatch(&d_b, JobId(2)).is_some());

    let job_a = core.active_jobs[&JobId(1)].clone();
    let job_b = core.active_jobs[&JobId(2)].clone();
    assert_ne!(job_a.comm_generation, job_b.comm_generation);
    let dead_gpu = job_a.gpus[1].clone(); // nonzero rank of gang A!
    let survivor_a = job_a.gpus[0].clone();
    let gang_a_key = CommKey::new(job_a.gpus.clone());
    let gang_b_key = CommKey::new(job_b.gpus.clone());

    // Kill nonzero rank of gang A!
    let fault_cmds = core.apply(
        Tick(200),
        Event::WorkerExited {
            gpu: dead_gpu.clone(),
            worker_incarnation: 1,
            evidence: FaultEvidence::WorkerEof {
                pid: Some(4242),
                detail: "SIGKILL OOM".into(),
            },
        },
    );

    // 1. Affected gang A is aborted: `AbortNcclComm` sent to survivor_a ONLY, NEVER to gang B!
    assert!(fault_cmds.iter().any(|c| matches!(
        c,
        Command::AbortNcclComm { gang_gpus, target_gpu, comm_generation, .. }
            if *gang_gpus == gang_a_key
                && *target_gpu == survivor_a
                && *comm_generation == job_a.comm_generation
    )));
    assert!(
        !fault_cmds.iter().any(|c| matches!(
            c,
            Command::AbortNcclComm { gang_gpus, .. } if *gang_gpus == gang_b_key
        )),
        "disjoint healthy gang B MUST remain completely untouched!"
    );
    assert!(fault_cmds.iter().any(|c| matches!(
        c,
        Command::SpawnWorker { gpu, next_incarnation: 2 } if *gpu == dead_gpu
    )));
    assert!(!core.active_jobs.contains_key(&JobId(1)));
    assert!(core.active_jobs.contains_key(&JobId(2)));
    assert!(core.comms[&gang_b_key].is_ready());

    // 2. Reject stale completion/progress from dead worker incarnation 1!
    let before_stale = core.stale_events_rejected;
    core.apply(
        Tick(205),
        Event::JobFinished {
            job_id: JobId(1),
            attempt_id: job_a.attempt_id,
            gpu: dead_gpu.clone(),
            worker_incarnation: 1,
            ok: true,
            detail: "late zombie ack".into(),
        },
    );
    assert_eq!(core.stale_events_rejected, before_stale + 1);

    // 3. Survivor acknowledges `NcclCommAborted` for old generation; disjoint gang B finishes cleanly!
    core.apply(
        Tick(210),
        Event::NcclCommAborted {
            gang_gpus: gang_a_key.clone(),
            comm_generation: job_a.comm_generation,
            gpu: survivor_a.clone(),
            worker_incarnation: 1,
        },
    );
    assert!(!core.comms.contains_key(&gang_a_key));

    for g in &job_b.gpus {
        let fin = core.apply(
            Tick(220),
            Event::JobFinished {
                job_id: JobId(2),
                attempt_id: job_b.attempt_id,
                gpu: g.clone(),
                worker_incarnation: 1,
                ok: true,
                detail: "disjoint ok".into(),
            },
        );
        if g == job_b.gpus.last().unwrap() {
            assert!(fin.iter().any(|c| matches!(
                c,
                Command::CompleteJob { job_id: JobId(2), ok: true, .. }
            )));
        }
    }

    // 4. Replacement worker registers with bumped `worker_incarnation = 2`.
    core.apply(
        Tick(250),
        Event::WorkerRegistered {
            gpu: dead_gpu.clone(),
            local_ordinal: 1,
            worker_incarnation: 2,
            vram_capacity_bytes: 80 * GIB,
        },
    );
    assert!(core.gpus[&dead_gpu].state.is_healthy());
    assert_eq!(core.gpus[&dead_gpu].worker_incarnation, 2);

    // 5. Subsequent full-width 4-GPU render mints a brand-new `comm_generation` and dispatches!
    let c4 = core.apply(
        Tick(260),
        Event::SubmitJob(JobSpec::new(JobId(3), ScopeId(3), Priority::Normal, "full4", 4)),
    );
    let d4 = drive_comm_init_from_cmds(&mut core, &mut tick, &c4);
    assert!(matches!(
        find_dispatch(&d4, JobId(3)),
        Some(Command::DispatchJob { gpus, comm_generation, worker_incarnations, .. })
            if gpus.len() == 4
                && *comm_generation > job_b.comm_generation
                && worker_incarnations[&dead_gpu] == 2
    ));
}

// =========================================================================
// 4. Explicit 8-Step Cross-Process Gang Preemption Protocol + 128 Randomized
//    Adversarial Interleavings (`cl-1445`)
// =========================================================================

#[test]
fn eight_step_preemption_non_final_lender_fresh_grant_and_restore_failure() {
    let mut core = Core::new(CoreConfig::default());
    boot_n_gpus(&mut core, 4, 80);
    let mut tick = 100;

    // Launch 4-GPU victim gang on [GPU-0, GPU-1, GPU-2, GPU-3].
    let mut victim = JobSpec::new(JobId(1), ScopeId(1), Priority::Normal, "ltx25", 4);
    victim.restoration_reserve_bytes = 2 * GIB;
    let c0 = core.apply(Tick(100), Event::SubmitJob(victim));
    let d0 = drive_comm_init_from_cmds(&mut core, &mut tick, &c0);
    assert!(find_dispatch(&d0, JobId(1)).is_some());

    // Mark GPU-1 (NON-FINAL physical rank!) as warm for `qwen4` so scheduler selects `lending_gpu = GPU-1`!
    core.apply(
        Tick(150),
        Event::ResidencyUpdated {
            gpu: gpu(1),
            worker_incarnation: 1,
            nvml_free_bytes: 8 * GIB,
            varena_reclaimable_bytes: 30 * GIB,
            varena_pinned_bytes: 42 * GIB,
            nccl_comm_bytes: 512 << 20,
            host_ram_used_bytes: 0,
            vram_models: BTreeSet::from(["qwen4".into()]),
            ram_models: BTreeSet::new(),
        },
    );

    // Submit interactive borrower needing 14 GiB + 2 GiB KV + 2 GiB decode (+ 2 GiB victim reserve = 20 GiB).
    let mut borrower = JobSpec::new(JobId(2), ScopeId(2), Priority::Interactive, "qwen4", 1);
    borrower.vram_need_bytes = 14 * GIB;
    borrower.kv_growth_bytes = 2 * GIB;
    borrower.upcoming_decode_reserve_bytes = 2 * GIB;
    borrower.tier1_eligible = true;
    let step1_cmds = core.apply(Tick(200), Event::SubmitJob(borrower));

    // Step 1: `SuspendGang` MUST be sent to ALL 4 ranks naming `lending_gpu = GPU-1` (NOT GPU-3!).
    let suspends: Vec<_> = step1_cmds
        .iter()
        .filter_map(|c| match c {
            Command::SuspendGang {
                stamp,
                target_gpu,
                lending_gpu,
                is_lender,
                ..
            } => Some((*stamp, target_gpu.clone(), lending_gpu.clone(), *is_lender)),
            _ => None,
        })
        .collect();
    assert_eq!(suspends.len(), 4);
    assert!(suspends.iter().all(|(_, _, lg, _)| *lg == gpu(1)));
    assert_eq!(suspends.iter().filter(|(_, _, _, il)| *il).count(), 1);
    assert!(suspends.iter().any(|(_, tg, _, il)| *tg == gpu(1) && *il));

    // Step 2: Deliver `GangStepStopped` in non-ordinal order (3, 0, 2, 1) all at step_idx = 5.
    let mut step3_cmds = Vec::new();
    for idx in [3usize, 0, 2, 1] {
        let (st, ref tg, _, _) = suspends[idx];
        let out = core.apply(
            Tick(210 + idx as u64),
            Event::GangStepStopped {
                stamp: st,
                gpu: tg.clone(),
                step_idx: 5,
                collectives_drained: true,
            },
        );
        if idx != 1 {
            assert!(out.is_empty(), "must wait for ALL 4 ranks before Step 3 unmap!");
        } else {
            step3_cmds = out;
        }
    }

    // Step 3: `YieldLenderVram` sent ONLY to `GPU-1`!
    assert_eq!(step3_cmds.len(), 1);
    let lender_stamp = match &step3_cmds[0] {
        Command::YieldLenderVram {
            stamp,
            lending_gpu,
            step_idx: 5,
        } => {
            assert_eq!(*lending_gpu, gpu(1));
            *stamp
        }
        other => panic!("expected YieldLenderVram on GPU-1, got {other:?}"),
    };

    // Step 4 DOUBLE-COUNT REGRESSION CHECK (`cl-1445`):
    // `freed_vram_bytes = 12 GiB`, `post_reclaim_free_bytes = 15 GiB` (< 20 GiB required!).
    // Adding `15 + 12 = 27 GiB` would falsely admit! Fresh grant MUST reject and emit `RestoreLender`!
    let reject_cmds = core.apply(
        Tick(230),
        Event::AckYielded {
            stamp: lender_stamp,
            gpu: gpu(1),
            freed_vram_bytes: 12 * GIB,
            post_reclaim_free_bytes: 15 * GIB,
        },
    );
    assert!(
        find_dispatch(&reject_cmds, JobId(2)).is_none(),
        "MUST NOT double-count freed_vram_bytes + post_reclaim_free_bytes!"
    );
    assert!(reject_cmds.iter().any(|c| matches!(
        c,
        Command::RestoreLender { lending_gpu, .. } if *lending_gpu == gpu(1)
    )));

    // Now test Step 6 FAILURE (`LenderRestored { ok: false }`): ZERO `ResumeGang` emitted to ANY rank!
    let fail_cmds = core.apply(
        Tick(240),
        Event::LenderRestored {
            stamp: lender_stamp,
            gpu: gpu(1),
            ok: false,
            registration_valid: true,
            error: Some("cuMemMap OOM".into()),
        },
    );
    assert!(
        !fail_cmds.iter().any(|c| matches!(c, Command::ResumeGang { .. })),
        "failed lender restore MUST NEVER emit ResumeGang to any peer rank!"
    );
    assert!(fail_cmds.iter().any(|c| matches!(
        c,
        Command::CommitRoundOutcome {
            job_id: JobId(1),
            outcome: CommittedRoundOutcome::Cancelled,
            ..
        }
    )));
    assert!(fail_cmds.iter().any(|c| matches!(
        c,
        Command::FailJob { job_id: JobId(1), code, .. } if code == "restore_failed"
    )));
}

#[test]
fn adversarial_128_interleavings_multi_gpu_preemption_zero_failures() {
    // 128 seeded randomized/adversarial multi-GPU pause/resume scenarios exercising:
    // 0: full 8-step happy path with non-final lender + fast peer exit right after ResumeGang
    // 1: zero reclaimable bytes (fresh grant refuses -> restores lender -> resumes cleanly)
    // 2: cancelled borrower mid-suspend (Step 2)
    // 3: cancelled borrower during lender yield (Step 3)
    // 4: cancelled borrower while active (Step 5)
    // 5: stale ack injection (bad pause_epoch, bad worker_incarnation, bad group_generation)
    // 6: failed lender restore (or invalid NCCL registration -> ZERO ResumeGang!)
    // 7: AckNotYieldable from a random rank after partial stops (-> ResumeGang to ALL ranks!)
    // 8: step skew across ranks (-> safe abort, ZERO ResumeGang!)
    for seed in 0u64..128 {
        let mut rng = Rng::new(seed + 1);
        let mut core = Core::new(CoreConfig::default());
        boot_n_gpus(&mut core, 4, 80);
        let mut tick = 100u64;

        let mut victim = JobSpec::new(JobId(1), ScopeId(1), Priority::Normal, "ltx25", 4);
        victim.restoration_reserve_bytes = 2 * GIB;
        let c0 = core.apply(Tick(tick), Event::SubmitJob(victim));
        let d0 = drive_comm_init_from_cmds(&mut core, &mut tick, &c0);
        assert!(find_dispatch(&d0, JobId(1)).is_some(), "seed={seed}");

        // Choose ANY rank (including non-final 0, 1, 2, or 3) as the actual lending GPU!
        let lender_ord = rng.usize(4) as u32;
        let lender_gpu = gpu(lender_ord);

        let mut borrower = JobSpec::new(JobId(2), ScopeId(2), Priority::Interactive, "qwen4", 1);
        borrower.vram_need_bytes = 16 * GIB;
        borrower.kv_growth_bytes = 2 * GIB;
        borrower.upcoming_decode_reserve_bytes = 2 * GIB;
        borrower.preferred_lending_gpu = Some(lender_gpu.clone());
        borrower.tier1_eligible = true;

        tick += 10;
        let s1 = core.apply(Tick(tick), Event::SubmitJob(borrower));
        let mut suspends: Vec<(GangControlStamp, PhysicalGpuId, bool)> = s1
            .iter()
            .filter_map(|c| match c {
                Command::SuspendGang {
                    stamp,
                    target_gpu,
                    lending_gpu,
                    is_lender,
                    ..
                } => {
                    assert_eq!(*lending_gpu, lender_gpu, "seed={seed}");
                    Some((*stamp, target_gpu.clone(), *is_lender))
                }
                _ => None,
            })
            .collect();
        assert_eq!(suspends.len(), 4, "seed={seed}");
        assert_eq!(
            suspends.iter().filter(|(_, _, il)| *il).count(),
            1,
            "seed={seed}"
        );

        // Shuffle rank ack order randomly!
        rng.shuffle(&mut suspends);
        let scenario = (seed % 9) as u8;

        match scenario {
            7 => {
                // Partial stops + AckNotYieldable from a random rank: MUST broadcast ResumeGang to ALL 4!
                let split = 1 + rng.usize(3);
                for (st, g, _) in &suspends[..split] {
                    tick += 2;
                    let out = core.apply(
                        Tick(tick),
                        Event::GangStepStopped {
                            stamp: *st,
                            gpu: g.clone(),
                            step_idx: 4,
                            collectives_drained: true,
                        },
                    );
                    assert!(out.is_empty(), "seed={seed}");
                }
                let (ny_st, ref ny_g, _) = suspends[split];
                tick += 2;
                let ny_cmds = core.apply(
                    Tick(tick),
                    Event::AckNotYieldable {
                        stamp: ny_st,
                        gpu: ny_g.clone(),
                        reason: "peak_decode".into(),
                        eta_ms: 4000,
                    },
                );
                let resumed: BTreeSet<PhysicalGpuId> = ny_cmds
                    .iter()
                    .filter_map(|c| match c {
                        Command::ResumeGang { target_gpu, .. } => Some(target_gpu.clone()),
                        _ => None,
                    })
                    .collect();
                assert_eq!(
                    resumed.len(),
                    4,
                    "seed={seed}: AckNotYieldable must release ALL 4 ranks"
                );
                assert!(core.preempt_rounds.is_empty(), "seed={seed}");
            }
            8 => {
                // Step skew across ranks: MUST abort victim with ZERO ResumeGang!
                tick += 2;
                core.apply(
                    Tick(tick),
                    Event::GangStepStopped {
                        stamp: suspends[0].0,
                        gpu: suspends[0].1.clone(),
                        step_idx: 4,
                        collectives_drained: true,
                    },
                );
                tick += 2;
                let skew_cmds = core.apply(
                    Tick(tick),
                    Event::GangStepStopped {
                        stamp: suspends[1].0,
                        gpu: suspends[1].1.clone(),
                        step_idx: 5,
                        collectives_drained: true,
                    },
                );
                assert!(
                    !skew_cmds.iter().any(|c| matches!(c, Command::ResumeGang { .. })),
                    "seed={seed}: step skew must NEVER emit ResumeGang"
                );
                assert!(!core.active_jobs.contains_key(&JobId(1)), "seed={seed}");
            }
            2 => {
                // Cancel borrower mid-Step 2 before final rank stops -> skips unmap & resumes all 4!
                for (i, (st, g, _)) in suspends.iter().enumerate() {
                    if i == 2 {
                        tick += 2;
                        core.apply(Tick(tick), Event::CancelJob { job_id: JobId(2) });
                    }
                    tick += 2;
                    let out = core.apply(
                        Tick(tick),
                        Event::GangStepStopped {
                            stamp: *st,
                            gpu: g.clone(),
                            step_idx: 7,
                            collectives_drained: true,
                        },
                    );
                    if i == 3 {
                        assert!(
                            !out.iter().any(|c| matches!(c, Command::YieldLenderVram { .. })),
                            "seed={seed}: cancelled borrower before Step 3 must skip unmap"
                        );
                        assert_eq!(
                            out.iter()
                                .filter(|c| matches!(c, Command::ResumeGang { .. }))
                                .count(),
                            4,
                            "seed={seed}"
                        );
                    }
                }
            }
            _ => {
                // Complete Step 2 across all 4 ranks (with optional stale ack injections in scenario 5).
                let mut yield_cmd = None;
                for (i, (st, g, _)) in suspends.iter().enumerate() {
                    if scenario == 5 {
                        let mut bad = *st;
                        bad.pause_epoch += 99;
                        let before = core.stale_events_rejected;
                        let out = core.apply(
                            Tick(tick + 1),
                            Event::GangStepStopped {
                                stamp: bad,
                                gpu: g.clone(),
                                step_idx: 6,
                                collectives_drained: true,
                            },
                        );
                        assert!(out.is_empty(), "seed={seed}");
                        assert_eq!(core.stale_events_rejected, before + 1, "seed={seed}");

                        let mut bad_inc = *st;
                        bad_inc.worker_incarnation += 1;
                        let out2 = core.apply(
                            Tick(tick + 1),
                            Event::GangStepStopped {
                                stamp: bad_inc,
                                gpu: g.clone(),
                                step_idx: 6,
                                collectives_drained: true,
                            },
                        );
                        assert!(out2.is_empty(), "seed={seed}");
                        assert_eq!(core.stale_events_rejected, before + 2, "seed={seed}");
                    }
                    tick += 2;
                    let out = core.apply(
                        Tick(tick),
                        Event::GangStepStopped {
                            stamp: *st,
                            gpu: g.clone(),
                            step_idx: 6,
                            collectives_drained: true,
                        },
                    );
                    if i == 3 {
                        assert_eq!(out.len(), 1, "seed={seed}");
                        yield_cmd = Some(out[0].clone());
                    } else {
                        assert!(out.is_empty(), "seed={seed}");
                    }
                }
                let Command::YieldLenderVram {
                    stamp: lender_st,
                    lending_gpu,
                    step_idx: 6,
                } = yield_cmd.expect("YieldLenderVram")
                else {
                    panic!("expected YieldLenderVram");
                };
                assert_eq!(lending_gpu, lender_gpu, "seed={seed}");

                if scenario == 3 {
                    // Cancel borrower during Step 3 (`AwaitingLenderYield`).
                    tick += 2;
                    core.apply(Tick(tick), Event::CancelJob { job_id: JobId(2) });
                }

                // Step 3 -> Step 4 (`AckYielded`):
                let (freed, post_free) = if scenario == 1 {
                    (0, 6 * GIB) // zero reclaimable bytes!
                } else {
                    (32 * GIB, 40 * GIB)
                };
                tick += 5;
                let s4 = core.apply(
                    Tick(tick),
                    Event::AckYielded {
                        stamp: lender_st,
                        gpu: lender_gpu.clone(),
                        freed_vram_bytes: freed,
                        post_reclaim_free_bytes: post_free,
                    },
                );

                let restore_cmds = if scenario == 1 || scenario == 3 {
                    assert!(find_dispatch(&s4, JobId(2)).is_none(), "seed={seed}");
                    s4
                } else {
                    // Borrower admitted under `Tier2SuspendLease` on `lender_gpu`!
                    assert!(matches!(
                        find_dispatch(&s4, JobId(2)),
                        Some(Command::DispatchJob {
                            gpus,
                            tier: DispatchTier::Tier2SuspendLease,
                            ..
                        }) if *gpus == vec![lender_gpu.clone()]
                    ));
                    tick += 10;
                    if scenario == 4 {
                        // Cancel active borrower -> triggers Step 6 `RestoreLender`!
                        core.apply(Tick(tick), Event::CancelJob { job_id: JobId(2) })
                    } else {
                        // Borrower completes normally -> triggers Step 6 `RestoreLender`!
                        let b_att = core.active_jobs[&JobId(2)].attempt_id;
                        core.apply(
                            Tick(tick),
                            Event::JobFinished {
                                job_id: JobId(2),
                                attempt_id: b_att,
                                gpu: lender_gpu.clone(),
                                worker_incarnation: 1,
                                ok: true,
                                detail: "interactive ok".into(),
                            },
                        )
                    }
                };
                assert!(
                    restore_cmds.iter().any(|c| matches!(
                        c,
                        Command::RestoreLender { lending_gpu, .. } if *lending_gpu == lender_gpu
                    )),
                    "seed={seed}: expected RestoreLender on {lender_gpu}"
                );

                if scenario == 6 {
                    // Failed restore OR invalid NCCL registration -> NEVER emit ResumeGang!
                    let bad_reg = (seed / 9) % 2 == 1;
                    tick += 5;
                    let fail = core.apply(
                        Tick(tick),
                        Event::LenderRestored {
                            stamp: lender_st,
                            gpu: lender_gpu.clone(),
                            ok: bad_reg,
                            registration_valid: !bad_reg,
                            error: Some("simulated restore failure".into()),
                        },
                    );
                    assert!(
                        !fail.iter().any(|c| matches!(c, Command::ResumeGang { .. })),
                        "seed={seed}: failed restore must NEVER resume peers!"
                    );
                    assert!(
                        core.committed_rounds.get(&(JobId(1), lender_st.pause_epoch))
                            == Some(&CommittedRoundOutcome::Cancelled),
                        "seed={seed}"
                    );
                } else {
                    // Step 6 -> Step 7: restore succeeds, durable `Resumed` committed ONCE!
                    tick += 5;
                    let s7 = core.apply(
                        Tick(tick),
                        Event::LenderRestored {
                            stamp: lender_st,
                            gpu: lender_gpu.clone(),
                            ok: true,
                            registration_valid: true,
                            error: None,
                        },
                    );
                    let commits: Vec<_> = s7
                        .iter()
                        .filter(|c| {
                            matches!(
                                c,
                                Command::CommitRoundOutcome {
                                    outcome: CommittedRoundOutcome::Resumed,
                                    ..
                                }
                            )
                        })
                        .collect();
                    assert_eq!(commits.len(), 1, "seed={seed}: single committed continuation");
                    let resumes: Vec<_> = s7
                        .iter()
                        .filter_map(|c| match c {
                            Command::ResumeGang {
                                stamp, target_gpu, ..
                            } => Some((*stamp, target_gpu.clone())),
                            _ => None,
                        })
                        .collect();
                    assert_eq!(resumes.len(), 4, "seed={seed}");

                    // Adversarial fast-exit check (scenario 0): rank 0 finishes the ENTIRE job
                    // before peers ack `GangResumed` -> committed outcome MUST stay `Resumed`!
                    if scenario == 0 {
                        let v_att = core.active_jobs[&JobId(1)].attempt_id;
                        let mut shuffled_resumes = resumes.clone();
                        rng.shuffle(&mut shuffled_resumes);
                        // First rank exits immediately without even sending `GangResumed`!
                        tick += 2;
                        core.apply(
                            Tick(tick),
                            Event::JobFinished {
                                job_id: JobId(1),
                                attempt_id: v_att,
                                gpu: shuffled_resumes[0].1.clone(),
                                worker_incarnation: 1,
                                ok: true,
                                detail: "fast rank exit".into(),
                            },
                        );
                        // Remaining 3 ranks ack `GangResumed` and finish.
                        for (st, g) in &shuffled_resumes[1..] {
                            tick += 2;
                            core.apply(
                                Tick(tick),
                                Event::GangResumed {
                                    stamp: *st,
                                    gpu: g.clone(),
                                    step_idx: 6,
                                },
                            );
                            tick += 2;
                            core.apply(
                                Tick(tick),
                                Event::JobFinished {
                                    job_id: JobId(1),
                                    attempt_id: v_att,
                                    gpu: g.clone(),
                                    worker_incarnation: 1,
                                    ok: true,
                                    detail: "peer exit".into(),
                                },
                            );
                        }
                        assert_eq!(
                            core.committed_rounds.get(&(JobId(1), lender_st.pause_epoch)),
                            Some(&CommittedRoundOutcome::Resumed),
                            "seed={seed}: fast rank exit MUST NEVER flip Resumed to Cancelled!"
                        );
                        assert!(core.preempt_rounds.is_empty(), "seed={seed}");
                        assert!(core.active_jobs.is_empty(), "seed={seed}");
                    } else {
                        // Normal Step 8: all 4 ranks ack `GangResumed` in shuffled order.
                        let mut shuffled_resumes = resumes;
                        rng.shuffle(&mut shuffled_resumes);
                        for (st, g) in shuffled_resumes {
                            tick += 2;
                            core.apply(
                                Tick(tick),
                                Event::GangResumed {
                                    stamp: st,
                                    gpu: g,
                                    step_idx: 6,
                                },
                            );
                        }
                        assert!(core.preempt_rounds.is_empty(), "seed={seed}");
                    }
                }
            }
        }
    }
}

// =========================================================================
// 5. Deterministic SQLite Event-Log Replay (`cl-1443`)
// =========================================================================

#[test]
fn sqlite_event_log_replay_is_bit_identical_for_preemption_and_rank_death_trace() {
    let dir = tempfile::tempdir().expect("tempdir");
    let config = CoreConfig::default();
    let sched = NodeScheduler::open(dir.path(), config.clone()).expect("open NodeScheduler");

    let mut live_commands: Vec<(Tick, Command)> = Vec::new();
    let mut record = |tick: u64, ev: Event| -> Vec<Command> {
        let out = sched.apply_at(Tick(tick), ev);
        for c in &out {
            live_commands.push((Tick(tick), c.clone()));
        }
        out
    };

    // 1. Register 4 GPUs + NVSwitch topology.
    for i in 0..4u32 {
        record(
            10 + i as u64,
            Event::WorkerRegistered {
                gpu: gpu(i),
                local_ordinal: i,
                worker_incarnation: 1,
                vram_capacity_bytes: 80 * GIB,
            },
        );
    }
    for i in 0..4u32 {
        for j in (i + 1)..4u32 {
            record(
                20,
                Event::TopologyLink {
                    gpu_a: gpu(i),
                    gpu_b: gpu(j),
                    link: LinkClass::NvSwitch,
                },
            );
        }
    }

    // 2. Launch 2-GPU gang A + 2-GPU gang B (serialized comm init!).
    let mut t = 100u64;
    let c_a = record(
        t,
        Event::SubmitJob(JobSpec::new(JobId(1), ScopeId(1), Priority::Normal, "ltx25", 2)),
    );
    // Complete gang A comm init manually via `record`.
    for cmd in &c_a {
        if let Command::MintNcclUniqueId {
            gang_gpus,
            comm_generation,
            rank0_gpu,
            worker_incarnation,
        } = cmd
        {
            t += 5;
            let inits = record(
                t,
                Event::NcclUniqueIdMinted {
                    gang_gpus: gang_gpus.clone(),
                    comm_generation: *comm_generation,
                    rank0_gpu: rank0_gpu.clone(),
                    worker_incarnation: *worker_incarnation,
                    unique_id_b64: "uid-replay-1".into(),
                },
            );
            for ic in inits {
                if let Command::InitNcclComm {
                    gang_gpus: g,
                    comm_generation: gen,
                    target_gpu,
                    worker_incarnation: inc,
                    ..
                } = ic
                {
                    t += 5;
                    record(
                        t,
                        Event::NcclCommReady {
                            gang_gpus: g,
                            comm_generation: gen,
                            gpu: target_gpu,
                            worker_incarnation: inc,
                            comm_vram_bytes: 512 << 20,
                        },
                    );
                }
            }
        }
    }

    // 3. PlanFailed isolation event on Scope 99.
    t += 10;
    record(
        t,
        Event::PlanFailed {
            job_id: JobId(99),
            scope_id: ScopeId(99),
            code: "missing_model".into(),
            reason: "corrupt artifact".into(),
        },
    );

    // 4. Kill GPU-1 while gang A is active, register replacement incarnation 2!
    t += 10;
    record(
        t,
        Event::WorkerExited {
            gpu: gpu(1),
            worker_incarnation: 1,
            evidence: FaultEvidence::WorkerEof {
                pid: Some(1234),
                detail: "crash".into(),
            },
        },
    );
    t += 10;
    record(
        t,
        Event::WorkerRegistered {
            gpu: gpu(1),
            local_ordinal: 1,
            worker_incarnation: 2,
            vram_capacity_bytes: 80 * GIB,
        },
    );

    let live_snapshot = sched.snapshot();
    let live_sha = live_snapshot.state_digest_sha256();

    // Replay from on-disk SQLite via `replay_from_path` (the exact path used by `cozy machine replay`)!
    let log_path = dir.path().join("scheduler-events.sqlite3");
    let replayed = replay_from_path(&log_path, 1, None).expect("replay_from_path");
    assert_eq!(replayed.final_state_sha256, live_sha);
    assert_eq!(replayed.final_core, live_snapshot);
    let replayed_cmds: Vec<(Tick, Command)> = replayed
        .commands
        .iter()
        .map(|(_, tick, cmd)| (*tick, cmd.clone()))
        .collect();
    assert_eq!(replayed_cmds, live_commands);

    // Also verify `NodeScheduler::replay` wire report matches!
    let wire = sched.replay(1, None).expect("NodeScheduler::replay");
    assert_eq!(wire.final_state_sha256, live_sha);
    assert_eq!(wire.commands_emitted as usize, live_commands.len());
    assert_eq!(wire.healthy_gpus, 4);

    // Verify in-memory SQLite log roundtrip too.
    let mem_log = SchedulerEventLog::open_in_memory(&config).expect("mem log");
    mem_log
        .append(
            Tick(1),
            &Event::WorkerRegistered {
                gpu: gpu(0),
                local_ordinal: 0,
                worker_incarnation: 1,
                vram_capacity_bytes: 24 * GIB,
            },
        )
        .expect("append");
    let mem_out = mem_log.replay(1, None).expect("replay");
    assert_eq!(mem_out.replayed_events, 1);
    assert_eq!(mem_out.final_core.gpus.len(), 1);
}
