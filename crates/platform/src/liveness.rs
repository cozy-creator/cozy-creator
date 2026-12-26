//! Shared liveness vocabulary and 4-tier evidence-based judgement (`design/liveness.md`, xs-254).
//!
//! Work ends only on named evidence, never on an arbitrary wall-clock timeout:
//! 1. **Ended or refused** (`exited`, `refused`, `holder_gone`, `driver_fault`, `stuck_in_kernel`): at once.
//! 2. **Cannot proceed** (`deadlock`): wait cycle or self-held guard, at once.
//! 3. **Thread state says nothing can happen** (`hung`, `stuck_in_kernel`): on Linux where `/proc`
//!    threads are readable and nothing in the process tree has CPU, I/O, or GPU activity.
//! 4. **Opaque and flat** (`flat`): fallback where thread state cannot be read (macOS, Windows,
//!    remote/provider operations), using adaptive patience `max(floor, 8 * longest_quiet_survived)`.
//!
//! Never stalled: **working without progress** (e.g. a long kernel compile, paging step, or
//! spinning `.wasm` GPU kernel — surfaced loudly via `busy_without_progress` and ended by user
//! cancel), **waiting on something alive**, or **slow**.

use crate::{
    contain,
    process::{self, Birth, Exact, Thread},
};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt, io,
    process::{Child, ExitStatus},
    sync::atomic::{AtomicBool, Ordering},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

pub use crate::contain::all_stuck;

/// Default patience floor when no tighter domain floor applies (cl-935: 60 s measured driver stillness).
pub const DEFAULT_FLOOR: Duration = contain::STALL;

/// Default CPU idle noise ceiling (1 ms/s = 1_000_000 ns/s): CUDA driver background ticks are
/// ~0.2–0.5 ms/s while active compute is hundreds of ms/s (cl-977).
pub const DEFAULT_IDLE_CPU_NS_PER_SEC: u64 = 1_000_000;

/// Adaptive patience multiplier for Rule 4 (`design/liveness.md` §2).
pub const PATIENCE_MULTIPLIER: u32 = 8;

/// Default sampling cadence for polling-only OS meters (`/proc`, NVML). Resolution, never a deadline.
pub const SAMPLE_INTERVAL: Duration = Duration::from_secs(1);

/// Default working-without-progress duration before setting `busy_without_progress` loudly.
pub const DEFAULT_BUSY_WITHOUT_PROGRESS_AFTER: Duration = Duration::from_secs(30);

/// Default sustained `busy_without_progress` ceiling before automatically killing a stuck run
/// (`Owner decision (2026-12-18)`, `cl-1435`). Calibrated at 240 s (4 min) so legitimate slow
/// single steps or heavy VAE decodes on 12–24 GB consumer GPUs (60–120 s) never false-kill while
/// wedged NCCL collectives or spinning GPU kernels cannot burn rental hours indefinitely.
pub const DEFAULT_BUSY_WITHOUT_PROGRESS_KILL_AFTER: Duration = Duration::from_secs(240);

/// High-level liveness state shown consistently across Engine, Calcifer, CLI, Web, and SDKs
/// (`design/liveness.md` §6).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum State {
    /// Explicit progress (frames, steps, bytes, tokens) is advancing.
    Moving,
    /// Meters (CPU, I/O, or GPU kernels) show active work, though no progress event arrived recently.
    Working,
    /// Transparently waiting on another live subject named in `waits_on`.
    Waiting,
    /// No CPU, I/O, GPU, or progress movement observed yet; still checking / within patience.
    Quiet,
    /// Confirmed unable to proceed on named [`Evidence`].
    Stalled,
}

impl fmt::Display for State {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Moving => "moving",
            Self::Working => "working",
            Self::Waiting => "waiting",
            Self::Quiet => "quiet",
            Self::Stalled => "stalled",
        })
    }
}

/// Named evidence required before any work may be ended (`design/liveness.md` §1).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Evidence {
    Exited,
    Refused,
    HolderGone,
    Deadlock,
    DriverFault,
    Hung,
    Flat,
    StuckInKernel,
    /// Sustained active CPU/GPU/I/O with zero progress frames past the configured kill ceiling
    /// (`Owner decision (2026-12-18)`, `cl-1435`).
    BusyWithoutProgress,
}

impl Evidence {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Exited => "exited",
            Self::Refused => "refused",
            Self::HolderGone => "holder_gone",
            Self::Deadlock => "deadlock",
            Self::DriverFault => "driver_fault",
            Self::Hung => "hung",
            Self::Flat => "flat",
            Self::StuckInKernel => "stuck_in_kernel",
            Self::BusyWithoutProgress => "busy_without_progress",
        }
    }
}

impl fmt::Display for Evidence {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

fn is_false(value: &bool) -> bool {
    !*value
}

/// Verdict emitted by a liveness judge and carried in `StatusFrame` run entries (`design/liveness.md` §2).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Report {
    pub state: State,
    /// Unix epoch milliseconds when the subject entered `state`.
    pub since_ms: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub waits_on: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evidence: Option<Evidence>,
    /// Human-readable one-line explanation for status/UI/CLI display.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    /// True when the subject is actively consuming CPU/GPU without advancing progress
    /// (e.g. Q19 spinning custom `.wasm` GPU kernel, surfaced loudly to the user).
    #[serde(default, skip_serializing_if = "is_false")]
    pub busy_without_progress: bool,
}

impl Report {
    /// True while the subject is still live (not stalled).
    pub const fn is_live(&self) -> bool {
        !matches!(self.state, State::Stalled)
    }

    /// True when the subject has confirmed stall evidence.
    pub const fn is_stalled(&self) -> bool {
        matches!(self.state, State::Stalled)
    }

    /// Human-readable status line matching `design/liveness.md` §6.
    pub fn summary(&self) -> String {
        if let Some(detail) = &self.detail {
            return detail.clone();
        }
        match self.state {
            State::Moving => "moving".into(),
            State::Working => {
                if self.busy_without_progress {
                    "working (busy without progress)".into()
                } else {
                    "working".into()
                }
            }
            State::Waiting => match &self.waits_on {
                Some(target) => format!("waiting for {target}"),
                None => "waiting".into(),
            },
            State::Quiet => "quiet (no CPU, GPU or disk use; checking)".into(),
            State::Stalled => match self.evidence {
                Some(ev) => format!("stalled: {ev}"),
                None => "stalled".into(),
            },
        }
    }
}

/// GPU utilization reading fed into [`Observation`], combining NVML per-process utilization
/// (`nvmlDeviceGetProcessUtilization`) with explicit fallback to device-level GPU busy%.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GpuObservation {
    /// Per-PID GPU utilization (%) from `nvmlDeviceGetProcessUtilization`, or `None` when
    /// NVML returned `NotSupported` / `NoPermission` / `FunctionNotFound`.
    pub per_pid: Option<BTreeMap<u32, u32>>,
    /// Device-level GPU busy% (`utilization_rates().gpu`), used explicitly whenever `per_pid`
    /// is `None` or container PIDs do not match host PIDs reported by NVML.
    pub device_busy_percent: Option<u32>,
    /// True when NVML reported a driver fault / GPU lost.
    pub driver_fault: bool,
}

/// Outcome of evaluating [`GpuObservation`] for a subject's PIDs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuActivity {
    /// Confirmed GPU activity (either direct per-PID match or device-level fallback).
    Active { used_fallback: bool, busy_percent: u32 },
    /// Confirmed 0% GPU utilization (either direct per-PID match or device-level fallback).
    Idle { used_fallback: bool },
    /// No GPU telemetry available at all; fall back to CPU/I/O and Rule 4.
    Unavailable,
}

impl GpuObservation {
    /// Evaluate GPU activity for `pids`, falling back explicitly to `device_busy_percent` when
    /// `per_pid` is `None` (`NotSupported`) or when none of `pids` appear in `per_pid`
    /// (e.g. container PID namespace mismatch against NVML host PIDs).
    pub fn active_for(&self, pids: &[u32]) -> GpuActivity {
        if let Some(per_pid) = &self.per_pid {
            let mut matched = false;
            let mut max_util = 0u32;
            for pid in pids {
                if let Some(&util) = per_pid.get(pid) {
                    matched = true;
                    max_util = max_util.max(util);
                }
            }
            if matched {
                return if max_util > 0 {
                    GpuActivity::Active {
                        used_fallback: false,
                        busy_percent: max_util,
                    }
                } else {
                    GpuActivity::Idle {
                        used_fallback: false,
                    }
                };
            }
        }
        // Explicit fallback: NVML returned NotSupported, or container PIDs did not match host PIDs.
        match self.device_busy_percent {
            Some(pct) if pct > 0 => GpuActivity::Active {
                used_fallback: true,
                busy_percent: pct,
            },
            Some(_) => GpuActivity::Idle {
                used_fallback: true,
            },
            None => GpuActivity::Unavailable,
        }
    }
}

/// One snapshot of evidence and meters for a subject.
#[derive(Clone, Debug, Default)]
pub struct Observation {
    /// Rule 1: the subject process exited.
    pub exited: bool,
    /// Rule 1: the peer closed or refused the connection/request.
    pub refused: Option<String>,
    /// Rule 1: the lock or resource holder disappeared.
    pub holder_gone: Option<String>,
    /// Rule 1: NVML reported an Xid or GPU lost.
    pub driver_fault: Option<String>,
    /// Rule 1/3: killed process stuck in uninterruptible kernel D state (`all_stuck`).
    pub stuck_in_kernel: Option<String>,
    /// Rule 2: wait cycle or self-held guard detected.
    pub deadlock: Option<String>,
    /// Explicit monotonic progress counter (frames, steps, bytes, tokens).
    pub progress: u64,
    /// Transparent wait: subject is waiting on another live subject.
    pub waits_on: Option<String>,
    /// Per-PID OS meter readings `(cpu_ns, io_bytes)` (`platform::process::meter`).
    /// `None` means the meter could not be read (treated as opaque, never false-stalls).
    pub meters: BTreeMap<u32, Option<(u64, u64)>>,
    /// Linux thread states per PID (`platform::process::threads`), empty when unreadable / non-Linux.
    pub threads: BTreeMap<u32, Vec<Thread>>,
    /// GPU utilization sample across the subject's GPUs.
    pub gpu: Option<GpuObservation>,
    /// Optional held-bytes signal (e.g. NVML used bytes or varena `held` bytes changing).
    pub held_bytes: Option<u64>,
}

/// Stateful 4-tier evidence evaluator for a single subject (`design/liveness.md` §2).
#[derive(Clone, Debug)]
pub struct Tracker {
    floor: Duration,
    idle_cpu_ns_per_sec: u64,
    busy_without_progress_after: Duration,
    busy_without_progress_kill_after: Option<Duration>,
    last_sample_at: Instant,
    prev_progress: u64,
    prev_meters: BTreeMap<u32, (u64, u64)>,
    prev_held_bytes: Option<u64>,
    longest_quiet_survived: Duration,
    quiet_since: Option<Instant>,
    working_without_progress_since: Option<Instant>,
    stopped_confirmations: u32,
    state: State,
    state_since_ms: i64,
}

impl Tracker {
    /// Creates a tracker with the default 60 s Rule 4 floor (`platform::contain::STALL`).
    pub fn new(now: Instant) -> Self {
        Self::with_floor(now, DEFAULT_FLOOR)
    }

    /// Creates a tracker with a caller-derived Rule 4 floor (e.g. `2 * single_call_bound`).
    pub fn with_floor(now: Instant, floor: Duration) -> Self {
        Self {
            floor,
            idle_cpu_ns_per_sec: DEFAULT_IDLE_CPU_NS_PER_SEC,
            busy_without_progress_after: DEFAULT_BUSY_WITHOUT_PROGRESS_AFTER,
            busy_without_progress_kill_after: None,
            last_sample_at: now,
            prev_progress: 0,
            prev_meters: BTreeMap::new(),
            prev_held_bytes: None,
            longest_quiet_survived: Duration::ZERO,
            quiet_since: None,
            working_without_progress_since: None,
            stopped_confirmations: 0,
            state: State::Moving,
            state_since_ms: unix_now_ms(),
        }
    }

    /// Override the CPU idle noise threshold (nanoseconds per second).
    pub fn with_idle_cpu_ns_per_sec(mut self, ns_per_sec: u64) -> Self {
        self.idle_cpu_ns_per_sec = ns_per_sec;
        self
    }

    /// Override how long `Working` without progress lasts before `busy_without_progress` is flagged.
    pub fn with_busy_without_progress_after(mut self, after: Duration) -> Self {
        self.busy_without_progress_after = after;
        self
    }

    /// Enable automatic kill (`State::Stalled` with [`Evidence::BusyWithoutProgress`]) if active
    /// CPU/GPU/I/O continues with zero progress frames for at least `after`
    /// (`Owner decision (2026-12-18)`, `cl-1435`).
    pub fn with_busy_without_progress_kill_after(mut self, after: Duration) -> Self {
        self.busy_without_progress_kill_after = Some(after);
        self
    }

    /// Current Rule 4 adaptive patience: `max(floor, 8 * longest_quiet_survived)`.
    pub fn patience(&self) -> Duration {
        self.floor
            .max(self.longest_quiet_survived.saturating_mul(PATIENCE_MULTIPLIER))
    }

    /// Longest quiet stretch the subject survived and then moved again.
    pub fn longest_quiet_survived(&self) -> Duration {
        self.longest_quiet_survived
    }

    /// Feed a new [`Observation`] at `now` and obtain the current [`Report`].
    pub fn observe(&mut self, obs: &Observation, now: Instant) -> Report {
        let dt = now.saturating_duration_since(self.last_sample_at);
        self.last_sample_at = now;

        // Rule 1: Ended or refused — immediate.
        if obs.exited {
            return self.stall(
                Evidence::Exited,
                "process exited".into(),
                None,
            );
        }
        if let Some(reason) = &obs.refused {
            return self.stall(
                Evidence::Refused,
                format!("refused: {reason}"),
                None,
            );
        }
        if let Some(reason) = &obs.holder_gone {
            return self.stall(
                Evidence::HolderGone,
                format!("holder gone: {reason}"),
                None,
            );
        }
        if let Some(reason) = &obs.driver_fault {
            return self.stall(
                Evidence::DriverFault,
                format!("GPU driver fault: {reason}"),
                None,
            );
        }
        if obs.gpu.as_ref().is_some_and(|gpu| gpu.driver_fault) {
            return self.stall(
                Evidence::DriverFault,
                "GPU driver reported device lost or Xid fault".into(),
                None,
            );
        }
        if let Some(reason) = &obs.stuck_in_kernel {
            return self.stall(
                Evidence::StuckInKernel,
                format!("stuck in kernel: {reason}"),
                None,
            );
        }

        // Rule 2: Cannot proceed (wait cycle / self-held guard) — immediate.
        if let Some(reason) = &obs.deadlock {
            return self.stall(
                Evidence::Deadlock,
                format!("deadlock: {reason}"),
                None,
            );
        }

        // Evaluate progress and meters before transparent wait so prev_meters stays fresh.
        let progress_advanced = obs.progress > self.prev_progress;
        if progress_advanced {
            self.prev_progress = obs.progress;
        }

        let pids: Vec<u32> = obs.meters.keys().copied().collect();
        let cpu_threshold = if dt.is_zero() {
            0
        } else {
            ((self.idle_cpu_ns_per_sec as u128)
                .saturating_mul(dt.as_nanos())
                / 1_000_000_000) as u64
        };

        let mut cpu_or_io_active = false;
        let mut unreadable_meter = false;
        let mut seeded_baseline = false;
        let mut next_meters = BTreeMap::new();
        for (&pid, meter) in &obs.meters {
            match *meter {
                Some((cpu_ns, io_bytes)) => {
                    match self.prev_meters.get(&pid) {
                        Some(&(prev_cpu, prev_io)) => {
                            let d_cpu = cpu_ns.saturating_sub(prev_cpu);
                            let d_io = io_bytes.saturating_sub(prev_io);
                            if d_io > 0 || d_cpu > cpu_threshold {
                                cpu_or_io_active = true;
                            }
                        }
                        None => {
                            if self.prev_meters.is_empty() {
                                // Initial baseline seed: we have no prior reading to diff yet, so
                                // do not start counting quiet time until a delta is observed.
                                seeded_baseline = true;
                            } else {
                                // A new child process appeared in an already-tracked tree -> active.
                                cpu_or_io_active = true;
                            }
                        }
                    }
                    next_meters.insert(pid, (cpu_ns, io_bytes));
                }
                None => {
                    unreadable_meter = true;
                }
            }
        }
        self.prev_meters = next_meters;

        let held_changed = match (self.prev_held_bytes, obs.held_bytes) {
            (Some(prev), Some(curr)) => prev != curr,
            _ => false,
        };
        if obs.held_bytes.is_some() {
            self.prev_held_bytes = obs.held_bytes;
        }

        let gpu_activity = obs
            .gpu
            .as_ref()
            .map(|gpu| gpu.active_for(&pids))
            .unwrap_or(GpuActivity::Unavailable);
        let gpu_active = matches!(gpu_activity, GpuActivity::Active { .. });

        // Transparent wait on another live subject.
        if let Some(target) = &obs.waits_on {
            self.record_recovered_quiet(now);
            self.stopped_confirmations = 0;
            self.working_without_progress_since = None;
            return self.transition(
                State::Waiting,
                Some(target.clone()),
                None,
                Some(format!("waiting for {target}")),
                false,
            );
        }

        // Explicit progress moved.
        if progress_advanced {
            self.record_recovered_quiet(now);
            self.stopped_confirmations = 0;
            self.working_without_progress_since = None;
            return self.transition(State::Moving, None, None, None, false);
        }

        // Meters show CPU, I/O, GPU, or held-memory movement -> Working, unless sustained
        // busy-without-progress crosses the configured auto-kill ceiling (Owner decision 2026-12-18).
        if cpu_or_io_active || gpu_active || held_changed {
            self.record_recovered_quiet(now);
            self.stopped_confirmations = 0;
            let working_since = *self.working_without_progress_since.get_or_insert(now);
            let working_for = now.saturating_duration_since(working_since);
            if self
                .busy_without_progress_kill_after
                .is_some_and(|limit| working_for >= limit)
            {
                let detail = match gpu_activity {
                    GpuActivity::Active { busy_percent, .. } => format!(
                        "Killed after {}s with no progress (GPU busy {busy_percent}%)",
                        working_for.as_secs()
                    ),
                    _ => format!(
                        "Killed after {}s with no progress (active CPU/I/O)",
                        working_for.as_secs()
                    ),
                };
                return self.transition(
                    State::Stalled,
                    None,
                    Some(Evidence::BusyWithoutProgress),
                    Some(detail),
                    true,
                );
            }
            let busy_without_progress = working_for >= self.busy_without_progress_after;
            let detail = match gpu_activity {
                GpuActivity::Active { busy_percent, .. } => {
                    if busy_without_progress {
                        Some(format!(
                            "GPU busy ({busy_percent}%), no progress for {}s",
                            working_for.as_secs()
                        ))
                    } else {
                        Some(format!("GPU busy ({busy_percent}%)"))
                    }
                }
                _ => {
                    if busy_without_progress {
                        Some(format!(
                            "active CPU/I/O, no progress for {}s",
                            working_for.as_secs()
                        ))
                    } else {
                        None
                    }
                }
            };
            return self.transition(State::Working, None, None, detail, busy_without_progress);
        }

        // Initial baseline meter seed: we have no prior meter sample to diff against yet, unless
        // Linux thread state already reports all threads stopped.
        let all_stopped_initial = !obs.threads.is_empty()
            && obs
                .threads
                .values()
                .flat_map(|list| list.iter())
                .all(|t| matches!(t.state, 'T' | 't'));
        if seeded_baseline && !all_stopped_initial {
            return self.transition(State::Working, None, None, None, false);
        }

        // No progress and no CPU/I/O/GPU activity.
        self.working_without_progress_since = None;

        // If any process meter was unreadable on this tick, we cannot assert flatness or hang.
        if unreadable_meter {
            return self.transition(
                State::Quiet,
                None,
                None,
                Some("meters unreadable; waiting for activity".into()),
                false,
            );
        }

        let quiet_since = *self.quiet_since.get_or_insert(now);
        let quiet = now.saturating_duration_since(quiet_since);
        let patience = self.patience();

        // Rule 3: Linux thread-state inspection (where threads can be read).
        let all_threads: Vec<(u32, &Thread)> = obs
            .threads
            .iter()
            .flat_map(|(&pid, list)| list.iter().map(move |t| (pid, t)))
            .collect();

        if !all_threads.is_empty() {
            // All threads stopped (SIGSTOP / ptrace stop): cannot make progress on its own.
            let all_stopped = all_threads
                .iter()
                .all(|(_, t)| matches!(t.state, 'T' | 't'));
            if all_stopped {
                self.stopped_confirmations += 1;
                if self.stopped_confirmations >= 2 {
                    let sample = &all_threads[0];
                    return self.stall(
                        Evidence::Hung,
                        format!(
                            "all {} thread(s) stopped (state {}, pid {} {})",
                            all_threads.len(),
                            sample.1.state,
                            sample.0,
                            sample.1.name
                        ),
                        None,
                    );
                }
            } else {
                self.stopped_confirmations = 0;
            }

            // All threads in uninterruptible D state with zero movement past floor.
            let all_uninterruptible = all_threads.iter().all(|(_, t)| t.state == 'D');
            if all_uninterruptible && quiet >= self.floor {
                let wchan = all_threads
                    .iter()
                    .find(|(_, t)| !t.wchan.is_empty())
                    .map(|(_, t)| t.wchan.as_str())
                    .unwrap_or("D state");
                return self.stall(
                    Evidence::StuckInKernel,
                    format!(
                        "all {} thread(s) stuck in uninterruptible kernel wait ({wchan}) for {}s",
                        all_threads.len(),
                        quiet.as_secs()
                    ),
                    None,
                );
            }

            // All threads sleeping with no runnable thread, no CPU/IO/GPU activity, past patience.
            let any_runnable = all_threads.iter().any(|(_, t)| t.state == 'R');
            if !any_runnable && quiet >= patience {
                let sample = all_threads
                    .iter()
                    .find(|(_, t)| !t.wchan.is_empty())
                    .unwrap_or(&all_threads[0]);
                let wchan = if sample.1.wchan.is_empty() {
                    "sleeping"
                } else {
                    sample.1.wchan.as_str()
                };
                return self.stall(
                    Evidence::Hung,
                    format!(
                        "hung: no CPU, GPU, or I/O for {}s ({} on {}, state {})",
                        quiet.as_secs(),
                        sample.1.name,
                        wchan,
                        sample.1.state
                    ),
                    None,
                );
            }
        }

        // Rule 4: Opaque and flat fallback (`patience = max(floor, 8 * longest_quiet_survived)`).
        if quiet >= patience {
            return self.stall(
                Evidence::Flat,
                format!(
                    "no CPU, GPU, or I/O movement for {}s (patience {}s)",
                    quiet.as_secs(),
                    patience.as_secs()
                ),
                None,
            );
        }

        self.transition(
            State::Quiet,
            None,
            None,
            Some(format!(
                "no CPU, GPU, or I/O use for {}s (checking; patience {}s)",
                quiet.as_secs(),
                patience.as_secs()
            )),
            false,
        )
    }

    fn record_recovered_quiet(&mut self, now: Instant) {
        if let Some(quiet_since) = self.quiet_since.take() {
            let survived = now.saturating_duration_since(quiet_since);
            self.longest_quiet_survived = self.longest_quiet_survived.max(survived);
        }
    }

    fn stall(&mut self, evidence: Evidence, detail: String, waits_on: Option<String>) -> Report {
        self.transition(State::Stalled, waits_on, Some(evidence), Some(detail), false)
    }

    fn transition(
        &mut self,
        state: State,
        waits_on: Option<String>,
        evidence: Option<Evidence>,
        detail: Option<String>,
        busy_without_progress: bool,
    ) -> Report {
        if state != self.state {
            self.state = state;
            self.state_since_ms = unix_now_ms();
        }
        Report {
            state,
            since_ms: self.state_since_ms,
            waits_on,
            evidence,
            detail,
            busy_without_progress,
        }
    }
}

#[cfg(feature = "gpu")]
enum GpuSampleSource {
    Cached(String),
    Direct(crate::gpu::Device, u64),
}

/// Collects OS-level process tree meters, thread states, and optional NVML GPU utilization for a
/// process tree rooted at `leader`. When `scoped_tid` is set (Linux shared multi-lane daemon),
/// samples ONLY that lane's OS thread (`/proc/<pid>/task/<tid>/stat`) plus its assigned GPUs so
/// hang detection is never fooled by sibling GPU lanes or unrelated sidecars (`cl-1415` / RB-4).
pub struct ProcessSampler {
    leader: Birth,
    scoped_tid: Option<u32>,
    used_only: bool,
    #[cfg(feature = "gpu")]
    gpu_devices: Vec<GpuSampleSource>,
}

impl ProcessSampler {
    /// Creates a sampler for `leader` without GPU monitoring.
    pub fn new(leader: Birth) -> Self {
        Self {
            leader,
            scoped_tid: None,
            used_only: false,
            #[cfg(feature = "gpu")]
            gpu_devices: Vec::new(),
        }
    }

    /// Leaves out the time a process waited for a CPU ([`process::used`]): for one that may doze beside a busy computer's work.
    pub fn used_only(mut self) -> Self {
        self.used_only = true;
        self
    }

    /// Creates a sampler for `leader` with NVML GPU monitoring on the given `CUDA_VISIBLE_DEVICES`
    /// entries (indices or UUIDs). Uses the non-blocking background NVML monitor whenever tracked
    /// (`cl-1435`) so a wedged driver never blocks the sampling loop.
    #[cfg(feature = "gpu")]
    pub fn with_gpus(leader: Birth, entries: &[String]) -> Self {
        let gpu_devices = entries
            .iter()
            .filter_map(|entry| {
                if crate::gpu::is_monitored(entry) {
                    Some(GpuSampleSource::Cached(entry.clone()))
                } else {
                    crate::gpu::Device::open(entry)
                        .ok()
                        .map(|dev| GpuSampleSource::Direct(dev, 0u64))
                }
            })
            .collect();
        Self {
            leader,
            scoped_tid: None,
            used_only: false,
            gpu_devices,
        }
    }

    /// Scope CPU/IO and thread-state sampling to a specific OS thread ID (`tid`, Linux `gettid`)
    /// inside `leader` rather than the whole process tree (`cl-1415` / RB-4). Ignored when `tid == 0`.
    pub fn with_tid(mut self, tid: u32) -> Self {
        self.scoped_tid = (tid != 0).then_some(tid);
        self
    }

    /// Sample the current process tree (or scoped lane thread) into an [`Observation`].
    pub fn sample(&mut self, progress: u64) -> Observation {
        let mut obs = Observation {
            progress,
            ..Default::default()
        };

        let leader_state = match self.leader.state() {
            Ok(state) => state,
            Err(_) => process::State::Gone,
        };
        if leader_state == process::State::Gone {
            obs.exited = true;
            return obs;
        }

        if let Some(tid) = self.scoped_tid {
            // Key by `leader.pid` so `GpuObservation::active_for(&pids)` still matches NVML
            // per-PID utilization on this lane's assigned GPU(s), while CPU/IO/thread states
            // reflect strictly this lane's OS thread on Linux.
            let meter = if cfg!(target_os = "linux") {
                process::thread_meter(self.leader.pid, tid)
            } else {
                process::meter(self.leader.pid)
            };
            obs.meters.insert(self.leader.pid, meter);
            if let Some(thread) = process::thread_info(self.leader.pid, tid) {
                obs.threads.insert(self.leader.pid, vec![thread]);
            }
        } else {
            let mut pids = BTreeSet::new();
            pids.insert(self.leader.pid);
            for member in process::group_members(&self.leader) {
                pids.insert(member.pid);
            }
            for desc in process::descendants(self.leader.pid) {
                pids.insert(desc);
            }

            for pid in &pids {
                obs.meters.insert(*pid, if self.used_only { process::used(*pid) } else { process::meter(*pid) });
                let threads = process::threads(*pid);
                if !threads.is_empty() {
                    obs.threads.insert(*pid, threads);
                }
            }
        }

        #[cfg(feature = "gpu")]
        if !self.gpu_devices.is_empty() {
            let mut merged_per_pid: Option<BTreeMap<u32, u32>> = Some(BTreeMap::new());
            let mut max_device_busy: Option<u32> = None;
            let mut driver_fault = false;
            let mut any_sample = false;

            for source in &mut self.gpu_devices {
                let reading = match source {
                    GpuSampleSource::Cached(entry) => {
                        let Some(util) = crate::gpu::cached_utilization(entry) else {
                            continue;
                        };
                        util
                    }
                    GpuSampleSource::Direct(dev, last_ts) => {
                        let reading = dev.process_utilization(*last_ts);
                        *last_ts = reading.last_timestamp_us;
                        reading
                    }
                };
                any_sample = true;
                driver_fault |= reading.driver_fault;
                if let Some(busy) = reading.device_busy_percent {
                    max_device_busy = Some(max_device_busy.map_or(busy, |cur| cur.max(busy)));
                }
                match (&mut merged_per_pid, reading.per_pid) {
                    (Some(dst), Some(src)) => {
                        for (pid, util) in src {
                            let entry = dst.entry(pid).or_insert(0);
                            *entry = (*entry).max(util);
                        }
                    }
                    _ => {
                        // If any assigned GPU does not support per-PID utilization, leave per_pid
                        // as None so GpuObservation::active_for falls back cleanly to device_busy.
                        merged_per_pid = None;
                    }
                }
            }

            if any_sample {
                obs.gpu = Some(GpuObservation {
                    per_pid: merged_per_pid,
                    device_busy_percent: max_device_busy,
                    driver_fault,
                });
            }
        }

        obs
    }
}

/// Quick check whether a bare PID is alive and not stopped (`State::Live`).
pub fn pid_is_live(pid: u32) -> bool {
    Birth::of(pid)
        .and_then(|birth| birth.state())
        .is_ok_and(|state| state == process::State::Live)
}

/// Stateful liveness tracker for a remote/peer PID (used by `varena`'s `OUTSIDE_WAIT` and lock
/// waits where the waiter monitors another Cozy process by PID).
pub struct PidWatcher {
    birth: Option<Birth>,
    sampler: Option<ProcessSampler>,
    tracker: Tracker,
}

impl PidWatcher {
    pub fn new(pid: u32, now: Instant) -> Self {
        let birth = Birth::of(pid).ok();
        let sampler = birth.clone().map(ProcessSampler::new);
        Self {
            birth,
            sampler,
            tracker: Tracker::new(now),
        }
    }

    pub fn with_floor(pid: u32, now: Instant, floor: Duration) -> Self {
        let birth = Birth::of(pid).ok();
        let sampler = birth.clone().map(ProcessSampler::new);
        Self {
            birth,
            sampler,
            tracker: Tracker::with_floor(now, floor),
        }
    }

    /// Sample the watched PID and evaluate its liveness [`Report`].
    pub fn check(&mut self, now: Instant, extra_progress: u64) -> Report {
        let Some(sampler) = &mut self.sampler else {
            let obs = Observation {
                exited: true,
                ..Default::default()
            };
            return self.tracker.observe(&obs, now);
        };
        let obs = sampler.sample(extra_progress);
        self.tracker.observe(&obs, now)
    }

    /// The captured process [`Birth`], if the PID existed when the watcher was created.
    pub fn birth(&self) -> Option<&Birth> {
        self.birth.as_ref()
    }
}

/// Outcome of [`supervise_progressing`].
#[derive(Debug)]
pub enum Supervised {
    Exited(ExitStatus),
    Canceled,
    Stalled(Report),
}

/// Wait for `child` while it progresses on CPU, I/O, or explicit progress, killing it only on
/// cancellation or named stall [`Evidence`] (never on an arbitrary wall-clock deadline).
///
/// `progress` is an optional monotonic counter callback (e.g. bytes read from stdout/stderr);
/// `canceled` is checked on every sample tick.
pub fn supervise_progressing(
    child: &mut Child,
    canceled: Option<&AtomicBool>,
    progress: Option<&dyn Fn() -> u64>,
    floor: Duration,
) -> io::Result<Supervised> {
    let birth = match Birth::of(child.id()).map_err(io::Error::from) {
        Ok(birth) => birth,
        Err(error) if process::gone(&error) => return child.wait().map(Supervised::Exited),
        Err(error) => return Err(error),
    };
    let Some(exact) = Exact::open(&birth)? else {
        return child.wait().map(Supervised::Exited);
    };

    let mut sampler = ProcessSampler::new(birth);
    let mut tracker = Tracker::with_floor(Instant::now(), floor);
    // Prime the baseline sample before entering the loop.
    let initial_progress = progress.map_or(0, |f| f());
    let initial_obs = sampler.sample(initial_progress);
    let _ = tracker.observe(&initial_obs, Instant::now());

    while !exact.wait_for(SAMPLE_INTERVAL)? {
        if canceled.is_some_and(|flag| flag.load(Ordering::Acquire)) {
            let _ = exact.kill();
            let _ = child.wait();
            return Ok(Supervised::Canceled);
        }
        let current_progress = progress.map_or(0, |f| f());
        let obs = sampler.sample(current_progress);
        let report = tracker.observe(&obs, Instant::now());
        if report.is_stalled() {
            if report.evidence == Some(Evidence::Exited) {
                return child.wait().map(Supervised::Exited);
            }
            let _ = exact.kill();
            let _ = child.wait();
            return Ok(Supervised::Stalled(report));
        }
    }

    child.wait().map(Supervised::Exited)
}

fn unix_now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as i64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn advancing_cpu_io_gpu_reports_working_and_never_stalls() {
        let t0 = Instant::now();
        let mut tracker = Tracker::with_floor(t0, Duration::from_secs(10))
            .with_busy_without_progress_after(Duration::from_secs(5));

        // Seed baseline
        let mut obs = Observation {
            meters: BTreeMap::from([(100, Some((10_000_000, 1024)))]),
            ..Default::default()
        };
        let _ = tracker.observe(&obs, t0);

        // Advancing CPU -> Working
        obs.meters.insert(100, Some((500_000_000, 1024)));
        let r1 = tracker.observe(&obs, t0 + Duration::from_secs(2));
        assert_eq!(r1.state, State::Working);
        assert!(r1.is_live());
        assert!(!r1.busy_without_progress);

        // Advancing I/O with constant CPU -> Working
        obs.meters.insert(100, Some((500_000_000, 8192)));
        let r2 = tracker.observe(&obs, t0 + Duration::from_secs(4));
        assert_eq!(r2.state, State::Working);
        assert!(r2.is_live());

        // Advancing GPU (per-PID match) with constant CPU & IO -> Working + busy_without_progress
        obs.gpu = Some(GpuObservation {
            per_pid: Some(BTreeMap::from([(100, 85)])),
            device_busy_percent: Some(85),
            driver_fault: false,
        });
        let r3 = tracker.observe(&obs, t0 + Duration::from_secs(8));
        assert_eq!(r3.state, State::Working);
        assert!(r3.busy_without_progress);
        assert!(r3.is_live());

        // Explicit progress advances -> Moving, clears busy_without_progress
        obs.progress = 1;
        let r4 = tracker.observe(&obs, t0 + Duration::from_secs(10));
        assert_eq!(r4.state, State::Moving);
        assert!(!r4.busy_without_progress);
    }

    #[test]
    fn quiet_stalled_process_reports_flat_after_adaptive_patience() {
        let t0 = Instant::now();
        let mut tracker = Tracker::with_floor(t0, Duration::from_secs(10));

        let mut obs = Observation {
            meters: BTreeMap::from([(200, Some((100_000_000, 4096)))]),
            ..Default::default()
        };
        let _ = tracker.observe(&obs, t0);

        // Survive a 5s quiet period then move again -> patience becomes max(10s, 8*5s) = 40s
        let r_quiet = tracker.observe(&obs, t0 + Duration::from_secs(1));
        assert_eq!(r_quiet.state, State::Quiet);
        let r_quiet2 = tracker.observe(&obs, t0 + Duration::from_secs(6));
        assert_eq!(r_quiet2.state, State::Quiet);

        // Moves after 5s quiet (from t0+1 to t0+6)
        obs.meters.insert(200, Some((900_000_000, 4096)));
        let r_move = tracker.observe(&obs, t0 + Duration::from_secs(6));
        assert_eq!(r_move.state, State::Working);
        assert_eq!(tracker.longest_quiet_survived(), Duration::from_secs(5));
        assert_eq!(tracker.patience(), Duration::from_secs(40));

        // Now go completely quiet: at +30s still Quiet, at +41s Stalled(Flat)
        let r_q1 = tracker.observe(&obs, t0 + Duration::from_secs(7));
        assert_eq!(r_q1.state, State::Quiet);
        let r_q2 = tracker.observe(&obs, t0 + Duration::from_secs(37));
        assert_eq!(r_q2.state, State::Quiet);
        let r_stall = tracker.observe(&obs, t0 + Duration::from_secs(47));
        assert_eq!(r_stall.state, State::Stalled);
        assert_eq!(r_stall.evidence, Some(Evidence::Flat));
    }

    #[test]
    fn nvml_not_supported_and_container_pid_mismatch_fallback_safely() {
        // Case 1: NVML returns NotSupported -> per_pid is None; fallback to device_busy_percent.
        let unsupported_busy = GpuObservation {
            per_pid: None,
            device_busy_percent: Some(64),
            driver_fault: false,
        };
        assert_eq!(
            unsupported_busy.active_for(&[42]),
            GpuActivity::Active {
                used_fallback: true,
                busy_percent: 64
            }
        );

        let unsupported_idle = GpuObservation {
            per_pid: None,
            device_busy_percent: Some(0),
            driver_fault: false,
        };
        assert_eq!(
            unsupported_idle.active_for(&[42]),
            GpuActivity::Idle {
                used_fallback: true
            }
        );

        // Case 2: Container PID namespace mismatch (NVML reports host PID 99999, subject is PID 42).
        let container_mismatch = GpuObservation {
            per_pid: Some(BTreeMap::from([(99999, 92)])),
            device_busy_percent: Some(92),
            driver_fault: false,
        };
        assert_eq!(
            container_mismatch.active_for(&[42]),
            GpuActivity::Active {
                used_fallback: true,
                busy_percent: 92
            }
        );

        // Case 3: PID matches directly with 0% util even while another PID is busy -> Idle (no fallback!).
        let matched_idle = GpuObservation {
            per_pid: Some(BTreeMap::from([(42, 0), (99, 95)])),
            device_busy_percent: Some(95),
            driver_fault: false,
        };
        assert_eq!(
            matched_idle.active_for(&[42]),
            GpuActivity::Idle {
                used_fallback: false
            }
        );

        // Verify Tracker keeps a subject Working when NVML per_pid is None and device_busy > 0,
        // and stalls it as Flat when device_busy drops to 0.
        let t0 = Instant::now();
        let mut tracker = Tracker::with_floor(t0, Duration::from_secs(5));
        let mut obs = Observation {
            meters: BTreeMap::from([(42, Some((10_000_000, 0)))]),
            gpu: Some(unsupported_busy),
            ..Default::default()
        };
        let r1 = tracker.observe(&obs, t0 + Duration::from_secs(1));
        assert_eq!(r1.state, State::Working);

        obs.gpu = Some(unsupported_idle);
        let r2 = tracker.observe(&obs, t0 + Duration::from_secs(2));
        assert_eq!(r2.state, State::Quiet);
        let r3 = tracker.observe(&obs, t0 + Duration::from_secs(8));
        assert_eq!(r3.state, State::Stalled);
        assert_eq!(r3.evidence, Some(Evidence::Flat));
    }

    #[test]
    fn rule3_stopped_threads_and_rule2_deadlock_detected() {
        let t0 = Instant::now();
        let mut tracker = Tracker::with_floor(t0, Duration::from_secs(60));
        let obs = Observation {
            meters: BTreeMap::from([(300, Some((10_000_000, 0)))]),
            threads: BTreeMap::from([(
                300,
                vec![Thread {
                    tid: 300,
                    name: "worker".into(),
                    state: 'T',
                    wchan: "do_signal_stop".into(),
                }],
            )]),
            ..Default::default()
        };
        let r1 = tracker.observe(&obs, t0 + Duration::from_secs(1));
        assert_eq!(r1.state, State::Quiet);
        let r2 = tracker.observe(&obs, t0 + Duration::from_secs(2));
        assert_eq!(r2.state, State::Stalled);
        assert_eq!(r2.evidence, Some(Evidence::Hung));

        let mut dl_tracker = Tracker::new(t0);
        let dl_obs = Observation {
            deadlock: Some("wait cycle between pid 10 and pid 20".into()),
            ..Default::default()
        };
        let r_dl = dl_tracker.observe(&dl_obs, t0);
        assert_eq!(r_dl.state, State::Stalled);
        assert_eq!(r_dl.evidence, Some(Evidence::Deadlock));
    }

    #[test]
    fn sustained_busy_without_progress_auto_kills_after_limit_and_resets_on_progress() {
        // Owner decision (2026-12-18, cl-1435): warn at 30 s, auto-kill at configured ceiling
        // (default 240 s), and reset cleanly whenever real progress arrives before the ceiling.
        let t0 = Instant::now();
        let mut tracker = Tracker::with_floor(t0, Duration::from_secs(60))
            .with_busy_without_progress_after(Duration::from_secs(30))
            .with_busy_without_progress_kill_after(DEFAULT_BUSY_WITHOUT_PROGRESS_KILL_AFTER);

        let mut obs = Observation {
            meters: BTreeMap::from([(1414, Some((10_000_000, 0)))]),
            gpu: Some(GpuObservation {
                per_pid: Some(BTreeMap::from([(1414, 100)])),
                device_busy_percent: Some(100),
                driver_fault: false,
            }),
            ..Default::default()
        };
        let _ = tracker.observe(&obs, t0);

        // Start spinning at t = 1s (simulating wedged NCCL collective on GPU at 100%).
        let r_start = tracker.observe(&obs, t0 + Duration::from_secs(1));
        assert_eq!(r_start.state, State::Working);
        assert!(!r_start.busy_without_progress);

        // At 31s (30s without progress): warning fires, still alive.
        let r_warn = tracker.observe(&obs, t0 + Duration::from_secs(31));
        assert_eq!(r_warn.state, State::Working);
        assert!(r_warn.busy_without_progress);
        assert!(r_warn.is_live());

        // Legitimate slow step completes at 120s (well below 240s) -> Moving, resets clock!
        obs.progress = 1;
        let r_prog = tracker.observe(&obs, t0 + Duration::from_secs(120));
        assert_eq!(r_prog.state, State::Moving);
        assert!(!r_prog.busy_without_progress);

        // Now spin with zero progress starting at t = 121s.
        let r_spin = tracker.observe(&obs, t0 + Duration::from_secs(121));
        assert_eq!(r_spin.state, State::Working);
        assert!(!r_spin.busy_without_progress);

        // At 121 + 239 = 360s: still alive (warning active).
        let r_before_kill = tracker.observe(&obs, t0 + Duration::from_secs(360));
        assert_eq!(r_before_kill.state, State::Working);
        assert!(r_before_kill.busy_without_progress);

        // At 121 + 240 = 361s: auto-kill trips with Evidence::BusyWithoutProgress!
        let r_kill = tracker.observe(&obs, t0 + Duration::from_secs(361));
        assert_eq!(r_kill.state, State::Stalled);
        assert_eq!(r_kill.evidence, Some(Evidence::BusyWithoutProgress));
        assert!(r_kill.busy_without_progress);
        assert!(
            r_kill.summary().contains("Killed after 240s with no progress"),
            "unexpected summary: {}",
            r_kill.summary()
        );
    }
}
