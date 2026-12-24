//! Zero-overhead cooperative step-boundary yield gate for Tier 2 VMM slab suspend/resume
//! (`xs-262`).
//!
//! Between denoising step `i` and step `i + 1`, a long-running Strassen diffusion pipeline holds
//! only its compact persistent latents (`~50–200 MiB`) while tens of GiB of DiT weights live in
//! `varena` VMM slabs backed by the per-machine pinned host-RAM weight pool.
//!
//! [`StepYieldGate`] coordinates preemption by an interactive request (e.g. `Expand prompt` /
//! `qwen4/ask`) with:
//! - **0 ns steady-state fast path:** a single lock-free `AtomicBool::load(Ordering::Acquire)`
//!   when no yield is requested (zero mutexes, zero allocations, zero syscalls).
//! - **Automatic request coalescing:** multiple concurrent interactive requesters share ONE
//!   suspend/resume window via a reference-counted [`YieldHandle`] (with automatic RAII release on
//!   `Drop` so panics or early returns can never strand a paused worker).
//! - **Liveness & cancellation safety:** [`StepYieldLoopGuard`] wakes any waiting requester with
//!   [`YieldWaitOutcome::Completed`] when the denoising loop finishes or aborts before another step
//!   boundary; cancelling via [`StepYieldGate::cancel`] wakes a paused worker immediately and skips
//!   `on_resume` (avoiding wasted PCIe weight reloads for cancelled runs).

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::exec::graph::DType;
use crate::exec::ulysses::UlyssesRankConfig;
use crate::v1::engine::ProcessGroup;
use crate::{Error, Result};

const ELASTIC_STEP_STATE_MAGIC: [u8; 4] = *b"ELST";
const ELASTIC_STEP_STATE_VERSION: u32 = 1;

/// Well-known host resource key supplying [`ElasticJoinContext`] on a follower rank joining an
/// active multi-GPU gang mid-run (`cr-468`).
pub const ELASTIC_JOIN_RESOURCE_KEY: &str = "__strassen_elastic_join";

/// Mid-run elastic expansion join metadata attached to a newly joining follower rank (`cr-468`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ElasticJoinContext {
    /// Last step completed by the existing gang before expansion (joiner resumes at `completed_step + 1`).
    pub completed_step: usize,
    /// Fenced scheduler `reconfig_epoch` to acknowledge once `ElasticStepState` handoff completes.
    pub reconfig_epoch: u64,
}

/// Committed elastic gang membership transition delivered at a step boundary (`cr-468`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReconfigPlan {
    pub reconfig_epoch: u64,
    pub new_rank: usize,
    pub new_world_size: usize,
    pub target_comm_id: Option<u64>,
    pub target_comm_gen: Option<u64>,
    pub detach: bool,
}
impl ReconfigPlan {
    #[inline]
    pub fn target_ulysses_rank(&self) -> UlyssesRankConfig {
        if self.detach || self.new_world_size <= 1 { UlyssesRankConfig::single() }
        else { UlyssesRankConfig { rank: self.new_rank, world_size: self.new_world_size } }
    }
}

/// Pending step-boundary elastic reconfiguration returned before swapping `ProcessGroup` (`cr-468`).
#[derive(Debug, Clone)]
pub struct PendingElasticReconfig {
    pub step_idx: usize,
    pub plan: ReconfigPlan,
    pub new_process_group: Option<Arc<ProcessGroup>>,
}

/// Outcome of checking / applying an elastic gang reconfiguration at a step boundary (`cr-468`).
#[derive(Debug, Clone)]
pub enum StepReconfigOutcome {
    Unchanged,
    Detached { step_idx: usize, reconfig_epoch: u64 },
    Reconfigured { step_idx: usize, plan: ReconfigPlan, new_process_group: Option<Arc<ProcessGroup>>, expanded: bool },
}

/// Raw latent tensor slice carried inside [`ElasticStepState`] (`cr-468`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ElasticTensorBlob {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: DType,
    pub bytes: Vec<u8>,
}

/// Compact step-boundary checkpoint serialized by rank 0 and broadcast to joining ranks on
/// elastic gang expansion (`W -> W'`, `W' > W`, `cr-468`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ElasticStepState {
    pub step_idx: usize,
    pub total_steps: usize,
    pub latents: Vec<ElasticTensorBlob>,
    pub model_meta: Vec<u8>,
}

#[derive(Serialize, Deserialize)]
struct ElasticStepStateHeader {
    step_idx: usize,
    total_steps: usize,
    latents: Vec<(String, Vec<usize>, DType, usize)>,
    model_meta_len: usize,
}

impl ElasticStepState {
    fn checked_tensor_bytes(name: &str, shape: &[usize], dtype: DType) -> Result<usize> {
        shape
            .iter()
            .try_fold(dtype.byte_size(), |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| Error::Config(format!("ElasticStepState tensor '{name}' shape {shape:?} overflows usize")))
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let mut latents_hdr = Vec::with_capacity(self.latents.len());
        let mut raw_len = self.model_meta.len();
        for blob in &self.latents {
            let expected = Self::checked_tensor_bytes(&blob.name, &blob.shape, blob.dtype)?;
            if blob.bytes.len() != expected {
                return Err(Error::Config(format!("ElasticStepState '{}' len {} != expected {expected}", blob.name, blob.bytes.len())));
            }
            raw_len = raw_len.checked_add(blob.bytes.len()).ok_or_else(|| Error::Config("ElasticStepState payload overflow".into()))?;
            latents_hdr.push((blob.name.clone(), blob.shape.clone(), blob.dtype, blob.bytes.len()));
        }
        let hdr_bytes = serde_json::to_vec(&ElasticStepStateHeader {
            step_idx: self.step_idx, total_steps: self.total_steps, latents: latents_hdr, model_meta_len: self.model_meta.len(),
        })?;
        let hdr_len = u32::try_from(hdr_bytes.len()).map_err(|_| Error::Config("ElasticStepState header exceeds u32::MAX".into()))?;
        let mut out = Vec::with_capacity(12 + hdr_bytes.len() + raw_len);
        out.extend_from_slice(&ELASTIC_STEP_STATE_MAGIC);
        out.extend_from_slice(&ELASTIC_STEP_STATE_VERSION.to_le_bytes());
        out.extend_from_slice(&hdr_len.to_le_bytes());
        out.extend_from_slice(&hdr_bytes);
        for blob in &self.latents { out.extend_from_slice(&blob.bytes); }
        out.extend_from_slice(&self.model_meta);
        Ok(out)
    }

    pub fn from_bytes(raw: &[u8]) -> Result<Self> {
        if raw.len() < 12 || raw[0..4] != ELASTIC_STEP_STATE_MAGIC {
            return Err(Error::Config("ElasticStepState invalid header/magic".into()));
        }
        let ver = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]);
        if ver != ELASTIC_STEP_STATE_VERSION { return Err(Error::Config(format!("ElasticStepState unsupported version {ver}"))); }
        let hdr_len = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize;
        let hdr_end = 12usize.checked_add(hdr_len).filter(|&e| e <= raw.len()).ok_or_else(|| Error::Config("ElasticStepState truncated header".into()))?;
        let hdr: ElasticStepStateHeader = serde_json::from_slice(&raw[12..hdr_end])?;
        let mut cur = hdr_end;
        let mut latents = Vec::with_capacity(hdr.latents.len());
        for (name, shape, dtype, byte_len) in hdr.latents {
            let expected = Self::checked_tensor_bytes(&name, &shape, dtype)?;
            if byte_len != expected { return Err(Error::Config(format!("ElasticStepState '{name}' declared {byte_len} != {expected}"))); }
            let end = cur.checked_add(byte_len).filter(|&e| e <= raw.len()).ok_or_else(|| Error::Config(format!("ElasticStepState truncated tensor '{name}'")))?;
            latents.push(ElasticTensorBlob { name, shape, dtype, bytes: raw[cur..end].to_vec() });
            cur = end;
        }
        let meta_end = cur.checked_add(hdr.model_meta_len).filter(|&e| e == raw.len()).ok_or_else(|| Error::Config("ElasticStepState truncated/trailing model_meta".into()))?;
        Ok(Self { step_idx: hdr.step_idx, total_steps: hdr.total_steps, latents, model_meta: raw[cur..meta_end].to_vec() })
    }
}

/// Outcome of waiting for a running Strassen pipeline to suspend at a step boundary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum YieldWaitOutcome {
    /// Worker completed `on_suspend` after `step_idx` and is now paused with `freed_vram_bytes`
    /// reclaimed until every live [`YieldHandle`] is released or dropped.
    Yielded {
        step_idx: usize,
        freed_vram_bytes: u64,
    },
    /// Worker is currently in a non-yieldable phase (`PeakDecode` / final step, `cl-1443`) and
    /// immediately refused yielding with an estimated remaining duration `eta_ms`.
    NotYieldable {
        reason: String,
        eta_ms: u64,
    },
    /// Worker finished or exited its denoising loop before reaching another yieldable step
    /// boundary (e.g. it was already on its final step), so the GPU is releasing naturally.
    Completed,
    /// The yield gate or underlying run was cancelled before yielding.
    Cancelled,
}

/// Outcome of waiting for Step 2 (`GangStepStopped`) in the Option B 8-step cross-process
/// gang preemption handshake (`cl-1445`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CrossProcessStopOutcome {
    Stopped { step_idx: usize },
    NotYieldable { reason: String, eta_ms: u64 },
    Completed,
    Cancelled,
}

/// Outcome of Step 3 (`YieldLenderVram` -> `AckYielded`) on the lending rank (`cl-1445`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CrossProcessYieldOutcome {
    Yielded { step_idx: usize, freed_vram_bytes: u64 },
    Failed { error: String },
    Cancelled,
}

/// Outcome of Step 6 (`RestoreLender` -> `LenderRestored`) on the lending rank (`cl-1445`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CrossProcessRestoreOutcome {
    Restored,
    Failed { error: String },
    Cancelled,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RoundOutcome {
    Resumed,
    Cancelled,
}

#[derive(Debug, Clone)]
enum CrossProcessPhase {
    Idle,
    StopRequested { pause_epoch: u64, is_lender: bool },
    StoppedAtStep { pause_epoch: u64, step_idx: usize, is_lender: bool },
    YieldVramRequested { pause_epoch: u64, step_idx: usize },
    Yielded { pause_epoch: u64, step_idx: usize, freed_vram_bytes: u64 },
    YieldFailed { pause_epoch: u64, error: String },
    RestoreRequested { pause_epoch: u64, step_idx: usize },
    Restored { pause_epoch: u64, step_idx: usize },
    RestoreFailed { pause_epoch: u64, error: String },
    Resumed { pause_epoch: u64 },
    ReconfigCommitted {
        pause_epoch: u64,
        plan: ReconfigPlan,
        new_process_group: Option<Arc<ProcessGroup>>,
    },
}

/// Snapshot of [`StepYieldGate`] telemetry & coordination state.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StepYieldStats {
    /// Cumulative number of step-boundary suspend cycles completed on this gate.
    pub yield_count: u64,
    /// Number of currently live [`YieldHandle`] leases requesting or holding a yield window.
    pub pending_requests: usize,
    /// `true` while the worker is paused inside a yield window.
    pub is_yielded: bool,
    /// `true` if [`StepYieldGate::cancel`] has been triggered.
    pub is_cancelled: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WorkerPhase {
    Running,
    Suspending,
    Yielded {
        step_idx: usize,
        freed_vram_bytes: u64,
    },
    Resuming,
    Finished,
}

struct YieldState {
    phase: WorkerPhase,
    pending_requests: usize,
    cancelled: bool,
    yield_count: u64,
    active_loops: usize,
    /// Immediate non-yieldable phase declaration (`cl-1443`): when `Some((reason, eta_ms))`,
    /// waiters immediately receive `NotYieldable` instead of blocking for a watchdog timeout.
    not_yieldable: Option<(String, u64)>,
    /// Optional single-rank flush target (`cl-1443`): when `Some(rank)`, only that rank unmaps
    /// and remaps VRAM while peers stay 100% hot.
    target_rank: Option<usize>,
    /// Multi-rank gang coordination fields (only used when `world_size > 1`, `xs-262`).
    gang_round: u64,
    gang_arrived: usize,
    gang_should_yield: bool,
    gang_suspended: usize,
    gang_freed_bytes: u64,
    gang_resumed: usize,
    /// Per-round committed outcomes (`cl-1443` / `cl-1445` P0 fix): separated from `active_loops`
    /// drop state so a rank exiting normally after resume commit can never clobber peer wakeups.
    committed_rounds: BTreeMap<u64, RoundOutcome>,
    /// Cross-process 8-step gang preemption state (`cl-1445`, Option B per-GPU worker).
    cross_process: CrossProcessPhase,
    /// Optional direct step-boundary elastic reconfiguration queued on this gate (`cr-468`).
    pending_reconfig: Option<(ReconfigPlan, Option<Arc<ProcessGroup>>)>,
    /// Applied elastic reconfiguration receipts `(reconfig_epoch -> (step_idx, new_world_size))`.
    reconfig_resumed: BTreeMap<u64, (usize, usize)>,
}

/// Lock-free-fast-path step-boundary yield gate coordinating Tier 2 `varena` VMM slab
/// suspend/resume between a Strassen denoising loop and interactive preemption requesters.
///
/// Supports both single-GPU (`world_size == 1`, 0 ns atomic fast path) and multi-GPU Ulysses
/// gangs (`StepYieldGate::new_gang(world_size)`), where all ranks reach consensus at the exact
/// same completed step boundary before suspending together (`xs-262`, Owner decision 2026-12-18).
pub struct StepYieldGate {
    world_size: AtomicUsize,
    yield_requested: AtomicBool,
    state: Mutex<YieldState>,
    cv: Condvar,
}

impl std::fmt::Debug for StepYieldGate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = self.stats();
        f.debug_struct("StepYieldGate")
            .field("yield_requested", &self.is_yield_requested())
            .field("yield_count", &s.yield_count)
            .field("pending_requests", &s.pending_requests)
            .field("is_yielded", &s.is_yielded)
            .field("is_cancelled", &s.is_cancelled)
            .finish()
    }
}

impl Default for StepYieldGate {
    fn default() -> Self {
        Self::new()
    }
}

impl StepYieldGate {
    /// Construct a fresh single-GPU [`StepYieldGate`] in the unrequested `Running` state.
    pub fn new() -> Self {
        Self::with_world_size(1)
    }

    /// Construct a fresh [`StepYieldGate`] coordinating `world_size` lockstep ranks (`>= 1`).
    pub fn with_world_size(world_size: usize) -> Self {
        Self {
            world_size: AtomicUsize::new(world_size.max(1)),
            yield_requested: AtomicBool::new(false),
            state: Mutex::new(YieldState {
                phase: WorkerPhase::Running,
                pending_requests: 0,
                cancelled: false,
                yield_count: 0,
                active_loops: 0,
                not_yieldable: None,
                target_rank: None,
                gang_round: 0,
                gang_arrived: 0,
                gang_should_yield: false,
                gang_suspended: 0,
                gang_freed_bytes: 0,
                gang_resumed: 0,
                committed_rounds: BTreeMap::new(),
                cross_process: CrossProcessPhase::Idle,
                pending_reconfig: None,
                reconfig_resumed: BTreeMap::new(),
            }),
            cv: Condvar::new(),
        }
    }

    /// Construct an `Arc<StepYieldGate>` ready to share between the scheduler and a pipeline.
    pub fn new_arc() -> Arc<Self> {
        Arc::new(Self::new())
    }

    /// Construct an `Arc<StepYieldGate>` for a `world_size`-rank multi-GPU Ulysses gang.
    pub fn new_gang(world_size: usize) -> Arc<Self> {
        Arc::new(Self::with_world_size(world_size))
    }

    /// Number of lockstep ranks currently coordinated by this gate (`1` for single-GPU).
    #[inline]
    pub fn world_size(&self) -> usize {
        self.world_size.load(Ordering::Acquire)
    }

    /// Scoped RAII helper that elevates this gate to `world_size` lockstep ranks ONLY while a
    /// multi-GPU gang loop is actively running, restoring the previous `world_size` on drop.
    ///
    /// Keeps the 0-ns `AtomicBool` fast path for single-GPU runs and single-rank fallbacks while
    /// preventing Step-0 deadlocks when a multi-GPU invoke runs single-rank stages.
    pub fn bind_gang(self: &Arc<Self>, world_size: usize) -> StepYieldGangGuard {
        let target = world_size.max(1);
        let prev_world_size = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let prev = self.world_size.swap(target, Ordering::AcqRel);
            state.gang_round = 0;
            state.gang_arrived = 0;
            state.gang_should_yield = false;
            state.gang_suspended = 0;
            state.gang_freed_bytes = 0;
            state.gang_resumed = 0;
            state.committed_rounds.clear();
            if state.phase == WorkerPhase::Finished && !state.cancelled && state.active_loops == 0 {
                state.phase = WorkerPhase::Running;
            }
            self.cv.notify_all();
            prev
        };
        StepYieldGangGuard {
            gate: Arc::clone(self),
            prev_world_size,
        }
    }

    /// Configure single-rank flush target (`target_rank = Some(r)`) for in-process gang runs
    /// (`cl-1443`): only rank `r` invokes `on_suspend` / `on_resume`; peer ranks keep all weights
    /// warm in VRAM.
    pub fn set_target_rank(&self, target_rank: Option<usize>) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.target_rank = target_rank;
    }

    /// Declare that this pipeline has entered a non-yieldable phase (e.g. `StagePhase::PeakDecode`
    /// or final step), immediately waking any waiting yield/suspend requester with `NotYieldable`
    /// and `eta_ms` (`cl-1443`, zero 15s watchdog thrash).
    pub fn mark_not_yieldable(&self, reason: impl Into<String>, eta_ms: u64) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.not_yieldable = Some((reason.into(), eta_ms));
        self.cv.notify_all();
    }

    /// Clear any active non-yieldable phase declaration when re-entering a yieldable denoise loop.
    pub fn clear_not_yieldable(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.not_yieldable = None;
    }

    /// Option B cross-process Step 1 (`cl-1445`): ask this per-GPU worker to pause at its next
    /// step boundary for `pause_epoch`, recording whether this GPU is the designated `lending_gpu`.
    pub fn request_cross_process_suspend(
        &self,
        pause_epoch: u64,
        is_lender: bool,
    ) -> CrossProcessStopOutcome {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.cancelled {
            return CrossProcessStopOutcome::Cancelled;
        }
        if let Some((ref reason, eta_ms)) = state.not_yieldable {
            return CrossProcessStopOutcome::NotYieldable {
                reason: reason.clone(),
                eta_ms,
            };
        }
        if state.phase == WorkerPhase::Finished {
            return CrossProcessStopOutcome::Completed;
        }
        state.cross_process = CrossProcessPhase::StopRequested {
            pause_epoch,
            is_lender,
        };
        self.yield_requested.store(true, Ordering::Release);
        self.cv.notify_all();

        loop {
            if state.cancelled {
                return CrossProcessStopOutcome::Cancelled;
            }
            if let Some((reason, eta_ms)) = state.not_yieldable.clone() {
                if matches!(
                    state.cross_process,
                    CrossProcessPhase::StopRequested {
                        pause_epoch: ep,
                        ..
                    } if ep == pause_epoch
                ) {
                    state.cross_process = CrossProcessPhase::Idle;
                    self.yield_requested.store(
                        state.pending_requests > 0 || state.pending_reconfig.is_some(),
                        Ordering::Release,
                    );
                    return CrossProcessStopOutcome::NotYieldable { reason, eta_ms };
                }
            }
            match &state.cross_process {
                CrossProcessPhase::StoppedAtStep {
                    pause_epoch: ep,
                    step_idx,
                    ..
                } if *ep == pause_epoch => {
                    return CrossProcessStopOutcome::Stopped {
                        step_idx: *step_idx,
                    };
                }
                CrossProcessPhase::Resumed { pause_epoch: ep } if *ep == pause_epoch => {
                    return CrossProcessStopOutcome::Cancelled;
                }
                CrossProcessPhase::Idle => return CrossProcessStopOutcome::Cancelled,
                _ if state.phase == WorkerPhase::Finished => {
                    return CrossProcessStopOutcome::Completed;
                }
                _ => {
                    state = self.cv.wait(state).unwrap_or_else(|e| e.into_inner());
                }
            }
        }
    }

    /// Option B cross-process Step 3 (`cl-1445`): ONLY on `lending_gpu`, after ALL ranks confirmed
    /// the exact same `step_idx`, trigger `on_suspend` (VMM unmap + scratch trim) and wait for its
    /// reclaimed byte count.
    pub fn trigger_cross_process_lender_yield(
        &self,
        pause_epoch: u64,
    ) -> CrossProcessYieldOutcome {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.cancelled {
            return CrossProcessYieldOutcome::Cancelled;
        }
        match &state.cross_process {
            CrossProcessPhase::StoppedAtStep {
                pause_epoch: ep,
                step_idx,
                is_lender: true,
            } if *ep == pause_epoch => {
                let step_idx = *step_idx;
                state.cross_process = CrossProcessPhase::YieldVramRequested {
                    pause_epoch,
                    step_idx,
                };
                self.cv.notify_all();
            }
            CrossProcessPhase::Yielded {
                pause_epoch: ep,
                step_idx,
                freed_vram_bytes,
            } if *ep == pause_epoch => {
                return CrossProcessYieldOutcome::Yielded {
                    step_idx: *step_idx,
                    freed_vram_bytes: *freed_vram_bytes,
                };
            }
            _ => return CrossProcessYieldOutcome::Cancelled,
        }
        loop {
            if state.cancelled {
                return CrossProcessYieldOutcome::Cancelled;
            }
            match &state.cross_process {
                CrossProcessPhase::Yielded {
                    pause_epoch: ep,
                    step_idx,
                    freed_vram_bytes,
                } if *ep == pause_epoch => {
                    return CrossProcessYieldOutcome::Yielded {
                        step_idx: *step_idx,
                        freed_vram_bytes: *freed_vram_bytes,
                    };
                }
                CrossProcessPhase::YieldFailed {
                    pause_epoch: ep,
                    error,
                } if *ep == pause_epoch => {
                    return CrossProcessYieldOutcome::Failed {
                        error: error.clone(),
                    };
                }
                CrossProcessPhase::Idle | CrossProcessPhase::Resumed { .. } => {
                    return CrossProcessYieldOutcome::Cancelled;
                }
                _ if state.phase == WorkerPhase::Finished => {
                    return CrossProcessYieldOutcome::Cancelled;
                }
                _ => {
                    state = self.cv.wait(state).unwrap_or_else(|e| e.into_inner());
                }
            }
        }
    }

    /// Option B cross-process Step 6 (`cl-1445`): ONLY on `lending_gpu`, after interactive borrower
    /// drains, trigger `on_resume` (VMM remap) and wait for restoration confirmation BEFORE any
    /// peer rank receives `ResumeGang`.
    pub fn trigger_cross_process_lender_restore(
        &self,
        pause_epoch: u64,
    ) -> CrossProcessRestoreOutcome {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.cancelled {
            return CrossProcessRestoreOutcome::Cancelled;
        }
        match &state.cross_process {
            CrossProcessPhase::Yielded {
                pause_epoch: ep,
                step_idx,
                ..
            } if *ep == pause_epoch => {
                let step_idx = *step_idx;
                state.cross_process = CrossProcessPhase::RestoreRequested {
                    pause_epoch,
                    step_idx,
                };
                self.cv.notify_all();
            }
            CrossProcessPhase::Restored {
                pause_epoch: ep, ..
            } if *ep == pause_epoch => {
                return CrossProcessRestoreOutcome::Restored;
            }
            _ => return CrossProcessRestoreOutcome::Cancelled,
        }
        loop {
            if state.cancelled {
                return CrossProcessRestoreOutcome::Cancelled;
            }
            match &state.cross_process {
                CrossProcessPhase::Restored {
                    pause_epoch: ep, ..
                } if *ep == pause_epoch => {
                    return CrossProcessRestoreOutcome::Restored;
                }
                CrossProcessPhase::RestoreFailed {
                    pause_epoch: ep,
                    error,
                } if *ep == pause_epoch => {
                    return CrossProcessRestoreOutcome::Failed {
                        error: error.clone(),
                    };
                }
                CrossProcessPhase::Idle | CrossProcessPhase::Resumed { .. } => {
                    return CrossProcessRestoreOutcome::Cancelled;
                }
                _ if state.phase == WorkerPhase::Finished => {
                    return CrossProcessRestoreOutcome::Cancelled;
                }
                _ => {
                    state = self.cv.wait(state).unwrap_or_else(|e| e.into_inner());
                }
            }
        }
    }

    /// Option B cross-process Step 7 (`cl-1445`): commit `ResumeGang` for `pause_epoch` and wake
    /// the paused worker to continue at `step_idx + 1`. Stale `pause_epoch` values are ignored.
    pub fn commit_cross_process_resume(&self, pause_epoch: u64) -> bool {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let matches_epoch = matches!(
            &state.cross_process,
            CrossProcessPhase::StopRequested { pause_epoch: ep, .. }
                | CrossProcessPhase::StoppedAtStep { pause_epoch: ep, .. }
                | CrossProcessPhase::Yielded { pause_epoch: ep, .. }
                | CrossProcessPhase::Restored { pause_epoch: ep, .. }
                if *ep == pause_epoch
        );
        if !matches_epoch {
            return false;
        }
        state.cross_process = CrossProcessPhase::Resumed { pause_epoch };
        state
            .committed_rounds
            .insert(pause_epoch, RoundOutcome::Resumed);
        self.yield_requested
            .store(state.pending_requests > 0 || state.pending_reconfig.is_some(), Ordering::Release);
        self.cv.notify_all();
        true
    }

    /// Queue a direct step-boundary elastic reconfiguration on this gate (`cr-468`).
    ///
    /// Arms `yield_requested` so the next step boundary consumes `(plan, new_process_group)` cleanly.
    pub fn schedule_reconfig(
        &self,
        plan: ReconfigPlan,
        new_process_group: Option<Arc<ProcessGroup>>,
    ) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.cancelled {
            return;
        }
        state.pending_reconfig = Some((plan, new_process_group));
        self.yield_requested.store(true, Ordering::Release);
        self.cv.notify_all();
    }

    /// Option B cross-process elastic reconfiguration commit (`cr-468`): wakes a rank paused at
    /// `StoppedAtStep { pause_epoch }` when `plan.reconfig_epoch == pause_epoch`. Rejects stale
    /// epochs unconditionally (returning `false`).
    pub fn commit_cross_process_reconfig(
        &self,
        plan: ReconfigPlan,
        new_process_group: Option<Arc<ProcessGroup>>,
    ) -> bool {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.cancelled {
            return false;
        }
        let matches_epoch = matches!(
            state.cross_process,
            CrossProcessPhase::StopRequested { pause_epoch: ep, .. }
                | CrossProcessPhase::StoppedAtStep { pause_epoch: ep, .. }
                if ep == plan.reconfig_epoch
        );
        if !matches_epoch {
            return false;
        }
        let pause_epoch = plan.reconfig_epoch;
        state.cross_process = CrossProcessPhase::ReconfigCommitted {
            pause_epoch,
            plan,
            new_process_group,
        };
        self.yield_requested.store(
            state.pending_requests > 0 || state.pending_reconfig.is_some(),
            Ordering::Release,
        );
        self.cv.notify_all();
        true
    }

    /// Record that the worker finished applying `reconfig_epoch` at `step_idx` with
    /// `new_world_size`, waking any IPC thread waiting in [`Self::wait_cross_process_reconfig_resumed`].
    pub fn mark_reconfig_resumed(
        &self,
        reconfig_epoch: u64,
        step_idx: usize,
        new_world_size: usize,
    ) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state
            .reconfig_resumed
            .insert(reconfig_epoch, (step_idx, new_world_size));
        while state.reconfig_resumed.len() > 64 {
            if let Some(&oldest) = state.reconfig_resumed.keys().next() {
                state.reconfig_resumed.remove(&oldest);
            } else {
                break;
            }
        }
        self.cv.notify_all();
    }

    /// Wait until [`Self::mark_reconfig_resumed`] commits `reconfig_epoch`, returning
    /// `Some((step_idx, new_world_size))`, or `None` if the gate cancels or finishes first.
    pub fn wait_cross_process_reconfig_resumed(
        &self,
        reconfig_epoch: u64,
    ) -> Option<(usize, usize)> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(&pair) = state.reconfig_resumed.get(&reconfig_epoch) {
                return Some(pair);
            }
            if state.cancelled || state.phase == WorkerPhase::Finished {
                return None;
            }
            state = self.cv.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Lock-free check (`1` atomic load) whether any interactive requester is asking to yield.
    #[inline]
    pub fn is_yield_requested(&self) -> bool {
        self.yield_requested.load(Ordering::Acquire)
    }

    /// Snapshot current coordination & telemetry counters.
    pub fn stats(&self) -> StepYieldStats {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        StepYieldStats {
            yield_count: state.yield_count,
            pending_requests: state.pending_requests,
            is_yielded: matches!(state.phase, WorkerPhase::Yielded { .. }),
            is_cancelled: state.cancelled,
        }
    }

    /// Reset a finished or cancelled gate back to `Running` for reuse on a subsequent invocation.
    pub fn reset(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.cancelled = false;
        state.not_yieldable = None;
        state.committed_rounds.clear();
        state.cross_process = CrossProcessPhase::Idle;
        state.pending_reconfig = None;
        state.reconfig_resumed.clear();
        if state.phase == WorkerPhase::Finished && state.active_loops == 0 {
            state.phase = WorkerPhase::Running;
        }
        self.yield_requested
            .store(state.pending_requests > 0, Ordering::Release);
        self.cv.notify_all();
    }

    /// Signal cancellation to this gate, immediately waking any worker paused in
    /// [`Self::maybe_yield_at_step_boundary`] (so it returns `Err(Error::Cancelled)` without
    /// running `on_resume`) and waking any requester blocked in [`YieldHandle::wait_until_yielded`]
    /// with [`YieldWaitOutcome::Cancelled`].
    pub fn cancel(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.cancelled = true;
        self.yield_requested.store(false, Ordering::Release);
        self.cv.notify_all();
    }

    /// Register entry into a yieldable denoising loop.
    ///
    /// Dropping the returned [`StepYieldLoopGuard`] marks the loop `Finished` and wakes any
    /// waiting [`YieldHandle`] with [`YieldWaitOutcome::Completed`] so requesters never block when
    /// a yield arrives on the final step or right as the run exits/errors.
    pub fn enter_loop(self: &Arc<Self>) -> StepYieldLoopGuard {
        {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            state.active_loops = state.active_loops.saturating_add(1);
            if state.phase == WorkerPhase::Finished && !state.cancelled {
                state.phase = WorkerPhase::Running;
            }
        }
        StepYieldLoopGuard {
            gate: Arc::clone(self),
        }
    }

    /// Request that the active denoising worker yield its `varena` VMM slabs at the next step
    /// boundary.
    ///
    /// Sets `yield_requested = true` and returns a [`YieldHandle`] whose
    /// [`YieldHandle::wait_until_yielded`] blocks until `on_suspend` completes (or the worker
    /// finishes/cancels). Releasing or dropping the [`YieldHandle`] allows the worker to resume
    /// cleanly; multiple concurrent handles coalesce into a single suspend/resume window.
    pub fn request_yield(self: &Arc<Self>) -> YieldHandle {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.cancelled {
            return YieldHandle {
                gate: Arc::clone(self),
                released: AtomicBool::new(true),
            };
        }
        state.pending_requests = state.pending_requests.saturating_add(1);
        self.yield_requested.store(true, Ordering::Release);
        YieldHandle {
            gate: Arc::clone(self),
            released: AtomicBool::new(false),
        }
    }

    /// Cooperative step-boundary yield point called between denoise step `step_idx` and
    /// `step_idx + 1`.
    ///
    /// - **Fast path (`!yield_requested`):** single `AtomicBool::load(Ordering::Acquire)`,
    ///   immediately returning `Ok(false)` with **0 ns lock overhead**.
    /// - **Yield path (`yield_requested`):** invokes `on_suspend()` (returning reclaimed VRAM
    ///   bytes), signals [`YieldWaitOutcome::Yielded`] to waiting [`YieldHandle`]s, sleeps until
    ///   every [`YieldHandle`] calls `release_yield()` (or drops), then invokes `on_resume()` and
    ///   returns `Ok(true)`.
    /// - If `cancel` is set or [`Self::cancel`] is called while paused, wakes immediately and
    ///   returns `Err(Error::Cancelled)` **without** calling `on_resume()`.
    #[inline]
    pub fn maybe_yield_at_step_boundary(
        &self,
        step_idx: usize,
        cancel: Option<&AtomicBool>,
        on_suspend: impl FnOnce() -> Result<u64>,
        on_resume: impl FnOnce() -> Result<()>,
    ) -> Result<bool> {
        if self.world_size.load(Ordering::Acquire) == 1
            && !self.yield_requested.load(Ordering::Acquire)
        {
            return Ok(false);
        }
        self.maybe_yield_at_step_boundary_slow(
            step_idx,
            cancel,
            &mut (),
            |_| on_suspend(),
            |_| on_resume(),
        )
        .map(|(yielded, _)| yielded)
    }

    /// Context-threading variant of [`Self::maybe_yield_at_step_boundary`] that passes `&mut C`
    /// sequentially to `on_suspend` and then `on_resume` (avoiding double-mutable-borrow conflicts
    /// when both closures need mutable access to `StreamedBlocks`).
    #[inline]
    pub fn maybe_yield_at_step_boundary_with<C>(
        &self,
        step_idx: usize,
        cancel: Option<&AtomicBool>,
        ctx: &mut C,
        on_suspend: impl FnOnce(&mut C) -> Result<u64>,
        on_resume: impl FnOnce(&mut C) -> Result<()>,
    ) -> Result<bool> {
        self.maybe_yield_or_reconfig_at_step_boundary_with(
            step_idx,
            cancel,
            ctx,
            on_suspend,
            on_resume,
        )
        .map(|(yielded, _)| yielded)
    }

    /// Unified step-boundary yield & elastic reconfiguration gate (`cr-468`).
    ///
    /// Preserves the 0-ns single `AtomicBool` fast path when neither yield nor elastic reconfig is
    /// pending. When a [`ReconfigPlan`] is queued directly or committed via
    /// [`Self::commit_cross_process_reconfig`], returns `Ok((yielded, Some(pending)))` at
    /// `step_idx` with collectives drained.
    #[inline]
    pub fn maybe_yield_or_reconfig_at_step_boundary_with<C>(
        &self,
        step_idx: usize,
        cancel: Option<&AtomicBool>,
        ctx: &mut C,
        on_suspend: impl FnOnce(&mut C) -> Result<u64>,
        on_resume: impl FnOnce(&mut C) -> Result<()>,
    ) -> Result<(bool, Option<PendingElasticReconfig>)> {
        if self.world_size.load(Ordering::Acquire) == 1
            && !self.yield_requested.load(Ordering::Acquire)
        {
            return Ok((false, None));
        }
        self.maybe_yield_at_step_boundary_slow(step_idx, cancel, ctx, on_suspend, on_resume)
    }

    #[cold]
    #[inline(never)]
    fn maybe_yield_at_step_boundary_slow<C>(
        &self,
        step_idx: usize,
        cancel: Option<&AtomicBool>,
        ctx: &mut C,
        on_suspend: impl FnOnce(&mut C) -> Result<u64>,
        on_resume: impl FnOnce(&mut C) -> Result<()>,
    ) -> Result<(bool, Option<PendingElasticReconfig>)> {
        let ws = self.world_size.load(Ordering::Acquire);
        if ws > 1 {
            return self
                .maybe_yield_at_step_boundary_gang(ws, step_idx, cancel, ctx, on_suspend, on_resume)
                .map(|y| (y, None));
        }
        if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
            self.cancel();
            return Err(Error::Cancelled);
        }

        let cross_process_request = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if state.cancelled {
                return Err(Error::Cancelled);
            }
            if let Some((plan, new_process_group)) = state.pending_reconfig.take() {
                let keep_armed = state.pending_requests > 0
                    || matches!(state.cross_process, CrossProcessPhase::StopRequested { .. });
                self.yield_requested.store(keep_armed, Ordering::Release);
                return Ok((
                    false,
                    Some(PendingElasticReconfig {
                        step_idx,
                        plan,
                        new_process_group,
                    }),
                ));
            }
            if let CrossProcessPhase::StopRequested {
                pause_epoch,
                is_lender,
            } = &state.cross_process
            {
                let (pause_epoch, is_lender) = (*pause_epoch, *is_lender);
                state.cross_process = CrossProcessPhase::StoppedAtStep {
                    pause_epoch,
                    step_idx,
                    is_lender,
                };
                state.phase = WorkerPhase::Suspending;
                self.cv.notify_all();
                Some((pause_epoch, is_lender))
            } else if state.pending_requests == 0 {
                self.yield_requested.store(false, Ordering::Release);
                return Ok((false, None));
            } else {
                state.phase = WorkerPhase::Suspending;
                None
            }
        };

        if let Some((pause_epoch, _is_lender)) = cross_process_request {
            return self.drive_cross_process_step_pause(
                pause_epoch,
                step_idx,
                cancel,
                ctx,
                on_suspend,
                on_resume,
            );
        }

        // Guard against panics or errors inside `on_suspend` so waiters never hang.
        let mut suspend_guard = PhaseResetOnUnwind {
            gate: self,
            round: None,
            armed: true,
        };
        let freed_vram_bytes = on_suspend(ctx)?;
        suspend_guard.armed = false;

        {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if state.cancelled || cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                state.cancelled = true;
                state.phase = WorkerPhase::Finished;
                self.yield_requested.store(false, Ordering::Release);
                self.cv.notify_all();
                return Err(Error::Cancelled);
            }
            state.phase = WorkerPhase::Yielded {
                step_idx,
                freed_vram_bytes,
            };
            state.yield_count = state.yield_count.saturating_add(1);
            self.cv.notify_all();

            while state.pending_requests > 0
                && !state.cancelled
                && !cancel.is_some_and(|c| c.load(Ordering::Acquire))
            {
                let (next, _) = self
                    .cv
                    .wait_timeout(state, Duration::from_millis(50))
                    .unwrap_or_else(|e| e.into_inner());
                state = next;
            }

            if state.cancelled || cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                state.cancelled = true;
                state.phase = WorkerPhase::Finished;
                self.yield_requested.store(false, Ordering::Release);
                self.cv.notify_all();
                return Err(Error::Cancelled);
            }

            state.phase = WorkerPhase::Resuming;
        }

        let mut resume_guard = PhaseResetOnUnwind {
            gate: self,
            round: None,
            armed: true,
        };
        on_resume(ctx)?;
        resume_guard.armed = false;

        {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if state.cancelled || cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                state.cancelled = true;
                state.phase = WorkerPhase::Finished;
                self.yield_requested.store(false, Ordering::Release);
                self.cv.notify_all();
                return Err(Error::Cancelled);
            }
            state.phase = WorkerPhase::Running;
            self.cv.notify_all();
        }

        Ok((true, None))
    }

    /// Multi-rank gang step-boundary consensus + synchronized VMM suspend/resume (`xs-262`).
    ///
    /// Guarantees all `world_size` ranks reach the exact same decision at `step_idx` so no rank
    /// can ever enter step `step_idx + 1`'s NCCL collective while a peer rank pauses at `step_idx`.
    fn maybe_yield_at_step_boundary_gang<C>(
        &self,
        ws: usize,
        step_idx: usize,
        cancel: Option<&AtomicBool>,
        ctx: &mut C,
        on_suspend: impl FnOnce(&mut C) -> Result<u64>,
        on_resume: impl FnOnce(&mut C) -> Result<()>,
    ) -> Result<bool> {
        let is_cancelled = || cancel.is_some_and(|c| c.load(Ordering::Acquire));
        if is_cancelled() {
            self.cancel();
            return Err(Error::Cancelled);
        }

        // Phase 1: lockstep consensus across all `ws` ranks at this step boundary.
        let (my_round, my_rank_slot, do_yield, target_rank) = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            while state.phase == WorkerPhase::Resuming
                && !state.cancelled
                && !is_cancelled()
            {
                let (next, _) = self
                    .cv
                    .wait_timeout(state, Duration::from_millis(50))
                    .unwrap_or_else(|e| e.into_inner());
                state = next;
            }
            if state.cancelled || state.phase == WorkerPhase::Finished || is_cancelled() {
                state.cancelled = true;
                state.phase = WorkerPhase::Finished;
                self.yield_requested.store(false, Ordering::Release);
                self.cv.notify_all();
                return Err(Error::Cancelled);
            }
            let my_round = state.gang_round;
            let my_rank_slot = state.gang_arrived;
            state.gang_arrived = state.gang_arrived.saturating_add(1);
            if state.gang_arrived >= ws {
                let should_yield = state.pending_requests > 0 && !state.cancelled;
                state.gang_should_yield = should_yield;
                state.gang_arrived = 0;
                state.gang_round = state.gang_round.wrapping_add(1);
                let prune_before = state.gang_round.saturating_sub(64);
                state.committed_rounds.retain(|&k, _| k >= prune_before);
                if should_yield {
                    state.phase = WorkerPhase::Suspending;
                    state.gang_suspended = 0;
                    state.gang_freed_bytes = 0;
                    state.gang_resumed = 0;
                }
                self.cv.notify_all();
            } else {
                while state.gang_round == my_round
                    && !state.cancelled
                    && state.phase != WorkerPhase::Finished
                    && !is_cancelled()
                {
                    let (next, _) = self
                        .cv
                        .wait_timeout(state, Duration::from_millis(20))
                        .unwrap_or_else(|e| e.into_inner());
                    state = next;
                }
            }
            if state.cancelled || state.phase == WorkerPhase::Finished || is_cancelled() {
                state.cancelled = true;
                state.phase = WorkerPhase::Finished;
                self.yield_requested.store(false, Ordering::Release);
                self.cv.notify_all();
                return Err(Error::Cancelled);
            }
            (my_round, my_rank_slot, state.gang_should_yield, state.target_rank)
        };

        if !do_yield {
            return Ok(false);
        }

        let should_flush_this_rank = target_rank.is_none_or(|t| t == my_rank_slot);

        // Phase 2: unmap VMM slabs (ONLY on `target_rank` when single-rank flush is configured;
        // peers keep 100% of weights hot in VRAM).
        let mut suspend_guard = PhaseResetOnUnwind {
            gate: self,
            round: Some(my_round),
            armed: true,
        };
        let freed_bytes = if should_flush_this_rank {
            on_suspend(ctx)?
        } else {
            0
        };
        suspend_guard.armed = false;

        // Phase 3: wait until ALL ranks have completed Phase 2 before signaling `Yielded`, then
        // wait for resume (all `YieldHandle`s dropped).
        {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if state.cancelled
                || state.phase == WorkerPhase::Finished
                || state.committed_rounds.get(&my_round) == Some(&RoundOutcome::Cancelled)
                || is_cancelled()
            {
                state.cancelled = true;
                state.phase = WorkerPhase::Finished;
                state
                    .committed_rounds
                    .entry(my_round)
                    .or_insert(RoundOutcome::Cancelled);
                self.yield_requested.store(false, Ordering::Release);
                self.cv.notify_all();
                return Err(Error::Cancelled);
            }
            state.gang_suspended = state.gang_suspended.saturating_add(1);
            state.gang_freed_bytes = state.gang_freed_bytes.saturating_add(freed_bytes);
            if state.gang_suspended >= ws {
                if state.pending_requests > 0 {
                    state.phase = WorkerPhase::Yielded {
                        step_idx,
                        freed_vram_bytes: state.gang_freed_bytes,
                    };
                    state.yield_count = state.yield_count.saturating_add(1);
                } else {
                    state.phase = WorkerPhase::Resuming;
                }
                self.cv.notify_all();
            }
            while (state.gang_suspended < ws || state.pending_requests > 0)
                && !state.cancelled
                && state.phase != WorkerPhase::Finished
                && state.committed_rounds.get(&my_round) != Some(&RoundOutcome::Cancelled)
                && !is_cancelled()
            {
                let (next, _) = self
                    .cv
                    .wait_timeout(state, Duration::from_millis(20))
                    .unwrap_or_else(|e| e.into_inner());
                state = next;
            }
            if state.cancelled
                || state.phase == WorkerPhase::Finished
                || state.committed_rounds.get(&my_round) == Some(&RoundOutcome::Cancelled)
                || is_cancelled()
            {
                state.cancelled = true;
                state.phase = WorkerPhase::Finished;
                state
                    .committed_rounds
                    .entry(my_round)
                    .or_insert(RoundOutcome::Cancelled);
                self.yield_requested.store(false, Ordering::Release);
                self.cv.notify_all();
                return Err(Error::Cancelled);
            }
            state.phase = WorkerPhase::Resuming;
        }

        // Phase 4: remap VMM slabs (ONLY on `target_rank` when single-rank flush is configured),
        // then commit per-round `RoundOutcome::Resumed` so a rank exiting normally immediately
        // after resume can NEVER clobber waiting peers into `Cancelled` (`cl-1443` / `cl-1445` P0).
        let mut resume_guard = PhaseResetOnUnwind {
            gate: self,
            round: Some(my_round),
            armed: true,
        };
        if should_flush_this_rank {
            on_resume(ctx)?;
        }
        resume_guard.armed = false;

        {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if state.committed_rounds.get(&my_round) == Some(&RoundOutcome::Resumed) {
                return Ok(true);
            }
            if state.cancelled
                || state.committed_rounds.get(&my_round) == Some(&RoundOutcome::Cancelled)
                || is_cancelled()
            {
                state.cancelled = true;
                state.phase = WorkerPhase::Finished;
                state
                    .committed_rounds
                    .entry(my_round)
                    .or_insert(RoundOutcome::Cancelled);
                self.yield_requested.store(false, Ordering::Release);
                self.cv.notify_all();
                return Err(Error::Cancelled);
            }
            state.gang_resumed = state.gang_resumed.saturating_add(1);
            if state.gang_resumed >= ws {
                state
                    .committed_rounds
                    .insert(my_round, RoundOutcome::Resumed);
                state.phase = WorkerPhase::Running;
                self.cv.notify_all();
                return Ok(true);
            }
            while !state.committed_rounds.contains_key(&my_round)
                && !state.cancelled
                && state.phase != WorkerPhase::Finished
                && !is_cancelled()
            {
                let (next, _) = self
                    .cv
                    .wait_timeout(state, Duration::from_millis(20))
                    .unwrap_or_else(|e| e.into_inner());
                state = next;
            }
            if state.committed_rounds.get(&my_round) == Some(&RoundOutcome::Resumed) {
                return Ok(true);
            }
            state.cancelled = true;
            state.phase = WorkerPhase::Finished;
            state
                .committed_rounds
                .entry(my_round)
                .or_insert(RoundOutcome::Cancelled);
            self.yield_requested.store(false, Ordering::Release);
            self.cv.notify_all();
            return Err(Error::Cancelled);
        }
    }

    /// Drives the Option B cross-process 8-step gang pause/resume sequence inside a per-GPU
    /// worker's step boundary (`cl-1445`):
    /// - Non-lender ranks wait cleanly after `StoppedAtStep` until `ResumeGang` (never calling
    ///   `on_suspend`/`on_resume`, keeping 100% of weights hot in VRAM).
    /// - Lender rank executes `on_suspend` ONLY when `YieldLenderVram` arrives (after scheduler
    ///   confirms all ranks stopped at the same `step_idx`), then `on_resume` ONLY when
    ///   `RestoreLender` arrives, and finally continues ONLY when `ResumeGang` commits the round!
    fn drive_cross_process_step_pause<C>(
        &self,
        pause_epoch: u64,
        step_idx: usize,
        cancel: Option<&AtomicBool>,
        ctx: &mut C,
        on_suspend: impl FnOnce(&mut C) -> Result<u64>,
        on_resume: impl FnOnce(&mut C) -> Result<()>,
    ) -> Result<(bool, Option<PendingElasticReconfig>)> {
        let is_cancelled = || cancel.is_some_and(|c| c.load(Ordering::Acquire));
        let mut suspend_fn = Some(on_suspend);
        let mut resume_fn = Some(on_resume);

        loop {
            let action = {
                let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                loop {
                    if let CrossProcessPhase::ReconfigCommitted { pause_epoch: ep, .. } =
                        &state.cross_process
                        && *ep == pause_epoch
                    {
                        let prev =
                            std::mem::replace(&mut state.cross_process, CrossProcessPhase::Idle);
                        if let CrossProcessPhase::ReconfigCommitted {
                            plan,
                            new_process_group,
                            ..
                        } = prev
                        {
                            state.phase = WorkerPhase::Running;
                            self.yield_requested.store(
                                state.pending_requests > 0 || state.pending_reconfig.is_some(),
                                Ordering::Release,
                            );
                            self.cv.notify_all();
                            return Ok((
                                true,
                                Some(PendingElasticReconfig {
                                    step_idx,
                                    plan,
                                    new_process_group,
                                }),
                            ));
                        }
                    }
                    if state.committed_rounds.get(&pause_epoch) == Some(&RoundOutcome::Resumed)
                        || matches!(
                            state.cross_process,
                            CrossProcessPhase::Resumed { pause_epoch: ep } if ep == pause_epoch
                        )
                    {
                        state.cross_process = CrossProcessPhase::Idle;
                        state.phase = WorkerPhase::Running;
                        self.yield_requested.store(
                            state.pending_requests > 0 || state.pending_reconfig.is_some(),
                            Ordering::Release,
                        );
                        self.cv.notify_all();
                        return Ok((true, None));
                    }
                    if state.cancelled || is_cancelled() {
                        state.cancelled = true;
                        state.phase = WorkerPhase::Finished;
                        state.cross_process = CrossProcessPhase::Idle;
                        self.yield_requested.store(false, Ordering::Release);
                        self.cv.notify_all();
                        return Err(Error::Cancelled);
                    }
                    match &state.cross_process {
                        CrossProcessPhase::YieldVramRequested {
                            pause_epoch: ep, ..
                        } if *ep == pause_epoch => break 1u8,
                        CrossProcessPhase::RestoreRequested {
                            pause_epoch: ep, ..
                        } if *ep == pause_epoch => break 2u8,
                        CrossProcessPhase::Idle => {
                            state.phase = WorkerPhase::Running;
                            return Ok((false, None));
                        }
                        _ => {
                            let (next, _) = self
                                .cv
                                .wait_timeout(state, Duration::from_millis(20))
                                .unwrap_or_else(|e| e.into_inner());
                            state = next;
                        }
                    }
                }
            };

            if action == 1 {
                let res = match suspend_fn.take() {
                    Some(f) => f(ctx),
                    None => Ok(0),
                };
                let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                match res {
                    Ok(freed_vram_bytes) => {
                        state.yield_count = state.yield_count.saturating_add(1);
                        state.phase = WorkerPhase::Yielded {
                            step_idx,
                            freed_vram_bytes,
                        };
                        state.cross_process = CrossProcessPhase::Yielded {
                            pause_epoch,
                            step_idx,
                            freed_vram_bytes,
                        };
                        self.cv.notify_all();
                    }
                    Err(err) => {
                        state.cross_process = CrossProcessPhase::YieldFailed {
                            pause_epoch,
                            error: err.to_string(),
                        };
                        state.phase = WorkerPhase::Finished;
                        self.cv.notify_all();
                        return Err(err);
                    }
                }
            } else if action == 2 {
                let res = match resume_fn.take() {
                    Some(f) => f(ctx),
                    None => Ok(()),
                };
                let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                match res {
                    Ok(()) => {
                        state.phase = WorkerPhase::Resuming;
                        state.cross_process = CrossProcessPhase::Restored {
                            pause_epoch,
                            step_idx,
                        };
                        self.cv.notify_all();
                    }
                    Err(err) => {
                        state.cross_process = CrossProcessPhase::RestoreFailed {
                            pause_epoch,
                            error: err.to_string(),
                        };
                        state.phase = WorkerPhase::Finished;
                        self.cv.notify_all();
                        return Err(err);
                    }
                }
            }
        }
    }

    fn release_one_request(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.pending_requests = state.pending_requests.saturating_sub(1);
        if state.pending_requests == 0 {
            self.yield_requested.store(false, Ordering::Release);
        }
        self.cv.notify_all();
    }
}

struct PhaseResetOnUnwind<'a> {
    gate: &'a StepYieldGate,
    round: Option<u64>,
    armed: bool,
}

impl Drop for PhaseResetOnUnwind<'_> {
    fn drop(&mut self) {
        if self.armed {
            let mut state = self.gate.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(round) = self.round {
                state
                    .committed_rounds
                    .entry(round)
                    .or_insert(RoundOutcome::Cancelled);
            }
            state.phase = WorkerPhase::Finished;
            self.gate.cv.notify_all();
        }
    }
}

/// RAII gang-scope guard returned by [`StepYieldGate::bind_gang`].
///
/// Restores the gate's previous `world_size` (typically `1`) when the multi-GPU gang exits.
pub struct StepYieldGangGuard {
    gate: Arc<StepYieldGate>,
    prev_world_size: usize,
}

impl Drop for StepYieldGangGuard {
    fn drop(&mut self) {
        let mut state = self.gate.state.lock().unwrap_or_else(|e| e.into_inner());
        self.gate
            .world_size
            .store(self.prev_world_size.max(1), Ordering::Release);
        state.gang_round = 0;
        state.gang_arrived = 0;
        state.gang_should_yield = false;
        state.gang_suspended = 0;
        state.gang_freed_bytes = 0;
        state.gang_resumed = 0;
        self.gate.cv.notify_all();
    }
}

/// RAII loop-scope guard returned by [`StepYieldGate::enter_loop`].
///
/// Dropping this guard notifies any requester waiting in [`YieldHandle::wait_until_yielded`] with
/// [`YieldWaitOutcome::Completed`]. In multi-rank gang mode (`world_size > 1`), any rank exiting
/// early while `active_loops < world_size` immediately marks the gate `Finished` so no surviving
/// peer can block waiting for a dead rank.
pub struct StepYieldLoopGuard {
    gate: Arc<StepYieldGate>,
}

impl Drop for StepYieldLoopGuard {
    fn drop(&mut self) {
        let mut state = self.gate.state.lock().unwrap_or_else(|e| e.into_inner());
        state.active_loops = state.active_loops.saturating_sub(1);
        let ws = self.gate.world_size.load(Ordering::Acquire);
        if state.active_loops == 0 || (ws > 1 && state.active_loops < ws) {
            state.phase = WorkerPhase::Finished;
            self.gate.cv.notify_all();
        }
    }
}

/// RAII yield lease returned by [`StepYieldGate::request_yield`].
///
/// Call [`Self::wait_until_yielded`] to block until the worker has unmapped its VMM slabs, perform
/// interactive work on the GPU, then call [`Self::release_yield`] (or drop the handle) to wake the
/// worker and resume denoising bit-identically.
pub struct YieldHandle {
    gate: Arc<StepYieldGate>,
    released: AtomicBool,
}

impl YieldHandle {
    /// Block until the denoising worker completes `on_suspend` at a step boundary, finishes its
    /// loop, or is cancelled.
    pub fn wait_until_yielded(&self) -> YieldWaitOutcome {
        let mut state = self.gate.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if state.cancelled || self.released.load(Ordering::Acquire) {
                return YieldWaitOutcome::Cancelled;
            }
            if let Some((ref reason, eta_ms)) = state.not_yieldable {
                return YieldWaitOutcome::NotYieldable {
                    reason: reason.clone(),
                    eta_ms,
                };
            }
            match state.phase {
                WorkerPhase::Yielded {
                    step_idx,
                    freed_vram_bytes,
                } => {
                    return YieldWaitOutcome::Yielded {
                        step_idx,
                        freed_vram_bytes,
                    };
                }
                WorkerPhase::Finished => return YieldWaitOutcome::Completed,
                WorkerPhase::Running | WorkerPhase::Suspending | WorkerPhase::Resuming => {
                    state = self.gate.cv.wait(state).unwrap_or_else(|e| e.into_inner());
                }
            }
        }
    }

    /// Release this yield lease in-place (idempotent), immediately waking both any paused worker
    /// and any thread blocked in [`Self::wait_until_yielded`] with [`YieldWaitOutcome::Cancelled`].
    pub fn release_now(&self) {
        if !self.released.swap(true, Ordering::AcqRel) {
            self.gate.release_one_request();
        }
    }

    /// Release this yield lease and wake the paused worker once no other coalesced yield leases
    /// remain active.
    pub fn release_yield(self) {
        self.release_now();
    }
}

impl Drop for YieldHandle {
    fn drop(&mut self) {
        self.release_now();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn fast_path_is_lock_free_noop_when_unrequested() {
        let gate = StepYieldGate::new_arc();
        let _loop_guard = gate.enter_loop();
        let cancel = AtomicBool::new(false);
        let suspend_calls = AtomicUsize::new(0);
        let resume_calls = AtomicUsize::new(0);

        for step in 0..8 {
            assert!(!gate.is_yield_requested());
            let yielded = gate
                .maybe_yield_at_step_boundary(
                    step,
                    Some(&cancel),
                    || {
                        suspend_calls.fetch_add(1, Ordering::Relaxed);
                        Ok(123)
                    },
                    || {
                        resume_calls.fetch_add(1, Ordering::Relaxed);
                        Ok(())
                    },
                )
                .unwrap();
            assert!(!yielded);
        }
        assert_eq!(suspend_calls.load(Ordering::Relaxed), 0);
        assert_eq!(resume_calls.load(Ordering::Relaxed), 0);
        assert_eq!(gate.stats().yield_count, 0);
    }

    #[test]
    fn suspend_signal_resume_handshake_runs_in_strict_order() {
        let gate = StepYieldGate::new_arc();
        let events = Arc::new(Mutex::new(Vec::<&'static str>::new()));

        let worker_gate = Arc::clone(&gate);
        let worker_events = Arc::clone(&events);
        let handle = gate.request_yield();
        assert!(gate.is_yield_requested());

        let worker = std::thread::spawn(move || {
            let _loop_guard = worker_gate.enter_loop();
            let cancel = AtomicBool::new(false);
            let mut state_val = 41usize;
            let yielded = worker_gate
                .maybe_yield_at_step_boundary_with(
                    3,
                    Some(&cancel),
                    &mut state_val,
                    |val| {
                        *val += 1;
                        worker_events.lock().unwrap().push("suspend");
                        Ok(24 * 1024 * 1024 * 1024)
                    },
                    |val| {
                        assert_eq!(*val, 42);
                        worker_events.lock().unwrap().push("resume");
                        Ok(())
                    },
                )
                .unwrap();
            assert!(yielded);
            state_val
        });

        let outcome = handle.wait_until_yielded();
        assert_eq!(
            outcome,
            YieldWaitOutcome::Yielded {
                step_idx: 3,
                freed_vram_bytes: 24 * 1024 * 1024 * 1024,
            }
        );
        assert!(gate.stats().is_yielded);
        events.lock().unwrap().push("interactive_vlm");
        handle.release_yield();

        let final_val = worker.join().unwrap();
        assert_eq!(final_val, 42);
        assert_eq!(
            *events.lock().unwrap(),
            vec!["suspend", "interactive_vlm", "resume"]
        );
        assert!(!gate.is_yield_requested());
        assert_eq!(gate.stats().yield_count, 1);
    }

    #[test]
    fn concurrent_yield_requests_coalesce_into_single_suspend_resume_window() {
        let gate = StepYieldGate::new_arc();
        let suspend_calls = Arc::new(AtomicUsize::new(0));
        let resume_calls = Arc::new(AtomicUsize::new(0));

        let h1 = gate.request_yield();
        let h2 = gate.request_yield();
        assert_eq!(gate.stats().pending_requests, 2);

        let wg = Arc::clone(&gate);
        let sc = Arc::clone(&suspend_calls);
        let rc = Arc::clone(&resume_calls);
        let worker = std::thread::spawn(move || {
            let _loop_guard = wg.enter_loop();
            wg.maybe_yield_at_step_boundary(
                1,
                None,
                || {
                    sc.fetch_add(1, Ordering::Relaxed);
                    Ok(8 * 1024)
                },
                || {
                    rc.fetch_add(1, Ordering::Relaxed);
                    Ok(())
                },
            )
            .unwrap()
        });

        assert_eq!(
            h1.wait_until_yielded(),
            YieldWaitOutcome::Yielded {
                step_idx: 1,
                freed_vram_bytes: 8 * 1024,
            }
        );
        assert_eq!(
            h2.wait_until_yielded(),
            YieldWaitOutcome::Yielded {
                step_idx: 1,
                freed_vram_bytes: 8 * 1024,
            }
        );

        // Releasing first handle MUST keep worker paused until second handle also releases.
        h1.release_yield();
        assert!(gate.is_yield_requested());
        assert!(gate.stats().is_yielded);
        assert_eq!(resume_calls.load(Ordering::Relaxed), 0);

        // Dropping second handle automatically releases and resumes once.
        drop(h2);
        assert!(worker.join().unwrap());
        assert_eq!(suspend_calls.load(Ordering::Relaxed), 1);
        assert_eq!(resume_calls.load(Ordering::Relaxed), 1);
        assert_eq!(gate.stats().yield_count, 1);
    }

    #[test]
    fn cancellation_while_yielded_wakes_worker_and_skips_resume() {
        let gate = StepYieldGate::new_arc();
        let resume_called = Arc::new(AtomicBool::new(false));
        let cancel = Arc::new(AtomicBool::new(false));

        let handle = gate.request_yield();
        let wg = Arc::clone(&gate);
        let wc = Arc::clone(&cancel);
        let wr = Arc::clone(&resume_called);
        let worker = std::thread::spawn(move || {
            let _loop_guard = wg.enter_loop();
            wg.maybe_yield_at_step_boundary(
                2,
                Some(&wc),
                || Ok(16 * 1024),
                || {
                    wr.store(true, Ordering::Release);
                    Ok(())
                },
            )
        });

        assert_eq!(
            handle.wait_until_yielded(),
            YieldWaitOutcome::Yielded {
                step_idx: 2,
                freed_vram_bytes: 16 * 1024,
            }
        );

        // Cancel the background render while yielded: worker MUST wake immediately without
        // waiting for `handle.release_yield()` and MUST NOT invoke `on_resume()`.
        cancel.store(true, Ordering::Release);
        gate.cancel();

        let res = worker.join().unwrap();
        assert!(matches!(res, Err(Error::Cancelled)));
        assert!(
            !resume_called.load(Ordering::Acquire),
            "cancelled worker must skip on_resume to avoid wasted PCIe weight reload"
        );
        handle.release_yield();
    }

    #[test]
    fn loop_completion_wakes_waiting_requester_without_deadlock() {
        let gate = StepYieldGate::new_arc();
        let handle = gate.request_yield();

        let wg = Arc::clone(&gate);
        let worker = std::thread::spawn(move || {
            let _loop_guard = wg.enter_loop();
            // Worker finishes final step without hitting another step boundary.
        });

        assert_eq!(handle.wait_until_yielded(), YieldWaitOutcome::Completed);
        worker.join().unwrap();
        handle.release_yield();

        // Reset allows reusing the gate for a subsequent run cleanly.
        gate.reset();
        let _loop_guard = gate.enter_loop();
        assert!(!gate.is_yield_requested());
        assert!(!gate.stats().is_cancelled);
    }

    #[test]
    fn bind_gang_yields_all_ranks_and_restores_world_size() {
        let gate = StepYieldGate::new_arc();
        assert_eq!(gate.world_size(), 1);
        {
            let _gang = gate.bind_gang(2);
            assert_eq!(gate.world_size(), 2);
            let handle = gate.request_yield();
            let g0 = Arc::clone(&gate);
            let g1 = Arc::clone(&gate);
            let t0 = std::thread::spawn(move || {
                let _lg = g0.enter_loop();
                g0.maybe_yield_at_step_boundary(4, None, || Ok(1000), || Ok(()))
            });
            let t1 = std::thread::spawn(move || {
                let _lg = g1.enter_loop();
                g1.maybe_yield_at_step_boundary(4, None, || Ok(2000), || Ok(()))
            });
            assert_eq!(
                handle.wait_until_yielded(),
                YieldWaitOutcome::Yielded {
                    step_idx: 4,
                    freed_vram_bytes: 3000,
                }
            );
            handle.release_yield();
            assert_eq!(t0.join().unwrap().unwrap(), true);
            assert_eq!(t1.join().unwrap().unwrap(), true);
        }
        assert_eq!(gate.world_size(), 1);
    }

    #[test]
    fn gang_rank_early_drop_or_resume_error_cancels_peer_never_continues() {
        // Case 1: rank 1 drops its loop guard before barrier -> rank 0 gets Err(Cancelled), never Ok(false).
        let gate = StepYieldGate::new_arc();
        let _gang = gate.bind_gang(2);
        let g0 = Arc::clone(&gate);
        let g1 = Arc::clone(&gate);
        let entered = Arc::new(std::sync::Barrier::new(2));
        let e0 = Arc::clone(&entered);
        let e1 = Arc::clone(&entered);
        let t0 = std::thread::spawn(move || {
            let _lg = g0.enter_loop();
            e0.wait();
            g0.maybe_yield_at_step_boundary(0, None, || Ok(0), || Ok(()))
        });
        let t1 = std::thread::spawn(move || {
            let lg = g1.enter_loop();
            e1.wait();
            drop(lg); // early exit on error without reaching barrier
        });
        t1.join().unwrap();
        assert!(matches!(t0.join().unwrap(), Err(Error::Cancelled)));

        // Case 2: rank 1 errors in on_resume -> rank 0 gets Err(Cancelled), never Ok(true).
        let gate2 = StepYieldGate::new_arc();
        let _gang2 = gate2.bind_gang(2);
        let handle = gate2.request_yield();
        let g0 = Arc::clone(&gate2);
        let g1 = Arc::clone(&gate2);
        let t0 = std::thread::spawn(move || {
            let _lg = g0.enter_loop();
            g0.maybe_yield_at_step_boundary(1, None, || Ok(512), || Ok(()))
        });
        let t1 = std::thread::spawn(move || {
            let _lg = g1.enter_loop();
            g1.maybe_yield_at_step_boundary(
                1,
                None,
                || Ok(512),
                || Err(Error::Schedule("simulated resume error".into())),
            )
        });
        assert_eq!(
            handle.wait_until_yielded(),
            YieldWaitOutcome::Yielded {
                step_idx: 1,
                freed_vram_bytes: 1024,
            }
        );
        handle.release_yield();
        assert!(t1.join().unwrap().is_err());
        assert!(matches!(t0.join().unwrap(), Err(Error::Cancelled)));
    }

    #[test]
    fn yield_handle_release_now_unblocks_waiter_immediately() {
        let gate = StepYieldGate::new_arc();
        let handle = Arc::new(gate.request_yield());
        let h_wait = Arc::clone(&handle);
        let waiter = std::thread::spawn(move || h_wait.wait_until_yielded());
        std::thread::sleep(Duration::from_millis(20));
        handle.release_now();
        assert_eq!(waiter.join().unwrap(), YieldWaitOutcome::Cancelled);
        assert!(!gate.is_yield_requested());
    }

    #[test]
    fn gang_resume_commit_survives_fast_peer_loop_exit_100_iterations() {
        // Reproduces the P0 race (`cl-1443` / `cl-1445`): rank 0 commits resume, exits the
        // denoising loop immediately, and drops `StepYieldLoopGuard` before peers wake up.
        // Every single iteration MUST commit `Ok(true)` on ALL ranks with 0/100 failures.
        for iter in 0..100 {
            let gate = StepYieldGate::new_arc();
            let _gang = gate.bind_gang(4);
            let handle = gate.request_yield();
            let mut threads = Vec::with_capacity(4);
            for rank in 0..4 {
                let g = Arc::clone(&gate);
                threads.push(std::thread::spawn(move || {
                    let _lg = g.enter_loop();
                    g.maybe_yield_at_step_boundary(
                        iter % 5,
                        None,
                        || Ok(1024),
                        || {
                            if rank == 3 {
                                std::thread::yield_now();
                            }
                            Ok(())
                        },
                    )
                }));
            }
            assert!(matches!(
                handle.wait_until_yielded(),
                YieldWaitOutcome::Yielded { .. }
            ));
            handle.release_yield();
            for (rank, th) in threads.into_iter().enumerate() {
                assert_eq!(
                    th.join().unwrap().unwrap(),
                    true,
                    "iteration {iter} rank {rank} falsely failed after committed resume"
                );
            }
        }
    }

    #[test]
    fn cross_process_8_step_lender_only_unmap_and_not_yieldable_handshake() {
        // Non-lender rank skips on_suspend/on_resume completely; lender runs both in strict order.
        let non_lender = StepYieldGate::new_arc();
        let lender = StepYieldGate::new_arc();
        let nl_susp = Arc::new(AtomicUsize::new(0));
        let nl_res = Arc::new(AtomicUsize::new(0));
        let l_susp = Arc::new(AtomicUsize::new(0));
        let l_res = Arc::new(AtomicUsize::new(0));

        let g_nl = Arc::clone(&non_lender);
        let nl_s = Arc::clone(&nl_susp);
        let nl_r = Arc::clone(&nl_res);
        let armed = Arc::new(std::sync::Barrier::new(3));
        let armed_nl = Arc::clone(&armed);
        let t_nl = std::thread::spawn(move || {
            let _lg = g_nl.enter_loop();
            armed_nl.wait();
            g_nl.maybe_yield_at_step_boundary(
                7,
                None,
                || {
                    nl_s.fetch_add(1, Ordering::Relaxed);
                    Ok(999)
                },
                || {
                    nl_r.fetch_add(1, Ordering::Relaxed);
                    Ok(())
                },
            )
        });

        let g_l = Arc::clone(&lender);
        let l_s = Arc::clone(&l_susp);
        let l_r = Arc::clone(&l_res);
        let armed_l = Arc::clone(&armed);
        let t_l = std::thread::spawn(move || {
            let _lg = g_l.enter_loop();
            armed_l.wait();
            g_l.maybe_yield_at_step_boundary(
                7,
                None,
                || {
                    l_s.fetch_add(1, Ordering::Relaxed);
                    Ok(20 << 30)
                },
                || {
                    l_r.fetch_add(1, Ordering::Relaxed);
                    Ok(())
                },
            )
        });

        // Request suspend on both ranks concurrently (like NodeScheduler sending SuspendGang to
        // every rank before releasing them into their step boundary).
        let req_nl = Arc::clone(&non_lender);
        let req_l = Arc::clone(&lender);
        let s_nl = std::thread::spawn(move || req_nl.request_cross_process_suspend(1, false));
        let s_l = std::thread::spawn(move || req_l.request_cross_process_suspend(1, true));
        while !non_lender.is_yield_requested() || !lender.is_yield_requested() {
            std::thread::yield_now();
        }
        armed.wait();
        assert_eq!(
            s_nl.join().unwrap(),
            CrossProcessStopOutcome::Stopped { step_idx: 7 }
        );
        assert_eq!(
            s_l.join().unwrap(),
            CrossProcessStopOutcome::Stopped { step_idx: 7 }
        );
        // Step 3: ONLY lender unmaps after both ranks confirmed step_idx == 7.
        assert_eq!(
            lender.trigger_cross_process_lender_yield(1),
            CrossProcessYieldOutcome::Yielded {
                step_idx: 7,
                freed_vram_bytes: 20 << 30,
            }
        );
        assert_eq!(nl_susp.load(Ordering::Relaxed), 0);
        assert_eq!(l_susp.load(Ordering::Relaxed), 1);

        // Step 6: ONLY lender restores.
        assert_eq!(
            lender.trigger_cross_process_lender_restore(1),
            CrossProcessRestoreOutcome::Restored
        );
        assert_eq!(nl_res.load(Ordering::Relaxed), 0);
        assert_eq!(l_res.load(Ordering::Relaxed), 1);

        // Step 7: Resume both ranks (stale epoch rejected).
        assert!(!lender.commit_cross_process_resume(999));
        assert!(lender.commit_cross_process_resume(1));
        assert!(non_lender.commit_cross_process_resume(1));
        assert_eq!(t_nl.join().unwrap().unwrap(), true);
        assert_eq!(t_l.join().unwrap().unwrap(), true);
        assert_eq!(nl_susp.load(Ordering::Relaxed), 0);
        assert_eq!(nl_res.load(Ordering::Relaxed), 0);

        // Non-yieldable phase replies immediately without blocking.
        let peak_gate = StepYieldGate::new_arc();
        peak_gate.mark_not_yieldable("peak_decode", 1800);
        assert_eq!(
            peak_gate.request_cross_process_suspend(2, true),
            CrossProcessStopOutcome::NotYieldable {
                reason: "peak_decode".into(),
                eta_ms: 1800,
            }
        );
    }

    #[test]
    fn elastic_step_state_round_trip_and_cross_process_reconfig_epoch_fencing() {
        let v_bytes: Vec<u8> = [1.25_f32, -0.5, 3.75, 0.0].iter().flat_map(|f| f.to_le_bytes()).collect();
        let a_bytes: Vec<u8> = [0x3F80_u16, 0xBF80].iter().flat_map(|b| b.to_le_bytes()).collect();
        let state = ElasticStepState {
            step_idx: 3, total_steps: 8, model_meta: b"h3_meta_v1".to_vec(),
            latents: vec![
                ElasticTensorBlob { name: "video".into(), shape: vec![2, 2], dtype: DType::F32, bytes: v_bytes },
                ElasticTensorBlob { name: "audio".into(), shape: vec![2], dtype: DType::Bf16, bytes: a_bytes },
            ],
        };
        let enc = state.to_bytes().unwrap();
        assert_eq!(ElasticStepState::from_bytes(&enc).unwrap(), state);
        assert!(ElasticStepState::from_bytes(&enc[..enc.len() - 1]).is_err());
        let mut bad = enc.clone();
        bad[0] = b'X';
        assert!(ElasticStepState::from_bytes(&bad).is_err());

        let gate = StepYieldGate::new_arc();
        let wg = Arc::clone(&gate);
        let worker = std::thread::spawn(move || {
            let _lg = wg.enter_loop();
            while !wg.is_yield_requested() { std::thread::yield_now(); }
            let (y, p) = wg.maybe_yield_or_reconfig_at_step_boundary_with(4, None, &mut (), |_| Ok(0), |_| Ok(())).unwrap();
            let p = p.expect("reconfig delivered");
            assert!(y);
            wg.mark_reconfig_resumed(p.plan.reconfig_epoch, p.step_idx, p.plan.new_world_size);
            p
        });
        assert_eq!(gate.request_cross_process_suspend(11, false), CrossProcessStopOutcome::Stopped { step_idx: 4 });
        assert!(!gate.commit_cross_process_reconfig(ReconfigPlan { reconfig_epoch: 9, new_rank: 0, new_world_size: 2, target_comm_id: Some(77), target_comm_gen: Some(5), detach: false }, None));
        let valid = ReconfigPlan { reconfig_epoch: 11, new_rank: 0, new_world_size: 2, target_comm_id: Some(77), target_comm_gen: Some(5), detach: false };
        let pg = ProcessGroup::simulated_cpu_with_ranks(2, 0, 5, vec![0, 1]).unwrap();
        assert!(gate.commit_cross_process_reconfig(valid.clone(), Some(pg)));
        assert_eq!(gate.wait_cross_process_reconfig_resumed(11), Some((4, 2)));
        let recv = worker.join().unwrap();
        assert_eq!((recv.plan, recv.step_idx, recv.new_process_group.unwrap().comm_generation()), (valid, 4, 5));

        let cancel_gate = StepYieldGate::new_arc();
        let cg = Arc::clone(&cancel_gate);
        let cw = std::thread::spawn(move || {
            let _lg = cg.enter_loop();
            while !cg.is_yield_requested() { std::thread::yield_now(); }
            cg.maybe_yield_or_reconfig_at_step_boundary_with(2, None, &mut (), |_| Ok(0), |_| Ok(()))
        });
        assert_eq!(cancel_gate.request_cross_process_suspend(12, false), CrossProcessStopOutcome::Stopped { step_idx: 2 });
        cancel_gate.cancel();
        assert!(matches!(cw.join().unwrap(), Err(Error::Cancelled)) && cancel_gate.wait_cross_process_reconfig_resumed(12).is_none());
    }
}
