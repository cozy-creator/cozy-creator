//! Node-wide multi-GPU `cozy-runtime` daemon & in-process Ulysses gang scheduler
//! (`cozy-creator#4346`, Phase 3).
//!
//! Owner decision (2026-12-12): Shape A greenfield VRAM architecture — Calcifer (`engine`) stays
//! the CUDA-free job/lane scheduler while **1 node-wide `cozy-runtime` daemon process** owns all
//! physical GPUs `0..N-1` with:
//! - Independent per-GPU worker threads so single-GPU jobs on GPU 0, GPU 1, ... execute genuinely
//!   in parallel sharing ONE [`GpuMemoryAuthority`] and ONE Phase 1 global pinned host-RAM pool,
//! - Starvation-free in-process multi-GPU Ulysses gang scheduling ([`GpuLaneScheduler`]) that
//!   drains active single-GPU lanes cleanly, demotes idle sibling GPU models to shared Host RAM,
//!   reserves `[0, 1, ...]` atomically via [`GpuMemoryAuthority::reserve_gang`], runs the Ulysses
//!   job with zero process teardown or CUDA context recreation, and immediately wakes waiting
//!   single-GPU lanes (which restore from Host RAM in <1s),
//! - Strictly 1:1 parent-owned `cozy-llama` sidecars per GPU ordinal (crash-isolated from the
//!   Rust daemon and tracked via Phase 2 authoritative RPC memory snapshots).

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::time::Duration;

use platform::ipc::LocalListener;
use platform::process::{Birth, Exact};
use strassen::{Error, Result};

#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
use crate::llm_client::SOFT_UNLOAD_RESIDUAL_LIMIT_BYTES;
use crate::llm_client::{PreLlmVramHost, SharedLlmClientCache};
use crate::pre_encode::PreEncodeCache;
use crate::server::{ExecutorSession, ServerConfig, serve_ipc_stream_with_session};
use crate::stage_memo::StageMemoCache;
use crate::te_placement::{
    TeGpuTopologyPolicy, TePlacementMode, TePlacementRouter, VisibleGpuInfo, discover_visible_gpus,
};
use crate::ulysses_runtime::UlyssesRuntime;
use crate::vram_authority::{GpuMemoryAuthority, ModelResidencyTier};

#[cfg(any(feature = "cuda", feature = "metal"))]
use crate::warm_cache::SharedFlux2VaeCache;

/// Error returned when a queued lane/gang wait is interrupted by cooperative cancellation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LaneWaitCancelled;

impl fmt::Display for LaneWaitCancelled {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("GPU lane wait cancelled before execution began")
    }
}

impl std::error::Error for LaneWaitCancelled {}

#[derive(Debug, Clone)]
struct ActiveLaneHolder {
    lease_id: u64,
    #[allow(dead_code)]
    job_id: String,
    is_gang: bool,
    is_stage: bool,
}

#[derive(Debug, Clone)]
struct PendingGang {
    ticket: u64,
    gpus: Vec<i32>,
}

/// Cumulative and point-in-time observability metrics for [`GpuLaneScheduler`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LaneSchedulerSnapshot {
    pub managed_gpus: Vec<i32>,
    pub busy_gpus: Vec<i32>,
    pub active_single_gpu: usize,
    pub active_gangs: usize,
    pub pending_gangs: usize,
    pub max_concurrent_single_gpu: usize,
    pub total_single_gpu_completed: u64,
    pub total_gang_completed: u64,
    /// Invariant monitor: number of times a gang and a single-GPU job ever overlapped on any GPU
    /// (must always be `0`).
    pub gang_single_overlap_violations: u64,
}

struct LaneSchedulerState {
    managed_gpus: BTreeSet<i32>,
    busy: BTreeMap<i32, ActiveLaneHolder>,
    /// Logical GPU ordinals currently owned by Engine for external executors (e.g. standalone
    /// `cozy-llama`, `cl-1414` SC-8); never eligible for non-blocking peer stage leases.
    external_busy: BTreeSet<i32>,
    next_ticket: u64,
    next_lease_id: u64,
    pending_gangs: VecDeque<PendingGang>,
    active_single_gpu: usize,
    active_stages: usize,
    active_gangs: usize,
    max_concurrent_single_gpu: usize,
    total_single_gpu_completed: u64,
    total_gang_completed: u64,
    gang_single_overlap_violations: u64,
}

impl LaneSchedulerState {
    fn new(gpu_ids: &[i32]) -> Self {
        let managed_gpus = gpu_ids.iter().copied().collect();
        Self {
            managed_gpus,
            busy: BTreeMap::new(),
            external_busy: BTreeSet::new(),
            next_ticket: 1,
            next_lease_id: 1,
            pending_gangs: VecDeque::new(),
            active_single_gpu: 0,
            active_stages: 0,
            active_gangs: 0,
            max_concurrent_single_gpu: 0,
            total_single_gpu_completed: 0,
            total_gang_completed: 0,
            gang_single_overlap_violations: 0,
        }
    }

    fn has_pending_gang_overlapping(&self, target_gpus: &[i32]) -> bool {
        self.pending_gangs
            .iter()
            .any(|gang| gang.gpus.iter().any(|g| target_gpus.contains(g)))
    }

    fn has_earlier_pending_gang_overlapping(&self, ticket: u64, target_gpus: &[i32]) -> bool {
        self.pending_gangs
            .iter()
            .any(|gang| gang.ticket < ticket && gang.gpus.iter().any(|g| target_gpus.contains(g)))
    }

    fn all_idle(&self, target_gpus: &[i32]) -> bool {
        target_gpus.iter().all(|g| !self.busy.contains_key(g))
    }

    fn snapshot(&self) -> LaneSchedulerSnapshot {
        LaneSchedulerSnapshot {
            managed_gpus: self.managed_gpus.iter().copied().collect(),
            busy_gpus: self.busy.keys().copied().collect(),
            active_single_gpu: self.active_single_gpu,
            active_gangs: self.active_gangs,
            pending_gangs: self.pending_gangs.len(),
            max_concurrent_single_gpu: self.max_concurrent_single_gpu,
            total_single_gpu_completed: self.total_single_gpu_completed,
            total_gang_completed: self.total_gang_completed,
            gang_single_overlap_violations: self.gang_single_overlap_violations,
        }
    }
}

fn normalize_target_gpus(target_gpus: &[i32]) -> Vec<i32> {
    let mut gpus: Vec<i32> = target_gpus.to_vec();
    gpus.sort_unstable();
    gpus.dedup();
    if gpus.is_empty() {
        gpus.push(0);
    }
    gpus
}

/// Starvation-free in-process multi-GPU lane & Ulysses gang scheduler.
///
/// - Disjoint single-GPU jobs (e.g. `[0]` and `[1]`) acquire simultaneously and execute genuinely
///   in parallel on independent worker threads.
/// - Multi-GPU gang jobs (e.g. `[0, 1]`) enqueue a FIFO gang ticket that stops new single-GPU jobs
///   on those GPUs from cutting ahead, waits cleanly for in-flight single-GPU jobs to finish
///   (zero process kills, zero CUDA context teardown), acquires all gang GPUs atomically, and
///   wakes all waiters on drop.
pub struct GpuLaneScheduler {
    state: Mutex<LaneSchedulerState>,
    condvar: Condvar,
}

impl GpuLaneScheduler {
    pub fn new(gpu_ids: &[i32]) -> Self {
        Self {
            state: Mutex::new(LaneSchedulerState::new(gpu_ids)),
            condvar: Condvar::new(),
        }
    }

    /// Wake any waiters (e.g. after a cooperative cancellation flag flips).
    pub fn notify_all(&self) {
        self.condvar.notify_all();
    }

    /// Register visible GPU ordinals so peer routers and diagnostics see all node GPUs even
    /// before a lane first executes on them.
    pub fn register_managed_gpus(&self, gpu_ids: &[i32]) {
        if gpu_ids.is_empty() {
            return;
        }
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        for &g in gpu_ids {
            st.managed_gpus.insert(g);
        }
    }

    /// Return all GPU ordinals known to this scheduler in ascending order.
    pub fn managed_gpus(&self) -> Vec<i32> {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .managed_gpus
            .iter()
            .copied()
            .collect()
    }

    /// Update the set of logical GPU ordinals currently owned by Engine for external executors
    /// (`cl-1414` SC-8).
    pub fn set_external_busy_gpus(&self, gpu_ids: &[i32]) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.external_busy = gpu_ids.iter().copied().collect();
    }

    /// Returns `true` if `gpu_id` is currently marked busy externally by Engine (`cl-1414` SC-8).
    pub fn is_external_busy(&self, gpu_id: i32) -> bool {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .external_busy
            .contains(&gpu_id)
    }

    /// Strictly non-blocking stage lease acquisition on a single peer GPU `gpu_id`.
    ///
    /// Succeeds iff `gpu_id` is currently idle (`!busy.contains_key(&gpu_id)`), NOT marked
    /// busy externally by Engine (`!external_busy.contains(&gpu_id)`), AND has no pending
    /// multi-GPU Ulysses gang overlapping `gpu_id`. Never blocks on `condvar`, guaranteeing zero
    /// hold-and-wait deadlock cycles when called by a thread already holding a
    /// [`LaneExecutionGuard`] on another GPU.
    pub fn try_acquire_stage_nonblocking(
        self: &Arc<Self>,
        gpu_id: i32,
        job_id: impl Into<String>,
    ) -> Option<LaneExecutionGuard> {
        let gpus = [gpu_id];
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.managed_gpus.insert(gpu_id);
        if st.external_busy.contains(&gpu_id)
            || !st.all_idle(&gpus)
            || st.has_pending_gang_overlapping(&gpus)
        {
            return None;
        }
        let lease_id = st.next_lease_id;
        st.next_lease_id = st.next_lease_id.saturating_add(1);
        st.busy.insert(
            gpu_id,
            ActiveLaneHolder {
                lease_id,
                job_id: job_id.into(),
                is_gang: false,
                is_stage: true,
            },
        );
        st.active_stages += 1;
        drop(st);
        Some(LaneExecutionGuard {
            scheduler: Arc::clone(self),
            gpus: vec![gpu_id],
            lease_id,
            is_gang: false,
            is_stage: true,
        })
    }

    /// Returns `true` if `gpu_id` currently has an active single-GPU or gang execution lease.
    pub fn is_gpu_busy(&self, gpu_id: i32) -> bool {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .busy
            .contains_key(&gpu_id)
    }

    /// Returns `true` if a waiting multi-GPU gang is currently draining any GPU in `target_gpus`.
    pub fn has_pending_gang_overlapping(&self, target_gpus: &[i32]) -> bool {
        let gpus = normalize_target_gpus(target_gpus);
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .has_pending_gang_overlapping(&gpus)
    }

    /// Point-in-time scheduler snapshot for diagnostics and tests.
    pub fn snapshot(&self) -> LaneSchedulerSnapshot {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .snapshot()
    }

    /// Acquire an exclusive RAII execution lease across `target_gpus`.
    pub fn acquire(
        self: &Arc<Self>,
        target_gpus: &[i32],
        job_id: impl Into<String>,
    ) -> LaneExecutionGuard {
        self.acquire_with_cancel(target_gpus, job_id, None)
            .expect("uncancellable lane acquire cannot return LaneWaitCancelled")
    }

    /// Acquire an exclusive RAII execution lease across `target_gpus`, honoring an optional
    /// cooperative cancellation flag while waiting.
    pub fn acquire_with_cancel(
        self: &Arc<Self>,
        target_gpus: &[i32],
        job_id: impl Into<String>,
        cancelled: Option<&AtomicBool>,
    ) -> std::result::Result<LaneExecutionGuard, LaneWaitCancelled> {
        let gpus = normalize_target_gpus(target_gpus);
        let is_gang = gpus.len() > 1;
        let job_id = job_id.into();

        if cancelled.is_some_and(|flag| flag.load(Ordering::Acquire)) {
            return Err(LaneWaitCancelled);
        }

        // Declared BEFORE `st` so on panic/unwind `st` drops first and then `PendingGangGuard`
        // safely locks `self.state`, removes any leaked gang ticket, and wakes waiters.
        struct PendingGangGuard<'a> {
            scheduler: &'a GpuLaneScheduler,
            ticket: Option<u64>,
        }
        impl Drop for PendingGangGuard<'_> {
            fn drop(&mut self) {
                if let Some(ticket) = self.ticket.take() {
                    let mut st = self
                        .scheduler
                        .state
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    st.pending_gangs.retain(|g| g.ticket != ticket);
                    drop(st);
                    self.scheduler.condvar.notify_all();
                }
            }
        }
        let mut pending_guard = PendingGangGuard {
            scheduler: self,
            ticket: None,
        };

        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        for &g in &gpus {
            st.managed_gpus.insert(g);
        }

        // Multi-GPU gang requests enqueue a FIFO barrier ticket immediately so in-flight
        // single-GPU jobs drain cleanly without being starved by new single-GPU arrivals.
        let gang_ticket = if is_gang {
            let ticket = st.next_ticket;
            st.next_ticket = st.next_ticket.saturating_add(1);
            st.pending_gangs.push_back(PendingGang {
                ticket,
                gpus: gpus.clone(),
            });
            pending_guard.ticket = Some(ticket);
            Some(ticket)
        } else {
            None
        };

        loop {
            if cancelled.is_some_and(|flag| flag.load(Ordering::Acquire)) {
                if let Some(ticket) = gang_ticket {
                    st.pending_gangs.retain(|g| g.ticket != ticket);
                    pending_guard.ticket = None;
                    self.condvar.notify_all();
                }
                return Err(LaneWaitCancelled);
            }

            let can_acquire = if let Some(ticket) = gang_ticket {
                st.all_idle(&gpus) && !st.has_earlier_pending_gang_overlapping(ticket, &gpus)
            } else {
                st.all_idle(&gpus) && !st.has_pending_gang_overlapping(&gpus)
            };

            if can_acquire {
                if let Some(ticket) = gang_ticket {
                    st.pending_gangs.retain(|g| g.ticket != ticket);
                    pending_guard.ticket = None;
                }
                let lease_id = st.next_lease_id;
                st.next_lease_id = st.next_lease_id.saturating_add(1);
                for &g in &gpus {
                    if let Some(existing) = st.busy.get(&g)
                        && (existing.is_gang != is_gang || existing.is_stage)
                    {
                        st.gang_single_overlap_violations =
                            st.gang_single_overlap_violations.saturating_add(1);
                    }
                    st.busy.insert(
                        g,
                        ActiveLaneHolder {
                            lease_id,
                            job_id: job_id.clone(),
                            is_gang,
                            is_stage: false,
                        },
                    );
                }
                if is_gang {
                    st.active_gangs += 1;
                } else {
                    st.active_single_gpu += 1;
                    st.max_concurrent_single_gpu =
                        st.max_concurrent_single_gpu.max(st.active_single_gpu);
                }
                drop(st);
                return Ok(LaneExecutionGuard {
                    scheduler: Arc::clone(self),
                    gpus,
                    lease_id,
                    is_gang,
                    is_stage: false,
                });
            }

            st = if cancelled.is_some() {
                let (guard, _) = self
                    .condvar
                    .wait_timeout(st, Duration::from_millis(20))
                    .unwrap_or_else(|e| e.into_inner());
                guard
            } else {
                self.condvar.wait(st).unwrap_or_else(|e| e.into_inner())
            };
        }
    }

    fn release(&self, gpus: &[i32], lease_id: u64, is_gang: bool, is_stage: bool) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        for &g in gpus {
            if st.busy.get(&g).is_some_and(|h| h.lease_id == lease_id) {
                st.busy.remove(&g);
            }
        }
        if is_stage {
            st.active_stages = st.active_stages.saturating_sub(1);
        } else if is_gang {
            st.active_gangs = st.active_gangs.saturating_sub(1);
            st.total_gang_completed = st.total_gang_completed.saturating_add(1);
        } else {
            st.active_single_gpu = st.active_single_gpu.saturating_sub(1);
            st.total_single_gpu_completed = st.total_single_gpu_completed.saturating_add(1);
        }
        drop(st);
        self.condvar.notify_all();
    }
}

/// RAII execution lease on one or more GPUs owned by [`GpuLaneScheduler`].
pub struct LaneExecutionGuard {
    scheduler: Arc<GpuLaneScheduler>,
    gpus: Vec<i32>,
    lease_id: u64,
    is_gang: bool,
    is_stage: bool,
}

impl LaneExecutionGuard {
    pub fn gpus(&self) -> &[i32] {
        &self.gpus
    }

    pub fn is_gang(&self) -> bool {
        self.is_gang
    }

    pub fn is_stage(&self) -> bool {
        self.is_stage
    }
}

impl Drop for LaneExecutionGuard {
    fn drop(&mut self) {
        self.scheduler
            .release(&self.gpus, self.lease_id, self.is_gang, self.is_stage);
    }
}

/// Thread-safe cross-lane demotion hook registered by each [`ExecutorSession`] lane in
/// [`NodeDaemonState`] so a multi-GPU Ulysses gang job can cleanly demote idle single-GPU sibling
/// models from VRAM -> shared Host RAM without IPC roundtrips or lock inversions.
pub trait DemotableLaneModel: Send + Sync {
    /// Construction name tracked in [`GpuMemoryAuthority`].
    fn construction_name(&self) -> &str;
    /// Physical/visible GPU ordinals currently holding this model's weights.
    fn gpu_ids(&self) -> Vec<i32>;
    /// Whether the underlying `WarmRunnerCache` is still alive.
    fn is_alive(&self) -> bool;
    /// Whether the model currently occupies GPU VRAM (`WarmResidency::Gpu`).
    fn is_gpu_resident(&self) -> bool;
    /// Demote this model from GPU VRAM to warm Host RAM (keeping pre-packed host-RAM weight slabs
    /// alive in Phase 1's shared host-RAM pool), or evict non-VMM models cleanly to `Cold`,
    /// returning estimated VRAM bytes released.
    fn demote_to_host_ram(&self) -> u64;
    /// Whether this model retains warm host-RAM weights after [`Self::demote_to_host_ram`]
    /// (`false` for non-VMM runners that drop GPU weights completely to `Cold`).
    fn is_host_ram_resident(&self) -> bool {
        true
    }
}

/// Summary of in-process VRAM quiescing performed on target GPUs ahead of a Ulysses gang job.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GangQuiesceReport {
    pub demoted_models: Vec<String>,
    pub demoted_vram_bytes: u64,
    pub trimmed_ephemeral_bytes: u64,
    pub reclaimed_llm_bytes: u64,
}

/// Default daemon-level [`PreLlmVramHost`] attached to every per-GPU [`SharedLlmClientCache`]
/// owned by [`NodeDaemonState`].
///
/// Uses `Weak<NodeDaemonState>` to avoid reference cycles and guarantees that even an idle peer
/// GPU selected for opportunistic TE placement cleanly trims ephemeral pools and demotes unleased
/// idle DiTs to Host RAM before `cozy-llama` plans GPU layers (preventing silent CPU offload / OOM).
struct DaemonDefaultPreLlmVramHost {
    node_state: Weak<NodeDaemonState>,
}

impl PreLlmVramHost for DaemonDefaultPreLlmVramHost {
    fn trim_ephemeral_pools(&self, device: i32) -> u64 {
        let Some(node) = self.node_state.upgrade() else {
            return 0;
        };
        node.vram_authority()
            .device(device)
            .map_or(0, |ctx| ctx.trim_all_idle_ephemeral_pools())
    }

    fn demote_idle_siblings_until(&self, device: i32, should_stop: &dyn Fn() -> bool) -> usize {
        let Some(node) = self.node_state.upgrade() else {
            return 0;
        };
        let empty_protected = BTreeSet::new();
        node.demote_idle_models_on_gpu_until(device, &empty_protected, should_stop)
    }
}

/// Filter discovered visible GPUs to an optional explicit ordinal allowlist (preserving discovered
/// `total_vram_bytes` when `--daemon --devices cuda:0,cuda:1` passes non-empty `gpu_ids`).
pub(crate) fn filter_discovered_gpus(
    discovered: Vec<VisibleGpuInfo>,
    filter_ordinals: Option<&[i32]>,
) -> Vec<VisibleGpuInfo> {
    match filter_ordinals {
        Some(allowed) if !allowed.is_empty() => discovered
            .into_iter()
            .filter(|info| allowed.contains(&info.ordinal))
            .collect(),
        _ => discovered,
    }
}

/// Process-wide state shared across every concurrent lane thread inside one node-wide
/// `cozy-runtime` daemon process.
pub struct NodeDaemonState {
    vram_authority: Arc<GpuMemoryAuthority>,
    scheduler: Arc<GpuLaneScheduler>,
    llm_clients: Arc<Mutex<BTreeMap<i32, SharedLlmClientCache>>>,
    default_pre_llm_vram_host: Arc<dyn PreLlmVramHost>,
    te_placement_router: Arc<TePlacementRouter>,
    pre_encode_cache: Arc<PreEncodeCache>,
    stage_memo_cache: Arc<StageMemoCache>,
    ulysses_runtime: Arc<UlyssesRuntime>,
    #[cfg(any(feature = "cuda", feature = "metal"))]
    shared_flux2_vae: SharedFlux2VaeCache,
    next_lane_id: AtomicU64,
    demotable_models: Mutex<BTreeMap<(u64, String), Arc<dyn DemotableLaneModel>>>,
    /// Per-device sticky CUDA poison tracking (`cl-1415` / RB-1; Owner decision 2026-12-18:
    /// harden Shape A): bit `1 << d` is set for poisoned GPU `0 <= d < 64` for lock-free fast
    /// checks while `poisoned_devices` holds all poisoned ordinals + their first fault reason.
    poisoned_device_mask: AtomicU64,
    poisoned_devices: std::sync::RwLock<BTreeMap<i32, String>>,
    /// Fallback process-wide poison latch used when a sticky fault cannot be attributed to a
    /// specific GPU ordinal (e.g. standalone/unattributed session).
    cuda_poisoned_all: AtomicBool,
    cuda_poisoned_reason: Mutex<Option<String>>,
    /// Encrypted/private project scopes that have touched this daemon (`cl-1416` / RB-3).
    touched_projects: Mutex<BTreeSet<String>>,
    /// Per-lane callbacks invoked by [`Self::forget_project`] so a `Command::ForgetProject`
    /// arriving on the control lane also clears queued/idle `prepared_apps` / `prepared_quantize`
    /// / `wasm_prepared` entries across every live lane in the daemon (`cl-1416` / RB-3).
    lane_forget_hooks: Mutex<BTreeMap<u64, Arc<dyn Fn(&str) -> usize + Send + Sync>>>,
}

impl NodeDaemonState {
    /// Create a fresh [`NodeDaemonState`] managing `gpu_ids` (`0..N-1`) with a single shared
    /// [`GpuMemoryAuthority`] (backed by Phase 1's global pinned host-RAM budget) and
    /// [`GpuLaneScheduler`].
    pub fn new(gpu_ids: &[i32]) -> Arc<Self> {
        Self::with_authority(Arc::new(GpuMemoryAuthority::new()), gpu_ids)
    }

    /// Create a [`NodeDaemonState`] using an explicit [`GpuMemoryAuthority`] (useful for
    /// deterministic capacity/budget testing).
    pub fn with_authority(vram_authority: Arc<GpuMemoryAuthority>, gpu_ids: &[i32]) -> Arc<Self> {
        Arc::new_cyclic(|weak_node| {
            let scheduler = Arc::new(GpuLaneScheduler::new(gpu_ids));
            let llm_clients: Arc<Mutex<BTreeMap<i32, SharedLlmClientCache>>> =
                Arc::new(Mutex::new(BTreeMap::new()));
            let default_pre_llm_vram_host: Arc<dyn PreLlmVramHost> =
                Arc::new(DaemonDefaultPreLlmVramHost {
                    node_state: weak_node.clone(),
                });
            let pre_encode_cache = PreEncodeCache::new();
            let llm_clients_lookup = Arc::clone(&llm_clients);
            let default_host_for_lookup = Arc::clone(&default_pre_llm_vram_host);
            let pre_encode_for_lookup = Arc::clone(&pre_encode_cache);
            let te_placement_router = TePlacementRouter::with_llm_lookup_and_policy(
                Arc::clone(&scheduler),
                Arc::clone(&vram_authority),
                TePlacementMode::Opportunistic,
                TeGpuTopologyPolicy::Auto,
                Arc::new(move |gpu_id| {
                    let mut map = llm_clients_lookup
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    map.entry(gpu_id)
                        .or_insert_with(|| {
                            let cache = SharedLlmClientCache::new();
                            cache.set_default_pre_llm_vram_host(Some(Arc::clone(
                                &default_host_for_lookup,
                            )));
                            cache.set_pre_encode_cache(Some(Arc::clone(&pre_encode_for_lookup)));
                            cache
                        })
                        .clone()
                }),
            );
            let pre_encode_for_reclaim = Arc::clone(&pre_encode_cache);
            te_placement_router.set_pre_encode_cancel_hook(Some(Arc::new(move |gpu_id| {
                pre_encode_for_reclaim.cancel_in_flight_on_gpu(gpu_id);
            })));
            Self {
                vram_authority,
                scheduler,
                llm_clients,
                default_pre_llm_vram_host,
                te_placement_router,
                pre_encode_cache,
                stage_memo_cache: StageMemoCache::new(),
                ulysses_runtime: Arc::new(UlyssesRuntime::new()),
                #[cfg(any(feature = "cuda", feature = "metal"))]
                shared_flux2_vae: SharedFlux2VaeCache::new(),
                next_lane_id: AtomicU64::new(1),
                demotable_models: Mutex::new(BTreeMap::new()),
                poisoned_device_mask: AtomicU64::new(0),
                poisoned_devices: std::sync::RwLock::new(BTreeMap::new()),
                cuda_poisoned_all: AtomicBool::new(false),
                cuda_poisoned_reason: Mutex::new(None),
                touched_projects: Mutex::new(BTreeSet::new()),
                lane_forget_hooks: Mutex::new(BTreeMap::new()),
            }
        })
    }

    /// Latch specific CUDA device(s) `devices` (plus every cached NCCL clique containing any of
    /// them) as permanently poisoned after a sticky fatal driver fault while allowing healthy
    /// sibling GPUs in the same daemon process to finish their in-flight invokes cleanly
    /// (`cl-1415` / RB-1; Owner decision 2026-12-18).
    ///
    /// When `devices` is empty (unattributed / standalone), latches process-wide poison.
    pub fn mark_devices_cuda_poisoned(&self, devices: &[i32], reason: impl Into<String>) {
        let reason = reason.into();
        {
            let mut guard = self
                .cuda_poisoned_reason
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if guard.is_none() {
                *guard = Some(reason.clone());
            }
        }
        if devices.is_empty() {
            self.cuda_poisoned_all.store(true, Ordering::Release);
            self.ulysses_runtime.clear_all();
            return;
        }
        let affected = self.ulysses_runtime.revoke_overlapping(devices);
        let mut map = self
            .poisoned_devices
            .write()
            .unwrap_or_else(|e| e.into_inner());
        for &dev in &affected {
            map.entry(dev).or_insert_with(|| reason.clone());
            if (0..64).contains(&dev) {
                self.poisoned_device_mask
                    .fetch_or(1u64 << (dev as u32), Ordering::Release);
            }
        }
    }

    /// Latch this OS process's CUDA context as permanently poisoned (unattributed / process-wide
    /// fallback). Prefer [`Self::mark_devices_cuda_poisoned`] whenever the faulting GPU ordinal(s)
    /// are known so healthy sibling GPUs can drain cleanly.
    pub fn mark_cuda_poisoned(&self, reason: impl Into<String>) {
        self.mark_devices_cuda_poisoned(&[], reason);
    }

    /// Returns `true` if `device` (or the whole process) has been latched CUDA-poisoned.
    pub fn is_device_cuda_poisoned(&self, device: i32) -> bool {
        if self.cuda_poisoned_all.load(Ordering::Acquire) {
            return true;
        }
        if (0..64).contains(&device) {
            return (self.poisoned_device_mask.load(Ordering::Acquire) & (1u64 << (device as u32)))
                != 0;
        }
        self.poisoned_devices
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .contains_key(&device)
    }

    /// Returns `true` if ANY device in `devices` (or the whole process) is latched CUDA-poisoned.
    pub fn any_device_cuda_poisoned(&self, devices: &[i32]) -> bool {
        if self.cuda_poisoned_all.load(Ordering::Acquire) {
            return true;
        }
        devices.iter().any(|&d| self.is_device_cuda_poisoned(d))
    }

    /// Returns `true` when process-wide (unattributed) poison has been latched.
    pub fn is_process_cuda_poisoned(&self) -> bool {
        self.cuda_poisoned_all.load(Ordering::Acquire)
    }

    /// Returns `true` once any device (or the whole process) has hit a sticky fatal CUDA fault.
    pub fn is_cuda_poisoned(&self) -> bool {
        if self.cuda_poisoned_all.load(Ordering::Acquire)
            || self.poisoned_device_mask.load(Ordering::Acquire) != 0
        {
            return true;
        }
        !self
            .poisoned_devices
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .is_empty()
    }

    /// First sticky CUDA fault reason recorded for any of `devices` (falling back to process-wide).
    pub fn cuda_poisoned_reason_for(&self, devices: &[i32]) -> Option<String> {
        if !devices.is_empty() {
            let map = self
                .poisoned_devices
                .read()
                .unwrap_or_else(|e| e.into_inner());
            for &d in devices {
                if let Some(reason) = map.get(&d) {
                    return Some(reason.clone());
                }
            }
        }
        self.cuda_poisoned_reason()
    }

    /// First sticky CUDA fault reason recorded for this process, if poisoned.
    pub fn cuda_poisoned_reason(&self) -> Option<String> {
        self.cuda_poisoned_reason
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Record that an encrypted/private project scope has run on this daemon (`cl-1416` / RB-3).
    pub fn record_project_scope(&self, project: &str) {
        if !project.is_empty() {
            self.touched_projects
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(project.to_owned());
        }
    }

    /// Register a per-lane hook that evicts project-scoped prepared requests on `ForgetProject`.
    pub fn register_lane_forget_hook(
        &self,
        lane_id: u64,
        hook: Arc<dyn Fn(&str) -> usize + Send + Sync>,
    ) {
        self.lane_forget_hooks
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(lane_id, hook);
    }

    /// Unregister a lane's `ForgetProject` hook when the lane session drops.
    pub fn unregister_lane_forget_hook(&self, lane_id: u64) {
        self.lane_forget_hooks
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&lane_id);
    }

    /// Evict all Tier-0 stage-memo entries, pre-encode cache entries, and per-lane prepared
    /// requests tagged with `project` across the entire daemon (`cl-1416` / RB-3).
    /// Returns `(stage_memo_dropped, pre_encode_dropped, prepared_dropped)`.
    pub fn forget_project(&self, project: &str) -> (usize, usize, usize) {
        self.touched_projects
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(project);
        let stage_dropped = self.stage_memo_cache.forget_project(project);
        let pre_dropped = self.pre_encode_cache.forget_project(project);
        let hooks: Vec<Arc<dyn Fn(&str) -> usize + Send + Sync>> = self
            .lane_forget_hooks
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .cloned()
            .collect();
        let mut prepared_dropped = 0usize;
        for hook in hooks {
            prepared_dropped += hook(project);
        }
        (stage_dropped, pre_dropped, prepared_dropped)
    }

    /// Allocate a unique monotonic lane identifier inside this daemon process.
    pub fn allocate_lane_id(&self) -> u64 {
        self.next_lane_id.fetch_add(1, Ordering::Relaxed)
    }

    /// Shared node-wide [`GpuMemoryAuthority`] spanning all GPUs `0..N-1`.
    pub fn vram_authority(&self) -> Arc<GpuMemoryAuthority> {
        Arc::clone(&self.vram_authority)
    }

    /// Shared in-process multi-GPU lane & gang scheduler.
    pub fn scheduler(&self) -> Arc<GpuLaneScheduler> {
        Arc::clone(&self.scheduler)
    }

    /// Shared intra-node opportunistic TE placement router.
    pub fn te_placement_router(&self) -> Arc<TePlacementRouter> {
        Arc::clone(&self.te_placement_router)
    }

    /// Shared multi-GPU Ulysses runtime (cached NCCL cliques, persistent per-GPU `RankPool`,
    /// RAII cancel guards, and follower DiT-only warm caches).
    pub fn ulysses_runtime(&self) -> Arc<UlyssesRuntime> {
        Arc::clone(&self.ulysses_runtime)
    }

    /// Shared bounded, TTL-evicted, single-flight in-memory `PreEncodeText` cache.
    pub fn pre_encode_cache(&self) -> Arc<PreEncodeCache> {
        Arc::clone(&self.pre_encode_cache)
    }

    /// Shared process-wide Tier 0 stage memoization host-RAM LRU cache (`stage/1`).
    pub fn stage_memo_cache(&self) -> Arc<StageMemoCache> {
        Arc::clone(&self.stage_memo_cache)
    }

    /// Whether pipelined `PreEncodeText` overlap is enabled for this daemon (`COZY_PRE_ENCODE`).
    pub fn pre_encode_enabled(&self) -> bool {
        true
    }

    /// Discover visible CUDA GPUs on this host (respecting `CUDA_VISIBLE_DEVICES`, without
    /// creating primary CUDA contexts), optionally filtered to `filter_ordinals`, and register
    /// their ordinals and real physical VRAM totals in `GpuLaneScheduler`, `GpuMemoryAuthority`,
    /// and `TePlacementRouter`.
    pub fn discover_and_register_gpus(
        &self,
        filter_ordinals: Option<&[i32]>,
    ) -> Vec<VisibleGpuInfo> {
        let discovered = filter_discovered_gpus(discover_visible_gpus(), filter_ordinals);
        if discovered.is_empty() {
            return discovered;
        }
        let ordinals: Vec<i32> = discovered.iter().map(|g| g.ordinal).collect();
        self.scheduler.register_managed_gpus(&ordinals);
        for info in &discovered {
            self.vram_authority
                .get_or_create_device(info.ordinal, info.total_vram_bytes);
        }
        self.te_placement_router.register_gpus(&discovered);
        discovered
    }

    /// Discover all visible CUDA GPUs on this host (respecting `CUDA_VISIBLE_DEVICES`, without
    /// creating primary CUDA contexts) and register them in `GpuLaneScheduler`,
    /// `GpuMemoryAuthority`, and `TePlacementRouter`.
    pub fn discover_and_register_visible_gpus(&self) -> Vec<VisibleGpuInfo> {
        self.discover_and_register_gpus(None)
    }

    /// Shared process-wide Flux2 VAE cache (internally keyed per physical GPU ordinal).
    #[cfg(any(feature = "cuda", feature = "metal"))]
    pub(crate) fn shared_flux2_vae(&self) -> SharedFlux2VaeCache {
        self.shared_flux2_vae.clone()
    }

    /// Return the isolated 1:1 parent-owned `cozy-llama` sidecar cache for physical GPU `gpu_id`.
    ///
    /// Keeping one [`SharedLlmClientCache`] per physical GPU eliminates lock contention between
    /// concurrent single-GPU lanes on GPU 0 and GPU 1 while preserving strict C++ crash isolation.
    pub fn llm_client_for_gpu(&self, gpu_id: i32) -> SharedLlmClientCache {
        let mut map = self.llm_clients.lock().unwrap_or_else(|e| e.into_inner());
        map.entry(gpu_id)
            .or_insert_with(|| {
                let cache = SharedLlmClientCache::new();
                cache.set_default_pre_llm_vram_host(Some(Arc::clone(
                    &self.default_pre_llm_vram_host,
                )));
                cache.set_pre_encode_cache(Some(Arc::clone(&self.pre_encode_cache)));
                cache
            })
            .clone()
    }

    /// Drain all per-GPU `cozy-llama` sidecar caches on daemon shutdown so every child and
    /// detached shared sidecar process is terminated and reaped cleanly (freeing 100% of VRAM).
    pub fn shutdown_all_llm_clients(&self) {
        self.pre_encode_cache.cancel_all();
        let clients: Vec<SharedLlmClientCache> = {
            let mut map = self.llm_clients.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *map).into_values().collect()
        };
        for cache in clients {
            cache.shutdown_and_terminate();
        }
    }

    /// Register a lane's warm construction for cross-lane gang demotion.
    pub fn register_demotable_model(&self, lane_id: u64, model: Arc<dyn DemotableLaneModel>) {
        let key = (lane_id, model.construction_name().to_owned());
        let mut map = self
            .demotable_models
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        map.retain(|_, m| m.is_alive());
        map.insert(key, model);
    }

    /// Unregister a single construction owned by `lane_id`.
    pub fn unregister_model(&self, lane_id: u64, construction: &str) {
        let mut map = self
            .demotable_models
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        map.remove(&(lane_id, construction.to_owned()));
    }

    /// Unregister all constructions owned by `lane_id` (called on lane teardown).
    pub fn unregister_lane_models(&self, lane_id: u64) {
        let mut map = self
            .demotable_models
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        map.retain(|(id, _), m| *id != lane_id && m.is_alive());
    }

    /// Returns `true` when NO other lane (excluding `exclude_lane_id`) holds a live GPU-resident
    /// model on `gpu_id` AND `gpu_id` has no active execution lease in `GpuLaneScheduler`.
    ///
    /// Guards GPU-wide idle reclamation (`shared_flux2_vae.clear_device`, `reclaim_gpu_idle`,
    /// `cozy-llama` sidecar eviction) so one lane's release/map/drop never tears down shared
    /// caches or sidecars out from under an active or GPU-resident sibling lane on the same GPU.
    pub fn is_gpu_quiescent_across_lanes(&self, gpu_id: i32, exclude_lane_id: Option<u64>) -> bool {
        if self.scheduler.is_gpu_busy(gpu_id) {
            return false;
        }
        let mut map = self
            .demotable_models
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        map.retain(|_, m| m.is_alive());
        !map.iter().any(|((lane_id, _), m)| {
            exclude_lane_id.is_none_or(|excluded| *lane_id != excluded)
                && m.is_gpu_resident()
                && m.gpu_ids().contains(&gpu_id)
        })
    }

    /// Returns `true` if any sibling lane (`lane_id != exclude_lane_id`) currently registers
    /// `construction` on `gpu_id`.
    pub fn has_other_lane_model_on_gpu(
        &self,
        gpu_id: i32,
        construction: &str,
        exclude_lane_id: u64,
    ) -> bool {
        let mut map = self
            .demotable_models
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        map.retain(|_, m| m.is_alive());
        map.iter().any(|((lane_id, name), m)| {
            *lane_id != exclude_lane_id && name == construction && m.gpu_ids().contains(&gpu_id)
        })
    }

    /// Demote an idle GPU-resident sibling model named `construction` on `gpu_id` owned by a
    /// different lane (`lane_id != exclude_lane_id`) into shared Host RAM, updating
    /// `vram_authority`. Returns `Some(freed_bytes)` when a sibling model was demoted.
    pub fn demote_sibling_model_on_gpu(
        &self,
        gpu_id: i32,
        construction: &str,
        exclude_lane_id: u64,
    ) -> Option<u64> {
        let candidate: Option<Arc<dyn DemotableLaneModel>> = {
            let mut map = self
                .demotable_models
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            map.retain(|_, m| m.is_alive());
            map.iter()
                .find(|((lane_id, name), m)| {
                    *lane_id != exclude_lane_id
                        && name == construction
                        && m.is_gpu_resident()
                        && m.gpu_ids().contains(&gpu_id)
                })
                .map(|(_, m)| Arc::clone(m))
        };
        let model = candidate?;
        let model_gpus = model.gpu_ids();
        let has_active_lease = model_gpus.iter().any(|&g| {
            self.vram_authority
                .device(g)
                .and_then(|ctx| ctx.model(construction))
                .is_some_and(|rec| rec.active_leases > 0)
        });
        if has_active_lease {
            return None;
        }
        let freed = model.demote_to_host_ram();
        let next_tier = if model.is_host_ram_resident() {
            ModelResidencyTier::HostRam
        } else {
            ModelResidencyTier::Cold
        };
        for &g in &model_gpus {
            if let Some(ctx) = self.vram_authority.device(g) {
                let prev = ctx.model(construction);
                let peak = prev.as_ref().map_or(0, |r| r.verified_peak_vram_bytes);
                let host_bytes = if next_tier == ModelResidencyTier::HostRam {
                    prev.as_ref()
                        .map(|r| {
                            if r.host_ram_bytes > 0 {
                                r.host_ram_bytes
                            } else {
                                r.weight_vram_bytes.max(freed)
                            }
                        })
                        .unwrap_or(freed)
                } else {
                    0
                };
                let seq = prev.as_ref().map_or(0, |r| r.last_used_seq);
                ctx.set_model_residency(construction, next_tier, 0, peak, host_bytes, seq);
            }
        }
        Some(freed)
    }

    /// Quiesce idle sibling GPU models, ephemeral pools, and idle `cozy-llama` sidecars across
    /// `target_gpus` ahead of a multi-GPU Ulysses gang execution.
    ///
    /// Demotes idle sibling models from VRAM -> shared Host RAM (zero process teardown, zero CUDA
    /// context destruction, <1s PCIe restore when single-GPU jobs resume). Never touches protected
    /// constructions or models holding active leases in [`GpuMemoryAuthority`].
    pub fn quiesce_gpus_for_gang(
        &self,
        target_gpus: &[i32],
        protected_models: &BTreeSet<String>,
    ) -> GangQuiesceReport {
        let gpus = normalize_target_gpus(target_gpus);
        let mut report = GangQuiesceReport::default();
        self.ulysses_runtime
            .clique_cache()
            .release_idle_workspaces_for_devices(&gpus);

        // 1. Collect candidate demotable sibling models outside the execution path.
        let candidates: Vec<Arc<dyn DemotableLaneModel>> = {
            let mut map = self
                .demotable_models
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            map.retain(|_, m| m.is_alive());
            map.values()
                .filter(|m| {
                    !protected_models.contains(m.construction_name())
                        && m.is_gpu_resident()
                        && m.gpu_ids().iter().any(|g| gpus.contains(g))
                })
                .cloned()
                .collect()
        };

        for model in candidates {
            let name = model.construction_name().to_owned();
            let model_gpus = model.gpu_ids();
            let has_active_lease = model_gpus.iter().any(|&g| {
                self.vram_authority
                    .device(g)
                    .and_then(|ctx| ctx.model(&name))
                    .is_some_and(|rec| rec.active_leases > 0)
            });
            if has_active_lease {
                continue;
            }
            let freed = model.demote_to_host_ram();
            let next_tier = if model.is_host_ram_resident() {
                ModelResidencyTier::HostRam
            } else {
                ModelResidencyTier::Cold
            };
            for &g in &model_gpus {
                if let Some(ctx) = self.vram_authority.device(g) {
                    let prev = ctx.model(&name);
                    let peak = prev.as_ref().map_or(0, |r| r.verified_peak_vram_bytes);
                    let host_bytes = if next_tier == ModelResidencyTier::HostRam {
                        prev.as_ref()
                            .map(|r| {
                                if r.host_ram_bytes > 0 {
                                    r.host_ram_bytes
                                } else {
                                    r.weight_vram_bytes.max(freed)
                                }
                            })
                            .unwrap_or(freed)
                    } else {
                        0
                    };
                    let seq = prev.as_ref().map_or(0, |r| r.last_used_seq);
                    ctx.set_model_residency(&name, next_tier, 0, peak, host_bytes, seq);
                }
            }
            report.demoted_models.push(name);
            report.demoted_vram_bytes = report.demoted_vram_bytes.saturating_add(freed);
        }

        // 2. Trim idle registered ephemeral pools (cuDNN scratch, CUDA graph mempool, VMM scratch,
        //    shared Flux2 VAE cache) on every target GPU.
        for &gpu_id in &gpus {
            if let Some(ctx) = self.vram_authority.device(gpu_id) {
                report.trimmed_ephemeral_bytes = report
                    .trimmed_ephemeral_bytes
                    .saturating_add(ctx.trim_all_idle_ephemeral_pools());
            }
        }

        // 3. Reclaim idle parent-owned `cozy-llama` sidecars on target GPUs via RPC.
        let llm_targets: Vec<(i32, SharedLlmClientCache)> = {
            let map = self.llm_clients.lock().unwrap_or_else(|e| e.into_inner());
            gpus.iter()
                .filter_map(|&g| map.get(&g).cloned().map(|cache| (g, cache)))
                .collect()
        };
        for (gpu_id, cache) in llm_targets {
            if cache.is_in_flight() {
                continue;
            }
            #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
            let freed =
                cache.reclaim_idle_if_above(gpu_id, SOFT_UNLOAD_RESIDUAL_LIMIT_BYTES, false);
            #[cfg(not(all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
            let freed = 0u64;
            report.reclaimed_llm_bytes = report.reclaimed_llm_bytes.saturating_add(freed);
            if let Some(ctx) = self.vram_authority.device(gpu_id)
                && let Some(snap) = cache.last_memory_snapshot()
            {
                ctx.update_llm_from_rpc_snapshot(&snap, cache.is_in_flight());
            }
        }

        report
    }

    /// Demote idle GPU-resident models on `gpu_id` (excluding `protected_models` and any model
    /// holding an active lease in [`GpuMemoryAuthority`]) to shared Host RAM in LRU order
    /// (oldest `last_used_seq` first), stopping early as soon as `should_stop()` returns `true`.
    ///
    /// Used by pre-LLM VRAM relief (`SharedLlmClientCache::ensure_vram_for_llm_load`) so idle
    /// sibling DiT/VAE models yield VRAM before an incoming model's own weights are demoted.
    pub fn demote_idle_models_on_gpu_until(
        &self,
        gpu_id: i32,
        protected_models: &BTreeSet<String>,
        should_stop: &dyn Fn() -> bool,
    ) -> usize {
        let mut candidates: Vec<(u64, Arc<dyn DemotableLaneModel>)> = {
            let mut map = self
                .demotable_models
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            map.retain(|_, m| m.is_alive());
            map.values()
                .filter(|m| {
                    !protected_models.contains(m.construction_name())
                        && m.is_gpu_resident()
                        && m.gpu_ids().contains(&gpu_id)
                })
                .map(|m| {
                    let seq = self
                        .vram_authority
                        .device(gpu_id)
                        .and_then(|ctx| ctx.model(m.construction_name()))
                        .map_or(0, |rec| rec.last_used_seq);
                    (seq, Arc::clone(m))
                })
                .collect()
        };
        candidates.sort_by_key(|(seq, _)| *seq);

        let mut demoted = 0usize;
        for (_, model) in candidates {
            if should_stop() {
                break;
            }
            let name = model.construction_name().to_owned();
            let model_gpus = model.gpu_ids();
            let has_active_lease = model_gpus.iter().any(|&g| {
                self.vram_authority
                    .device(g)
                    .and_then(|ctx| ctx.model(&name))
                    .is_some_and(|rec| rec.active_leases > 0)
            });
            if has_active_lease {
                continue;
            }
            let freed = model.demote_to_host_ram();
            let next_tier = if model.is_host_ram_resident() {
                ModelResidencyTier::HostRam
            } else {
                ModelResidencyTier::Cold
            };
            for &g in &model_gpus {
                if let Some(ctx) = self.vram_authority.device(g) {
                    let prev = ctx.model(&name);
                    let peak = prev.as_ref().map_or(0, |r| r.verified_peak_vram_bytes);
                    let host_bytes = if next_tier == ModelResidencyTier::HostRam {
                        prev.as_ref()
                            .map(|r| {
                                if r.host_ram_bytes > 0 {
                                    r.host_ram_bytes
                                } else {
                                    r.weight_vram_bytes.max(freed)
                                }
                            })
                            .unwrap_or(freed)
                    } else {
                        0
                    };
                    let seq = prev.as_ref().map_or(0, |r| r.last_used_seq);
                    ctx.set_model_residency(&name, next_tier, 0, peak, host_bytes, seq);
                }
            }
            demoted += 1;
        }
        demoted
    }
}

/// Multi-lane node-wide `cozy-runtime` daemon accepting concurrent `executor-api` IPC lane
/// connections inside a single OS process owning GPUs `0..N-1`.
pub struct NodeDaemon {
    config: ServerConfig,
    state: Arc<NodeDaemonState>,
    shutdown: Arc<AtomicBool>,
}

impl NodeDaemon {
    pub fn new(config: ServerConfig, gpu_ids: &[i32]) -> Self {
        let state = NodeDaemonState::new(gpu_ids);
        let filter = (!gpu_ids.is_empty()).then_some(gpu_ids);
        state.discover_and_register_gpus(filter);
        Self {
            config,
            state,
            shutdown: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn with_state(config: ServerConfig, state: Arc<NodeDaemonState>) -> Self {
        Self {
            config,
            state,
            shutdown: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn state(&self) -> Arc<NodeDaemonState> {
        Arc::clone(&self.state)
    }

    pub fn shutdown_handle(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.shutdown)
    }

    /// Accept concurrent `executor-api` lane connections from `listener` until shutdown,
    /// running each lane on its own worker thread sharing `self.state`.
    pub fn serve_listener(&self, listener: &LocalListener) -> Result<()> {
        let own = Birth::own()
            .and_then(|birth| Exact::open(&birth))
            .map_err(std::io::Error::from)?
            .ok_or_else(|| {
                std::io::Error::other("failed to open current process handle for IPC accept")
            })?;
        let mut workers: Vec<std::thread::JoinHandle<()>> = Vec::new();
        // Keep the accept loop alive while healthy sibling lanes are draining on a single-GPU
        // device poison (`cl-1415` / RB-1); exit only on explicit shutdown or unattributed
        // process-wide poison.
        while !self.shutdown.load(Ordering::Acquire) && !self.state.is_process_cuda_poisoned() {
            workers.retain(|h| !h.is_finished());
            let stream = match listener.accept_unless(&own) {
                Ok(Some(stream)) => stream,
                Ok(None) => break,
                Err(err)
                    if self.shutdown.load(Ordering::Acquire)
                        || self.state.is_process_cuda_poisoned() =>
                {
                    let _ = err;
                    break;
                }
                Err(err) => return Err(Error::Io(err.into())),
            };
            if self.shutdown.load(Ordering::Acquire) || self.state.is_process_cuda_poisoned() {
                break;
            }
            let lane_id = self.state.allocate_lane_id();
            let lane_cfg = self.config.clone();
            let lane_state = Arc::clone(&self.state);
            let handle = std::thread::Builder::new()
                .name(format!("cozy-runtime-lane-{lane_id}"))
                .spawn(move || {
                    let session =
                        ExecutorSession::new_in_daemon(lane_cfg, lane_state, lane_id, None);
                    if let Err(err) = serve_ipc_stream_with_session(stream, session) {
                        tracing::debug!(lane_id, error = %err, "node daemon lane closed");
                    }
                })
                .map_err(Error::Io)?;
            workers.push(handle);
        }
        for handle in workers {
            let _ = handle.join();
        }
        self.state.shutdown_all_llm_clients();
        Ok(())
    }

    /// Bind a cross-platform `LocalListener` at `endpoint` and serve concurrent multi-lane
    /// `executor-api` connections until shutdown.
    pub fn serve_listen(&self, endpoint: &Path) -> Result<()> {
        let listener = LocalListener::bind(endpoint).map_err(std::io::Error::from)?;
        #[cfg(unix)]
        struct SocketCleanup<'a>(&'a Path);
        #[cfg(unix)]
        impl Drop for SocketCleanup<'_> {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(self.0);
            }
        }
        #[cfg(unix)]
        let _cleanup = SocketCleanup(endpoint);

        self.serve_listener(&listener)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vram_authority::{
        EphemeralPoolKind, EphemeralVramPool, ModelVramRecord, TrackedEphemeralPool,
    };
    use std::sync::Barrier;

    const GIB: u64 = 1024 * 1024 * 1024;

    struct MockDemotableModel {
        name: String,
        gpu_id: i32,
        weight_bytes: u64,
        on_gpu: AtomicBool,
        demote_count: AtomicU64,
        promote_count: AtomicU64,
    }

    impl MockDemotableModel {
        fn new(name: &str, gpu_id: i32, weight_bytes: u64) -> Arc<Self> {
            Arc::new(Self {
                name: name.to_owned(),
                gpu_id,
                weight_bytes,
                on_gpu: AtomicBool::new(true),
                demote_count: AtomicU64::new(0),
                promote_count: AtomicU64::new(0),
            })
        }

        fn ensure_promoted(&self, authority: &GpuMemoryAuthority, seq: u64) {
            if !self.on_gpu.swap(true, Ordering::AcqRel) {
                self.promote_count.fetch_add(1, Ordering::AcqRel);
            }
            let ctx = authority.get_or_create_device(self.gpu_id, 80 * GIB);
            ctx.set_model_residency(
                &self.name,
                ModelResidencyTier::Gpu,
                self.weight_bytes,
                self.weight_bytes + 4 * GIB,
                self.weight_bytes,
                seq,
            );
        }
    }

    impl DemotableLaneModel for MockDemotableModel {
        fn construction_name(&self) -> &str {
            &self.name
        }

        fn gpu_ids(&self) -> Vec<i32> {
            vec![self.gpu_id]
        }

        fn is_alive(&self) -> bool {
            true
        }

        fn is_gpu_resident(&self) -> bool {
            self.on_gpu.load(Ordering::Acquire)
        }

        fn demote_to_host_ram(&self) -> u64 {
            if self.on_gpu.swap(false, Ordering::AcqRel) {
                self.demote_count.fetch_add(1, Ordering::AcqRel);
                self.weight_bytes
            } else {
                0
            }
        }
    }

    #[test]
    fn mixed_workload_stress_10_images_plus_3_two_gpu_videos_on_2_gpus() {
        // Paul's exact mixed-workload stress scenario on a 2x 80 GiB H100 machine:
        // - 10 single-GPU image jobs across GPU 0 and GPU 1
        // - 3 two-GPU MiniMax-H3 Ulysses gang video jobs spanning [0, 1]
        // All running inside ONE `NodeDaemonState` sharing ONE `GpuMemoryAuthority` and ONE
        // `GpuLaneScheduler` (32 GiB shared host-RAM budget).
        let authority = Arc::new(GpuMemoryAuthority::with_host_ram_budget_bytes(64 * GIB));
        let gpu0 = authority.get_or_create_device(0, 80 * GIB);
        let gpu1 = authority.get_or_create_device(1, 80 * GIB);

        // Pre-seed two heavy 24 GiB image models on GPU 0 and GPU 1 + 2 GiB ephemeral pools each.
        let model_gpu0 = MockDemotableModel::new("flux2-dev-gpu0", 0, 24 * GIB);
        let model_gpu1 = MockDemotableModel::new("qwen-image-2-gpu1", 1, 24 * GIB);
        gpu0.upsert_model(ModelVramRecord {
            name: "flux2-dev-gpu0".into(),
            residency: ModelResidencyTier::Gpu,
            weight_vram_bytes: 24 * GIB,
            verified_peak_vram_bytes: 28 * GIB,
            host_ram_bytes: 24 * GIB,
            last_used_seq: 1,
            active_leases: 0,
        });
        gpu1.upsert_model(ModelVramRecord {
            name: "qwen-image-2-gpu1".into(),
            residency: ModelResidencyTier::Gpu,
            weight_vram_bytes: 24 * GIB,
            verified_peak_vram_bytes: 28 * GIB,
            host_ram_bytes: 24 * GIB,
            last_used_seq: 1,
            active_leases: 0,
        });
        let scratch0 = Arc::new(TrackedEphemeralPool::new(
            "gpu0:vmm_scratch",
            EphemeralPoolKind::VmmScratchPool,
            0,
            2 * GIB,
        ));
        let scratch1 = Arc::new(TrackedEphemeralPool::new(
            "gpu1:vmm_scratch",
            EphemeralPoolKind::VmmScratchPool,
            1,
            2 * GIB,
        ));
        gpu0.register_ephemeral_pool(scratch0.clone());
        gpu1.register_ephemeral_pool(scratch1.clone());

        let node = NodeDaemonState::with_authority(Arc::clone(&authority), &[0, 1]);
        let lane0 = node.allocate_lane_id();
        let lane1 = node.allocate_lane_id();
        node.register_demotable_model(lane0, model_gpu0.clone());
        node.register_demotable_model(lane1, model_gpu1.clone());

        let start_barrier = Arc::new(Barrier::new(13));
        let active_single = Arc::new(AtomicU64::new(0));
        let active_gang = Arc::new(AtomicU64::new(0));
        let observed_parallel_singles = Arc::new(AtomicBool::new(false));
        let gang_overlap_detected = Arc::new(AtomicBool::new(false));
        let total_demoted_for_gangs = Arc::new(AtomicU64::new(0));

        let mut handles = Vec::new();

        // Spawn 10 single-GPU image jobs (5 targeting GPU 0, 5 targeting GPU 1).
        for i in 0..10u64 {
            let gpu = (i % 2) as i32;
            let node = Arc::clone(&node);
            let authority = Arc::clone(&authority);
            let model = if gpu == 0 {
                Arc::clone(&model_gpu0)
            } else {
                Arc::clone(&model_gpu1)
            };
            let barrier = Arc::clone(&start_barrier);
            let active_single = Arc::clone(&active_single);
            let active_gang = Arc::clone(&active_gang);
            let observed_parallel = Arc::clone(&observed_parallel_singles);
            let overlap = Arc::clone(&gang_overlap_detected);

            handles.push(std::thread::spawn(move || {
                barrier.wait();
                // Stagger arrivals slightly so images interleave both before and after gang jobs.
                if i >= 4 {
                    std::thread::sleep(Duration::from_millis((i - 3) * 12));
                }
                let _lease = node
                    .scheduler()
                    .acquire(&[gpu], format!("image-job-{i}"));
                let cur_single = active_single.fetch_add(1, Ordering::AcqRel) + 1;
                if cur_single >= 2 {
                    observed_parallel.store(true, Ordering::Release);
                }
                if active_gang.load(Ordering::Acquire) > 0 {
                    overlap.store(true, Ordering::Release);
                }

                // Restore model from Host RAM -> GPU if previously demoted by a gang job!
                model.ensure_promoted(&authority, 100 + i);
                let _model_lease = authority
                    .get_or_create_device(gpu, 80 * GIB)
                    .acquire_model_lease(model.construction_name());
                let protected = BTreeSet::from([model.construction_name().to_owned()]);
                let _vram_res = authority
                    .try_reserve(gpu, 6 * GIB, format!("image-job-{i}"), &protected)
                    .expect("single-GPU image job must fit in 80 GiB VRAM");

                std::thread::sleep(Duration::from_millis(18));

                if active_gang.load(Ordering::Acquire) > 0 {
                    overlap.store(true, Ordering::Release);
                }
                active_single.fetch_sub(1, Ordering::AcqRel);
            }));
        }

        // Spawn 3 two-GPU MiniMax-H3 Ulysses gang video jobs spanning [0, 1].
        for v in 0..3u64 {
            let node = Arc::clone(&node);
            let authority = Arc::clone(&authority);
            let barrier = Arc::clone(&start_barrier);
            let active_single = Arc::clone(&active_single);
            let active_gang = Arc::clone(&active_gang);
            let overlap = Arc::clone(&gang_overlap_detected);
            let total_demoted = Arc::clone(&total_demoted_for_gangs);

            handles.push(std::thread::spawn(move || {
                barrier.wait();
                // Arrive while initial single-GPU image jobs are already running in parallel.
                std::thread::sleep(Duration::from_millis(8 + v * 28));

                let _gang_lease = node
                    .scheduler()
                    .acquire(&[0, 1], format!("ulysses-video-{v}"));
                active_gang.fetch_add(1, Ordering::AcqRel);
                if active_single.load(Ordering::Acquire) > 0 {
                    overlap.store(true, Ordering::Release);
                }

                // Quiesce idle image models on GPU 0 and GPU 1 to shared Host RAM, then reserve
                // 60 GiB per GPU atomically via `reserve_gang` (only fits if 24 GiB image models
                // were demoted to Host RAM!).
                let protected = BTreeSet::from(["minimax-h3-ulysses".to_owned()]);
                let quiesce = node.quiesce_gpus_for_gang(&[0, 1], &protected);
                total_demoted.fetch_add(quiesce.demoted_models.len() as u64, Ordering::AcqRel);

                let _gang_vram = authority
                    .reserve_gang(&[0, 1], 60 * GIB, format!("ulysses-video-{v}"), &protected)
                    .expect("2-GPU Ulysses gang must reserve 60 GiB/GPU cleanly after Host-RAM demotion");

                // Verify both GPUs now reflect HostRam residency for the demoted image models.
                for (g, name) in [(0, "flux2-dev-gpu0"), (1, "qwen-image-2-gpu1")] {
                    let rec = authority
                        .device(g)
                        .unwrap()
                        .model(name)
                        .expect("demoted model record stays tracked");
                    assert_eq!(rec.residency, ModelResidencyTier::HostRam);
                    assert_eq!(rec.weight_vram_bytes, 0);
                    assert_eq!(rec.host_ram_bytes, 24 * GIB);
                }

                std::thread::sleep(Duration::from_millis(20));

                if active_single.load(Ordering::Acquire) > 0 {
                    overlap.store(true, Ordering::Release);
                }
                active_gang.fetch_sub(1, Ordering::AcqRel);
            }));
        }

        for h in handles {
            h.join().expect("worker thread completed without panic");
        }

        let snap = node.scheduler().snapshot();
        assert_eq!(snap.total_single_gpu_completed, 10);
        assert_eq!(snap.total_gang_completed, 3);
        assert_eq!(snap.active_single_gpu, 0);
        assert_eq!(snap.active_gangs, 0);
        assert_eq!(snap.pending_gangs, 0);
        assert!(snap.busy_gpus.is_empty());
        assert_eq!(snap.gang_single_overlap_violations, 0);
        assert!(!gang_overlap_detected.load(Ordering::Acquire));
        assert!(
            observed_parallel_singles.load(Ordering::Acquire)
                && snap.max_concurrent_single_gpu >= 2,
            "single-GPU jobs on GPU 0 and GPU 1 MUST overlap genuinely in parallel (max={})",
            snap.max_concurrent_single_gpu
        );
        assert!(
            total_demoted_for_gangs.load(Ordering::Acquire) >= 2,
            "gang jobs must demote GPU-resident image models to shared Host RAM"
        );
        assert!(
            model_gpu0.demote_count.load(Ordering::Acquire) >= 1
                && model_gpu1.demote_count.load(Ordering::Acquire) >= 1,
            "both GPUs' image models must demote cleanly to Host RAM for Ulysses gangs"
        );
        assert!(
            model_gpu0.promote_count.load(Ordering::Acquire) >= 1
                || model_gpu1.promote_count.load(Ordering::Acquire) >= 1,
            "image jobs resuming after a gang must promote cleanly from Host RAM back to GPU"
        );

        // Zero leaked VRAM reservations across both GPUs!
        assert_eq!(gpu0.snapshot().reserved_vram_bytes, 0);
        assert_eq!(gpu1.snapshot().reserved_vram_bytes, 0);
        assert_eq!(scratch0.trim_count(), 3);
        assert_eq!(scratch1.trim_count(), 3);
        assert_eq!(scratch0.live_vram_bytes(), 0);
        assert_eq!(scratch1.live_vram_bytes(), 0);
    }

    #[test]
    fn ipc_open_lane_serves_concurrent_single_gpu_and_gang_lanes_in_one_daemon() {
        use executor_api::{Command, Frame, OpenLane, Start, read_frame, write_frame};
        use platform::ipc::{LocalListener, LocalStream};

        let dir = tempfile::tempdir().expect("tempdir");
        let ctrl_sock = dir.path().join("ctrl.sock");
        let ctrl_listener = LocalListener::bind(&ctrl_sock).expect("bind ctrl");

        let cfg = ServerConfig::default();
        let server_sock = ctrl_sock.clone();
        let daemon_thread = std::thread::spawn(move || {
            let _ = crate::server::serve_connect(&server_sock, cfg);
        });

        let own = Birth::own()
            .and_then(|b| Exact::open(&b))
            .unwrap()
            .unwrap();
        let mut ctrl = ctrl_listener
            .accept_unless(&own)
            .expect("accept ctrl")
            .expect("ctrl stream");

        let exchange = |stream: &mut LocalStream, cmd: &Command| -> Frame {
            write_frame(&mut *stream, cmd).expect("write cmd");
            let raw = read_frame(&mut *stream)
                .expect("read frame")
                .expect("reply frame");
            serde_json::from_slice(&raw).expect("decode reply")
        };

        // 1. Control Hello advertises `multi_lane == 1`.
        let ctrl_hello = exchange(&mut ctrl, &Command::Hello);
        assert!(ctrl_hello.ok);
        assert_eq!(ctrl_hello.hello.multi_lane, 1);
        let daemon_pid = ctrl_hello.hello.pid;

        // 2. Open 3 concurrent lanes (GPU 0, GPU 1, and 2-GPU Ulysses gang [0, 1]) inside ONE
        //    cozy-runtime daemon process!
        let mut open_and_start = |name: &str, devices: &str| -> LocalStream {
            let sock = dir.path().join(format!("{name}.sock"));
            let listener = LocalListener::bind(&sock).expect("bind lane");
            let reply = exchange(
                &mut ctrl,
                &Command::OpenLane(OpenLane {
                    socket: sock,
                    lane_id: name.into(),
                    devices: devices.into(),
                }),
            );
            assert!(reply.ok, "open_lane {name} refused: {reply:?}");
            let mut lane = listener
                .accept_unless(&own)
                .expect("accept lane")
                .expect("lane stream");
            let hello = exchange(&mut lane, &Command::Hello);
            assert!(hello.ok);
            assert_eq!(hello.hello.pid, daemon_pid, "lane must run inside same daemon PID");
            assert_eq!(hello.hello.multi_lane, 1);
            let start = exchange(
                &mut lane,
                &Command::Start(Start {
                    devices: devices.into(),
                    application: "flux_2.app:app".into(),
                    ..Start::default()
                }),
            );
            assert!(start.ok, "start {name} failed: {start:?}");
            lane
        };

        let lane0 = open_and_start("lane-0", "0");
        let lane1 = open_and_start("lane-1", "1");
        let gang = open_and_start("gang-0-1", "0,1");

        // Close lanes first, then control stream -> clean shutdown with zero hangs.
        drop((lane0, lane1, gang, ctrl));
        daemon_thread.join().expect("daemon exited cleanly");

        // 3. Verify `disable_multi_lane: true` advertises `multi_lane == 0` and refuses `OpenLane`.
        let mut legacy_cfg = ServerConfig::default();
        legacy_cfg.disable_multi_lane = true;
        let mut legacy = ExecutorSession::new(legacy_cfg);
        let legacy_hello = legacy.handle_command(Command::Hello).expect("hello");
        assert_eq!(legacy_hello.hello.multi_lane, 0);
        let refused = legacy
            .handle_command(Command::OpenLane(OpenLane {
                socket: dir.path().join("unused.sock"),
                lane_id: "gpu-0".into(),
                devices: "0".into(),
            }))
            .expect("open_lane refusal");
        assert!(!refused.ok);
        assert_eq!(refused.code, "unsupported");
    }

    #[test]
    fn gang_request_is_not_starved_by_continuous_single_gpu_arrivals() {
        let sched = Arc::new(GpuLaneScheduler::new(&[0, 1]));

        // Hold GPU 0 initially so the gang request must wait in `pending_gangs`.
        let initial_gpu0 = sched.acquire(&[0], "img-initial");

        let sched_gang = Arc::clone(&sched);
        let gang_acquired = Arc::new(AtomicBool::new(false));
        let gang_acquired_flag = Arc::clone(&gang_acquired);
        let gang_thread = std::thread::spawn(move || {
            let _g = sched_gang.acquire(&[0, 1], "gang-0-1");
            gang_acquired_flag.store(true, Ordering::Release);
            std::thread::sleep(Duration::from_millis(15));
        });

        // Wait until the gang ticket is registered in `pending_gangs`.
        while sched.snapshot().pending_gangs == 0 {
            std::thread::sleep(Duration::from_millis(1));
        }

        // Now try to acquire GPU 1 (which is currently idle!) for a NEW single-GPU job:
        // because a pending gang needs [0, 1], this single-GPU job MUST wait behind the gang!
        let sched_img1 = Arc::clone(&sched);
        let img1_ran_after_gang = Arc::new(AtomicBool::new(false));
        let img1_flag = Arc::clone(&img1_ran_after_gang);
        let gang_seen_by_img1 = Arc::clone(&gang_acquired);
        let img1_thread = std::thread::spawn(move || {
            let _g = sched_img1.acquire(&[1], "img-blocked-by-pending-gang");
            img1_flag.store(gang_seen_by_img1.load(Ordering::Acquire), Ordering::Release);
        });

        std::thread::sleep(Duration::from_millis(15));
        assert!(
            !gang_acquired.load(Ordering::Acquire),
            "gang still waits for initial_gpu0"
        );
        // Release initial GPU 0 -> gang acquires [0, 1] FIRST, then img1 runs AFTER gang finishes!
        drop(initial_gpu0);

        gang_thread.join().unwrap();
        img1_thread.join().unwrap();
        assert!(
            img1_ran_after_gang.load(Ordering::Acquire),
            "new single-GPU arrival must wait behind queued gang so gangs can never starve"
        );
    }

    #[test]
    fn cancelled_gang_waiter_clears_pending_ticket_and_unblocks_single_gpu_jobs() {
        let sched = Arc::new(GpuLaneScheduler::new(&[0, 1]));
        let hold_gpu0 = sched.acquire(&[0], "img-0");

        let cancel = Arc::new(AtomicBool::new(false));
        let sched_gang = Arc::clone(&sched);
        let cancel_gang = Arc::clone(&cancel);
        let gang_thread = std::thread::spawn(move || {
            sched_gang.acquire_with_cancel(&[0, 1], "gang-cancel", Some(&cancel_gang))
        });

        while sched.snapshot().pending_gangs == 0 {
            std::thread::sleep(Duration::from_millis(1));
        }

        // Cancel the waiting gang and notify scheduler.
        cancel.store(true, Ordering::Release);
        sched.notify_all();

        let res = gang_thread.join().unwrap();
        assert!(matches!(res, Err(LaneWaitCancelled)));
        assert_eq!(sched.snapshot().pending_gangs, 0);

        // GPU 1 must now be immediately acquirable even while GPU 0 is still held!
        let hold_gpu1 = sched.acquire(&[1], "img-1-after-cancel");
        assert_eq!(sched.snapshot().active_single_gpu, 2);
        drop((hold_gpu0, hold_gpu1));
    }

    #[test]
    fn open_lane_refuses_synchronously_when_target_socket_is_missing() {
        let dir = tempfile::tempdir().expect("tempdir");
        let cfg = ServerConfig::default();
        let mut session = ExecutorSession::new(cfg);

        // Dialing a non-existent listener path must fail synchronously inside `on_open_lane`
        // BEFORE returning `ok: true` (preventing Engine's `accept_unless` from wedging).
        let missing = dir.path().join("never-bound-lane.sock");
        let reply = session
            .handle_command(executor_api::Command::OpenLane(executor_api::OpenLane {
                socket: missing,
                lane_id: "missing-lane".into(),
                devices: "0".into(),
            }))
            .expect("open_lane returns refusal frame");
        assert!(!reply.ok, "open_lane must refuse when dial fails: {reply:?}");
        assert_eq!(reply.code, "connect_failed");
    }

    #[test]
    fn cross_lane_release_and_quiescence_never_disturb_sibling_gpu_models() {
        let authority = Arc::new(GpuMemoryAuthority::new());
        authority.set_host_ram_budget_bytes(64 * GIB);
        let gpu0 = authority.get_or_create_device(0, 32 * GIB);
        let state = NodeDaemonState::with_authority(Arc::clone(&authority), &[0, 1]);

        let lane_a_id = state.allocate_lane_id();
        let lane_b_id = state.allocate_lane_id();

        // Lane A owns `flux2-gpu0` on GPU 0 (resident in VRAM).
        let model_a = MockDemotableModel::new("flux2-gpu0", 0, 12 * GIB);
        state.register_demotable_model(lane_a_id, model_a.clone());
        gpu0.set_model_residency(
            "flux2-gpu0",
            ModelResidencyTier::Gpu,
            12 * GIB,
            16 * GIB,
            12 * GIB,
            1,
        );

        // While Lane A holds a GPU-resident model on GPU 0, GPU 0 is NOT quiescent for Gang Lane B.
        assert!(
            !state.is_gpu_quiescent_across_lanes(0, Some(lane_b_id)),
            "GPU 0 must not report quiescent to Lane B while Lane A holds a GPU-resident model"
        );
        assert!(
            state.is_gpu_quiescent_across_lanes(1, Some(lane_b_id)),
            "GPU 1 has no active lease or GPU-resident models"
        );

        // Gang Lane B releasing an unknown construction (`flux2-gpu0`) must NOT remove Lane A's
        // model from shared `vram_authority`!
        let cfg = ServerConfig::default();
        let mut lane_b = ExecutorSession::new_in_daemon(
            cfg,
            Arc::clone(&state),
            lane_b_id,
            Some("0,1".into()),
        );
        let rel = lane_b.handle_command(executor_api::Command::Release(executor_api::Release {
            constructions: vec!["flux2-gpu0".into()],
        }));
        assert!(rel.is_none(), "Release is a fire-and-forget notification");
        assert!(
            gpu0.model("flux2-gpu0").is_some(),
            "Lane B releasing a model it does not own must NOT delete Lane A's model from vram_authority"
        );

        // Cross-lane demotion under VRAM pressure cleanly demotes Lane A's idle sibling model to
        // Host RAM and updates `vram_authority`, after which GPU 0 becomes quiescent for Lane B.
        let freed = state
            .demote_sibling_model_on_gpu(0, "flux2-gpu0", lane_b_id)
            .expect("cross-lane demotion succeeds for idle sibling");
        assert_eq!(freed, 12 * GIB);
        assert!(!model_a.is_gpu_resident());
        assert_eq!(
            gpu0.model("flux2-gpu0").unwrap().residency,
            ModelResidencyTier::HostRam
        );
        assert!(state.is_gpu_quiescent_across_lanes(0, Some(lane_b_id)));
    }

    #[test]
    fn demote_idle_models_on_gpu_until_respects_lru_order_leases_and_early_stop() {
        let state = NodeDaemonState::new(&[0]);
        let lane0 = state.allocate_lane_id();
        let gpu0 = state.vram_authority().get_or_create_device(0, 80 * GIB);

        let oldest = MockDemotableModel::new("sdxl-old", 0, 6 * GIB);
        let middle = MockDemotableModel::new("flux2-mid", 0, 20 * GIB);
        let leased = MockDemotableModel::new("h3-leased", 0, 40 * GIB);
        let incoming = MockDemotableModel::new("h3-incoming", 0, 48 * GIB);

        for (m, seq, vram) in [
            (&oldest, 10u64, 6 * GIB),
            (&middle, 20, 20 * GIB),
            (&leased, 5, 40 * GIB),
            (&incoming, 30, 48 * GIB),
        ] {
            state.register_demotable_model(lane0, m.clone());
            gpu0.set_model_residency(
                m.construction_name(),
                ModelResidencyTier::Gpu,
                vram,
                vram,
                vram,
                seq,
            );
        }
        let _active_lease = gpu0.acquire_model_lease("h3-leased");

        let protected = BTreeSet::from(["h3-incoming".to_owned()]);
        let free = std::sync::atomic::AtomicU64::new(20 * GIB);
        let target = 25 * GIB;
        let demoted = state.demote_idle_models_on_gpu_until(0, &protected, &|| {
            // Once `oldest` (6 GiB) is demoted, simulated free jumps to 26 GiB >= 25 GiB.
            let extra = if !oldest.is_gpu_resident() { 6 * GIB } else { 0 }
                + if !middle.is_gpu_resident() { 20 * GIB } else { 0 };
            free.load(Ordering::Acquire) + extra >= target
        });

        assert_eq!(demoted, 1, "must stop immediately after demoting oldest LRU sibling");
        assert!(!oldest.is_gpu_resident(), "oldest idle sibling must be demoted");
        assert!(middle.is_gpu_resident(), "newer sibling must remain resident after early stop");
        assert!(leased.is_gpu_resident(), "active-leased model must never be demoted");
        assert!(incoming.is_gpu_resident(), "protected incoming model must never be demoted");
        assert_eq!(
            gpu0.model("sdxl-old").unwrap().residency,
            ModelResidencyTier::HostRam
        );
    }
}
