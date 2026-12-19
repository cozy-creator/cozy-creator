//! Centralized multi-GPU Ulysses Sequence Parallelism runtime (`UlyssesRuntime`) hosted on
//! [`crate::node_daemon::NodeDaemonState`] (`cozy-creator#4651`).
//!
//! Architecture invariants:
//! - **Single source of truth capability registry:** `compiled_parallel_capabilities()` is derived
//!   strictly from compiled-in multi-rank pipelines (never from static JSON manifests).
//! - **Cached intra-process NCCL cliques (`NcclCliqueCache`):** Keyed by sorted logical device
//!   ordinals (`Invoke.target_devices`), avoiding per-request `ncclCommInitAll` latency while
//!   revoking and evicting any poisoned clique immediately on error, panic, or cancellation.
//! - **Persistent per-GPU `RankPool`:** One dedicated OS thread per visible GPU ordinal matching
//!   NCCL's documented one-thread-per-GPU concurrency model.
//! - **Zero-deadlock `CliqueCancelGuard`:** RAII drop guard + lightweight cancel watcher invoke
//!   off-thread-safe `ProcessGroup::revoke_on_cancel` once on the clique when any rank errors,
//!   panics, or cancels so peer ranks blocked in All-to-All or P2P ragged gathers unblock cleanly,
//!   and each rank thread aborts only its own communicator via `ProcessGroup::abort_own_rank` on
//!   unwind.
//! - **Per-rank `MultiRankWarmCache`:** Keeps follower ranks' DiT trunks hot on their assigned
//!   GPUs (without loading rank-0-only VAEs/vocoders/upscalers, saving 3–5 GiB VRAM per follower).

use std::collections::{BTreeMap, BTreeSet};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, mpsc};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use executor_api::ParallelCapability;
use strassen::engine::ProcessGroup;
use strassen::{Error, Result};

use crate::plugin_host::PluginRegistry;

#[cfg(feature = "cuda")]
use std::collections::HashMap;

#[cfg(feature = "cuda")]
use crate::warm_cache::WarmRunnerCache;

/// Wired multi-GPU Ulysses `(family, entrypoints)` pairs.
///
/// Supported parallelism degrees for each wired family are never duplicated here; they are
/// derived from the registered [`strassen_model::ModelPlugin::parallel_degrees`] (which defaults
/// to [`cozy_model_catalog::ALL_SPECS`] `spec.parallel_degrees`) via [`PluginRegistry`].
const ULYSSES_WIRED_FAMILIES: &[(&str, &[&str])] = &[
    (
        "minimax-h3",
        &[
            "generate",
            "fl2va_segment",
            "ref2va_segment",
            "edit",
            "retake",
            "regenerate_shot",
            "orbit",
        ],
    ),
    ("minimax-h3-image", &["generate", "edit"]),
    ("ltx25", &["generate", "retake"]),
    ("kandinsky-6", &["generate"]),
];

fn builtin_plugin_registry() -> &'static PluginRegistry {
    static REGISTRY: OnceLock<PluginRegistry> = OnceLock::new();
    REGISTRY.get_or_init(PluginRegistry::default_builtin)
}

fn supported_degrees_for_wired_family(family: &str, nccl_revoke_ready: bool) -> Vec<u32> {
    if !nccl_revoke_ready {
        return vec![1];
    }
    let raw_degrees: &'static [usize] = builtin_plugin_registry()
        .resolve(family)
        .map(|plugin| plugin.parallel_degrees())
        .or_else(|| {
            let norm = normalize_parallel_family(family);
            cozy_model_catalog::ALL_SPECS
                .iter()
                .find(|spec| normalize_parallel_family(spec.family) == norm)
                .map(|spec| spec.parallel_degrees)
        })
        .unwrap_or(&[1]);
    let mut degrees: Vec<u32> = raw_degrees
        .iter()
        .copied()
        .filter_map(|d| u32::try_from(d).ok().filter(|&v| v >= 1))
        .collect();
    degrees.sort_unstable();
    degrees.dedup();
    if degrees.is_empty() {
        degrees.push(1);
    }
    degrees
}

/// Default minimum packed sequence token count before engaging Ulysses on NVLink/NVSwitch.
pub const DEFAULT_MIN_TOKENS_NVLINK: usize = 10_000;

/// Default minimum packed sequence token count before engaging Ulysses on PCIe Gen4/5.
pub const DEFAULT_MIN_TOKENS_PCIE: usize = 24_000;

/// Default timeout passed to `ProcessGroup::revoke_on_cancel` on error/cancel/panic unwind.
const CLIQUE_REVOKE_TIMEOUT: Duration = Duration::from_secs(5);

/// Poll interval for the cancel/error watcher thread during active multi-rank collectives.
const CANCEL_WATCH_POLL_INTERVAL: Duration = Duration::from_millis(20);

/// Return `true` iff CUDA is compiled in AND the cached startup NCCL probe confirms `libnccl.so.2`
/// loaded cleanly and exports `ncclCommRevoke` (NCCL >= 2.28).
///
/// Logs once when CUDA is compiled in but multi-GPU degrees are disabled due to missing NCCL or
/// missing `ncclCommRevoke`.
pub fn nccl_multi_gpu_ready() -> bool {
    #[cfg(feature = "cuda")]
    {
        static LOGGED: std::sync::Once = std::sync::Once::new();
        let probe = strassen::internal::nccl_ffi::probe_nccl();
        if !probe.supports_multi_gpu() {
            LOGGED.call_once(|| {
                let reason = probe
                    .unavailable_reason
                    .as_deref()
                    .unwrap_or("NCCL or ncclCommRevoke unavailable");
                tracing::warn!(
                    nccl_available = probe.available,
                    nccl_version = ?probe.version,
                    has_comm_revoke = probe.has_comm_revoke,
                    "disabling multi-GPU Ulysses degrees (>1); advertising only [1]: {reason}"
                );
            });
            return false;
        }
        true
    }
    #[cfg(not(feature = "cuda"))]
    {
        false
    }
}

/// Return the truthful, compiled-in multi-GPU [`ParallelCapability`] list advertised in `Hello`.
///
/// - Strictly returns an empty list when compiled without `--features cuda` (fail closed).
/// - Under `--features cuda`, derives per-family degrees from [`PluginRegistry`] /
///   [`cozy_model_catalog::ALL_SPECS`] (restricted to families with wired Ulysses multi-rank
///   support) and advertises degrees `> 1` ONLY when the cached startup NCCL probe reports
///   `libnccl.so.2` loaded AND `has_comm_revoke() == true`; otherwise advertises only `[1]`.
pub fn compiled_parallel_capabilities() -> Vec<ParallelCapability> {
    parallel_capabilities_for_probe(cfg!(feature = "cuda"), nccl_multi_gpu_ready())
}

/// Deterministic capability registry builder parameterized by `cuda_compiled` (for offline tests).
pub fn parallel_capabilities_for(cuda_compiled: bool) -> Vec<ParallelCapability> {
    parallel_capabilities_for_probe(cuda_compiled, cuda_compiled)
}

/// Deterministic capability registry builder parameterized by `(cuda_compiled, nccl_revoke_ready)`.
pub fn parallel_capabilities_for_probe(
    cuda_compiled: bool,
    nccl_revoke_ready: bool,
) -> Vec<ParallelCapability> {
    if !cuda_compiled {
        return Vec::new();
    }
    ULYSSES_WIRED_FAMILIES
        .iter()
        .map(|&(family, entrypoints)| ParallelCapability {
            family: family.to_owned(),
            entrypoints: entrypoints.iter().map(|&ep| ep.to_owned()).collect(),
            supported_degrees: supported_degrees_for_wired_family(family, nccl_revoke_ready),
            min_tokens_nvlink: DEFAULT_MIN_TOKENS_NVLINK,
            min_tokens_pcie: DEFAULT_MIN_TOKENS_PCIE,
        })
        .collect()
}

/// Normalize external package/family slugs (`"ltx-2.5"` -> `"ltx25"`) to canonical runtime family.
pub fn normalize_parallel_family(family: &str) -> &str {
    let leaf = family.rsplit('/').next().unwrap_or(family);
    match leaf {
        "ltx-2.5" => "ltx25",
        other => other,
    }
}

/// Look up compiled-in multi-GPU capability for `(family, entrypoint)`.
pub fn lookup_parallel_capability(family: &str, entrypoint: &str) -> Option<ParallelCapability> {
    lookup_parallel_capability_in(&compiled_parallel_capabilities(), family, entrypoint)
}

/// Look up multi-GPU capability for `(family, entrypoint)` inside an explicit capability slice.
pub fn lookup_parallel_capability_in(
    caps: &[ParallelCapability],
    family: &str,
    entrypoint: &str,
) -> Option<ParallelCapability> {
    let norm = normalize_parallel_family(family);
    caps.iter()
        .find(|cap| {
            cap.family == norm
                && (cap.entrypoints.is_empty()
                    || cap.entrypoints.iter().any(|ep| ep == entrypoint))
        })
        .cloned()
}

/// Return `true` iff this runtime binary supports executing `(family, entrypoint)` at `degree`.
pub fn supports_multi_gpu_target(family: &str, entrypoint: &str, degree: usize) -> bool {
    if degree <= 1 {
        return true;
    }
    let Ok(deg_u32) = u32::try_from(degree) else {
        return false;
    };
    lookup_parallel_capability(family, entrypoint)
        .is_some_and(|cap| cap.supported_degrees.contains(&deg_u32))
}

/// Cached intra-process NCCL communicator clique for a sorted list of logical CUDA device ordinals.
pub struct CachedClique {
    devices: Vec<i32>,
    groups: Vec<Arc<ProcessGroup>>,
    poisoned: AtomicBool,
    active_runs: AtomicUsize,
    last_used: AtomicU64,
}

struct CliqueRunGuard<'a>(&'a CachedClique);

impl<'a> CliqueRunGuard<'a> {
    fn new(clique: &'a CachedClique) -> Self {
        clique.active_runs.fetch_add(1, Ordering::AcqRel);
        Self(clique)
    }
}

impl Drop for CliqueRunGuard<'_> {
    fn drop(&mut self) {
        self.0.active_runs.fetch_sub(1, Ordering::AcqRel);
    }
}

impl CachedClique {
    /// Logical device ordinals bound to this clique (strictly ascending, unique).
    pub fn devices(&self) -> &[i32] {
        &self.devices
    }

    /// Per-rank [`ProcessGroup`] handles aligned 1-to-1 with [`Self::devices`].
    pub fn groups(&self) -> &[Arc<ProcessGroup>] {
        &self.groups
    }

    /// Returns `true` once this clique has been revoked/poisoned and evicted from the cache.
    pub fn is_poisoned(&self) -> bool {
        self.poisoned.load(Ordering::Acquire)
    }

    /// Release all cached Ulysses All-to-All workspaces and retained `Engine` references across
    /// every rank in this clique (without destroying the live NCCL communicators).
    pub fn clear_workspaces(&self) {
        for pg in &self.groups {
            pg.clear_workspaces();
        }
    }

    fn single(device: i32) -> Self {
        Self {
            devices: vec![device],
            groups: vec![ProcessGroup::single()],
            poisoned: AtomicBool::new(false),
            active_runs: AtomicUsize::new(0),
            last_used: AtomicU64::new(0),
        }
    }
}

/// Hard LRU upper bound on live cached NCCL cliques per process (`cr-396` UL-6) so mixed-width
/// multi-GPU jobs on 4–8 GPU boxes never accumulate unbounded NCCL peer buffers & proxy threads.
const MAX_CACHED_CLIQUES: usize = 4;

/// Hard upper bound on simultaneously live NCCL communicators per GPU (`var-047`).
const DEFAULT_MAX_LIVE_CLIQUES_PER_GPU: usize = 2;

/// Process-wide LRU-bounded cache of live NCCL cliques keyed by sorted logical device ordinals.
///
/// Enforces:
/// - Evicting idle overlapping cliques (`active_runs == 0`) when a GPU joins a different width,
/// - A per-GPU hard bound on simultaneously live cliques (`max_live_per_gpu`, rejecting cleanly
///   when all live communicators on a GPU are actively in use, `var-047`), and
/// - A global LRU cap of [`MAX_CACHED_CLIQUES`] (`cr-396` UL-6).
pub struct NcclCliqueCache {
    cliques: Mutex<BTreeMap<Vec<i32>, Arc<CachedClique>>>,
    lru_clock: AtomicU64,
    max_live_per_gpu: usize,
}

impl Default for NcclCliqueCache {
    fn default() -> Self {
        Self::new()
    }
}

impl NcclCliqueCache {
    pub fn new() -> Self {
        Self::with_max_live_per_gpu(DEFAULT_MAX_LIVE_CLIQUES_PER_GPU)
    }

    pub fn with_max_live_per_gpu(max_live_per_gpu: usize) -> Self {
        Self {
            cliques: Mutex::new(BTreeMap::new()),
            lru_clock: AtomicU64::new(1),
            max_live_per_gpu: max_live_per_gpu.max(1),
        }
    }

    fn next_tick(&self) -> u64 {
        self.lru_clock.fetch_add(1, Ordering::AcqRel)
    }

    /// Return the linked NCCL version integer for a cached clique matching `devices`, if warm.
    pub fn nccl_version_for(&self, devices: &[i32]) -> Option<i32> {
        let mut sorted = devices.to_vec();
        sorted.sort_unstable();
        let map = self.cliques.lock().unwrap_or_else(|e| e.into_inner());
        map.get(&sorted)
            .and_then(|c| c.groups.first())
            .and_then(|pg| pg.nccl_version())
    }

    /// Acquire or initialize an intra-process NCCL clique for `devices`.
    pub fn acquire(&self, devices: &[i32]) -> Result<Arc<CachedClique>> {
        if devices.is_empty() {
            return Err(Error::Config(
                "NcclCliqueCache::acquire requires at least 1 device".into(),
            ));
        }
        let mut sorted = devices.to_vec();
        sorted.sort_unstable();
        if sorted.iter().any(|&d| d < 0) {
            return Err(Error::Config(format!(
                "NcclCliqueCache::acquire invalid negative device ordinal in {devices:?}"
            )));
        }
        if sorted.windows(2).any(|w| w[0] == w[1]) {
            return Err(Error::Config(format!(
                "NcclCliqueCache::acquire duplicate device ordinal in {devices:?}"
            )));
        }
        if sorted.len() == 1 {
            return Ok(Arc::new(CachedClique::single(sorted[0])));
        }

        let evicted_before_init: Vec<Arc<CachedClique>> = {
            let mut map = self.cliques.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(existing) = map.get(&sorted)
                && !existing.is_poisoned()
            {
                existing.last_used.store(self.next_tick(), Ordering::Release);
                return Ok(Arc::clone(existing));
            }
            // Evict any idle cached clique overlapping any GPU in `sorted` BEFORE calling
            // `ProcessGroup::init_all` so at most 1 clique per GPU ordinal stays resident and
            // old NCCL peer buffers are freed before initializing the new width (`cr-396` UL-6).
            let mut evicted = Vec::new();
            let overlapping_keys: Vec<Vec<i32>> = map
                .iter()
                .filter(|(k, c)| {
                    *k != &sorted
                        && c.active_runs.load(Ordering::Acquire) == 0
                        && k.iter().any(|d| sorted.contains(d))
                })
                .map(|(k, _)| k.clone())
                .collect();
            for k in overlapping_keys {
                if let Some(old) = map.remove(&k) {
                    evicted.push(old);
                }
            }
            // Enforce per-GPU live communicator bound (`var-047`): if all overlapping cliques on
            // any target GPU are actively in use and already at `max_live_per_gpu`, reject loudly
            // before spawning another communicator!
            for &dev in &sorted {
                let live_on_dev = map
                    .iter()
                    .filter(|(k, c)| !c.is_poisoned() && k.contains(&dev))
                    .count();
                if live_on_dev >= self.max_live_per_gpu {
                    // Put back nothing — any idle overlapping cliques were already removed above,
                    // so `live_on_dev >= max_live_per_gpu` means all are actively in use.
                    return Err(Error::Config(format!(
                        "GPU {dev} already has {live_on_dev} active NCCL cliques (max {} per GPU); wait for an active gang to complete before creating another communicator",
                        self.max_live_per_gpu
                    )));
                }
            }
            // Enforce global LRU cap across idle cliques.
            while map.len() >= MAX_CACHED_CLIQUES {
                let lru_key = map
                    .iter()
                    .filter(|(_, c)| c.active_runs.load(Ordering::Acquire) == 0)
                    .min_by_key(|(_, c)| c.last_used.load(Ordering::Acquire))
                    .map(|(k, _)| k.clone());
                match lru_key {
                    Some(k) => {
                        if let Some(old) = map.remove(&k) {
                            evicted.push(old);
                        }
                    }
                    None => break,
                }
            }
            evicted
        };
        for old in evicted_before_init {
            old.clear_workspaces();
            drop(old);
        }

        let groups = ProcessGroup::init_all(&sorted)?;
        let clique = Arc::new(CachedClique {
            devices: sorted.clone(),
            groups,
            poisoned: AtomicBool::new(false),
            active_runs: AtomicUsize::new(0),
            last_used: AtomicU64::new(self.next_tick()),
        });
        let mut map = self.cliques.lock().unwrap_or_else(|e| e.into_inner());
        map.insert(sorted, Arc::clone(&clique));
        Ok(clique)
    }

    /// Evict idle cached NCCL cliques overlapping `devices` (`active_runs == 0`), releasing both
    /// cached All-to-All workspaces AND NCCL peer buffers/proxy threads under device demotion
    /// pressure (`cr-396` UL-6). Never disturbs actively running gangs.
    pub fn evict_idle_cliques_for_devices(&self, devices: &[i32]) {
        if devices.is_empty() {
            return;
        }
        let evicted: Vec<Arc<CachedClique>> = {
            let mut map = self.cliques.lock().unwrap_or_else(|e| e.into_inner());
            let keys: Vec<Vec<i32>> = map
                .iter()
                .filter(|(_, clique)| {
                    clique.active_runs.load(Ordering::Acquire) == 0
                        && clique.devices().iter().any(|d| devices.contains(d))
                })
                .map(|(k, _)| k.clone())
                .collect();
            keys.into_iter().filter_map(|k| map.remove(&k)).collect()
        };
        for clique in evicted {
            clique.clear_workspaces();
            drop(clique);
        }
    }

    /// Poison and revoke the shared NCCL clique (`ncclCommRevoke` + poll `ncclCommGetAsyncError`,
    /// never aborting peer ranks from this thread) and evict it from the cache so the next request
    /// cleanly initializes a fresh clique.
    ///
    /// Each live rank thread aborts only its own communicator on its error/unwind path via
    /// `ProcessGroup::abort_own_rank`, and any remaining `needs_abort` ranks are aborted in final
    /// `NcclWorld` `Drop` once all rank threads have exited.
    pub fn revoke_and_evict(&self, clique: &Arc<CachedClique>, timeout: Duration) {
        let first_revoker = !clique.poisoned.swap(true, Ordering::AcqRel);
        {
            let mut map = self.cliques.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(current) = map.get(&clique.devices)
                && Arc::ptr_eq(current, clique)
            {
                map.remove(&clique.devices);
            }
        }
        if first_revoker
            && let Some(pg) = clique.groups.first()
        {
            let _ = pg.revoke_on_cancel(timeout);
        }
        if clique.active_runs.load(Ordering::Acquire) == 0 {
            clique.clear_workspaces();
        }
    }

    /// Release cached All-to-All workspace VRAM and retained `Engine` references ONLY for idle
    /// cliques overlapping `devices` (`active_runs == 0`), never disturbing actively running
    /// multi-GPU jobs on other GPUs.
    pub fn release_idle_workspaces_for_devices(&self, devices: &[i32]) {
        if devices.is_empty() {
            return;
        }
        let entries: Vec<Arc<CachedClique>> = {
            let map = self.cliques.lock().unwrap_or_else(|e| e.into_inner());
            map.values()
                .filter(|clique| clique.devices().iter().any(|d| devices.contains(d)))
                .cloned()
                .collect()
        };
        for clique in entries {
            if clique.active_runs.load(Ordering::Acquire) == 0 {
                clique.clear_workspaces();
            }
        }
    }

    /// Revoke and drop ONLY cached cliques overlapping `devices`, leaving unrelated healthy
    /// sibling GPU cliques untouched (`cl-1415` / RB-1). Returns all device ordinals that belonged
    /// to any revoked clique (including `devices` themselves).
    pub fn revoke_overlapping(&self, devices: &[i32]) -> Vec<i32> {
        if devices.is_empty() {
            return Vec::new();
        }
        let entries: Vec<Arc<CachedClique>> = {
            let mut map = self.cliques.lock().unwrap_or_else(|e| e.into_inner());
            let matching_keys: Vec<Vec<i32>> = map
                .keys()
                .filter(|clique_devs| clique_devs.iter().any(|d| devices.contains(d)))
                .cloned()
                .collect();
            matching_keys
                .into_iter()
                .filter_map(|k| map.remove(&k))
                .collect()
        };
        let mut affected: BTreeSet<i32> = devices.iter().copied().collect();
        for clique in entries {
            affected.extend(clique.devices().iter().copied());
            if !clique.poisoned.swap(true, Ordering::AcqRel)
                && let Some(pg) = clique.groups.first()
            {
                let _ = pg.revoke_on_cancel(Duration::from_secs(2));
            }
            if clique.active_runs.load(Ordering::Acquire) == 0 {
                clique.clear_workspaces();
            }
        }
        affected.into_iter().collect()
    }

    /// Revoke and drop all cached cliques (used on daemon shutdown or sticky CUDA poison).
    pub fn clear(&self) {
        let entries: Vec<Arc<CachedClique>> = {
            let mut map = self.cliques.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *map).into_values().collect()
        };
        for clique in entries {
            if !clique.poisoned.swap(true, Ordering::AcqRel)
                && let Some(pg) = clique.groups.first()
            {
                let _ = pg.revoke_on_cancel(Duration::from_secs(2));
            }
            if clique.active_runs.load(Ordering::Acquire) == 0 {
                clique.clear_workspaces();
            }
        }
    }
}

/// RAII guard that revokes and evicts an NCCL clique on panic or error unless explicitly disarmed
/// after all ranks complete cleanly.
pub struct CliqueCancelGuard {
    cache: Arc<NcclCliqueCache>,
    clique: Arc<CachedClique>,
    armed: AtomicBool,
}

impl CliqueCancelGuard {
    pub fn new(cache: Arc<NcclCliqueCache>, clique: Arc<CachedClique>) -> Self {
        Self {
            cache,
            clique,
            armed: AtomicBool::new(true),
        }
    }

    /// Disarm the guard after every rank has completed without error or cancellation.
    pub fn disarm(&self) {
        self.armed.store(false, Ordering::Release);
    }

    /// Explicitly trigger immediate revocation (idempotent).
    pub fn revoke_now(&self) {
        self.cache
            .revoke_and_evict(&self.clique, CLIQUE_REVOKE_TIMEOUT);
    }
}

impl Drop for CliqueCancelGuard {
    fn drop(&mut self) {
        if self.armed.load(Ordering::Acquire) && self.clique.devices.len() > 1 {
            self.cache
                .revoke_and_evict(&self.clique, CLIQUE_REVOKE_TIMEOUT);
        }
    }
}

type RankJob = Box<dyn FnOnce() + Send + 'static>;

/// RAII drop guard holding a [`RankWorker`]'s `busy` reservation while a rank job executes.
/// Cleared deterministically on normal exit (strictly before notifying the caller) AND on panic
/// unwind so a crashed worker never leaks a stuck reservation, while a genuinely wedged rank
/// keeps `busy == true` so subsequent gang dispatches fail fast instead of queueing forever.
struct WorkerBusyGuard(Arc<AtomicBool>);

impl Drop for WorkerBusyGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

struct RankWorker {
    device: i32,
    busy: Arc<AtomicBool>,
    tx: Mutex<Option<mpsc::Sender<RankJob>>>,
    handle: Mutex<Option<JoinHandle<()>>>,
}

impl RankWorker {
    fn spawn(device: i32) -> Result<Self> {
        let (tx, rx) = mpsc::channel::<RankJob>();
        let handle = thread::Builder::new()
            .name(format!("cozy-ulysses-gpu-{device}"))
            .spawn(move || {
                while let Ok(job) = rx.recv() {
                    job();
                }
            })
            .map_err(|e| {
                Error::Schedule(format!(
                    "failed to spawn persistent Ulysses rank worker thread for GPU {device}: {e}"
                ))
            })?;
        Ok(Self {
            device,
            busy: Arc::new(AtomicBool::new(false)),
            tx: Mutex::new(Some(tx)),
            handle: Mutex::new(Some(handle)),
        })
    }

    /// Atomically reserve this worker thread for one gang rank job, failing fast if a previous
    /// stuck rank is still occupying the worker thread.
    fn try_reserve(&self) -> Result<WorkerBusyGuard> {
        if self
            .busy
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return Err(Error::Schedule(format!(
                "Ulysses rank worker for GPU {} is still busy executing a previous stuck rank; refusing to queue behind wedged GPU {}",
                self.device, self.device
            )));
        }
        Ok(WorkerBusyGuard(Arc::clone(&self.busy)))
    }

    fn send_reserved<F>(&self, reservation: WorkerBusyGuard, job: F) -> Result<()>
    where
        F: FnOnce(WorkerBusyGuard) + Send + 'static,
    {
        let guard = self.tx.lock().unwrap_or_else(|e| e.into_inner());
        let tx = guard.as_ref().ok_or_else(|| {
            Error::Schedule(format!(
                "Ulysses RankWorker channel for GPU {} already shut down",
                self.device
            ))
        })?;
        tx.send(Box::new(move || {
            job(reservation);
        }))
        .map_err(|_| {
            Error::Schedule(format!(
                "Ulysses RankWorker thread for GPU {} exited unexpectedly",
                self.device
            ))
        })
    }
}

/// First failure/cancellation that won `abort_triggered.swap(true)` during a multi-rank gang run.
struct InitiatingFailure {
    error: Error,
    cancelled_before: bool,
}

enum RankOutcome<T> {
    Ok(T),
    Err(Error),
    InitiatingErrRecorded,
}

/// Preserve the exact typed `strassen::Error` variant while ensuring multi-rank failures identify
/// the originating rank and logical GPU ordinal.
fn annotate_rank_error(rank: usize, device: i32, err: Error) -> Error {
    let tag = format!("Ulysses rank {rank} (GPU {device})");
    let wrap = |msg: String| {
        if msg.contains(&tag) || msg.contains(&format!("GPU {device}")) {
            msg
        } else {
            format!("{tag}: {msg}")
        }
    };
    match err {
        Error::OutOfMemory(m) => Error::OutOfMemory(wrap(m)),
        Error::DeviceFault(m) => Error::DeviceFault(wrap(m)),
        Error::Kernel(m) => Error::Kernel(wrap(m)),
        Error::Schedule(m) => Error::Schedule(wrap(m)),
        Error::Runtime(m) => Error::Runtime(wrap(m)),
        Error::Config(m) => Error::Config(wrap(m)),
        Error::Weights(m) => Error::Weights(wrap(m)),
        Error::Unsupported(m) => Error::Unsupported(wrap(m)),
        Error::CudaUnavailable(m) => Error::CudaUnavailable(wrap(m)),
        other => other,
    }
}

impl Drop for RankWorker {
    fn drop(&mut self) {
        // Drop sender first so the worker's `rx.recv()` wakes and exits cleanly, then join.
        drop(self.tx.lock().unwrap_or_else(|e| e.into_inner()).take());
        if let Some(handle) = self.handle.lock().unwrap_or_else(|e| e.into_inner()).take() {
            let _ = handle.join();
        }
    }
}

/// RAII guard returned by [`RankPool::kickoff_follower_warmup`] and
/// [`UlyssesRuntime::kickoff_follower_warmup`] (`cr-396` UL-7).
///
/// Dropping this guard (including on early error or cancellation before `run_rank0_and_followers`)
/// signals the warmup cancellation flag and joins every dispatched follower warmup task so no
/// background weight load can leak past `on_invoke` exit or race with `demote_follower_device` or
/// the next job on GPU `N`.
#[must_use = "keep FollowerWarmupGuard alive across encoding so warmup joins cleanly on exit"]
pub struct FollowerWarmupGuard {
    cancel: Arc<AtomicBool>,
    receivers: Vec<mpsc::Receiver<()>>,
}

impl FollowerWarmupGuard {
    /// Construct an empty no-op guard (used when running single-GPU).
    pub fn empty() -> Self {
        Self {
            cancel: Arc::new(AtomicBool::new(false)),
            receivers: Vec::new(),
        }
    }
}

impl Drop for FollowerWarmupGuard {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Release);
        for rx in self.receivers.drain(..) {
            let _ = rx.recv();
        }
    }
}

/// Persistent per-GPU OS thread pool (1 pinned thread per logical GPU ordinal).
#[derive(Default)]
pub struct RankPool {
    workers: Mutex<BTreeMap<i32, Arc<RankWorker>>>,
}

impl RankPool {
    pub fn new() -> Self {
        Self {
            workers: Mutex::new(BTreeMap::new()),
        }
    }

    fn worker_for(&self, device: i32) -> Result<Arc<RankWorker>> {
        let mut map = self.workers.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = map.get(&device) {
            return Ok(Arc::clone(existing));
        }
        let worker = Arc::new(RankWorker::spawn(device)?);
        map.insert(device, Arc::clone(&worker));
        Ok(worker)
    }

    /// Submit a non-blocking pre-warmup task onto each follower GPU's persistent FIFO `RankWorker`
    /// thread (`devices[1..]`) so follower DiT loading overlaps rank-0 text/reference encoding
    /// (`cr-396` UL-7).
    ///
    /// Returns an RAII [`FollowerWarmupGuard`] that MUST be kept alive through encoding and
    /// guarantees every dispatched warmup task is cancelled and joined before `on_invoke` exits.
    pub fn kickoff_follower_warmup<F>(&self, devices: &[i32], warmup_fn: F) -> FollowerWarmupGuard
    where
        F: Fn(i32, &AtomicBool) + Send + Sync + 'static,
    {
        if devices.len() <= 1 {
            return FollowerWarmupGuard::empty();
        }
        let cancel = Arc::new(AtomicBool::new(false));
        let mut receivers = Vec::with_capacity(devices.len() - 1);
        let f_arc = Arc::new(warmup_fn);
        for &dev in &devices[1..] {
            if let Ok(worker) = self.worker_for(dev)
                && let Ok(reservation) = worker.try_reserve()
            {
                let f = Arc::clone(&f_arc);
                let cancel_w = Arc::clone(&cancel);
                let (done_tx, done_rx) = mpsc::sync_channel::<()>(1);
                if worker
                    .send_reserved(reservation, move |_busy_guard| {
                        if !cancel_w.load(Ordering::Acquire) {
                            let _ = catch_unwind(AssertUnwindSafe(|| f(dev, &cancel_w)));
                        }
                        let _ = done_tx.send(());
                    })
                    .is_ok()
                {
                    receivers.push(done_rx);
                }
            }
        }
        FollowerWarmupGuard { cancel, receivers }
    }

    /// Execute `f(rank, device, pg)` concurrently across `devices` (1 pinned thread per rank)
    /// with RAII clique revocation on panic, error, or cancellation.
    ///
    /// Guarantees:
    /// - Zero deadlocks if any rank errors, panics, or `cancel_flag` flips mid-collective:
    ///   revokes the NCCL clique immediately so peers unblock cleanly.
    /// - All ranks finish before this function returns (zero orphaned work).
    pub fn run_on_ranks<T, F>(
        &self,
        clique_cache: &Arc<NcclCliqueCache>,
        clique: &Arc<CachedClique>,
        cancel_flag: &Arc<AtomicBool>,
        f: F,
    ) -> Result<Vec<T>>
    where
        T: Send + 'static,
        F: Fn(usize, i32, Arc<ProcessGroup>) -> Result<T> + Send + Sync + 'static,
    {
        let devices = clique.devices();
        let groups = clique.groups();
        let world_size = devices.len();
        if world_size == 0 || world_size != groups.len() {
            return Err(Error::Config(format!(
                "RankPool::run_on_ranks mismatched devices ({world_size}) vs groups ({})",
                groups.len()
            )));
        }
        if world_size == 1 {
            let out = f(0, devices[0], Arc::clone(&groups[0]))?;
            return Ok(vec![out]);
        }

        // Pre-acquire AND reserve ALL worker handles before arming the clique guard or dispatching
        // ANY rank job so a spawn error or wedged GPU fails fast cleanly without poisoning a
        // healthy clique or stranding peer ranks inside NCCL.
        let mut workers = Vec::with_capacity(world_size);
        for &device in devices {
            let worker = self.worker_for(device)?;
            let reservation = worker.try_reserve()?;
            workers.push((worker, reservation));
        }

        let guard = Arc::new(CliqueCancelGuard::new(
            Arc::clone(clique_cache),
            Arc::clone(clique),
        ));
        let active_run = CliqueRunGuard::new(clique);

        let f_arc = Arc::new(f);
        let done_pair = Arc::new((Mutex::new(false), Condvar::new()));
        let abort_triggered = Arc::new(AtomicBool::new(false));
        let initiating_err: Arc<Mutex<Option<InitiatingFailure>>> = Arc::new(Mutex::new(None));

        let mut receivers = Vec::with_capacity(world_size);
        let mut dispatch_err: Option<Error> = None;
        for (rank, (worker, reservation)) in workers.into_iter().enumerate() {
            let device = devices[rank];
            let pg = Arc::clone(&groups[rank]);
            let f_cloned = Arc::clone(&f_arc);
            let guard_cloned = Arc::clone(&guard);
            let abort_cloned = Arc::clone(&abort_triggered);
            let cancel_cloned = Arc::clone(cancel_flag);
            let initiating_cloned = Arc::clone(&initiating_err);
            let (res_tx, res_rx) = mpsc::sync_channel::<RankOutcome<T>>(1);

            if let Err(err) = worker.send_reserved(reservation, move |busy_guard| {
                let pg_for_call = Arc::clone(&pg);
                let res = match catch_unwind(AssertUnwindSafe(|| {
                    f_cloned(rank, device, pg_for_call)
                })) {
                    Ok(r) => r,
                    Err(panic_payload) => {
                        let msg = if let Some(s) = panic_payload.downcast_ref::<&str>() {
                            (*s).to_owned()
                        } else if let Some(s) = panic_payload.downcast_ref::<String>() {
                            s.clone()
                        } else {
                            "non-string panic payload".to_owned()
                        };
                        Err(Error::Kernel(format!(
                            "Ulysses rank {rank} (GPU {device}) panicked: {msg}"
                        )))
                    }
                };
                let outcome = match res {
                    Ok(val) => {
                        if pg.is_poisoned() {
                            pg.abort_own_rank();
                        }
                        RankOutcome::Ok(val)
                    }
                    Err(raw_err) => {
                        let err = annotate_rank_error(rank, device, raw_err);
                        let cancelled_before = cancel_cloned.load(Ordering::Acquire);
                        let out = if !abort_cloned.swap(true, Ordering::AcqRel) {
                            tracing::warn!(
                                rank,
                                device,
                                cancelled_before,
                                error = %err,
                                "Ulysses rank initiated gang failure; revoking peer ranks"
                            );
                            *initiating_cloned
                                .lock()
                                .unwrap_or_else(|e| e.into_inner()) = Some(InitiatingFailure {
                                error: err,
                                cancelled_before,
                            });
                            // Unblock peer ranks waiting inside NCCL collectives immediately!
                            guard_cloned.revoke_now();
                            RankOutcome::InitiatingErrRecorded
                        } else {
                            RankOutcome::Err(err)
                        };
                        // Abort ONLY this rank's own NCCL communicator on its owning thread if
                        // revocation marked it for abort (never aborting peer ranks cross-thread).
                        pg.abort_own_rank();
                        out
                    }
                };
                drop(pg);
                drop(guard_cloned);
                // Release `busy` strictly BEFORE notifying the caller so immediate back-to-back
                // gang runs on the same GPU never race with worker thread epilogue.
                drop(busy_guard);
                let _ = res_tx.send(outcome);
            }) {
                if !abort_triggered.swap(true, Ordering::AcqRel) {
                    guard.revoke_now();
                }
                dispatch_err = Some(err);
                break;
            }
            receivers.push((rank, device, res_rx));
        }

        if let Some(err) = dispatch_err {
            // Drain any ranks already dispatched so they unwind before we return.
            for (_rank, _device, rx) in receivers {
                let _ = rx.recv();
            }
            drop(active_run);
            clique.clear_workspaces();
            return Err(err);
        }

        // Scoped cancel watcher wakes immediately on completion or polls `cancel_flag` every 20ms.
        let mut results: Vec<Option<T>> = (0..world_size).map(|_| None).collect();
        let mut fallback_err: Option<Error> = None;
        let mut all_ranks_ok = true;

        thread::scope(|s| {
            let done_w = Arc::clone(&done_pair);
            let cancel_w = Arc::clone(cancel_flag);
            let guard_w = Arc::clone(&guard);
            let abort_w = Arc::clone(&abort_triggered);
            let initiating_w = Arc::clone(&initiating_err);
            let watcher = s.spawn(move || {
                let (lock, cv) = &*done_w;
                let mut done = lock.lock().unwrap_or_else(|e| e.into_inner());
                while !*done {
                    if cancel_w.load(Ordering::Acquire) {
                        if !abort_w.swap(true, Ordering::AcqRel) {
                            *initiating_w.lock().unwrap_or_else(|e| e.into_inner()) =
                                Some(InitiatingFailure {
                                    error: Error::Cancelled,
                                    cancelled_before: true,
                                });
                            guard_w.revoke_now();
                        }
                        break;
                    }
                    let (next_guard, _) = cv
                        .wait_timeout(done, CANCEL_WATCH_POLL_INTERVAL)
                        .unwrap_or_else(|e| e.into_inner());
                    done = next_guard;
                }
            });

            for (rank, device, rx) in receivers {
                match rx.recv() {
                    Ok(RankOutcome::Ok(val)) => {
                        results[rank] = Some(val);
                    }
                    Ok(RankOutcome::InitiatingErrRecorded) => {
                        all_ranks_ok = false;
                    }
                    Ok(RankOutcome::Err(err)) => {
                        all_ranks_ok = false;
                        if fallback_err.is_none() {
                            fallback_err = Some(err);
                        }
                    }
                    Err(_) => {
                        all_ranks_ok = false;
                        let closed_err = Error::Schedule(format!(
                            "Ulysses rank {rank} (GPU {device}) channel closed before replying"
                        ));
                        let cancelled_before = cancel_flag.load(Ordering::Acquire);
                        if !abort_triggered.swap(true, Ordering::AcqRel) {
                            *initiating_err.lock().unwrap_or_else(|e| e.into_inner()) =
                                Some(InitiatingFailure {
                                    error: closed_err,
                                    cancelled_before,
                                });
                            guard.revoke_now();
                        } else if fallback_err.is_none() {
                            fallback_err = Some(closed_err);
                        }
                    }
                }
            }

            // If all ranks finished `Ok`, claim `abort_triggered` before waking the watcher so a
            // late cancel cannot fire a spurious revocation on an already-completed clique.
            if all_ranks_ok {
                let _ = abort_triggered.swap(true, Ordering::AcqRel);
            }
            {
                let (lock, cv) = &*done_pair;
                let mut done = lock.lock().unwrap_or_else(|e| e.into_inner());
                *done = true;
                cv.notify_all();
            }
            let _ = watcher.join();
        });

        // Release per-request All-to-All workspaces and retained Engine references immediately
        // after all ranks have exited (keeping the live NCCL communicator clique warm for reuse).
        drop(active_run);
        clique.clear_workspaces();

        if let Some(init) = initiating_err
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            if init.cancelled_before {
                return Err(Error::Cancelled);
            }
            return Err(init.error);
        }
        if let Some(err) = fallback_err {
            return Err(err);
        }

        // All ranks completed `Ok` without triggering abort/revocation: disarm the guard BEFORE
        // returning so a late cancel after completion never discards a finished result or revokes
        // a healthy clique.
        guard.disarm();
        Ok(results
            .into_iter()
            .map(|slot| slot.expect("every Ulysses rank populated Ok result"))
            .collect())
    }

    /// Execute rank 0 directly on the calling lane thread (borrowing rank-0 mutable state such as
    /// `&mut pipeline` and `&mut writer` without `'static` bounds) while concurrently fanning out
    /// follower ranks `1..P-1` onto persistent per-GPU `RankPool` threads (`1 thread per GPU`).
    ///
    /// Guarantees zero NCCL deadlocks: any error, panic, or `cancel_flag` on rank 0 OR any
    /// follower immediately revokes the NCCL clique (and cancels any bound `StepYieldGate`) so
    /// every peer unblocks in milliseconds, and all follower threads complete before this method
    /// returns.
    pub fn run_rank0_and_followers<R0, F0, FF>(
        &self,
        clique_cache: &Arc<NcclCliqueCache>,
        clique: &Arc<CachedClique>,
        cancel_flag: &Arc<AtomicBool>,
        rank0_fn: F0,
        follower_fn: FF,
    ) -> Result<R0>
    where
        F0: FnOnce(i32, Arc<ProcessGroup>) -> Result<R0>,
        FF: Fn(usize, i32, Arc<ProcessGroup>) -> Result<()> + Send + Sync + 'static,
    {
        self.run_rank0_and_followers_with_yield_gate(
            clique_cache,
            clique,
            cancel_flag,
            None,
            rank0_fn,
            follower_fn,
        )
    }

    /// Variant of [`Self::run_rank0_and_followers`] that scopes a [`strassen::yield_gate::StepYieldGate`]
    /// to `world_size` lockstep ranks strictly for the lifetime of this multi-rank gang and
    /// immediately cancels the gate whenever any rank errors, panics, or cancels (`xs-262`).
    pub fn run_rank0_and_followers_with_yield_gate<R0, F0, FF>(
        &self,
        clique_cache: &Arc<NcclCliqueCache>,
        clique: &Arc<CachedClique>,
        cancel_flag: &Arc<AtomicBool>,
        yield_gate: Option<Arc<strassen::yield_gate::StepYieldGate>>,
        rank0_fn: F0,
        follower_fn: FF,
    ) -> Result<R0>
    where
        F0: FnOnce(i32, Arc<ProcessGroup>) -> Result<R0>,
        FF: Fn(usize, i32, Arc<ProcessGroup>) -> Result<()> + Send + Sync + 'static,
    {
        let devices = clique.devices();
        let groups = clique.groups();
        let world_size = devices.len();
        if world_size == 0 || world_size != groups.len() {
            return Err(Error::Config(format!(
                "RankPool::run_rank0_and_followers mismatched devices ({world_size}) vs groups ({})",
                groups.len()
            )));
        }
        if world_size == 1 {
            return rank0_fn(devices[0], Arc::clone(&groups[0]));
        }

        // Pre-acquire AND reserve ALL follower worker handles before arming the clique guard or
        // dispatching ANY follower job so a spawn error or wedged GPU fails fast cleanly without
        // poisoning a healthy clique or stranding earlier followers inside NCCL.
        let mut follower_workers = Vec::with_capacity(world_size - 1);
        for &device in &devices[1..] {
            let worker = self.worker_for(device)?;
            let reservation = worker.try_reserve()?;
            follower_workers.push((worker, reservation));
        }

        let _gang_yield_guard = yield_gate.as_ref().map(|g| g.bind_gang(world_size));
        let guard = Arc::new(CliqueCancelGuard::new(
            Arc::clone(clique_cache),
            Arc::clone(clique),
        ));
        let active_run = CliqueRunGuard::new(clique);

        let ff_arc = Arc::new(follower_fn);
        let done_pair = Arc::new((Mutex::new(false), Condvar::new()));
        let abort_triggered = Arc::new(AtomicBool::new(false));
        let initiating_err: Arc<Mutex<Option<InitiatingFailure>>> = Arc::new(Mutex::new(None));

        let mut follower_rxs = Vec::with_capacity(world_size - 1);
        let mut dispatch_err: Option<Error> = None;
        for (offset, (worker, reservation)) in follower_workers.into_iter().enumerate() {
            let rank = offset + 1;
            let device = devices[rank];
            let pg = Arc::clone(&groups[rank]);
            let ff_cloned = Arc::clone(&ff_arc);
            let guard_cloned = Arc::clone(&guard);
            let abort_cloned = Arc::clone(&abort_triggered);
            let cancel_cloned = Arc::clone(cancel_flag);
            let initiating_cloned = Arc::clone(&initiating_err);
            let gate_cloned = yield_gate.clone();
            let (res_tx, res_rx) = mpsc::sync_channel::<RankOutcome<()>>(1);

            if let Err(err) = worker.send_reserved(reservation, move |busy_guard| {
                let pg_for_call = Arc::clone(&pg);
                let res = match catch_unwind(AssertUnwindSafe(|| {
                    ff_cloned(rank, device, pg_for_call)
                })) {
                    Ok(r) => r,
                    Err(panic_payload) => {
                        let msg = if let Some(s) = panic_payload.downcast_ref::<&str>() {
                            (*s).to_owned()
                        } else if let Some(s) = panic_payload.downcast_ref::<String>() {
                            s.clone()
                        } else {
                            "non-string panic payload".to_owned()
                        };
                        Err(Error::Kernel(format!(
                            "Ulysses follower rank {rank} (GPU {device}) panicked: {msg}"
                        )))
                    }
                };
                let outcome = match res {
                    Ok(()) => {
                        if pg.is_poisoned() {
                            pg.abort_own_rank();
                        }
                        RankOutcome::Ok(())
                    }
                    Err(raw_err) => {
                        let err = annotate_rank_error(rank, device, raw_err);
                        let cancelled_before = cancel_cloned.load(Ordering::Acquire);
                        let out = if !abort_cloned.swap(true, Ordering::AcqRel) {
                            tracing::warn!(
                                rank,
                                device,
                                cancelled_before,
                                error = %err,
                                "Ulysses follower rank initiated gang failure; revoking peer ranks"
                            );
                            *initiating_cloned
                                .lock()
                                .unwrap_or_else(|e| e.into_inner()) = Some(InitiatingFailure {
                                error: err,
                                cancelled_before,
                            });
                            if let Some(ref gate) = gate_cloned {
                                gate.cancel();
                            }
                            guard_cloned.revoke_now();
                            RankOutcome::InitiatingErrRecorded
                        } else {
                            RankOutcome::Err(err)
                        };
                        pg.abort_own_rank();
                        out
                    }
                };
                drop(pg);
                drop(guard_cloned);
                // Release `busy` strictly BEFORE notifying the caller so immediate back-to-back
                // gang runs on the same GPU never race with worker thread epilogue.
                drop(busy_guard);
                let _ = res_tx.send(outcome);
            }) {
                if !abort_triggered.swap(true, Ordering::AcqRel) {
                    if let Some(ref gate) = yield_gate {
                        gate.cancel();
                    }
                    guard.revoke_now();
                }
                dispatch_err = Some(err);
                break;
            }
            follower_rxs.push((rank, device, res_rx));
        }

        if let Some(err) = dispatch_err {
            for (_rank, _device, rx) in follower_rxs {
                let _ = rx.recv();
            }
            drop(active_run);
            clique.clear_workspaces();
            return Err(err);
        }

        let mut rank0_out: Option<RankOutcome<R0>> = None;
        let mut follower_err: Option<Error> = None;
        let mut all_ranks_ok = true;

        thread::scope(|s| {
            let done_w = Arc::clone(&done_pair);
            let cancel_w = Arc::clone(cancel_flag);
            let guard_w = Arc::clone(&guard);
            let abort_w = Arc::clone(&abort_triggered);
            let initiating_w = Arc::clone(&initiating_err);
            let gate_w = yield_gate.clone();
            let watcher = s.spawn(move || {
                let (lock, cv) = &*done_w;
                let mut done = lock.lock().unwrap_or_else(|e| e.into_inner());
                while !*done {
                    if cancel_w.load(Ordering::Acquire) {
                        if !abort_w.swap(true, Ordering::AcqRel) {
                            *initiating_w.lock().unwrap_or_else(|e| e.into_inner()) =
                                Some(InitiatingFailure {
                                    error: Error::Cancelled,
                                    cancelled_before: true,
                                });
                            if let Some(ref gate) = gate_w {
                                gate.cancel();
                            }
                            guard_w.revoke_now();
                        }
                        break;
                    }
                    let (next_guard, _) = cv
                        .wait_timeout(done, CANCEL_WATCH_POLL_INTERVAL)
                        .unwrap_or_else(|e| e.into_inner());
                    done = next_guard;
                }
            });

            let r0 = match catch_unwind(AssertUnwindSafe(|| {
                rank0_fn(devices[0], Arc::clone(&groups[0]))
            })) {
                Ok(r) => r,
                Err(panic_payload) => {
                    let msg = if let Some(s) = panic_payload.downcast_ref::<&str>() {
                        (*s).to_owned()
                    } else if let Some(s) = panic_payload.downcast_ref::<String>() {
                        s.clone()
                    } else {
                        "non-string panic payload".to_owned()
                    };
                    Err(Error::Kernel(format!(
                        "Ulysses rank 0 (GPU {}) panicked: {msg}",
                        devices[0]
                    )))
                }
            };
            rank0_out = Some(match r0 {
                Ok(val) => {
                    if groups[0].is_poisoned() {
                        groups[0].abort_own_rank();
                    }
                    RankOutcome::Ok(val)
                }
                Err(raw_err) => {
                    all_ranks_ok = false;
                    let err = annotate_rank_error(0, devices[0], raw_err);
                    let cancelled_before = cancel_flag.load(Ordering::Acquire);
                    let out = if !abort_triggered.swap(true, Ordering::AcqRel) {
                        tracing::warn!(
                            rank = 0usize,
                            device = devices[0],
                            cancelled_before,
                            error = %err,
                            "Ulysses rank 0 initiated gang failure; revoking peer ranks"
                        );
                        *initiating_err.lock().unwrap_or_else(|e| e.into_inner()) =
                            Some(InitiatingFailure {
                                error: err,
                                cancelled_before,
                            });
                        if let Some(ref gate) = yield_gate {
                            gate.cancel();
                        }
                        guard.revoke_now();
                        RankOutcome::InitiatingErrRecorded
                    } else {
                        RankOutcome::Err(err)
                    };
                    groups[0].abort_own_rank();
                    out
                }
            });

            for (rank, device, rx) in follower_rxs {
                match rx.recv() {
                    Ok(RankOutcome::Ok(())) => {}
                    Ok(RankOutcome::InitiatingErrRecorded) => {
                        all_ranks_ok = false;
                    }
                    Ok(RankOutcome::Err(err)) => {
                        all_ranks_ok = false;
                        if follower_err.is_none() {
                            follower_err = Some(err);
                        }
                    }
                    Err(_) => {
                        all_ranks_ok = false;
                        let closed_err = Error::Schedule(format!(
                            "Ulysses follower rank {rank} (GPU {device}) channel closed before replying"
                        ));
                        let cancelled_before = cancel_flag.load(Ordering::Acquire);
                        if !abort_triggered.swap(true, Ordering::AcqRel) {
                            *initiating_err.lock().unwrap_or_else(|e| e.into_inner()) =
                                Some(InitiatingFailure {
                                    error: closed_err,
                                    cancelled_before,
                                });
                            if let Some(ref gate) = yield_gate {
                                gate.cancel();
                            }
                            guard.revoke_now();
                        } else if follower_err.is_none() {
                            follower_err = Some(closed_err);
                        }
                    }
                }
            }

            // If all ranks finished `Ok`, claim `abort_triggered` before waking the watcher so a
            // late cancel cannot fire a spurious revocation on an already-completed clique.
            if all_ranks_ok {
                let _ = abort_triggered.swap(true, Ordering::AcqRel);
            }
            {
                let (lock, cv) = &*done_pair;
                let mut done = lock.lock().unwrap_or_else(|e| e.into_inner());
                *done = true;
                cv.notify_all();
            }
            let _ = watcher.join();
            if groups[0].is_poisoned() {
                groups[0].abort_own_rank();
            }
        });

        // Release per-request All-to-All workspaces and retained Engine references immediately
        // after rank 0 and all followers have completed (keeping the live NCCL clique warm).
        drop(active_run);
        clique.clear_workspaces();

        if let Some(init) = initiating_err
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            if init.cancelled_before {
                return Err(Error::Cancelled);
            }
            return Err(init.error);
        }
        match rank0_out.expect("rank0 executed") {
            RankOutcome::Ok(r0_val) => {
                if let Some(err) = follower_err {
                    return Err(err);
                }
                // All ranks completed `Ok` without triggering abort/revocation: disarm the guard
                // BEFORE returning so a late cancel after completion never discards a finished
                // result or revokes a healthy clique.
                guard.disarm();
                Ok(r0_val)
            }
            RankOutcome::Err(err) => Err(err),
            RankOutcome::InitiatingErrRecorded => {
                unreachable!("InitiatingErrRecorded always populates initiating_err")
            }
        }
    }
}

/// Strictly DiT-only follower runner cached on GPUs `1..P-1` (zero Video VAE, Audio VAE,
/// Vocoder, CLIP, or Upsampler weights on follower GPUs — saving 3–5 GiB VRAM per follower).
#[cfg(feature = "cuda")]
pub(crate) enum FollowerDitRunner {
    /// Generic Strassen v1 `ModelPlugin` follower DiT session (used by `minimax-h3`,
    /// `minimax-h3-image`, and all migrated multi-GPU plugins).
    Plugin {
        engine: Arc<strassen::engine::Engine>,
        session: Box<dyn strassen_model::ModelSession>,
    },
    Ltx25 {
        pipeline: Box<ltx_2_5::runner::Ltx25Pipeline>,
    },
    Kandinsky6 {
        engine: Arc<strassen::engine::Engine>,
        pipeline: Box<kandinsky_6::pipeline::Kandinsky6Pipeline>,
    },
}

#[cfg(feature = "cuda")]
impl FollowerDitRunner {
    fn engine(&self) -> &strassen::engine::Engine {
        match self {
            Self::Plugin { engine, .. } | Self::Kandinsky6 { engine, .. } => engine,
            Self::Ltx25 { pipeline } => pipeline.engine(),
        }
    }

    pub(crate) fn release_scratch(&mut self) {
        match self {
            Self::Plugin { session, .. } => {
                session.release_scratch();
            }
            Self::Ltx25 { pipeline, .. } => {
                pipeline.release_streamed_residency();
            }
            Self::Kandinsky6 { engine, .. } => {
                engine.release_ephemeral_buffers();
            }
        }
    }

    pub(crate) fn demote(&mut self) {
        match self {
            Self::Plugin { session, .. } => {
                session.demote();
            }
            _ => {
                self.release_scratch();
                self.engine().reclaim_own_vmm_weights();
            }
        }
    }
}

#[cfg(feature = "cuda")]
impl crate::warm_cache::WarmCacheValue for FollowerDitRunner {
    fn on_checkout(&self) {
        let _ = self.engine().bind_current_thread_context();
    }

    fn release_scratch(&mut self) {
        FollowerDitRunner::release_scratch(self);
    }

    fn has_mapped_gpu_weights(&self) -> Option<bool> {
        let eng = self.engine();
        if eng.use_vmm_streaming() {
            Some(eng.vmm_weight_vram_bytes() > 0)
        } else {
            None
        }
    }
}

/// Per-device warm DiT-only cache for multi-rank follower GPUs (`1..P-1`).
#[cfg(feature = "cuda")]
#[derive(Default)]
pub struct MultiRankWarmCache {
    slots: Mutex<HashMap<(i32, &'static str), Arc<WarmRunnerCache<FollowerDitRunner>>>>,
}

#[cfg(feature = "cuda")]
impl MultiRankWarmCache {
    pub fn new() -> Self {
        Self {
            slots: Mutex::new(HashMap::new()),
        }
    }

    /// Return (creating lazily) the dedicated DiT-only follower warm slot for `(device, family)`,
    /// first evicting any resident follower runners belonging to OTHER model families on `device`
    /// so at most ONE DiT trunk stays resident per follower GPU.
    pub(crate) fn slot(
        &self,
        device: i32,
        family: &'static str,
    ) -> Arc<WarmRunnerCache<FollowerDitRunner>> {
        let (target, evicted_other_families): (
            Arc<WarmRunnerCache<FollowerDitRunner>>,
            Vec<Arc<WarmRunnerCache<FollowerDitRunner>>>,
        ) = {
            let mut map = self.slots.lock().unwrap_or_else(|e| e.into_inner());
            let mut others = Vec::new();
            for (&(dev, fam), cache) in map.iter() {
                if dev == device && fam != family {
                    others.push(Arc::clone(cache));
                }
            }
            let target = Arc::clone(
                map.entry((device, family))
                    .or_insert_with(|| Arc::new(WarmRunnerCache::new())),
            );
            (target, others)
        };
        let mut evicted_any = false;
        for other in evicted_other_families {
            if other.clear().is_some() {
                evicted_any = true;
            }
        }
        if evicted_any {
            let _ = crate::gpu_residency::reclaim_after_eviction(device);
        }
        target
    }

    /// Returns `true` when at least one follower DiT runner on `device` is currently GPU-resident.
    pub fn has_gpu_resident_on(&self, device: i32) -> bool {
        let slots: Vec<Arc<WarmRunnerCache<FollowerDitRunner>>> = {
            let map = self.slots.lock().unwrap_or_else(|e| e.into_inner());
            map.iter()
                .filter(|((dev, _), _)| *dev == device)
                .map(|(_, c)| Arc::clone(c))
                .collect()
        };
        slots
            .into_iter()
            .any(|cache| cache.residency() == Some(crate::warm_cache::WarmResidency::Gpu))
    }

    /// Demote all cached follower DiT runners on `device` to host RAM (reclaiming ONLY their own
    /// VMM weight pages and idle working slabs — never wiping unrelated primary model weights).
    ///
    /// Returns `true` if at least one follower runner was demoted.
    pub fn demote_device(&self, device: i32) -> bool {
        let slots: Vec<Arc<WarmRunnerCache<FollowerDitRunner>>> = {
            let map = self.slots.lock().unwrap_or_else(|e| e.into_inner());
            map.iter()
                .filter(|((dev, _), _)| *dev == device)
                .map(|(_, c)| Arc::clone(c))
                .collect()
        };
        let mut demoted_any = false;
        for cache in slots {
            if cache
                .demote_to_ram_with(|runner| runner.demote())
                .is_some()
            {
                demoted_any = true;
            }
        }
        if demoted_any {
            let _ = crate::gpu_residency::trim_gpu_fast(device);
        }
        demoted_any
    }

    /// Pressure-gated follower demotion: demote cached follower DiT runners on `device` ONLY when
    /// live cap-aware free VRAM on `device` is strictly below `required_free_bytes` (or cannot be
    /// measured). Preserves warm follower DiT weights when sufficient headroom is already free.
    pub fn demote_device_if_short(
        &self,
        device: i32,
        required_free_bytes: u64,
        software_cap_bytes: Option<u64>,
        physical_total_bytes: u64,
    ) -> bool {
        if !self.has_gpu_resident_on(device) {
            return false;
        }
        if required_free_bytes > 0
            && let Some(raw_free) = crate::gpu_residency::query_cuda_free_vram_bytes(device)
        {
            let eff_free = crate::gpu_residency::effective_free_vram_bytes(
                raw_free,
                physical_total_bytes,
                software_cap_bytes,
                0,
            );
            if eff_free >= required_free_bytes {
                return false;
            }
        }
        self.demote_device(device)
    }

    /// Release scratch and clear any cached `ProcessGroup` handles on idle follower runners across
    /// `devices` (used after a multi-GPU gang errors or cancels so no poisoned NCCL handle lingers
    /// in a follower slot, `cr-396` UL-5).
    pub fn release_scratch_on_devices(&self, devices: &[i32]) {
        if devices.is_empty() {
            return;
        }
        let slots: Vec<Arc<WarmRunnerCache<FollowerDitRunner>>> = {
            let map = self.slots.lock().unwrap_or_else(|e| e.into_inner());
            map.iter()
                .filter(|((dev, _), _)| devices.contains(dev))
                .map(|(_, c)| Arc::clone(c))
                .collect()
        };
        for cache in slots {
            let _ = cache.with_runner_mut(|runner| runner.release_scratch());
        }
    }

    /// Clear and drop every cached follower DiT runner outside locks.
    pub fn clear(&self) {
        let slots: Vec<Arc<WarmRunnerCache<FollowerDitRunner>>> = {
            let mut map = self.slots.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *map).into_values().collect()
        };
        for cache in slots {
            cache.clear();
        }
    }
}

/// Process-wide Ulysses multi-GPU execution runtime owned by [`crate::node_daemon::NodeDaemonState`].
pub struct UlyssesRuntime {
    clique_cache: Arc<NcclCliqueCache>,
    rank_pool: RankPool,
    #[cfg(feature = "cuda")]
    follower_warm_cache: MultiRankWarmCache,
}

impl Default for UlyssesRuntime {
    fn default() -> Self {
        Self::new()
    }
}

impl UlyssesRuntime {
    pub fn new() -> Self {
        Self {
            clique_cache: Arc::new(NcclCliqueCache::new()),
            rank_pool: RankPool::new(),
            #[cfg(feature = "cuda")]
            follower_warm_cache: MultiRankWarmCache::new(),
        }
    }

    pub fn clique_cache(&self) -> &Arc<NcclCliqueCache> {
        &self.clique_cache
    }

    /// Acquire/reuse the NCCL clique for `devices` and run `f(rank, device, pg)` concurrently on
    /// `RankPool`'s persistent per-GPU threads with automatic cancel/error/panic revocation.
    pub fn run_on_ranks<T, F>(
        &self,
        devices: &[i32],
        cancel_flag: Arc<AtomicBool>,
        f: F,
    ) -> Result<Vec<T>>
    where
        T: Send + 'static,
        F: Fn(usize, i32, Arc<ProcessGroup>) -> Result<T> + Send + Sync + 'static,
    {
        if devices.is_empty() {
            return Err(Error::Config(
                "UlyssesRuntime::run_on_ranks requires at least 1 device".into(),
            ));
        }
        if devices.len() == 1 {
            return Ok(vec![f(0, devices[0], ProcessGroup::single())?]);
        }
        let clique = self.clique_cache.acquire(devices)?;
        self.rank_pool
            .run_on_ranks(&self.clique_cache, &clique, &cancel_flag, f)
    }

    /// Acquire/reuse the NCCL clique for `devices`, running rank 0 on the calling lane thread
    /// (`rank0_fn`) and follower ranks `1..P-1` concurrently on `RankPool`'s persistent per-GPU
    /// threads (`follower_fn`) with automatic cancel/error/panic revocation.
    pub fn run_rank0_and_followers<R0, F0, FF>(
        &self,
        devices: &[i32],
        cancel_flag: Arc<AtomicBool>,
        rank0_fn: F0,
        follower_fn: FF,
    ) -> Result<R0>
    where
        F0: FnOnce(i32, Arc<ProcessGroup>) -> Result<R0>,
        FF: Fn(usize, i32, Arc<ProcessGroup>) -> Result<()> + Send + Sync + 'static,
    {
        self.run_rank0_and_followers_with_yield_gate(
            devices,
            cancel_flag,
            None,
            rank0_fn,
            follower_fn,
        )
    }

    /// Variant of [`Self::run_rank0_and_followers`] that binds `yield_gate` to `devices.len()`
    /// lockstep ranks strictly while the multi-GPU gang runs and cancels it on any rank failure.
    pub fn run_rank0_and_followers_with_yield_gate<R0, F0, FF>(
        &self,
        devices: &[i32],
        cancel_flag: Arc<AtomicBool>,
        yield_gate: Option<Arc<strassen::yield_gate::StepYieldGate>>,
        rank0_fn: F0,
        follower_fn: FF,
    ) -> Result<R0>
    where
        F0: FnOnce(i32, Arc<ProcessGroup>) -> Result<R0>,
        FF: Fn(usize, i32, Arc<ProcessGroup>) -> Result<()> + Send + Sync + 'static,
    {
        if devices.is_empty() {
            return Err(Error::Config(
                "UlyssesRuntime::run_rank0_and_followers requires at least 1 device".into(),
            ));
        }
        if devices.len() == 1 {
            return rank0_fn(devices[0], ProcessGroup::single());
        }
        let clique = self.clique_cache.acquire(devices)?;
        self.rank_pool.run_rank0_and_followers_with_yield_gate(
            &self.clique_cache,
            &clique,
            &cancel_flag,
            yield_gate,
            rank0_fn,
            follower_fn,
        )
    }

    /// Return the dedicated per-device DiT-only warm runner cache slot for a follower rank.
    #[cfg(feature = "cuda")]
    pub(crate) fn follower_warm_cache(
        &self,
        device: i32,
        family: &'static str,
    ) -> Arc<WarmRunnerCache<FollowerDitRunner>> {
        self.follower_warm_cache.slot(device, family)
    }

    /// Clear cached `ProcessGroup` and ephemeral buffers on idle follower runners across `devices`
    /// without evicting their warm DiT weights (`cr-396` UL-5).
    #[cfg(feature = "cuda")]
    pub fn demote_follower_device(&self, device: i32) -> bool {
        self.clique_cache
            .release_idle_workspaces_for_devices(&[device]);
        self.follower_warm_cache.demote_device(device)
    }

    /// Clear cached `ProcessGroup` and ephemeral buffers on idle follower runners across `devices`
    /// without evicting their warm DiT weights (`cr-396` UL-5).
    #[cfg(feature = "cuda")]
    pub fn release_follower_scratch_on_devices(&self, devices: &[i32]) {
        self.follower_warm_cache.release_scratch_on_devices(devices);
    }

    /// Kick off asynchronous follower DiT warmup on `devices[1..]` over the persistent per-GPU
    /// `RankPool` threads so follower loading overlaps rank-0 text/reference encoding (`cr-396` UL-7).
    pub fn kickoff_follower_warmup<F>(&self, devices: &[i32], warmup_fn: F) -> FollowerWarmupGuard
    where
        F: Fn(i32, &AtomicBool) + Send + Sync + 'static,
    {
        self.rank_pool.kickoff_follower_warmup(devices, warmup_fn)
    }

    /// Return the linked NCCL version integer for the warm clique on `devices`, if any (`cr-396` UL-13).
    pub fn nccl_version_for(&self, devices: &[i32]) -> Option<i32> {
        self.clique_cache.nccl_version_for(devices)
    }

    /// No-op on non-CUDA builds (still evicts idle simulated clique metadata for `device`).
    #[cfg(not(feature = "cuda"))]
    pub fn demote_follower_device(&self, device: i32) -> bool {
        self.clique_cache
            .release_idle_workspaces_for_devices(&[device]);
        false
    }

    /// Pressure-gated follower demotion: release idle clique workspaces and demote follower warm
    /// DiT runners on `device` ONLY when live cap-aware free VRAM on `device` is strictly below
    /// `required_free_bytes`.
    #[cfg(feature = "cuda")]
    pub fn demote_follower_device_if_short(
        &self,
        device: i32,
        required_free_bytes: u64,
        software_cap_bytes: Option<u64>,
        physical_total_bytes: u64,
    ) -> bool {
        let demoted = self.follower_warm_cache.demote_device_if_short(
            device,
            required_free_bytes,
            software_cap_bytes,
            physical_total_bytes,
        );
        if demoted {
            self.clique_cache
                .release_idle_workspaces_for_devices(&[device]);
        }
        demoted
    }

    #[cfg(not(feature = "cuda"))]
    pub fn demote_follower_device_if_short(
        &self,
        _device: i32,
        _required_free_bytes: u64,
        _software_cap_bytes: Option<u64>,
        _physical_total_bytes: u64,
    ) -> bool {
        false
    }

    /// Revoke cached NCCL cliques overlapping `devices` (leaving healthy sibling cliques
    /// untouched) and return all device ordinals belonging to any revoked clique (`cl-1415` / RB-1).
    pub fn revoke_overlapping(&self, devices: &[i32]) -> Vec<i32> {
        self.clique_cache.revoke_overlapping(devices)
    }

    /// Revoke all cached NCCL cliques and clear follower warm caches.
    pub fn clear_all(&self) {
        self.clique_cache.clear();
        #[cfg(feature = "cuda")]
        self.follower_warm_cache.clear();
    }
}

// ============================================================================
// Multi-Rank Ulysses Drivers for Migrated Video ModelPlugins (LTX-2.5, Kandinsky 6)
// ============================================================================

#[cfg(feature = "cuda")]
fn build_follower_dit_warm_key(
    family: &'static str,
    device: i32,
    primary_sha256: &str,
    quant_policy: strassen::adapter::QuantPolicy,
) -> crate::warm_cache::WarmRunnerKey {
    crate::warm_cache::WarmRunnerKey::new(family, device, primary_sha256, "dit-only", quant_policy)
}

#[cfg(feature = "cuda")]
struct FollowerCancelCallbacks {
    cancel: Arc<AtomicBool>,
    yield_gate: Option<Arc<strassen::yield_gate::StepYieldGate>>,
}

#[cfg(feature = "cuda")]
impl strassen::model::RunCallbacks for FollowerCancelCallbacks {
    fn on_progress(&mut self, _step: usize, _total_steps: usize, _sigma: f64) {}

    fn cancel_token(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.cancel)
    }

    fn yield_gate(&self) -> Option<Arc<strassen::yield_gate::StepYieldGate>> {
        self.yield_gate.clone()
    }
}

#[cfg(feature = "cuda")]
fn is_recoverable_ltx25_follower_error(err: &ltx_2_5::Ltx25Error) -> bool {
    match err {
        ltx_2_5::Ltx25Error::Dit(e) => {
            !crate::warm_cache::is_sticky_device_fault_error(e)
                && matches!(e, Error::Cancelled | Error::OutOfMemory(_))
        }
        _ => false,
    }
}

#[cfg(feature = "cuda")]
fn ltx25_err_to_strassen(err: ltx_2_5::Ltx25Error) -> Error {
    match err {
        ltx_2_5::Ltx25Error::Dit(e) => e,
        ltx_2_5::Ltx25Error::Config(m) => Error::Config(m),
        ltx_2_5::Ltx25Error::Io(e) => Error::Io(e),
        other => Error::Kernel(other.to_string()),
    }
}

#[cfg(feature = "cuda")]
fn kandinsky6_err_to_strassen(err: kandinsky_6::Kandinsky6Error) -> Error {
    match err {
        kandinsky_6::Kandinsky6Error::Strassen(e) => e,
        kandinsky_6::Kandinsky6Error::Config(m) => Error::Config(m),
        other => Error::Kernel(other.to_string()),
    }
}

/// Multi-rank Ulysses Sequence Parallelism driver for [`ltx_2_5::runner::Ltx25Pipeline`].
///
/// Connectors, upsampler, Video VAE, Audio VAE, and BigVGAN vocoder stay resident on Rank 0;
/// follower ranks `1..P-1` cache strictly DiT-only `Ltx25Pipeline` instances and mirror Rank 0's
/// active [`strassen::adapter::LoraSet`] across Stage 1, Stage 2, and DFR detailing stages.
#[cfg(feature = "cuda")]
struct UlyssesLtx25Driver {
    target_devices: Vec<i32>,
    ulysses_runtime: Arc<UlyssesRuntime>,
    primary_checkpoint: Arc<tensorfs::store::Checkpoint>,
    vram_cap_bytes: Option<u64>,
    sidecar_path: std::path::PathBuf,
    quant_policy: strassen::adapter::QuantPolicy,
}

#[cfg(feature = "cuda")]
impl UlyssesLtx25Driver {
    fn acquire_follower_pipeline(
        &self,
        device: i32,
        active_loras: &Arc<strassen::adapter::LoraSet>,
    ) -> Result<(
        Arc<WarmRunnerCache<FollowerDitRunner>>,
        crate::warm_cache::WarmRunnerKey,
        Box<ltx_2_5::runner::Ltx25Pipeline>,
    )> {
        let f_cache = self
            .ulysses_runtime
            .follower_warm_cache(device, "ltx25");
        let f_key = build_follower_dit_warm_key(
            "ltx25",
            device,
            &self.primary_checkpoint.id().sha256,
            self.quant_policy.clone(),
        );
        let (cached, evicted_dev) = f_cache.take_matching_or_evict(&f_key);
        if let Some(ev_dev) = evicted_dev {
            let _ = crate::gpu_residency::reclaim_after_eviction(ev_dev);
        }
        let mut pipeline = match cached {
            Some(FollowerDitRunner::Ltx25 { pipeline }) => pipeline,
            _ => {
                let engine = strassen::engine::Engine::cuda(
                    strassen::engine::EngineConfig::new()
                        .with_device(device)
                        .with_sidecar_path(&self.sidecar_path)
                        .with_optional_vram_budget_bytes(self.vram_cap_bytes),
                )?;
                let dit_comp = self
                    .primary_checkpoint
                    .component("transformer")
                    .map_err(|e| Error::Weights(e.to_string()))?;
                let dit_cfg = ltx_2_5::Ltx25Config::from_component(dit_comp)
                    .map_err(|e| Error::Config(e.to_string()))?;
                let dit_loader = strassen::weights::WeightLoader::from_checkpoint_live(
                    Arc::clone(&engine),
                    Arc::clone(&self.primary_checkpoint),
                    "transformer",
                    self.quant_policy.clone(),
                )?
                .with_vram_budget(engine.vram_budget_bytes(), 512 * 1024 * 1024);
                let dit_weights = ltx_2_5::runner::Ltx25Weights::load(&dit_cfg, &dit_loader)?;
                Box::new(ltx_2_5::runner::Ltx25Pipeline::new(
                    Arc::clone(&engine),
                    dit_weights,
                    false,
                ))
            }
        };
        pipeline.set_loras(Arc::clone(active_loras));
        Ok((f_cache, f_key, pipeline))
    }
}

#[cfg(feature = "cuda")]
impl ltx_2_5::runner::Ltx25MultiRankDriver for UlyssesLtx25Driver {
    fn denoise_masked(
        &self,
        rank0: &mut ltx_2_5::runner::Ltx25Pipeline,
        mask: &ltx_2_5::TemporalRegionMask,
        clean_video_f32: &[f32],
        clean_audio_f32: &[f32],
        initial_video_f32: &[f32],
        initial_audio_f32: &[f32],
        text_video_f32: &[f32],
        text_audio_f32: &[f32],
        text_tokens: usize,
        sigmas: &[f64],
        eta: f64,
        seed: u64,
        step_offset: usize,
        quant_policy: strassen::adapter::QuantPolicy,
        attn_policy: strassen::adapter::AttentionPolicy,
        cb: &mut dyn strassen::model::RunCallbacks,
    ) -> ltx_2_5::Result<ltx_2_5::runner::MaskedDenoiseOutput> {
        let cancel_flag = cb.cancel_token();
        let yield_gate_f = cb.yield_gate();
        let active_loras = Arc::clone(rank0.loras());
        let mask_f = Arc::new(mask.clone());
        let clean_v_f = Arc::new(clean_video_f32.to_vec());
        let clean_a_f = Arc::new(clean_audio_f32.to_vec());
        let init_v_f = Arc::new(initial_video_f32.to_vec());
        let init_a_f = Arc::new(initial_audio_f32.to_vec());
        let text_v_f = Arc::new(text_video_f32.to_vec());
        let text_a_f = Arc::new(text_audio_f32.to_vec());
        let sigmas_f = Arc::new(sigmas.to_vec());
        let ulysses_for_f = Arc::clone(&self.ulysses_runtime);
        let primary_for_f = Arc::clone(&self.primary_checkpoint);
        let sidecar_for_f = self.sidecar_path.clone();
        let vram_cap = self.vram_cap_bytes;
        let driver_qp = self.quant_policy.clone();
        let call_qp = quant_policy.clone();
        let call_ap = attn_policy.clone();
        let cancel_for_f = Arc::clone(&cancel_flag);
        let target_devices_f = self.target_devices.clone();

        self.ulysses_runtime
            .run_rank0_and_followers_with_yield_gate(
                &self.target_devices,
                cancel_flag,
                yield_gate_f.clone(),
                move |_dev0, pg0| {
                    rank0.engine().make_current()?;
                    rank0.set_dist(Some(pg0));
                    let res = rank0.denoise_masked_rank(
                        mask,
                        clean_video_f32,
                        clean_audio_f32,
                        initial_video_f32,
                        initial_audio_f32,
                        text_video_f32,
                        text_audio_f32,
                        text_tokens,
                        sigmas,
                        eta,
                        seed,
                        step_offset,
                        quant_policy,
                        attn_policy,
                        cb,
                    );
                    rank0.set_dist(None);
                    res.map_err(ltx25_err_to_strassen)
                },
                move |_rank, f_dev, f_pg| {
                    let helper = UlyssesLtx25Driver {
                        target_devices: target_devices_f.clone(),
                        ulysses_runtime: Arc::clone(&ulysses_for_f),
                        primary_checkpoint: Arc::clone(&primary_for_f),
                        vram_cap_bytes: vram_cap,
                        sidecar_path: sidecar_for_f.clone(),
                        quant_policy: driver_qp.clone(),
                    };
                    let (f_cache, f_key, mut pipeline) =
                        helper.acquire_follower_pipeline(f_dev, &active_loras)?;
                    pipeline.engine().make_current()?;
                    pipeline.set_dist(Some(f_pg));
                    let mut f_cb = FollowerCancelCallbacks {
                        cancel: Arc::clone(&cancel_for_f),
                        yield_gate: yield_gate_f.clone(),
                    };
                    let res = pipeline.denoise_masked_rank(
                        &mask_f,
                        &clean_v_f,
                        &clean_a_f,
                        &init_v_f,
                        &init_a_f,
                        &text_v_f,
                        &text_a_f,
                        text_tokens,
                        &sigmas_f,
                        eta,
                        seed,
                        step_offset,
                        call_qp.clone(),
                        call_ap.clone(),
                        &mut f_cb,
                    );
                    pipeline.set_dist(None);
                    pipeline.deactivate_plan();
                    pipeline.engine().release_ephemeral_buffers();
                    let keep_cached = match &res {
                        Ok(_) => true,
                        Err(e) => is_recoverable_ltx25_follower_error(e),
                    };
                    if keep_cached {
                        f_cache.insert(f_key, FollowerDitRunner::Ltx25 { pipeline });
                    }
                    res.map(|_| ()).map_err(ltx25_err_to_strassen)
                },
            )
            .map_err(ltx_2_5::Ltx25Error::Dit)
    }

    fn denoise_conditioned(
        &self,
        rank0: &mut ltx_2_5::runner::Ltx25Pipeline,
        video_state: &ltx_2_5::Ltx25ExtendedVideoState,
        audio_token_mask: &[f32],
        clean_audio_f32: &[f32],
        initial_audio_f32: &[f32],
        text_video_f32: &[f32],
        text_audio_f32: &[f32],
        text_tokens: usize,
        sigmas: &[f64],
        eta: f64,
        seed: u64,
        step_offset: usize,
        ancestral_seed_offset: u64,
        quant_policy: strassen::adapter::QuantPolicy,
        attn_policy: strassen::adapter::AttentionPolicy,
        cb: &mut dyn strassen::model::RunCallbacks,
    ) -> ltx_2_5::Result<ltx_2_5::runner::ConditionedDenoiseOutput> {
        let cancel_flag = cb.cancel_token();
        let yield_gate_f = cb.yield_gate();
        let active_loras = Arc::clone(rank0.loras());
        let video_state_f = Arc::new(video_state.clone());
        let audio_mask_f = Arc::new(audio_token_mask.to_vec());
        let clean_a_f = Arc::new(clean_audio_f32.to_vec());
        let init_a_f = Arc::new(initial_audio_f32.to_vec());
        let text_v_f = Arc::new(text_video_f32.to_vec());
        let text_a_f = Arc::new(text_audio_f32.to_vec());
        let sigmas_f = Arc::new(sigmas.to_vec());
        let ulysses_for_f = Arc::clone(&self.ulysses_runtime);
        let primary_for_f = Arc::clone(&self.primary_checkpoint);
        let sidecar_for_f = self.sidecar_path.clone();
        let vram_cap = self.vram_cap_bytes;
        let driver_qp = self.quant_policy.clone();
        let call_qp = quant_policy.clone();
        let call_ap = attn_policy.clone();
        let cancel_for_f = Arc::clone(&cancel_flag);
        let target_devices_f = self.target_devices.clone();

        self.ulysses_runtime
            .run_rank0_and_followers_with_yield_gate(
                &self.target_devices,
                cancel_flag,
                yield_gate_f.clone(),
                move |_dev0, pg0| {
                    rank0.engine().make_current()?;
                    rank0.set_dist(Some(pg0));
                    let res = rank0.denoise_conditioned_rank(
                        video_state,
                        audio_token_mask,
                        clean_audio_f32,
                        initial_audio_f32,
                        text_video_f32,
                        text_audio_f32,
                        text_tokens,
                        sigmas,
                        eta,
                        seed,
                        step_offset,
                        ancestral_seed_offset,
                        quant_policy,
                        attn_policy,
                        cb,
                    );
                    rank0.set_dist(None);
                    res.map_err(ltx25_err_to_strassen)
                },
                move |_rank, f_dev, f_pg| {
                    let helper = UlyssesLtx25Driver {
                        target_devices: target_devices_f.clone(),
                        ulysses_runtime: Arc::clone(&ulysses_for_f),
                        primary_checkpoint: Arc::clone(&primary_for_f),
                        vram_cap_bytes: vram_cap,
                        sidecar_path: sidecar_for_f.clone(),
                        quant_policy: driver_qp.clone(),
                    };
                    let (f_cache, f_key, mut pipeline) =
                        helper.acquire_follower_pipeline(f_dev, &active_loras)?;
                    pipeline.engine().make_current()?;
                    pipeline.set_dist(Some(f_pg));
                    let mut f_cb = FollowerCancelCallbacks {
                        cancel: Arc::clone(&cancel_for_f),
                        yield_gate: yield_gate_f.clone(),
                    };
                    let res = pipeline.denoise_conditioned_rank(
                        &video_state_f,
                        &audio_mask_f,
                        &clean_a_f,
                        &init_a_f,
                        &text_v_f,
                        &text_a_f,
                        text_tokens,
                        &sigmas_f,
                        eta,
                        seed,
                        step_offset,
                        ancestral_seed_offset,
                        call_qp.clone(),
                        call_ap.clone(),
                        &mut f_cb,
                    );
                    pipeline.set_dist(None);
                    pipeline.deactivate_plan();
                    pipeline.engine().release_ephemeral_buffers();
                    let keep_cached = match &res {
                        Ok(_) => true,
                        Err(e) => is_recoverable_ltx25_follower_error(e),
                    };
                    if keep_cached {
                        f_cache.insert(f_key, FollowerDitRunner::Ltx25 { pipeline });
                    }
                    res.map(|_| ()).map_err(ltx25_err_to_strassen)
                },
            )
            .map_err(ltx_2_5::Ltx25Error::Dit)
    }
}

/// Multi-rank Ulysses Sequence Parallelism driver for [`kandinsky_6::Kandinsky6Pipeline`].
#[cfg(feature = "cuda")]
struct UlyssesKandinsky6Driver {
    target_devices: Vec<i32>,
    ulysses_runtime: Arc<UlyssesRuntime>,
    primary_checkpoint: Arc<tensorfs::store::Checkpoint>,
    vram_cap_bytes: Option<u64>,
    sidecar_path: std::path::PathBuf,
    quant_policy: strassen::adapter::QuantPolicy,
    cancel_flag: Arc<AtomicBool>,
}

#[cfg(feature = "cuda")]
impl kandinsky_6::Kandinsky6MultiRankDriver for UlyssesKandinsky6Driver {
    fn world_size(&self) -> usize {
        self.target_devices.len()
    }

    fn run_generate(
        &self,
        pipeline: &mut kandinsky_6::Kandinsky6Pipeline,
        ctx: strassen::ctx::StepCtx,
        params: &kandinsky_6::Kandinsky6GenerateParams,
        text: &kandinsky_6::Kandinsky6TextConditioning,
        media: &kandinsky_6::Kandinsky6ConditioningMedia,
        follower: kandinsky_6::Kandinsky6FollowerPayload,
        yield_gate: Option<Arc<strassen::yield_gate::StepYieldGate>>,
        on_step: &mut (dyn FnMut(usize, usize) + Send),
    ) -> Result<kandinsky_6::Kandinsky6Output> {
        let mut params_follower = params.clone();
        params_follower.decode_video = false;
        params_follower.decode_audio = false;

        let ulysses_for_f = Arc::clone(&self.ulysses_runtime);
        let primary_for_f = Arc::clone(&self.primary_checkpoint);
        let sidecar_for_f = self.sidecar_path.clone();
        let vram_cap = self.vram_cap_bytes;
        let qp_for_f = self.quant_policy.clone();
        let cancel_for_f = Arc::clone(&self.cancel_flag);
        let yg_r0 = yield_gate.clone();
        let yg_f = yield_gate.clone();

        tracing::info!(
            target_devices = ?self.target_devices,
            world_size = self.target_devices.len(),
            "Kandinsky 6.0 launching multi-GPU Ulysses Sequence Parallelism"
        );

        self.ulysses_runtime
            .run_rank0_and_followers_with_yield_gate(
                &self.target_devices,
                Arc::clone(&self.cancel_flag),
                yield_gate,
                move |_dev0, pg0| {
                    ctx.engine().make_current()?;
                    let mut r0_ctx = ctx.with_dist(pg0);
                    pipeline.set_yield_gate(yg_r0);
                    let res = pipeline
                        .generate(&mut r0_ctx, params, text, media, |step_idx, total| {
                            on_step(step_idx, total);
                        })
                        .map_err(kandinsky6_err_to_strassen);
                    pipeline.set_yield_gate(None);
                    res
                },
                move |_rank, f_dev, f_pg| {
                    let f_cache =
                        ulysses_for_f.follower_warm_cache(f_dev, "kandinsky-6");
                    let f_key = build_follower_dit_warm_key(
                        "kandinsky-6",
                        f_dev,
                        &primary_for_f.id().sha256,
                        qp_for_f.clone(),
                    );
                    let (cached, evicted_dev) = f_cache.take_matching_or_evict(&f_key);
                    if let Some(ev_dev) = evicted_dev {
                        let _ = crate::gpu_residency::reclaim_after_eviction(ev_dev);
                    }
                    let (f_engine, mut f_pipeline) = match cached {
                        Some(FollowerDitRunner::Kandinsky6 { engine, pipeline }) => {
                            (engine, pipeline)
                        }
                        _ => {
                            let engine = strassen::engine::Engine::cuda(
                                strassen::engine::EngineConfig::new()
                                    .with_device(f_dev)
                                    .with_sidecar_path(&sidecar_for_f)
                                    .with_optional_vram_budget_bytes(vram_cap),
                            )?;
                            let dit_comp = primary_for_f
                                .component("transformer")
                                .map_err(|e| Error::Weights(e.to_string()))?;
                            let dit_cfg = kandinsky_6::Kandinsky6Config::from_component(dit_comp)
                                .map_err(|e| Error::Config(e.to_string()))?;
                            let dit_loader = strassen::weights::WeightLoader::from_checkpoint_live(
                                Arc::clone(&engine),
                                Arc::clone(&primary_for_f),
                                "transformer",
                                qp_for_f.clone(),
                            )?
                            .with_vram_budget(engine.vram_budget_bytes(), 512 * 1024 * 1024);
                            let dit = kandinsky_6::Kandinsky6Dit::load(&dit_cfg, dit_loader)
                                .map_err(|e| Error::Config(e.to_string()))?;
                            let p = kandinsky_6::Kandinsky6Pipeline::new(
                                dit, None, None, None, None, false,
                            );
                            (engine, Box::new(p))
                        }
                    };
                    f_engine.make_current()?;
                    f_pipeline.set_loras(Arc::clone(&follower.active_loras));
                    f_pipeline.set_yield_gate(yg_f.clone());

                    let f_attn_policy = crate::resolve_image_attention_policy_for_lane(
                        follower.profile,
                        follower.attention_backend,
                        f_engine.arch(),
                        follower.dit_lane,
                    )?;
                    let mut f_ctx = strassen::ctx::StepCtx::with_engine(
                        Arc::clone(&f_engine),
                        256 * 1024 * 1024,
                    )?
                    .with_attn_policy(f_attn_policy)
                    .with_cancel(Arc::clone(&cancel_for_f))
                    .with_dist(f_pg);
                    let f_qwen_embeds = f_ctx.from_host_bf16(
                        &follower.qwen_bf16,
                        [1, follower.qwen_seq_len, follower.qwen_hidden_dim],
                    )?;
                    let f_clip_pooled = f_ctx
                        .from_host_f32(&follower.clip_pooled_f32, [1, follower.clip_pooled_dim])?;
                    let f_neg_qwen_embeds = match follower.neg_qwen_host.as_ref() {
                        Some((bytes, sl, hd)) => Some(f_ctx.from_host_bf16(bytes, [1, *sl, *hd])?),
                        None => None,
                    };
                    let f_neg_clip_pooled = match follower.neg_clip_pooled_f32.as_ref() {
                        Some(vals) => {
                            Some(f_ctx.from_host_f32(vals, [1, follower.clip_pooled_dim])?)
                        }
                        None => None,
                    };
                    let f_text = kandinsky_6::Kandinsky6TextConditioning {
                        qwen_embeds: f_qwen_embeds,
                        clip_pooled: f_clip_pooled,
                        attention_mask: (*follower.attention_mask).clone(),
                        neg_qwen_embeds: f_neg_qwen_embeds,
                        neg_clip_pooled: f_neg_clip_pooled,
                        neg_attention_mask: (*follower.neg_attention_mask).clone(),
                    };
                    let f_media = kandinsky_6::Kandinsky6ConditioningMedia {
                        ref_image_latents: match follower.ref_image_latents.as_ref() {
                            Some((vals, shape)) => Some(f_ctx.from_host_f32(vals, *shape)?),
                            None => None,
                        },
                        ref_video_latent: match follower.ref_video_latent.as_ref() {
                            Some((vals, shape)) => Some(f_ctx.from_host_f32(vals, *shape)?),
                            None => None,
                        },
                        ref_audio_latent: match follower.ref_audio_latent.as_ref() {
                            Some((vals, shape)) => Some(f_ctx.from_host_f32(vals, *shape)?),
                            None => None,
                        },
                        ..kandinsky_6::Kandinsky6ConditioningMedia::default()
                    };

                    let res = f_pipeline
                        .generate(&mut f_ctx, &params_follower, &f_text, &f_media, |_, _| {})
                        .map(|_| ())
                        .map_err(kandinsky6_err_to_strassen);
                    f_pipeline.set_yield_gate(None);
                    f_engine.release_ephemeral_buffers();
                    if res.is_ok() {
                        f_cache.insert(
                            f_key,
                            FollowerDitRunner::Kandinsky6 {
                                engine: f_engine,
                                pipeline: f_pipeline,
                            },
                        );
                    }
                    res
                },
            )
    }
}

/// Attach multi-GPU Ulysses Sequence Parallelism drivers onto a migrated [`ModelPlugin`]'s
/// [`strassen_model::WeightSlots`] when `target_devices.len() > 1`.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn attach_plugin_multi_rank_drivers(
    family: &str,
    target_devices: &[i32],
    ulysses: &Arc<UlyssesRuntime>,
    primary_checkpoint: &Arc<tensorfs::store::Checkpoint>,
    vram_cap_bytes: Option<u64>,
    sidecar_path: &std::path::Path,
    quant_policy: &strassen::adapter::QuantPolicy,
    cancel_flag: &Arc<AtomicBool>,
    active_loras: &Arc<strassen::adapter::LoraSet>,
    run_weights: &mut strassen_model::WeightSlots,
) -> Option<FollowerWarmupGuard> {
    if target_devices.len() <= 1 {
        return None;
    }
    match family {
        "ltx25" => {
            tracing::info!(
                target_devices = ?target_devices,
                world_size = target_devices.len(),
                "ltx-2.5 ModelPlugin attaching multi-GPU Ulysses Sequence Parallelism driver"
            );
            let driver = Arc::new(UlyssesLtx25Driver {
                target_devices: target_devices.to_vec(),
                ulysses_runtime: Arc::clone(ulysses),
                primary_checkpoint: Arc::clone(primary_checkpoint),
                vram_cap_bytes,
                sidecar_path: sidecar_path.to_path_buf(),
                quant_policy: quant_policy.clone(),
            });
            let warm_driver = Arc::clone(&driver);
            let warm_loras = Arc::clone(active_loras);
            let warm_cancel = Arc::clone(cancel_flag);
            let warmup_guard =
                ulysses.kickoff_follower_warmup(target_devices, move |dev, warmup_abort| {
                    if warm_cancel.load(Ordering::Acquire) || warmup_abort.load(Ordering::Acquire) {
                        return;
                    }
                    if let Ok((f_cache, f_key, pipeline)) =
                        warm_driver.acquire_follower_pipeline(dev, &warm_loras)
                    {
                        f_cache.insert(f_key, FollowerDitRunner::Ltx25 { pipeline });
                    }
                });
            run_weights.insert_resource(
                ltx_2_5::LTX25_MULTI_RANK_RESOURCE_KEY,
                Arc::new(ltx_2_5::Ltx25MultiRankHandle {
                    driver,
                    world_size: target_devices.len(),
                }),
            );
            Some(warmup_guard)
        }
        "kandinsky-6" => {
            let driver = Arc::new(UlyssesKandinsky6Driver {
                target_devices: target_devices.to_vec(),
                ulysses_runtime: Arc::clone(ulysses),
                primary_checkpoint: Arc::clone(primary_checkpoint),
                vram_cap_bytes,
                sidecar_path: sidecar_path.to_path_buf(),
                quant_policy: quant_policy.clone(),
                cancel_flag: Arc::clone(cancel_flag),
            });
            run_weights.insert_resource(
                kandinsky_6::KANDINSKY6_MULTI_RANK_RESOURCE_KEY,
                Arc::new(kandinsky_6::Kandinsky6MultiRankHandle(driver)),
            );
            None
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parallel_capabilities_registry_truthfully_gates_four_flagship_models() {
        assert!(parallel_capabilities_for(false).is_empty());

        let caps = parallel_capabilities_for(true);
        assert_eq!(caps.len(), 4);

        // 4 wired flagship models & allowed entrypoints
        assert!(lookup_parallel_capability_in(&caps, "minimax-h3", "generate").is_some());
        assert!(lookup_parallel_capability_in(&caps, "minimax-h3", "ref2va_segment").is_some());
        assert!(lookup_parallel_capability_in(&caps, "minimax-h3", "orbit").is_some());
        assert!(lookup_parallel_capability_in(&caps, "minimax-h3-image", "generate").is_some());
        assert!(lookup_parallel_capability_in(&caps, "ltx25", "generate").is_some());
        assert!(lookup_parallel_capability_in(&caps, "ltx-2.5", "retake").is_some());
        assert!(lookup_parallel_capability_in(&caps, "kandinsky-6", "generate").is_some());

        // Single-GPU models & non-Ulysses entrypoints stay strictly absent (fail closed!)
        assert!(lookup_parallel_capability_in(&caps, "minimax-h3", "latent_upscale").is_none());
        assert!(lookup_parallel_capability_in(&caps, "hunyuan-image-3", "generate").is_none());
        assert!(lookup_parallel_capability_in(&caps, "flux2", "generate").is_none());
        assert!(lookup_parallel_capability_in(&caps, "sdxl", "generate").is_none());
        assert!(lookup_parallel_capability_in(&caps, "qwen-image-2", "generate").is_none());
        assert!(lookup_parallel_capability_in(&caps, "birefnet", "remove_background").is_none());
    }

    #[test]
    fn compiled_parallel_capabilities_agrees_with_plugin_registry_and_catalog_specs() {
        let caps_ready = parallel_capabilities_for_probe(true, true);
        let caps_no_nccl = parallel_capabilities_for_probe(true, false);
        assert_eq!(caps_ready.len(), ULYSSES_WIRED_FAMILIES.len());
        for cap in &caps_no_nccl {
            assert_eq!(cap.supported_degrees, vec![1], "{} must clamp to [1] without NCCL revoke", cap.family);
        }

        let registry = PluginRegistry::default_builtin();
        for cap in &caps_ready {
            let plugin = registry.resolve(&cap.family).expect("advertised family in PluginRegistry");
            let plugin_deg: Vec<u32> = plugin.parallel_degrees().iter().map(|&d| d as u32).collect();
            assert_eq!(cap.supported_degrees, plugin_deg, "family {} degrees mismatch", cap.family);

            let spec = cozy_model_catalog::ALL_SPECS
                .iter()
                .copied()
                .find(|s| normalize_parallel_family(s.family) == normalize_parallel_family(&cap.family))
                .expect("advertised family in ALL_SPECS");
            for &deg in spec.parallel_degrees {
                assert!(cap.supported_degrees.contains(&(deg as u32)), "{} missing catalog degree {deg}", cap.family);
            }
        }

        let deg_of = |fam: &str| caps_ready.iter().find(|c| c.family == fam).unwrap().supported_degrees.clone();
        let spec_deg = |s: &cozy_plugin_spec::ModelSpec| s.parallel_degrees.iter().map(|&d| d as u32).collect::<Vec<_>>();
        assert_eq!(deg_of("ltx25"), spec_deg(&cozy_model_catalog::models::ltx_2_5::SPEC));
        assert_eq!(deg_of("ltx25"), vec![1, 2]);
        assert_eq!(deg_of("kandinsky-6"), spec_deg(&cozy_model_catalog::models::kandinsky_6::SPEC));
        assert_eq!(deg_of("kandinsky-6"), vec![1, 2]);
        assert_eq!(deg_of("minimax-h3"), vec![1, 2, 4, 7, 8]);
        assert_eq!(deg_of("minimax-h3-image"), vec![1, 2, 4, 8]);

        // Models without Ulysses runtime wiring (`hunyuan-image-3`) stay single-GPU in ALL_SPECS and unadvertised.
        assert_eq!(cozy_model_catalog::models::hunyuan_image_3::SPEC.parallel_degrees, &[1]);
        assert!(caps_ready.iter().all(|c| c.family != "hunyuan-image-3"));
        assert_eq!(
            compiled_parallel_capabilities(),
            parallel_capabilities_for_probe(cfg!(feature = "cuda"), nccl_multi_gpu_ready())
        );
    }

    #[test]
    fn rank_pool_runs_concurrent_ranks_and_propagates_errors_and_panics_without_deadlock() {
        let pool = RankPool::new();
        let cache = Arc::new(NcclCliqueCache::new());
        let clique = Arc::new(CachedClique {
            devices: vec![0, 1, 2],
            groups: vec![
                ProcessGroup::simulated_cpu(3, 0).unwrap(),
                ProcessGroup::simulated_cpu(3, 1).unwrap(),
                ProcessGroup::simulated_cpu(3, 2).unwrap(),
            ],
            poisoned: AtomicBool::new(false),
            active_runs: AtomicUsize::new(0),
            last_used: AtomicU64::new(0),
        });
        let cancel = Arc::new(AtomicBool::new(false));

        // 1. Happy path across 3 simulated ranks returns ordered outputs and keeps clique healthy.
        let out = pool
            .run_on_ranks(&cache, &clique, &cancel, |rank, dev, pg| {
                assert_eq!(pg.world_size(), 3);
                assert_eq!(pg.rank(), rank);
                Ok(rank * 10 + dev as usize)
            })
            .unwrap();
        assert_eq!(out, vec![0, 11, 22]);
        assert!(!clique.is_poisoned());

        // 2. Rank 1 error immediately poisons/revokes the clique and returns Err cleanly.
        let err = pool
            .run_on_ranks(&cache, &clique, &cancel, |rank, _dev, _pg| -> Result<usize> {
                if rank == 1 {
                    Err(Error::OutOfMemory("simulated rank 1 OOM".into()))
                } else {
                    Ok(rank)
                }
            })
            .unwrap_err();
        assert!(err.to_string().contains("simulated rank 1 OOM"));
        assert!(clique.is_poisoned());

        // 3. Rank panic is caught safely (no thread abort / hang) and poisons the clique.
        let clique2 = Arc::new(CachedClique {
            devices: vec![0, 1],
            groups: vec![
                ProcessGroup::simulated_cpu(2, 0).unwrap(),
                ProcessGroup::simulated_cpu(2, 1).unwrap(),
            ],
            poisoned: AtomicBool::new(false),
            active_runs: AtomicUsize::new(0),
            last_used: AtomicU64::new(0),
        });
        let panic_err = pool
            .run_on_ranks(&cache, &clique2, &cancel, |rank, _dev, _pg| -> Result<usize> {
                if rank == 0 {
                    panic!("simulated rank 0 panic");
                }
                Ok(rank)
            })
            .unwrap_err();
        assert!(panic_err.to_string().contains("simulated rank 0 panic"));
        assert!(clique2.is_poisoned());
    }

    #[test]
    fn follower_warmup_guard_cancels_and_joins_on_drop() {
        let pool = RankPool::new();
        let finished = Arc::new(AtomicUsize::new(0));
        let saw_cancel = Arc::new(AtomicBool::new(false));
        let started = Arc::new(std::sync::Barrier::new(2));

        let fin_w = Arc::clone(&finished);
        let cancel_w = Arc::clone(&saw_cancel);
        let start_w = Arc::clone(&started);
        let guard = pool.kickoff_follower_warmup(&[0, 1], move |_dev, abort| {
            start_w.wait();
            while !abort.load(Ordering::Acquire) {
                std::thread::sleep(Duration::from_millis(5));
            }
            cancel_w.store(true, Ordering::Release);
            fin_w.fetch_add(1, Ordering::AcqRel);
        });
        started.wait();
        drop(guard);
        assert!(saw_cancel.load(Ordering::Acquire));
        assert_eq!(finished.load(Ordering::Acquire), 1);
    }

    #[test]
    fn nccl_clique_cache_rejects_when_all_per_gpu_live_cliques_are_active() {
        let cache = NcclCliqueCache::with_max_live_per_gpu(1);
        let active_clique = Arc::new(CachedClique {
            devices: vec![0, 1],
            groups: vec![
                ProcessGroup::simulated_cpu(2, 0).unwrap(),
                ProcessGroup::simulated_cpu(2, 1).unwrap(),
            ],
            poisoned: AtomicBool::new(false),
            active_runs: AtomicUsize::new(1),
            last_used: AtomicU64::new(1),
        });
        cache
            .cliques
            .lock()
            .unwrap()
            .insert(vec![0, 1], Arc::clone(&active_clique));

        // Acquiring a different gang [0, 2] while [0, 1] is actively running on GPU 0 (limit=1)
        // MUST reject cleanly without evicting the active clique!
        let err = cache
            .acquire(&[0, 2])
            .err()
            .expect("busy GPU at max_live_per_gpu must reject");
        assert!(
            err.to_string().contains("active NCCL cliques (max 1 per GPU)"),
            "unexpected error: {err}"
        );
        assert_eq!(cache.cliques.lock().unwrap().len(), 1);
    }
}
