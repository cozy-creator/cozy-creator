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

use std::collections::BTreeMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use executor_api::ParallelCapability;
use strassen::engine::ProcessGroup;
use strassen::{Error, Result};

#[cfg(feature = "cuda")]
use std::collections::HashMap;

#[cfg(feature = "cuda")]
use crate::dispatch::ModelFamily;
#[cfg(feature = "cuda")]
use crate::warm_cache::{WarmAdapterKey, WarmRunnerCache};

/// Supported Ulysses parallelism degrees across all 4 wired DiT families (`strassen::dist::UlyssesPlan`
/// supports arbitrary balanced head & sequence splits including `P = 3` and `P = 7` with zero padding).
pub const DEFAULT_ULYSSES_DEGREES: &[u32] = &[1, 2, 3, 4, 7, 8];

/// Default minimum packed sequence token count before engaging Ulysses on NVLink/NVSwitch.
pub const DEFAULT_MIN_TOKENS_NVLINK: usize = 10_000;

/// Default minimum packed sequence token count before engaging Ulysses on PCIe Gen4/5.
pub const DEFAULT_MIN_TOKENS_PCIE: usize = 24_000;

/// Default timeout passed to `ProcessGroup::revoke_on_cancel` on error/cancel/panic unwind.
const CLIQUE_REVOKE_TIMEOUT: Duration = Duration::from_secs(5);

/// Poll interval for the cancel/error watcher thread during active multi-rank collectives.
const CANCEL_WATCH_POLL_INTERVAL: Duration = Duration::from_millis(20);

/// Return the truthful, compiled-in multi-GPU [`ParallelCapability`] list advertised in `Hello`.
///
/// Strictly returns an empty list when compiled without `--features cuda` (fail closed).
pub fn compiled_parallel_capabilities() -> Vec<ParallelCapability> {
    parallel_capabilities_for(cfg!(feature = "cuda"))
}

/// Deterministic capability registry builder parameterized by `cuda_compiled` (for offline tests).
pub fn parallel_capabilities_for(cuda_compiled: bool) -> Vec<ParallelCapability> {
    if !cuda_compiled {
        return Vec::new();
    }
    vec![
        ParallelCapability {
            family: "minimax-h3".to_owned(),
            entrypoints: vec![
                "generate".to_owned(),
                "fl2va_segment".to_owned(),
                "ref2va_segment".to_owned(),
                "edit".to_owned(),
                "retake".to_owned(),
                "regenerate_shot".to_owned(),
                "orbit".to_owned(),
            ],
            supported_degrees: DEFAULT_ULYSSES_DEGREES.to_vec(),
            min_tokens_nvlink: DEFAULT_MIN_TOKENS_NVLINK,
            min_tokens_pcie: DEFAULT_MIN_TOKENS_PCIE,
        },
        ParallelCapability {
            family: "minimax-h3-image".to_owned(),
            entrypoints: vec!["generate".to_owned(), "edit".to_owned()],
            supported_degrees: DEFAULT_ULYSSES_DEGREES.to_vec(),
            min_tokens_nvlink: DEFAULT_MIN_TOKENS_NVLINK,
            min_tokens_pcie: DEFAULT_MIN_TOKENS_PCIE,
        },
        ParallelCapability {
            family: "ltx25".to_owned(),
            entrypoints: vec!["generate".to_owned(), "retake".to_owned()],
            supported_degrees: DEFAULT_ULYSSES_DEGREES.to_vec(),
            min_tokens_nvlink: DEFAULT_MIN_TOKENS_NVLINK,
            min_tokens_pcie: DEFAULT_MIN_TOKENS_PCIE,
        },
        ParallelCapability {
            family: "kandinsky-6".to_owned(),
            entrypoints: vec!["generate".to_owned()],
            supported_degrees: DEFAULT_ULYSSES_DEGREES.to_vec(),
            min_tokens_nvlink: DEFAULT_MIN_TOKENS_NVLINK,
            min_tokens_pcie: DEFAULT_MIN_TOKENS_PCIE,
        },
    ]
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
        }
    }
}

/// Process-wide cache of live NCCL cliques keyed by sorted logical device ordinals.
#[derive(Default)]
pub struct NcclCliqueCache {
    cliques: Mutex<BTreeMap<Vec<i32>, Arc<CachedClique>>>,
}

impl NcclCliqueCache {
    pub fn new() -> Self {
        Self {
            cliques: Mutex::new(BTreeMap::new()),
        }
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

        {
            let map = self.cliques.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(existing) = map.get(&sorted)
                && !existing.is_poisoned()
            {
                return Ok(Arc::clone(existing));
            }
        }

        let groups = ProcessGroup::init_all(&sorted)?;
        let clique = Arc::new(CachedClique {
            devices: sorted.clone(),
            groups,
            poisoned: AtomicBool::new(false),
            active_runs: AtomicUsize::new(0),
        });
        let mut map = self.cliques.lock().unwrap_or_else(|e| e.into_inner());
        map.insert(sorted, Arc::clone(&clique));
        Ok(clique)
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

    /// Number of currently cached multi-GPU cliques.
    pub fn cached_count(&self) -> usize {
        self.cliques.lock().unwrap_or_else(|e| e.into_inner()).len()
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

struct RankWorker {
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
            tx: Mutex::new(Some(tx)),
            handle: Mutex::new(Some(handle)),
        })
    }

    fn send(&self, job: RankJob) -> Result<()> {
        let guard = self.tx.lock().unwrap_or_else(|e| e.into_inner());
        let tx = guard.as_ref().ok_or_else(|| {
            Error::Schedule("Ulysses RankWorker channel already shut down".into())
        })?;
        tx.send(job).map_err(|_| {
            Error::Schedule("Ulysses RankWorker thread exited unexpectedly".into())
        })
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

        let guard = Arc::new(CliqueCancelGuard::new(
            Arc::clone(clique_cache),
            Arc::clone(clique),
        ));
        let active_run = CliqueRunGuard::new(clique);
        // Pre-acquire ALL worker handles before dispatching ANY rank job so a worker spawn error
        // can never leave a subset of ranks dispatched and deadlocked inside NCCL.
        let mut workers = Vec::with_capacity(world_size);
        for &device in devices {
            workers.push(self.worker_for(device)?);
        }

        let f_arc = Arc::new(f);
        let done_pair = Arc::new((Mutex::new(false), Condvar::new()));
        let abort_triggered = Arc::new(AtomicBool::new(false));

        let mut receivers = Vec::with_capacity(world_size);
        let mut dispatch_err: Option<Error> = None;
        for (rank, worker) in workers.into_iter().enumerate() {
            let device = devices[rank];
            let pg = Arc::clone(&groups[rank]);
            let f_cloned = Arc::clone(&f_arc);
            let guard_cloned = Arc::clone(&guard);
            let abort_cloned = Arc::clone(&abort_triggered);
            let (res_tx, res_rx) = mpsc::sync_channel::<Result<T>>(1);

            if let Err(err) = worker.send(Box::new(move || {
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
                if res.is_err() && !abort_cloned.swap(true, Ordering::AcqRel) {
                    // Unblock peer ranks waiting inside NCCL collectives immediately!
                    guard_cloned.revoke_now();
                }
                if res.is_err() || pg.is_poisoned() {
                    // Abort ONLY this rank's own NCCL communicator on its owning thread if
                    // revocation marked it for abort (never aborting peer ranks cross-thread).
                    pg.abort_own_rank();
                }
                drop(pg);
                drop(guard_cloned);
                let _ = res_tx.send(res);
            })) {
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
        let mut first_err: Option<Error> = None;

        thread::scope(|s| {
            let done_w = Arc::clone(&done_pair);
            let cancel_w = Arc::clone(cancel_flag);
            let guard_w = Arc::clone(&guard);
            let abort_w = Arc::clone(&abort_triggered);
            let watcher = s.spawn(move || {
                let (lock, cv) = &*done_w;
                let mut done = lock.lock().unwrap_or_else(|e| e.into_inner());
                while !*done {
                    if cancel_w.load(Ordering::Acquire) {
                        if !abort_w.swap(true, Ordering::AcqRel) {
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
                    Ok(Ok(val)) => {
                        results[rank] = Some(val);
                    }
                    Ok(Err(err)) => {
                        if first_err.is_none() {
                            first_err = Some(err);
                        }
                    }
                    Err(_) => {
                        if !abort_triggered.swap(true, Ordering::AcqRel) {
                            guard.revoke_now();
                        }
                        if first_err.is_none() {
                            first_err = Some(Error::Schedule(format!(
                                "Ulysses rank {rank} (GPU {device}) channel closed before replying"
                            )));
                        }
                    }
                }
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

        if let Some(err) = first_err {
            return Err(err);
        }
        if cancel_flag.load(Ordering::Acquire) {
            return Err(Error::Cancelled);
        }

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
    /// follower immediately revokes the NCCL clique so every peer unblocks in milliseconds, and
    /// all follower threads complete before this method returns.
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

        let guard = Arc::new(CliqueCancelGuard::new(
            Arc::clone(clique_cache),
            Arc::clone(clique),
        ));
        let active_run = CliqueRunGuard::new(clique);
        // Pre-acquire ALL follower worker handles before dispatching ANY follower job so a
        // worker spawn error can never strand earlier followers inside NCCL.
        let mut follower_workers = Vec::with_capacity(world_size - 1);
        for &device in &devices[1..] {
            follower_workers.push(self.worker_for(device)?);
        }

        let ff_arc = Arc::new(follower_fn);
        let done_pair = Arc::new((Mutex::new(false), Condvar::new()));
        let abort_triggered = Arc::new(AtomicBool::new(false));

        let mut follower_rxs = Vec::with_capacity(world_size - 1);
        let mut dispatch_err: Option<Error> = None;
        for (offset, worker) in follower_workers.into_iter().enumerate() {
            let rank = offset + 1;
            let device = devices[rank];
            let pg = Arc::clone(&groups[rank]);
            let ff_cloned = Arc::clone(&ff_arc);
            let guard_cloned = Arc::clone(&guard);
            let abort_cloned = Arc::clone(&abort_triggered);
            let (res_tx, res_rx) = mpsc::sync_channel::<Result<()>>(1);

            if let Err(err) = worker.send(Box::new(move || {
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
                if res.is_err() && !abort_cloned.swap(true, Ordering::AcqRel) {
                    guard_cloned.revoke_now();
                }
                if res.is_err() || pg.is_poisoned() {
                    pg.abort_own_rank();
                }
                drop(pg);
                drop(guard_cloned);
                let _ = res_tx.send(res);
            })) {
                if !abort_triggered.swap(true, Ordering::AcqRel) {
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

        let mut rank0_out: Option<Result<R0>> = None;
        let mut follower_err: Option<Error> = None;

        thread::scope(|s| {
            let done_w = Arc::clone(&done_pair);
            let cancel_w = Arc::clone(cancel_flag);
            let guard_w = Arc::clone(&guard);
            let abort_w = Arc::clone(&abort_triggered);
            let watcher = s.spawn(move || {
                let (lock, cv) = &*done_w;
                let mut done = lock.lock().unwrap_or_else(|e| e.into_inner());
                while !*done {
                    if cancel_w.load(Ordering::Acquire) {
                        if !abort_w.swap(true, Ordering::AcqRel) {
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
            if r0.is_err() && !abort_triggered.swap(true, Ordering::AcqRel) {
                guard.revoke_now();
            }
            if r0.is_err() || groups[0].is_poisoned() {
                groups[0].abort_own_rank();
            }
            rank0_out = Some(r0);

            for (rank, device, rx) in follower_rxs {
                match rx.recv() {
                    Ok(Ok(())) => {}
                    Ok(Err(err)) => {
                        if follower_err.is_none() {
                            follower_err = Some(err);
                        }
                    }
                    Err(_) => {
                        if !abort_triggered.swap(true, Ordering::AcqRel) {
                            guard.revoke_now();
                        }
                        if follower_err.is_none() {
                            follower_err = Some(Error::Schedule(format!(
                                "Ulysses follower rank {rank} (GPU {device}) channel closed before replying"
                            )));
                        }
                    }
                }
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

        let r0_val = rank0_out.expect("rank0 executed")?;
        if let Some(err) = follower_err {
            return Err(err);
        }
        if cancel_flag.load(Ordering::Acquire) {
            return Err(Error::Cancelled);
        }
        guard.disarm();
        Ok(r0_val)
    }
}

/// Strictly DiT-only follower runner cached on GPUs `1..P-1` (zero Video VAE, Audio VAE,
/// Vocoder, CLIP, or Upsampler weights on follower GPUs — saving 3–5 GiB VRAM per follower).
#[cfg(feature = "cuda")]
pub(crate) enum FollowerDitRunner {
    MinimaxH3 {
        engine: Arc<strassen::engine::Engine>,
        pipeline: Box<minimax_h3::runner::MinimaxH3Pipeline>,
        active_adapters: Vec<WarmAdapterKey>,
        active_turbo: bool,
    },
    MinimaxH3Image {
        pipeline: Box<minimax_h3::image_h3::MinimaxH3ImagePipeline>,
        active_adapters: Vec<WarmAdapterKey>,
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
    pub(crate) fn release_gpu_ephemera(&mut self) {
        match self {
            Self::MinimaxH3 {
                engine, pipeline, ..
            } => {
                pipeline.clear_cached_ctx();
                engine.release_ephemeral_buffers();
                engine.reclaim_own_vmm_weights();
            }
            Self::MinimaxH3Image { pipeline, .. } => {
                pipeline.engine().release_ephemeral_buffers();
                pipeline.engine().reclaim_own_vmm_weights();
            }
            Self::Ltx25 { pipeline, .. } => {
                pipeline.release_streamed_residency();
                pipeline.engine().reclaim_own_vmm_weights();
            }
            Self::Kandinsky6 { engine, .. } => {
                engine.release_ephemeral_buffers();
                engine.reclaim_own_vmm_weights();
            }
        }
    }
}

#[cfg(feature = "cuda")]
impl crate::warm_cache::WarmCacheValue for FollowerDitRunner {
    fn on_checkout(&self) {
        let engine = match self {
            Self::MinimaxH3 { engine, .. } | Self::Kandinsky6 { engine, .. } => engine,
            Self::MinimaxH3Image { pipeline, .. } => pipeline.engine(),
            Self::Ltx25 { pipeline } => pipeline.engine(),
        };
        let _ = engine.bind_current_thread_context();
    }
}

/// Per-device warm DiT-only cache for multi-rank follower GPUs (`1..P-1`).
#[cfg(feature = "cuda")]
#[derive(Default)]
pub struct MultiRankWarmCache {
    slots: Mutex<HashMap<(i32, ModelFamily), Arc<WarmRunnerCache<FollowerDitRunner>>>>,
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
        family: ModelFamily,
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
            let _ = crate::vram_authority::reclaim_after_eviction(device);
        }
        target
    }

    /// Demote all cached follower DiT runners on `device` to host RAM (reclaiming GPU VRAM).
    pub fn demote_device(&self, device: i32) {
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
                .demote_to_ram_with(|runner| runner.release_gpu_ephemera())
                .is_some()
            {
                demoted_any = true;
            }
        }
        if demoted_any {
            let _ = crate::vram_authority::reclaim_after_eviction(device);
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

/// Uniform trait for multi-GPU Ulysses Sequence Parallelism pipelines (`minimax-h3`,
/// `minimax-h3-image`, `ltx25`, `kandinsky-6`).
pub trait MultiRankApp: Send + Sync {
    /// Truthful capability descriptor published verbatim in `Hello::parallel_capabilities`.
    fn capability(&self) -> ParallelCapability;

    type SharedInputs: Send + Sync + 'static;
    type RankLatentShard: Send + 'static;
    type Output: Send;

    /// Runs ONCE on rank 0 before the rank barrier (TE/PE + media decode/encode + RNG/plan).
    fn prepare_rank0(&self) -> Result<Self::SharedInputs>;

    /// Runs concurrently on every rank `r in 0..P` inside `RankPool`'s pinned GPU threads.
    fn denoise_rank(
        &self,
        rank: usize,
        device: i32,
        pg: Arc<ProcessGroup>,
        shared: &Self::SharedInputs,
        cancel_flag: &AtomicBool,
    ) -> Result<Self::RankLatentShard>;

    /// Runs ONCE on rank 0 after rank denoising completes (VAE decode, upscale, mux/image encode).
    fn decode_rank0(&self, shards: Vec<Self::RankLatentShard>) -> Result<Self::Output>;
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
        if devices.is_empty() {
            return Err(Error::Config(
                "UlyssesRuntime::run_rank0_and_followers requires at least 1 device".into(),
            ));
        }
        if devices.len() == 1 {
            return rank0_fn(devices[0], ProcessGroup::single());
        }
        let clique = self.clique_cache.acquire(devices)?;
        self.rank_pool.run_rank0_and_followers(
            &self.clique_cache,
            &clique,
            &cancel_flag,
            rank0_fn,
            follower_fn,
        )
    }

    /// Execute a full 3-stage [`MultiRankApp`] (`prepare_rank0` -> parallel `denoise_rank` ->
    /// `decode_rank0`) on `devices`.
    pub fn execute_app<A: MultiRankApp + 'static>(
        &self,
        app: Arc<A>,
        devices: &[i32],
        cancel_flag: Arc<AtomicBool>,
    ) -> Result<A::Output> {
        let shared = Arc::new(app.prepare_rank0()?);
        let app_for_ranks = Arc::clone(&app);
        let cancel_for_ranks = Arc::clone(&cancel_flag);
        let shards = self.run_on_ranks(devices, cancel_flag, move |rank, device, pg| {
            app_for_ranks.denoise_rank(rank, device, pg, &shared, &cancel_for_ranks)
        })?;
        app.decode_rank0(shards)
    }

    /// Return the dedicated per-device DiT-only warm runner cache slot for a follower rank.
    #[cfg(feature = "cuda")]
    pub(crate) fn follower_warm_cache(
        &self,
        device: i32,
        family: ModelFamily,
    ) -> Arc<WarmRunnerCache<FollowerDitRunner>> {
        self.follower_warm_cache.slot(device, family)
    }

    /// Demote follower warm runners on `device` to host RAM and release idle clique workspaces
    /// overlapping `device` (never disturbing active runs on other GPUs).
    #[cfg(feature = "cuda")]
    pub fn demote_follower_device(&self, device: i32) {
        self.clique_cache
            .release_idle_workspaces_for_devices(&[device]);
        self.follower_warm_cache.demote_device(device);
    }

    /// No-op on non-CUDA builds (still releases idle simulated workspace metadata for `device`).
    #[cfg(not(feature = "cuda"))]
    pub fn demote_follower_device(&self, device: i32) {
        self.clique_cache
            .release_idle_workspaces_for_devices(&[device]);
    }

    /// Revoke all cached NCCL cliques and clear follower warm caches.
    pub fn clear_all(&self) {
        self.clique_cache.clear();
        #[cfg(feature = "cuda")]
        self.follower_warm_cache.clear();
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
        assert!(lookup_parallel_capability_in(&caps, "flux2", "generate").is_none());
        assert!(lookup_parallel_capability_in(&caps, "sdxl", "generate").is_none());
        assert!(lookup_parallel_capability_in(&caps, "qwen-image-2", "generate").is_none());
        assert!(lookup_parallel_capability_in(&caps, "birefnet", "remove_background").is_none());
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
}
