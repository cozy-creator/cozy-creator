//! External reclaim hook registry for `varena::GpuMemoryManager`.
//!
//! Every GPU cache or workspace outside `varena`'s direct slabs (cuDNN scratch, cuBLAS workspace,
//! `cuDeviceGraphMemTrim`, captured graphs, shared VAE caches, idle sidecars) registers a
//! [`ReclaimHook`] so ZERO VRAM is invisible to the 4-rung [`crate::GpuMemoryManager::reclaim`]
//! ladder.
//!
//! All hooks are invoked strictly **outside** `GpuMemoryManager`'s internal `state` Mutex so
//! hooks may freely call back into `varena` (e.g. dropping `PersistentPool` buffers or releasing
//! `WeightRegion`s) without risking deadlock.
#![forbid(unsafe_code)]
#![cfg_attr(not(feature = "cuda"), allow(dead_code))]

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

/// Priority tier governing which rung of `GpuMemoryManager::reclaim()` invokes a [`ReclaimHook`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HookPriority {
    /// Rung 1 (`< 1 ms`, zero-sync, zero device stall): e.g. `cuDeviceGraphMemTrim` and
    /// already-unreferenced zero-cost pools. MUST NEVER call `cuCtxSynchronize()` or drop live
    /// scratch / warm caches.
    ZeroCost = 0,
    /// Rung 3 (only after cold weight eviction): e.g. cuDNN scratch, LoRA cache, engine ephemera,
    /// captured graphs, shared VAE caches.
    WarmCache = 1,
    /// Rung 4 (last resort, after individual pending-fence waits).
    LastResort = 2,
}

/// Callback implemented by any GPU subsystem holding reclaimable VRAM outside `varena`.
pub trait ReclaimHook: Send + Sync + 'static {
    /// Human-readable hook identifier for logging and diagnostics.
    fn name(&self) -> &str;

    /// Reclaim rung at which this hook runs.
    fn priority(&self) -> HookPriority;

    /// Optional owner identifier (`OwnerHandle::id()`) allowing callers to exclude their own
    /// hooks via [`crate::ReclaimProtect::hook_owner_id`] during self-triggered allocations.
    fn owner_id(&self) -> Option<u64> {
        None
    }

    /// The owner whose runs use it too, for [`GpuMemoryManager::run_begins`](crate::GpuMemoryManager::run_begins): a text encoder has no
    /// owner, so that it leaves for its own model's steps, but it's no other run's.
    fn runs_with(&self) -> Option<u64> {
        self.owner_id()
    }

    /// Advisory estimate of currently reclaimable VRAM bytes (`0` if unknown or busy).
    fn reclaimable_bytes(&self) -> usize {
        0
    }

    /// Lets go of what it keeps in RAM if it's idle, and says whether that was any: all that is page-locked, and of the rest as much as
    /// the computer is `short` of now. What it reserves meanwhile may only be [spare](crate::PinnedHostReservation::set_spare).
    fn reclaim_ram(&self, _short: &dyn Fn() -> u64) -> bool {
        false
    }

    /// Reclaim up to `target_bytes` (or all idle bytes when `target_bytes == usize::MAX`).
    ///
    /// Returns the number of VRAM bytes freed (best-effort; `0` if busy or nothing to free).
    /// Always invoked strictly **outside** `GpuMemoryManager`'s internal `state` lock.
    fn reclaim(&self, target_bytes: usize) -> usize;
}

type GivesRam = Box<dyn Fn(&dyn Fn() -> u64) -> bool + Send + Sync>;

/// Closure-backed convenience [`ReclaimHook`].
pub struct FnReclaimHook<F>
where
    F: Fn(usize) -> usize + Send + Sync + 'static,
{
    name: String,
    priority: HookPriority,
    owner_id: Option<u64>,
    runs_with: Option<u64>,
    reclaimable_fn: Option<Box<dyn Fn() -> usize + Send + Sync>>,
    ram_fn: Option<GivesRam>,
    reclaim_fn: F,
}

impl<F> FnReclaimHook<F>
where
    F: Fn(usize) -> usize + Send + Sync + 'static,
{
    /// Create a closure-backed hook with the given `name` and `priority`.
    pub fn new(name: impl Into<String>, priority: HookPriority, reclaim_fn: F) -> Self {
        Self {
            name: name.into(),
            priority,
            owner_id: None,
            runs_with: None,
            reclaimable_fn: None,
            ram_fn: None,
            reclaim_fn,
        }
    }

    /// Says how much the hook could give back now, 0 while it is busy.
    pub fn with_reclaimable(mut self, reclaimable: impl Fn() -> usize + Send + Sync + 'static) -> Self {
        self.reclaimable_fn = Some(Box::new(reclaimable));
        self
    }

    /// See [`ReclaimHook::runs_with`].
    pub fn that_runs_with(mut self, owner_id: Option<u64>) -> Self {
        self.runs_with = owner_id;
        self
    }

    /// How it [lets go of its RAM](ReclaimHook::reclaim_ram).
    pub fn with_ram(mut self, lets_go: impl Fn(&dyn Fn() -> u64) -> bool + Send + Sync + 'static) -> Self {
        self.ram_fn = Some(Box::new(lets_go));
        self
    }

    /// Tag this hook with an owner id so self-triggered allocations can exclude it cleanly.
    pub fn with_owner_id(mut self, owner_id: u64) -> Self {
        self.owner_id = Some(owner_id);
        self
    }
}

impl<F> ReclaimHook for FnReclaimHook<F>
where
    F: Fn(usize) -> usize + Send + Sync + 'static,
{
    fn name(&self) -> &str {
        &self.name
    }

    fn priority(&self) -> HookPriority {
        self.priority
    }

    fn owner_id(&self) -> Option<u64> {
        self.owner_id
    }

    fn reclaimable_bytes(&self) -> usize {
        self.reclaimable_fn.as_ref().map_or(0, |bytes| bytes())
    }

    fn runs_with(&self) -> Option<u64> {
        self.runs_with.or(self.owner_id)
    }

    fn reclaim_ram(&self, short: &dyn Fn() -> u64) -> bool {
        self.ram_fn.as_ref().is_some_and(|lets_go| lets_go(short))
    }

    fn reclaim(&self, target_bytes: usize) -> usize {
        (self.reclaim_fn)(target_bytes)
    }
}

enum HookRef {
    Strong(Arc<dyn ReclaimHook>),
    Weak(Weak<dyn ReclaimHook>),
}

impl HookRef {
    fn upgrade(&self) -> Option<Arc<dyn ReclaimHook>> {
        match self {
            Self::Strong(h) => Some(Arc::clone(h)),
            Self::Weak(w) => w.upgrade(),
        }
    }
}

struct RegisteredHook {
    id: u64,
    /// When a [run](HookRegistry::run_begins) last used its model, as `next_id` counts; at first when it was registered.
    used: u64,
    priority: HookPriority,
    hook: HookRef,
}

/// Thread-safe registry of [`ReclaimHook`]s attached to one `GpuMemoryManager`.
#[derive(Default)]
pub(crate) struct HookRegistry {
    next_id: AtomicU64,
    /// When the last [run began](Self::run_begins).
    began: AtomicU64,
    entries: Mutex<Vec<RegisteredHook>>,
}

/// RAII guard unregistering a [`ReclaimHook`] on drop.
#[must_use = "dropping HookGuard immediately unregisters the ReclaimHook"]
pub struct HookGuard {
    id: u64,
    registry: Weak<HookRegistry>,
}

impl Drop for HookGuard {
    fn drop(&mut self) {
        if let Some(reg) = self.registry.upgrade() {
            reg.unregister(self.id);
        }
    }
}

impl HookRegistry {
    pub(crate) fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Register a strong [`ReclaimHook`] and return an RAII [`HookGuard`].
    pub(crate) fn register(self: &Arc<Self>, hook: Arc<dyn ReclaimHook>) -> HookGuard {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed) + 1;
        let priority = hook.priority();
        let mut guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        guard.push(RegisteredHook {
            id,
            used: id,
            priority,
            hook: HookRef::Strong(hook),
        });
        HookGuard {
            id,
            registry: Arc::downgrade(self),
        }
    }

    /// Register a weak [`ReclaimHook`] that self-prunes once its owner drops.
    pub(crate) fn register_weak(
        self: &Arc<Self>,
        hook: Weak<dyn ReclaimHook>,
        priority: HookPriority,
    ) -> u64 {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed) + 1;
        let mut guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        guard.retain(|entry| entry.hook.upgrade().is_some());
        guard.push(RegisteredHook {
            id,
            used: id,
            priority,
            hook: HookRef::Weak(hook),
        });
        id
    }

    /// Remove a previously registered hook by id.
    pub(crate) fn unregister(&self, id: u64) {
        let mut guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        guard.retain(|entry| entry.id != id);
    }

    /// A run begins with the models of `owners`, so the hooks of all others are asked before theirs.
    pub(crate) fn run_begins(&self, owners: &[u64]) {
        let mut entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        let now = self.next_id.fetch_add(1, Ordering::Relaxed) + 1;
        self.began.store(now, Ordering::Release);
        for entry in entries.iter_mut() {
            if entry.hook.upgrade().and_then(|hook| hook.runs_with()).is_some_and(|owner| owners.contains(&owner)) {
                entry.used = now;
            }
        }
        entries.sort_by_key(|entry| entry.used);
    }

    /// Snapshot live hooks at `priority` (pruning expired weak hooks), the one used longest ago first, so callers invoke
    /// them strictly **outside** every `varena` Mutex.
    pub(crate) fn snapshot(&self, priority: HookPriority) -> Vec<Arc<dyn ReclaimHook>> {
        let mut guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = Vec::new();
        guard.retain(|entry| match entry.hook.upgrade() {
            Some(arc) => {
                if entry.priority == priority {
                    out.push(arc);
                }
                true
            }
            None => false,
        });
        out
    }

    /// Advisory sum of reclaimable bytes across all live hooks but those of `owner_id`.
    pub(crate) fn reclaimable_bytes_beside(&self, owner_id: Option<u64>) -> usize {
        self.reclaimable_bytes_of(|_, hook| owner_id.is_none() || hook.owner_id() != owner_id)
    }

    /// The same of the models that the last [run](Self::run_begins) has no part in.
    pub(crate) fn reclaimable_bytes_beside_run(&self) -> usize {
        let began = self.began.load(Ordering::Acquire);
        self.reclaimable_bytes_of(|used, _| used < began)
    }

    fn reclaimable_bytes_of(&self, which: impl Fn(u64, &dyn ReclaimHook) -> bool) -> usize {
        let hooks: Vec<Arc<dyn ReclaimHook>> = {
            let mut guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
            let mut live = Vec::with_capacity(guard.len());
            guard.retain(|entry| match entry.hook.upgrade() {
                Some(arc) => {
                    if which(entry.used, &*arc) {
                        live.push(arc);
                    }
                    true
                }
                None => false,
            });
            live
        };
        hooks.iter().map(|hook| hook.reclaimable_bytes()).fold(0usize, usize::saturating_add)
    }
}
