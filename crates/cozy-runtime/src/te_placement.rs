//! Intra-node multi-GPU opportunistic text-encoder / prompt-expander placement
//! (`TePlacementRouter`, Disaggregated Serving Phase 1).
//!
//! Owner decision (2026-12-13):
//! - Strictly intra-node across GPUs owned by the local `cozy-runtime` daemon (zero cross-machine
//!   complexity, zero Engine/Calcifer protocol changes).
//! - Default-on for multi-GPU hosts (`COZY_TE_PLACEMENT` unset or `"opportunistic"`), cleanly
//!   opt-outable via `COZY_TE_PLACEMENT=colocated`, and a zero-overhead no-op on single-GPU hosts.
//! - Work-conserving & deadlock-free:
//!   - Peer GPU acquisition uses strictly non-blocking `GpuLaneScheduler::try_acquire_stage_nonblocking`
//!     (zero hold-and-wait wait edges => AB-BA deadlocks impossible) and holds the peer lease ONLY
//!     for the `cozy-llama` RPC window, never across DiT denoising.
//!   - If every peer GPU is busy running a DiT, reserved by a pending Ulysses gang, reclaimed, or
//!     smaller than the TE footprint, placement falls back immediately to co-located on `dit_gpu`.
//!   - [`TePlacementRouter::reclaim_gpu`] marks `gpu_ordinal` busy for an arriving DiT / Ulysses
//!     gang, drains only any in-flight TE RPC on that GPU, unloads `cozy-llama`, and yields 100%
//!     of VRAM cleanly.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex};

use crate::llm_client::{LlmClientConfig, LlmMemorySnapshot, SharedLlmClientCache};
use crate::node_daemon::{GpuLaneScheduler, LaneExecutionGuard};
use crate::vram_authority::{
    DEFAULT_DRIVER_OVERHEAD_BYTES, GpuMemoryAuthority, LlmMemorySource, LlmSidecarResidency,
};

/// Environment variable controlling intra-node multi-GPU opportunistic TE placement.
///
/// - Unset / `"auto"` / `"opportunistic"` / `"1"` / `"true"` (default): opportunistically route
///   heavy TE/PE stages to idle peer GPUs on multi-GPU hosts.
/// - `"colocated"` / `"co-located"` / `"local"` / `"0"` / `"false"` / `"off"`: always co-locate
///   TE/PE on `dit_gpu`.
pub const ENV_COZY_TE_PLACEMENT: &str = "COZY_TE_PLACEMENT";

/// Co-location VRAM pressure threshold (`90%` of usable VRAM on `dit_gpu`).
///
/// When `dit_effective_need + te_estimated_vram_bytes` exceeds `90%` of `dit_gpu`'s usable VRAM,
/// co-locating would evict a warm DiT or force a post-TE unload of `cozy-llama`, making
/// opportunistic peer placement worthwhile.
pub const COLOCATION_PRESSURE_NUM: u64 = 90;
pub const COLOCATION_PRESSURE_DEN: u64 = 100;

/// Heterogeneous peer GPU admission ceiling (`85%` of usable VRAM on a smaller peer GPU).
///
/// Prevents offloading a heavy TE (e.g. 33 GiB Qwen3-VL-32B) onto a smaller peer card (e.g. 24 GB)
/// when `dit_gpu` itself has larger VRAM capacity (e.g. 80 GB).
pub const HETEROGENEOUS_PEER_CEILING_NUM: u64 = 85;
pub const HETEROGENEOUS_PEER_CEILING_DEN: u64 = 100;

/// Placement policy mode for [`TePlacementRouter`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TePlacementMode {
    /// Default: opportunistically place heavy TE/PE stages on idle peer GPUs on multi-GPU hosts
    /// (zero-overhead no-op on single-GPU hosts).
    #[default]
    Opportunistic,
    /// Opt-out (`COZY_TE_PLACEMENT=colocated`): always co-locate TE/PE on `dit_gpu`.
    Colocated,
}

impl TePlacementMode {
    /// Parse an optional raw environment string into a [`TePlacementMode`].
    ///
    /// Returns `Some(Opportunistic)` when `None` or empty, `Some(Colocated)` for explicit opt-out
    /// spellings, and `None` for unrecognized tokens.
    pub fn parse(raw: Option<&str>) -> Option<Self> {
        let Some(s) = raw else {
            return Some(Self::Opportunistic);
        };
        let norm = s.trim().to_ascii_lowercase();
        match norm.as_str() {
            "" | "auto" | "opportunistic" | "1" | "true" | "on" | "yes" => {
                Some(Self::Opportunistic)
            }
            "colocated" | "co-located" | "local" | "0" | "false" | "off" | "no" | "disabled" => {
                Some(Self::Colocated)
            }
            _ => None,
        }
    }

    /// Resolve a [`TePlacementMode`] from a raw env value, warning and defaulting to
    /// [`Self::Opportunistic`] if the value is unrecognized.
    pub fn from_env_str(raw: Option<&str>) -> Self {
        match Self::parse(raw) {
            Some(mode) => mode,
            None => {
                tracing::warn!(
                    env = ENV_COZY_TE_PLACEMENT,
                    value = raw.unwrap_or(""),
                    "unrecognized COZY_TE_PLACEMENT value; defaulting to opportunistic (valid: opportunistic | colocated)"
                );
                Self::Opportunistic
            }
        }
    }

    /// Read [`ENV_COZY_TE_PLACEMENT`] from the process environment.
    pub fn from_env() -> Self {
        let raw = std::env::var(ENV_COZY_TE_PLACEMENT).ok();
        Self::from_env_str(raw.as_deref())
    }
}

/// Discovered visible GPU within the local node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisibleGpuInfo {
    /// Logical CUDA ordinal within this process (`0..N-1` after `CUDA_VISIBLE_DEVICES` mapping).
    pub ordinal: i32,
    /// Total physical VRAM capacity in bytes (`0` when unknown).
    pub total_vram_bytes: u64,
}

/// Parse how many CUDA devices `CUDA_VISIBLE_DEVICES` exposes (following CUDA's negative-ordinal
/// termination rule). Returns `None` when `CUDA_VISIBLE_DEVICES` is unset (no explicit mask).
pub fn parse_cuda_visible_devices_count(raw: Option<&str>) -> Option<usize> {
    let raw = raw?;
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("none")
        || trimmed.eq_ignore_ascii_case("nodevfiles")
    {
        return Some(0);
    }
    let mut count = 0usize;
    for token in trimmed.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        if let Ok(ord) = token.parse::<i32>()
            && ord < 0
        {
            break;
        }
        count += 1;
    }
    Some(count)
}

/// Discover visible local CUDA GPUs and their total physical VRAM without creating primary CUDA
/// contexts (safe to call at daemon boot before `varena::activate`).
///
/// Respects `CUDA_VISIBLE_DEVICES`: if masked to 0 or 1 GPU, returns 0 or 1 entries so
/// [`TePlacementRouter`] stays a zero-overhead no-op.
pub fn discover_visible_gpus() -> Vec<VisibleGpuInfo> {
    let cvd = std::env::var("CUDA_VISIBLE_DEVICES").ok();
    if parse_cuda_visible_devices_count(cvd.as_deref()) == Some(0) {
        return Vec::new();
    }
    #[cfg(feature = "cuda")]
    {
        let Ok(driver) = strassen::cuda_ffi::CudaDriver::load() else {
            return Vec::new();
        };
        let Ok(count) = driver.device_count() else {
            return Vec::new();
        };
        if count <= 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(count as usize);
        for ordinal in 0..count {
            let total_vram_bytes = driver
                .device_get(ordinal)
                .and_then(|dev| driver.device_total_mem(dev))
                .unwrap_or(0);
            out.push(VisibleGpuInfo {
                ordinal,
                total_vram_bytes,
            });
        }
        out
    }
    #[cfg(not(feature = "cuda"))]
    {
        Vec::new()
    }
}

/// Canonical identity of a TE/PE model for warm-peer affinity matching.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct TeModelKey {
    pub snapshot: Option<PathBuf>,
    pub component: Option<String>,
    pub weights_fingerprint: Option<String>,
    pub construction: String,
}

impl TeModelKey {
    /// Construct a [`TeModelKey`] from an [`LlmClientConfig`].
    pub fn from_config(config: &LlmClientConfig) -> Self {
        Self {
            snapshot: config.model_snapshot.clone(),
            component: config.model_component.clone(),
            weights_fingerprint: config.weights_fingerprint.clone(),
            construction: config.construction.clone(),
        }
    }

    /// Construct a lightweight symbolic key (useful in tests and diagnostics).
    pub fn named(name: impl Into<String>) -> Self {
        Self {
            snapshot: None,
            component: None,
            weights_fingerprint: None,
            construction: name.into(),
        }
    }

    /// Returns `true` when `self` and `other` refer to the same resident TE/PE weights.
    pub fn matches(&self, other: &Self) -> bool {
        if let (Some(a), Some(b)) = (
            self.weights_fingerprint
                .as_deref()
                .filter(|s| !s.is_empty()),
            other
                .weights_fingerprint
                .as_deref()
                .filter(|s| !s.is_empty()),
        ) {
            return a == b;
        }
        if let (Some(sa), Some(sb)) = (self.snapshot.as_ref(), other.snapshot.as_ref()) {
            return sa == sb && self.component == other.component;
        }
        !self.construction.is_empty()
            && self.construction != "default"
            && self.construction == other.construction
    }
}

/// Input parameters for [`TePlacementRouter::plan_placement`] and
/// [`TePlacementRouter::acquire_for_te_rpc`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TePlacementRequest {
    /// Primary DiT GPU ordinal (`0..N-1`).
    pub dit_gpu: i32,
    /// All GPUs currently reserved by this invoke (e.g. `[0]` for single-GPU or `[0, 1]` for a
    /// 2-GPU Ulysses gang). Peer selection strictly excludes every GPU in `active_dit_gpus`.
    pub active_dit_gpus: Vec<i32>,
    /// Full VRAM footprint required by the DiT on `dit_gpu` (verified peak / required headroom).
    pub dit_required_vram_bytes: u64,
    /// Warm DiT weight VRAM currently resident on `dit_gpu` (`0` if cold).
    pub dit_warm_vram_bytes: u64,
    /// Estimated VRAM footprint of the TE/PE stage.
    pub te_estimated_vram_bytes: u64,
    /// Identity of the TE/PE model for warm-peer matching.
    pub te_model: TeModelKey,
    /// `true` when the caller pinned an explicit external `cozy-llama` socket endpoint.
    pub explicit_endpoint: bool,
}

/// Why [`TePlacementRouter`] chose a particular GPU for a TE/PE stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TePlacementReason {
    /// Opted out via `COZY_TE_PLACEMENT=colocated`.
    DisabledByConfig,
    /// Caller explicitly pinned `--llm-socket` / `COZY_LLAMA_SOCKET`.
    ExplicitEndpointPinned,
    /// Single-GPU host or all visible GPUs belong to `active_dit_gpus` (e.g. full-node Ulysses).
    SingleGpuOrNoPeer,
    /// Co-locating TE + DiT fits comfortably on `dit_gpu` without eviction or post-TE unload, and
    /// no idle peer already holds this exact TE warm.
    FitsColocated,
    /// Routed to an idle peer GPU that ALREADY holds this exact TE model warm in VRAM.
    PeerWarmTeHit,
    /// Routed to an idle peer GPU (preferring clean GPUs and highest ordinal `N-1`) because
    /// co-locating on `dit_gpu` would evict a warm DiT or force a post-TE unload.
    PeerIdleOffload,
    /// All eligible peer GPUs are busy running DiTs, draining for a Ulysses gang, reclaimed, or
    /// too small -> strict work-conserving fallback to `dit_gpu`.
    AllPeersBusyFallback,
}

/// Placement decision returned by [`TePlacementRouter::plan_placement`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TePlacementDecision {
    pub dit_gpu: i32,
    pub te_gpu: i32,
    pub reason: TePlacementReason,
}

impl TePlacementDecision {
    /// Create a co-located decision on `dit_gpu`.
    pub const fn colocated(dit_gpu: i32, reason: TePlacementReason) -> Self {
        Self {
            dit_gpu,
            te_gpu: dit_gpu,
            reason,
        }
    }

    /// Returns `true` when the TE/PE stage was opportunistically placed onto a peer GPU.
    pub const fn is_offloaded(&self) -> bool {
        self.te_gpu != self.dit_gpu
    }
}

/// Cumulative observability counters for [`TePlacementRouter`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TePlacementStats {
    pub total_requests: u64,
    pub peer_warm_hits: u64,
    pub peer_idle_offloads: u64,
    pub colocated_single_gpu: u64,
    pub colocated_fits: u64,
    pub colocated_all_peers_busy: u64,
    pub colocated_disabled: u64,
    pub total_reclaims: u64,
    pub total_reclaimed_vram_bytes: u64,
}

/// Outcome returned by [`TePlacementRouter::reclaim_gpu`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ReclaimGpuReport {
    pub gpu_ordinal: i32,
    pub drained_in_flight_rpcs: bool,
    pub unloaded_te: bool,
    pub reclaimed_vram_bytes: u64,
}

/// Lookup closure returning a GPU's 1:1 `SharedLlmClientCache` without creating an `Arc` cycle
/// back to [`crate::node_daemon::NodeDaemonState`].
pub type LlmCacheLookup = Arc<dyn Fn(i32) -> SharedLlmClientCache + Send + Sync>;

/// Optional callback invoked by [`TePlacementRouter::reclaim_gpu`] to unload `cozy-llama` on a
/// GPU, returning reclaimed VRAM bytes.
pub type TeUnloadHook = Arc<dyn Fn(i32) -> u64 + Send + Sync>;

#[derive(Debug, Clone, Default)]
struct PeerGpuTracker {
    warm_te: Option<TeModelKey>,
    warm_te_vram_bytes: u64,
    in_flight_rpcs: u32,
    reclaimed_count: u32,
}

struct RouterState {
    mode: TePlacementMode,
    gpus: BTreeMap<i32, u64>,
    peers: BTreeMap<i32, PeerGpuTracker>,
    unload_hook: Option<TeUnloadHook>,
    stats: TePlacementStats,
}

/// Intra-node multi-GPU opportunistic TE/PE placement router.
///
/// Coordinates with [`GpuLaneScheduler`] and [`GpuMemoryAuthority`] inside the node-wide
/// `cozy-runtime` daemon to keep warm DiTs on `dit_gpu` while opportunistically placing heavy
/// TE/PE models onto idle peer GPUs — with strict work-conserving fallback to `dit_gpu` whenever
/// peers are busy and clean [`Self::reclaim_gpu`] handover when a DiT or Ulysses gang needs a peer.
pub struct TePlacementRouter {
    scheduler: Arc<GpuLaneScheduler>,
    vram_authority: Arc<GpuMemoryAuthority>,
    llm_lookup: Option<LlmCacheLookup>,
    state: Mutex<RouterState>,
    in_flight_cv: Condvar,
}

impl TePlacementRouter {
    /// Create a router using `mode` with no external `SharedLlmClientCache` lookup (ideal for
    /// standalone unit tests and mock hooks).
    pub fn new(
        scheduler: Arc<GpuLaneScheduler>,
        vram_authority: Arc<GpuMemoryAuthority>,
        mode: TePlacementMode,
    ) -> Arc<Self> {
        Self::build(scheduler, vram_authority, mode, None)
    }

    /// Create a router wired into [`crate::node_daemon::NodeDaemonState`]'s per-GPU
    /// `SharedLlmClientCache` map, initialized from `ENV_COZY_TE_PLACEMENT`.
    pub fn with_llm_lookup(
        scheduler: Arc<GpuLaneScheduler>,
        vram_authority: Arc<GpuMemoryAuthority>,
        mode: TePlacementMode,
        llm_lookup: LlmCacheLookup,
    ) -> Arc<Self> {
        Self::build(scheduler, vram_authority, mode, Some(llm_lookup))
    }

    fn build(
        scheduler: Arc<GpuLaneScheduler>,
        vram_authority: Arc<GpuMemoryAuthority>,
        mode: TePlacementMode,
        llm_lookup: Option<LlmCacheLookup>,
    ) -> Arc<Self> {
        let mut gpus = BTreeMap::new();
        for g in scheduler.managed_gpus() {
            let total = vram_authority
                .device(g)
                .map_or(0, |ctx| ctx.total_vram_bytes());
            gpus.insert(g, total);
        }
        for ctx in vram_authority.device_contexts() {
            gpus.entry(ctx.gpu_id())
                .and_modify(|v| {
                    if *v == 0 {
                        *v = ctx.total_vram_bytes();
                    }
                })
                .or_insert_with(|| ctx.total_vram_bytes());
        }
        Arc::new(Self {
            scheduler,
            vram_authority,
            llm_lookup,
            state: Mutex::new(RouterState {
                mode,
                gpus,
                peers: BTreeMap::new(),
                unload_hook: None,
                stats: TePlacementStats::default(),
            }),
            in_flight_cv: Condvar::new(),
        })
    }

    /// Current placement mode (`Opportunistic` vs `Colocated`).
    pub fn mode(&self) -> TePlacementMode {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).mode
    }

    /// Override placement mode at runtime (useful for tests).
    pub fn set_mode(&self, mode: TePlacementMode) {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).mode = mode;
    }

    /// Install a custom unload hook invoked by [`Self::reclaim_gpu`] (useful for deterministic
    /// tests verifying sidecar unload + VRAM yield).
    pub fn set_unload_hook(&self, hook: Option<TeUnloadHook>) {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .unload_hook = hook;
    }

    /// Register discovered visible GPUs and their total physical VRAM.
    pub fn register_gpus(&self, infos: &[VisibleGpuInfo]) {
        if infos.is_empty() {
            return;
        }
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        for info in infos {
            st.gpus
                .entry(info.ordinal)
                .and_modify(|total| {
                    if info.total_vram_bytes > 0 {
                        *total = info.total_vram_bytes;
                    }
                })
                .or_insert(info.total_vram_bytes);
        }
    }

    /// Register visible GPU ordinals whose total VRAM will be looked up from `GpuMemoryAuthority`.
    pub fn register_gpu_ordinals(&self, ordinals: &[i32]) {
        if ordinals.is_empty() {
            return;
        }
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        for &ord in ordinals {
            st.gpus.entry(ord).or_insert(0);
        }
    }

    /// Return all known visible GPU ordinals in ascending order.
    pub fn known_gpus(&self) -> Vec<i32> {
        let mut set: BTreeSet<i32> = self
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .gpus
            .keys()
            .copied()
            .collect();
        for g in self.scheduler.managed_gpus() {
            set.insert(g);
        }
        for ctx in self.vram_authority.device_contexts() {
            set.insert(ctx.gpu_id());
        }
        set.into_iter().collect()
    }

    /// Look up the 1:1 `SharedLlmClientCache` for `gpu_ordinal` (when wired to `NodeDaemonState`).
    pub fn llm_client_for_gpu(&self, gpu_ordinal: i32) -> Option<SharedLlmClientCache> {
        self.llm_lookup.as_ref().map(|f| f(gpu_ordinal))
    }

    /// Total physical VRAM recorded for `gpu_ordinal` (`0` if unknown).
    pub fn total_vram_bytes(&self, gpu_ordinal: i32) -> u64 {
        if let Some(ctx) = self.vram_authority.device(gpu_ordinal) {
            let total = ctx.total_vram_bytes();
            if total > 0 {
                return total;
            }
        }
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .gpus
            .get(&gpu_ordinal)
            .copied()
            .unwrap_or(0)
    }

    /// Returns `true` when `gpu_ordinal` is currently busy in `GpuLaneScheduler`, marked busy by
    /// [`Self::reclaim_gpu`], running an in-flight peer TE RPC, or holding an active model lease.
    pub fn is_gpu_busy(&self, gpu_ordinal: i32) -> bool {
        if self.scheduler.is_gpu_busy(gpu_ordinal) {
            return true;
        }
        let busy_in_router = self
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .peers
            .get(&gpu_ordinal)
            .is_some_and(|p| p.reclaimed_count > 0 || p.in_flight_rpcs > 0);
        if busy_in_router {
            return true;
        }
        self.vram_authority
            .device(gpu_ordinal)
            .is_some_and(|ctx| ctx.has_active_model_leases())
    }

    /// Returns `true` when `gpu_ordinal` currently holds an opportunistically offloaded peer TE
    /// (warm or in-flight).
    pub fn has_opportunistic_te_on(&self, gpu_ordinal: i32) -> bool {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .peers
            .get(&gpu_ordinal)
            .is_some_and(|p| p.warm_te.is_some() || p.in_flight_rpcs > 0)
    }

    /// Return the warm TE model recorded on `gpu_ordinal`, if any.
    pub fn warm_te_on_gpu(&self, gpu_ordinal: i32) -> Option<TeModelKey> {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .peers
            .get(&gpu_ordinal)
            .and_then(|p| p.warm_te.clone())
    }

    /// Record that `gpu_ordinal` now holds `model` warm in `cozy-llama` VRAM.
    pub fn record_warm_te(&self, gpu_ordinal: i32, model: TeModelKey, vram_bytes: u64) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let entry = st.peers.entry(gpu_ordinal).or_default();
        entry.warm_te = Some(model);
        entry.warm_te_vram_bytes = vram_bytes;
    }

    /// Cumulative placement and reclaim statistics.
    pub fn stats(&self) -> TePlacementStats {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .stats
            .clone()
    }

    fn usable_vram_bytes(&self, gpu_ordinal: i32, recorded_total: u64) -> u64 {
        if let Some(ctx) = self.vram_authority.device(gpu_ordinal) {
            let snap = ctx.snapshot();
            if snap.usable_capacity_bytes > 0 {
                return snap.usable_capacity_bytes;
            }
        }
        recorded_total.saturating_sub(DEFAULT_DRIVER_OVERHEAD_BYTES)
    }

    fn gpu_has_warm_te(
        &self,
        gpu_ordinal: i32,
        tracker_warm: Option<&TeModelKey>,
        target: &TeModelKey,
    ) -> bool {
        if tracker_warm.is_some_and(|k| k.matches(target)) {
            return true;
        }
        if let Some(ref lookup) = self.llm_lookup
            && let Some(ref snap) = target.snapshot
        {
            let cache = lookup(gpu_ordinal);
            let comp = target.component.as_deref().unwrap_or("");
            if cache.has_loaded_text_encoder(snap, comp, target.weights_fingerprint.as_deref()) {
                return true;
            }
        }
        false
    }

    /// Evaluate placement candidates for `req` without mutating state or acquiring leases.
    ///
    /// Returns either `Err(colocated_decision)` (single-GPU, disabled, fits colocated, or all
    /// peers busy) or `Ok(ranked_peers)` ordered from best peer to fallback peer.
    fn evaluate_candidates(
        &self,
        req: &TePlacementRequest,
    ) -> std::result::Result<Vec<(i32, TePlacementReason)>, TePlacementDecision> {
        let (mode, gpu_totals, peer_snapshots) = {
            let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let peers_copy: BTreeMap<i32, PeerGpuTracker> = st.peers.clone();
            (st.mode, st.gpus.clone(), peers_copy)
        };

        if mode == TePlacementMode::Colocated {
            return Err(TePlacementDecision::colocated(
                req.dit_gpu,
                TePlacementReason::DisabledByConfig,
            ));
        }
        if req.explicit_endpoint {
            return Err(TePlacementDecision::colocated(
                req.dit_gpu,
                TePlacementReason::ExplicitEndpointPinned,
            ));
        }

        // Collect all visible GPUs across router registration, lane scheduler, and VRAM authority.
        let mut all_gpus: BTreeSet<i32> = gpu_totals.keys().copied().collect();
        for g in self.scheduler.managed_gpus() {
            all_gpus.insert(g);
        }
        for ctx in self.vram_authority.device_contexts() {
            all_gpus.insert(ctx.gpu_id());
        }

        let peer_ordinals: Vec<i32> = all_gpus
            .into_iter()
            .filter(|&g| g != req.dit_gpu && !req.active_dit_gpus.contains(&g))
            .collect();
        if peer_ordinals.is_empty() {
            return Err(TePlacementDecision::colocated(
                req.dit_gpu,
                TePlacementReason::SingleGpuOrNoPeer,
            ));
        }

        let dit_total = gpu_totals.get(&req.dit_gpu).copied().unwrap_or(0);
        let dit_usable = self.usable_vram_bytes(req.dit_gpu, dit_total);
        let te_needed = req.te_estimated_vram_bytes;
        let dit_effective_need = req.dit_required_vram_bytes.max(req.dit_warm_vram_bytes);

        let colocated_would_thrash = if dit_usable > 0 && te_needed > 0 {
            let threshold = ((dit_usable as u128) * (COLOCATION_PRESSURE_NUM as u128)
                / (COLOCATION_PRESSURE_DEN as u128)) as u64;
            dit_effective_need.saturating_add(te_needed) > threshold
        } else {
            false
        };

        // If `dit_gpu` already has this exact TE warm AND co-locating doesn't thrash, keep local!
        let dit_warm_te = peer_snapshots
            .get(&req.dit_gpu)
            .and_then(|p| p.warm_te.as_ref());
        if !colocated_would_thrash && self.gpu_has_warm_te(req.dit_gpu, dit_warm_te, &req.te_model)
        {
            return Err(TePlacementDecision::colocated(
                req.dit_gpu,
                TePlacementReason::FitsColocated,
            ));
        }

        // Rank eligible idle peer GPUs:
        // 1. Peer ALREADY holds this exact TE warm in VRAM (`peer_has_warm_te == true`)
        // 2. Peer won't evict an idle warm DiT (`!would_evict_peer_dit`)
        // 3. Clean peer with no DiT models at all (`!peer_has_warm_dit`)
        // 4. Highest ordinal (`N-1` down to `0`) so GPU 0 stays clean for primary DiTs.
        let mut scored: Vec<((bool, bool, bool, i32), i32, TePlacementReason)> = Vec::new();
        for peer in peer_ordinals {
            if self.scheduler.is_gpu_busy(peer) {
                continue;
            }
            if self.scheduler.has_pending_gang_overlapping(&[peer]) {
                continue;
            }
            let tracker = peer_snapshots.get(&peer);
            if tracker.is_some_and(|t| t.reclaimed_count > 0 || t.in_flight_rpcs > 0) {
                continue;
            }
            let peer_ctx = self.vram_authority.device(peer);
            if peer_ctx
                .as_ref()
                .is_some_and(|ctx| ctx.has_active_model_leases())
            {
                continue;
            }

            let peer_total = gpu_totals.get(&peer).copied().unwrap_or(0);
            let peer_usable = self.usable_vram_bytes(peer, peer_total);

            // Heterogeneous capacity guard: never offload a heavy TE onto a smaller peer GPU whose
            // usable VRAM cannot comfortably fit the TE (`<= 0.85 * peer_usable`).
            if peer_usable > 0 && te_needed > 0 && dit_usable > 0 && peer_usable < dit_usable {
                let peer_limit = ((peer_usable as u128) * (HETEROGENEOUS_PEER_CEILING_NUM as u128)
                    / (HETEROGENEOUS_PEER_CEILING_DEN as u128))
                    as u64;
                if te_needed > peer_limit {
                    continue;
                }
            }

            let peer_has_warm_te = self.gpu_has_warm_te(
                peer,
                tracker.and_then(|t| t.warm_te.as_ref()),
                &req.te_model,
            );
            let (peer_has_warm_dit, would_evict_peer_dit) = match peer_ctx {
                Some(ref ctx) => {
                    let snap = ctx.snapshot();
                    let has_dit = snap.gpu_model_count > 0;
                    let evicts = has_dit
                        && !peer_has_warm_te
                        && te_needed > 0
                        && snap.accounted_free_vram_bytes < te_needed;
                    (has_dit, evicts)
                }
                None => (false, false),
            };

            let reason = if peer_has_warm_te {
                TePlacementReason::PeerWarmTeHit
            } else {
                TePlacementReason::PeerIdleOffload
            };
            let rank = (
                peer_has_warm_te,
                !would_evict_peer_dit,
                !peer_has_warm_dit,
                peer,
            );
            scored.push((rank, peer, reason));
        }

        if scored.is_empty() {
            let reason = if colocated_would_thrash {
                TePlacementReason::AllPeersBusyFallback
            } else {
                TePlacementReason::FitsColocated
            };
            return Err(TePlacementDecision::colocated(req.dit_gpu, reason));
        }

        // Sort descending by rank so the best peer is first.
        scored.sort_by(|a, b| b.0.cmp(&a.0));

        // Worthiness gate: if co-locating on `dit_gpu` would NOT thrash, only offload to a peer
        // that ALREADY holds this exact TE warm (avoiding unnecessary cross-GPU hops for small
        // models like Anima/SDXL or huge GPUs where DiT + TE coexist comfortably).
        if !colocated_would_thrash {
            scored.retain(|(_, _, reason)| *reason == TePlacementReason::PeerWarmTeHit);
            if scored.is_empty() {
                return Err(TePlacementDecision::colocated(
                    req.dit_gpu,
                    TePlacementReason::FitsColocated,
                ));
            }
        }

        Ok(scored
            .into_iter()
            .map(|(_, peer, reason)| (peer, reason))
            .collect())
    }

    /// Pure placement decision for `req` (inspects live scheduler, VRAM authority, and warm TE
    /// state without acquiring a lease).
    pub fn plan_placement(&self, req: &TePlacementRequest) -> TePlacementDecision {
        match self.evaluate_candidates(req) {
            Ok(candidates) => {
                let (te_gpu, reason) = candidates[0];
                TePlacementDecision {
                    dit_gpu: req.dit_gpu,
                    te_gpu,
                    reason,
                }
            }
            Err(colocated) => colocated,
        }
    }

    fn record_decision_stat(&self, decision: TePlacementDecision) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.stats.total_requests = st.stats.total_requests.saturating_add(1);
        match decision.reason {
            TePlacementReason::DisabledByConfig | TePlacementReason::ExplicitEndpointPinned => {
                st.stats.colocated_disabled = st.stats.colocated_disabled.saturating_add(1);
            }
            TePlacementReason::SingleGpuOrNoPeer => {
                st.stats.colocated_single_gpu = st.stats.colocated_single_gpu.saturating_add(1);
            }
            TePlacementReason::FitsColocated => {
                st.stats.colocated_fits = st.stats.colocated_fits.saturating_add(1);
            }
            TePlacementReason::PeerWarmTeHit => {
                st.stats.peer_warm_hits = st.stats.peer_warm_hits.saturating_add(1);
            }
            TePlacementReason::PeerIdleOffload => {
                st.stats.peer_idle_offloads = st.stats.peer_idle_offloads.saturating_add(1);
            }
            TePlacementReason::AllPeersBusyFallback => {
                st.stats.colocated_all_peers_busy =
                    st.stats.colocated_all_peers_busy.saturating_add(1);
            }
        }
    }

    /// Atomically plan and acquire a strictly non-blocking peer stage lease for a single TE/PE
    /// RPC.
    ///
    /// - Never blocks on `GpuLaneScheduler::condvar` (zero deadlock risk even when the caller
    ///   already holds a `LaneExecutionGuard` on `dit_gpu`).
    /// - If every ranked peer races with an arriving DiT or Ulysses gang before acquisition, falls
    ///   back immediately to co-located on `dit_gpu`.
    /// - Dropping the returned [`TeRpcGrant`] immediately releases the peer GPU stage lease and
    ///   notifies any [`Self::reclaim_gpu`] waiter.
    pub fn acquire_for_te_rpc(
        self: &Arc<Self>,
        req: &TePlacementRequest,
        request_id: &str,
    ) -> TeRpcGrant {
        let candidates = match self.evaluate_candidates(req) {
            Ok(list) => list,
            Err(colocated) => {
                self.record_decision_stat(colocated);
                return TeRpcGrant {
                    router: Arc::clone(self),
                    decision: colocated,
                    te_model: req.te_model.clone(),
                    te_vram_bytes: req.te_estimated_vram_bytes,
                    _stage_lease: None,
                    active_peer_rpc: false,
                };
            }
        };

        let stage_job_id = format!("te:{request_id}");
        for (peer_gpu, reason) in candidates {
            let Some(stage_lease) = self
                .scheduler
                .try_acquire_stage_nonblocking(peer_gpu, stage_job_id.clone())
            else {
                continue;
            };
            // Double-check under router lock that `reclaim_gpu(peer_gpu)` did not fire between
            // `evaluate_candidates` and `try_acquire_stage_nonblocking`.
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let entry = st.peers.entry(peer_gpu).or_default();
            if entry.reclaimed_count > 0 || entry.in_flight_rpcs > 0 {
                drop(st);
                drop(stage_lease);
                continue;
            }
            entry.in_flight_rpcs = entry.in_flight_rpcs.saturating_add(1);
            st.stats.total_requests = st.stats.total_requests.saturating_add(1);
            match reason {
                TePlacementReason::PeerWarmTeHit => {
                    st.stats.peer_warm_hits = st.stats.peer_warm_hits.saturating_add(1);
                }
                _ => {
                    st.stats.peer_idle_offloads = st.stats.peer_idle_offloads.saturating_add(1);
                }
            }
            drop(st);
            return TeRpcGrant {
                router: Arc::clone(self),
                decision: TePlacementDecision {
                    dit_gpu: req.dit_gpu,
                    te_gpu: peer_gpu,
                    reason,
                },
                te_model: req.te_model.clone(),
                te_vram_bytes: req.te_estimated_vram_bytes,
                _stage_lease: Some(stage_lease),
                active_peer_rpc: true,
            };
        }

        // Every peer raced with an arriving DiT/gang -> strict work-conserving fallback to dit_gpu.
        let fallback =
            TePlacementDecision::colocated(req.dit_gpu, TePlacementReason::AllPeersBusyFallback);
        self.record_decision_stat(fallback);
        TeRpcGrant {
            router: Arc::clone(self),
            decision: fallback,
            te_model: req.te_model.clone(),
            te_vram_bytes: req.te_estimated_vram_bytes,
            _stage_lease: None,
            active_peer_rpc: false,
        }
    }

    /// Reclaim `gpu_ordinal` when a DiT or Ulysses gang needs it:
    /// 1. Marks `gpu_ordinal` busy / unavailable for any new opportunistic peer TE placements,
    /// 2. Drains ONLY any in-flight peer TE RPC on `gpu_ordinal` (zero busy-wait),
    /// 3. Unloads `cozy-llama` on `gpu_ordinal` and zeroes its tracked VRAM in
    ///    [`GpuMemoryAuthority`], yielding 100% of VRAM cleanly.
    ///
    /// Call [`Self::release_gpu`] once the DiT/gang finishes (or prefer
    /// [`Self::reclaim_gpu_scoped`] for RAII release).
    pub fn reclaim_gpu(&self, gpu_ordinal: i32) -> ReclaimGpuReport {
        // 1. Mark GPU reclaimed so no new peer TE RPC can start on `gpu_ordinal`, and drain any
        //    currently in-flight peer TE RPC via condvar.
        let (drained_in_flight_rpcs, had_warm_te, tracked_warm_vram, unload_hook) = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let entry = st.peers.entry(gpu_ordinal).or_default();
            entry.reclaimed_count = entry.reclaimed_count.saturating_add(1);
            let mut drained = false;
            while st
                .peers
                .get(&gpu_ordinal)
                .is_some_and(|p| p.in_flight_rpcs > 0)
            {
                drained = true;
                st = self
                    .in_flight_cv
                    .wait(st)
                    .unwrap_or_else(|e| e.into_inner());
            }
            let entry = st.peers.entry(gpu_ordinal).or_default();
            let had_warm = entry.warm_te.take().is_some();
            let warm_vram = std::mem::take(&mut entry.warm_te_vram_bytes);
            let hook = st.unload_hook.clone();
            (drained, had_warm, warm_vram, hook)
        };

        // 2. Also wait for any live `SharedLlmClientCache` checkout on `gpu_ordinal` to return
        //    outside our router mutex (strict lock ordering!).
        let live_cache = self.llm_lookup.as_ref().map(|f| f(gpu_ordinal));
        if let Some(ref cache) = live_cache {
            cache.wait_until_idle();
        }

        // 3. Unload `cozy-llama` on `gpu_ordinal` and yield 100% of VRAM cleanly.
        let mut reclaimed_vram_bytes = 0u64;
        let mut unloaded_te = false;
        if let Some(hook) = unload_hook {
            let freed = hook(gpu_ordinal);
            reclaimed_vram_bytes = reclaimed_vram_bytes.saturating_add(freed);
            if freed > 0 || had_warm_te {
                unloaded_te = true;
            }
        } else if let Some(ref cache) = live_cache {
            let before_live = cache.live_vram_bytes();
            #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
            let freed = cache.reclaim_idle_if_above(gpu_ordinal, 0, true);
            #[cfg(not(all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
            let freed = {
                if let Some(mut client) = cache.take() {
                    let _ = client.unload_to_ram();
                    before_live.max(tracked_warm_vram)
                } else {
                    0
                }
            };
            reclaimed_vram_bytes = reclaimed_vram_bytes.saturating_add(freed);
            if freed > 0 || before_live > 0 || had_warm_te {
                unloaded_te = true;
            }
            if let Some(ctx) = self.vram_authority.device(gpu_ordinal) {
                if let Some(snap) = cache.last_memory_snapshot() {
                    ctx.update_llm_from_rpc_snapshot(&snap, false);
                } else {
                    ctx.update_llm_residency(LlmSidecarResidency {
                        vram_bytes: 0,
                        host_ram_bytes: cache.live_host_ram_bytes(),
                        active_allocations: 0,
                        loaded_constructions: 0,
                        in_flight: false,
                        source: LlmMemorySource::RpcSnapshot,
                    });
                }
            }
        } else if had_warm_te || tracked_warm_vram > 0 {
            unloaded_te = true;
            reclaimed_vram_bytes = tracked_warm_vram;
        }

        // Ensure `GpuMemoryAuthority` reflects 0 LLM VRAM on `gpu_ordinal` when we unloaded a
        // tracked peer TE without an external live snapshot.
        if unloaded_te
            && live_cache.is_none()
            && let Some(ctx) = self.vram_authority.device(gpu_ordinal)
        {
            let prev = ctx.llm_residency();
            if prev.vram_bytes > 0 {
                reclaimed_vram_bytes = reclaimed_vram_bytes.max(prev.vram_bytes);
                ctx.update_llm_residency(LlmSidecarResidency {
                    vram_bytes: 0,
                    host_ram_bytes: prev.host_ram_bytes,
                    active_allocations: 0,
                    loaded_constructions: 0,
                    in_flight: false,
                    source: prev.source,
                });
            }
        }

        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.stats.total_reclaims = st.stats.total_reclaims.saturating_add(1);
            st.stats.total_reclaimed_vram_bytes = st
                .stats
                .total_reclaimed_vram_bytes
                .saturating_add(reclaimed_vram_bytes);
        }

        if unloaded_te || drained_in_flight_rpcs {
            tracing::info!(
                gpu_ordinal,
                drained_in_flight_rpcs,
                unloaded_te,
                reclaimed_mib = reclaimed_vram_bytes >> 20,
                "TePlacementRouter: reclaimed peer GPU VRAM cleanly for arriving DiT/gang"
            );
        }

        ReclaimGpuReport {
            gpu_ordinal,
            drained_in_flight_rpcs,
            unloaded_te,
            reclaimed_vram_bytes,
        }
    }

    /// Release a previous [`Self::reclaim_gpu`] reservation once the DiT or Ulysses gang finishes,
    /// allowing `gpu_ordinal` to participate in opportunistic TE placement again when idle.
    pub fn release_gpu(&self, gpu_ordinal: i32) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = st.peers.get_mut(&gpu_ordinal) {
            entry.reclaimed_count = entry.reclaimed_count.saturating_sub(1);
        }
    }

    /// Reclaim `gpu_ordinal` and return an RAII [`ReclaimedGpuGuard`] that calls
    /// [`Self::release_gpu`] automatically on drop.
    pub fn reclaim_gpu_scoped(
        self: &Arc<Self>,
        gpu_ordinal: i32,
    ) -> (ReclaimGpuReport, ReclaimedGpuGuard) {
        let report = self.reclaim_gpu(gpu_ordinal);
        let guard = ReclaimedGpuGuard {
            router: Arc::clone(self),
            gpu_ordinal,
        };
        (report, guard)
    }

    fn finish_peer_rpc(&self, gpu_ordinal: i32) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = st.peers.get_mut(&gpu_ordinal) {
            entry.in_flight_rpcs = entry.in_flight_rpcs.saturating_sub(1);
        }
        drop(st);
        self.in_flight_cv.notify_all();
    }
}

/// RAII grant for one TE/PE RPC returned by [`TePlacementRouter::acquire_for_te_rpc`].
///
/// Drops the non-blocking peer GPU stage lease and notifies any waiting [`TePlacementRouter::reclaim_gpu`]
/// immediately upon return (never held across DiT denoising!).
pub struct TeRpcGrant {
    router: Arc<TePlacementRouter>,
    decision: TePlacementDecision,
    te_model: TeModelKey,
    te_vram_bytes: u64,
    // Declared AFTER `active_peer_rpc` / `router` metadata, and released in `Drop` right after
    // `finish_peer_rpc` notifies `in_flight_cv`.
    _stage_lease: Option<LaneExecutionGuard>,
    active_peer_rpc: bool,
}

impl TeRpcGrant {
    /// Placement decision backing this RPC grant.
    pub fn decision(&self) -> TePlacementDecision {
        self.decision
    }

    /// Record post-RPC warm TE state and authoritative RPC memory snapshot on `decision.te_gpu`.
    pub fn record_post_rpc_state(&self, live_vram_bytes: u64, snapshot: Option<LlmMemorySnapshot>) {
        if !self.decision.is_offloaded() {
            return;
        }
        let te_gpu = self.decision.te_gpu;
        let effective_vram = snapshot
            .as_ref()
            .and_then(LlmMemorySnapshot::authoritative_vram_bytes)
            .unwrap_or(live_vram_bytes)
            .max(self.te_vram_bytes);
        self.router
            .record_warm_te(te_gpu, self.te_model.clone(), effective_vram);
        if let Some(ctx) = self.router.vram_authority.device(te_gpu) {
            if let Some(ref snap) = snapshot {
                ctx.update_llm_from_rpc_snapshot(snap, false);
            } else if effective_vram > 0 {
                ctx.update_llm_residency(LlmSidecarResidency {
                    vram_bytes: effective_vram,
                    host_ram_bytes: 0,
                    active_allocations: 1,
                    loaded_constructions: 1,
                    in_flight: false,
                    source: LlmMemorySource::LoadFacts,
                });
            }
        }
    }
}

impl Drop for TeRpcGrant {
    fn drop(&mut self) {
        if self.active_peer_rpc {
            self.router.finish_peer_rpc(self.decision.te_gpu);
        }
        // `_stage_lease` drops immediately after this method finishes, releasing `te_gpu` in
        // `GpuLaneScheduler` and waking any waiting DiT / Ulysses gang!
    }
}

/// RAII guard returned by [`TePlacementRouter::reclaim_gpu_scoped`] that marks `gpu_ordinal`
/// available for opportunistic TE placement again on drop.
pub struct ReclaimedGpuGuard {
    router: Arc<TePlacementRouter>,
    gpu_ordinal: i32,
}

impl ReclaimedGpuGuard {
    pub fn gpu_ordinal(&self) -> i32 {
        self.gpu_ordinal
    }
}

impl Drop for ReclaimedGpuGuard {
    fn drop(&mut self) {
        self.router.release_gpu(self.gpu_ordinal);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vram_authority::{ModelResidencyTier, ModelVramRecord};
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::time::Duration;

    const GIB: u64 = 1024 * 1024 * 1024;

    fn make_router(
        gpu_capacities_gib: &[(i32, u64)],
        mode: TePlacementMode,
    ) -> (
        Arc<GpuLaneScheduler>,
        Arc<GpuMemoryAuthority>,
        Arc<TePlacementRouter>,
    ) {
        let gpu_ids: Vec<i32> = gpu_capacities_gib.iter().map(|(g, _)| *g).collect();
        let scheduler = Arc::new(GpuLaneScheduler::new(&gpu_ids));
        let authority = Arc::new(GpuMemoryAuthority::with_host_ram_budget_bytes(64 * GIB));
        for &(gpu, cap_gib) in gpu_capacities_gib {
            authority.get_or_create_device(gpu, cap_gib * GIB);
        }
        let router = TePlacementRouter::new(Arc::clone(&scheduler), Arc::clone(&authority), mode);
        (scheduler, authority, router)
    }

    fn seed_warm_dit(authority: &GpuMemoryAuthority, gpu: i32, name: &str, vram_gib: u64) {
        let ctx = authority.device(gpu).expect("gpu context registered");
        ctx.upsert_model(ModelVramRecord {
            name: name.into(),
            residency: ModelResidencyTier::Gpu,
            weight_vram_bytes: vram_gib * GIB,
            verified_peak_vram_bytes: (vram_gib + 2) * GIB,
            host_ram_bytes: vram_gib * GIB,
            last_used_seq: 1,
            active_leases: 0,
        });
    }

    fn heavy_te_req(dit_gpu: i32, te_name: &str, te_gib: u64, dit_gib: u64) -> TePlacementRequest {
        TePlacementRequest {
            dit_gpu,
            active_dit_gpus: vec![dit_gpu],
            dit_required_vram_bytes: dit_gib * GIB,
            dit_warm_vram_bytes: dit_gib * GIB,
            te_estimated_vram_bytes: te_gib * GIB,
            te_model: TeModelKey::named(te_name),
            explicit_endpoint: false,
        }
    }

    #[test]
    fn single_gpu_host_always_colocates_on_dit_gpu() {
        let (_sched, auth, router) = make_router(&[(0, 24)], TePlacementMode::Opportunistic);
        seed_warm_dit(&auth, 0, "minimax-h3-image", 18);

        let req = heavy_te_req(0, "qwen3-vl-8b", 16, 18);
        let decision = router.plan_placement(&req);
        assert_eq!(decision.dit_gpu, 0);
        assert_eq!(decision.te_gpu, 0);
        assert!(!decision.is_offloaded());
        assert_eq!(decision.reason, TePlacementReason::SingleGpuOrNoPeer);

        let grant = router.acquire_for_te_rpc(&req, "req-single");
        assert_eq!(grant.decision(), decision);
        assert_eq!(router.stats().colocated_single_gpu, 1);
    }

    #[test]
    fn two_gpu_host_picks_idle_gpu1_and_prefers_warm_te_and_highest_ordinal() {
        // 2x RTX 4090 (24 GB) with warm 18 GiB DiT on GPU 0 and idle GPU 1 -> picks GPU 1!
        let (_sched, auth, router) =
            make_router(&[(0, 24), (1, 24)], TePlacementMode::Opportunistic);
        seed_warm_dit(&auth, 0, "ideogram-4-6-dit", 18);

        let req = heavy_te_req(0, "qwen3-vl-8b", 16, 18);
        let d1 = router.plan_placement(&req);
        assert_eq!(d1.te_gpu, 1);
        assert!(d1.is_offloaded());
        assert_eq!(d1.reason, TePlacementReason::PeerIdleOffload);

        // Execute RPC on GPU 1 and record warm TE state.
        {
            let grant = router.acquire_for_te_rpc(&req, "req-1");
            assert_eq!(grant.decision().te_gpu, 1);
            assert!(
                router.is_gpu_busy(1),
                "peer GPU 1 must be busy during TE RPC"
            );
            grant.record_post_rpc_state(16 * GIB, None);
        }
        assert!(
            !router.is_gpu_busy(1),
            "peer GPU 1 must be immediately idle once TE RPC finishes (never held across DiT!)"
        );

        // Next request with the same TE hits warm TE on GPU 1!
        let d2 = router.plan_placement(&req);
        assert_eq!(d2.te_gpu, 1);
        assert_eq!(d2.reason, TePlacementReason::PeerWarmTeHit);

        // 4x RTX 5090 (32 GB): cold tie-break picks highest ordinal (GPU 3), while warm-TE match
        // on GPU 1 beats cold GPU 3!
        let (_sched4, auth4, router4) = make_router(
            &[(0, 32), (1, 32), (2, 32), (3, 32)],
            TePlacementMode::Opportunistic,
        );
        seed_warm_dit(&auth4, 0, "flux2-dev-dit", 24);
        let mistral_req = heavy_te_req(0, "mistral-24b", 24, 24);
        let cold_pick = router4.plan_placement(&mistral_req);
        assert_eq!(
            cold_pick.te_gpu, 3,
            "highest-ordinal tie-breaker must pick GPU N-1 (3) so GPU 0 stays clean for DiTs"
        );
        assert_eq!(cold_pick.reason, TePlacementReason::PeerIdleOffload);

        // Warm Mistral-24B on GPU 1 -> warm-TE preference beats cold GPU 3!
        router4.record_warm_te(1, TeModelKey::named("mistral-24b"), 24 * GIB);
        let warm_pick = router4.plan_placement(&mistral_req);
        assert_eq!(
            warm_pick.te_gpu, 1,
            "peer already holding the exact TE warm must beat cold higher-ordinal peer"
        );
        assert_eq!(warm_pick.reason, TePlacementReason::PeerWarmTeHit);
    }

    #[test]
    fn all_peer_gpus_busy_running_dits_falls_back_work_conservingly_to_dit_gpu() {
        let (sched, auth, router) =
            make_router(&[(0, 32), (1, 32)], TePlacementMode::Opportunistic);
        seed_warm_dit(&auth, 0, "flux2-dev", 24);
        seed_warm_dit(&auth, 1, "minimax-h3-image", 20);

        // Both GPU 0 and GPU 1 are actively running DiTs in parallel!
        let _dit0 = sched.acquire(&[0], "dit-job-0");
        let _dit1 = sched.acquire(&[1], "dit-job-1");

        let req = heavy_te_req(0, "mistral-24b", 24, 24);
        let decision = router.plan_placement(&req);
        assert_eq!(decision.te_gpu, 0);
        assert!(!decision.is_offloaded());
        assert_eq!(decision.reason, TePlacementReason::AllPeersBusyFallback);

        // Non-blocking acquire must NEVER wait on busy GPU 1 — returns immediately on GPU 0!
        let grant = router.acquire_for_te_rpc(&req, "req-busy-fallback");
        assert_eq!(grant.decision().te_gpu, 0);
        assert_eq!(
            grant.decision().reason,
            TePlacementReason::AllPeersBusyFallback
        );
        assert_eq!(router.stats().colocated_all_peers_busy, 1);

        // Once GPU 1's DiT completes, GPU 1 immediately becomes eligible again!
        drop(_dit1);
        let after_free = router.plan_placement(&req);
        assert_eq!(after_free.te_gpu, 1);
        assert_eq!(after_free.reason, TePlacementReason::PeerIdleOffload);
    }

    #[test]
    fn pending_ulysses_gang_prevents_new_peer_te_placement_and_reclaim_gpu_drains_and_yields() {
        let (sched, auth, router) =
            make_router(&[(0, 32), (1, 32)], TePlacementMode::Opportunistic);
        seed_warm_dit(&auth, 0, "minimax-h3-image", 20);

        let unload_calls = Arc::new(AtomicU64::new(0));
        let unload_calls_hook = Arc::clone(&unload_calls);
        let auth_hook = Arc::clone(&auth);
        router.set_unload_hook(Some(Arc::new(move |gpu_ord| {
            unload_calls_hook.fetch_add(1, Ordering::AcqRel);
            let freed = auth_hook
                .device(gpu_ord)
                .map_or(0, |ctx| ctx.llm_residency().vram_bytes);
            if let Some(ctx) = auth_hook.device(gpu_ord) {
                ctx.update_llm_residency(LlmSidecarResidency::default());
            }
            freed
        })));

        // Start an in-flight TE RPC on peer GPU 1 from GPU 0's DiT run.
        let req = heavy_te_req(0, "qwen3-vl-32b", 20, 20);
        let grant = router.acquire_for_te_rpc(&req, "req-inflight-te");
        assert_eq!(grant.decision().te_gpu, 1);
        grant.record_post_rpc_state(20 * GIB, None);
        assert_eq!(auth.device(1).unwrap().llm_residency().vram_bytes, 20 * GIB);

        // Spawn a Ulysses gang / DiT thread calling `reclaim_gpu(1)` while the TE RPC is in flight.
        let router_reclaim = Arc::clone(&router);
        let reclaim_started = Arc::new(AtomicBool::new(false));
        let reclaim_finished = Arc::new(AtomicBool::new(false));
        let started_flag = Arc::clone(&reclaim_started);
        let finished_flag = Arc::clone(&reclaim_finished);

        let reclaim_thread = std::thread::spawn(move || {
            started_flag.store(true, Ordering::Release);
            let report = router_reclaim.reclaim_gpu(1);
            finished_flag.store(true, Ordering::Release);
            report
        });

        while !reclaim_started.load(Ordering::Acquire) {
            std::thread::sleep(Duration::from_millis(1));
        }
        std::thread::sleep(Duration::from_millis(15));
        assert!(
            !reclaim_finished.load(Ordering::Acquire),
            "reclaim_gpu(1) must wait ONLY for the in-flight TE RPC to drain before unloading"
        );

        // Finish the TE RPC -> `reclaim_gpu(1)` unblocks immediately, unloads TE, and yields 100% VRAM!
        drop(grant);
        let report = reclaim_thread.join().expect("reclaim thread completed");
        assert_eq!(report.gpu_ordinal, 1);
        assert!(report.drained_in_flight_rpcs);
        assert!(report.unloaded_te);
        assert_eq!(report.reclaimed_vram_bytes, 20 * GIB);
        assert_eq!(unload_calls.load(Ordering::Acquire), 1);
        assert_eq!(
            auth.device(1).unwrap().llm_residency().vram_bytes,
            0,
            "reclaim_gpu(1) must yield 100% of cozy-llama VRAM cleanly"
        );
        assert!(
            router.is_gpu_busy(1),
            "reclaim_gpu(1) must mark GPU 1 busy so new TE placements cannot land on it"
        );
        assert!(router.warm_te_on_gpu(1).is_none());

        // While GPU 1 is reclaimed for DiT / Ulysses gang, GPU 0 falls back to colocated!
        let during_reclaim = router.plan_placement(&req);
        assert_eq!(during_reclaim.te_gpu, 0);
        assert_eq!(
            during_reclaim.reason,
            TePlacementReason::AllPeersBusyFallback
        );

        // Release GPU 1 -> eligible again, and a 2-GPU Ulysses gang on [0, 1] excludes both GPUs.
        router.release_gpu(1);
        assert!(!router.is_gpu_busy(1));
        let after_release = router.plan_placement(&req);
        assert_eq!(after_release.te_gpu, 1);

        let mut gang_req = req.clone();
        gang_req.active_dit_gpus = vec![0, 1];
        let gang_decision = router.plan_placement(&gang_req);
        assert_eq!(gang_decision.te_gpu, 0);
        assert_eq!(gang_decision.reason, TePlacementReason::SingleGpuOrNoPeer);
        let _ = sched;
    }

    #[test]
    fn env_colocated_override_disables_opportunistic_peer_placement() {
        assert_eq!(
            TePlacementMode::from_env_str(None),
            TePlacementMode::Opportunistic
        );
        assert_eq!(
            TePlacementMode::from_env_str(Some("opportunistic")),
            TePlacementMode::Opportunistic
        );
        assert_eq!(
            TePlacementMode::from_env_str(Some("colocated")),
            TePlacementMode::Colocated
        );
        assert_eq!(
            TePlacementMode::from_env_str(Some("COLOCATED")),
            TePlacementMode::Colocated
        );
        assert_eq!(
            TePlacementMode::from_env_str(Some("0")),
            TePlacementMode::Colocated
        );

        let (_sched, auth, router) = make_router(
            &[(0, 24), (1, 24)],
            TePlacementMode::from_env_str(Some("colocated")),
        );
        seed_warm_dit(&auth, 0, "ideogram-4-6-dit", 18);

        let req = heavy_te_req(0, "qwen3-vl-8b", 16, 18);
        let decision = router.plan_placement(&req);
        assert_eq!(decision.te_gpu, 0);
        assert!(!decision.is_offloaded());
        assert_eq!(decision.reason, TePlacementReason::DisabledByConfig);

        let grant = router.acquire_for_te_rpc(&req, "req-colocated-override");
        assert_eq!(grant.decision(), decision);
        assert_eq!(router.stats().colocated_disabled, 1);
    }

    #[test]
    fn small_model_stays_colocated_and_heterogeneous_small_peer_is_rejected() {
        // 1. Small model (Anima: 5 GiB DiT + 2 GiB Qwen3-0.6B) on 2x 24 GB fits easily (< 90%):
        //    stays colocated on GPU 0 (zero cross-GPU hop, zero wasted peer GPU).
        let (_sched, auth, router) =
            make_router(&[(0, 24), (1, 24)], TePlacementMode::Opportunistic);
        seed_warm_dit(&auth, 0, "anima-1-0", 5);
        let anima_req = heavy_te_req(0, "qwen3-0.6b", 2, 5);
        let anima_decision = router.plan_placement(&anima_req);
        assert_eq!(anima_decision.te_gpu, 0);
        assert_eq!(anima_decision.reason, TePlacementReason::FitsColocated);

        // 2. Heterogeneous host (GPU 0 = 80 GB H100, GPU 1 = 24 GB 4090):
        //    33 GiB Qwen3-VL-32B TE must NEVER be offloaded onto the 24 GB peer!
        let (_sched_het, auth_het, router_het) =
            make_router(&[(0, 80), (1, 24)], TePlacementMode::Opportunistic);
        seed_warm_dit(&auth_het, 0, "minimax-h3-dit", 50);
        let big_te_req = heavy_te_req(0, "qwen3-vl-32b", 33, 50);
        let het_decision = router_het.plan_placement(&big_te_req);
        assert_eq!(het_decision.te_gpu, 0);
        assert_eq!(het_decision.reason, TePlacementReason::AllPeersBusyFallback);
    }

    #[test]
    fn cuda_visible_devices_count_parser_handles_masks_and_negative_terminators() {
        assert_eq!(parse_cuda_visible_devices_count(None), None);
        assert_eq!(parse_cuda_visible_devices_count(Some("")), Some(0));
        assert_eq!(parse_cuda_visible_devices_count(Some("none")), Some(0));
        assert_eq!(parse_cuda_visible_devices_count(Some("-1")), Some(0));
        assert_eq!(parse_cuda_visible_devices_count(Some("1")), Some(1));
        assert_eq!(parse_cuda_visible_devices_count(Some("0,1")), Some(2));
        assert_eq!(parse_cuda_visible_devices_count(Some("2,3,-1,4")), Some(2));
    }

    #[test]
    fn shared_llm_cache_with_checked_out_routed_targets_idle_peer_and_falls_back_when_busy() {
        use crate::llm_client::{LlmClientConfig, TeInvokeRouteContext};
        use crate::node_daemon::NodeDaemonState;

        let authority = Arc::new(GpuMemoryAuthority::with_host_ram_budget_bytes(64 * GIB));
        authority.get_or_create_device(0, 24 * GIB);
        authority.get_or_create_device(1, 24 * GIB);
        seed_warm_dit(&authority, 0, "ideogram-4-6-dit", 18);

        let node = NodeDaemonState::with_authority(Arc::clone(&authority), &[0, 1]);
        let router = node.te_placement_router();
        router.set_mode(TePlacementMode::Opportunistic);

        let gpu0_cache = node.llm_client_for_gpu(0);
        gpu0_cache.set_te_invoke_route(Some(TeInvokeRouteContext {
            dit_gpu: 0,
            active_dit_gpus: vec![0],
            dit_required_vram_bytes: 18 * GIB,
            dit_warm_vram_bytes: 18 * GIB,
            request_id: "req-routed-1".into(),
            router: Arc::clone(&router),
        }));

        let cfg = LlmClientConfig {
            devices: "cuda:0".into(),
            construction: "qwen3-vl-8b".into(),
            estimated_weight_bytes: Some(14 * GIB),
            ..LlmClientConfig::default()
        };

        // 1. GPU 1 is idle -> `with_checked_out_routed` routes RPC to `cuda:1` and holds GPU 1's
        //    stage lease ONLY while the closure executes.
        let routed_dev = gpu0_cache.with_checked_out_routed(&cfg, |_slot, active_cfg| {
            assert!(
                router.is_gpu_busy(1),
                "peer GPU 1 must hold a stage lease during the TE RPC"
            );
            active_cfg.devices.clone()
        });
        assert_eq!(routed_dev, "cuda:1");
        assert!(
            !router.is_gpu_busy(1),
            "peer GPU 1 stage lease must drop immediately after the TE RPC returns"
        );

        // 2. When GPU 1 is busy running a DiT -> strictly falls back to `cuda:0` with zero wait!
        let _dit1 = node.scheduler().acquire(&[1], "dit-on-gpu1");
        let fallback_dev = gpu0_cache
            .with_checked_out_routed(&cfg, |_slot, active_cfg| active_cfg.devices.clone());
        assert_eq!(fallback_dev, "cuda:0");
        drop(_dit1);

        // 3. Clearing post-TE context disarms routing cleanly.
        gpu0_cache.clear_post_te_headroom_context();
        let after_clear_dev = gpu0_cache
            .with_checked_out_routed(&cfg, |_slot, active_cfg| active_cfg.devices.clone());
        assert_eq!(after_clear_dev, "cuda:0");
    }

    #[test]
    fn raw_bin_hidden_states_ipc_format_avoids_safetensors_roundtrip() {
        use crate::llm_client::{
            LlmHiddenStateQuery, parse_hidden_states_bin, parse_hidden_states_bin_f32,
        };
        use serde_json::json;

        let query = LlmHiddenStateQuery::minimax_h3_image_qwen3_vl("sunset", vec![], Some(4));
        let payload = query.to_prepare_payload();
        assert_eq!(
            payload["format"],
            json!("bin"),
            "live cozy-llama IPC must request zero-serialization raw `.bin` tensors, never `.safetensors`"
        );

        // BF16 raw `.bin` round-trip ([2, 4] = 8 BF16 elements = 16 bytes)
        let bf16_raw: Vec<u8> = (0u16..8u16)
            .flat_map(|i| (0x3f80u16 + i).to_le_bytes())
            .collect();
        let canon_bf16 = json!({
            "mode": "encode_hidden_states",
            "shape": [2, 4],
            "dtype": "bf16",
            "captured_layers": ["l_out-49"],
            "token_tags": [1, 0],
            "attention_mask": [1, 1],
            "image_pad_mask": [false, true],
            "artifact": { "filename": "tensor-hidden_states.bin", "format": "bin" }
        });
        let parsed = parse_hidden_states_bin(bf16_raw.clone(), &canon_bf16, Some(4))
            .expect("parse BF16 raw bin");
        assert_eq!(parsed.seq_len, 2);
        assert_eq!(parsed.hidden_dim, 4);
        assert_eq!(parsed.hidden_states_bf16, bf16_raw);
        assert_eq!(parsed.token_tags, vec![1, 0]);
        assert_eq!(parsed.attention_mask, Some(vec![1, 1]));
        assert_eq!(parsed.image_pad_mask, Some(vec![false, true]));
        assert_eq!(parsed.captured_layers, vec!["l_out-49".to_owned()]);

        // F32 raw `.bin` round-trip ([2, 3] = 6 f32 elements = 24 bytes)
        let f32_vals = [1.0f32, -2.5, 0.25, 3.5, 0.0, -0.75];
        let f32_raw: Vec<u8> = f32_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let canon_f32 = json!({
            "mode": "encode_hidden_states",
            "shape": [2, 3],
            "dtype": "f32",
            "captured_layers": ["l_out-4", "l_out-6"],
            "artifact": { "filename": "tensor-hidden_states.bin", "format": "bin" }
        });
        let parsed_f32 =
            parse_hidden_states_bin_f32(&f32_raw, &canon_f32, Some(3)).expect("parse F32 raw bin");
        assert_eq!(parsed_f32.seq_len, 2);
        assert_eq!(parsed_f32.hidden_dim, 3);
        assert_eq!(parsed_f32.data_f32, f32_vals);
        assert_eq!(parsed_f32.captured_layers, vec!["l_out-4", "l_out-6"]);
    }

    #[test]
    fn resolve_child_cuda_visible_device_maps_logical_ordinals_uuids_and_bounds() {
        use crate::llm_client::resolve_child_cuda_visible_device;

        // Unset CUDA_VISIBLE_DEVICES -> direct physical ordinal string.
        assert_eq!(
            resolve_child_cuda_visible_device(None, 0).as_deref(),
            Some("0")
        );
        assert_eq!(
            resolve_child_cuda_visible_device(None, 1).as_deref(),
            Some("1")
        );

        // Zero-based mask `"0,1"`.
        assert_eq!(
            resolve_child_cuda_visible_device(Some("0,1"), 0).as_deref(),
            Some("0")
        );
        assert_eq!(
            resolve_child_cuda_visible_device(Some("0,1"), 1).as_deref(),
            Some("1")
        );
        assert_eq!(resolve_child_cuda_visible_device(Some("0,1"), 2), None);

        // Non-zero-based mask `"1,2"` (prevents P0 remapping logical 1 onto physical GPU 1!).
        assert_eq!(
            resolve_child_cuda_visible_device(Some("1,2"), 0).as_deref(),
            Some("1")
        );
        assert_eq!(
            resolve_child_cuda_visible_device(Some("1,2"), 1).as_deref(),
            Some("2")
        );
        assert_eq!(resolve_child_cuda_visible_device(Some("1,2"), 2), None);

        // MIG / GPU UUIDs.
        assert_eq!(
            resolve_child_cuda_visible_device(Some("GPU-aaa, GPU-bbb"), 0).as_deref(),
            Some("GPU-aaa")
        );
        assert_eq!(
            resolve_child_cuda_visible_device(Some("GPU-aaa, GPU-bbb"), 1).as_deref(),
            Some("GPU-bbb")
        );
        assert_eq!(
            resolve_child_cuda_visible_device(Some("GPU-aaa, GPU-bbb"), 2),
            None
        );

        // CUDA negative-ordinal terminator and disabled values.
        assert_eq!(
            resolve_child_cuda_visible_device(Some("2,3,-1,4"), 1).as_deref(),
            Some("3")
        );
        assert_eq!(resolve_child_cuda_visible_device(Some("2,3,-1,4"), 2), None);
        assert_eq!(resolve_child_cuda_visible_device(Some(""), 0), None);
        assert_eq!(resolve_child_cuda_visible_device(Some("none"), 0), None);
        assert_eq!(
            resolve_child_cuda_visible_device(Some("NoDevFiles"), 0),
            None
        );
    }

    #[test]
    fn filter_discovered_gpus_preserves_vram_totals_for_explicit_daemon_gpu_ids() {
        use crate::node_daemon::filter_discovered_gpus;

        let all = vec![
            VisibleGpuInfo {
                ordinal: 0,
                total_vram_bytes: 32 * GIB,
            },
            VisibleGpuInfo {
                ordinal: 1,
                total_vram_bytes: 24 * GIB,
            },
            VisibleGpuInfo {
                ordinal: 2,
                total_vram_bytes: 80 * GIB,
            },
        ];

        let filtered = filter_discovered_gpus(all.clone(), Some(&[0, 1]));
        assert_eq!(filtered.len(), 2);
        assert_eq!(filtered[0].ordinal, 0);
        assert_eq!(filtered[0].total_vram_bytes, 32 * GIB);
        assert_eq!(filtered[1].ordinal, 1);
        assert_eq!(filtered[1].total_vram_bytes, 24 * GIB);

        // `None` or empty slice keeps all discovered GPUs.
        assert_eq!(filter_discovered_gpus(all.clone(), None).len(), 3);
        assert_eq!(filter_discovered_gpus(all, Some(&[])).len(), 3);
    }

    #[test]
    fn daemon_peer_llm_cache_always_has_default_pre_llm_vram_host_for_idle_dit_demotion() {
        use crate::node_daemon::{DemotableLaneModel, NodeDaemonState};
        use crate::vram_authority::{EphemeralPoolKind, TrackedEphemeralPool};

        struct StubPeerDit {
            on_gpu: AtomicBool,
        }
        impl DemotableLaneModel for StubPeerDit {
            fn construction_name(&self) -> &str {
                "idle-peer-dit"
            }
            fn gpu_ids(&self) -> Vec<i32> {
                vec![1]
            }
            fn is_alive(&self) -> bool {
                true
            }
            fn is_gpu_resident(&self) -> bool {
                self.on_gpu.load(Ordering::Acquire)
            }
            fn demote_to_host_ram(&self) -> u64 {
                if self.on_gpu.swap(false, Ordering::AcqRel) {
                    18 * GIB
                } else {
                    0
                }
            }
        }

        let authority = Arc::new(GpuMemoryAuthority::with_host_ram_budget_bytes(64 * GIB));
        let gpu1 = authority.get_or_create_device(1, 24 * GIB);
        seed_warm_dit(&authority, 1, "idle-peer-dit", 18);
        let pool = Arc::new(TrackedEphemeralPool::new(
            "gpu1:scratch",
            EphemeralPoolKind::VmmScratchPool,
            1,
            2 * GIB,
        ));
        gpu1.register_ephemeral_pool(pool.clone());

        let node = NodeDaemonState::with_authority(Arc::clone(&authority), &[0, 1]);
        let lane1 = node.allocate_lane_id();
        let peer_dit = Arc::new(StubPeerDit {
            on_gpu: AtomicBool::new(true),
        });
        node.register_demotable_model(lane1, peer_dit.clone());

        let peer_cache = node.llm_client_for_gpu(1);
        // Even after clearing per-invoke context, the persistent daemon default host stays armed.
        peer_cache.clear_post_te_headroom_context();
        let host = peer_cache
            .effective_pre_llm_vram_host()
            .expect("peer GPU SharedLlmClientCache must carry DaemonDefaultPreLlmVramHost");
        assert_eq!(host.trim_ephemeral_pools(1), 2 * GIB);
        assert_eq!(host.demote_idle_siblings_until(1, &|| false), 1);
        assert!(!peer_dit.is_gpu_resident());
        assert_eq!(
            gpu1.model("idle-peer-dit").unwrap().residency,
            ModelResidencyTier::HostRam
        );
    }

    #[test]
    fn with_checked_out_routed_records_peer_te_even_on_panic_unwind() {
        use crate::llm_client::{LlmClientConfig, LlmMemorySnapshot, TeInvokeRouteContext};
        use crate::node_daemon::NodeDaemonState;

        let authority = Arc::new(GpuMemoryAuthority::with_host_ram_budget_bytes(64 * GIB));
        authority.get_or_create_device(0, 24 * GIB);
        authority.get_or_create_device(1, 24 * GIB);
        seed_warm_dit(&authority, 0, "ideogram-4-6-dit", 18);

        let node = NodeDaemonState::with_authority(Arc::clone(&authority), &[0, 1]);
        let router = node.te_placement_router();
        router.set_mode(TePlacementMode::Opportunistic);

        let gpu0_cache = node.llm_client_for_gpu(0);
        let gpu1_cache = node.llm_client_for_gpu(1);
        gpu0_cache.set_te_invoke_route(Some(TeInvokeRouteContext {
            dit_gpu: 0,
            active_dit_gpus: vec![0],
            dit_required_vram_bytes: 18 * GIB,
            dit_warm_vram_bytes: 18 * GIB,
            request_id: "req-panic-safe".into(),
            router: Arc::clone(&router),
        }));

        let cfg = LlmClientConfig {
            devices: "cuda:0".into(),
            construction: "qwen3-vl-8b".into(),
            estimated_weight_bytes: Some(14 * GIB),
            ..LlmClientConfig::default()
        };

        let gpu1_for_panic = gpu1_cache.clone();
        let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            gpu0_cache.with_checked_out_routed(&cfg, |_slot, active_cfg| {
                assert_eq!(active_cfg.devices, "cuda:1");
                // Simulate `cozy-llama` having loaded VRAM on GPU 1 before an unwind occurs.
                gpu1_for_panic.record_memory_snapshot(Some(LlmMemorySnapshot {
                    vram_live_bytes: Some(14 * GIB),
                    resident_weight_bytes: 14 * GIB,
                    loaded_constructions: 1,
                    device: Some(1),
                    ..LlmMemorySnapshot::default()
                }));
                panic!("simulated mid-RPC panic after TE load");
            });
        }));
        assert!(panic_res.is_err(), "closure should have panicked");
        assert!(
            !router.is_gpu_busy(1),
            "peer GPU 1 stage lease must release cleanly on panic unwind"
        );
        assert!(
            router.has_opportunistic_te_on(1),
            "panic-safe RAII recorder must still track warm TE on peer GPU 1 so reclaim_gpu(1) cleans it up"
        );
    }
}
