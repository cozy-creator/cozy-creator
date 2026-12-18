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

/// Environment variable configuring dedicated/preferred TE GPUs (Disaggregated Serving Phase 2).
///
/// - Unset / `"auto"` (default): on `N >= 4` GPU nodes (when `mode == Opportunistic`), designate
///   the highest-ordinal GPU `[N-1]` as the preferred TE GPU (`dedicated_te_gpus`) with
///   VRAM-budgeted multi-TE LRU (`85%` of total VRAM, `--max-loaded 8`). On `< 4` GPU nodes, no
///   GPU is designated dedicated (preserving Phase 1 opportunistic peer behavior).
/// - `"none"` / `"off"` / `"false"` / `"disabled"`: disable dedicated TE GPU designation even on
///   `N >= 4` GPU nodes (still allows Phase 1 opportunistic peer offload).
/// - Comma-separated GPU ordinals (e.g. `"3"` or `"3,7"` or `"cuda:3,cuda:7"`): explicitly
///   designate those visible GPU ordinal(s) as preferred multi-TE GPUs (out-of-range ordinals are
///   ignored cleanly).
pub const ENV_COZY_TE_GPUS: &str = "COZY_TE_GPUS";

/// Minimum number of visible GPUs required before `COZY_TE_GPUS=auto` automatically designates
/// GPU `[N-1]` as a dedicated multi-TE GPU.
pub const AUTO_DEDICATED_TE_MIN_GPUS: usize = 4;

/// Default fraction (`85%`) of total GPU VRAM budgeted for multi-TE LRU residency inside
/// `cozy-llama` on dedicated or large-VRAM peer TE GPUs.
pub const MULTI_TE_VRAM_BUDGET_NUM: u64 = 85;
pub const MULTI_TE_VRAM_BUDGET_DEN: u64 = 100;

/// Default `--max-loaded` cap paired with `--max-vram-bytes` on multi-TE LRU GPUs (bytes, not
/// an arbitrary small count, govern residency).
pub const MULTI_TE_DEFAULT_MAX_LOADED: usize = 32;

/// Minimum peer GPU physical VRAM (`16 GiB`) to enable multi-TE VRAM-budgeted LRU on a
/// non-dedicated opportunistic peer GPU (`85%` VRAM budget).
pub const PEER_MULTI_TE_MIN_VRAM_BYTES: u64 = 16 * 1024 * 1024 * 1024;

/// Minimum single-GPU physical VRAM (`16 GiB`) to enable VRAM-budgeted multi-TE LRU on a
/// single-GPU host (`50%` VRAM budget — keeps PE+TE pairs like `fibo-vlm` 5.2+5.2 GB co-resident
/// on 24–32 GiB consumer GPUs as well as 48–192 GiB datacenter GPUs while leaving 50% headroom
/// for DiT/VAE; sub-16 GiB GPUs such as 12 GiB RTX 3060 stay on single-model `--max-loaded 1`).
pub const SINGLE_GPU_MULTI_TE_MIN_VRAM_BYTES: u64 = 16 * 1024 * 1024 * 1024;

/// Default fraction (`50%`) of total GPU VRAM budgeted for multi-TE LRU residency on a single
/// high-VRAM GPU, leaving `50%` headroom for co-located DiT/VAE weights and activations while
/// cooperating cleanly with post-TE `reclaim_idle_if_above` under DiT VRAM pressure.
pub const SINGLE_GPU_MULTI_TE_VRAM_BUDGET_NUM: u64 = 50;
pub const SINGLE_GPU_MULTI_TE_VRAM_BUDGET_DEN: u64 = 100;

/// Compute the default multi-TE VRAM LRU budget (`85%` of `total_vram_bytes`).
pub const fn compute_multi_te_vram_budget(total_vram_bytes: u64) -> u64 {
    ((total_vram_bytes as u128) * (MULTI_TE_VRAM_BUDGET_NUM as u128)
        / (MULTI_TE_VRAM_BUDGET_DEN as u128)) as u64
}

/// Compute the single-GPU co-located multi-TE VRAM LRU budget (`50%` of `total_vram_bytes`).
pub const fn compute_single_gpu_multi_te_vram_budget(total_vram_bytes: u64) -> u64 {
    ((total_vram_bytes as u128) * (SINGLE_GPU_MULTI_TE_VRAM_BUDGET_NUM as u128)
        / (SINGLE_GPU_MULTI_TE_VRAM_BUDGET_DEN as u128)) as u64
}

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

    /// Returns the measured default (`Opportunistic`); `COZY_TE_PLACEMENT` env override is retired (`cr-365`).
    pub fn from_env() -> Self {
        Self::Opportunistic
    }
}

/// Configuration policy for dedicated/preferred TE GPUs (`COZY_TE_GPUS`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum TeGpuTopologyPolicy {
    /// Default (`COZY_TE_GPUS` unset or `"auto"`): designate `[N-1]` on `N >= 4` GPU nodes when
    /// `mode == Opportunistic`; keep Phase 1 opportunistic behavior on `< 4` GPU nodes.
    #[default]
    Auto,
    /// Explicit opt-out (`COZY_TE_GPUS=none` / `off` / `false` / `disabled`).
    None,
    /// Explicit GPU ordinal set (e.g. `COZY_TE_GPUS=3` or `COZY_TE_GPUS=3,7`).
    Explicit(BTreeSet<i32>),
}

impl TeGpuTopologyPolicy {
    /// Parse an optional raw `COZY_TE_GPUS` string into a [`TeGpuTopologyPolicy`].
    pub fn parse(raw: Option<&str>) -> std::result::Result<Self, String> {
        let Some(s) = raw else {
            return Ok(Self::Auto);
        };
        let trimmed = s.trim();
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
            return Ok(Self::Auto);
        }
        let lower = trimmed.to_ascii_lowercase();
        if matches!(lower.as_str(), "none" | "off" | "false" | "disabled") {
            return Ok(Self::None);
        }
        let mut ordinals = BTreeSet::new();
        for tok in trimmed.split(',').map(str::trim).filter(|t| !t.is_empty()) {
            let num_str = tok
                .strip_prefix("cuda:")
                .or_else(|| tok.strip_prefix("CUDA:"))
                .unwrap_or(tok);
            let ord = num_str.parse::<i32>().map_err(|_| {
                format!(
                    "invalid GPU ordinal `{tok}` in {ENV_COZY_TE_GPUS} (expected `auto`, `none`, or comma-separated non-negative GPU ordinals)"
                )
            })?;
            if ord < 0 {
                return Err(format!(
                    "negative GPU ordinal `{ord}` in {ENV_COZY_TE_GPUS} is not allowed"
                ));
            }
            ordinals.insert(ord);
        }
        if ordinals.is_empty() {
            return Err(format!(
                "{ENV_COZY_TE_GPUS} list contained no valid GPU ordinals"
            ));
        }
        Ok(Self::Explicit(ordinals))
    }

    /// Resolve a [`TeGpuTopologyPolicy`] from a raw env string, warning and defaulting to
    /// [`Self::Auto`] on unrecognized values.
    pub fn from_env_str(raw: Option<&str>) -> Self {
        match Self::parse(raw) {
            Ok(policy) => policy,
            Err(err) => {
                tracing::warn!(
                    env = ENV_COZY_TE_GPUS,
                    value = raw.unwrap_or(""),
                    error = %err,
                    "unrecognized COZY_TE_GPUS value; defaulting to auto"
                );
                Self::Auto
            }
        }
    }

    /// Returns the measured default (`Auto`); `COZY_TE_GPUS` env override is retired (`cr-365`).
    pub fn from_env() -> Self {
        Self::Auto
    }
}

/// Resolve the effective sorted list of dedicated/preferred TE GPU ordinals for `(policy, mode,
/// known_gpus)`. Single-GPU hosts (`unique_known.len() < 2`) are never marked dedicated even if
/// `COZY_TE_GPUS=0` is set, and out-of-range ordinals in `TeGpuTopologyPolicy::Explicit` are
/// safely ignored.
pub fn resolve_dedicated_te_gpus(
    policy: &TeGpuTopologyPolicy,
    mode: TePlacementMode,
    known_gpus: &[i32],
) -> Vec<i32> {
    if mode == TePlacementMode::Colocated {
        return Vec::new();
    }
    let unique_known: BTreeSet<i32> = known_gpus.iter().copied().collect();
    if unique_known.len() < 2 {
        return Vec::new();
    }
    match policy {
        TeGpuTopologyPolicy::None => Vec::new(),
        TeGpuTopologyPolicy::Auto => {
            if unique_known.len() >= AUTO_DEDICATED_TE_MIN_GPUS {
                unique_known.iter().next_back().copied().into_iter().collect()
            } else {
                Vec::new()
            }
        }
        TeGpuTopologyPolicy::Explicit(configured) => unique_known
            .intersection(configured)
            .copied()
            .collect(),
    }
}

/// Residency budget policy passed when spawning a shared `cozy-llama --multi-client` daemon on a
/// target TE GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TeSidecarResidencyPolicy {
    /// `--max-loaded <N>` cap passed to `cozy-llama`.
    pub max_loaded: usize,
    /// Optional `--max-vram-bytes <BYTES>` VRAM-budgeted multi-TE LRU cap (`None` = single-model
    /// `--max-loaded 1` residency).
    pub max_vram_bytes: Option<u64>,
}

impl Default for TeSidecarResidencyPolicy {
    fn default() -> Self {
        Self {
            max_loaded: 1,
            max_vram_bytes: None,
        }
    }
}

impl TeSidecarResidencyPolicy {
    /// Returns `true` when multi-TE LRU co-residency is active on the target GPU.
    pub const fn is_multi_te(&self) -> bool {
        self.max_loaded > 1 || matches!(self.max_vram_bytes, Some(b) if b > 0)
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
        let Ok(driver) = strassen::internal::cuda_ffi::CudaDriver::load() else {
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

/// Optional callback invoked by [`TePlacementRouter::reclaim_gpu`] to cancel any speculative
/// in-flight `PreEncodeText` RPC currently occupying `gpu_ordinal` before draining.
pub type PreEncodeCancelHook = Arc<dyn Fn(i32) + Send + Sync>;

#[derive(Debug, Clone, Default)]
struct PeerGpuTracker {
    /// Warm TE/PE models currently resident on this GPU as `(model_key, model_vram_bytes)`
    /// in LRU order (oldest first, most recently used last).
    warm_tes: Vec<(TeModelKey, u64)>,
    warm_te_vram_bytes: u64,
    in_flight_rpcs: u32,
    reclaimed_count: u32,
}

struct RouterState {
    mode: TePlacementMode,
    te_gpu_policy: TeGpuTopologyPolicy,
    gpus: BTreeMap<i32, u64>,
    peers: BTreeMap<i32, PeerGpuTracker>,
    unload_hook: Option<TeUnloadHook>,
    pre_encode_cancel_hook: Option<PreEncodeCancelHook>,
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
        Self::build(
            scheduler,
            vram_authority,
            mode,
            TeGpuTopologyPolicy::Auto,
            None,
        )
    }

    /// Create a router wired into [`crate::node_daemon::NodeDaemonState`]'s per-GPU
    /// `SharedLlmClientCache` map, using default [`TeGpuTopologyPolicy::Auto`].
    pub fn with_llm_lookup(
        scheduler: Arc<GpuLaneScheduler>,
        vram_authority: Arc<GpuMemoryAuthority>,
        mode: TePlacementMode,
        llm_lookup: LlmCacheLookup,
    ) -> Arc<Self> {
        Self::build(
            scheduler,
            vram_authority,
            mode,
            TeGpuTopologyPolicy::Auto,
            Some(llm_lookup),
        )
    }

    /// Create a router wired into [`crate::node_daemon::NodeDaemonState`]'s per-GPU
    /// `SharedLlmClientCache` map with explicit [`TePlacementMode`] and [`TeGpuTopologyPolicy`]
    /// (initialized from `COZY_TE_PLACEMENT` and `COZY_TE_GPUS` in live daemon boot).
    pub fn with_llm_lookup_and_policy(
        scheduler: Arc<GpuLaneScheduler>,
        vram_authority: Arc<GpuMemoryAuthority>,
        mode: TePlacementMode,
        te_gpu_policy: TeGpuTopologyPolicy,
        llm_lookup: LlmCacheLookup,
    ) -> Arc<Self> {
        Self::build(
            scheduler,
            vram_authority,
            mode,
            te_gpu_policy,
            Some(llm_lookup),
        )
    }

    fn build(
        scheduler: Arc<GpuLaneScheduler>,
        vram_authority: Arc<GpuMemoryAuthority>,
        mode: TePlacementMode,
        te_gpu_policy: TeGpuTopologyPolicy,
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
                te_gpu_policy,
                gpus,
                peers: BTreeMap::new(),
                unload_hook: None,
                pre_encode_cancel_hook: None,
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

    /// Current dedicated TE GPU topology policy (`COZY_TE_GPUS`).
    pub fn te_gpu_policy(&self) -> TeGpuTopologyPolicy {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .te_gpu_policy
            .clone()
    }

    /// Override dedicated TE GPU topology policy at runtime (useful for tests).
    pub fn set_te_gpu_policy(&self, policy: TeGpuTopologyPolicy) {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .te_gpu_policy = policy;
    }

    /// Effective dedicated/preferred TE GPU ordinals for the currently registered GPU topology.
    ///
    /// - On `N >= 4` GPU nodes with `COZY_TE_GPUS=auto` and `mode == Opportunistic`, returns
    ///   `[N-1]` (highest visible ordinal).
    /// - On `< 4` GPU nodes with `COZY_TE_GPUS=auto`, returns `[]` (Phase 1 opportunistic peer
    ///   behavior).
    /// - With explicit `COZY_TE_GPUS=3,7`, returns the intersection with `known_gpus()`.
    pub fn dedicated_te_gpus(&self) -> Vec<i32> {
        let known = self.known_gpus();
        let (mode, policy) = {
            let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            (st.mode, st.te_gpu_policy.clone())
        };
        resolve_dedicated_te_gpus(&policy, mode, &known)
    }

    /// Returns `true` when `gpu_ordinal` is designated as a dedicated/preferred TE GPU.
    pub fn is_dedicated_te_gpu(&self, gpu_ordinal: i32) -> bool {
        self.dedicated_te_gpus().contains(&gpu_ordinal)
    }

    /// Compute the `cozy-llama` multi-TE residency policy (`--max-vram-bytes`, `--max-loaded`)
    /// for `te_gpu`.
    ///
    /// - Dedicated TE GPUs (`dedicated_te_gpus`): `85%` of total GPU VRAM, `--max-loaded 32`.
    /// - Opportunistic peer GPUs (`is_peer_offload == true`) with `>= 16 GiB` VRAM: `85%` of total
    ///   GPU VRAM, `--max-loaded 32` (VRAM bytes govern residency across 16–192 GiB peer GPUs).
    /// - Single-GPU hosts (`known_gpus.len() <= 1`, `>= 16 GiB` VRAM): `50%` of total GPU VRAM,
    ///   `--max-loaded 32` (keeps small/medium PE + TE pairs co-resident while leaving `50%`
    ///   headroom for DiT/VAE and cooperating with DiT VRAM pressure reclaim).
    /// - Sub-16 GiB GPUs (e.g. 12 GiB RTX 3060), non-dedicated multi-GPU compute GPUs when
    ///   colocated, or `Colocated` mode: single-model `--max-loaded 1`.
    pub fn sidecar_residency_policy(
        &self,
        te_gpu: i32,
        is_peer_offload: bool,
    ) -> TeSidecarResidencyPolicy {
        if self.mode() == TePlacementMode::Colocated {
            return TeSidecarResidencyPolicy::default();
        }
        let total_vram = self.total_vram_bytes(te_gpu);
        if total_vram == 0 {
            return TeSidecarResidencyPolicy::default();
        }
        let is_dedicated = self.is_dedicated_te_gpu(te_gpu);
        if is_dedicated || (is_peer_offload && total_vram >= PEER_MULTI_TE_MIN_VRAM_BYTES) {
            TeSidecarResidencyPolicy {
                max_loaded: MULTI_TE_DEFAULT_MAX_LOADED,
                max_vram_bytes: Some(compute_multi_te_vram_budget(total_vram)),
            }
        } else if self.known_gpus().len() <= 1 && total_vram >= SINGLE_GPU_MULTI_TE_MIN_VRAM_BYTES {
            TeSidecarResidencyPolicy {
                max_loaded: MULTI_TE_DEFAULT_MAX_LOADED,
                max_vram_bytes: Some(compute_single_gpu_multi_te_vram_budget(total_vram)),
            }
        } else {
            TeSidecarResidencyPolicy::default()
        }
    }

    /// Install a custom unload hook invoked by [`Self::reclaim_gpu`] (useful for deterministic
    /// tests verifying sidecar unload + VRAM yield).
    pub fn set_unload_hook(&self, hook: Option<TeUnloadHook>) {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .unload_hook = hook;
    }

    /// Install a hook invoked by [`Self::reclaim_gpu`] to cancel any speculative in-flight
    /// `PreEncodeText` RPC occupying `gpu_ordinal` (wired by `NodeDaemonState` to
    /// `PreEncodeCache::cancel_in_flight_on_gpu`).
    pub fn set_pre_encode_cancel_hook(&self, hook: Option<PreEncodeCancelHook>) {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pre_encode_cancel_hook = hook;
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

    /// Returns `true` when `gpu_ordinal` is currently reclaimed by an arriving DiT / Ulysses gang
    /// or has a pending multi-GPU Ulysses gang overlapping it.
    pub fn is_gpu_reclaimed(&self, gpu_ordinal: i32) -> bool {
        if self.scheduler.has_pending_gang_overlapping(&[gpu_ordinal]) {
            return true;
        }
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .peers
            .get(&gpu_ordinal)
            .is_some_and(|p| p.reclaimed_count > 0)
    }

    /// Returns `true` when `gpu_ordinal` currently holds an opportunistically offloaded peer TE
    /// (warm or in-flight).
    pub fn has_opportunistic_te_on(&self, gpu_ordinal: i32) -> bool {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .peers
            .get(&gpu_ordinal)
            .is_some_and(|p| !p.warm_tes.is_empty() || p.in_flight_rpcs > 0)
    }

    /// Return the most recently used warm TE model recorded on `gpu_ordinal`, if any.
    pub fn warm_te_on_gpu(&self, gpu_ordinal: i32) -> Option<TeModelKey> {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .peers
            .get(&gpu_ordinal)
            .and_then(|p| p.warm_tes.last().map(|(k, _)| k.clone()))
    }

    /// Return all warm TE models currently tracked as resident on `gpu_ordinal` (oldest first).
    pub fn warm_tes_on_gpu(&self, gpu_ordinal: i32) -> Vec<TeModelKey> {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .peers
            .get(&gpu_ordinal)
            .map(|p| p.warm_tes.iter().map(|(k, _)| k.clone()).collect())
            .unwrap_or_default()
    }

    /// Record that `gpu_ordinal` now holds `model` warm in `cozy-llama` VRAM (`vram_bytes` is the
    /// per-model estimated VRAM footprint).
    ///
    /// On multi-TE GPUs (dedicated TE GPUs or `>= 40 GiB` peers), preserves prior warm models in
    /// LRU order up to BOTH `policy.max_loaded` and `policy.max_vram_bytes` (evicting oldest
    /// entries when cumulative tracked VRAM exceeds budget); on single-TE GPUs, tracks only the
    /// latest model.
    pub fn record_warm_te(&self, gpu_ordinal: i32, model: TeModelKey, vram_bytes: u64) {
        self.record_warm_te_with_total_vram(gpu_ordinal, model, vram_bytes, vram_bytes);
    }

    fn record_warm_te_with_total_vram(
        &self,
        gpu_ordinal: i32,
        model: TeModelKey,
        model_vram_bytes: u64,
        total_gpu_vram_bytes: u64,
    ) {
        let policy = self.sidecar_residency_policy(gpu_ordinal, true);
        let max_tracked = if policy.is_multi_te() {
            policy.max_loaded.max(1)
        } else {
            1
        };
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let entry = st.peers.entry(gpu_ordinal).or_default();
        entry.warm_tes.retain(|(k, _)| !k.matches(&model));
        entry.warm_tes.push((model, model_vram_bytes));
        while entry.warm_tes.len() > max_tracked {
            entry.warm_tes.remove(0);
        }
        if let Some(budget) = policy.max_vram_bytes.filter(|&b| b > 0) {
            while entry.warm_tes.len() > 1 {
                let tracked_sum: u64 = entry
                    .warm_tes
                    .iter()
                    .map(|(_, b)| *b)
                    .fold(0u64, u64::saturating_add);
                if tracked_sum <= budget {
                    break;
                }
                entry.warm_tes.remove(0);
            }
        }
        let tracked_sum: u64 = entry
            .warm_tes
            .iter()
            .map(|(_, b)| *b)
            .fold(0u64, u64::saturating_add);
        entry.warm_te_vram_bytes = total_gpu_vram_bytes.max(tracked_sum);
    }

    /// Trim oldest tracked warm TE entries on `gpu_ordinal` whenever an authoritative
    /// `cozy-llama` `LlmMemorySnapshot` reports fewer resident constructions than tracked locally
    /// (preventing stale `PeerWarmTeHit` decisions after in-daemon LRU evictions).
    fn sync_warm_te_count(&self, gpu_ordinal: i32, live_loaded_constructions: usize) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = st.peers.get_mut(&gpu_ordinal) {
            while entry.warm_tes.len() > live_loaded_constructions {
                entry.warm_tes.remove(0);
            }
        }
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
        tracker_warm: &[(TeModelKey, u64)],
        target: &TeModelKey,
    ) -> bool {
        if tracker_warm.iter().any(|(k, _)| k.matches(target)) {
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
        let (mode, te_gpu_policy, gpu_totals, peer_snapshots) = {
            let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let peers_copy: BTreeMap<i32, PeerGpuTracker> = st.peers.clone();
            (
                st.mode,
                st.te_gpu_policy.clone(),
                st.gpus.clone(),
                peers_copy,
            )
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
        let all_gpus_vec: Vec<i32> = all_gpus.iter().copied().collect();
        let dedicated_set: BTreeSet<i32> =
            resolve_dedicated_te_gpus(&te_gpu_policy, mode, &all_gpus_vec)
                .into_iter()
                .collect();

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
        let dit_warm_tes = peer_snapshots
            .get(&req.dit_gpu)
            .map(|p| p.warm_tes.as_slice())
            .unwrap_or(&[]);
        if !colocated_would_thrash && self.gpu_has_warm_te(req.dit_gpu, dit_warm_tes, &req.te_model)
        {
            return Err(TePlacementDecision::colocated(
                req.dit_gpu,
                TePlacementReason::FitsColocated,
            ));
        }

        // Rank eligible idle peer GPUs:
        // 1. Peer ALREADY holds this exact TE warm in VRAM (`peer_has_warm_te == true`)
        // 2. Peer is a designated dedicated TE GPU (`dedicated_set.contains(&peer)`)
        // 3. Peer won't evict an idle warm DiT (`!would_evict_peer_dit`)
        // 4. Clean peer with no DiT models at all (`!peer_has_warm_dit`)
        // 5. Highest ordinal (`N-1` down to `0`) so GPU 0 stays clean for primary DiTs.
        let mut scored: Vec<((bool, bool, bool, bool, i32), i32, TePlacementReason)> = Vec::new();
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

            let peer_warm_tes = tracker.map(|t| t.warm_tes.as_slice()).unwrap_or(&[]);
            let peer_has_warm_te = self.gpu_has_warm_te(peer, peer_warm_tes, &req.te_model);
            let is_dedicated = dedicated_set.contains(&peer);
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
                is_dedicated,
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

        // Worthiness gate: if co-locating on `dit_gpu` would NOT thrash, route only to a peer
        // that ALREADY holds this exact TE warm OR is a designated dedicated TE GPU (centralizing
        // multi-TE LRU residency onto dedicated TE GPUs on 4x/8x H100 servers while keeping small
        // models colocated on 2-GPU hosts).
        if !colocated_would_thrash {
            scored.retain(|(_, peer, reason)| {
                *reason == TePlacementReason::PeerWarmTeHit || dedicated_set.contains(peer)
            });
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

    /// Strictly non-blocking peer/dedicated TE GPU acquisition for pipelined `PreEncodeText`
    /// overlap (Disaggregated Serving Phase 2b).
    ///
    /// Returns `Some(TeRpcGrant)` on an idle peer or dedicated TE GPU `te_gpu != req.dit_gpu`
    /// ONLY when:
    /// - `mode == TePlacementMode::Opportunistic` and `!req.explicit_endpoint`,
    /// - `req.active_dit_gpus.len() == 1` (single-GPU DiT invoke — never delays Ulysses gangs),
    /// - `req.dit_gpu` is CURRENTLY busy in `GpuLaneScheduler` (running `R_i`) and has no pending
    ///   Ulysses gang overlapping `req.dit_gpu`, AND
    /// - an idle peer or dedicated TE GPU is available that passes the heterogeneous VRAM ceiling
    ///   and would NOT evict an idle warm DiT on a non-dedicated peer.
    ///
    /// Returns `None` immediately on single-GPU hosts, idle `dit_gpu`, busy peers, or pending
    /// Ulysses gangs (zero blocking, zero fallback to `dit_gpu`).
    pub fn try_acquire_for_pre_encode(
        self: &Arc<Self>,
        req: &TePlacementRequest,
        request_id: &str,
    ) -> Option<TeRpcGrant> {
        if req.explicit_endpoint || req.active_dit_gpus.len() != 1 {
            return None;
        }
        if !self.scheduler.is_gpu_busy(req.dit_gpu)
            || self.scheduler.has_pending_gang_overlapping(&[req.dit_gpu])
        {
            return None;
        }

        let (mode, te_gpu_policy, gpu_totals, peer_snapshots) = {
            let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if st.mode == TePlacementMode::Colocated {
                return None;
            }
            (
                st.mode,
                st.te_gpu_policy.clone(),
                st.gpus.clone(),
                st.peers.clone(),
            )
        };

        let mut all_gpus: BTreeSet<i32> = gpu_totals.keys().copied().collect();
        for g in self.scheduler.managed_gpus() {
            all_gpus.insert(g);
        }
        for ctx in self.vram_authority.device_contexts() {
            all_gpus.insert(ctx.gpu_id());
        }
        let all_gpus_vec: Vec<i32> = all_gpus.iter().copied().collect();
        let dedicated_set: BTreeSet<i32> =
            resolve_dedicated_te_gpus(&te_gpu_policy, mode, &all_gpus_vec)
                .into_iter()
                .collect();

        let peer_ordinals: Vec<i32> = all_gpus
            .into_iter()
            .filter(|&g| g != req.dit_gpu && !req.active_dit_gpus.contains(&g))
            .collect();
        if peer_ordinals.is_empty() {
            return None;
        }

        let te_needed = req.te_estimated_vram_bytes;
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
            if peer_usable > 0 && te_needed > 0 {
                let peer_limit = ((peer_usable as u128) * (HETEROGENEOUS_PEER_CEILING_NUM as u128)
                    / (HETEROGENEOUS_PEER_CEILING_DEN as u128))
                    as u64;
                if te_needed > peer_limit {
                    continue;
                }
            }

            let peer_warm_tes = tracker.map(|t| t.warm_tes.as_slice()).unwrap_or(&[]);
            let peer_has_warm_te = self.gpu_has_warm_te(peer, peer_warm_tes, &req.te_model);
            let is_dedicated = dedicated_set.contains(&peer);
            let (peer_has_warm_dit, would_evict_peer_dit) = match peer_ctx {
                Some(ref ctx) => {
                    let snap = ctx.snapshot();
                    let has_dit = snap.gpu_model_count > 0;
                    let evicts = has_dit
                        && !peer_has_warm_te
                        && (te_needed == 0 || snap.accounted_free_vram_bytes < te_needed);
                    (has_dit, evicts)
                }
                None => (false, false),
            };
            // Never evict an idle warm DiT on a non-dedicated peer just for speculative pre-encode.
            if !is_dedicated && would_evict_peer_dit {
                continue;
            }

            let reason = if peer_has_warm_te {
                TePlacementReason::PeerWarmTeHit
            } else {
                TePlacementReason::PeerIdleOffload
            };
            let rank = (peer_has_warm_te, is_dedicated, !peer_has_warm_dit, peer);
            scored.push((rank, peer, reason));
        }

        if scored.is_empty() {
            return None;
        }
        scored.sort_by(|a, b| b.0.cmp(&a.0));

        let stage_job_id = format!("pre_encode:{request_id}");
        for (_, peer_gpu, reason) in scored {
            let Some(stage_lease) = self
                .scheduler
                .try_acquire_stage_nonblocking(peer_gpu, stage_job_id.clone())
            else {
                continue;
            };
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
            return Some(TeRpcGrant {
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
            });
        }
        None
    }

    /// Reclaim `gpu_ordinal` when a DiT or Ulysses gang needs it:
    /// 1. Marks `gpu_ordinal` busy / unavailable for any new opportunistic peer TE placements,
    /// 2. Cancels any speculative in-flight `PreEncodeText` RPC on `gpu_ordinal` (via registered
    ///    `pre_encode_cancel_hook`) and drains ONLY any in-flight peer TE RPC on `gpu_ordinal`
    ///    (zero busy-wait),
    /// 3. Unloads `cozy-llama` on `gpu_ordinal` and zeroes its tracked VRAM in
    ///    [`GpuMemoryAuthority`], yielding 100% of VRAM cleanly.
    ///
    /// Call [`Self::release_gpu`] once the DiT/gang finishes (or prefer
    /// [`Self::reclaim_gpu_scoped`] for RAII release).
    pub fn reclaim_gpu(&self, gpu_ordinal: i32) -> ReclaimGpuReport {
        // 1a. Mark GPU reclaimed immediately so no new peer TE RPC or pre-encode can start on
        //     `gpu_ordinal`.
        let (has_in_flight, cancel_hook) = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let entry = st.peers.entry(gpu_ordinal).or_default();
            entry.reclaimed_count = entry.reclaimed_count.saturating_add(1);
            (entry.in_flight_rpcs > 0, st.pre_encode_cancel_hook.clone())
        };
        // 1b. Cancel any speculative in-flight pre-encode on `gpu_ordinal` OUTSIDE `self.state`
        //     (strict lock ordering) so `in_flight_cv` drains in milliseconds!
        if has_in_flight && let Some(hook) = cancel_hook {
            hook(gpu_ordinal);
        }
        // 1c. Drain any currently in-flight peer TE RPC via condvar.
        let (drained_in_flight_rpcs, had_warm_te, tracked_warm_vram, unload_hook) = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let mut drained = has_in_flight;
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
            let had_warm = !entry.warm_tes.is_empty();
            entry.warm_tes.clear();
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

    /// Reserve `gpu_ordinal` against new opportunistic peer TE placements and drain any in-flight
    /// peer TE RPCs without unloading already-warm `cozy-llama` weights.
    ///
    /// Used when an incoming single-GPU invoke (e.g. a small utility model like BiRefNet or
    /// Upscale-DAT2) already fits inside live free VRAM alongside the warm offloaded TE. Returns
    /// an RAII [`ReclaimedGpuGuard`] that calls [`Self::release_gpu`] automatically on drop.
    pub fn reserve_gpu_scoped(self: &Arc<Self>, gpu_ordinal: i32) -> ReclaimedGpuGuard {
        let (has_in_flight, cancel_hook) = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let entry = st.peers.entry(gpu_ordinal).or_default();
            entry.reclaimed_count = entry.reclaimed_count.saturating_add(1);
            (entry.in_flight_rpcs > 0, st.pre_encode_cancel_hook.clone())
        };
        if has_in_flight && let Some(hook) = cancel_hook {
            hook(gpu_ordinal);
        }
        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            while st
                .peers
                .get(&gpu_ordinal)
                .is_some_and(|p| p.in_flight_rpcs > 0)
            {
                st = self
                    .in_flight_cv
                    .wait(st)
                    .unwrap_or_else(|e| e.into_inner());
            }
        }
        if let Some(ref lookup) = self.llm_lookup {
            lookup(gpu_ordinal).wait_until_idle();
        }
        ReclaimedGpuGuard {
            router: Arc::clone(self),
            gpu_ordinal,
        }
    }

    /// Clear tracked warm TE entries on `gpu_ordinal` after VRAM-pressure reclamation unloaded
    /// `cozy-llama` outside [`Self::reclaim_gpu`].
    pub fn clear_warm_tes(&self, gpu_ordinal: i32) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = st.peers.get_mut(&gpu_ordinal) {
            entry.warm_tes.clear();
            entry.warm_te_vram_bytes = 0;
        }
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
        let model_vram = if self.te_vram_bytes > 0 {
            self.te_vram_bytes
        } else {
            effective_vram
        };
        self.router.record_warm_te_with_total_vram(
            te_gpu,
            self.te_model.clone(),
            model_vram,
            effective_vram,
        );
        if let Some(ref snap) = snapshot {
            let live_count = usize::try_from(snap.loaded_constructions).unwrap_or(usize::MAX);
            if live_count > 0 || snap.authoritative_vram_bytes().unwrap_or(0) == 0 {
                self.router.sync_warm_te_count(te_gpu, live_count);
            }
        }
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

    #[test]
    fn cozy_te_gpus_env_parser_handles_auto_none_explicit_lists_and_out_of_range() {
        // Default / auto spellings.
        assert_eq!(TeGpuTopologyPolicy::parse(None), Ok(TeGpuTopologyPolicy::Auto));
        assert_eq!(
            TeGpuTopologyPolicy::parse(Some("")),
            Ok(TeGpuTopologyPolicy::Auto)
        );
        assert_eq!(
            TeGpuTopologyPolicy::parse(Some("auto")),
            Ok(TeGpuTopologyPolicy::Auto)
        );
        assert_eq!(
            TeGpuTopologyPolicy::parse(Some("AUTO")),
            Ok(TeGpuTopologyPolicy::Auto)
        );

        // Opt-out spellings.
        for raw in ["none", "NONE", "off", "false", "disabled"] {
            assert_eq!(
                TeGpuTopologyPolicy::parse(Some(raw)),
                Ok(TeGpuTopologyPolicy::None),
                "expected `{raw}` to parse as None"
            );
        }

        // Single ordinal (including GPU 0, which must NOT be treated as false/none!).
        assert_eq!(
            TeGpuTopologyPolicy::parse(Some("0")),
            Ok(TeGpuTopologyPolicy::Explicit(BTreeSet::from([0])))
        );
        assert_eq!(
            TeGpuTopologyPolicy::parse(Some("3")),
            Ok(TeGpuTopologyPolicy::Explicit(BTreeSet::from([3])))
        );

        // Comma-separated lists and `cuda:` prefixes.
        assert_eq!(
            TeGpuTopologyPolicy::parse(Some("3,7")),
            Ok(TeGpuTopologyPolicy::Explicit(BTreeSet::from([3, 7])))
        );
        assert_eq!(
            TeGpuTopologyPolicy::parse(Some(" cuda:3 , CUDA:7 , 3 ")),
            Ok(TeGpuTopologyPolicy::Explicit(BTreeSet::from([3, 7])))
        );

        // Invalid / negative / empty lists return Err and fall back to Auto in `from_env_str`.
        for bad in ["-1", "3,-1", "foo", ",,,", "cuda:abc"] {
            assert!(
                TeGpuTopologyPolicy::parse(Some(bad)).is_err(),
                "expected `{bad}` to fail parsing"
            );
            assert_eq!(
                TeGpuTopologyPolicy::from_env_str(Some(bad)),
                TeGpuTopologyPolicy::Auto
            );
        }

        // Out-of-range ordinals are filtered cleanly against `known_gpus`.
        let policy_with_oob = TeGpuTopologyPolicy::parse(Some("3,7,99")).unwrap();
        assert_eq!(
            resolve_dedicated_te_gpus(
                &policy_with_oob,
                TePlacementMode::Opportunistic,
                &[0, 1, 2, 3]
            ),
            vec![3]
        );
        assert_eq!(
            resolve_dedicated_te_gpus(
                &TeGpuTopologyPolicy::Explicit(BTreeSet::from([99])),
                TePlacementMode::Opportunistic,
                &[0, 1, 2, 3]
            ),
            Vec::<i32>::new()
        );
        // Single-GPU host is NEVER marked dedicated even with explicit `COZY_TE_GPUS=0`.
        assert_eq!(
            resolve_dedicated_te_gpus(
                &TeGpuTopologyPolicy::Explicit(BTreeSet::from([0])),
                TePlacementMode::Opportunistic,
                &[0]
            ),
            Vec::<i32>::new()
        );
        // Colocated mode always yields no dedicated TE GPUs.
        assert_eq!(
            resolve_dedicated_te_gpus(
                &policy_with_oob,
                TePlacementMode::Colocated,
                &[0, 1, 2, 3, 4, 5, 6, 7]
            ),
            Vec::<i32>::new()
        );
    }

    #[test]
    fn four_and_eight_gpu_auto_designate_highest_ordinal_and_two_gpu_keeps_phase1_topology() {
        // 2-GPU host (2x 24 GB): no dedicated TE GPU (Phase 1 opportunistic behavior).
        let (_s2, _a2, r2) = make_router(&[(0, 24), (1, 24)], TePlacementMode::Opportunistic);
        assert!(r2.dedicated_te_gpus().is_empty());

        // 3-GPU host: still < 4 GPUs -> no auto-designated dedicated TE GPU.
        let (_s3, _a3, r3) =
            make_router(&[(0, 80), (1, 80), (2, 80)], TePlacementMode::Opportunistic);
        assert!(r3.dedicated_te_gpus().is_empty());

        // 4-GPU host (4x 80 GB H100): auto designates GPU 3 (`[N-1]`)!
        let (_s4, a4, r4) = make_router(
            &[(0, 80), (1, 80), (2, 80), (3, 80)],
            TePlacementMode::Opportunistic,
        );
        assert_eq!(r4.dedicated_te_gpus(), vec![3]);
        assert!(r4.is_dedicated_te_gpu(3));
        assert!(!r4.is_dedicated_te_gpu(0));

        // Even when DiT + TE (30 + 32 = 62 GiB) would fit under 90% of an 80 GB H100, compute
        // GPU 0 routes its TE to dedicated GPU 3 so all compute GPUs share GPU 3's multi-TE LRU!
        seed_warm_dit(&a4, 0, "minimax-h3-dit", 30);
        let h100_req = heavy_te_req(0, "qwen3-vl-32b", 32, 30);
        let d4 = r4.plan_placement(&h100_req);
        assert_eq!(d4.te_gpu, 3);
        assert!(d4.is_offloaded());
        assert_eq!(d4.reason, TePlacementReason::PeerIdleOffload);

        // `COZY_TE_GPUS=none` disables dedicated designation on 4-GPU nodes.
        r4.set_te_gpu_policy(TeGpuTopologyPolicy::None);
        assert!(r4.dedicated_te_gpus().is_empty());
        let d4_none = r4.plan_placement(&h100_req);
        assert_eq!(d4_none.te_gpu, 0);
        assert_eq!(d4_none.reason, TePlacementReason::FitsColocated);

        // 8-GPU host (8x 80 GB H100): auto designates GPU 7 (`[N-1]`), and explicit `3,7`
        // designates both GPU 3 and GPU 7!
        let (s8, _a8, r8) = make_router(
            &[
                (0, 80),
                (1, 80),
                (2, 80),
                (3, 80),
                (4, 80),
                (5, 80),
                (6, 80),
                (7, 80),
            ],
            TePlacementMode::Opportunistic,
        );
        assert_eq!(r8.dedicated_te_gpus(), vec![7]);

        r8.set_te_gpu_policy(TeGpuTopologyPolicy::parse(Some("3,7")).unwrap());
        assert_eq!(r8.dedicated_te_gpus(), vec![3, 7]);
        let req_gpu0 = heavy_te_req(0, "qwen3-vl-32b", 32, 30);
        assert_eq!(r8.plan_placement(&req_gpu0).te_gpu, 7);

        // When dedicated GPU 7 is busy, compute GPU 0 picks dedicated GPU 3 before touching
        // compute GPUs 1, 2, 4, 5, 6!
        let _busy7 = s8.acquire(&[7], "te-on-gpu7");
        assert_eq!(r8.plan_placement(&req_gpu0).te_gpu, 3);
        drop(_busy7);
    }

    #[test]
    fn multi_te_spawn_args_and_routed_config_apply_85_percent_vram_budget_on_dedicated_and_large_peers()
    {
        use crate::llm_client::{
            LlmClientConfig, TeInvokeRouteContext, shared_daemon_spawn_args,
        };
        use crate::node_daemon::NodeDaemonState;
        use std::ffi::OsStr;

        // 1. 4x 80 GiB H100: dedicated GPU 3 gets `--max-loaded 8 --max-vram-bytes <68 GiB>`.
        let auth4 = Arc::new(GpuMemoryAuthority::with_host_ram_budget_bytes(128 * GIB));
        for g in 0..4 {
            auth4.get_or_create_device(g, 80 * GIB);
        }
        seed_warm_dit(&auth4, 0, "minimax-h3-dit", 30);
        let node4 = NodeDaemonState::with_authority(Arc::clone(&auth4), &[0, 1, 2, 3]);
        let router4 = node4.te_placement_router();
        router4.set_mode(TePlacementMode::Opportunistic);
        router4.set_te_gpu_policy(TeGpuTopologyPolicy::Auto);

        let expected_80g_budget = compute_multi_te_vram_budget(80 * GIB);
        assert_eq!(expected_80g_budget, 68 * GIB);
        assert_eq!(
            router4.sidecar_residency_policy(3, true),
            TeSidecarResidencyPolicy {
                max_loaded: MULTI_TE_DEFAULT_MAX_LOADED,
                max_vram_bytes: Some(expected_80g_budget),
            }
        );
        // Non-dedicated compute GPU 0 when colocated stays single-model `--max-loaded 1`.
        assert_eq!(
            router4.sidecar_residency_policy(0, false),
            TeSidecarResidencyPolicy::default()
        );

        let gpu0_cache = node4.llm_client_for_gpu(0);
        gpu0_cache.set_te_invoke_route(Some(TeInvokeRouteContext {
            dit_gpu: 0,
            active_dit_gpus: vec![0],
            dit_required_vram_bytes: 30 * GIB,
            dit_warm_vram_bytes: 30 * GIB,
            request_id: "req-h100-dedicated".into(),
            router: Arc::clone(&router4),
        }));
        let cfg = LlmClientConfig {
            devices: "cuda:0".into(),
            construction: "qwen3-vl-32b".into(),
            shared_daemon: true,
            estimated_weight_bytes: Some(32 * GIB),
            ..LlmClientConfig::default()
        };
        let captured_cfg =
            gpu0_cache.with_checked_out_routed(&cfg, |_slot, active_cfg| active_cfg.clone());
        assert_eq!(captured_cfg.devices, "cuda:3");
        assert_eq!(
            captured_cfg.shared_daemon_max_loaded,
            Some(MULTI_TE_DEFAULT_MAX_LOADED)
        );
        assert_eq!(
            captured_cfg.shared_daemon_max_vram_bytes,
            Some(expected_80g_budget)
        );
        assert!(captured_cfg.is_multi_te_lru());

        // With `shared_daemon: false` (`COZY_LLAMA_SHARED=0`), routed config MUST NOT set
        // multi-TE LRU fields so private companion children never skip `Command::Release`.
        let private_cfg = LlmClientConfig {
            shared_daemon: false,
            ..cfg.clone()
        };
        let captured_private =
            gpu0_cache.with_checked_out_routed(&private_cfg, |_slot, active_cfg| active_cfg.clone());
        assert_eq!(captured_private.devices, "cuda:3");
        assert_eq!(captured_private.shared_daemon_max_loaded, None);
        assert_eq!(captured_private.shared_daemon_max_vram_bytes, None);
        assert!(!captured_private.is_multi_te_lru());

        // Colocated first-spawn on dedicated TE GPU 3 (`dit_gpu == 3`, `!is_offloaded()`) MUST
        // still pass `--max-loaded 8 --max-vram-bytes <68 GiB>` when `shared_daemon == true` so
        // GPU 3's daemon is never permanently spawned with `--max-loaded 1`!
        let gpu3_cache = node4.llm_client_for_gpu(3);
        gpu3_cache.set_te_invoke_route(Some(TeInvokeRouteContext {
            dit_gpu: 3,
            active_dit_gpus: vec![3],
            dit_required_vram_bytes: 10 * GIB,
            dit_warm_vram_bytes: 10 * GIB,
            request_id: "req-h100-colocated-on-dedicated".into(),
            router: Arc::clone(&router4),
        }));
        let gpu3_cfg = LlmClientConfig {
            devices: "cuda:3".into(),
            construction: "qwen3-vl-8b".into(),
            shared_daemon: true,
            estimated_weight_bytes: Some(16 * GIB),
            ..LlmClientConfig::default()
        };
        let captured_gpu3 =
            gpu3_cache.with_checked_out_routed(&gpu3_cfg, |_slot, active_cfg| active_cfg.clone());
        assert_eq!(captured_gpu3.devices, "cuda:3");
        assert_eq!(
            captured_gpu3.shared_daemon_max_loaded,
            Some(MULTI_TE_DEFAULT_MAX_LOADED)
        );
        assert_eq!(
            captured_gpu3.shared_daemon_max_vram_bytes,
            Some(expected_80g_budget)
        );
        gpu3_cache.clear_post_te_headroom_context();

        let args = shared_daemon_spawn_args(
            std::path::Path::new("/tmp/cozy-llama.sock"),
            std::path::Path::new("/tmp/root"),
            &captured_cfg,
        );
        let expected_vram_str = expected_80g_budget.to_string();
        let expected_max_loaded_str = MULTI_TE_DEFAULT_MAX_LOADED.to_string();
        assert!(args.windows(2).any(|w| {
            w[0] == OsStr::new("--max-loaded") && w[1] == OsStr::new(&expected_max_loaded_str)
        }));
        assert!(args.windows(2).any(|w| {
            w[0] == OsStr::new("--max-vram-bytes") && w[1] == OsStr::new(&expected_vram_str)
        }));

        // 2. 2x 48 GiB (or 2x 80 GiB) peer GPU (`>= 40 GiB`): keeps Phase 1 opportunistic
        //    placement (no dedicated GPU) AND enables multi-TE LRU on the peer GPU!
        let (_s2_big, _a2_big, r2_big) =
            make_router(&[(0, 48), (1, 48)], TePlacementMode::Opportunistic);
        assert!(r2_big.dedicated_te_gpus().is_empty());
        let expected_48g_budget = compute_multi_te_vram_budget(48 * GIB);
        assert_eq!(
            r2_big.sidecar_residency_policy(1, true),
            TeSidecarResidencyPolicy {
                max_loaded: MULTI_TE_DEFAULT_MAX_LOADED,
                max_vram_bytes: Some(expected_48g_budget),
            }
        );
        assert_eq!(
            r2_big.sidecar_residency_policy(0, false),
            TeSidecarResidencyPolicy::default()
        );

        // 3. 2x 24 GiB peer GPU (`>= 16 GiB`): enables VRAM-budgeted multi-TE LRU (`85%`).
        //    2x 12 GiB peer GPU (`< 16 GiB`): keeps Phase 1 `--max-loaded 1` with NO `--max-vram-bytes`.
        let (_s2_24, _a2_24, r2_24) =
            make_router(&[(0, 24), (1, 24)], TePlacementMode::Opportunistic);
        assert_eq!(
            r2_24.sidecar_residency_policy(1, true),
            TeSidecarResidencyPolicy {
                max_loaded: MULTI_TE_DEFAULT_MAX_LOADED,
                max_vram_bytes: Some(compute_multi_te_vram_budget(24 * GIB)),
            }
        );
        let (_s2_small, _a2_small, r2_small) =
            make_router(&[(0, 12), (1, 12)], TePlacementMode::Opportunistic);
        assert_eq!(
            r2_small.sidecar_residency_policy(1, true),
            TeSidecarResidencyPolicy::default()
        );
        let default_args = shared_daemon_spawn_args(
            std::path::Path::new("/tmp/cozy-llama.sock"),
            std::path::Path::new("/tmp/root"),
            &LlmClientConfig::default(),
        );
        assert!(default_args.windows(2).any(|w| {
            w[0] == OsStr::new("--max-loaded") && w[1] == OsStr::new("1")
        }));
        assert!(!default_args.iter().any(|a| a == OsStr::new("--max-vram-bytes")));
    }

    #[test]
    fn eight_gpu_ulysses_gang_reclaims_dedicated_multi_te_gpu_cleanly_and_restores_after_release() {
        let (_sched, auth, router) = make_router(
            &[
                (0, 80),
                (1, 80),
                (2, 80),
                (3, 80),
                (4, 80),
                (5, 80),
                (6, 80),
                (7, 80),
            ],
            TePlacementMode::Opportunistic,
        );
        assert_eq!(router.dedicated_te_gpus(), vec![7]);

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

        // Warm 4 distinct TEs simultaneously on dedicated TE GPU 7 (~64 GiB total in multi-TE LRU).
        for (name, gib) in [
            ("qwen3-vl-32b", 32u64),
            ("h3-image-pe", 14),
            ("qwen-image-2.1", 12),
            ("qwen3-vl-4b", 6),
        ] {
            let req = heavy_te_req(0, name, gib, 30);
            let grant = router.acquire_for_te_rpc(&req, &format!("warm-{name}"));
            assert_eq!(grant.decision().te_gpu, 7);
            grant.record_post_rpc_state(64 * GIB, None);
        }
        assert_eq!(router.warm_tes_on_gpu(7).len(), 4);
        assert_eq!(auth.device(7).unwrap().llm_residency().vram_bytes, 64 * GIB);

        // Every one of the 4 co-resident TEs hits `PeerWarmTeHit` on dedicated GPU 7!
        for (name, gib) in [
            ("qwen3-vl-32b", 32u64),
            ("h3-image-pe", 14),
            ("qwen-image-2.1", 12),
            ("qwen3-vl-4b", 6),
        ] {
            let hit = router.plan_placement(&heavy_te_req(2, name, gib, 30));
            assert_eq!(hit.te_gpu, 7);
            assert_eq!(
                hit.reason,
                TePlacementReason::PeerWarmTeHit,
                "multi-TE dedicated GPU 7 must report warm hit for {name}"
            );
        }

        // Start an in-flight TE RPC on GPU 7 while an 8-GPU Ulysses gang arrives on [0..8].
        let inflight_req = heavy_te_req(0, "qwen3-vl-32b", 32, 30);
        let inflight_grant = router.acquire_for_te_rpc(&inflight_req, "req-inflight-gpu7");
        assert_eq!(inflight_grant.decision().te_gpu, 7);

        let router_gang = Arc::clone(&router);
        let gang_started = Arc::new(AtomicBool::new(false));
        let gang_reclaimed = Arc::new(AtomicBool::new(false));
        let started_flag = Arc::clone(&gang_started);
        let reclaimed_flag = Arc::clone(&gang_reclaimed);
        let gang_thread = std::thread::spawn(move || {
            started_flag.store(true, Ordering::Release);
            let mut reports = Vec::new();
            let mut guards = Vec::new();
            for gpu in 0..8 {
                let (rep, guard) = router_gang.reclaim_gpu_scoped(gpu);
                reports.push(rep);
                guards.push(guard);
            }
            reclaimed_flag.store(true, Ordering::Release);
            (reports, guards)
        });

        while !gang_started.load(Ordering::Acquire) {
            std::thread::sleep(Duration::from_millis(1));
        }
        std::thread::sleep(Duration::from_millis(15));
        assert!(
            !gang_reclaimed.load(Ordering::Acquire),
            "8-GPU Ulysses gang reclaim must drain in-flight TE RPC on dedicated GPU 7 first"
        );

        // Complete the in-flight TE RPC -> gang immediately finishes reclaiming all 8 GPUs!
        drop(inflight_grant);
        let (reports, guards) = gang_thread.join().expect("gang reclaim completed");
        let rep7 = &reports[7];
        assert_eq!(rep7.gpu_ordinal, 7);
        assert!(rep7.drained_in_flight_rpcs);
        assert!(rep7.unloaded_te);
        assert_eq!(rep7.reclaimed_vram_bytes, 64 * GIB);
        assert_eq!(auth.device(7).unwrap().llm_residency().vram_bytes, 0);
        assert!(router.warm_tes_on_gpu(7).is_empty());
        assert_eq!(unload_calls.load(Ordering::Acquire), 8);

        // While the 8-GPU Ulysses gang owns [0..8], placement strictly falls back to colocated!
        let mut gang_te_req = heavy_te_req(0, "qwen3-vl-32b", 32, 30);
        gang_te_req.active_dit_gpus = (0..8).collect();
        let gang_dec = router.plan_placement(&gang_te_req);
        assert_eq!(gang_dec.te_gpu, 0);
        assert_eq!(gang_dec.reason, TePlacementReason::SingleGpuOrNoPeer);

        // Once the 8-GPU gang finishes and drops its guards, GPU 7 immediately returns as the
        // dedicated multi-TE GPU `[7]`!
        drop(guards);
        assert!(!router.is_gpu_busy(7));
        let restored = router.plan_placement(&heavy_te_req(0, "qwen3-vl-32b", 32, 30));
        assert_eq!(restored.te_gpu, 7);
        assert_eq!(restored.reason, TePlacementReason::PeerIdleOffload);
    }

    #[test]
    fn peer_gpu_tracker_trims_warm_tes_by_vram_budget_and_authoritative_snapshot_count() {
        use crate::llm_client::LlmMemorySnapshot;

        // 4x 80 GiB H100: dedicated GPU 3 has 85% = 68 GiB multi-TE VRAM budget.
        let (_sched, _auth, router) = make_router(
            &[(0, 80), (1, 80), (2, 80), (3, 80)],
            TePlacementMode::Opportunistic,
        );
        assert_eq!(router.dedicated_te_gpus(), vec![3]);

        // Load 4 TEs totaling 32 + 14 + 12 + 6 = 64 GiB <= 68 GiB -> all 4 remain tracked.
        for (name, gib) in [
            ("qwen3-vl-32b", 32u64),
            ("h3-image-pe", 14),
            ("qwen-image-2.1", 12),
            ("qwen3-vl-4b", 6),
        ] {
            router.record_warm_te(3, TeModelKey::named(name), gib * GIB);
        }
        assert_eq!(router.warm_tes_on_gpu(3).len(), 4);

        // Recording 5th TE `mistral-24b` (24 GiB) pushes tracked sum to 88 GiB > 68 GiB:
        // trims oldest `qwen3-vl-32b` (32 GiB) -> remaining 14+12+6+24 = 56 GiB <= 68 GiB!
        router.record_warm_te(3, TeModelKey::named("mistral-24b"), 24 * GIB);
        let names: Vec<String> = router
            .warm_tes_on_gpu(3)
            .into_iter()
            .map(|k| k.construction)
            .collect();
        assert_eq!(
            names,
            vec!["h3-image-pe", "qwen-image-2.1", "qwen3-vl-4b", "mistral-24b"]
        );
        // Evicted `qwen3-vl-32b` must NOT produce a stale `PeerWarmTeHit`!
        let stale_check = router.plan_placement(&heavy_te_req(0, "qwen3-vl-32b", 32, 30));
        assert_eq!(stale_check.reason, TePlacementReason::PeerIdleOffload);

        // Authoritative `LlmMemorySnapshot::loaded_constructions` smaller than tracked list trims
        // oldest entries immediately (e.g. when `cozy-llama` evicted extras due to KV growth).
        let req_new = heavy_te_req(0, "gemma-4-27b", 20, 30);
        let grant = router.acquire_for_te_rpc(&req_new, "req-sync-snap");
        assert_eq!(grant.decision().te_gpu, 3);
        grant.record_post_rpc_state(
            44 * GIB,
            Some(LlmMemorySnapshot {
                vram_live_bytes: Some(44 * GIB),
                resident_weight_bytes: 44 * GIB,
                loaded_constructions: 2,
                device: Some(3),
                ..LlmMemorySnapshot::default()
            }),
        );
        let synced_names: Vec<String> = router
            .warm_tes_on_gpu(3)
            .into_iter()
            .map(|k| k.construction)
            .collect();
        assert_eq!(
            synced_names,
            vec!["mistral-24b", "gemma-4-27b"],
            "authoritative snapshot loaded_constructions=2 must trim oldest tracked warm TEs"
        );
    }

    #[test]
    fn reserve_gpu_scoped_preserves_warm_te_while_blocking_new_placements_and_clear_warm_tes_resets() {
        let (_sched, auth, router) = make_router(&[(0, 80), (1, 80)], TePlacementMode::Opportunistic);
        seed_warm_dit(&auth, 0, "minimax-h3", 55);
        let unload_called = Arc::new(AtomicBool::new(false));
        let unload_flag = Arc::clone(&unload_called);
        router.set_unload_hook(Some(Arc::new(move |_gpu| {
            unload_flag.store(true, Ordering::SeqCst);
            34 * GIB
        })));

        let te_key = TeModelKey::named("qwen3-vl-32b");
        router.record_warm_te(1, te_key.clone(), 34 * GIB);
        assert!(router.has_opportunistic_te_on(1));

        // Non-evicting reservation blocks concurrent TE offload to GPU 1 without unloading the 34 GiB TE.
        {
            let _guard = router.reserve_gpu_scoped(1);
            assert!(router.is_gpu_reclaimed(1));
            assert!(!unload_called.load(Ordering::SeqCst));
            assert_eq!(router.warm_te_on_gpu(1), Some(te_key.clone()));
            let req = heavy_te_req(0, "qwen3-vl-32b", 34, 55);
            let during = router.plan_placement(&req);
            assert!(!during.is_offloaded(), "reserved GPU 1 must not accept concurrent TE RPCs");
        }

        // After the tiny invoke exits, GPU 1 still holds the warm TE and serves an instant warm hit!
        assert!(!router.is_gpu_reclaimed(1));
        assert_eq!(router.warm_te_on_gpu(1), Some(te_key));
        let after = router.plan_placement(&heavy_te_req(0, "qwen3-vl-32b", 34, 55));
        assert_eq!(after.te_gpu, 1);
        assert_eq!(after.reason, TePlacementReason::PeerWarmTeHit);

        // If pressure reclamation later unloads `cozy-llama`, `clear_warm_tes` clears stale tracking.
        router.clear_warm_tes(1);
        assert!(!router.has_opportunistic_te_on(1));
        assert_eq!(router.warm_te_on_gpu(1), None);
    }

    #[test]
    fn single_gpu_high_vram_enables_50pct_multi_te_lru_while_small_gpus_and_colocated_stay_single_slot()
    {
        use crate::llm_client::{
            LlmClientConfig, TeInvokeRouteContext, shared_daemon_spawn_args,
        };
        use crate::node_daemon::NodeDaemonState;
        use std::ffi::OsStr;

        // 1. Single 80 GiB H100: 50% (40 GiB) multi-TE VRAM budget keeps fibo-vlm+TE (10.4 GiB)
        //    and ideogram PE+TE (17 GiB) co-resident while leaving 40 GiB headroom for DiT/VAE.
        let auth_h100 = Arc::new(GpuMemoryAuthority::with_host_ram_budget_bytes(180 * GIB));
        auth_h100.get_or_create_device(0, 80 * GIB);
        let node_h100 = NodeDaemonState::with_authority(Arc::clone(&auth_h100), &[0]);
        let router_h100 = node_h100.te_placement_router();
        router_h100.set_mode(TePlacementMode::Opportunistic);

        let expected_h100_budget = compute_single_gpu_multi_te_vram_budget(80 * GIB);
        assert_eq!(expected_h100_budget, 40 * GIB);
        assert_eq!(
            router_h100.sidecar_residency_policy(0, false),
            TeSidecarResidencyPolicy {
                max_loaded: MULTI_TE_DEFAULT_MAX_LOADED,
                max_vram_bytes: Some(expected_h100_budget),
            }
        );

        let gpu0_cache = node_h100.llm_client_for_gpu(0);
        gpu0_cache.set_te_invoke_route(Some(TeInvokeRouteContext {
            dit_gpu: 0,
            active_dit_gpus: vec![0],
            dit_required_vram_bytes: 20 * GIB,
            dit_warm_vram_bytes: 20 * GIB,
            request_id: "req-single-h100".into(),
            router: Arc::clone(&router_h100),
        }));
        let cfg = LlmClientConfig {
            devices: "cuda:0".into(),
            construction: "fibo2-upsampler".into(),
            shared_daemon: true,
            estimated_weight_bytes: Some(5 * GIB),
            ..LlmClientConfig::default()
        };
        let captured =
            gpu0_cache.with_checked_out_routed(&cfg, |_slot, active_cfg| active_cfg.clone());
        assert_eq!(captured.devices, "cuda:0");
        assert_eq!(
            captured.shared_daemon_max_loaded,
            Some(MULTI_TE_DEFAULT_MAX_LOADED)
        );
        assert_eq!(
            captured.shared_daemon_max_vram_bytes,
            Some(expected_h100_budget)
        );
        assert!(captured.is_multi_te_lru());
        let args = shared_daemon_spawn_args(
            std::path::Path::new("/tmp/cozy-llama.sock"),
            std::path::Path::new("/tmp/root"),
            &captured,
        );
        let expected_vram_str = expected_h100_budget.to_string();
        let expected_max_loaded_str = MULTI_TE_DEFAULT_MAX_LOADED.to_string();
        assert!(args.windows(2).any(|w| {
            w[0] == OsStr::new("--max-loaded") && w[1] == OsStr::new(&expected_max_loaded_str)
        }));
        assert!(args.windows(2).any(|w| {
            w[0] == OsStr::new("--max-vram-bytes") && w[1] == OsStr::new(&expected_vram_str)
        }));

        // Explicit `COZY_TE_PLACEMENT=colocated` remains a clean opt-out to `--max-loaded 1`.
        router_h100.set_mode(TePlacementMode::Colocated);
        assert_eq!(
            router_h100.sidecar_residency_policy(0, false),
            TeSidecarResidencyPolicy::default()
        );
        gpu0_cache.clear_post_te_headroom_context();

        // 2. Single 48 GiB A6000/L40S: 50% (24 GiB) multi-TE VRAM budget.
        let (_s48, _a48, r48) = make_router(&[(0, 48)], TePlacementMode::Opportunistic);
        assert_eq!(
            r48.sidecar_residency_policy(0, false),
            TeSidecarResidencyPolicy {
                max_loaded: MULTI_TE_DEFAULT_MAX_LOADED,
                max_vram_bytes: Some(24 * GIB),
            }
        );

        // 3. Single 16 / 24 / 32 GiB consumer GPUs (`>= 16 GiB`): enable 50% VRAM-budgeted multi-TE LRU.
        for mid_gib in [16u64, 24, 32] {
            let (_s, _a, r) = make_router(&[(0, mid_gib)], TePlacementMode::Opportunistic);
            assert_eq!(
                r.sidecar_residency_policy(0, false),
                TeSidecarResidencyPolicy {
                    max_loaded: MULTI_TE_DEFAULT_MAX_LOADED,
                    max_vram_bytes: Some(compute_single_gpu_multi_te_vram_budget(mid_gib * GIB)),
                },
                "{mid_gib} GiB single GPU must enable 50% VRAM-budgeted multi-TE LRU"
            );
        }

        // 4. Single 12 GiB consumer GPU (`< 16 GiB`): stays on single-model `--max-loaded 1`.
        let (_s12, _a12, r12) = make_router(&[(0, 12)], TePlacementMode::Opportunistic);
        assert_eq!(
            r12.sidecar_residency_policy(0, false),
            TeSidecarResidencyPolicy::default(),
            "12 GiB single GPU must stay single-model --max-loaded 1"
        );
    }
}
