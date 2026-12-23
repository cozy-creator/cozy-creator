//! Host-owned execution session (`AuthorSession`), opaque compiled executable
//! (`CompiledForward`), and read-only execution receipt (`ExecReceipt`) (`cr-432`, `cr-434` §9).
//!
//! Ordinary model code NEVER constructs an `AuthorSession` or touches `CudaExecBackend` or
//! `HardwareBudget` — workers own `AuthorSession` behind [`crate::author::Request`] and
//! [`ComputeHost`], keyed strictly by structural [`GraphFingerprint`] + discrete quantized VRAM
//! & bandwidth buckets + target under a bounded LRU plan cache.
//!
//! Strictly `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};

use crate::HostTensor;
use crate::author::llm::{
    CachedPrefixEntry, LlmPrefixCache, LlmPrefixQuery, LmBucketKey, RecordedLmGraph,
};
use crate::author::net::{AuthorError, AuthorResult};
use crate::author::pipeline::{ComputeHost, ComputeOutcome, RequestSpec, compile_plan_for};
use crate::author::weights::{AdapterOverlay, CheckpointWeightStore};
use crate::exec::cuda_backend::{CudaExecBackend, LiveBackendConfig, LiveBackendStats};
use crate::exec::executor::{ExecBackend, ExecOutput, OomStepDownRunner, StepDownReceipt};
use crate::exec::graph::{GraphFingerprint, OpGraph, TensorDesc, ValId};
use crate::exec::kernels::ExecTarget;
use crate::exec::planner::{HardwareBudget, PlanLadder, ResidencyMode, VMM_PAGE_GRANULARITY_BYTES};
use crate::exec::tensor_store::{
    BoundExecOutput, DeviceTensorId, DeviceTensorStore, ExecInput, ExecOutputBinding,
    SliceUndoRegion, StateSlot, StateSlotId,
};
use crate::v1::engine::Engine;

/// Default maximum compiled plans retained in [`AuthorSession`]'s bounded LRU cache.
pub const DEFAULT_PLAN_CACHE_MAX_ENTRIES: usize = 64;
/// Default maximum estimated host metadata bytes retained in [`AuthorSession`]'s plan cache (16 MiB).
pub const DEFAULT_PLAN_CACHE_MAX_BYTES: usize = 16 * 1024 * 1024;
/// Default maximum `.reusable()` result entries retained in [`AuthorSession`]'s bounded cache (`A15`).
pub const DEFAULT_REUSABLE_CACHE_MAX_ENTRIES: usize = 32;
/// Default maximum payload bytes retained in [`AuthorSession`]'s `.reusable()` cache (128 MiB, `A15`).
pub const DEFAULT_REUSABLE_CACHE_MAX_BYTES: usize = 128 * 1024 * 1024;

/// Honest report of slots, compiled plans, and resident pinned weights invalidated by one
/// [`AuthorSession::rebind_weights`] / adapter update.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeightInvalidationSummary {
    /// Exact set of invalidated weight slots (`None` indicates an unscoped full-store rebind).
    pub invalidated_slots: Option<BTreeSet<String>>,
    /// Number of compiled plans evicted from the session plan cache.
    pub invalidated_plans: usize,
    /// Number of resident pinned weights evicted from the backend (needing reload on next use).
    pub evicted_pinned_weights: usize,
    /// Bytes of resident pinned weights evicted from the backend.
    pub evicted_pinned_bytes: u64,
    /// Number of resident pinned weights kept warm across untouched slots.
    pub retained_pinned_weights: usize,
    /// Bytes of resident pinned weights kept warm across untouched slots.
    pub retained_pinned_bytes: u64,
}

/// Read-only execution target summary recorded on a [`CompiledForward`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TargetInfo {
    pub exec_target: ExecTarget,
    pub is_cuda: bool,
    pub cuda_graphs_enabled: bool,
}

impl TargetInfo {
    pub(crate) fn from_backend(b: &CudaExecBackend) -> Self {
        Self {
            exec_target: b.target(),
            is_cuda: b.engine().is_cuda(),
            cuda_graphs_enabled: b.config().enable_cuda_graphs && b.engine().is_cuda(),
        }
    }
}

/// Immutable host-internal compiled executable (never exposes raw [`PlanLadder`] or mutable backend).
#[derive(Debug, Clone)]
pub struct CompiledForward {
    pub(crate) graph: OpGraph,
    pub(crate) ladder: PlanLadder,
    pub(crate) used_slots: BTreeSet<String>,
    target: TargetInfo,
}

fn graph_used_slots(graph: &OpGraph) -> BTreeSet<String> {
    let mut slots = BTreeSet::new();
    for w in &graph.pinned_weights {
        slots.insert(w.slot.clone());
    }
    for b in &graph.blocks {
        for w in &b.weights {
            slots.insert(w.slot.clone());
        }
    }
    for n in &graph.nodes {
        for w in n.op.weight_refs() {
            slots.insert(w.slot.clone());
        }
    }
    slots
}

impl CompiledForward {
    #[inline]
    pub fn fingerprint(&self) -> GraphFingerprint {
        self.graph.fingerprint
    }
    #[inline]
    pub fn target(&self) -> TargetInfo {
        self.target
    }
    #[inline]
    pub fn primary_mode(&self) -> Option<ResidencyMode> {
        self.ladder.primary().map(|p| p.residency_mode)
    }
    pub fn input_names(&self) -> Vec<&str> {
        self.graph
            .inputs
            .iter()
            .filter_map(|id| self.graph.values.get(id.index()).map(|v| v.name.as_str()))
            .collect()
    }
    pub fn output_descs(&self) -> Vec<&TensorDesc> {
        self.graph
            .outputs
            .iter()
            .filter_map(|id| self.graph.value_desc(*id))
            .collect()
    }
}

/// Read-only telemetry receipt emitted after execution (`cr-434` §2 / §10).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecReceipt {
    pub graph_fingerprint: GraphFingerprint,
    pub winning_mode: ResidencyMode,
    pub step_downs: usize,
    pub allocations_during_run: u64,
    pub pinned_bytes_uploaded_last_run: u64,
    pub streamed_bytes_h2d_last_run: u64,
    pub cache_hit: bool,
    pub step_down: StepDownReceipt,
}

#[inline]
fn bucket_vram_bytes(bytes: u64) -> u64 {
    if bytes < VMM_PAGE_GRANULARITY_BYTES {
        bytes
    } else {
        bytes & !(VMM_PAGE_GRANULARITY_BYTES - 1)
    }
}

/// Quantize PCIe H2D bandwidth into coarse 8 GB/s tiers so small measurement drift (e.g.
/// `0.000001` GB/s) maps to the exact same executable key (`cr-444` Standards #2, `cache.rs`).
#[inline]
fn bucket_pcie_gbps(gbps: f64) -> u32 {
    if !gbps.is_finite() || gbps <= 0.0 {
        0
    } else {
        (gbps.clamp(0.0, 1024.0) / 8.0).round() as u32
    }
}

/// Structural executable cache key (`cr-434` §6, `cr-444` Standards #2): keyed strictly by
/// recorded [`GraphFingerprint`], discrete quantized VRAM/bandwidth buckets, and execution target.
/// Deliberately omits raw float bandwidth jitter, `steps`, and `block_compute_ms_hint`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct ExecutableKey {
    fingerprint: GraphFingerprint,
    usable_vram_bucket: u64,
    vram_cap_bucket: Option<u64>,
    pcie_bandwidth_tier: u32,
    target: TargetInfo,
}

impl ExecutableKey {
    fn new(fingerprint: GraphFingerprint, b: &HardwareBudget, target: TargetInfo) -> Self {
        Self {
            fingerprint,
            usable_vram_bucket: bucket_vram_bytes(b.usable_vram_bytes),
            vram_cap_bucket: b.vram_cap_bytes.map(bucket_vram_bytes),
            pcie_bandwidth_tier: bucket_pcie_gbps(b.pcie_h2d_gbps),
            target,
        }
    }
}

fn estimate_compiled_bytes(compiled: &CompiledForward) -> usize {
    let graph_bytes = compiled.graph.nodes.len().saturating_mul(256)
        + compiled.graph.values.len().saturating_mul(128)
        + compiled.graph.blocks.len().saturating_mul(256)
        + compiled.graph.pinned_weights.len().saturating_mul(96);
    let plans_bytes: usize = compiled
        .ladder
        .plans
        .iter()
        .map(|p| {
            p.schedule.len().saturating_mul(192)
                + p.arena.value_slices.len().saturating_mul(64)
                + p.arena.workspace_slices.len().saturating_mul(64)
                + p.arena.kernel_choices.len().saturating_mul(128)
                + p.vmm_reservations.len().saturating_mul(32)
        })
        .sum();
    graph_bytes.saturating_add(plans_bytes).max(1024)
}

/// Bounded LRU cache of compiled executables capped by both maximum entry count and total
/// estimated host metadata bytes (`cr-444` Standards #2).
struct BoundedPlanCache {
    max_entries: usize,
    max_bytes: usize,
    current_bytes: usize,
    access_seq: u64,
    entries: HashMap<ExecutableKey, (Arc<CompiledForward>, usize, u64)>,
    lru: BTreeMap<u64, ExecutableKey>,
}

impl BoundedPlanCache {
    fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            max_entries,
            max_bytes,
            current_bytes: 0,
            access_seq: 0,
            entries: HashMap::new(),
            lru: BTreeMap::new(),
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    fn current_bytes(&self) -> usize {
        self.current_bytes
    }

    fn next_seq(&mut self) -> u64 {
        self.access_seq = self.access_seq.wrapping_add(1);
        self.access_seq
    }

    fn remove_key(&mut self, key: &ExecutableKey) -> bool {
        let Some((_, bytes, seq)) = self.entries.remove(key) else {
            return false;
        };
        self.lru.remove(&seq);
        self.current_bytes = self.current_bytes.saturating_sub(bytes);
        true
    }

    fn evict_oldest(&mut self) -> bool {
        let Some((&oldest_seq, _)) = self.lru.iter().next() else {
            return false;
        };
        if let Some(evicted_key) = self.lru.remove(&oldest_seq)
            && let Some((_, bytes, _)) = self.entries.remove(&evicted_key)
        {
            self.current_bytes = self.current_bytes.saturating_sub(bytes);
            return true;
        }
        false
    }

    fn get(&mut self, key: &ExecutableKey) -> Option<Arc<CompiledForward>> {
        let old_seq = self.entries.get(key)?.2;
        let new_seq = self.next_seq();
        self.lru.remove(&old_seq);
        self.lru.insert(new_seq, *key);
        let entry = self.entries.get_mut(key)?;
        entry.2 = new_seq;
        Some(Arc::clone(&entry.0))
    }

    fn insert(&mut self, key: ExecutableKey, compiled: Arc<CompiledForward>) {
        let est = estimate_compiled_bytes(&compiled);
        if self.max_entries == 0 || self.max_bytes == 0 || est > self.max_bytes {
            return;
        }
        self.remove_key(&key);
        while self.entries.len() >= self.max_entries
            || self.current_bytes.saturating_add(est) > self.max_bytes
        {
            if !self.evict_oldest() {
                break;
            }
        }
        let seq = self.next_seq();
        self.current_bytes = self.current_bytes.saturating_add(est);
        self.lru.insert(seq, key);
        self.entries.insert(key, (compiled, est, seq));
    }

    fn set_limits(&mut self, max_entries: usize, max_bytes: usize) {
        self.max_entries = max_entries;
        self.max_bytes = max_bytes;
        if max_entries == 0 || max_bytes == 0 {
            self.clear();
            return;
        }
        while self.entries.len() > self.max_entries || self.current_bytes > self.max_bytes {
            if !self.evict_oldest() {
                break;
            }
        }
    }

    fn clear(&mut self) -> usize {
        let count = self.entries.len();
        self.entries.clear();
        self.lru.clear();
        self.current_bytes = 0;
        count
    }

    /// Evict ONLY compiled plans whose `used_slots` intersect `changed_slots` (`AUDIT.md` #3:
    /// mounting a VAE or vocoder or swapping a DiT LoRA must not invalidate an unchanged plan!).
    fn invalidate_slots(&mut self, changed_slots: &BTreeSet<String>) -> Vec<ExecutableKey> {
        if changed_slots.is_empty() {
            return Vec::new();
        }
        let keys_to_remove: Vec<ExecutableKey> = self
            .entries
            .iter()
            .filter_map(|(k, (compiled, _, _))| {
                compiled
                    .used_slots
                    .iter()
                    .any(|s| changed_slots.contains(s))
                    .then_some(*k)
            })
            .collect();
        for k in &keys_to_remove {
            self.remove_key(k);
        }
        keys_to_remove
    }
}

/// Default maximum materialized LLM prefixes retained in [`AuthorSession`]'s bounded LRU cache.
pub const DEFAULT_LLM_PREFIX_CACHE_MAX_ENTRIES: usize = 32;

/// Content-addressed key for engine-owned `.reusable()` cross-request result caching (`A15`, `cr-434` Q5).
#[doc(hidden)]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ReusableResultKey {
    pub(crate) authority_scope: Option<String>,
    pub(crate) graph_fingerprint: GraphFingerprint,
    pub(crate) input_lineage_digests: Vec<[u8; 32]>,
    pub(crate) weight_source_id: u64,
    pub(crate) weight_revision: u64,
    pub(crate) adapter_digest: [u8; 32],
}

/// Bounded host-backed snapshot of `.reusable()` outputs preserving multi-output aliasing (`[y, y]`).
#[derive(Debug, Clone)]
pub(crate) struct ReusableCachedOutputs {
    // Keep the charge until the last borrower of these bytes has dropped.
    pub(crate) charge: Arc<varena::PinnedHostReservation>,
    pub(crate) unique_outputs: Vec<(TensorDesc, Arc<Vec<u8>>)>,
    pub(crate) output_alias_indices: Vec<usize>,
}

struct BoundedReusableCache {
    max_entries: usize,
    max_bytes: usize,
    current_bytes: usize,
    access_seq: u64,
    entries: HashMap<ReusableResultKey, (ReusableCachedOutputs, usize, u64)>,
    lru: BTreeMap<u64, ReusableResultKey>,
}

pub(super) fn matches_project(scope: Option<&str>, project: &str) -> bool {
    let project = project.trim();
    !project.is_empty()
        && scope.is_some_and(|s| {
            s == project
                || s.strip_prefix("project:")
                    .and_then(|name| name.strip_prefix(project))
                    .is_some_and(|rest| rest.is_empty() || rest.starts_with(':'))
        })
}

impl BoundedReusableCache {
    fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            max_entries,
            max_bytes,
            current_bytes: 0,
            access_seq: 0,
            entries: HashMap::new(),
            lru: BTreeMap::new(),
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    fn current_bytes(&self) -> usize {
        self.current_bytes
    }

    fn next_seq(&mut self) -> u64 {
        self.access_seq = self.access_seq.wrapping_add(1);
        self.access_seq
    }

    fn remove_key(&mut self, key: &ReusableResultKey) -> bool {
        let Some((_, bytes, seq)) = self.entries.remove(key) else {
            return false;
        };
        self.lru.remove(&seq);
        self.current_bytes = self.current_bytes.saturating_sub(bytes);
        true
    }

    fn evict_oldest(&mut self) -> bool {
        let Some((&oldest_seq, _)) = self.lru.iter().next() else {
            return false;
        };
        if let Some(evicted_key) = self.lru.remove(&oldest_seq)
            && let Some((_, bytes, _)) = self.entries.remove(&evicted_key)
        {
            self.current_bytes = self.current_bytes.saturating_sub(bytes);
            return true;
        }
        false
    }

    fn get(&mut self, key: &ReusableResultKey) -> Option<ReusableCachedOutputs> {
        let old_seq = self.entries.get(key)?.2;
        let new_seq = self.next_seq();
        self.lru.remove(&old_seq);
        self.lru.insert(new_seq, key.clone());
        let entry = self.entries.get_mut(key)?;
        entry.2 = new_seq;
        Some(entry.0.clone())
    }

    fn admits(&self, bytes: usize) -> bool {
        self.max_entries != 0 && self.max_bytes != 0 && bytes <= self.max_bytes
    }

    fn insert(&mut self, key: ReusableResultKey, val: ReusableCachedOutputs) {
        let bytes = val.charge.bytes();
        if !self.admits(bytes) {
            return;
        }
        self.remove_key(&key);
        while self.entries.len() >= self.max_entries
            || self.current_bytes > self.max_bytes - bytes
        {
            if !self.evict_oldest() {
                break;
            }
        }
        let seq = self.next_seq();
        self.current_bytes = self.current_bytes.saturating_add(bytes);
        self.lru.insert(seq, key.clone());
        self.entries.insert(key, (val, bytes, seq));
    }

    fn set_limits(&mut self, max_entries: usize, max_bytes: usize) {
        self.max_entries = max_entries;
        self.max_bytes = max_bytes;
        if max_entries == 0 || max_bytes == 0 {
            self.clear();
            return;
        }
        while self.entries.len() > self.max_entries || self.current_bytes > self.max_bytes {
            if !self.evict_oldest() {
                break;
            }
        }
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.lru.clear();
        self.current_bytes = 0;
    }

    fn evict_unborrowed_bytes(
        &mut self,
        needed_bytes: usize,
        require_sufficient: bool,
    ) -> (usize, Vec<ReusableCachedOutputs>) {
        if needed_bytes == 0 {
            return (0, Vec::new());
        }
        let mut victims: Vec<(u64, ReusableResultKey)> = Vec::new();
        let mut reclaimable = 0usize;
        for (&seq, key) in &self.lru {
            if let Some((val, bytes, _)) = self.entries.get(key)
                && *bytes > 0
                && Arc::strong_count(&val.charge) == 1
            {
                reclaimable = reclaimable.saturating_add(*bytes);
                victims.push((seq, key.clone()));
                if reclaimable >= needed_bytes {
                    break;
                }
            }
        }
        if victims.is_empty() || (require_sufficient && reclaimable < needed_bytes) {
            return (0, Vec::new());
        }
        let mut evicted = Vec::with_capacity(victims.len());
        let mut freed = 0usize;
        for (seq, key) in victims {
            self.lru.remove(&seq);
            if let Some((val, bytes, _)) = self.entries.remove(&key) {
                self.current_bytes = self.current_bytes.saturating_sub(bytes);
                freed = freed.saturating_add(bytes);
                evicted.push(val);
            }
        }
        (freed, evicted)
    }

    fn forget_project(&mut self, project: &str) -> Vec<ReusableCachedOutputs> {
        let revoked: Vec<_> = self
            .entries
            .keys()
            .filter(|key| matches_project(key.authority_scope.as_deref(), project))
            .cloned()
            .collect();
        let mut evicted = Vec::with_capacity(revoked.len());
        for key in revoked {
            if let Some((val, bytes, seq)) = self.entries.remove(&key) {
                self.lru.remove(&seq);
                self.current_bytes = self.current_bytes.saturating_sub(bytes);
                evicted.push(val);
            }
        }
        evicted
    }
}

/// Remembered `OomStepDownRunner` floor for one [`ExecutableKey`] together with the free GPU
/// memory observed when the step-down occurred, so subsequent calls avoid immediate Tier-0 thrash
/// while automatically retrying higher tiers once free VRAM grows (`#5415` review #6).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TierFloor {
    tier: usize,
    free_vram_at_step_down: Option<u64>,
}

const TIER_FLOOR_RETRY_HYSTERESIS_BYTES: u64 = 64 * 1024 * 1024;

/// Worker/host-owned execution session backing [`ComputeHost`] and [`crate::author::Request`].
///
/// Reconciles bounded plan caching, `#5332` weight rebind invalidation, bounded `.reusable()`
/// result caching (`A15`), and single-loop `OomStepDownRunner` recovery into a single host
/// authority without exposing `Engine`, `CudaExecBackend`, or `HardwareBudget` to ordinary model
/// code.
pub struct AuthorSession {
    backend: CudaExecBackend,
    spec: RequestSpec,
    weights: Option<Arc<CheckpointWeightStore>>,
    bound_store_revision: u64,
    bound_slot_revisions: BTreeMap<String, u64>,
    bound_adapter_digest: u64,
    bound_slot_adapter_digests: BTreeMap<String, [u8; 32]>,
    last_weight_invalidation: WeightInvalidationSummary,
    plan_cache: BoundedPlanCache,
    /// Remembered winning `OomStepDownRunner` tier per `ExecutableKey`, paired with the free VRAM
    /// observed at step-down so higher tiers are retried automatically once memory frees up.
    tier_floors: std::collections::HashMap<ExecutableKey, TierFloor>,
    #[cfg(test)]
    test_free_vram_override: Option<u64>,
    plan_cache_hits: u64,
    plan_cache_misses: u64,
    llm_prefix_cache: LlmPrefixCache,
    recorded_lm_graphs: HashMap<LmBucketKey, Arc<RecordedLmGraph>>,
    executed_kernels: BTreeSet<String>,
    recorded_telemetry_plans: HashSet<(GraphFingerprint, ResidencyMode)>,
    peak_plan_vram_bytes: u64,
    /// Strict leaf lock: never acquire `AuthorSession`/`DeviceTensorStore` locks while held.
    reusable_cache: Arc<Mutex<BoundedReusableCache>>,
    reusable_cache_hits: u64,
    reusable_cache_misses: u64,
    next_child_seq: u64,
}

impl AuthorSession {
    pub fn new(engine: Arc<Engine>, spec: RequestSpec) -> Self {
        Self::with_config(engine, LiveBackendConfig::default(), spec)
    }

    pub fn with_config(engine: Arc<Engine>, config: LiveBackendConfig, spec: RequestSpec) -> Self {
        Self::with_backend(CudaExecBackend::with_config(engine, config), spec)
    }

    /// Construct an [`AuthorSession`] wrapping a pre-configured [`CudaExecBackend`]
    /// (for example one constructed with `LiveExecBackend::with_config_cuda`, attached
    /// `ProcessGroup`, and `PinnedDmaConfig`).
    pub fn with_backend(mut backend: CudaExecBackend, spec: RequestSpec) -> Self {
        let reusable_cache = Arc::new(Mutex::new(BoundedReusableCache::new(
            DEFAULT_REUSABLE_CACHE_MAX_ENTRIES,
            DEFAULT_REUSABLE_CACHE_MAX_BYTES,
        )));
        let reclaim_cache = Arc::downgrade(&reusable_cache);
        backend.set_host_ram_tier_reclaim(Arc::new(move |needed_bytes| {
            let Some(cache_arc) = reclaim_cache.upgrade() else {
                return 0;
            };
            let (freed, evicted) = {
                let mut cache = cache_arc.lock().unwrap_or_else(|e| e.into_inner());
                cache.evict_unborrowed_bytes(needed_bytes, false)
            };
            drop(evicted);
            freed
        }));
        Self {
            backend,
            spec,
            weights: None,
            bound_store_revision: 0,
            bound_slot_revisions: BTreeMap::new(),
            bound_adapter_digest: 0,
            bound_slot_adapter_digests: BTreeMap::new(),
            last_weight_invalidation: WeightInvalidationSummary::default(),
            plan_cache: BoundedPlanCache::new(
                DEFAULT_PLAN_CACHE_MAX_ENTRIES,
                DEFAULT_PLAN_CACHE_MAX_BYTES,
            ),
            tier_floors: std::collections::HashMap::new(),
            #[cfg(test)]
            test_free_vram_override: None,
            plan_cache_hits: 0,
            plan_cache_misses: 0,
            llm_prefix_cache: LlmPrefixCache::new(DEFAULT_LLM_PREFIX_CACHE_MAX_ENTRIES),
            recorded_lm_graphs: HashMap::new(),
            executed_kernels: BTreeSet::new(),
            recorded_telemetry_plans: HashSet::new(),
            peak_plan_vram_bytes: 0,
            reusable_cache,
            reusable_cache_hits: 0,
            reusable_cache_misses: 0,
            next_child_seq: 0,
        }
    }

    /// Rebind request grant and cancellation scope before admitting a new request (`cr-434` §9).
    pub fn set_request_spec(&mut self, spec: RequestSpec) {
        self.spec = spec;
        self.next_child_seq = 0;
    }

    /// Mint a host-only [`crate::author::registry::DispatchToken`] for sealed
    /// `OperationRegistry::dispatch` invocation (never exposed in `strassen::prelude` or
    /// obtainable from `&mut Request<'_>`).
    #[doc(hidden)]
    #[inline]
    pub fn dispatch_token(&self) -> crate::author::registry::DispatchToken {
        crate::author::registry::DispatchToken::new()
    }

    #[inline]
    pub fn target(&self) -> TargetInfo {
        TargetInfo::from_backend(&self.backend)
    }
    #[inline]
    pub fn stats(&self) -> &LiveBackendStats {
        self.backend.stats()
    }
    #[inline]
    pub fn backend(&self) -> &CudaExecBackend {
        &self.backend
    }
    #[inline]
    pub fn backend_mut(&mut self) -> &mut CudaExecBackend {
        &mut self.backend
    }
    #[inline]
    pub fn tensor_store(&self) -> &DeviceTensorStore {
        self.backend.tensor_store()
    }
    #[inline]
    pub fn weights(&self) -> Option<&Arc<CheckpointWeightStore>> {
        self.weights.as_ref()
    }
    #[inline]
    pub fn cached_plan_count(&self) -> usize {
        self.plan_cache.len()
    }
    #[inline]
    pub fn cached_plan_bytes(&self) -> usize {
        self.plan_cache.current_bytes()
    }
    pub fn set_plan_cache_limits(&mut self, max_entries: usize, max_bytes: usize) {
        self.plan_cache.set_limits(max_entries, max_bytes);
    }
    #[inline]
    pub fn plan_cache_hits(&self) -> u64 {
        self.plan_cache_hits
    }
    #[inline]
    pub fn plan_cache_misses(&self) -> u64 {
        self.plan_cache_misses
    }
    pub fn clear_plan_cache(&mut self) {
        let _ = self.plan_cache.clear();
        self.recorded_telemetry_plans.clear();
        self.tier_floors.clear();
    }
    /// Honest invalidation summary from the most recent [`Self::rebind_weights`] call.
    #[inline]
    pub fn last_weight_invalidation(&self) -> &WeightInvalidationSummary {
        &self.last_weight_invalidation
    }
    #[inline]
    pub fn reusable_cache_entries(&self) -> usize {
        self.reusable_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .len()
    }
    #[inline]
    pub fn reusable_cache_bytes(&self) -> usize {
        self.reusable_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .current_bytes()
    }
    #[inline]
    pub fn reusable_cache_hits(&self) -> u64 {
        self.reusable_cache_hits
    }
    #[inline]
    pub fn reusable_cache_misses(&self) -> u64 {
        self.reusable_cache_misses
    }
    pub fn set_reusable_cache_limits(&mut self, max_entries: usize, max_bytes: usize) {
        self.reusable_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .set_limits(max_entries, max_bytes);
    }
    pub fn clear_reusable_cache(&mut self) {
        self.reusable_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }

    pub(crate) fn reusable_weight_context(&mut self) -> (u64, u64, [u8; 32]) {
        self.sync_store_if_mutated();
        match self.weights.as_deref() {
            Some(store) => (
                store.source_id(),
                store.revision(),
                store.adapter_digest_bytes(),
            ),
            None => (0, 0, [0u8; 32]),
        }
    }

    pub(crate) fn lookup_reusable_result(
        &mut self,
        key: &ReusableResultKey,
    ) -> Option<ReusableCachedOutputs> {
        self.sync_store_if_mutated();
        let hit = self
            .reusable_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(key);
        if let Some(hit) = hit {
            self.reusable_cache_hits = self.reusable_cache_hits.saturating_add(1);
            Some(hit)
        } else {
            self.reusable_cache_misses = self.reusable_cache_misses.saturating_add(1);
            None
        }
    }

    pub(crate) fn reserve_reusable_result(
        &self,
        bytes: usize,
    ) -> Option<varena::PinnedHostReservation> {
        {
            let cache = self.reusable_cache.lock().unwrap_or_else(|e| e.into_inner());
            if !cache.admits(bytes) {
                return None;
            }
        }
        // Fast path: when spare host credit exists, avoid evicting anything until readback succeeds.
        if let Some(res) = self.tensor_store().reserve_snapshot(bytes) {
            return Some(res);
        }
        // Tight-budget path: evict just enough oldest unborrowed entries to prevent LRU wedge.
        let budget = self.tensor_store().host_ram_budget();
        loop {
            if !self.tensor_store().snapshot_admission_allows(bytes) {
                return None;
            }
            let limit = budget.limit_bytes();
            if bytes > limit {
                return None;
            }
            let deficit = budget
                .used_bytes()
                .saturating_add(bytes)
                .saturating_sub(limit);
            if deficit == 0 {
                return self.tensor_store().reserve_snapshot(bytes);
            }
            let evicted = {
                let mut cache = self.reusable_cache.lock().unwrap_or_else(|e| e.into_inner());
                let (_, evicted) = cache.evict_unborrowed_bytes(deficit, true);
                evicted
            };
            if evicted.is_empty() {
                return None;
            }
            drop(evicted);
            if let Some(res) = self.tensor_store().reserve_snapshot(bytes) {
                return Some(res);
            }
        }
    }

    pub(crate) fn insert_reusable_result(
        &mut self,
        key: ReusableResultKey,
        outputs: ReusableCachedOutputs,
    ) {
        let current = self.reusable_weight_context();
        if current == (key.weight_source_id, key.weight_revision, key.adapter_digest) {
            self.reusable_cache
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(key, outputs);
        }
    }

    pub(crate) fn lookup_recorded_lm_graph(
        &self,
        key: &LmBucketKey,
    ) -> Option<Arc<RecordedLmGraph>> {
        self.recorded_lm_graphs.get(key).map(Arc::clone)
    }

    pub(crate) fn insert_recorded_lm_graph(
        &mut self,
        key: LmBucketKey,
        graph: Arc<RecordedLmGraph>,
    ) {
        if self.recorded_lm_graphs.len() >= DEFAULT_PLAN_CACHE_MAX_ENTRIES {
            self.recorded_lm_graphs.clear();
        }
        self.recorded_lm_graphs.insert(key, graph);
    }

    /// Unique non-marker kernel IDs executed across plans in this session (host telemetry only).
    #[inline]
    pub fn executed_kernels(&self) -> &BTreeSet<String> {
        &self.executed_kernels
    }

    /// Clear recorded executed kernel IDs (host telemetry helper).
    pub fn clear_executed_kernels(&mut self) {
        self.executed_kernels.clear();
        self.recorded_telemetry_plans.clear();
    }

    /// Peak `CompiledPlan::peak_total_vram_bytes` observed across plans executed in this session.
    #[inline]
    pub fn peak_plan_vram_bytes(&self) -> u64 {
        self.peak_plan_vram_bytes
    }

    /// Reset peak planned VRAM telemetry (host telemetry helper).
    pub fn clear_peak_plan_vram_bytes(&mut self) {
        self.peak_plan_vram_bytes = 0;
        self.recorded_telemetry_plans.clear();
    }

    fn record_plan_telemetry(&mut self, compiled: &CompiledForward, winning_mode: ResidencyMode) {
        let key = (compiled.graph.fingerprint, winning_mode);
        if !self.recorded_telemetry_plans.insert(key) {
            return;
        }
        if let Some(plan) = compiled
            .ladder
            .plans
            .iter()
            .find(|p| p.residency_mode == winning_mode)
            .or_else(|| compiled.ladder.primary())
        {
            self.peak_plan_vram_bytes = self.peak_plan_vram_bytes.max(plan.peak_total_vram_bytes);
            for choice in &plan.arena.kernel_choices {
                if choice.kernel_id != "block_enter" && choice.kernel_id != "block_exit" {
                    self.executed_kernels.insert(choice.kernel_id.clone());
                }
            }
        }
    }

    pub fn import_tensor(
        &mut self,
        desc: TensorDesc,
        bytes: &[u8],
    ) -> AuthorResult<DeviceTensorId> {
        Ok(self.backend.import_tensor(desc, bytes)?)
    }

    pub fn alloc_zeroed_tensor(&mut self, desc: TensorDesc) -> AuthorResult<DeviceTensorId> {
        Ok(self.backend.alloc_zeroed_tensor(desc)?)
    }

    pub fn readback_tensor(&mut self, handle: &DeviceTensorId) -> AuthorResult<Vec<u8>> {
        Ok(self.backend.readback_tensor(handle)?)
    }

    pub fn retain_tensor(&mut self, handle: &DeviceTensorId) -> AuthorResult<usize> {
        Ok(self.backend.retain_tensor(handle)?)
    }

    pub fn release_tensor(&mut self, handle: &DeviceTensorId) -> AuthorResult<usize> {
        Ok(self.backend.release_tensor(handle)?)
    }

    pub fn invalidate_tensor_generation(&mut self) -> u64 {
        self.clear_llm_prefix_cache();
        self.clear_reusable_cache();
        self.backend.invalidate_tensor_generation()
    }

    pub(crate) fn weights_revision_pair(&self) -> (u64, u64) {
        (self.bound_store_revision, self.bound_adapter_digest)
    }

    pub(crate) fn lookup_llm_prefix(
        &mut self,
        query: &LlmPrefixQuery,
    ) -> Option<crate::author::llm::CachedPrefixHit> {
        self.llm_prefix_cache.lookup_best(query)
    }

    pub(crate) fn store_llm_prefix(&mut self, entry: CachedPrefixEntry) {
        let evicted = self.llm_prefix_cache.insert(entry);
        for dev in evicted {
            let _ = self.backend.release_tensor(&dev);
        }
    }

    pub fn clear_llm_prefix_cache(&mut self) {
        let evicted = self.llm_prefix_cache.drain_all();
        for dev in evicted {
            let _ = self.backend.release_tensor(&dev);
        }
    }

    /// Evict every cached LLM prefix entry belonging to `project` (exact scope match or
    /// `"project:<project>:..."`), releasing their retained device tensors immediately while
    /// leaving all other projects' cached prefixes untouched.
    pub fn forget_llm_prefix_scope(&mut self, project: &str) -> usize {
        // Revoke the same authority in both caches. Preserve the public prefix count.
        let evicted_reusable = {
            let mut cache = self.reusable_cache.lock().unwrap_or_else(|e| e.into_inner());
            cache.forget_project(project)
        };
        drop(evicted_reusable);
        let (removed, evicted) = self.llm_prefix_cache.forget_scope(project);
        for dev in evicted {
            let _ = self.backend.release_tensor(&dev);
        }
        removed
    }

    pub fn create_state(&mut self, initial: DeviceTensorId) -> AuthorResult<StateSlotId> {
        Ok(self.backend.create_state(initial)?)
    }

    pub fn state_slot(&self, slot_id: StateSlotId) -> AuthorResult<StateSlot> {
        Ok(self.backend.state_slot(slot_id)?)
    }

    pub fn commit_state(
        &mut self,
        slot_id: StateSlotId,
        expected_version: u64,
        next: DeviceTensorId,
    ) -> AuthorResult<StateSlot> {
        Ok(self.backend.commit_state(slot_id, expected_version, next)?)
    }

    pub fn commit_state_group(
        &mut self,
        updates: &[(StateSlotId, u64, DeviceTensorId)],
        optional_output: Option<DeviceTensorId>,
    ) -> AuthorResult<(Vec<StateSlot>, Option<DeviceTensorId>)> {
        Ok(self.backend.commit_state_group(updates, optional_output)?)
    }

    pub fn in_place_write_slice(
        &mut self,
        slot_id: StateSlotId,
        expected_version: u64,
        update: &DeviceTensorId,
        axis_starts: &[usize],
        max_unaliased_refs: usize,
    ) -> AuthorResult<Option<SliceUndoRegion>> {
        Ok(self.backend.in_place_write_slice(
            slot_id,
            expected_version,
            update,
            axis_starts,
            max_unaliased_refs,
        )?)
    }

    pub fn restore_undo_region(&mut self, undo: SliceUndoRegion) -> AuthorResult<()> {
        Ok(self.backend.restore_undo_region(undo)?)
    }

    pub fn write_slice_unpublished(
        &mut self,
        dst: &DeviceTensorId,
        src: &DeviceTensorId,
        axis_starts: &[usize],
        max_unaliased_refs: usize,
    ) -> AuthorResult<()> {
        Ok(self
            .backend
            .write_slice_unpublished(dst, src, axis_starts, max_unaliased_refs)?)
    }

    pub fn copy_device_bytes(
        &mut self,
        dst: &DeviceTensorId,
        dst_offset: usize,
        src: &DeviceTensorId,
        src_offset: usize,
        len_bytes: usize,
    ) -> AuthorResult<()> {
        Ok(self
            .backend
            .copy_device_bytes(dst, dst_offset, src, src_offset, len_bytes)?)
    }

    pub fn abort_state(
        &mut self,
        slot_id: StateSlotId,
        tentative_outputs: &[DeviceTensorId],
    ) -> AuthorResult<StateSlot> {
        Ok(self.backend.abort_state(slot_id, tentative_outputs)?)
    }

    pub fn drop_state(&mut self, slot_id: StateSlotId) -> AuthorResult<()> {
        Ok(self.backend.drop_state(slot_id)?)
    }

    /// Bind or rebind a [`CheckpointWeightStore`], honoring `#5332` weight invalidation on
    /// [`CudaExecBackend::bind_weight_source`] with slot-local plan and weight invalidation
    /// (`AUDIT.md` #3) so mounting a VAE or swapping a DiT LoRA / turbo overlay leaves untouched
    /// slots (e.g. VAE and text encoder) warm and resident on GPU.
    pub fn rebind_weights(&mut self, store: Arc<CheckpointWeightStore>) {
        let same = self
            .weights
            .as_ref()
            .is_some_and(|p| Arc::ptr_eq(p, &store));
        let (rev, digest, new_slot_revs, new_slot_adapter_digests) = (
            store.revision(),
            store.adapter_digest(),
            store.slot_revisions(),
            store.slot_adapter_digests(),
        );
        let cloned = Arc::clone(&store);
        let summary = if !same {
            let invalidated_plans = self.plan_cache.clear();
            self.recorded_telemetry_plans.clear();
            self.tier_floors.clear();
            self.clear_llm_prefix_cache();
            self.clear_reusable_cache();
            let inv = self.backend.bind_weight_source_slots(cloned, None);
            WeightInvalidationSummary {
                invalidated_slots: None,
                invalidated_plans,
                evicted_pinned_weights: inv.evicted_pinned_weights,
                evicted_pinned_bytes: inv.evicted_pinned_bytes,
                retained_pinned_weights: inv.retained_pinned_weights,
                retained_pinned_bytes: inv.retained_pinned_bytes,
            }
        } else if rev == self.bound_store_revision && digest == self.bound_adapter_digest {
            let empty = BTreeSet::new();
            let inv = self.backend.bind_weight_source_slots(cloned, Some(&empty));
            WeightInvalidationSummary {
                invalidated_slots: Some(empty),
                invalidated_plans: 0,
                evicted_pinned_weights: inv.evicted_pinned_weights,
                evicted_pinned_bytes: inv.evicted_pinned_bytes,
                retained_pinned_weights: inv.retained_pinned_weights,
                retained_pinned_bytes: inv.retained_pinned_bytes,
            }
        } else {
            let mut changed_slots = BTreeSet::new();
            let mut rev_changed_without_slot = false;
            if rev != self.bound_store_revision {
                let mut rev_changed = BTreeSet::new();
                for (slot, &r) in &new_slot_revs {
                    if self.bound_slot_revisions.get(slot).copied() != Some(r) {
                        rev_changed.insert(slot.clone());
                    }
                }
                for slot in self.bound_slot_revisions.keys() {
                    if !new_slot_revs.contains_key(slot) {
                        rev_changed.insert(slot.clone());
                    }
                }
                if rev_changed.is_empty() {
                    rev_changed_without_slot = true;
                } else {
                    changed_slots.extend(rev_changed);
                }
            }
            if digest != self.bound_adapter_digest {
                for (slot, d) in &new_slot_adapter_digests {
                    if self.bound_slot_adapter_digests.get(slot) != Some(d) {
                        changed_slots.insert(slot.clone());
                    }
                }
                for slot in self.bound_slot_adapter_digests.keys() {
                    if !new_slot_adapter_digests.contains_key(slot) {
                        changed_slots.insert(slot.clone());
                    }
                }
            }
            self.clear_llm_prefix_cache();
            self.clear_reusable_cache();
            if rev_changed_without_slot {
                let invalidated_plans = self.plan_cache.clear();
                self.tier_floors.clear();
                let inv = self.backend.bind_weight_source_slots(cloned, None);
                WeightInvalidationSummary {
                    invalidated_slots: None,
                    invalidated_plans,
                    evicted_pinned_weights: inv.evicted_pinned_weights,
                    evicted_pinned_bytes: inv.evicted_pinned_bytes,
                    retained_pinned_weights: inv.retained_pinned_weights,
                    retained_pinned_bytes: inv.retained_pinned_bytes,
                }
            } else {
                let evicted_plan_keys = self.plan_cache.invalidate_slots(&changed_slots);
                for k in &evicted_plan_keys {
                    self.tier_floors.remove(k);
                }
                let inv = self
                    .backend
                    .bind_weight_source_slots(cloned, Some(&changed_slots));
                WeightInvalidationSummary {
                    invalidated_slots: Some(changed_slots),
                    invalidated_plans: evicted_plan_keys.len(),
                    evicted_pinned_weights: inv.evicted_pinned_weights,
                    evicted_pinned_bytes: inv.evicted_pinned_bytes,
                    retained_pinned_weights: inv.retained_pinned_weights,
                    retained_pinned_bytes: inv.retained_pinned_bytes,
                }
            }
        };
        if summary.evicted_pinned_weights > 0 || summary.invalidated_plans > 0 {
            tracing::debug!(
                invalidated_slots = ?summary.invalidated_slots,
                invalidated_plans = summary.invalidated_plans,
                evicted_pinned_weights = summary.evicted_pinned_weights,
                evicted_pinned_bytes = summary.evicted_pinned_bytes,
                retained_pinned_weights = summary.retained_pinned_weights,
                retained_pinned_bytes = summary.retained_pinned_bytes,
                "AuthorSession::rebind_weights invalidated affected weight slots"
            );
        }
        self.bound_store_revision = rev;
        self.bound_slot_revisions = new_slot_revs;
        self.bound_adapter_digest = digest;
        self.bound_slot_adapter_digests = new_slot_adapter_digests;
        self.last_weight_invalidation = summary;
        self.weights = Some(store);
    }

    pub fn set_adapters(&mut self, overlay: impl Into<AdapterOverlay>) -> AuthorResult<u64> {
        let store = self.require_store("set_adapters")?;
        let digest = store.set_adapters(overlay)?;
        self.rebind_weights(store);
        Ok(digest)
    }

    /// Atomically replace the entire named adapter stack (`CheckpointWeightStore::set_adapter_stack`).
    /// On validation or prebake failure, rolls back to the exact previous stack and keeps backend
    /// bindings synchronized with the restored store state.
    pub fn set_adapter_stack(
        &mut self,
        stack: Vec<(String, AdapterOverlay)>,
    ) -> AuthorResult<u64> {
        self.set_adapter_stack_with_dim0_slices(stack, None)
    }

    /// Atomically replace the named adapter stack together with optional dim-0 slice overrides on a
    /// companion weight slot (`CheckpointWeightStore::set_adapter_stack_with_dim0_slices`).
    pub fn set_adapter_stack_with_dim0_slices(
        &mut self,
        stack: Vec<(String, AdapterOverlay)>,
        slot_slices: Option<(&str, &str, Option<&HostTensor>)>,
    ) -> AuthorResult<u64> {
        let store = self.require_store("set_adapter_stack_with_dim0_slices")?;
        let res = store.set_adapter_stack_with_dim0_slices(stack, slot_slices);
        self.rebind_weights(store);
        res
    }

    pub fn push_adapter(
        &mut self,
        name: impl Into<String>,
        overlay: impl Into<AdapterOverlay>,
    ) -> AuthorResult<u64> {
        let store = self.require_store("push_adapter")?;
        let digest = store.push_adapter(name, overlay)?;
        self.rebind_weights(store);
        Ok(digest)
    }

    pub fn remove_adapter(&mut self, name: &str) -> AuthorResult<(bool, u64)> {
        let store = self.require_store("remove_adapter")?;
        let res = store.remove_adapter(name);
        self.rebind_weights(store);
        Ok(res)
    }

    /// Drain in-flight work and release ephemeral arena and staging buffers (also evicts pinned weights).
    pub fn drain_ephemeral(&mut self) {
        self.clear_llm_prefix_cache();
        self.clear_reusable_cache();
        self.tier_floors.clear();
        self.backend.drain_and_release_ephemeral();
    }

    /// Drain in-flight work and release ephemeral arena/staging buffers while keeping shared
    /// immutable pinned weights warm (`cr-434` §6 rule 6).
    pub fn drain_ephemeral_keep_pinned(&mut self) {
        self.backend.drain_ephemeral_keep_pinned();
    }

    /// Settle a healthy completed request while preserving pinned weights, the high-water CUDA
    /// arena, and captured CUDA Graphs whenever VRAM headroom allows (otherwise drains ephemeral
    /// buffers identically to [`Self::drain_ephemeral_keep_pinned`]).
    pub fn settle_request_keep_warm(&mut self) {
        self.backend.settle_request_keep_warm();
    }

    fn require_store(&self, op: &str) -> AuthorResult<Arc<CheckpointWeightStore>> {
        self.weights
            .as_ref()
            .map(Arc::clone)
            .ok_or_else(|| AuthorError::InvalidOp {
                op: format!("AuthorSession::{op}"),
                detail: "no CheckpointWeightStore bound".into(),
            })
    }

    fn sync_store_if_mutated(&mut self) {
        if let Some(store) = self.weights.as_ref()
            && (store.adapter_digest() != self.bound_adapter_digest
                || store.revision() != self.bound_store_revision)
        {
            let store = Arc::clone(store);
            self.rebind_weights(store);
        }
    }

    fn resolve_compiled(
        &mut self,
        graph: &OpGraph,
    ) -> AuthorResult<(Arc<CompiledForward>, bool, ExecutableKey)> {
        if self.spec.is_cancelled() {
            return Err(AuthorError::Cancelled);
        }
        self.sync_store_if_mutated();
        let target = self.target();
        let key = ExecutableKey::new(graph.fingerprint, &self.spec.hw_budget, target);
        if let Some(hit) = self.plan_cache.get(&key) {
            self.plan_cache_hits = self.plan_cache_hits.saturating_add(1);
            Ok((hit, true, key))
        } else {
            let ladder = compile_plan_for(graph, &self.backend, &self.spec.hw_budget)?;
            let c = Arc::new(CompiledForward {
                used_slots: graph_used_slots(graph),
                graph: graph.clone(),
                ladder,
                target,
            });
            self.plan_cache.insert(key.clone(), Arc::clone(&c));
            self.plan_cache_misses = self.plan_cache_misses.saturating_add(1);
            Ok((c, false, key))
        }
    }

    fn query_free_vram_bytes(&self) -> Option<u64> {
        #[cfg(test)]
        if let Some(ov) = self.test_free_vram_override {
            return Some(ov);
        }
        self.backend
            .engine()
            .mem_info()
            .map(|(used, total)| total.saturating_sub(used))
    }

    fn resolve_start_tier(&self, key: &ExecutableKey, ladder: &PlanLadder) -> (usize, Option<u64>) {
        let cur_free = self.query_free_vram_bytes();
        let Some(&floor) = self.tier_floors.get(key) else {
            return (0, cur_free);
        };
        if floor.tier == 0 {
            return (0, cur_free);
        }
        let should_retry_higher = match (floor.free_vram_at_step_down, cur_free) {
            (Some(prev_free), Some(now_free)) => {
                let tier0_peak = ladder
                    .plans
                    .first()
                    .map_or(0, |t| t.peak_total_vram_bytes);
                let floor_peak = ladder
                    .plans
                    .get(floor.tier)
                    .map_or(0, |t| t.peak_total_vram_bytes);
                let needed_gain = tier0_peak
                    .saturating_sub(floor_peak)
                    .max(TIER_FLOOR_RETRY_HYSTERESIS_BYTES);
                now_free >= prev_free.saturating_add(needed_gain)
            }
            (None, Some(_)) => true,
            _ => false,
        };
        if should_retry_higher {
            (0, cur_free)
        } else {
            (floor.tier, cur_free)
        }
    }

    fn update_tier_floor(&mut self, key: ExecutableKey, winning_tier: usize, cur_free: Option<u64>) {
        if winning_tier == 0 {
            self.tier_floors.remove(&key);
        } else {
            let now_free = self.query_free_vram_bytes().or(cur_free);
            self.tier_floors.insert(
                key,
                TierFloor {
                    tier: winning_tier,
                    free_vram_at_step_down: now_free,
                },
            );
        }
    }

    /// Compile (or reuse cached) executable by recorded [`GraphFingerprint`] + discrete grant
    /// buckets + target, then execute through [`OomStepDownRunner`].
    pub fn execute_graph(
        &mut self,
        graph: &OpGraph,
        inputs: &BTreeMap<ValId, Vec<u8>>,
    ) -> AuthorResult<(ExecOutput, ExecReceipt)> {
        let (compiled, cache_hit, key) = self.resolve_compiled(graph)?;
        let (start_tier, cur_free) = self.resolve_start_tier(&key, &compiled.ladder);
        let (exec_out, step_down) = OomStepDownRunner::run_from_tier(
            &compiled.graph,
            &compiled.ladder,
            start_tier,
            &mut self.backend,
            inputs,
        )?;
        self.update_tier_floor(key, step_down.winning_tier_index, cur_free);
        self.record_plan_telemetry(&compiled, step_down.winning_mode);
        let st = self.backend.stats();
        let receipt = ExecReceipt {
            graph_fingerprint: compiled.graph.fingerprint,
            winning_mode: step_down.winning_mode,
            step_downs: step_down.step_downs,
            allocations_during_run: exec_out.allocations_during_run,
            pinned_bytes_uploaded_last_run: st.pinned_bytes_uploaded_last_run,
            streamed_bytes_h2d_last_run: st.streamed_bytes_h2d_last_run,
            cache_hit,
            step_down,
        };
        Ok((exec_out, receipt))
    }

    /// Compile (or reuse cached) executable by recorded [`GraphFingerprint`] + discrete grant
    /// buckets + target, then execute with mixed host/device [`ExecInput`]s and
    /// [`ExecOutputBinding`]s through the single shared [`OomStepDownRunner::run_with_bindings`]
    /// (preserving CUDA Graph capture/replay, per-block streaming CUDA graphlets, zero host
    /// round-trips, and OOM step-down recovery).
    pub fn execute_graph_with_bindings(
        &mut self,
        graph: &OpGraph,
        inputs: &BTreeMap<ValId, ExecInput<'_>>,
        output_bindings: &BTreeMap<ValId, ExecOutputBinding>,
    ) -> AuthorResult<(BoundExecOutput, ExecReceipt)> {
        self.execute_graph_with_bindings_capture(graph, inputs, output_bindings, true)
    }

    /// Like [`Self::execute_graph_with_bindings`], with explicit `allow_graph_capture` control
    /// (e.g. `false` for one-shot large LLM prompt prefills `seq > 8` so they run unified eager
    /// fusion without paying futile whole-graph capture overhead, while `M <= 8` decode/verify
    /// keeps full CUDA Graph capture and replay).
    pub(crate) fn execute_graph_with_bindings_capture(
        &mut self,
        graph: &OpGraph,
        inputs: &BTreeMap<ValId, ExecInput<'_>>,
        output_bindings: &BTreeMap<ValId, ExecOutputBinding>,
        allow_graph_capture: bool,
    ) -> AuthorResult<(BoundExecOutput, ExecReceipt)> {
        let (compiled, cache_hit, key) = self.resolve_compiled(graph)?;
        let (start_tier, cur_free) = self.resolve_start_tier(&key, &compiled.ladder);
        let (bound_out, step_down) = OomStepDownRunner::new()
            .with_graph_capture(allow_graph_capture)
            .run_bound_from_tier(
                &compiled.graph,
                &compiled.ladder,
                start_tier,
                &mut self.backend,
                inputs,
                output_bindings,
            )?;
        self.update_tier_floor(key, step_down.winning_tier_index, cur_free);
        self.record_plan_telemetry(&compiled, step_down.winning_mode);
        let st = self.backend.stats();
        let receipt = ExecReceipt {
            graph_fingerprint: compiled.graph.fingerprint,
            winning_mode: step_down.winning_mode,
            step_downs: step_down.step_downs,
            allocations_during_run: bound_out.allocations_during_run,
            pinned_bytes_uploaded_last_run: st.pinned_bytes_uploaded_last_run,
            streamed_bytes_h2d_last_run: st.streamed_bytes_h2d_last_run,
            cache_hit,
            step_down,
        };
        Ok((bound_out, receipt))
    }

    /// Zero-allocation warm CUDA Graph single-token decode fast path: replays the exact last
    /// captured single-output plan directly without rebuilding `BTreeMap` bindings, re-cloning
    /// `DeviceTensorId`s, or touching the LRU plan cache (`cr-445`).
    pub(crate) fn try_replay_warm_decode_graph(
        &mut self,
        fingerprint: GraphFingerprint,
        host_inputs: &[&[u8]],
        direct_handles: &[&DeviceTensorId],
        recurrent_in_handles: &[&DeviceTensorId],
        recurrent_out_handles: &[&DeviceTensorId],
    ) -> AuthorResult<Option<Vec<u8>>> {
        if self.spec.is_cancelled() {
            return Err(AuthorError::Cancelled);
        }
        self.sync_store_if_mutated();
        let out = self.backend.try_replay_warm_decode_graph(
            fingerprint,
            host_inputs,
            direct_handles,
            recurrent_in_handles,
            recurrent_out_handles,
        )?;
        if out.is_some() {
            self.plan_cache_hits = self.plan_cache_hits.saturating_add(1);
        }
        Ok(out)
    }
}

impl Drop for AuthorSession {
    fn drop(&mut self) {
        self.clear_llm_prefix_cache();
        self.clear_reusable_cache();
    }
}

impl ComputeHost for AuthorSession {
    fn request_spec(&self) -> &RequestSpec {
        &self.spec
    }

    fn next_child_id(&mut self) -> u64 {
        let id = self.next_child_seq;
        self.next_child_seq = self.next_child_seq.saturating_add(1);
        id
    }

    fn run_graph(
        &mut self,
        graph: &OpGraph,
        inputs: &BTreeMap<ValId, Vec<u8>>,
    ) -> AuthorResult<ComputeOutcome> {
        let (exec, receipt) = self.execute_graph(graph, inputs)?;
        Ok(ComputeOutcome {
            exec,
            step_down: receipt.step_down,
            graph_fingerprint: receipt.graph_fingerprint,
            cache_hit: receipt.cache_hit,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::future::{Future, IntoFuture};
    use std::task::{Context, Poll, Waker};

    use super::*;
    use crate::SmArch;
    use crate::author::facade::{SessionRequestHost, with_request};
    use crate::author::{HostTensor, OperationId};

    fn ready<F: IntoFuture>(f: F) -> F::Output {
        let mut f = std::pin::pin!(f.into_future());
        match f.as_mut().poll(&mut Context::from_waker(Waker::noop())) {
            Poll::Ready(x) => x,
            Poll::Pending => panic!("unexpected suspension in synchronous CPU control"),
        }
    }

    fn make_spec(i: u64, bandwidth: f64, steps: usize) -> RequestSpec {
        let budget = HardwareBudget {
            usable_vram_bytes: 64 * 1024 * 1024,
            vram_cap_bytes: None,
            pcie_h2d_gbps: bandwidth,
            steps,
            block_compute_ms_hint: 1.0,
        };
        RequestSpec::new(i, OperationId::new("test", "advance"), budget)
    }

    #[test]
    fn bandwidth_drift_and_step_changes_do_not_explode_plan_cache_and_lru_caps_entries() {
        let run = |drift: f64| {
            let mut s = AuthorSession::new(Engine::cpu(SmArch::Sm120), make_spec(1, 25.0, 2));
            s.rebind_weights(Arc::new(CheckpointWeightStore::new()));
            for i in 1..=64 {
                s.set_request_spec(make_spec(i, 25.0 + i as f64 * drift, (i as usize) + 1));
                let mut h = SessionRequestHost::new(&mut s);
                with_request(&mut h, |r| {
                    let x = ready(r.import(HostTensor::from_f32(&[1.0], [1]).unwrap())).unwrap();
                    let mut slot = ready(r.state(x)).unwrap();
                    ready(r.advance(&mut slot, &(), |ops, t, ()| ops.scale(t, 1.0))).unwrap();
                });
            }
            s.cached_plan_count()
        };
        let fixed = run(0.0);
        let drift = run(0.000_001);
        assert_eq!(fixed, 1);
        assert_eq!(
            drift, fixed,
            "tiny bandwidth drift and varying steps must not create one retained plan per request"
        );

        // Verify LRU entry bound caps distinct graphs strictly at `max_entries`.
        let mut s = AuthorSession::new(Engine::cpu(SmArch::Sm120), make_spec(1, 25.0, 1));
        s.set_plan_cache_limits(3, DEFAULT_PLAN_CACHE_MAX_BYTES);
        s.rebind_weights(Arc::new(CheckpointWeightStore::new()));
        for scale in [1.0_f32, 2.0, 3.0, 4.0, 5.0] {
            let mut h = SessionRequestHost::new(&mut s);
            with_request(&mut h, |r| {
                let x = ready(r.import(HostTensor::from_f32(&[1.0], [1]).unwrap())).unwrap();
                let _ = ready(r.compute(&x, |ops, t| ops.scale(t, scale))).unwrap();
            });
        }
        assert_eq!(s.cached_plan_count(), 3);
        assert!(s.cached_plan_bytes() <= DEFAULT_PLAN_CACHE_MAX_BYTES);
    }

    #[test]
    fn tier_floor_retries_higher_tier_once_free_vram_grows() {
        use crate::exec::planner::CompiledPlan;
        let mut s = AuthorSession::new(Engine::cpu(SmArch::Sm120), make_spec(1, 25.0, 2));
        let fp = crate::exec::GraphFingerprint([7u64; 4]);
        let key = ExecutableKey::new(fp, &s.spec.hw_budget, s.target());
        let mk_tier = |peak_total_vram_bytes: u64, mode: ResidencyMode| CompiledPlan {
            graph_fingerprint: fp,
            target: ExecTarget::CpuRef,
            residency_mode: mode,
            arena: crate::exec::ArenaLayout {
                base_va: 0,
                align_bytes: 256,
                target: ExecTarget::CpuRef,
                kernel_choices: Vec::new(),
                value_slices: BTreeMap::new(),
                workspace_slices: BTreeMap::new(),
                peak_activation_bytes: 0,
                peak_workspace_bytes: 0,
                total_arena_bytes: 0,
                vmm_window_bytes: 0,
            },
            vmm_reservations: Vec::new(),
            bytes_moved_per_step: 0,
            warm_request_bytes_moved: 0,
            estimated_transfer_stall_ms: 0.0,
            peak_total_vram_bytes,
            quant_act_scratch_bytes: 0,
            pinned_prefix_blocks: 0,
            ring_slots: 0,
            ulysses_plan: None,
            schedule: Vec::new(),
            segment_opts: Vec::new(),
        };
        let ladder = PlanLadder {
            graph_fingerprint: fp,
            effective_cap_bytes: 4 * 1024 * 1024 * 1024,
            plans: vec![
                mk_tier(4 * 1024 * 1024 * 1024, ResidencyMode::FullResident),
                mk_tier(3 * 1024 * 1024 * 1024, ResidencyMode::SingleSlot),
            ],
            min_floor_bytes: 3 * 1024 * 1024 * 1024,
        };

        s.test_free_vram_override = Some(2 * 1024 * 1024 * 1024);
        s.update_tier_floor(key.clone(), 1, s.test_free_vram_override);
        assert_eq!(s.resolve_start_tier(&key, &ladder).0, 1);

        s.test_free_vram_override = Some(2 * 1024 * 1024 * 1024 + 32 * 1024 * 1024);
        assert_eq!(s.resolve_start_tier(&key, &ladder).0, 1);

        s.test_free_vram_override = Some(3 * 1024 * 1024 * 1024);
        assert_eq!(s.resolve_start_tier(&key, &ladder).0, 0);

        s.update_tier_floor(key.clone(), 0, s.test_free_vram_override);
        assert!(!s.tier_floors.contains_key(&key));
    }
}
