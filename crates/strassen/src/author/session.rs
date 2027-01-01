//! Host-owned execution session (`AuthorSession`), opaque compiled executable
//! (`CompiledForward`), and read-only execution receipt (`ExecReceipt`) (`cr-432`, `cr-434` §9).
//!
//! Ordinary model code NEVER constructs an `AuthorSession` or touches `CudaExecBackend` or
//! `HardwareBudget` — workers own `AuthorSession` behind [`crate::author::Request`] and
//! [`ComputeHost`], keyed strictly by structural [`GraphFingerprint`] + discrete quantized VRAM
//! buckets + target under a bounded LRU plan cache.
//!
//! Strictly `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};

use crate::HostTensor;
use crate::author::llm::{
    AUTO_DRAFT_MIN_VRAM_HEADROOM_BYTES, CachedPrefixEntry, Drafted, LlmPrefixCache, LlmPrefixQuery,
    LmBucketKey, LmRoomKey, ModelState, RecordedLmGraph, SavedLater,
};
use crate::author::net::{AuthorError, AuthorResult};
use crate::author::pipeline::{
    ComputeHost, ComputeOutcome, RequestSpec, compile_plan_for_with_policy,
};
use crate::author::saved_chats::{self, Chat, Left};
use crate::author::weights::{AdapterOverlay, CheckpointWeightStore};
use crate::exec::copies_ahead;
use crate::exec::cuda_backend::attention::{build_plans, cached_attentions};
use crate::exec::cuda_backend::{ChangedWeights, CudaExecBackend, LiveBackendConfig, LiveBackendStats, step_bytes};
use crate::exec::expert_slots::{ExpertFit, ExpertFitted, ExpertLayer, ExpertLimits, Reads, SlotLayers};
use crate::exec::executor::{
    ExecBackend, ExecError, ExecOutput, Fit, OomStepDownRunner, StepDownReceipt, planned_tensors, read_where_they_lie, surviving_bytes,
    tensors_of,
};
use crate::exec::graph::{GraphFingerprint, OpGraph, TensorDesc, ValId};
use crate::exec::finer::{self, Pieces, RightFor};
use crate::exec::kernels::{ExecTarget, PlanError};
use crate::exec::planner::{
    CompiledPlan, HardwareBudget, PlanLadder, PlanSearchPolicy, ResidencyMode, VMM_PAGE_GRANULARITY_BYTES,
    resident_step_bytes,
};
use crate::exec::tensor_store::{
    BoundExecOutput, DeviceTensorId, DeviceTensorStore, ExecInput, ExecOutputBinding, InRam,
    SliceUndoRegion, StateSlot, StateSlotId,
};
use crate::engine::Engine;
use crate::telemetry;

/// Default maximum compiled plans retained in [`AuthorSession`]'s bounded LRU cache.
/// Sized at `256` so per-block 32-layer DiT pipelines (prefix + step + VAE + VLM, ~70–100 graphs)
/// stay warm across consecutive requests without self-evicting (`cr-612`).
pub const DEFAULT_PLAN_CACHE_MAX_ENTRIES: usize = 256;
/// Default maximum estimated host metadata bytes retained in [`AuthorSession`]'s plan cache
/// (128 MiB — keeps Rank-0 / single-GPU multi-phase plans such as 50-block Dense DiT + 50-block
/// Sparse DiT + 36-block Video VAE + Audio VAE simultaneously warm across clip lengths without
/// thrashing ~2.5–3.2 s of CPU plan recompilation on every warm 8-step video, `cr-469` Phase 2).
pub const DEFAULT_PLAN_CACHE_MAX_BYTES: usize = 128 * 1024 * 1024;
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
    pub(crate) ladder: PlanLadder,
    pub(crate) used_slots: BTreeSet<String>,
    target: TargetInfo,
    right_for: RightFor,
}

/// Bytes of the tensors on the card that a step needn't have there beside it.
#[derive(Clone, Copy, Debug, Default)]
struct StepsOwn {
    /// In its plans themselves.
    planned: u64,
    /// Read nowhere but in its arena, so they can leave for RAM and are copied from there at its start, or not read by it at all.
    /// None where the step's values may not wait in RAM.
    leaving: Option<u64>,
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
        self.ladder.graph.fingerprint
    }
    #[inline]
    pub fn target(&self) -> TargetInfo {
        self.target
    }
    #[inline]
    pub fn primary_mode(&self) -> Option<ResidencyMode> {
        self.ladder.primary().ok().map(|p| p.residency_mode)
    }
    pub fn input_names(&self) -> Vec<&str> {
        self.ladder.graph
            .inputs
            .iter()
            .filter_map(|id| self.ladder.graph.values.get(id.index()).map(|v| v.name.as_str()))
            .collect()
    }
    pub fn output_descs(&self) -> Vec<&TensorDesc> {
        self.ladder.graph
            .outputs
            .iter()
            .filter_map(|id| self.ladder.graph.value_desc(*id))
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

/// Structural executable cache key (`cr-434` §6, `cr-444` Standards #2): keyed strictly by
/// recorded [`GraphFingerprint`], discrete quantized VRAM buckets, and execution target.
/// Deliberately omits `steps`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct ExecutableKey {
    fingerprint: GraphFingerprint,
    usable_vram_bucket: u64,
    vram_cap_bucket: Option<u64>,
    streaming_threshold: Option<u64>,
    target: TargetInfo,
}

impl ExecutableKey {
    fn new(
        fingerprint: GraphFingerprint,
        b: &HardwareBudget,
        streaming_threshold: Option<u64>,
        target: TargetInfo,
    ) -> Self {
        Self {
            fingerprint,
            usable_vram_bucket: bucket_vram_bytes(b.usable_vram_bytes),
            vram_cap_bucket: b.vram_cap_bytes.map(bucket_vram_bytes),
            streaming_threshold,
            target,
        }
    }
}

fn estimate_compiled_bytes(compiled: &CompiledForward) -> usize {
    let graph = &compiled.ladder.graph;
    // The graph, its layout and the plan that runs, which has a layout too.
    let bytes = graph.nodes.len().saturating_mul(256 + 192 + 2 * (64 + 128))
        + graph.values.len().saturating_mul(128 + 2 * 64)
        + graph.blocks.len().saturating_mul(256)
        + graph.pinned_weights.len().saturating_mul(96);
    bytes.max(1024)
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

/// The room for a language model's draft head beside the target's steps.
struct DraftHead {
    /// The last two steps `bytes` was counted for, `None` if the head's can't be planned; and the most it was with the
    /// head's state.
    steps: Option<(GraphFingerprint, GraphFingerprint)>,
    bytes: Option<u64>,
    most_bytes: u64,
    /// The weights that only the head reads, and how much of `bytes` stands for what they round up to. Once they're on the
    /// card that is off its room already.
    weights: Vec<(String, String)>,
    rounding: u64,
    /// How long the target's last step copied blocks without that room and with it, in times of computing with them all.
    /// `None` if the head didn't fit. And the room there was for all.
    copying: Option<[f64; 2]>,
    room_bytes: u64,
}

/// How many times as long as computing with a block it takes to copy one: 10 ms against 0.15 for a 4-bit 27B on an
/// RTX 5090 (cr-527).
const COPY_TO_COMPUTE: f64 = 65.0;

impl DraftHead {
    /// What a round costs in undrafted steps that costs `on_card` while nothing is copied. `None` if it's more, or if blocks
    /// would be copied only for it.
    fn cost(&self, on_card: f64) -> Option<f64> {
        let [without, with] = self.copying?;
        let copies_for_it = without == 0.0 && with > 0.0;
        Some((on_card + with) / (1.0 + without)).filter(|&cost| cost <= on_card && !copies_for_it)
    }
}

impl Default for DraftHead {
    fn default() -> Self {
        Self { steps: None, bytes: None, most_bytes: 0, weights: Vec::new(), rounding: 0, copying: Some([0.0; 2]), room_bytes: 0 }
    }
}

/// How a graph runs that reads or makes something large where it lies ([`OpGraph::beside`], [`OpGraph::travels`]), until the
/// request ends.
#[derive(Clone)]
struct Ways {
    /// The graph with all of that on the card for the whole run, and whether it runs so.
    on_card: Arc<OpGraph>,
    stays: bool,
    /// As it runs otherwise.
    with_less: Arc<OpGraph>,
    /// The tensors beside its plan then, or 0 if some were in RAM and nobody counted.
    kept: u64,
}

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
    bound_weight_adapter_digests: BTreeMap<(String, String), [u8; 32]>,
    last_weight_invalidation: WeightInvalidationSummary,
    plan_cache: BoundedPlanCache,
    /// How each graph's last run fitted.
    fits: HashMap<ExecutableKey, Fit>,
    /// How much less room the card had for this request's steps of a graph than was counted, where that wasn't enough for its
    /// smallest plan.
    miscounted: HashMap<GraphFingerprint, u64>,
    /// This request's graphs that have [`Ways`].
    ways: HashMap<GraphFingerprint, Ways>,
    /// Whether this request's steps may go in parts of the picture's rows (`MemoryPhase::MayGoInParts`).
    pub(super) may_go_in_parts: bool,
    /// Whether the tensors of all running requests stay on the card beside the last step.
    running_fit: bool,
    draft_head: DraftHead,
    #[cfg(test)]
    test_same_cuda_device_override: Option<bool>,
    /// Chooses experts for a card that holds so much, without one. The graphs keep all.
    #[cfg(test)]
    pub(crate) card_to_fit: Option<u64>,
    plan_cache_hits: u64,
    plan_cache_misses: u64,
    pub(super) llm_prefix_cache: LlmPrefixCache,
    saved_later: Vec<SavedLater>,
    recorded_lm_graphs: HashMap<LmBucketKey, Arc<RecordedLmGraph>>,
    pub(crate) expert_fit: ExpertFit,
    /// How many tokens a conversation can have here, by the model that reads it (`llm::room_of`).
    lm_rooms: HashMap<LmRoomKey, (usize, bool)>,
    executed_kernels: BTreeSet<String>,
    recorded_telemetry_plans: HashSet<(GraphFingerprint, ResidencyMode)>,
    peak_plan_vram_bytes: u64,
    /// The last step that wasn't a draft head's, and what it held for activations and streamed weights.
    last_step: u64,
    last_step_bytes: u64,
    /// What the smallest plan of a language model's last step takes, without its state; nothing where experts make way.
    least_bytes: u64,
    /// The room there was for that step. Its draft head's steps go by it too.
    step_room: Option<u64>,
    /// The room in which [`Self::bring_back`] failed all the same, so that it isn't tried again before there's more.
    refused_state_room: Option<u64>,
    /// What the last step refused by [`Self::keep_loaded_weights`] needed beside the weights on the device.
    lacked_room_bytes: Option<u64>,
    /// Whether the target's last step was to keep room for a draft head, and no other chat had that room.
    keeps_room: bool,
    /// Whether a prompt ends with a language model's step or with the one after it. Then the answer's steps come.
    pub(super) ends_prompt: bool,
    /// Strict leaf lock: never acquire `AuthorSession`/`DeviceTensorStore` locks while held.
    reusable_cache: Arc<Mutex<BoundedReusableCache>>,
    reusable_cache_hits: u64,
    reusable_cache_misses: u64,
    next_child_seq: u64,
    /// Optional out-of-band live VRAM cap controller.
    vram_cap_controller: Option<Arc<crate::yield_gate::LiveVramCapController>>,
    /// Last `LiveVramCapController::committed_epoch()` synchronized onto this session.
    last_synced_vram_cap_epoch: u64,
}

/// Exclusive borrow of the calling session during a nested text encode. An opaque
/// capability keeps device and allocator decisions inside Strassen.
#[doc(hidden)]
pub struct EncoderParent<'a>(pub(super) &'a mut AuthorSession);

impl EncoderParent<'_> {
    pub fn budget(&self) -> HardwareBudget {
        self.0.spec.hw_budget
    }

    pub fn cancellation(&self) -> super::CancelToken {
        self.0.spec.cancel_token()
    }

    /// Returns `true` when the caller and `engine` execute on the same live CUDA device.
    pub fn same_cuda_device(&self, engine: &Engine) -> bool {
        self.0.same_cuda_device_engine(engine)
    }

    /// Bytes of live caller-owned device tensors that cannot be evicted by ephemeral drains.
    pub fn live_tensor_bytes(&self) -> u64 {
        self.0.tensor_store().resident_tensor_bytes()
    }

    /// Leave space for the caller's own previously resident working set on return.
    pub fn resume_headroom(&self) -> u64 {
        self.budget()
            .effective_cap_bytes()
            .saturating_sub(self.0.backend.resident_pinned_bytes())
            .saturating_sub(self.0.backend.allocated_arena_bytes() as u64)
            .saturating_sub(self.0.backend.allocated_non_arena_scratch_bytes())
            .saturating_sub(self.0.tensor_store().resident_tensor_bytes())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct EncoderPressureInputs {
    same_cuda_device: bool,
    peak_bytes: u64,
    encoder_resident_bytes: u64,
    live_tensor_bytes: u64,
    parent_pinned_bytes: u64,
    parent_arena_bytes: u64,
    parent_non_arena_scratch_bytes: u64,
    parent_has_captured_graphs: bool,
    parent_has_prefix_cache: bool,
    effective_grant_bytes: u64,
    free_vram_bytes: Option<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EncoderDrainAction {
    None,
    DrainKeepPinned { shortfall: u64 },
    DrainAll { shortfall: u64 },
}

/// Pure pressure decision for nested text-encoder admission against a locked parent session.
fn decide_encoder_pressure(inputs: EncoderPressureInputs) -> EncoderDrainAction {
    if !inputs.same_cuda_device {
        return EncoderDrainAction::None;
    }
    let ephemeral = inputs
        .parent_arena_bytes
        .saturating_add(inputs.parent_non_arena_scratch_bytes);
    let has_reclaimable = inputs.parent_pinned_bytes > 0
        || ephemeral > 0
        || inputs.parent_has_captured_graphs
        || inputs.parent_has_prefix_cache;
    if !has_reclaimable {
        return EncoderDrainAction::None;
    }
    let grant_gap = inputs
        .peak_bytes
        .max(inputs.encoder_resident_bytes)
        .saturating_add(inputs.live_tensor_bytes)
        .saturating_add(inputs.parent_pinned_bytes)
        .saturating_add(ephemeral)
        .saturating_sub(inputs.effective_grant_bytes);
    let device_gap = inputs.free_vram_bytes.map_or(0, |free| {
        inputs
            .peak_bytes
            .saturating_sub(inputs.encoder_resident_bytes)
            .saturating_sub(free)
    });
    let shortfall = grant_gap.max(device_gap);
    if shortfall == 0 {
        return EncoderDrainAction::None;
    }
    if shortfall <= ephemeral
        || (inputs.parent_pinned_bytes == 0 && !inputs.parent_has_prefix_cache)
    {
        EncoderDrainAction::DrainKeepPinned { shortfall }
    } else {
        EncoderDrainAction::DrainAll { shortfall }
    }
}

/// Post-drain verification after [`EncoderDrainAction::DrainKeepPinned`]: escalate immediately
/// to a full `parent.drain_ephemeral()` if physical free VRAM is still short while `parent`
/// still holds reclaimable pinned weights or cached prefix tensors.
fn should_escalate_after_keep_pinned_drain(
    peak_bytes: u64,
    encoder_resident_bytes: u64,
    post_drain_free_vram_bytes: Option<u64>,
    parent_has_remaining_reclaimable: bool,
) -> bool {
    parent_has_remaining_reclaimable
        && post_drain_free_vram_bytes
            .is_some_and(|free| peak_bytes.saturating_sub(encoder_resident_bytes) > free)
}

impl AuthorSession {
    /// Borrow this session as an opaque [`EncoderParent`] capability for a nested text encode.
    #[doc(hidden)]
    pub fn encoder_parent(&mut self) -> EncoderParent<'_> {
        EncoderParent(self)
    }

    fn same_cuda_device_engine(&self, other: &Engine) -> bool {
        #[cfg(test)]
        if let Some(ov) = self.test_same_cuda_device_override {
            return ov;
        }
        let self_engine = self.backend.engine();
        self_engine.is_cuda()
            && other.is_cuda()
            && self_engine.device_ordinal() == other.device_ordinal()
    }

    pub(crate) fn has_reclaimable_storage(&self) -> bool {
        self.backend.has_reclaimable_storage() || !self.llm_prefix_cache.is_empty()
    }

    fn make_room_for_encoder(&self, parent: &mut Self, peak: u64) {
        let engine = self.backend.engine();
        let same_cuda_device = self.same_cuda_device_engine(parent.backend.engine());
        let pinned = parent.backend.resident_pinned_bytes();
        let arena = parent.backend.allocated_arena_bytes() as u64;
        let non_arena_scratch = parent.backend.allocated_non_arena_scratch_bytes();
        let captured_graphs = parent.backend.has_cached_captured_graphs();
        let has_prefix_cache = !parent.llm_prefix_cache.is_empty();
        let resident = self
            .backend
            .resident_pinned_bytes()
            .saturating_add(self.backend.allocated_arena_bytes() as u64);
        let parent_live = parent.tensor_store().resident_tensor_bytes();
        let live = parent_live.saturating_add(self.tensor_store().resident_tensor_bytes());
        // `self.spec.hw_budget` already reserves `parent_live` in `encode_scoped`; add
        // `parent_live` back when deriving the combined `(self + parent)` device grant so
        // `parent_live` is accounted once rather than twice.
        let grant = self
            .spec
            .hw_budget
            .effective_cap_bytes()
            .saturating_add(parent_live)
            .min(parent.spec.hw_budget.effective_cap_bytes());
        let free_vram = if same_cuda_device {
            self.query_free_vram_bytes()
        } else {
            None
        };
        let action = decide_encoder_pressure(EncoderPressureInputs {
            same_cuda_device,
            peak_bytes: peak,
            encoder_resident_bytes: resident,
            live_tensor_bytes: live,
            parent_pinned_bytes: pinned,
            parent_arena_bytes: arena,
            parent_non_arena_scratch_bytes: non_arena_scratch,
            parent_has_captured_graphs: captured_graphs,
            parent_has_prefix_cache: has_prefix_cache,
            effective_grant_bytes: grant,
            free_vram_bytes: free_vram,
        });
        // The caller already holds this session's mutex. Its ordinary try_lock
        // reclaim hook cannot serve this nested request. Only retire idle backing.
        match action {
            EncoderDrainAction::None => return,
            EncoderDrainAction::DrainKeepPinned { shortfall } => {
                parent.drain_ephemeral_keep_pinned();
                let _ = engine.flush_pending_persistent_vram();
                let post_free = self.query_free_vram_bytes();
                let escalated = should_escalate_after_keep_pinned_drain(
                    peak,
                    resident,
                    post_free,
                    parent.backend.resident_pinned_bytes() > 0
                        || !parent.llm_prefix_cache.is_empty(),
                );
                if escalated {
                    parent.drain_ephemeral();
                    let _ = engine.flush_pending_persistent_vram();
                }
                tracing::debug!(
                    peak,
                    resident,
                    live,
                    grant,
                    shortfall,
                    escalated,
                    "native encoder plan pressure (keep-pinned)"
                );
            }
            EncoderDrainAction::DrainAll { shortfall } => {
                // First evict ONLY the shortfall of auxiliary (non-"model") pinned weights (e.g.
                // 2.57 GiB VAE on 24 GiB RTX 4090) so warm pinned DiT blocks (~17.3 GiB) stay
                // resident across warm prompts; fall back to full drain only if still short.
                let mut satisfied_partially = false;
                if parent.backend.resident_pinned_bytes() > 0 && shortfall > 0 {
                    parent.drain_ephemeral_keep_pinned();
                    let _ = engine.flush_pending_persistent_vram();
                    let free_now = self.query_free_vram_bytes().unwrap_or(0);
                    let needed_now = peak.saturating_sub(resident).saturating_sub(free_now);
                    // The parent's scratch and arenas have just left.
                    let still_short = shortfall.saturating_sub(arena.saturating_add(non_arena_scratch));
                    let evict_target = still_short.max(needed_now);
                    if evict_target < parent.backend.resident_pinned_bytes() {
                        let partial_freed = parent.evict_pinned_to_free_bytes(evict_target);
                        let _ = engine.flush_pending_persistent_vram();
                        let post_partial_free = self.query_free_vram_bytes();
                        if partial_freed > 0
                            && !should_escalate_after_keep_pinned_drain(
                                peak,
                                resident,
                                post_partial_free,
                                true,
                            )
                        {
                            satisfied_partially = true;
                            tracing::info!(
                                peak_mib = peak >> 20,
                                shortfall_mib = shortfall >> 20,
                                evicted_pinned_mib = partial_freed >> 20,
                                retained_pinned_mib = parent.backend.resident_pinned_bytes() >> 20,
                                "native encoder plan pressure satisfied via partial non-model pinned eviction"
                            );
                        }
                    }
                }
                if !satisfied_partially {
                    parent.drain_ephemeral();
                    let _ = engine.flush_pending_persistent_vram();
                }
                tracing::debug!(
                    peak,
                    resident,
                    live,
                    grant,
                    shortfall,
                    satisfied_partially,
                    "native encoder plan pressure (drain-all)"
                );
            }
        }
    }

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
            bound_weight_adapter_digests: BTreeMap::new(),
            last_weight_invalidation: WeightInvalidationSummary::default(),
            plan_cache: BoundedPlanCache::new(
                DEFAULT_PLAN_CACHE_MAX_ENTRIES,
                DEFAULT_PLAN_CACHE_MAX_BYTES,
            ),
            fits: HashMap::new(),
            miscounted: HashMap::new(),
            ways: HashMap::new(),
            may_go_in_parts: false,
            running_fit: true,
            draft_head: DraftHead::default(),
            #[cfg(test)]
            test_same_cuda_device_override: None,
            #[cfg(test)]
            card_to_fit: None,
            plan_cache_hits: 0,
            plan_cache_misses: 0,
            llm_prefix_cache: LlmPrefixCache::new(DEFAULT_LLM_PREFIX_CACHE_MAX_ENTRIES),
            saved_later: Vec::new(),
            recorded_lm_graphs: HashMap::new(),
            expert_fit: ExpertFit::default(),
            lm_rooms: HashMap::new(),
            executed_kernels: BTreeSet::new(),
            recorded_telemetry_plans: HashSet::new(),
            peak_plan_vram_bytes: 0,
            last_step: 0,
            last_step_bytes: 0,
            least_bytes: 0,
            step_room: None,
            refused_state_room: None,
            lacked_room_bytes: None,
            keeps_room: false,
            ends_prompt: false,
            reusable_cache,
            reusable_cache_hits: 0,
            reusable_cache_misses: 0,
            next_child_seq: 0,
            vram_cap_controller: None,
            last_synced_vram_cap_epoch: 0,
        }
    }

    /// Attach or replace a shared [`crate::yield_gate::LiveVramCapController`] so live
    /// `ShrinkVram` / `ExpandVram` transitions apply cleanly at step boundaries.
    pub fn set_vram_cap_controller(
        &mut self,
        controller: Option<Arc<crate::yield_gate::LiveVramCapController>>,
    ) {
        self.vram_cap_controller = controller;
    }

    /// Builder variant of [`Self::set_vram_cap_controller`].
    pub fn with_vram_cap_controller(
        mut self,
        controller: Arc<crate::yield_gate::LiveVramCapController>,
    ) -> Self {
        self.vram_cap_controller = Some(controller);
        self
    }

    /// Current live software VRAM cap configured on this session (`None` when uncapped).
    #[inline]
    pub fn applied_vram_cap_bytes(&self) -> Option<u64> {
        self.spec.hw_budget.vram_cap_bytes.filter(|&c| c > 0)
    }

    /// Authoritative live cap override from the attached [`LiveVramCapController`], if any
    /// dynamic `SetVramCap` has been delivered on it.
    #[inline]
    pub fn live_vram_cap_override(&self) -> Option<Option<u64>> {
        self.vram_cap_controller
            .as_ref()
            .and_then(|ctrl| ctrl.live_cap_override())
    }

    /// Reference to the attached [`LiveVramCapController`], if any.
    #[inline]
    pub fn vram_cap_controller(&self) -> Option<&Arc<crate::yield_gate::LiveVramCapController>> {
        self.vram_cap_controller.as_ref()
    }

    /// Lock-free check whether a live VRAM cap change awaits application or synchronization.
    #[inline]
    pub fn has_pending_live_vram_cap(&self) -> bool {
        self.vram_cap_controller.as_ref().is_some_and(|ctrl| {
            ctrl.has_pending() || ctrl.committed_epoch() != self.last_synced_vram_cap_epoch
        })
    }

    /// Apply any pending live VRAM cap request (or synchronize to a cap already committed by a
    /// sibling warm session sharing the same controller) at a safe step boundary without pausing
    /// or aborting the active session.
    pub fn apply_pending_live_vram_cap(&mut self) -> bool {
        // Steady-state fast path: read-only Acquire atomic loads, zero Arc clones.
        if !self.has_pending_live_vram_cap() {
            return false;
        }
        let Some(ctrl) = self.vram_cap_controller.as_ref().cloned() else {
            return false;
        };
        if let Some(pending) = ctrl.take_pending() {
            let (actual_vram_bytes, invalidated_graphs) = self.apply_live_vram_cap(pending.cap_bytes);
            tracing::info!(
                cap_seq = pending.cap_seq,
                cap_mib = pending.cap_bytes.map(|b| b >> 20),
                actual_mib = actual_vram_bytes >> 20,
                invalidated_graphs,
                "applied live step-boundary VRAM cap update"
            );
            let (_, committed_epoch) = ctrl.mark_applied_with_epoch(
                pending.cap_bytes,
                actual_vram_bytes,
                pending.cap_seq,
            );
            self.last_synced_vram_cap_epoch = committed_epoch;
            return true;
        }
        if let Some((epoch, committed_cap)) = ctrl.committed_cap()
            && epoch != self.last_synced_vram_cap_epoch
        {
            let cur_spec_cap = self.spec.hw_budget.vram_cap_bytes.filter(|&c| c > 0);
            let cur_oom_cap = self.backend.oom_limit_bytes().filter(|&c| c > 0);
            let expected_engine_budget = self
                .backend
                .engine()
                .expected_vram_budget_bytes(committed_cap);
            let cur_engine_budget = self.backend.engine().vram_budget_bytes();
            // On CUDA, `usable_vram_bytes` is honestly strictly less than `expected_engine_budget`
            // by safety slack / workspace reserve, so only treat `usable_vram_bytes` as stale when
            // it exceeds the new ceiling (or when `cur_engine_budget` / `cur_spec_cap` / `cur_oom_cap`
            // itself is out of date).
            let usable_exceeds_budget = expected_engine_budget > 0
                && self.spec.hw_budget.usable_vram_bytes > expected_engine_budget;
            let needs_apply = cur_spec_cap != committed_cap
                || cur_oom_cap != committed_cap
                || cur_engine_budget != expected_engine_budget
                || usable_exceeds_budget;
            if needs_apply {
                let (actual_vram_bytes, invalidated_graphs) =
                    self.apply_live_vram_cap(committed_cap);
                tracing::info!(
                    cap_mib = committed_cap.map(|b| b >> 20),
                    actual_mib = actual_vram_bytes >> 20,
                    invalidated_graphs,
                    "synchronized sibling warm session to committed live VRAM cap"
                );
            }
            self.last_synced_vram_cap_epoch = epoch;
            return needs_apply;
        }
        false
    }

    /// Apply a live VRAM cap change at a safe step boundary:
    /// - Updates `self.spec.hw_budget.vram_cap_bytes` and `usable_vram_bytes` so subsequent plans
    ///   and streaming thresholds reflect both shrinking and widening (`ExpandVram`).
    /// - Clears cached compiled plans/fits/ways when the cap changes so stale full-resident or
    ///   tight-streaming plans are never reused across regime changes.
    /// - Drains DMA ring, invalidates captured CUDA Graphs, and calls `cuDeviceGraphMemTrim` via
    ///   [`LiveExecBackend::apply_live_vram_cap_with_evict`].
    /// - Evicts idle saved chats before evicting active pinned weights, measuring shrink shortfall
    ///   against real `varena` accounted and NVML process VRAM usage and looping direct
    ///   `reclaim_idle_storage` plus fence/trim flushes while holding `&mut AuthorSession`.
    ///
    /// Returns `(actual_vram_bytes, invalidated_graphs)`.
    pub fn apply_live_vram_cap(&mut self, cap_bytes: Option<u64>) -> (u64, u64) {
        let normalized = cap_bytes.filter(|&c| c > 0);
        let prev_cap = self.spec.hw_budget.vram_cap_bytes.filter(|&c| c > 0);
        let prev_engine_budget = self.backend.engine().vram_budget_bytes();
        let expected_engine_budget = self.backend.engine().expected_vram_budget_bytes(normalized);
        let prev_usable = self.spec.hw_budget.usable_vram_bytes;
        self.spec.hw_budget.vram_cap_bytes = normalized;

        let regime_changed = prev_cap != normalized
            || prev_engine_budget != expected_engine_budget
            || (expected_engine_budget > 0 && prev_usable > expected_engine_budget);
        if regime_changed {
            let _ = self.plan_cache.clear();
            self.forget_fits();
            self.ways.clear();
            self.miscounted.clear();
        }

        // Invalidate graphs, drain DMA ring, trim graph mempool, and update engine/backend limits
        // before evicting so saved idle chats are demoted ahead of active pinned weights.
        let (invalidated_graphs, _) = self.backend.apply_live_vram_cap_with_evict(normalized, false);

        #[cfg(feature = "cuda")]
        let cuda_mgr = if self.backend.engine().is_cuda() {
            let dev = self.backend.engine().device_ordinal();
            if dev >= 0 {
                varena::GpuMemoryManager::get(dev).map(|mgr| (dev, mgr))
            } else {
                None
            }
        } else {
            None
        };

        let measure_live_used = |sess: &AuthorSession| -> u64 {
            let local_held = sess
                .backend
                .resident_pinned_bytes()
                .saturating_add(sess.backend.idle_scratch_bytes() as u64)
                .saturating_add(sess.tensor_store().resident_tensor_bytes());
            #[cfg(feature = "cuda")]
            if let Some((dev, ref mgr)) = cuda_mgr {
                let accounted = mgr.total_accounted_bytes() as u64;
                let nvml = varena::nvml_process_used_bytes(dev, std::process::id()).unwrap_or(0);
                return local_held.max(accounted).max(nvml);
            }
            local_held
        };

        // Update `usable_vram_bytes` when the cap/budget regime actually changed so `ExpandVram`
        // widens `effective_cap_bytes()` without clobbering a stricter CUDA safety-slack reserve
        // on no-op syncs.
        let eng_budget = self.backend.engine().vram_budget_bytes();
        if eng_budget > 0 && (regime_changed || self.spec.hw_budget.usable_vram_bytes == 0) {
            self.spec.hw_budget.usable_vram_bytes = eng_budget;
        }

        if let Some(cap) = normalized {
            // 1. Demote idle saved chats before touching active pinned weights.
            let excess = measure_live_used(self).saturating_sub(cap);
            if excess > 0 {
                self.leave_saved_chats(excess);
            }
            // 2. Directly evict pinned weights / idle scratch in bounded passes while holding
            //    `&mut AuthorSession`, flushing pending persistent fences and graph mempool
            //    between rounds.
            for _ in 0..3 {
                let before = measure_live_used(self);
                let rem_excess = before.saturating_sub(cap);
                if rem_excess == 0 {
                    break;
                }
                let target = usize::try_from(rem_excess).unwrap_or(usize::MAX);
                self.reclaim_idle_storage(target);
                #[cfg(feature = "cuda")]
                if let Some((_, ref mgr)) = cuda_mgr {
                    let _ = self.backend.engine().trim_device_graph_mempool();
                    let _ = mgr.sync_pending_persistent_fences();
                    let _ = mgr.trim_fast();
                }
                let after = measure_live_used(self);
                if after <= cap
                    || (after >= before
                        && self.backend.resident_pinned_bytes() == 0
                        && self.backend.idle_scratch_bytes() == 0)
                {
                    break;
                }
            }
        }

        #[cfg(feature = "cuda")]
        if let Some((dev, mgr)) = cuda_mgr {
            let cap_usize = normalized.and_then(|c| usize::try_from(c).ok());
            if let Err(err) = mgr.apply_vram_cap_and_reclaim(cap_usize) {
                tracing::warn!(
                    device = dev,
                    cap_mib = normalized.map(|c| c >> 20),
                    error = %err,
                    "varena live apply_vram_cap_and_reclaim failed"
                );
            }
            let _ = self.backend.engine().trim_device_graph_mempool();
            let _ = mgr.sync_pending_persistent_fences();
            let _ = mgr.trim_fast();

            let fresh_usable = mgr.usable_capacity_bytes() as u64;
            if fresh_usable > 0 {
                self.spec.hw_budget.usable_vram_bytes = fresh_usable;
            }
            if let Some(cap) = normalized {
                let accounted = mgr.total_accounted_bytes() as u64;
                let nvml = varena::nvml_process_used_bytes(dev, std::process::id()).unwrap_or(0);
                let still_over = accounted.max(nvml).saturating_sub(cap);
                if still_over > 0
                    && (self.backend.resident_pinned_bytes() > 0
                        || self.backend.idle_scratch_bytes() > 0)
                {
                    let target = usize::try_from(still_over).unwrap_or(usize::MAX);
                    self.reclaim_idle_storage(target);
                    let _ = self.backend.engine().trim_device_graph_mempool();
                    let _ = mgr.sync_pending_persistent_fences();
                    let _ = mgr.trim_fast();
                }
            }
            if let Some(ctrl) = self.vram_cap_controller.as_ref()
                && let Some((epoch, current)) = ctrl.committed_cap()
                && current == normalized
            {
                self.last_synced_vram_cap_epoch = epoch;
            }
            let actual = (mgr.total_accounted_bytes() as u64)
                .max(varena::nvml_process_used_bytes(dev, std::process::id()).unwrap_or(0));
            return (actual, invalidated_graphs);
        }

        if let Some(ctrl) = self.vram_cap_controller.as_ref()
            && let Some((epoch, current)) = ctrl.committed_cap()
            && current == normalized
        {
            self.last_synced_vram_cap_epoch = epoch;
        }

        let actual = self
            .backend
            .resident_pinned_bytes()
            .saturating_add(self.backend.idle_scratch_bytes() as u64)
            .saturating_add(self.tensor_store().resident_tensor_bytes());
        (actual, invalidated_graphs)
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
        self.forget_fits();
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
            let deficit = bytes.saturating_sub(budget.remaining_bytes());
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

    pub(crate) fn lm_rooms(&mut self) -> &mut HashMap<LmRoomKey, (usize, bool)> {
        &mut self.lm_rooms
    }

    /// What a run of `graph` takes of the card beside its inputs: with every weight it reads there and those of the model's draft `head`,
    /// but only the fewest experts that a growing chat leaves there if `ram` bytes can hold the others, and with as few weights at a
    /// time as it can run with. Last, the first with RAM for all of the others. Those that are there now change nothing.
    pub(crate) fn step_bytes(&self, graph: &OpGraph, head: Option<&OpGraph>, ram: u64) -> AuthorResult<[u64; 3]> {
        let layers = if self.spec.expert_slots.is_some() { Vec::new() } else { self.experts_that_can_leave(graph) };
        let all = (!layers.is_empty()).then(|| graph.clone().with_all_experts());
        let graph = all.as_ref().unwrap_or(graph);
        let open = HardwareBudget {
            usable_vram_bytes: 1 << 50,
            vram_cap_bytes: None,
            ..self.spec.hw_budget
        };
        let first = PlanSearchPolicy { max_candidates: 1, ..PlanSearchPolicy::default() };
        let ladder = compile_plan_for_with_policy(graph, &self.backend, &open, first)?;
        let mut whole = [ladder.primary().map_or(ladder.min_floor_bytes, |plan| plan.peak_total_vram_bytes); 2];
        if !layers.is_empty() {
            let experts = ExpertFit::of(layers, self.weights_revision_pair());
            whole = [ram, u64::MAX].map(|ram| experts.with_fewest(whole[0], ram));
        }
        if let Some(head) = head {
            let here = graph.weight_bytes(true);
            let more = head.weight_bytes(true).into_iter().filter(|(key, _)| !here.contains_key(key));
            let more = more.map(|(_, bytes)| bytes).sum::<u64>();
            whole = whole.map(|bytes| bytes + more);
        }
        Ok([whole[0], ladder.min_floor_bytes, whole[1]])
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

    fn record_plan_telemetry(&mut self, compiled: &CompiledForward, rung: usize) {
        let Ok(plan) = compiled.ladder.plan(rung) else { return };
        if self.recorded_telemetry_plans.insert((compiled.fingerprint(), plan.residency_mode)) {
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

    /// [`Self::alloc_zeroed_tensor`] that [`Self::grow_tensor`] can make `reserve` bytes long, for the state of a
    /// running request.
    pub fn alloc_zeroed_tensor_to_grow(
        &mut self,
        desc: TensorDesc,
        reserve: u64,
    ) -> AuthorResult<DeviceTensorId> {
        let made = self.backend.alloc_zeroed_tensor_to_grow(desc, reserve)?;
        self.backend.running.insert(made.id());
        Ok(made)
    }

    /// `handle`'s tensor with more rows along `axis`, zeros, where it lies; `None` if it can't. Saved chats that have it too
    /// get the longer one.
    pub fn grow_tensor(
        &mut self,
        handle: &DeviceTensorId,
        desc: &TensorDesc,
        axis: usize,
    ) -> AuthorResult<Option<DeviceTensorId>> {
        let grown = self.backend.grow_tensor(handle, desc, axis)?;
        if let Some(grown) = &grown {
            self.backend.running.insert(grown.id());
            self.llm_prefix_cache.grew(handle.id(), grown);
        }
        Ok(grown)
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

    /// Which mixtures of the language model in `slot` keep only some experts on the card, and how many; `None` for all.
    pub fn expert_slots(&self, slot: &str) -> Option<SlotLayers> {
        let chosen = || self.expert_fit.slots.filter(|_| self.expert_fit.is_of(slot, self.weights_revision_pair()));
        self.spec.expert_slots.or_else(chosen).filter(|_| self.target().is_cuda)
    }

    /// Whether nothing is to be chosen, as the slots are fixed or there is no card.
    fn expert_slots_are_fixed(&self) -> bool {
        #[cfg(test)]
        if self.card_to_fit.is_some() {
            return false;
        }
        self.spec.expert_slots.is_some() || !self.target().is_cuda
    }

    /// `None` if the slots are fixed.
    fn expert_limits(&self) -> Option<ExpertLimits> {
        if self.expert_slots_are_fixed() {
            return None;
        }
        #[cfg(test)]
        if let Some(held) = self.card_to_fit {
            return Some(ExpertLimits { held, planned: 1 << 60 });
        }
        Some(ExpertLimits { held: self.backend.room_for_model()?, planned: self.spec.hw_budget.effective_cap_bytes() })
    }

    /// What the expert slots were chosen for; everything if they are fixed, or there are none. Asked before each step:
    /// while layers are streamed nothing is, so that the experts come back as soon as they fit. With slots it's now and then
    /// `due` to ask, so that they come back within an answer that is long enough for it.
    pub(crate) fn expert_fitted(&mut self, step: GraphFingerprint, reads: Reads) -> ExpertFitted {
        self.expert_fit.reads = reads;
        let (fit, fixed) = (&self.expert_fit, self.expert_slots_are_fixed());
        let current = fit.weights == self.weights_revision_pair();
        let counted = |it: bool| fixed || (current && it);
        let stays = fit.layers.is_empty() || (fit.resident && !fit.reads_slowly());
        let owed = !fixed && self.backend.tensor_store().host_ram_budget().owed_bytes().0 > 0;
        let step = counted(stays && fit.has_counted(&step)) && !(owed && fit.slots.is_some());
        ExpertFitted { step, due: !fixed && fit.is_due(), draft_head: counted(fit.draft_head) }
    }

    /// The mixtures of `graph` whose experts can leave the card. Adapters are merged there, so adapted ones can't come from RAM.
    fn experts_that_can_leave(&self, graph: &OpGraph) -> Vec<ExpertLayer> {
        let mut layers = graph.expert_layers();
        layers.retain(|layer| !self.bound_slot_adapter_digests.contains_key(&layer.weights.up_proj.slot));
        layers
    }

    /// Counts what `steps` of a language model, each with whether it is its draft head's, need on the card beside what the
    /// running chats keep, `kept` now and `more` with these steps, and chooses the expert slots anew if that no longer
    /// fits. True if they changed.
    pub(crate) fn fit_experts(&mut self, steps: &[(&OpGraph, bool)], kept: u64, more: u64) -> AuthorResult<bool> {
        let state = kept + more;
        let Some(limits) = self.expert_limits() else { return Ok(false) };
        self.sync_store_if_mutated();
        let (loaded, weights) = (self.backend.resident_pinned_bytes() > 0, self.weights_revision_pair());
        if self.expert_fit.weights != weights || (self.expert_fit.loaded && !loaded) {
            self.expert_fit.begin_anew(Vec::new(), weights);
        }
        self.expert_fit.loaded = loaded;
        if self.expert_fit.reads == Reads::Words {
            self.expert_fit.prompt_is_read();
        }
        // Then nothing asks for memory, so no experts leave: another program may have it just now.
        let mut only_due = more == 0 && self.expert_fit.is_due();
        for &(graph, draft_head) in steps {
            if self.expert_fit.has_counted(&graph.fingerprint) {
                continue;
            }
            only_due = false;
            // Another model in the same session.
            let layers = if draft_head { Vec::new() } else { self.experts_that_can_leave(graph) };
            if !layers.is_empty() && self.expert_fit.layers != layers {
                let can_read_file = self.backend.can_read_experts(&layers);
                self.expert_fit.begin_anew(layers, weights);
                (self.expert_fit.loaded, self.expert_fit.can_read_file) = (loaded, can_read_file);
            }
            if self.expert_fit.layers.is_empty() {
                self.expert_fit.seen.insert(graph.fingerprint);
                continue;
            }
            let step = match self.resolve_compiled(graph) {
                Ok((compiled, ..)) => resident_step_bytes(&compiled.ladder.graph, &compiled.ladder)?,
                // Too much for the slots there are now. How much it is decides how many there can be.
                Err(AuthorError::Plan(PlanError::InfeasibleFloor { .. } | PlanError::SearchExhausted { .. })) => {
                    let all = HardwareBudget { usable_vram_bytes: 1 << 50, vram_cap_bytes: None, ..self.spec.hw_budget };
                    let ladder = compile_plan_for_with_policy(graph, &self.backend, &all, PlanSearchPolicy::default())?;
                    resident_step_bytes(graph, &ladder)?
                }
                Err(err) => return Err(err),
            };
            self.expert_fit.count(graph, step, draft_head);
        }
        if self.expert_fit.layers.is_empty() {
            return Ok(false);
        }
        self.give_back_idle();
        let owed = self.backend.tensor_store().host_ram_budget().owed_bytes();
        let fit = &mut self.expert_fit;
        (fit.within_answer, fit.grows) = (only_due, more);
        if owed.0 > 0 && fit.resident {
            return Ok(self.give_back_experts(limits, state, owed));
        }
        if more > 0
            && owed.0 == 0
            && let Some(layers) = fit.gave_back
            && self.backend.experts_may_return(&fit.layers[..layers])
        {
            fit.take_back();
        }
        if fit.can_come_back(limits, state) {
            let idle = self.backend.tensor_store().resident_tensor_bytes().saturating_sub(kept);
            fit.count_copies(self.backend.expert_bytes_copied(&fit.layers), idle);
        } else if only_due {
            return Ok(false);
        }
        let changed = fit.choose(limits, state, |layers| self.backend.make_ram_for_experts(layers));
        if changed {
            self.keep_experts(limits);
        }
        Ok(changed)
    }

    /// What nothing that runs needs leaves RAM while other programs [need it](varena::PinnedHostBudget::owe): chats of models that aren't
    /// on the card, experts that wait to come back, saved chats, the one read longest ago first, and results and merged weights that can be made again.
    pub(super) fn give_back_idle(&mut self) {
        self.forget_ended_messages();
        let ram = Arc::clone(self.backend.tensor_store().host_ram_budget());
        let owed = || ram.owed_bytes().0;
        let asked = owed();
        if asked == 0 {
            return;
        }
        ram.gave_back(saved_chats::drop_saved_chats(owed()));
        let before = self.backend.expert_bytes_in_ram();
        self.backend.drop_waiting_experts();
        ram.gave_back((before - self.backend.expert_bytes_in_ram()) as usize);
        let before = self.backend.tensor_store().host_ram_tier_bytes();
        // An earlier point that is free after this graph counts as given back, so that no other chat's only one goes for it. What
        // others have to have doesn't wait.
        let (bytes, needed) = ram.owed_bytes();
        let soon_free = if needed == 0 { self.backend.earlier_points_in_use() } else { 0 };
        let forgotten = self.backend.forget_saved(bytes as u64, (bytes as u64).saturating_sub(soon_free));
        if forgotten + soon_free > 0 {
            tracing::info!(bytes, needed, forgotten, soon_free, "saved chats make way in RAM for other programs");
        }
        self.release_forgotten();
        ram.gave_back((before - self.backend.tensor_store().host_ram_tier_bytes() + soon_free) as usize);
        // The ranks of a gang make a result together, so none may lose one by itself.
        if self.backend.process_group().is_none() {
            let mut results = self.reusable_cache.lock().unwrap_or_else(|e| e.into_inner());
            let (freed, dropped) = results.evict_unborrowed_bytes(owed(), false);
            drop((results, dropped));
            ram.gave_back(freed);
        }
        ram.gave_back(self.backend.give_ram(owed() as u64) as usize);
        // The allocator keeps freed memory for a while, and the engine looks at what the process holds.
        if owed() < asked {
            platform::heap::give_back();
        }
    }

    /// Experts leave RAM, as other programs need it. True if that changes how they're kept.
    fn give_back_experts(&mut self, limits: ExpertLimits, state: u64, (owed, needed): (usize, usize)) -> bool {
        let before = self.backend.expert_bytes_in_ram();
        let changed = self.expert_fit.give_back(limits, state, (owed as u64, needed as u64), |layers| self.backend.has_ram_for_experts(layers));
        if changed {
            self.keep_experts(limits);
            let given = before.saturating_sub(self.backend.expert_bytes_in_ram());
            tracing::info!(owed, needed, given, "experts leave RAM, as other programs need it");
            self.backend.tensor_store().host_ram_budget().gave_back(given as usize);
            if !self.expert_fit.resident {
                varena::runs_slow_down();
            }
        }
        changed
    }

    /// Experts and blocks leave the card before any of these tensors of the running requests, but not before a saved chat's.
    pub(crate) fn keep_running(&mut self, tensors: impl Iterator<Item = u64>) {
        let store = self.backend.tensor_store();
        self.backend.running = tensors.filter(|&id| !store.is_saved(id)).collect();
        self.backend.model_fits = self.expert_fit.resident && !self.expert_fit.layers.is_empty();
        #[cfg(feature = "cuda")]
        {
            self.backend.experts_streamed = !self.expert_fit.resident && !self.expert_fit.layers.is_empty();
        }
    }

    /// Brings state back that had to leave the card, once all of it fits beside the smallest plan of the last step. A
    /// step would copy it for every token. Each tensor gets addresses for so many bytes.
    pub(crate) fn bring_back(&mut self, state: &[(DeviceTensorId, u64)]) -> AuthorResult<()> {
        let room = self.backend.room().unwrap_or(u64::MAX);
        let state_ids = state.iter().map(|(handle, _)| handle.id()).collect();
        let bytes = self.tensor_store().bytes_of(&state_ids);
        let refused = self.refused_state_room.is_some_and(|refused| room <= refused);
        if refused || self.least_bytes.saturating_add(bytes) > room {
            return Ok(());
        }
        self.refused_state_room = None;
        // The others' leaves first if there's no room for all. What is back stays, and blocks make way for the rest.
        if !self.running_fit {
            self.backend.running.clear();
        }
        self.backend.running.extend(state_ids);
        for (handle, reserve) in state {
            if !self.backend.bring_back(handle, *reserve)? {
                self.refused_state_room = Some(room);
                break;
            }
        }
        Ok(())
    }

    /// Whether all running requests' tensors stayed on the card beside the last step. If not, taking turns copies them
    /// every time.
    pub(crate) fn running_fit(&self) -> bool {
        self.running_fit
    }

    /// Makes the room that the choice of slots counts on.
    fn keep_experts(&mut self, limits: ExpertLimits) {
        self.lacked_room_bytes = None;
        let started = std::time::Instant::now();
        #[cfg(feature = "cuda")]
        {
            let fit = &self.expert_fit;
            let kept = fit.kept();
            let layers = kept.iter().map(|(layer, slots)| (&layer.weights, layer.experts, slots.as_ref()));
            (self.backend.experts_streamed, self.backend.experts_in_file) = (!fit.resident, fit.in_file);
            self.backend.keep_experts(layers);
            // Only now, as what was locked for them has left RAM.
            if fit.in_file && !self.backend.hold_file_way(&fit.layers) {
                self.expert_fit.give_up_file();
                (self.backend.experts_streamed, self.backend.experts_in_file) = (true, false);
            }
        }
        let fit = &self.expert_fit;
        let (took_ms, slots, in_file, state) = (started.elapsed().as_millis() as u64, fit.slots, fit.in_file, fit.state());
        tracing::info!(?slots, in_file, ?limits, state, took_ms, "experts on the card");
    }

    /// Makes more room for a step that failed with `err`, by fewer expert slots or else by streaming layers. False if it
    /// didn't lack memory, or there is nothing left to try.
    pub(crate) fn fewer_expert_slots(&mut self, err: &AuthorError) -> bool {
        let in_ram = match err {
            AuthorError::Exec(ExecError::OutOfPinnedRam { .. }) => {
                let layers = self.expert_fit.layers.iter();
                Some(layers.take_while(|layer| self.backend.has_experts_in_ram(layer)).count())
            }
            // The planner had less to give than when the slots were chosen.
            AuthorError::Plan(PlanError::InfeasibleFloor { .. } | PlanError::SearchExhausted { .. }) => None,
            _ if err.is_oom() => None,
            _ => return false,
        };
        let Some(limits) = self.expert_limits() else { return false };
        let fewer = self.expert_fit.choose_fewer(limits, in_ram, |layers| self.backend.make_ram_for_experts(layers));
        if fewer {
            tracing::info!("fewer experts stay on the card, as a step lacked memory: {err}");
            self.keep_experts(limits);
        }
        fewer
    }

    /// Bytes that experts would leave free for a draft head.
    pub(crate) fn expert_bytes_that_can_leave(&self) -> u64 {
        if self.spec.expert_slots.is_some() {
            return 0;
        }
        self.expert_fit.can_leave(self.backend.ram_for_experts())
    }

    pub(crate) fn lookup_llm_prefix(
        &mut self,
        query: &LlmPrefixQuery,
    ) -> Option<(usize, ModelState<DeviceTensorId>)> {
        self.release_forgotten();
        self.take_saved_chats();
        let found = self.llm_prefix_cache.lookup_best(query)?;
        self.backend.left_behind.extend(found.1.values().map(DeviceTensorId::id));
        Some(found)
    }

    /// Nothing of a saved chat that lost some of its state is of use.
    fn release_forgotten(&mut self) {
        if self.backend.tensor_store_has_forgotten() {
            let store = self.backend.tensor_store();
            let lost = self.llm_prefix_cache.take_lost(|saved| store.has(saved));
            self.release_saved(&lost);
            self.note_earlier_points();
        }
    }

    /// What tells apart the weights that this session's saved chats were read with ([`CheckpointWeightStore::content`]). `None` if they have
    /// others by now, as between a LoRA's change and its binding: then nothing says whose the chats are.
    fn bound_content(&self) -> Option<[u8; 32]> {
        let store = self.weights.as_ref()?;
        let content = store.content()?;
        ((store.revision(), store.adapter_digest()) == self.weights_revision_pair()).then_some(content)
    }

    /// Saved chats make way for another model: they leave the card for RAM, the longest unused first, until `bytes` of them have. One
    /// that RAM has no room for is dropped, as it can be read again.
    fn leave_saved_chats(&mut self, bytes: u64) {
        self.forget_ended_messages();
        if self.backend.process_group().is_some() {
            // The ranks of a gang have to keep a chat together, or lose it together.
            return self.clear_llm_prefix_cache();
        }
        let began = std::time::Instant::now();
        let earlier = self.llm_prefix_cache.only_in_earlier_points(&self.saved_later);
        let store = self.backend.tensor_store();
        let entries = self.llm_prefix_cache.take_until(bytes, |tensor| store.idle_bytes_on_device(tensor));
        if entries.is_empty() {
            return;
        }
        let Some(weights) = self.bound_content() else {
            // Nobody could tell later whose they are.
            let lost: Vec<_> = entries.iter().flat_map(|entry| entry.state.values()).cloned().collect();
            self.release_saved(&lost);
            return self.note_earlier_points();
        };
        let copied = entries.iter().flat_map(|entry| entry.state.values()).filter(|tensor| store.has_copy(tensor));
        let copied: BTreeSet<u64> = copied.map(DeviceTensorId::id).collect();
        let mut tensors: BTreeMap<u64, InRam> = BTreeMap::new();
        // With room for only some, those used last are the likeliest to be asked on, and earlier points the least.
        let (points, latest): (Vec<_>, Vec<_>) = entries.iter().rev().partition(|entry| entry.state.values().any(|tensor| earlier.contains(&tensor.id())));
        for tensor in latest.into_iter().chain(points).flat_map(|entry| entry.state.values()) {
            if !tensors.contains_key(&tensor.id())
                && let Some(in_ram) = self.backend.take_to_ram(tensor)
            {
                tensors.insert(tensor.id(), in_ram);
            }
        }
        let mut chats = Vec::new();
        for (mut entry, tokens) in entries.into_iter().zip((0..=u64::MAX).rev()) {
            let state = std::mem::take(&mut entry.state);
            let stuck: Vec<_> = state.values().filter(|tensor| !tensors.contains_key(&tensor.id())).cloned().collect();
            self.release_saved(&stuck);
            let budget = self.backend.tensor_store().host_ram_budget();
            let earlier = state.values().any(|tensor| earlier.contains(&tensor.id()));
            if stuck.is_empty() && let Some(kept) = InRam::tokens(self.backend.engine(), &entry.tokens, budget, !earlier) {
                // They're in the locked RAM only from here on.
                std::hint::black_box(&mut entry.tokens).fill(0);
                std::hint::black_box(&entry.tokens);
                entry.tokens = Vec::new();
                tensors.insert(tokens, kept);
                let Ok(state) = state.map(|tensor| Ok::<_, std::convert::Infallible>(tensor.id()));
                chats.push(Chat { entry, tokens, state, earlier });
            }
        }
        self.note_earlier_points();
        let mib = tensors.values().map(InRam::len).sum::<usize>() >> 20;
        tracing::info!(chats = chats.len(), mib, tensors = tensors.len(), copied_before = copied.len(), took_ms = began.elapsed().as_millis(), "saved chats left the card for RAM");
        saved_chats::leave(Left { weights, chats, tensors });
    }

    /// Copies one more tensor of its saved chats into RAM, while nothing waits: the model needn't stay for that when another one needs the
    /// card. The chat used last comes first. Says whether there was one.
    pub fn copy_chats_ahead(&mut self) -> bool {
        let store = self.backend.tensor_store();
        if self.backend.process_group().is_some() || store.host_ram_budget().owed_bytes().0 > 0 {
            return false;
        }
        self.forget_ended_messages();
        let store = self.backend.tensor_store();
        let entries = self.llm_prefix_cache.latest_first().into_iter().filter(|entry| !saved_chats::is_gone(entry));
        let next = entries.flat_map(|entry| entry.state.values().map(move |tensor| (entry, tensor))).find(|(_, tensor)| store.wants_copy(tensor));
        let Some((entry, tensor)) = next.map(|(entry, tensor)| (entry, tensor.clone())) else {
            return self.backend.tensor_store_mut().drop_an_old_copy();
        };
        saved_chats::make_way();
        // Those of a chat that has gone on since aren't worth their room any more, and the new ones may need it.
        let copied = self.backend.copy_ahead(&tensor) || self.backend.tensor_store_mut().drop_an_old_copy();
        if copied && saved_chats::is_gone(entry) {
            // Its project was locked meanwhile.
            copies_ahead::free(usize::MAX);
        }
        copied
    }

    /// Those that this session left, or an earlier one with the same weights.
    fn take_saved_chats(&mut self) {
        // Nor can one rank have a chat that the others don't.
        if saved_chats::is_empty() || self.backend.process_group().is_some() {
            return;
        }
        let Some(weights) = self.bound_content() else { return };
        let (weights_revision, adapter_digest) = self.weights_revision_pair();
        for Left { mut chats, mut tensors, .. } in saved_chats::take(&weights) {
            for chat in &mut chats {
                chat.entry.tokens = tensors.remove(&chat.tokens).map_or_else(Vec::new, |kept| kept.as_tokens());
            }
            let store = self.backend.tensor_store_mut();
            let tensors: BTreeMap<u64, DeviceTensorId> = tensors.into_iter().filter_map(|(id, tensor)| Some((id, store.put_in_ram(tensor).ok()?))).collect();
            tracing::info!("{} saved chats are back with their model", chats.len());
            for Chat { mut entry, state, .. } in chats {
                let tokens = entry.saves();
                let mut held = Vec::new();
                let state = state.map(|id| {
                    let tensor = tensors.get(id).ok_or(())?;
                    self.retain_saved(tensor, tokens).map_err(drop)?;
                    held.push(tensor.clone());
                    Ok::<_, ()>(tensor.clone())
                });
                let Ok(state) = state else {
                    self.release_saved(&held);
                    continue;
                };
                (entry.state, entry.weights_revision, entry.adapter_digest) = (state, weights_revision, adapter_digest);
                self.store_llm_prefix(entry);
            }
            tensors.values().for_each(|tensor| drop(self.backend.release_tensor(tensor)));
        }
    }

    pub(crate) fn store_llm_prefix(&mut self, entry: CachedPrefixEntry) {
        let budget = self.backend.engine().vram_budget_bytes();
        let max_bytes = if budget > 0 { budget / 2 } else { u64::MAX };
        let evicted = self.llm_prefix_cache.insert(entry, max_bytes);
        if self.backend.process_group().is_some() {
            self.release_saved(&evicted);
        } else {
            for replaced in &evicted {
                let _ = self.backend.release_replaced(replaced);
            }
        }
        self.note_earlier_points();
    }

    /// See [`crate::author::facade::RequestHost::llm_prefix_saved_at`].
    pub(crate) fn will_be_saved(&mut self, message: LlmPrefixQuery, end: usize) -> Arc<()> {
        let alive = Arc::new(());
        self.saved_later.push(SavedLater { message, end, alive: Arc::downgrade(&alive) });
        self.note_earlier_points();
        alive
    }

    /// Whether they were saved, failed or were stopped: the points they went on from are earlier ones only if a later one was saved.
    fn forget_ended_messages(&mut self) {
        if self.saved_later.extract_if(.., |message| message.alive.strong_count() == 0).count() > 0 {
            self.note_earlier_points();
        }
    }

    /// Of a chat that has been saved again since, the earlier point leaves RAM before another chat's only one.
    fn note_earlier_points(&mut self) {
        let earlier = self.llm_prefix_cache.only_in_earlier_points(&self.saved_later);
        self.backend.tensor_store_and_engine_mut().0.set_earlier_points(earlier);
    }

    /// For what a [`CachedPrefixEntry`] of `tokens` tokens keeps, before it's stored.
    pub(crate) fn retain_saved(&mut self, handle: &DeviceTensorId, tokens: usize) -> AuthorResult<usize> {
        self.backend.left_behind.insert(handle.id());
        Ok(self.backend.retain_saved(handle, tokens)?)
    }

    pub(crate) fn release_saved(&mut self, handles: &[DeviceTensorId]) {
        for handle in handles {
            let _ = self.backend.release_saved(handle);
        }
    }

    pub fn clear_llm_prefix_cache(&mut self) {
        let evicted = self.llm_prefix_cache.drain_all();
        self.release_saved(&evicted);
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
        self.release_saved(&evicted);
        while self.backend.tensor_store_mut().drop_an_old_copy() {}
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
        let (rev, digest, new_slot_revs, new_slot_adapter_digests, new_weight_adapter_digests) = (
            store.revision(),
            store.adapter_digest(),
            store.slot_revisions(),
            store.slot_adapter_digests(),
            store.weight_adapter_digests(),
        );
        let cloned = Arc::clone(&store);
        let summary = if !same {
            let invalidated_plans = self.plan_cache.clear();
            self.recorded_telemetry_plans.clear();
            self.forget_fits();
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
            let inv = self.backend.bind_weight_source_slots(cloned, Some(&ChangedWeights::default()));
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
            let mut changed = ChangedWeights::default();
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
                    changed_slots.extend(rev_changed.iter().cloned());
                    changed.slots = rev_changed;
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
                let (old, new) = (&self.bound_weight_adapter_digests, &new_weight_adapter_digests);
                changed.weights = old.keys().chain(new.keys()).filter(|weight| old.get(*weight) != new.get(*weight)).cloned().collect();
            }
            self.clear_llm_prefix_cache();
            self.clear_reusable_cache();
            if rev_changed_without_slot {
                let invalidated_plans = self.plan_cache.clear();
                self.forget_fits();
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
                    self.fits.remove(k);
                }
                let inv = self
                    .backend
                    .bind_weight_source_slots(cloned, Some(&changed));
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
        if !same || rev != self.bound_store_revision {
            self.draft_head = DraftHead::default();
            self.lacked_room_bytes = None;
        }
        self.bound_store_revision = rev;
        self.bound_slot_revisions = new_slot_revs;
        self.bound_adapter_digest = digest;
        self.bound_slot_adapter_digests = new_slot_adapter_digests;
        self.bound_weight_adapter_digests = new_weight_adapter_digests;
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
    /// If validation fails, the previous stack stays.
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
        self.leave_saved_chats(u64::MAX);
        self.clear_reusable_cache();
        self.forget_fits();
        self.backend.drain_and_release_ephemeral();
    }

    /// Retire idle execution storage up to `target` bytes:
    /// - For `target == usize::MAX`, performs a full [`Self::drain_ephemeral`].
    /// - For finite `target > 0`, trims backend scratch first, then has saved chats leave for RAM,
    ///   evicts cold pinned weights only for the remaining shortfall, and clears `fits` whenever
    ///   prefixes or pinned weights leave.
    ///
    /// Only the GPU memory manager (`varena`) can credit physical slabs once retirement fences
    /// have completed.
    pub fn reclaim_idle_storage(&mut self, target: usize) {
        if target == 0 {
            return;
        }
        if target == usize::MAX {
            self.drain_ephemeral();
            return;
        }
        let scratch_before = self.backend.idle_scratch_bytes();
        self.backend.reclaim_idle_scratch(target);
        let scratch_retired = scratch_before.saturating_sub(self.backend.idle_scratch_bytes());
        let mut remaining = target.saturating_sub(scratch_retired);

        let mut prefixes_evicted = false;
        if remaining > 0 {
            let tensors_before = self.tensor_store().resident_tensor_bytes() as usize;
            self.leave_saved_chats(remaining as u64);
            let tensors_retired = tensors_before
                .saturating_sub(self.tensor_store().resident_tensor_bytes() as usize);
            prefixes_evicted = tensors_retired > 0;
            remaining = remaining.saturating_sub(tensors_retired);
        }

        let mut pinned_evicted = false;
        if remaining > 0 {
            let pinned_before = self.backend.resident_pinned_bytes();
            self.backend.reclaim_idle_storage(remaining);
            pinned_evicted = self.backend.resident_pinned_bytes() < pinned_before;
        }

        if prefixes_evicted || pinned_evicted {
            self.forget_fits();
        }
    }

    /// Drain in-flight work and release ephemeral arena/staging buffers while keeping shared
    /// immutable pinned weights warm (`cr-434` §6 rule 6).
    pub fn drain_ephemeral_keep_pinned(&mut self) {
        self.forget_request();
        self.backend.drain_ephemeral_keep_pinned();
    }

    /// What `graph` takes on the card with all its weights, inputs and outputs there.
    pub(crate) fn whole_bytes(&self, graph: &OpGraph) -> AuthorResult<u64> {
        let all = HardwareBudget { usable_vram_bytes: 1 << 50, vram_cap_bytes: None, ..self.spec.hw_budget };
        let whole = compile_plan_for_with_policy(graph, &self.backend, &all, PlanSearchPolicy::default())?;
        let ends = graph.inputs.iter().copied().chain(graph.unique_outputs());
        let ends = ends.filter_map(|value| graph.value_desc(value)?.byte_len().ok()).sum::<u64>();
        Ok(whole.primary()?.peak_total_vram_bytes.saturating_add(ends))
    }

    /// Whether `graph` has room beside the run's tensors, whole or in the pieces that a step without room is cut into: by the count
    /// and by what other programs leave just now. The run keeps to this answer: if they take more later, it ends unless its steps
    /// can go finer still.
    pub(crate) fn fits(&self, graph: &OpGraph) -> AuthorResult<bool> {
        let now = self.backend.room_for_model().unwrap_or(u64::MAX).saturating_sub(self.kept_beside(graph, 0));
        let room = self.room_beside(graph, 0).min(now);
        match self.plans_for(graph, room, None) {
            Ok((plans, _)) => Ok(plans.least_bytes()? <= room),
            Err(PlanError::InfeasibleFloor { .. } | PlanError::SearchExhausted { .. }) => Ok(false),
            Err(err) => Err(err.into()),
        }
    }

    /// Evict just enough pinned weight slabs to free at least `target_bytes` (evicting auxiliary
    /// non-`"model"` slots first so hot DiT blocks stay resident across warm prompts on 24 GiB GPUs).
    pub fn evict_pinned_to_free_bytes(&mut self, target_bytes: u64) -> u64 {
        self.backend.evict_pinned_to_free_bytes(target_bytes)
    }

    /// Ends a healthy request. Its weights stay. What else it worked with does if the next request `starts_alike`, as with a
    /// language model, or if there is room to spare.
    pub fn settle_request_keep_warm(&mut self, starts_alike: bool) {
        self.forget_request();
        self.backend.settle_request_keep_warm(starts_alike);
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

    fn executable_key(&self, graph: &OpGraph) -> ExecutableKey {
        ExecutableKey::new(
            graph.fingerprint,
            &self.spec.hw_budget,
            self.spec.streaming_block_threshold_bytes,
            self.target(),
        )
    }

    fn resolve_compiled(&mut self, graph: &OpGraph) -> AuthorResult<(Arc<CompiledForward>, bool, ExecutableKey)> {
        self.resolve_beside(graph, StepsOwn::default())
    }

    fn resolve_beside(&mut self, graph: &OpGraph, own: StepsOwn) -> AuthorResult<(Arc<CompiledForward>, bool, ExecutableKey)> {
        if self.spec.is_cancelled() {
            return Err(AuthorError::Cancelled);
        }
        self.sync_store_if_mutated();
        let target = self.target();
        let key = self.executable_key(graph);
        if let Some(hit) = self.plan_cache.get(&key)
            && (hit.right_for == RightFor::ANY || hit.right_for.holds(self.room_beside(graph, own.planned), own.leaving))
        {
            self.plan_cache_hits = self.plan_cache_hits.saturating_add(1);
            Ok((hit, true, key))
        } else {
            let (ladder, right_for) = self.plans_that_fit(graph, own)?;
            let c = Arc::new(CompiledForward {
                used_slots: graph_used_slots(graph),
                ladder,
                target,
                right_for,
            });
            self.fits.remove(&key);
            self.plan_cache.insert(key.clone(), Arc::clone(&c));
            self.plan_cache_misses = self.plan_cache_misses.saturating_add(1);
            Ok((c, false, key))
        }
    }

    /// What the card holds beside a step of `graph`: the run's tensors, but for the `planned` bytes that its plans have
    /// themselves, and what the step gives out.
    fn kept_beside(&self, graph: &OpGraph, planned: u64) -> u64 {
        self.backend.tensor_store().resident_tensor_bytes().saturating_sub(planned) + CompiledPlan::surviving_output_bytes(graph, graph.unique_outputs())
    }

    /// What a step of `graph` may take beside what is [kept](Self::kept_beside).
    fn room_beside(&self, graph: &OpGraph, planned: u64) -> u64 {
        let counted = self.backend.limit_for_model().unwrap_or(u64::MAX).min(self.spec.hw_budget.effective_cap_bytes()).saturating_sub(self.kept_beside(graph, planned));
        counted.saturating_sub(self.miscounted.get(&graph.fingerprint).copied().unwrap_or(0))
    }

    /// Whether a step of `graph` can be computed in finer pieces, now that `err` ended it: its smallest plan lacked memory on the
    /// card, though by the count it fitted. What that plan needed, less what was missing, is all that there was, and the count
    /// goes by that until the request ends. A count is always a little off somewhere, and no run may end by it (cr-741).
    fn goes_finer(&mut self, graph: &OpGraph, inputs: &BTreeMap<ValId, ExecInput<'_>>, err: &AuthorError) -> bool {
        let Some(short) = err.out_of_memory().map(|full| full.short).filter(|short| short.memory == crate::Memory::Gpu) else { return false };
        if !finer::has_pieces(graph, self.may_go_in_parts) {
            return false;
        }
        let key = self.executable_key(graph);
        let Some(failed) = self.plan_cache.get(&key) else { return false };
        let Ok(needed) = failed.ladder.least_bytes() else { return false };
        let own = self.steps_own(graph, inputs);
        let missing = short.asked.zip(short.free).map_or(0, |(asked, free)| asked.saturating_sub(free));
        let room = failed.right_for.counted(self.room_beside(graph, own.planned), own.leaving);
        let Some(over) = finer::overcounted(room, needed, missing) else { return false };
        let before = self.miscounted.get(&graph.fingerprint).copied().unwrap_or(0);
        self.miscounted.insert(graph.fingerprint, before + over);
        // What stayed on the card in the failed try, as those plans didn't need it gone, stays in the next one too.
        let own = StepsOwn { leaving: own.leaving.map(|bytes| if failed.right_for.with_leaving { bytes } else { 0 }), ..own };
        let finer = self.resolve_beside(graph, own).ok().and_then(|(plans, ..)| plans.ladder.least_bytes().ok()).filter(|&needs| needs < needed);
        match finer {
            Some(needs) => tracing::info!(needed_mib = needed >> 20, missing_mib = missing.div_ceil(1 << 20), needs_mib = needs >> 20, "a step found less room than was counted, and goes finer: {err}"),
            None => _ = self.miscounted.insert(graph.fingerprint, before),
        }
        finer.is_some()
    }

    /// The plans of `graph` for the room there is, whole or in pieces, and the room for which they are the right ones.
    fn plans_that_fit(&self, graph: &OpGraph, own: StepsOwn) -> Result<(PlanLadder, RightFor), PlanError> {
        self.plans_for(graph, self.room_beside(graph, own.planned), own.leaving)
    }

    fn plans_for(&self, graph: &OpGraph, room: u64, leaving: Option<u64>) -> Result<(PlanLadder, RightFor), PlanError> {
        let policy = self.spec.plan_search_policy_for(graph);
        finer::plans_that_fit(graph, room, leaving, self.may_go_in_parts, |graph, pieces| {
            let policy = match pieces {
                Some(pieces) => PlanSearchPolicy { tight: true, over_operands: pieces != Pieces::Heads, ..policy },
                None => policy,
            };
            let budget = &self.spec.hw_budget;
            let without_limit = HardwareBudget { usable_vram_bytes: u64::MAX / 4, vram_cap_bytes: None, ..budget.clone() };
            let budget = if pieces == Some(Pieces::InRam { any_room: true }) { &without_limit } else { budget };
            compile_plan_for_with_policy(graph, &self.backend, budget, policy)
        })
    }

    fn query_free_vram_bytes(&self) -> Option<u64> {
        self.backend
            .engine()
            .mem_info_for_run()
            .map(|(used, total)| total.saturating_sub(used))
    }

    /// The runner for a graph whose last run fitted as noted.
    fn runner(&self, key: &ExecutableKey) -> OomStepDownRunner {
        OomStepDownRunner::new().after(self.fits.get(key).copied())
    }

    fn forget_fits(&mut self) {
        self.fits.clear();
        self.backend.refused_beside = None;
    }

    /// What a request held can leave the card now, a plan that lacked RAM may be tried again, and the fits of graphs
    /// whose plans are gone go.
    fn forget_request(&mut self) {
        // Their project was locked while this session ran.
        let gone = self.llm_prefix_cache.drop_those(saved_chats::is_gone);
        self.release_saved(&gone);
        self.backend.running.clear();
        self.backend.left_behind.clear();
        self.backend.model_fits = false;
        self.backend.tensors_must_leave = false;
        self.ways.clear();
        self.miscounted.clear();
        self.may_go_in_parts = false;
        self.backend.others_stay = false;
        self.ends_prompt = false;
        let plans = &self.plan_cache.entries;
        self.fits.retain(|key, fit| {
            fit.ram_rung = 0;
            plans.contains_key(key)
        });
    }

    /// Compile (or reuse cached) executable by recorded [`GraphFingerprint`] + discrete grant
    /// buckets + target, then execute through [`OomStepDownRunner`].
    pub fn execute_graph(
        &mut self,
        graph: &OpGraph,
        inputs: &BTreeMap<ValId, Vec<u8>>,
    ) -> AuthorResult<(ExecOutput, ExecReceipt)> {
        self.apply_pending_live_vram_cap();
        let (compiled, cache_hit, key) = self.resolve_compiled(graph)?;
        let (exec_out, step_down) =
            self.runner(&key).run_host(&compiled.ladder.graph, &compiled.ladder, &mut self.backend, inputs)?;
        self.fits.insert(key, step_down.fit);
        self.record_plan_telemetry(&compiled, step_down.winning_tier_index);
        let st = self.backend.stats();
        let receipt = ExecReceipt {
            graph_fingerprint: compiled.fingerprint(),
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
        self.execute_bound_with_parent(
            graph,
            inputs,
            output_bindings,
            allow_graph_capture,
            None,
            Drafted::No,
            None,
        )
    }

    /// `next` is how many tokens the run after this one reads, which attend to these too: the plans
    /// for that are built while the GPU computes, so that it doesn't wait for them.
    pub(super) fn execute_bound_with_parent(
        &mut self,
        graph: &OpGraph,
        inputs: &BTreeMap<ValId, ExecInput<'_>>,
        output_bindings: &BTreeMap<ValId, ExecOutputBinding>,
        allow_graph_capture: bool,
        next: Option<usize>,
        drafted: Drafted<'_>,
        parent: Option<&mut AuthorSession>,
    ) -> AuthorResult<(BoundExecOutput, ExecReceipt)> {
        self.apply_pending_live_vram_cap();
        self.give_back_idle();
        self.backend.tensor_store().host_ram_budget().next_graph();
        let planned = self.plan_cache.entries.contains_key(&self.executable_key(graph));
        let mut attentions = match planned && next.is_none() {
            true => BTreeSet::new(),
            false => cached_attentions(graph, inputs, None),
        };
        let ahead = next.map(|_| cached_attentions(graph, inputs, next)).unwrap_or_default();
        #[cfg(test)]
        crate::exec::cuda_backend::attention::ASKED.with_borrow_mut(|asked| {
            asked.push([cached_attentions(graph, inputs, None), ahead.clone()]);
        });
        #[cfg(test)]
        crate::exec::cuda_backend::attention::READ_ONCE.with_borrow_mut(|ran| ran.push(graph.reads_once()));
        attentions.extend(ahead);
        if attentions.is_empty() {
            return self.plan_and_execute(graph, inputs, output_bindings, allow_graph_capture, drafted, parent);
        }
        let (engine, counters) = (Arc::clone(self.backend.engine()), telemetry::current_scope());
        std::thread::scope(|threads| {
            threads.spawn(|| {
                let _counted = counters.as_ref().map(|counters| counters.enter());
                build_plans(&engine, &attentions);
            });
            self.plan_and_execute(graph, inputs, output_bindings, allow_graph_capture, drafted, parent)
        })
    }

    /// Runs `graph`. What it reads or makes where it lies is on the card for the whole run only if the smallest plan has room
    /// beside all of it. Otherwise what only one block of it reads or makes ([`OpGraph::travels`]) goes with its block, or if
    /// there's no such thing, inputs are copied in like any other. Where memory lacks for the one way, the other is tried, and
    /// only if both lack it the step goes finer (cr-741).
    fn plan_and_execute(
        &mut self,
        graph: &OpGraph,
        inputs: &BTreeMap<ValId, ExecInput<'_>>,
        output_bindings: &BTreeMap<ValId, ExecOutputBinding>,
        allow_graph_capture: bool,
        drafted: Drafted<'_>,
        mut parent: Option<&mut AuthorSession>,
    ) -> AuthorResult<(BoundExecOutput, ExecReceipt)> {
        if graph.travels.is_empty() && (graph.beside == 0 || graph.in_place.is_empty()) {
            return self.execute_planned(graph, inputs, output_bindings, allow_graph_capture, drafted, parent);
        }
        let mut ways = match self.ways.get(&graph.fingerprint) {
            Some(ways) => ways.clone(),
            None => {
                let began = std::time::Instant::now();
                let on_card = Arc::new(graph.clone().with_all_beside());
                let (stays, kept) = self.can_stay(graph, &on_card, inputs, output_bindings)?;
                let asked_us = began.elapsed().as_micros() as u64;
                tracing::info!(stays, asked_us, "whether all that a step reads or makes where it lies stays on the card");
                Ways { on_card, stays, with_less: Arc::new(graph.clone().with_less_beside()), kept }
            }
        };
        let (on_card, with_less) = (Arc::clone(&ways.on_card), Arc::clone(&ways.with_less));
        let copied = inputs.iter().map(|(&val, input)| match input {
            ExecInput::DeviceDirect(tensor) if !with_less.in_place.contains(&val) => (val, ExecInput::Device(tensor.clone())),
            input => (val, input.clone()),
        });
        let copied: BTreeMap<_, _> = copied.collect();
        let mut run = |session: &mut Self, stays: bool, failed: Option<AuthorError>| {
            let (way, inputs) = if stays { (&*on_card, inputs) } else { (&*with_less, &copied) };
            let parent = parent.as_deref_mut();
            match failed {
                None => session.execute_by_plans(way, inputs, output_bindings, allow_graph_capture, drafted, parent),
                Some(err) => session.execute_finer(way, inputs, output_bindings, allow_graph_capture, drafted, parent, err),
            }
        };
        let (mut done, mut before) = (run(self, ways.stays, None), None);
        // On the card all of it takes more room there, and no RAM.
        let other = done.as_ref().is_err_and(|err| if ways.stays { err.lacks_room_on_card() } else { err.lacks_ram() });
        if other && let Err(err) = done {
            tracing::info!(ways.stays, "what a step reads or makes where it lies had no room: {err}");
            if ways.stays && ways.kept > 0 {
                self.backend.refuse(ways.kept);
            }
            ways.stays = !ways.stays;
            before = Some(err);
            done = run(self, ways.stays, None);
        }
        if let Err(err) = done {
            let [with_blocks, on_card] = if ways.stays { [before, Some(err)] } else { [Some(err), before] };
            // The way with blocks takes less of the card. The other goes finer only if that one lacks RAM.
            ways.stays = with_blocks.as_ref().is_none_or(AuthorError::lacks_ram);
            let (failed, left) = if ways.stays { (on_card, with_blocks) } else { (with_blocks, on_card) };
            done = match (failed, left) {
                (Some(err), left) => run(self, ways.stays, Some(err)).map_err(|err| match left {
                    // If neither has room, what the way with blocks lacked says more.
                    Some(with_blocks) if ways.stays && err.lacks_room_on_card() => with_blocks,
                    _ => err,
                }),
                (None, Some(err)) => Err(err),
                (None, None) => unreachable!("one of the two ended with an error"),
            };
        }
        if done.is_ok() {
            self.ways.insert(graph.fingerprint, ways);
        }
        done
    }

    /// Whether all that `graph` reads or makes where it lies can be on the card for the whole run, as it is in `on_card`, and
    /// the tensors beside its plan then: if nothing that travels is in RAM, as bringing it back costs a step more than it
    /// gains, all of it has room beside the smallest plan, and the step doesn't lose its second slot by it. Where less than a
    /// block lacks by the count, only a try tells whether it does.
    fn can_stay(
        &mut self,
        graph: &OpGraph,
        on_card: &OpGraph,
        inputs: &BTreeMap<ValId, ExecInput<'_>>,
        output_bindings: &BTreeMap<ValId, ExecOutputBinding>,
    ) -> AuthorResult<(bool, u64)> {
        for val in graph.travels.keys() {
            if let Some(ExecInput::DeviceDirect(tensor)) = inputs.get(val)
                && self.backend.tensor_store().is_in_host_ram_tier(tensor)?
            {
                return Ok((false, 0));
            }
        }
        let compiled = match self.resolve_compiled(on_card) {
            Err(err) if err.lacks_room_on_card() => return Ok((false, 0)),
            compiled => compiled?.0,
        };
        // The room has left out already what whole pages take beyond the tensors that are there, but not beyond the new ones.
        let made = surviving_bytes(on_card, output_bindings);
        let made = if on_card.leaving.is_empty() { made } else { made.max(on_card.beside) };
        let kept = self.backend.kept_bytes(&tensors_of(inputs), &BTreeSet::new()).saturating_add(made);
        let ladder = &compiled.ladder;
        let needs = ladder.taken(ladder.last()).saturating_add(kept);
        let room = self.backend.room().unwrap_or(u64::MAX);
        let nearly = needs < room.saturating_add(ladder.largest_block());
        tracing::info!(needs_mib = needs >> 20, room_mib = room >> 20, nearly, "room for all of it beside the smallest plan");
        // With room for one slot the card waits for each block it copies. If blocks that bring their own along leave room for two, that
        // is faster. A block of leeway, as less may be free than was counted, and nobody's RAM is taken for it. Moving costs 0.3 s a GB
        // once, and a step wins 0.007 to 0.05 s for each GB it copies, the least on a slow card: few steps don't earn it back (cr-808).
        const MOVING_COSTS: u64 = 40;
        let ahead = |ladder: &PlanLadder, taken: u64| Some(ladder.start(room.saturating_sub(taken), None)).filter(|&at| ladder.copies_ahead(at));
        if !graph.travels.is_empty() && ahead(ladder, kept.saturating_add(ladder.largest_block())).is_none() {
            let beside = self.backend.kept_bytes(&tensors_of(inputs), &planned_tensors(graph, inputs)).saturating_add(surviving_bytes(graph, output_bindings));
            if let Ok((with_blocks, ..)) = self.resolve_beside(graph, self.steps_own(graph, inputs))
                && let Some(at) = ahead(&with_blocks.ladder, beside)
            {
                let plan = with_blocks.ladder.plan(at)?;
                let away = graph.travels.keys().filter(|&&val| plan.away(graph, val)).filter_map(|&val| graph.value_desc(val)?.byte_len().ok()).sum::<u64>();
                let wins = compiled.ladder.plan(compiled.ladder.last())?.bytes_moved_per_step.saturating_mul(self.spec.hw_budget.steps as u64);
                let pays = wins >= away.saturating_mul(MOVING_COSTS);
                let has_ram = pays && self.backend.tensor_store().has_free_ram_for(away);
                tracing::info!(away_mib = away >> 20, pays, has_ram, "beside all of it a step has room for one slot, and with its blocks for two");
                if has_ram {
                    return Ok((false, 0));
                }
            }
        }
        Ok((needs <= room || nearly && self.backend.refused_beside.is_none_or(|refused| kept < refused), kept))
    }

    /// Runs `graph` by its plans, and if the card has less room than was counted, once more in finer pieces.
    fn execute_planned(
        &mut self,
        graph: &OpGraph,
        inputs: &BTreeMap<ValId, ExecInput<'_>>,
        output_bindings: &BTreeMap<ValId, ExecOutputBinding>,
        allow_graph_capture: bool,
        drafted: Drafted<'_>,
        mut parent: Option<&mut AuthorSession>,
    ) -> AuthorResult<(BoundExecOutput, ExecReceipt)> {
        match self.execute_by_plans(graph, inputs, output_bindings, allow_graph_capture, drafted, parent.as_deref_mut()) {
            Err(err) => self.execute_finer(graph, inputs, output_bindings, allow_graph_capture, drafted, parent, err),
            done => done,
        }
    }

    /// Begins the step of `graph` that ended with `err` again in finer pieces, as long as there are any and memory on the card is
    /// what lacks. A failed try leaves nothing behind that the next one reads.
    #[allow(clippy::too_many_arguments)]
    fn execute_finer(
        &mut self,
        graph: &OpGraph,
        inputs: &BTreeMap<ValId, ExecInput<'_>>,
        output_bindings: &BTreeMap<ValId, ExecOutputBinding>,
        allow_graph_capture: bool,
        drafted: Drafted<'_>,
        mut parent: Option<&mut AuthorSession>,
        mut err: AuthorError,
    ) -> AuthorResult<(BoundExecOutput, ExecReceipt)> {
        while self.goes_finer(graph, inputs, &err) {
            match self.execute_by_plans(graph, inputs, output_bindings, allow_graph_capture, drafted, parent.as_deref_mut()) {
                Err(again) => err = again,
                done => return done,
            }
        }
        Err(err)
    }

    fn steps_own(&self, graph: &OpGraph, inputs: &BTreeMap<ValId, ExecInput<'_>>) -> StepsOwn {
        let store = self.backend.tensor_store();
        let in_use = &read_where_they_lie(inputs) | &self.backend.running;
        // A step that reads tensors where they lie has another way with less on the card, which copies none of its own values.
        let leaving = (graph.beside == 0).then(|| store.bytes_that_can_leave(&in_use));
        StepsOwn { planned: store.bytes_on_device(&planned_tensors(graph, inputs)), leaving }
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_by_plans(
        &mut self,
        graph: &OpGraph,
        inputs: &BTreeMap<ValId, ExecInput<'_>>,
        output_bindings: &BTreeMap<ValId, ExecOutputBinding>,
        allow_graph_capture: bool,
        drafted: Drafted<'_>,
        mut parent: Option<&mut AuthorSession>,
    ) -> AuthorResult<(BoundExecOutput, ExecReceipt)> {
        let (compiled, cache_hit, key) = self.resolve_beside(graph, self.steps_own(graph, inputs))?;
        let (ladder, graph) = (&compiled.ladder, &compiled.ladder.graph);
        let runner = self
            .runner(&key)
            .with_graph_capture(allow_graph_capture)
            .with_first_plan_only(self.expert_fit.can_make_way(&graph.fingerprint));
        let mut runner = self.share_room(runner, graph, ladder, inputs, output_bindings, drafted)?;
        if parent.is_some() {
            // It makes way for this step, which has more room then.
            runner = runner.with_room(None);
        }
        let of_draft_head = matches!(drafted, Drafted::Head);
        self.backend.set_target_step((of_draft_head || self.draft_head.most_bytes > 0).then_some(self.last_step));
        if of_draft_head || parent.is_some() {
            let first = runner.first_rung(graph, ladder, &self.backend, inputs, output_bindings);
            let plan = ladder.plan(first)?;
            if of_draft_head {
                self.keep_loaded_weights(graph, plan)?;
            }
            if let Some(parent) = parent.as_deref_mut() {
                let outputs = output_bindings.iter().filter_map(|(v, b)| {
                    matches!(b, ExecOutputBinding::Device).then_some(*v)
                });
                let peak = plan.peak_vram_with_surviving_outputs(graph, outputs);
                self.make_room_for_encoder(parent, peak);
            }
        }
        let run = |backend: &mut CudaExecBackend| {
            runner.run_bound(graph, ladder, backend, inputs, output_bindings)
        };
        let (bound_out, step_down) = match run(&mut self.backend) {
            Ok(ok) => ok,
            Err(err @ (ExecError::OutOfMemory { .. } | ExecError::LadderExhausted { .. })) => {
                if let Some(parent) = parent.as_deref_mut()
                    && self.same_cuda_device_engine(parent.backend.engine())
                    && parent.has_reclaimable_storage()
                {
                    tracing::info!(
                        %err,
                        "native encoder OOM while locked parent still holds reclaimable storage; draining parent and retrying once"
                    );
                    parent.drain_ephemeral();
                    let _ = self.backend.engine().flush_pending_persistent_vram();
                    run(&mut self.backend)?
                } else {
                    return Err(err.into());
                }
            }
            Err(err) => return Err(err.into()),
        };
        self.fits.insert(key, step_down.fit);
        if !of_draft_head {
            self.last_step_bytes = step_bytes(ladder.plan(step_down.winning_tier_index)?)?;
            self.last_step = self.backend.last_step();
        }
        self.record_plan_telemetry(&compiled, step_down.winning_tier_index);
        let st = self.backend.stats();
        let receipt = ExecReceipt {
            graph_fingerprint: compiled.fingerprint(),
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

    /// Settles what gives way to a step that lacks room. While the state of all running chats fits beside the smallest
    /// plan, blocks do; if it doesn't, the other chats' state does first, once. Blocks also make way for the draft head's
    /// room if that pays, but no other chat does.
    fn share_room(
        &mut self,
        runner: OomStepDownRunner,
        graph: &OpGraph,
        ladder: &PlanLadder,
        inputs: &BTreeMap<ValId, ExecInput<'_>>,
        output_bindings: &BTreeMap<ValId, ExecOutputBinding>,
        drafted: Drafted<'_>,
    ) -> AuthorResult<OomStepDownRunner> {
        let in_use = tensors_of(inputs);
        self.backend.others_stay = false;
        if matches!(drafted, Drafted::Head) {
            // As the target's step left them.
            let fit = self.running_fit;
            if !fit {
                self.backend.running.retain(|id| in_use.contains(id));
            }
            return Ok(runner.with_room(self.step_room));
        }
        self.keeps_room = matches!(drafted, Drafted::Target { .. });
        // Experts have made way for all of it.
        if runner.first_plan_only {
            (self.running_fit, self.least_bytes, self.step_room, self.draft_head.copying) = (true, 0, None, Some([0.0; 2]));
            return Ok(runner);
        }
        let (planned, round_cost) = match drafted {
            Drafted::Target { head, state, round_cost } => {
                (self.draft_head_bytes(graph, ladder, head)?.map(|bytes| bytes.saturating_add(state)), round_cost)
            }
            _ => (Some(0), 1.0),
        };
        let for_head = planned.unwrap_or(0);
        self.draft_head.most_bytes = self.draft_head.most_bytes.max(for_head);
        // Also for a step that isn't drafted, so that the next answer needn't try.
        let head = if for_head > 0 { for_head } else { self.draft_head.most_bytes };

        let surviving = surviving_bytes(graph, output_bindings);
        self.step_room = self.backend.room();
        let room = self.step_room.unwrap_or(u64::MAX);
        let least = ladder.peak(ladder.last()).saturating_add(surviving);
        self.least_bytes = least;
        let in_plans = planned_tensors(graph, inputs);
        let store = self.backend.tensor_store();
        let on_device = store.resident_tensor_bytes().saturating_sub(store.bytes_on_device(&in_plans));
        self.backend.tensors_must_leave = least.saturating_add(on_device) > room;
        let most = self.backend.tensor_bytes();
        let [all, alone] = if runner.all_fit(ladder, room, most.saturating_add(surviving).saturating_add(head)) {
            [most; 2]
        } else {
            let all = self.backend.kept_bytes(&in_use, &in_plans);
            let running = std::mem::take(&mut self.backend.running);
            let alone = self.backend.kept_bytes(&in_use, &in_plans);
            self.backend.running = running;
            [all, alone]
        };
        let fit = least.saturating_add(all) <= room;
        let kept = if fit { all } else { alone };
        // Blocks that a prompt's step loads for itself push out what the answer's steps read, and they load that again. A long
        // prompt's earlier pieces would only copy more blocks for it, each of them.
        let counted_with_head: &[_] = if for_head > 0 { &self.draft_head.weights } else { &[] };
        let others = if self.ends_prompt { self.backend.loaded_beside(graph, counted_with_head) } else { 0 };
        let others = Some(others).filter(|others| least.saturating_add(kept).saturating_add(*others) <= room).unwrap_or(0);
        self.backend.others_stay = others > 0;
        let head_fits = |kept: u64| least.saturating_add(kept).saturating_add(head) <= room;
        // By the best plan for each, as the last one may have left the head its room already.
        let lacked = runner.start(ladder, room, 0).1;
        let counted = |kept: u64| ladder.start(room.saturating_sub(kept + surviving + lacked + others), None);
        let beside = kept + surviving + others;
        let without = runner.keeping_free(others).first_or(counted(kept), ladder, &self.backend, room, beside, &in_use);
        let mut with = counted(kept + head);
        let mut rounding = 0;
        if with > 0 && self.backend.has_weights(&self.draft_head.weights) {
            rounding = self.draft_head.rounding;
            with = counted(kept + head.saturating_sub(rounding));
        }
        let copying = |rung: usize| COPY_TO_COMPUTE * ladder.copied_share(rung);
        let has_room = planned.is_some() && (head == 0 || head_fits(kept));
        self.draft_head.copying = has_room.then(|| [copying(without), copying(with)]);
        self.draft_head.room_bytes = room;
        let pays = self.draft_head.cost(round_cost).is_some();
        self.keeps_room &= pays || !head_fits(alone);
        let keep_free = if pays { for_head.saturating_sub(rounding) } else { 0 };
        if !fit {
            self.backend.running.retain(|id| in_use.contains(id));
        }
        self.running_fit = fit;
        Ok(runner.keeping_free(keep_free + others).with_room(self.step_room))
    }

    /// [`Self::count_draft_head`], once for the same two steps. `None` if the head's can't be planned.
    fn draft_head_bytes(&mut self, graph: &OpGraph, ladder: &PlanLadder, head: &OpGraph) -> AuthorResult<Option<u64>> {
        let steps = Some((graph.fingerprint, head.fingerprint));
        if self.draft_head.steps != steps {
            self.draft_head.bytes = match self.count_draft_head(graph, ladder, head) {
                Ok(bytes) => Some(bytes),
                Err(
                    err @ (AuthorError::Cancelled
                    | AuthorError::Plan(PlanError::Cancelled)
                    | AuthorError::Exec(ExecError::Cancelled)),
                ) => return Err(err),
                Err(_) => None,
            };
            self.draft_head.steps = steps;
        }
        Ok(self.draft_head.bytes)
    }

    /// What the step `head` of a draft head takes beside one of `graph`: the weights that only it reads, with a quarter
    /// more for whole pages and captured graphs, and what its activations need beyond those of `graph`.
    fn count_draft_head(&mut self, graph: &OpGraph, ladder: &PlanLadder, head: &OpGraph) -> AuthorResult<u64> {
        let (compiled, ..) = self.resolve_compiled(head)?;
        let shared = graph.weight_bytes(true);
        let own = head.weight_bytes(true).into_iter().filter(|(key, _)| !shared.contains_key(key));
        let (weights, own): (Vec<_>, Vec<_>) = own.unzip();
        let rounding = own.iter().map(|bytes| bytes.next_multiple_of(VMM_PAGE_GRANULARITY_BYTES) - bytes).sum::<u64>();
        let own = own.iter().sum::<u64>();
        (self.draft_head.weights, self.draft_head.rounding) = (weights, rounding.min(own / 4));
        let [arena, ..] = resident_step_bytes(graph, ladder)?;
        let activations = resident_step_bytes(&compiled.ladder.graph, &compiled.ladder)?.iter().sum::<u64>();
        Ok(own + own / 4 + activations.saturating_sub(arena))
    }

    /// [`DraftHead::cost`] beside the last step, or `on_card` if there is so much more or less room by now that it may be
    /// another. `None` also if experts leave a draft head no room, and can't.
    pub(crate) fn drafting_cost(&self, on_card: f64) -> Option<f64> {
        let head = &self.draft_head;
        let other_room = || self.backend.room().is_none_or(|room| room.abs_diff(head.room_bytes) >= head.most_bytes);
        let cost = head.cost(on_card).or_else(|| (head.bytes.is_some() && other_room()).then_some(on_card));
        cost.filter(|_| self.experts_leave_room_to_draft())
    }

    fn experts_leave_room_to_draft(&self) -> bool {
        if self.expert_fit.layers.is_empty() || !self.target().is_cuda {
            return true;
        }
        let Some(free) = self.free_gpu_bytes() else { return true };
        // The system is asked how much RAM is free only if that matters, as this is called every round.
        let enough = |bytes| bytes >= AUTO_DRAFT_MIN_VRAM_HEADROOM_BYTES;
        enough(free) || enough(free + self.expert_bytes_that_can_leave())
    }

    /// How much more may go onto the GPU by what is free, the engine's limit and the request's own. On the CPU only the
    /// request's limit counts, and `None` says that it has none.
    pub(crate) fn free_gpu_bytes(&self) -> Option<u64> {
        let (engine, budget) = (self.backend.engine(), &self.spec.hw_budget);
        let pinned = self.backend.resident_pinned_bytes();
        let Some((used, total)) = engine.mem_info_for_run().filter(|_| self.target().is_cuda) else {
            return Some(budget.effective_cap_bytes()).filter(|&cap| cap > 0).map(|cap| cap.saturating_sub(pinned));
        };
        let caps = [Some(engine.vram_budget_bytes()), budget.vram_cap_bytes];
        let cap = caps.into_iter().flatten().filter(|&cap| cap > 0).min().unwrap_or(u64::MAX);
        Some(total.min(cap).saturating_sub(used).min(cap.saturating_sub(pinned)))
    }

    /// Refuses a step by `plan` if weights that the target's last one read would have to leave the device for it, or for
    /// the target's next one once its own are there.
    fn keep_loaded_weights(&mut self, graph: &OpGraph, plan: &CompiledPlan) -> AuthorResult<()> {
        let bytes = self.backend.bytes_beside_weights(graph, plan, self.last_step_bytes)?;
        self.backend.idle_tensors_make_way(bytes);
        let needed = plan.resident_weights(graph).map(|weight| weight.scoped_cache_key()).collect();
        if self.backend.weights_stay_beside(bytes, self.last_step, &needed) {
            return Ok(());
        }
        self.lacked_room_bytes = self.keeps_room.then_some(bytes);
        let location = "a step that may push no weights off the device".to_owned();
        let asked = self.backend.resident_pinned_bytes().saturating_add(bytes);
        Err(ExecError::past_limit(location, asked, self.backend.memory_limit().unwrap_or(0)).into())
    }

    /// Whether what [`Self::keep_loaded_weights`] last refused might fit by now, if experts leave for it.
    pub(super) fn may_have_room_now(&self) -> bool {
        self.lacked_room_bytes.is_none_or(|bytes| {
            let stay_beside = |bytes| self.backend.weights_stay_beside(bytes, self.last_step, &BTreeSet::new());
            stay_beside(bytes) || stay_beside(bytes.saturating_sub(self.expert_bytes_that_can_leave()))
        })
    }

    /// Zero-allocation warm CUDA Graph single-token decode fast path: replays the exact last
    /// captured single-output plan directly without rebuilding `BTreeMap` bindings, re-cloning
    /// `DeviceTensorId`s, or touching the LRU plan cache (`cr-445`).
    pub(crate) fn try_replay_warm_decode_graph(
        &mut self,
        fingerprint: GraphFingerprint,
        host_inputs: &[&[u8]],
        direct_handles: &[&DeviceTensorId],
    ) -> AuthorResult<Option<Vec<u8>>> {
        if self.spec.is_cancelled() {
            return Err(AuthorError::Cancelled);
        }
        // What this passes by is where RAM or a live VRAM cap is given back.
        if self.has_pending_live_vram_cap()
            || self.backend.tensor_store().host_ram_budget().owed_bytes().0 > 0
        {
            return Ok(None);
        }
        self.sync_store_if_mutated();
        let out =
            self.backend.try_replay_warm_decode_graph(fingerprint, host_inputs, direct_handles)?;
        if out.is_some() {
            self.plan_cache_hits = self.plan_cache_hits.saturating_add(1);
            self.expert_fit.steps += 1;
        }
        Ok(out)
    }
}

impl Drop for AuthorSession {
    fn drop(&mut self) {
        self.leave_saved_chats(u64::MAX);
        self.clear_llm_prefix_cache();
        self.clear_reusable_cache();
        copies_ahead::drop_all_of(self.tensor_store().store_id());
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
    use crate::author::{HostTensor, Net, OperationId};

    fn ready<F: IntoFuture>(f: F) -> F::Output {
        let mut f = std::pin::pin!(f.into_future());
        match f.as_mut().poll(&mut Context::from_waker(Waker::noop())) {
            Poll::Ready(x) => x,
            Poll::Pending => panic!("unexpected suspension in synchronous CPU control"),
        }
    }

    fn make_spec(i: u64, steps: usize) -> RequestSpec {
        let budget = HardwareBudget {
            usable_vram_bytes: 64 * 1024 * 1024,
            vram_cap_bytes: None,
            steps,
        };
        RequestSpec::new(i, OperationId::new("test", "advance"), budget)
    }

    /// How long a chat can get is asked before the model's first step, when its recorded steps have all experts, and after it, when they have
    /// those that stay on the card by then.
    #[test]
    fn a_step_counts_the_fewest_experts_before_the_models_first_and_after_it() {
        use crate::exec::expert_slots::tests::{graph, mixture};
        let store = mixture();
        let mut s = AuthorSession::new(Engine::cpu(SmArch::Sm120), make_spec(1, 1));
        s.rebind_weights(Arc::clone(&store));
        let whole = graph(&store, 1);
        let first = s.step_bytes(&whole, None, u64::MAX).unwrap();
        s.expert_fit = ExpertFit::of(whole.expert_layers(), s.weights_revision_pair());
        for slots in [32, 16, 7] {
            let now = whole.clone().with_expert_slots(SlotLayers::every(slots)).unwrap();
            assert_eq!(s.step_bytes(&now, None, u64::MAX).unwrap(), first, "with {slots} on the card");
        }
        let without_ram = s.step_bytes(&whole, None, 0).unwrap();
        assert!(without_ram[0] > first[0], "without RAM for them all experts stay on the card");
        assert_eq!((without_ram[2], first[2]), (first[0], first[0]), "with it they don't");
        let (table, stride) = (1536, 131_040);
        let head = whole.clone().with_expert_slots(SlotLayers::every(8)).unwrap();
        for (head, more) in [(&whole, 0), (&head, table + 8 * stride)] {
            assert_eq!(s.step_bytes(&whole, Some(head), u64::MAX).unwrap(), [first[0] + more, first[1], first[0] + more], "what both read counts once");
        }
        s.bound_slot_adapter_digests.insert("model".into(), [1; 32]);
        let [adapted, ..] = s.step_bytes(&whole, None, u64::MAX).unwrap();
        let all = whole.pinned_weight_bytes;
        assert!((all..all + (8 << 20)).contains(&adapted), "adapted experts stay, and count once: {adapted} for {all}");
    }

    /// Blocks whose attention reads keys and values of 8,192 rows that travel with their block, with room for all beside; the shape
    /// of each, and the weights.
    fn blocks_that_read_kept_rows(blocks: usize) -> (OpGraph, TensorDesc, Arc<CheckpointWeightStore>) {
        use crate::exec::graph::{AttentionMask, AttentionParams};
        const ROWS: usize = 8192;
        const HIDDEN: usize = 128;
        let store = Arc::new(CheckpointWeightStore::new());
        for name in ["to_q", "to_k", "to_v", "to_out"] {
            for i in 0..blocks {
                let key = format!("blocks.{i}.{name}.weight");
                store.insert_f32("model", key, [HIDDEN, HIDDEN], &vec![0.0; HIDDEN * HIDDEN]).unwrap();
            }
        }
        let kept = TensorDesc::contiguous([1, ROWS, 4, HIDDEN / 4], crate::DType::F32);
        let x = TensorDesc::contiguous([ROWS, HIDDEN], crate::DType::F32);
        let names: Vec<String> = (0..blocks).flat_map(|i| [format!("k{i}"), format!("v{i}")]).collect();
        let inputs: Vec<(&str, TensorDesc)> = std::iter::once(("x", x)).chain(names.iter().map(|name| (name.as_str(), kept.clone()))).collect();
        let graph = Net::record(&inputs, &store, |net, xs| {
            (0..blocks).try_fold(xs[0], |x, i| {
                net.block(i, "blocks", |net| {
                    let split = |name: &str| net.reshape(net.linear(name, x, HIDDEN)?, [1, ROWS, 4, HIDDEN / 4]);
                    let k = net.concat(&[xs[1 + 2 * i], split("to_k")?], 1)?;
                    let v = net.concat(&[xs[2 + 2 * i], split("to_v")?], 1)?;
                    let params =
                        AttentionParams { heads: 4, kv_heads: 4, head_dim: HIDDEN / 4, mask: AttentionMask::Dense, scale: None };
                    let attended = net.reshape(net.attention(split("to_q")?, k, v, params)?, [ROWS, HIDDEN])?;
                    net.add(x, net.linear("to_out", attended, HIDDEN)?)
                })
            })
        })
        .unwrap();
        let read = graph.inputs[1..].iter().copied().collect();
        (graph.with_in_place(read).with_room_beside(), kept, store)
    }

    /// All keys and values stay on the card only if the step still copies a block while it computes the one before: with room for one
    /// slot beside them they go with their blocks, which leaves room for two (cr-808). Not if an idle model had to give its RAM for that.
    #[test]
    fn keys_and_values_dont_take_the_second_slot() {
        static ASKED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let (graph, kept, store) = blocks_that_read_kept_rows(6);
        let mut session = AuthorSession::new(Engine::cpu(SmArch::Sm120), make_spec(1, 2000));
        session.rebind_weights(store);
        let ram = varena::PinnedHostBudget::with_limit(48 << 20);
        ram.asks_idle(|_, _| _ = ASKED.fetch_add(1, std::sync::atomic::Ordering::Relaxed));
        session.backend_mut().tensor_store_and_engine_mut().0.set_host_ram_budget(Arc::clone(&ram));
        let tensors = [(); 12].map(|()| session.backend_mut().import_tensor(kept.clone(), &vec![0; 4 << 20]).unwrap());
        let inputs: BTreeMap<_, _> = graph.inputs[1..].iter().copied().zip(tensors.map(ExecInput::DeviceDirect)).collect();
        let on_card = graph.clone().with_all_beside();
        let ladder = session.resolve_compiled(&on_card).unwrap().0.ladder.clone();
        let beside = session.backend().kept_bytes(&tensors_of(&inputs), &BTreeSet::new());
        let two_slots = (0..=ladder.last()).rev().find(|&at| ladder.copies_ahead(at)).unwrap();
        let [one_slot, two_slots] = [ladder.last(), two_slots].map(|at| ladder.taken(at) + beside);
        assert!(one_slot < two_slots);
        let mut stays = |room: u64| {
            session.backend_mut().config_mut().oom_limit_bytes = Some(room);
            session.can_stay(&graph, &on_card, &inputs, &BTreeMap::new()).unwrap().0
        };
        assert!(!stays(one_slot) && !stays(two_slots - 1), "one slot beside them");
        assert!(stays(two_slots + ladder.largest_block()), "two, and a block of leeway");
        let idle = ram.try_reserve(48 << 20).unwrap();
        assert!(stays(one_slot) && ASKED.load(std::sync::atomic::Ordering::Relaxed) == 0, "an idle model has the RAM, and keeps it");
        drop(idle);
        assert!(!stays(one_slot));
        session.spec.hw_budget.steps = 4;
        assert!(session.can_stay(&graph, &on_card, &inputs, &BTreeMap::new()).unwrap().0, "four steps don't earn the moving back");
    }

    /// With all it reads on the card a step finds no room: it goes whole with its blocks taking their own along, and only if
    /// that has none either it goes finer (cr-741). That way does, or the one on the card if there's no RAM for the other.
    #[test]
    fn both_ways_of_a_step_are_tried_whole_before_it_goes_finer() {
        let (graph, kept, store) = blocks_that_read_kept_rows(2);
        for ram_to_travel in [true, false] {
            let mut session = AuthorSession::new(Engine::cpu(SmArch::Sm120), make_spec(1, 1));
            session.rebind_weights(store.clone());
            let tensors = [(); 4].map(|()| session.backend_mut().import_tensor(kept.clone(), &vec![0; 4 << 20]).unwrap());
            let x = vec![0; 4 << 20];
            let mut inputs: BTreeMap<_, _> = graph.inputs[1..].iter().copied().zip(tensors.map(ExecInput::DeviceDirect)).collect();
            inputs.insert(graph.inputs[0], ExecInput::Host(&x));
            session.backend_mut().inject_oom_above = Some((0, u32::MAX, crate::Memory::Gpu));
            session.backend_mut().inject_no_ram_to_travel = !ram_to_travel;
            let err = session.execute_graph_with_bindings(&graph, &inputs, &BTreeMap::new()).unwrap_err();
            assert_eq!(err.lacks_ram(), !ram_to_travel, "what the way with blocks lacked says more: {err}");
            let mut tried = std::mem::take(&mut session.backend_mut().refused_plans);
            tried.dedup();
            let whole = graph.nodes.len();
            assert_eq!(tried[..2], [(0, whole), (4, whole)], "what travels, and how many nodes: {tried:?}");
            let finer = if ram_to_travel { 4 } else { 0 };
            assert!(tried.len() > 2 && tried[2..].iter().all(|&(travels, nodes)| travels == finer && nodes > whole), "{tried:?}");
        }
    }

    /// A step reads a large tensor only to cut some rows out of it at its start, as H3 does with a clip's (cr-732). Where it doesn't fit
    /// beside that tensor, the tensor goes to RAM and the step goes as before; its own values only wait there if that isn't enough,
    /// and then they're counted with the tensor gone. The next step takes the same plans. If the card has less than was counted, the
    /// step goes on from the finest groups of heads to that as well.
    #[test]
    fn what_a_step_copies_in_leaves_the_card_before_its_values_wait_in_ram() {
        use crate::exec::graph::{AttentionMask, AttentionParams};
        // The projection behind the attention goes in parts of 128 rows or more.
        const ROWS: usize = 512;
        crate::exec::heads::CUT_FROM.set(Some(ROWS));
        const HIDDEN: usize = 32;
        const HEADS: usize = 64;
        const WIDTH: usize = 64;
        const MIB: u64 = 1 << 20;
        let numbers = |count: usize, seed: u32| -> Vec<f32> { (0..count as u32).map(|i| ((i + 1).wrapping_mul(2_654_435_761).wrapping_add(seed) >> 8) as f32 / (1 << 23) as f32 - 1.0).collect() };
        let bytes = |count: usize, seed: u32| -> Vec<u8> { numbers(count, seed).iter().flat_map(|number| number.to_le_bytes()).collect() };
        let store = Arc::new(CheckpointWeightStore::new());
        for (seed, (name, shape)) in [("to_q", [HEADS * WIDTH, HIDDEN]), ("to_k", [HEADS * WIDTH, HIDDEN]), ("to_v", [HEADS * WIDTH, HIDDEN]), ("to_out", [HIDDEN, HEADS * WIDTH])].into_iter().enumerate() {
            store.insert_f32("model", format!("blocks.0.{name}.weight"), shape, &numbers(HIDDEN * HEADS * WIDTH, seed as u32)).unwrap();
        }
        // 4 MiB, and 8 for each of Q, K, V and what the attention gives.
        let (given, x) = (TensorDesc::contiguous([32_768, HIDDEN], crate::DType::F32), TensorDesc::contiguous([ROWS / 2, HIDDEN], crate::DType::F32));
        let graph = Net::record(&[("given", given.clone()), ("x", x)], &store, |net, xs| {
            let x = net.concat(&[net.slice(xs[0], 0, 64, ROWS / 2)?, xs[1]], 0)?;
            net.block(0, "blocks", |net| {
                let split = |name: &str| net.reshape(net.linear(name, x, HEADS * WIDTH)?, [1, ROWS, HEADS, WIDTH]);
                let params = AttentionParams { heads: HEADS, kv_heads: HEADS, head_dim: WIDTH, mask: AttentionMask::Dense, scale: None };
                let attended = net.reshape(net.attention(split("to_q")?, split("to_k")?, split("to_v")?, params)?, [ROWS, HEADS * WIDTH])?;
                net.add(x, net.linear("to_out", attended, HIDDEN)?)
            })
        })
        .unwrap();
        let session = |limit: u64| {
            let mut session = AuthorSession::new(Engine::cpu(SmArch::Sm120), make_spec(1, 1));
            session.rebind_weights(store.clone());
            session.spec.hw_budget.usable_vram_bytes = limit;
            session.backend_mut().config_mut().oom_limit_bytes = Some(limit);
            session
        };
        let run = |limit: u64, refused_above: Option<u64>| {
            let mut session = session(limit);
            let tensor = session.backend_mut().import_tensor(given.clone(), &bytes(32_768 * HIDDEN, 7)).unwrap();
            let x = bytes(ROWS / 2 * HIDDEN, 8);
            let inputs = BTreeMap::from([(graph.inputs[0], ExecInput::Device(tensor.clone())), (graph.inputs[1], ExecInput::Host(&x))]);
            session.backend_mut().inject_oom_above = refused_above.map(|bytes| (bytes, u32::MAX, crate::Memory::Gpu));
            let mut made = Vec::new();
            for again in if limit < 1 << 30 { &[false, true][..] } else { &[false] } {
                let (done, receipt) = session.execute_graph_with_bindings(&graph, &inputs, &BTreeMap::new()).unwrap();
                assert!(receipt.cache_hit || !*again, "{} MiB", limit / MIB);
                made.push(done.host_outputs[&graph.outputs[0]].clone());
            }
            assert!(made.iter().all(|step| *step == made[0]));
            let own = session.steps_own(&graph, &inputs);
            let waits = session.resolve_beside(&graph, own).unwrap().0.ladder.primary().unwrap().arena.ram_bytes;
            (made.remove(0), session.backend().tensor_store().is_in_host_ram_tier(&tensor).unwrap(), waits)
        };
        let least = |room: u64, leaving: Option<u64>| session(1 << 30).plans_for(&graph, room, leaving).unwrap().0.least_bytes().unwrap();
        let in_groups = least(0, None);
        let with_values_in_ram = least(in_groups - 1, Some(0));
        assert!(with_values_in_ram + 2 * MIB <= in_groups, "{with_values_in_ram} with values in RAM, {in_groups} without");
        let (whole, away, waits) = run(1 << 30, None);
        assert!(!away && waits == 0);
        // 2 MiB more than the step needs, where the tensor beside it has 4.
        let (made, away, waits) = run(in_groups + 2 * MIB, None);
        assert!(made == whole && away && waits == 0, "away {away}, {waits} bytes wait");
        let (made, away, waits) = run(with_values_in_ram + MIB, None);
        assert!(made == whole && away && waits > 0, "away {away}, {waits} bytes wait");
        // Groups of heads fit by the count, once the tensor has left or beside it, and the card doesn't have it.
        for limit in [in_groups + 2 * MIB, in_groups + 6 * MIB] {
            let (made, _, waits) = run(limit, Some(in_groups - 1));
            assert!(made == whole && waits > 0, "{waits} bytes wait with {} MiB", limit / MIB);
        }
        crate::exec::heads::CUT_FROM.set(None);
    }

    #[test]
    fn what_travels_with_blocks_leaves_a_steps_attention_whole() {
        let (graph, kept, store) = blocks_that_read_kept_rows(2);
        assert_eq!(graph.travels.len(), 4);

        let mut session = AuthorSession::new(Engine::cpu(SmArch::Sm120), make_spec(1, 1));
        session.rebind_weights(store);
        let whole = session.plans_that_fit(&graph, StepsOwn::default()).unwrap().0;
        assert_eq!(whole.graph.nodes.len(), graph.nodes.len());
        // Its output, and 2 MiB to spare.
        session.spec.hw_budget.usable_vram_bytes = whole.least_bytes().unwrap() + (6 << 20);
        let tensors = [(); 4].map(|()| session.backend_mut().import_tensor(kept.clone(), &vec![0; 4 << 20]).unwrap());
        let (beside, _) = session.plans_that_fit(&graph, StepsOwn::default()).unwrap();
        assert!(beside.graph.nodes.len() > graph.nodes.len(), "beside as much of others' it doesn't");
        // While they lie on the card, the next step takes the same plans.
        assert_eq!([(); 2].map(|()| session.resolve_beside(&graph, StepsOwn { planned: 16 << 20, leaving: None }).unwrap().1), [false, true]);
        let bound = graph.inputs[1..].iter().copied().zip(tensors.map(ExecInput::DeviceDirect)).collect();
        // What it reads where it lies has another way, so none of its own values go to RAM for that.
        assert!(session.steps_own(&graph.clone().with_all_beside(), &bound).leaving.is_none());
        // Without its first input the step is planned, but doesn't run.
        assert!(session.execute_planned(&graph, &bound, &BTreeMap::new(), false, Drafted::No, None).is_err());
        let (planned, cached, _) = session.resolve_compiled(&graph).unwrap();
        assert!(cached);
        assert_eq!(planned.ladder.graph.nodes.len(), graph.nodes.len(), "it fits whole");
    }

    const BLOCK: u64 = 4 << 20;

    /// A session whose model is eight blocks of [`BLOCK`] bytes, steps that read state as large as a block and run all
    /// eight or one, and what the first one's largest and smallest plan take without that.
    fn eight_blocks() -> (AuthorSession, [OpGraph; 2], [u64; 2]) {
        eight_blocks_of(1024)
    }

    fn eight_blocks_of(dim: usize) -> (AuthorSession, [OpGraph; 2], [u64; 2]) {
        steps_of_eight_blocks(dim, [8, 1])
    }

    /// Steps that read the first so many blocks, and the first one's largest and smallest plan. Each block has `dim * dim * 4`
    /// bytes, as has the state.
    fn steps_of_eight_blocks(dim: usize, reads: [usize; 2]) -> (AuthorSession, [OpGraph; 2], [u64; 2]) {
        let store = Arc::new(CheckpointWeightStore::new());
        for i in 0..8 {
            store.insert_f32("model", format!("blocks.{i}.proj.weight"), [dim, dim], &vec![0.0; dim * dim]).unwrap();
        }
        let state = [("x", TensorDesc::contiguous([dim, dim], crate::DType::F32))];
        let [graph, other] = reads.map(|blocks| {
            Net::record(&state, &store, |net, xs| {
                let row = net.slice(xs[0], 0, 0, 1)?;
                (0..blocks).try_fold(row, |h, i| net.block(i, "blocks", |b| b.linear("proj", h, dim)))
            })
            .unwrap()
        });
        let mut session = AuthorSession::new(Engine::cpu(SmArch::Sm120), make_spec(1, 1));
        session.rebind_weights(store);
        let ladder = Arc::clone(&session.resolve_compiled(&graph).unwrap().0);
        let peaks = [ladder.ladder.peak(0), ladder.ladder.peak(ladder.ladder.last())];
        (session, [graph, other], peaks)
    }

    /// A step that reads the state `of` beside the other `chats`. Returns the blocks it streamed, the tensors in host
    /// memory, and whether all chats fit.
    fn word(session: &mut AuthorSession, graph: &OpGraph, chats: &[DeviceTensorId], of: usize) -> (u64, u64, bool) {
        session.keep_running(chats.iter().map(DeviceTensorId::id));
        let inputs = BTreeMap::from([(graph.inputs[0], ExecInput::Device(chats[of].clone()))]);
        let receipt = session.execute_graph_with_bindings_capture(graph, &inputs, &BTreeMap::new(), false).unwrap().1;
        assert_eq!(receipt.step_downs, 0);
        let away = session.stats().host_ram_tier_bytes / BLOCK;
        (receipt.streamed_bytes_h2d_last_run / BLOCK, away, session.running_fit())
    }

    /// The second chat's state went to host memory at each word of the first, and came back at each of its own.
    #[test]
    fn two_chats_that_fit_take_turns_with_fewer_blocks() {
        let (mut session, [graph, _], [all, least]) = eight_blocks();
        let state = graph.value_desc(graph.inputs[0]).unwrap().clone();
        let chats = [(); 2].map(|()| session.import_tensor(state.clone(), &vec![0; BLOCK as usize]).unwrap());
        let mut word = |limit: u64, chat: usize| {
            session.backend_mut().config_mut().oom_limit_bytes = Some(limit);
            word(&mut session, &graph, &chats, chat)
        };
        for chat in [0, 1, 0, 1] {
            assert_eq!(word(all + 2 * BLOCK, chat), (0, 0, true));
            assert_eq!(word(all + BLOCK, chat), (3, 0, true), "one block less, and two slots");
            assert_eq!(word(least + 2 * BLOCK, chat).1, 0);
        }
        // Not beside the smallest plan either, so the worker lets one answer go on to its end.
        assert_eq!(word(least + BLOCK, 0), (8, 1, false));
        assert_eq!(word(least + BLOCK, 0), (8, 1, false));
    }

    /// Every word failed first, which also drops its captured graph.
    #[test]
    fn a_plan_that_lacked_ram_is_tried_again_by_the_next_request() {
        let (mut session, [graph, _], [all, _]) = eight_blocks();
        let state = graph.value_desc(graph.inputs[0]).unwrap().clone();
        let chat = session.import_tensor(state, &vec![0; BLOCK as usize]).unwrap();
        let inputs = BTreeMap::from([(graph.inputs[0], ExecInput::Device(chat))]);
        let mut words = |lacks_ram: bool| {
            session.backend_mut().inject_oom_above = lacks_ram.then_some((all - 1, u32::MAX, crate::Memory::Ram));
            let words = [(); 3].map(|()| {
                let ran = session.execute_graph_with_bindings_capture(&graph, &inputs, &BTreeMap::new(), false);
                let receipt = ran.unwrap().1;
                (receipt.step_downs, receipt.streamed_bytes_h2d_last_run / BLOCK)
            });
            session.settle_request_keep_warm(true);
            words
        };
        assert_eq!(words(true), [(1, 3), (0, 3), (0, 3)]);
        assert_eq!(words(true), [(1, 3), (0, 3), (0, 3)]);
        assert_eq!(words(false), [(0, 0); 3]);
    }

    /// A second chat that began pushed the first one's state to host memory, or its own, and nothing brought it back.
    #[test]
    fn a_chat_that_begins_takes_the_place_of_what_idles_then_of_blocks() {
        let (mut session, [graph, _], [all, least]) = eight_blocks();
        let state = graph.value_desc(graph.inputs[0]).unwrap().clone();
        session.backend_mut().config_mut().oom_limit_bytes = Some(all + 2 * BLOCK);
        let idle = session.import_tensor(state.clone(), &vec![0; BLOCK as usize]).unwrap();
        let mut chats = vec![session.alloc_zeroed_tensor_to_grow(state.clone(), 0).unwrap()];
        assert_eq!(word(&mut session, &graph, &chats, 0), (0, 0, true));
        // After the idle tensor and before blocks goes the working memory, for which `all` counts as much as a block.
        for blocks_gone in [0, 0, 1] {
            chats.push(session.alloc_zeroed_tensor_to_grow(state.clone(), 0).unwrap());
            let stats = session.stats();
            assert_eq!((stats.host_ram_tier_bytes / BLOCK, stats.pinned_weights_evicted_total), (1, blocks_gone));
        }
        assert!(session.tensor_store().is_in_host_ram_tier(&idle).unwrap());
        assert_eq!(word(&mut session, &graph, &chats, 1), (4, 1, true), "two blocks less, and two slots");

        for (limit, away) in [(least + BLOCK - 1, 1), (all + 5 * BLOCK, 0)] {
            session.backend_mut().config_mut().oom_limit_bytes = Some(limit);
            session.bring_back(&[(idle.clone(), 0)]).unwrap();
            assert_eq!(session.stats().host_ram_tier_bytes / BLOCK, away, "back once it fits");
        }
    }

    /// On a full card each layer's state pushed out that of the layers before it.
    #[test]
    fn state_that_comes_back_stays_and_blocks_make_way() {
        let (mut session, [graph, _], [all, least]) = eight_blocks();
        let state = graph.value_desc(graph.inputs[0]).unwrap().clone();
        let chats = [(); 5].map(|()| session.import_tensor(state.clone(), &vec![0; BLOCK as usize]).unwrap());
        let mut bring_back = |limit: u64, running: &[DeviceTensorId], back: &[DeviceTensorId]| {
            session.backend_mut().config_mut().oom_limit_bytes = Some(limit);
            let (_, _, fit) = word(&mut session, &graph, running, 0);
            let gone = session.stats().pinned_weights_evicted_total;
            session.bring_back(&back.iter().map(|tensor| (tensor.clone(), 0)).collect::<Vec<_>>()).unwrap();
            let stats = session.stats();
            (fit, stats.host_ram_tier_bytes / BLOCK, stats.pinned_weights_evicted_total - gone)
        };
        assert_eq!(bring_back(all + BLOCK, &chats[..1], &chats[1..3]), (true, 2, 1), "the working memory and a block left");
        // There's no room for all: the one whose turn it was leaves, not a block.
        assert_eq!(bring_back(least + 4 * BLOCK, &chats, &chats[1..]), (false, 1, 0));
        assert!(session.tensor_store().is_in_host_ram_tier(&chats[0]).unwrap());
    }

    /// A chat that grew pushed its own rows off the card, untouched longest, and not those of the one that ran after it.
    #[test]
    fn a_chat_that_grows_keeps_its_rows_longer_than_the_others() {
        let (mut session, [graph, _], [_, least]) = eight_blocks();
        let state = graph.value_desc(graph.inputs[0]).unwrap().clone();
        session.backend_mut().config_mut().oom_limit_bytes = Some(least + 2 * BLOCK);
        let chats = [(); 2].map(|()| session.import_tensor(state.clone(), &vec![0; BLOCK as usize]).unwrap());
        for chat in [0, 1] {
            assert_eq!(word(&mut session, &graph, &chats, chat).1, 0);
        }
        session.backend_mut().leave_last(chats[..1].iter());
        let mut more = Vec::new();
        while session.stats().host_ram_tier_bytes == 0 {
            more.push(session.alloc_zeroed_tensor_to_grow(state.clone(), 0).unwrap());
        }
        let away = |tensor| session.tensor_store().is_in_host_ram_tier(tensor).unwrap();
        assert_eq!([&chats[0], &chats[1], &more[0]].map(away), [false, true, false]);
    }

    /// A saved chat has these rows too, and such ones leave the card first. But a running one writes behind them.
    #[test]
    fn rows_that_a_chat_writes_behind_stay_longer_than_blocks() {
        for (from, stay) in [(10, true), (9, false)] {
            let (mut session, [graph, _], [all, _]) = eight_blocks();
            let state = graph.value_desc(graph.inputs[0]).unwrap().clone();
            session.backend_mut().config_mut().oom_limit_bytes = Some(all + BLOCK);
            let chat = session.import_tensor(state.clone(), &vec![0; BLOCK as usize]).unwrap();
            session.retain_saved(&chat, 10).unwrap();
            assert_eq!(session.backend_mut().write_behind(&chat, (1, 1), from), stay, "10 tokens are saved");
            if stay {
                assert!(!session.backend_mut().write_behind(&chat, (1, 2), 10), "one does already");
            }
            word(&mut session, &graph, std::slice::from_ref(&chat), 0);
            // The working memory makes room for one of these.
            for _ in 0..2 {
                session.alloc_zeroed_tensor_to_grow(state.clone(), 0).unwrap();
            }
            assert_eq!(session.tensor_store().is_in_host_ram_tier(&chat).unwrap(), !stay);
            assert_eq!(session.stats().pinned_weights_evicted_total > 0, stay, "blocks left instead");
        }
    }

    /// Two saved chats and a running one, for which the card has room only without them, and RAM for so many.
    fn two_saved_chats(ram: u64) -> (AuthorSession, OpGraph, [DeviceTensorId; 3], Arc<varena::PinnedHostBudget>) {
        let (mut session, [graph, _], [_, least]) = eight_blocks();
        let ram = varena::PinnedHostBudget::with_limit((ram * BLOCK) as usize);
        session.backend_mut().set_host_ram_tier_budget(Arc::clone(&ram));
        session.backend_mut().config_mut().oom_limit_bytes = Some(least + BLOCK);
        let state = graph.value_desc(graph.inputs[0]).unwrap().clone();
        let chats = [(); 3].map(|()| session.import_tensor(state.clone(), &vec![0; BLOCK as usize]).unwrap());
        for saved in &chats[..2] {
            session.retain_saved(saved, 10).unwrap();
            session.release_tensor(saved).unwrap();
        }
        (session, graph, chats, ram)
    }

    #[test]
    fn a_saved_chat_that_finds_no_ram_takes_an_older_ones_place() {
        for (ram, kept) in [(2, [true; 3]), (1, [false, true, true]), (0, [false, false, true])] {
            let (mut session, graph, chats, _) = two_saved_chats(ram);
            assert_eq!(word(&mut session, &graph, &chats[2..], 0), (8, ram, true));
            assert_eq!([0, 1, 2].map(|chat: usize| session.tensor_store().has(&chats[chat])), kept);
            assert_eq!(session.backend_mut().tensor_store_has_forgotten(), ram < 2);
        }
    }

    /// There's room for one, and an older chat has it. It gives that up for another's one tensor, not for a chat of two, which would
    /// be lost as well.
    #[test]
    fn a_saved_chat_takes_an_older_ones_place_only_if_it_fits_then() {
        for (leaving, kept) in [(1, [false, true, false]), (2, [false, false, true])] {
            let (mut session, graph, chats, _) = two_saved_chats(1);
            let state = graph.value_desc(graph.inputs[0]).unwrap().clone();
            let limit = session.backend_mut().config_mut().oom_limit_bytes.take();
            let older = session.import_tensor(state, &vec![0; BLOCK as usize]).unwrap();
            session.retain_saved(&older, 10).unwrap();
            session.release_tensor(&older).unwrap();
            session.backend_mut().tensor_store_and_engine_mut().0.evict_to_host_ram_cpu(&older).unwrap();
            session.backend_mut().config_mut().oom_limit_bytes = limit;
            if leaving == 1 {
                session.release_saved(&chats[..1]);
            }
            word(&mut session, &graph, &chats[2..], 0);
            assert_eq!([&chats[0], &chats[1], &older].map(|saved| session.tensor_store().has(saved)), kept, "{leaving}");
        }
    }

    /// RAM has room for one, and another chat's point lies there. The running chat's older point leaves the card, alone or with its
    /// last one. Only an edit of the last message needs the older one, so it takes the place of none but another one like it.
    #[test]
    fn an_earlier_point_takes_no_other_chats_place() {
        for (leaving, other_is_earlier, kept) in
            [(1, false, [false, true, true]), (1, true, [true, true, false]), (2, false, [false, true, false])]
        {
            let (mut session, graph, [earlier, latest, running], _) = two_saved_chats(1);
            session.backend_mut().config_mut().oom_limit_bytes = None;
            let state = graph.value_desc(graph.inputs[0]).unwrap().clone();
            let other = session.import_tensor(state, &vec![0; BLOCK as usize]).unwrap();
            session.retain_saved(&other, 10).unwrap();
            session.release_tensor(&other).unwrap();
            let store = session.backend_mut().tensor_store_and_engine_mut().0;
            store.evict_to_host_ram_cpu(&other).unwrap();
            let earlier_points = [Some(&earlier), other_is_earlier.then_some(&other)];
            store.set_earlier_points(earlier_points.into_iter().flatten().map(DeviceTensorId::id).collect());

            session.keep_running([running.id()].into_iter());
            session.backend_mut().set_retain_pinned_within_budget(true);
            session.backend_mut().config_mut().oom_limit_bytes = Some((3 - leaving) * BLOCK);
            session.backend_mut().idle_tensors_make_way(0);
            assert_eq!(session.stats().host_ram_tier_bytes, BLOCK);
            assert_eq!([&earlier, &latest, &other].map(|saved| session.tensor_store().has(saved)), kept, "{leaving} leave");
            assert!(session.tensor_store().has(&running));
        }
    }

    /// Nor that of a chat whose model isn't on the card. A later point takes it, whether it leaves alone or with its model.
    #[test]
    fn an_earlier_point_takes_no_place_of_another_models_chat() {
        static KEPT: std::sync::Mutex<Option<varena::PinnedHostReservation>> = std::sync::Mutex::new(None);
        for (is_earlier, its_model_leaves) in [(true, false), (false, false), (true, true), (false, true)] {
            let (mut session, _, [saved, ..], ram) = two_saved_chats(1);
            *KEPT.lock().unwrap() = ram.try_reserve_spare(BLOCK as usize, false);
            ram.gives_way(|_| KEPT.lock().unwrap().take().map_or(0, |kept| kept.bytes()));
            let store = session.backend_mut().tensor_store_and_engine_mut().0;
            store.set_earlier_points(is_earlier.then_some(saved.id()).into_iter().collect());
            let stays = if its_model_leaves { session.backend_mut().take_to_ram(&saved).is_none() } else { store.evict_to_host_ram_cpu(&saved).is_err() };
            assert_eq!((stays, KEPT.lock().unwrap().is_some()), (is_earlier, is_earlier), "{its_model_leaves}");
        }
    }

    /// Without room in RAM a saved chat is forgotten for a model with experts, which would be loaded again for every token. Another
    /// one takes a smaller plan, and for a question's step blocks leave that its answer reads: they're loaded sooner than a chat is read.
    #[test]
    fn a_chat_is_forgotten_only_for_experts_while_a_smaller_plan_has_room() {
        for (with_experts, question) in [(true, false), (false, false), (true, true), (false, true)] {
            // A question's step doesn't read the last block, and its plan leaves room for that.
            let (mut session, [graph, most], [all, _]) = steps_of_eight_blocks(1024, [8, 7]);
            session.backend_mut().set_retain_pinned_within_budget(true);
            session.backend_mut().set_host_ram_tier_budget(varena::PinnedHostBudget::with_limit(0));
            let state = graph.value_desc(graph.inputs[0]).unwrap().clone();
            let [chat, saved] = [(); 2].map(|()| session.import_tensor(state.clone(), &vec![0; BLOCK as usize]).unwrap());
            session.retain_saved(&saved, 10).unwrap();
            session.release_tensor(&saved).unwrap();
            let (step, limit) = if question { (&most, all + BLOCK / 2) } else { (&graph, all + BLOCK) };
            for (limit, graph) in [(None, &graph), (Some(limit), step)] {
                session.backend_mut().config_mut().oom_limit_bytes = limit;
                session.keep_running([chat.id()].into_iter());
                session.backend_mut().model_fits = with_experts;
                session.ends_prompt = question && !with_experts;
                let inputs = BTreeMap::from([(graph.inputs[0], ExecInput::Device(chat.clone()))]);
                session.execute_graph_with_bindings_capture(graph, &inputs, &BTreeMap::new(), false).unwrap();
            }
            assert_eq!(session.backend_mut().others_stay, question && !with_experts);
            assert_eq!(session.tensor_store().has(&saved), !with_experts, "a question: {question}");
            assert!(with_experts || session.stats().pinned_weights_evicted_total > 0, "blocks left instead");
        }
    }

    #[test]
    fn the_saved_chat_used_longest_ago_leaves_ram_that_other_programs_need() {
        let (mut session, graph, chats, ram) = two_saved_chats(2);
        assert_eq!(word(&mut session, &graph, &chats[2..], 0).1, 2);
        ram.owe(1, 0);
        assert_eq!(word(&mut session, &graph, &chats[2..], 0).1, 1);
        let kept = [0, 1, 2].map(|chat: usize| session.tensor_store().has(&chats[chat]));
        assert_eq!((kept, ram.owed_bytes()), ([false, true, true], (0, 0)));
    }

    /// A model and its draft head take turns beside a saved chat. The head reads only a block, and the others left for the room that the
    /// saved chat took, to be loaded again for the model's next step.
    #[test]
    fn an_idle_chat_leaves_before_weights_that_the_next_step_reads() {
        let (mut session, [graph, head], [all, _]) = eight_blocks();
        // As the app does.
        session.backend_mut().set_retain_pinned_within_budget(true);
        let state = graph.value_desc(graph.inputs[0]).unwrap().clone();
        let [chat, saved] = [(); 2].map(|()| session.import_tensor(state.clone(), &vec![0; BLOCK as usize]).unwrap());
        for limit in [None, Some(all + 3 * BLOCK / 2)] {
            session.backend_mut().config_mut().oom_limit_bytes = limit;
            for graph in [&head, &graph, &head, &graph] {
                session.keep_running([chat.id()].into_iter());
                session.backend_mut().model_fits = true;
                let inputs = BTreeMap::from([(graph.inputs[0], ExecInput::Device(chat.clone()))]);
                session.execute_graph_with_bindings_capture(graph, &inputs, &BTreeMap::new(), false).unwrap();
            }
        }
        let away = [&chat, &saved].map(|tensor| session.tensor_store().is_in_host_ram_tier(tensor).unwrap());
        assert_eq!((away, session.stats().pinned_weights_evicted_total), ([false, true], 0));
    }

    /// The plan of a drafted step has already left the head its room, so from the second round on it seemed to cost
    /// nothing, and `auto` went on however few drafts were kept.
    #[test]
    fn a_round_costs_the_same_each_time_and_more_than_a_step() {
        let (mut session, [graph, head], [all, _]) = eight_blocks();
        let state = graph.value_desc(graph.inputs[0]).unwrap().clone();
        let chat = session.import_tensor(state, &vec![0; BLOCK as usize]).unwrap();
        let inputs = BTreeMap::from([(graph.inputs[0], ExecInput::Device(chat))]);
        // The head takes the room of a block, or fits beside those that stay.
        for (state, least_cost) in [(BLOCK, 1.3), (0, 1.03)] {
            session.backend_mut().config_mut().oom_limit_bytes = Some(all + BLOCK / 2);
            let costs = [(); 3].map(|()| {
                let drafted = Drafted::Target { head: &head, state, round_cost: 1.86 };
                session.plan_and_execute(&graph, &inputs, &BTreeMap::new(), false, drafted, None).unwrap();
                session.drafting_cost(1.86).unwrap()
            });
            assert_eq!(costs, [costs[0]; 3]);
            assert!((least_cost..least_cost + 0.1).contains(&costs[0]), "{costs:?}");
        }
    }

    /// Where a model fits but for rounding, blocks were counted as copied that weren't, and a head for which some have to leave
    /// seemed to pay.
    #[test]
    fn a_head_that_costs_the_first_blocks_does_not_pay() {
        let (mut session, [graph, head], [all, _]) = eight_blocks_of(1000);
        let state = graph.value_desc(graph.inputs[0]).unwrap().clone();
        let bytes = state.byte_len().unwrap();
        let chat = session.import_tensor(state, &vec![0; bytes as usize]).unwrap();
        let inputs = BTreeMap::from([(graph.inputs[0], ExecInput::Device(chat))]);
        session.backend_mut().config_mut().oom_limit_bytes = Some(all + bytes - 1);
        for _ in 0..3 {
            let drafted = Drafted::Target { head: &head, state: BLOCK, round_cost: 1.86 };
            let ran = session.plan_and_execute(&graph, &inputs, &BTreeMap::new(), false, drafted, None).unwrap();
            assert_eq!(ran.1.streamed_bytes_h2d_last_run, 0, "every block stays");
            assert_eq!(session.drafting_cost(1.86), None);
        }
    }

    /// A step planned while the card was fuller isn't left in groups of heads once there's room for the whole, nor whole once
    /// there isn't.
    #[test]
    fn a_step_is_planned_anew_when_the_room_for_it_changes() {
        // So many that the groups differ by more than the pages that memory comes in.
        const ROWS: usize = 1 << 16;
        let store = Arc::new(CheckpointWeightStore::new());
        for name in ["to_q", "to_k", "to_v", "to_out"] {
            store.insert_f32("model", format!("blocks.0.{name}.weight"), [64, 64], &vec![0.0; 64 * 64]).unwrap();
        }
        let block = 4 * 64 * 64 * 4;
        let graph = Net::record(&[("x", TensorDesc::contiguous([ROWS, 64], crate::DType::F32))], &store, |net, xs| {
            net.block(0, "blocks", |net| {
                let normed = net.scale(xs[0], 2.0)?;
                let split = |name: &str| net.reshape(net.linear(name, normed, 64)?, [1, ROWS, 8, 8]);
                let params = crate::exec::graph::AttentionParams { heads: 8, kv_heads: 8, head_dim: 8, mask: crate::exec::graph::AttentionMask::Dense, scale: None };
                let attended = net.attention(split("to_q")?, split("to_k")?, split("to_v")?, params)?;
                net.linear("to_out", net.reshape(attended, [ROWS, 64])?, 64)
            })
        })
        .unwrap();
        let mut spec = make_spec(1, 1);
        spec.hw_budget.usable_vram_bytes = 1 << 30;
        let mut session = AuthorSession::new(Engine::cpu(SmArch::Sm120), spec);
        session.rebind_weights(store);
        let mut groups = |limit: Option<u64>| {
            session.backend_mut().config_mut().oom_limit_bytes = limit;
            let plans = session.resolve_compiled(&graph).unwrap().0;
            let groups = plans.ladder.graph.nodes.iter().filter(|node| matches!(node.op, crate::exec::graph::OpKind::Attention(_))).count();
            (groups, plans.right_for, session.plan_cache_misses())
        };
        let (whole, room, _) = groups(None);
        assert_eq!((whole, room.below), (1, u64::MAX));
        let made = (ROWS * 64 * 4) as u64;
        let (in_two, room_of_two, planned) = groups(Some(room.from + made - 1));
        assert_eq!((in_two, room_of_two.below, planned), (2, room.from + block, 2));
        assert_eq!(groups(Some(room.from + made)), (2, room_of_two, 2), "the whole would only just fit");
        assert_eq!(groups(Some(room.from + block + made)), (1, room, 3), "now with a block's weights to spare");
        assert_eq!(groups(Some(room.from + made)), (1, room, 3));
        assert_eq!(groups(Some(room_of_two.from + made)), (2, room_of_two, 4));
        assert_eq!(groups(Some(room_of_two.from + made - 1)).0, 4);

        // What can't go in groups is planned once, however little room there is.
        let (mut session, [graph, _], [all, least]) = eight_blocks();
        for limit in [all, least, all] {
            session.backend_mut().config_mut().oom_limit_bytes = Some(limit);
            assert_eq!(session.resolve_compiled(&graph).unwrap().0.right_for, RightFor::ANY);
        }
        assert_eq!(session.plan_cache_misses(), 1);
    }

    /// Whoever doesn't say so is refused, and takes the smaller way it has.
    #[test]
    fn a_network_goes_in_parts_only_where_its_caller_says_so() {
        use crate::exec::parts::tests::{Size, graph};
        let (graph, store) = graph(crate::DType::F32, Size { channels: 64, frames: 9, rows: 64, wide: 32 });
        let mut spec = make_spec(1, 1);
        spec.hw_budget.usable_vram_bytes = 1 << 30;
        let mut session = AuthorSession::new(Engine::cpu(SmArch::Sm120), spec);
        session.rebind_weights(store);
        let nodes_and_bytes = |session: &mut AuthorSession| {
            session.resolve_compiled(&graph).map(|(plans, ..)| (plans.ladder.graph.nodes.len(), plans.ladder.least_bytes().unwrap()))
        };
        let (whole, needs) = nodes_and_bytes(&mut session).unwrap();
        session.spec.hw_budget.usable_vram_bytes = needs - 1;
        assert!(nodes_and_bytes(&mut session).is_err());
        session.may_go_in_parts = true;
        let (in_parts, less) = nodes_and_bytes(&mut session).unwrap();
        assert!(in_parts > whole && less < needs, "{in_parts} nodes for {whole}, {less} bytes for {needs}");
    }

    /// The workspace that all products share, and the like, count toward the limit (cr-720): a step that fits whole but for one
    /// byte of that is cut, instead of failing.
    #[test]
    fn what_no_step_can_have_isnt_counted_as_room() {
        use crate::exec::parts::tests::{Size, graph};
        let (graph, store) = graph(crate::DType::F32, Size { channels: 4, frames: 5, rows: 256, wide: 128 });
        let mut spec = make_spec(1, 1);
        spec.hw_budget.usable_vram_bytes = 1 << 30;
        let mut session = AuthorSession::new(Engine::cpu(SmArch::Sm120), spec);
        session.rebind_weights(store);
        session.may_go_in_parts = true;
        let least = |session: &mut AuthorSession| session.resolve_compiled(&graph).unwrap().0.ladder.least_bytes().unwrap();
        let whole = least(&mut session);
        let kept = CompiledPlan::surviving_output_bytes(&graph, graph.unique_outputs());
        session.backend_mut().config_mut().oom_limit_bytes = Some(whole + kept + (40 << 20));
        for (uncounted, fits) in [(40 << 20, true), ((40 << 20) + 1, false)] {
            session.backend_mut().uncounted = uncounted;
            assert_eq!(least(&mut session) == whole, fits);
        }
    }

    /// A card that has less than it says (cr-741): no plan of the whole network finds room, so it goes in parts, to the same
    /// result, and the request's next step begins so. Where nothing finer is left, or RAM is what lacks, the run ends.
    #[test]
    fn a_step_that_finds_less_room_than_was_counted_goes_finer() {
        use crate::Memory;
        use crate::exec::parts::tests::{Size, graph};
        // Plans count whole pages of 2 MiB, so its values have to be larger than that.
        let (graph, store) = graph(crate::DType::F32, Size { channels: 4, frames: 5, rows: 256, wide: 128 });
        let mut spec = make_spec(1, 1);
        spec.hw_budget.usable_vram_bytes = 1 << 30;
        let mut session = AuthorSession::new(Engine::cpu(SmArch::Sm120), spec);
        session.rebind_weights(store);
        let bytes = |input: ValId| -> Vec<u8> {
            let numel = graph.value_desc(input).unwrap().numel().unwrap();
            crate::exec::heads::tests::numbers(numel, input.0).iter().flat_map(|number| number.to_le_bytes()).collect()
        };
        let inputs: BTreeMap<_, _> = graph.inputs.iter().map(|&input| (input, bytes(input))).collect();
        let run = |session: &mut AuthorSession| {
            let inputs = inputs.iter().map(|(&input, bytes)| (input, ExecInput::Host(bytes))).collect();
            session.execute_graph_with_bindings(&graph, &inputs, &BTreeMap::new()).map(|(out, _)| out.host_outputs)
        };
        let least = |session: &mut AuthorSession| session.resolve_compiled(&graph).unwrap().0.ladder.least_bytes().unwrap();
        let tries = |session: &mut AuthorSession| session.backend_mut().inject_oom_above.unwrap().1;

        session.may_go_in_parts = true;
        let whole = run(&mut session).unwrap();
        let needs = least(&mut session);
        session.backend_mut().inject_oom_above = Some((needs - 1, u32::MAX, Memory::Ram));
        assert!(run(&mut session).unwrap_err().lacks_ram());
        session.backend_mut().inject_oom_above = Some((needs - 1, u32::MAX, Memory::Gpu));
        assert!(run(&mut session).unwrap() == whole, "in parts it's the same");
        let in_parts = least(&mut session);
        assert!(in_parts < needs, "{in_parts} bytes for {needs}");
        let first = tries(&mut session);
        assert!(run(&mut session).unwrap() == whole);
        let second = tries(&mut session);
        assert!(first - second < u32::MAX - first, "the next step doesn't begin with the whole again");

        session.backend_mut().inject_oom_above = Some((0, u32::MAX, Memory::Gpu));
        assert!(run(&mut session).unwrap_err().lacks_room_on_card(), "nothing is that fine");
        session.forget_request();
        session.plan_cache.clear();
        session.backend_mut().inject_oom_above = Some((needs - 1, u32::MAX, Memory::Gpu));
        assert!(run(&mut session).unwrap_err().lacks_room_on_card(), "its caller doesn't let it go in parts");
    }

    /// The other chat had to wait until this answer was finished, only for it to be faster.
    #[test]
    fn no_chat_makes_way_for_a_draft_head() {
        let (mut session, [graph, head], [_, least]) = eight_blocks();
        let state = graph.value_desc(graph.inputs[0]).unwrap().clone();
        let chats = [(); 2].map(|()| session.import_tensor(state.clone(), &vec![0; BLOCK as usize]).unwrap());
        let inputs = BTreeMap::from([(graph.inputs[0], ExecInput::Device(chats[0].clone()))]);
        for (limit, there_is_room) in [(least + 2 * BLOCK, false), (least + 3 * BLOCK, true)] {
            session.backend_mut().config_mut().oom_limit_bytes = Some(limit);
            session.keep_running(chats.iter().map(DeviceTensorId::id));
            let drafted = Drafted::Target { head: &head, state: BLOCK / 2, round_cost: f64::INFINITY };
            session.plan_and_execute(&graph, &inputs, &BTreeMap::new(), false, drafted, None).unwrap();
            assert_eq!((session.running_fit(), session.stats().host_ram_tier_bytes), (true, 0));
            assert_eq!(session.keeps_room, there_is_room, "once the other chat is done, the head may have room");
        }
    }

    #[test]
    fn a_cancel_while_a_draft_head_is_counted_is_no_answer() {
        let (mut session, [graph, head], _) = eight_blocks();
        let ladder = Arc::clone(&session.resolve_compiled(&graph).unwrap().0);
        let cancel = Arc::new(std::sync::atomic::AtomicBool::new(true));
        let count = |session: &mut AuthorSession| session.draft_head_bytes(&graph, &ladder.ladder, &head);
        assert!(crate::exec::with_request_cancellation(cancel, || count(&mut session)).is_err());
        assert!(count(&mut session).unwrap().is_some());
    }

    #[test]
    fn step_changes_do_not_explode_plan_cache_and_lru_caps_entries() {
        {
            let mut s = AuthorSession::new(Engine::cpu(SmArch::Sm120), make_spec(1, 2));
            s.rebind_weights(Arc::new(CheckpointWeightStore::new()));
            for i in 1..=64 {
                s.set_request_spec(make_spec(i, (i as usize) + 1));
                let mut h = SessionRequestHost::new(&mut s);
                with_request(&mut h, |r| {
                    let x = ready(r.import(HostTensor::from_f32(&[1.0], [1]).unwrap())).unwrap();
                    let mut slot = ready(r.state(x)).unwrap();
                    ready(r.advance(&mut slot, &(), |ops, t, ()| ops.scale(t, 1.0))).unwrap();
                });
            }
            assert_eq!(s.cached_plan_count(), 1, "varying steps must not create one retained plan per request");
        }

        // Verify LRU entry bound caps distinct graphs strictly at `max_entries`.
        let mut s = AuthorSession::new(Engine::cpu(SmArch::Sm120), make_spec(1, 1));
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
    fn encoder_pressure_decision_covers_all_regimes_and_escalation() {
        const GIB: u64 = 1024 * 1024 * 1024;
        const MIB: u64 = 1024 * 1024;

        let base = EncoderPressureInputs {
            same_cuda_device: true,
            peak_bytes: 6 * GIB,
            encoder_resident_bytes: 0,
            live_tensor_bytes: 0,
            parent_pinned_bytes: 12 * GIB,
            parent_arena_bytes: 4 * GIB,
            parent_non_arena_scratch_bytes: 0,
            parent_has_captured_graphs: false,
            parent_has_prefix_cache: false,
            effective_grant_bytes: 24 * GIB,
            free_vram_bytes: Some(8 * GIB),
        };

        // 1. Cross-device / non-CUDA skip never drains parent.
        assert_eq!(
            decide_encoder_pressure(EncoderPressureInputs {
                same_cuda_device: false,
                free_vram_bytes: Some(0),
                ..base
            }),
            EncoderDrainAction::None
        );

        // 2. Shortfall == 0: fits inside grant (6 + 12 + 4 = 22 <= 24) and free VRAM (6 <= 8).
        assert_eq!(decide_encoder_pressure(base), EncoderDrainAction::None);

        // 3. Shortfall <= arena (grant gap = 2 GiB <= 4 GiB arena): keep pinned weights warm.
        assert_eq!(
            decide_encoder_pressure(EncoderPressureInputs {
                peak_bytes: 10 * GIB,
                free_vram_bytes: Some(12 * GIB),
                ..base
            }),
            EncoderDrainAction::DrainKeepPinned { shortfall: 2 * GIB }
        );

        // 4. Shortfall > arena (grant gap = 5 GiB > 4 GiB arena): full parent drain.
        assert_eq!(
            decide_encoder_pressure(EncoderPressureInputs {
                peak_bytes: 13 * GIB,
                free_vram_bytes: Some(14 * GIB),
                ..base
            }),
            EncoderDrainAction::DrainAll { shortfall: 5 * GIB }
        );

        // 5. Live tensors + surviving device outputs push a previously fitting plan over grant.
        // Without live tensors: 6 + 12 + 4 = 22 <= 24 (None).
        // With 3 GiB live tensors + 4 GiB surviving outputs (peak 6 -> 10): 10 + 3 + 12 + 4 - 24 = 5 GiB > 4 GiB arena.
        assert_eq!(
            decide_encoder_pressure(EncoderPressureInputs {
                peak_bytes: 10 * GIB,
                live_tensor_bytes: 3 * GIB,
                free_vram_bytes: Some(12 * GIB),
                ..base
            }),
            EncoderDrainAction::DrainAll { shortfall: 5 * GIB }
        );

        // 6. Non-arena idle scratch or captured CUDA graphs must still be drained when
        //    `device_gap > 0`, even when `parent_pinned_bytes == 0 && parent_arena_bytes == 0`.
        assert_eq!(
            decide_encoder_pressure(EncoderPressureInputs {
                parent_pinned_bytes: 0,
                parent_arena_bytes: 0,
                parent_non_arena_scratch_bytes: 512 * MIB,
                free_vram_bytes: Some(6 * GIB - 256 * MIB),
                ..base
            }),
            EncoderDrainAction::DrainKeepPinned {
                shortfall: 256 * MIB,
            }
        );
        assert_eq!(
            decide_encoder_pressure(EncoderPressureInputs {
                parent_pinned_bytes: 0,
                parent_arena_bytes: 0,
                parent_non_arena_scratch_bytes: 0,
                parent_has_captured_graphs: true,
                free_vram_bytes: Some(6 * GIB - 128 * MIB),
                ..base
            }),
            EncoderDrainAction::DrainKeepPinned {
                shortfall: 128 * MIB,
            }
        );
        // Truly nothing reclaimable -> None.
        assert_eq!(
            decide_encoder_pressure(EncoderPressureInputs {
                parent_pinned_bytes: 0,
                parent_arena_bytes: 0,
                parent_non_arena_scratch_bytes: 0,
                parent_has_captured_graphs: false,
                parent_has_prefix_cache: false,
                free_vram_bytes: Some(0),
                ..base
            }),
            EncoderDrainAction::None
        );

        // 7. Post-drain verification escalates to full drain iff free VRAM is still short and
        //    reclaimable parent pinned/prefix storage remains.
        assert!(!should_escalate_after_keep_pinned_drain(
            8 * GIB,
            2 * GIB,
            Some(6 * GIB),
            true,
        ));
        assert!(should_escalate_after_keep_pinned_drain(
            8 * GIB,
            2 * GIB,
            Some(5 * GIB),
            true,
        ));
        assert!(!should_escalate_after_keep_pinned_drain(
            8 * GIB,
            2 * GIB,
            Some(5 * GIB),
            false,
        ));
        assert!(!should_escalate_after_keep_pinned_drain(
            8 * GIB,
            2 * GIB,
            None,
            true,
        ));
    }

    #[test]
    fn execute_bound_with_parent_clamps_start_tier_and_retries_after_locked_parent_drain() {
        let mut parent = AuthorSession::new(Engine::cpu(SmArch::Sm120), make_spec(1, 1));
        parent.rebind_weights(Arc::new(CheckpointWeightStore::new()));
        let populate_parent_arena = |p: &mut AuthorSession| {
            let mut h = SessionRequestHost::new(p);
            with_request(&mut h, |r| {
                let x = ready(r.import(HostTensor::from_f32(&[1.0; 64], [64]).unwrap())).unwrap();
                let _ = ready(r.compute(&x, |ops, t| ops.scale(t, 2.0))).unwrap();
            });
        };
        populate_parent_arena(&mut parent);
        assert!(parent.backend().allocated_arena_bytes() > 0);
        assert!(parent.has_reclaimable_storage());
        assert_eq!(parent.stats().drain_count, 0);

        // Live tensor byte accounting + non-CUDA cross-device guard on `EncoderParent`.
        let live = parent
            .import_tensor(
                TensorDesc::contiguous([64], crate::exec::graph::DType::F32),
                &vec![0u8; 256],
            )
            .unwrap();
        let mut child = AuthorSession::new(Engine::cpu(SmArch::Sm120), make_spec(2, 1));
        child.rebind_weights(Arc::new(CheckpointWeightStore::new()));
        {
            let parent_cap = parent.encoder_parent();
            assert!(!parent_cap.same_cuda_device(child.backend().engine()));
            assert_eq!(parent_cap.live_tensor_bytes(), 256);
        }
        parent.release_tensor(&live).unwrap();
        assert_eq!(parent.encoder_parent().live_tensor_bytes(), 0);

        // Locked-parent OOM retry: the child's single plan fails twice, before and after its own idle storage has left,
        // while parent holds reclaimable arena. `execute_bound_with_parent` must drain `parent` and retry once.
        child.test_same_cuda_device_override = Some(true);
        child.backend_mut().inject_oom_above = Some((0, 2, crate::Memory::Gpu));
        let out_vals: Vec<f32> = {
            let mut parent_cap = parent.encoder_parent();
            let mut h = SessionRequestHost::new(&mut child)
                .with_encoder_parent(Some(&mut parent_cap));
            with_request(&mut h, |r| {
                let x = ready(r.import(HostTensor::from_f32(&[2.0; 64], [64]).unwrap())).unwrap();
                let y = ready(r.compute(&x, |ops, t| ops.scale(t, 3.0)))
                    .expect("OOM while locked parent has reclaimable storage must drain and retry");
                ready(r.readback(&y)).unwrap().to_f32().unwrap()
            })
        };
        assert_eq!(out_vals, vec![6.0; 64]);
        assert_eq!(parent.stats().drain_count, 1);
        assert!(!parent.has_reclaimable_storage());

        // Negative control: once parent has no reclaimable storage, OOM fails without retrying.
        child.backend_mut().inject_oom_above = Some((0, u32::MAX, crate::Memory::Gpu));
        let second_res: AuthorResult<Vec<f32>> = {
            let mut parent_cap = parent.encoder_parent();
            let mut h = SessionRequestHost::new(&mut child)
                .with_encoder_parent(Some(&mut parent_cap));
            with_request(&mut h, |r| {
                let x = ready(r.import(HostTensor::from_f32(&[2.0; 64], [64]).unwrap())).unwrap();
                let y = ready(r.compute(&x, |ops, t| ops.scale(t, 3.0)))?;
                Ok(ready(r.readback(&y))?.to_f32().unwrap())
            })
        };
        assert!(matches!(
            second_res,
            Err(AuthorError::Exec(ExecError::LadderExhausted { .. }))
        ));
        assert_eq!(parent.stats().drain_count, 1);
    }

    #[test]
    fn maybe_yield_step_reclaims_pinned_weights_and_resumes_state() {
        use crate::exec::WeightEncoding;
        use crate::DType;
        use crate::yield_gate::{StepYieldGate, YieldWaitOutcome};

        let mut s = AuthorSession::new(Engine::cpu(SmArch::Sm120), make_spec(1, 2));
        let store = Arc::new(CheckpointWeightStore::new());
        let w_vals = vec![2.0_f32; 1024];
        let w_bytes: Vec<u8> = w_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        store
            .insert_bytes("model", "bias", vec![1024], WeightEncoding::F32, w_bytes)
            .unwrap();
        s.rebind_weights(Arc::clone(&store));

        let gate = StepYieldGate::new_arc();
        let handle = gate.request_yield();
        let coord = std::thread::spawn(move || {
            let outcome = handle.wait_until_yielded();
            let freed = match outcome {
                YieldWaitOutcome::Yielded {
                    step_idx: 0,
                    freed_vram_bytes,
                } => freed_vram_bytes,
                other => panic!("expected Yielded at step 0, got {other:?}"),
            };
            assert!(
                freed >= 4096,
                "maybe_yield_step must evict pinned weights and report freed >= 4096, got {freed}"
            );
            handle.release_yield();
        });

        let out = {
            let mut h = SessionRequestHost::new(&mut s).with_yield_gate(Arc::clone(&gate));
            with_request(&mut h, |r| {
                let x = ready(r.import(HostTensor::from_f32(&vec![1.0_f32; 1024], [1024]).unwrap()))
                    .unwrap();
                let mut slot = ready(r.state(x)).unwrap();
                assert!(gate.is_yield_requested(), "coordinator must post yield request");
                for step_idx in 0..2 {
                    ready(r.advance(&mut slot, &(), |ops, t, ()| {
                        let b = ops.weight_tensor("bias", &[1024], DType::F32)?;
                        ops.add(t, b)
                    }))
                    .unwrap();
                    let yielded = r.maybe_yield(step_idx, 2).unwrap();
                    if step_idx == 0 {
                        assert!(yielded, "step 0 must yield at step boundary");
                    } else {
                        assert!(!yielded, "final step must not yield");
                    }
                }
                let final_t = slot.finish();
                ready(r.readback(&final_t)).unwrap().to_f32().unwrap()
            })
        };
        coord.join().unwrap();
        assert_eq!(out.len(), 1024);
        assert!(
            out.iter().all(|&v| (v - 5.0).abs() < 1e-5),
            "resumed state must accumulate 1.0 + 2*2.0 = 5.0 across yield boundary, got {:?}",
            &out[..4]
        );
    }

    #[test]
    fn default_plan_cache_retains_rank0_multi_phase_dense_sparse_and_vae_without_thrashing() {
        // Regression test (`cr-469` Phase 2): under the old 16 MiB default cap, Rank 0 / W=1
        // running 50-block Dense DiT + 50-block Sparse DiT + 36-block Video VAE + Audio VAE
        // evicted Dense/Sparse on every request, forcing ~2.5-3.2 s CPU recompilation on warm runs.
        assert!(
            DEFAULT_PLAN_CACHE_MAX_BYTES >= 128 * 1024 * 1024,
            "default plan cache byte cap must fit multi-phase DiT + VAE plans concurrently"
        );
        let mut s = AuthorSession::new(Engine::cpu(SmArch::Sm120), make_spec(1, 8));
        s.rebind_weights(Arc::new(CheckpointWeightStore::new()));
        let phases = [1.0_f32, 2.0, 3.0, 4.0]; // Dense DiT, Sparse DiT, Video VAE, Audio VAE
        for round in 0..2 {
            {
                let mut h = SessionRequestHost::new(&mut s);
                with_request(&mut h, |r| {
                    for &scale in &phases {
                        let x =
                            ready(r.import(HostTensor::from_f32(&[1.0], [1]).unwrap())).unwrap();
                        let _ = ready(r.compute(&x, |ops, t| ops.scale(t, scale))).unwrap();
                    }
                });
            }
            if round == 0 {
                assert_eq!(s.plan_cache_misses(), 4);
                assert_eq!(s.plan_cache_hits(), 0);
            } else {
                assert_eq!(s.plan_cache_misses(), 4, "warm round must have 0 plan cache misses");
                assert_eq!(s.plan_cache_hits(), 4, "warm round must hit all 4 cached phases");
            }
        }
        assert_eq!(s.cached_plan_count(), 4);
    }

    #[test]
    fn check_yield_at_step_guards_last_step_cancel_precedence_atomic_checkpoint_and_lockstep_broadcast() {
        use crate::author::facade::{SampleOutcome, UlyssesTransport, YieldCheck};
        use crate::exec::ulysses::UlyssesRankConfig;
        use crate::yield_gate::StepYieldGate;

        // 1. Single-GPU: Continue -> YieldNow -> last-step guard -> cancel precedence -> state handed over.
        let mut s = AuthorSession::new(Engine::cpu(SmArch::Sm120), make_spec(1, 4));
        s.rebind_weights(Arc::new(CheckpointWeightStore::new()));
        let gate = StepYieldGate::new_arc();
        let payload = b"cr497-compact-checkpoint-bytes";

        let pause_err = {
            let mut h = SessionRequestHost::new(&mut s)
                .with_yield_gate(Arc::clone(&gate));
            with_request(&mut h, |r| -> AuthorResult<()> {
                assert!(r.resume_checkpoint().is_none());
                assert_eq!(r.check_yield_at_step(0, 4)?, YieldCheck::Continue);
                gate.request_clean_yield();
                // Last step ALWAYS returns Continue even when yield is requested.
                assert_eq!(r.check_yield_at_step(3, 4)?, YieldCheck::Continue);
                assert_eq!(r.check_yield_at_step(4, 4)?, YieldCheck::Continue);
                // Non-final step returns YieldNow.
                assert_eq!(r.check_yield_at_step(1, 4)?, YieldCheck::YieldNow);
                // A follower's empty checkpoint returns Paused without a state.
                let follower_err = r.finish_paused(&[], 2, 4).unwrap_err();
                assert!(matches!(
                    follower_err,
                    AuthorError::Paused {
                        state: None,
                        next_step: 2,
                        total_steps: 4,
                    }
                ));
                r.finish_paused(payload, 2, 4)
            })
        };
        match pause_err {
            Err(AuthorError::Paused {
                state: Some(state),
                next_step: 2,
                total_steps: 4,
            }) => {
                assert_eq!(state.bytes(), payload);
                assert_eq!(format!("{state:?}"), "PausedState(30 bytes)", "a logged error tells nothing of it");
            }
            other => panic!("expected Paused with its state, got {other:?}"),
        }

        // 2. Resumed host exposes exact bytes via `Request::resume_checkpoint()` and
        //    cancellation takes strict precedence over `request_clean_yield()`.
        let cancel_spec = make_spec(2, 4);
        let cancel_tok = cancel_spec.cancel_token();
        let mut s_res = AuthorSession::new(Engine::cpu(SmArch::Sm120), cancel_spec);
        s_res.rebind_weights(Arc::new(CheckpointWeightStore::new()));
        gate.request_clean_yield();
        cancel_tok.cancel();
        let res_check = {
            let mut h = SessionRequestHost::new(&mut s_res)
                .with_yield_gate(Arc::clone(&gate))
                .with_resume_checkpoint(payload.to_vec());
            with_request(&mut h, |r| {
                assert_eq!(r.resume_checkpoint(), Some(payload.as_slice()));
                r.check_yield_at_step(0, 4)
            })
        };
        assert!(matches!(res_check, Err(AuthorError::Cancelled)));

        // 3. Multi-rank lockstep broadcast (`world_size == 2`): rank 0's 1-byte decision governs
        //    every rank regardless of follower's local `clean_yield_requested` flag.
        struct MockDistributedTransport {
            rank_cfg: UlyssesRankConfig,
            broadcast_wire: Arc<std::sync::Mutex<Vec<u8>>>,
        }
        impl UlyssesTransport for MockDistributedTransport {
            fn ulysses_rank(&self) -> UlyssesRankConfig { self.rank_cfg }
            fn ulysses_broadcast_bytes(&mut self, rank0_payload: Option<&[u8]>) -> AuthorResult<Vec<u8>> {
                let mut wire = self.broadcast_wire.lock().unwrap();
                if self.rank_cfg.rank == 0 {
                    let bytes = rank0_payload.expect("rank 0 must supply 1-byte decision");
                    assert_eq!(bytes.len(), 1);
                    *wire = bytes.to_vec();
                    Ok(wire.clone())
                } else {
                    assert!(rank0_payload.is_none());
                    Ok(wire.clone())
                }
            }
        }

        let wire = Arc::new(std::sync::Mutex::new(Vec::new()));
        let g_r0 = StepYieldGate::new_arc();
        let g_r1 = StepYieldGate::new_arc();
        // Case A: rank 0 requests yield, follower does NOT -> BOTH agree YieldNow.
        g_r0.request_clean_yield();
        let mut sr0 = AuthorSession::new(Engine::cpu(SmArch::Sm120), make_spec(10, 4));
        let mut sr1 = AuthorSession::new(Engine::cpu(SmArch::Sm120), make_spec(11, 4));
        sr0.rebind_weights(Arc::new(CheckpointWeightStore::new()));
        sr1.rebind_weights(Arc::new(CheckpointWeightStore::new()));
        let dec0 = {
            let mut h0 = SessionRequestHost::new(&mut sr0)
                .with_yield_gate(Arc::clone(&g_r0))
                .with_ulysses_transport(MockDistributedTransport {
                    rank_cfg: UlyssesRankConfig { rank: 0, world_size: 2 },
                    broadcast_wire: Arc::clone(&wire),
                });
            with_request(&mut h0, |r| r.check_yield_at_step(1, 4).unwrap())
        };
        let dec1 = {
            let mut h1 = SessionRequestHost::new(&mut sr1)
                .with_yield_gate(Arc::clone(&g_r1))
                .with_ulysses_transport(MockDistributedTransport {
                    rank_cfg: UlyssesRankConfig { rank: 1, world_size: 2 },
                    broadcast_wire: Arc::clone(&wire),
                });
            with_request(&mut h1, |r| r.check_yield_at_step(1, 4).unwrap())
        };
        assert_eq!((dec0, dec1), (YieldCheck::YieldNow, YieldCheck::YieldNow));

        // Case B: rank 0 does NOT request yield, follower DOES -> BOTH agree Continue.
        g_r0.reset();
        g_r1.request_clean_yield();
        let dec0_b = {
            let mut h0 = SessionRequestHost::new(&mut sr0)
                .with_yield_gate(Arc::clone(&g_r0))
                .with_ulysses_transport(MockDistributedTransport {
                    rank_cfg: UlyssesRankConfig { rank: 0, world_size: 2 },
                    broadcast_wire: Arc::clone(&wire),
                });
            with_request(&mut h0, |r| r.check_yield_at_step(1, 4).unwrap())
        };
        let dec1_b = {
            let mut h1 = SessionRequestHost::new(&mut sr1)
                .with_yield_gate(Arc::clone(&g_r1))
                .with_ulysses_transport(MockDistributedTransport {
                    rank_cfg: UlyssesRankConfig { rank: 1, world_size: 2 },
                    broadcast_wire: Arc::clone(&wire),
                });
            with_request(&mut h1, |r| r.check_yield_at_step(1, 4).unwrap())
        };
        assert_eq!((dec0_b, dec1_b), (YieldCheck::Continue, YieldCheck::Continue));

        // 4. `sample_resumable` & `sample_streams_resumable` pause at step 2/5 and resume to
        //    bit-exact equivalence vs an uninterrupted 5-step run!
        let sampler = crate::author::Sampler::new(
            crate::author::SamplerKind::Euler,
            crate::author::Grid::sigmas(vec![1.0, 0.8, 0.6, 0.4, 0.2, 0.0], crate::author::SigmaSpace::Flow).unwrap(),
            crate::author::PredictionKind::Velocity,
        )
        .unwrap()
        .with_progress_stage(Some("denoising"));
        let init_vals = [1.25_f32, -0.75, 0.5, 2.0];

        let expected = {
            let mut s_full = AuthorSession::new(Engine::cpu(SmArch::Sm120), make_spec(20, 5));
            s_full.rebind_weights(Arc::new(CheckpointWeightStore::new()));
            let mut h = SessionRequestHost::new(&mut s_full);
            with_request(&mut h, |r| {
                let x = ready(r.import(HostTensor::from_f32(&init_vals, [4]).unwrap())).unwrap();
                let fin = ready(r.sample(x, &sampler, &(), |ops, cur, st, ()| {
                    ops.scale_by(cur, st.sigma())
                }))
                .unwrap();
                ready(r.readback(&fin)).unwrap().to_f32().unwrap()
            })
        };

        let gate_s = StepYieldGate::new_arc();
        let gate_trigger = Arc::clone(&gate_s);
        let (paused_lat, next_step, total_steps) = {
            let mut s_p1 = AuthorSession::new(Engine::cpu(SmArch::Sm120), make_spec(21, 5));
            s_p1.rebind_weights(Arc::new(CheckpointWeightStore::new()));
            let mut h = SessionRequestHost::new(&mut s_p1)
                .with_yield_gate(Arc::clone(&gate_s))
                .with_progress_cb(move |step, _total, _msg| {
                    if step == 2 {
                        gate_trigger.request_clean_yield();
                    }
                });
            with_request(&mut h, |r| {
                let x = ready(r.import(HostTensor::from_f32(&init_vals, [4]).unwrap())).unwrap();
                match ready(r.sample_resumable(x, 0, &sampler, &(), |ops, cur, st, ()| {
                    ops.scale_by(cur, st.sigma())
                }))
                .unwrap()
                {
                    SampleOutcome::Paused {
                        state_tensors,
                        next_step,
                        total_steps,
                    } => {
                        let lat = ready(r.readback(&state_tensors[0])).unwrap();
                        (lat, next_step, total_steps)
                    }
                    SampleOutcome::Completed(_) => panic!("expected pause after step 2"),
                }
            })
        };
        assert_eq!((next_step, total_steps), (2, 5));

        let resumed = {
            let mut s_p2 = AuthorSession::new(Engine::cpu(SmArch::Sm120), make_spec(22, 5));
            s_p2.rebind_weights(Arc::new(CheckpointWeightStore::new()));
            let mut h = SessionRequestHost::new(&mut s_p2);
            with_request(&mut h, |r| {
                let x = ready(r.import(paused_lat)).unwrap();
                match ready(r.sample_resumable(x, next_step, &sampler, &(), |ops, cur, st, ()| {
                    ops.scale_by(cur, st.sigma())
                }))
                .unwrap()
                {
                    SampleOutcome::Completed(fin) => ready(r.readback(&fin)).unwrap().to_f32().unwrap(),
                    SampleOutcome::Paused { .. } => panic!("resumed run must complete"),
                }
            })
        };
        assert_eq!(resumed, expected, "sample_resumable pause+resume must match uninterrupted run bit-for-bit");

        // 5. `sample_streams_resumable` pause at global step 2/4 + resume bit-exact equivalence.
        let dts_v = vec![0.1_f32, 0.2, 0.3, 0.4];
        let dts_a = vec![0.25_f32, 0.25, 0.15, 0.35];
        let full_ms = crate::author::MultiStreamSampler::new(vec![
            crate::author::StreamUpdateSchedule::from_dts(dts_v.clone()).unwrap(),
            crate::author::StreamUpdateSchedule::from_dts(dts_a.clone()).unwrap(),
        ])
        .unwrap()
        .with_progress_stage(Some("denoising"));
        let init_v = [1.0_f32, -2.0];
        let init_a = [0.5_f32, 3.0];

        let (exp_v, exp_a) = {
            let mut sf = AuthorSession::new(Engine::cpu(SmArch::Sm120), make_spec(23, 4));
            sf.rebind_weights(Arc::new(CheckpointWeightStore::new()));
            let mut h = SessionRequestHost::new(&mut sf);
            with_request(&mut h, |r| {
                let xv = ready(r.import(HostTensor::from_f32(&init_v, [2]).unwrap())).unwrap();
                let xa = ready(r.import(HostTensor::from_f32(&init_a, [2]).unwrap())).unwrap();
                let outs = ready(r.sample_streams(vec![xv, xa], &full_ms, &(), |ops, xs, _st, ()| {
                    Ok(vec![Some(ops.scale(xs[0], -0.5)?), Some(ops.scale(xs[1], 0.25)?)])
                }))
                .unwrap();
                (
                    ready(r.readback(&outs[0])).unwrap().to_f32().unwrap(),
                    ready(r.readback(&outs[1])).unwrap().to_f32().unwrap(),
                )
            })
        };

        let gate_ms = StepYieldGate::new_arc();
        let gate_ms_trig = Arc::clone(&gate_ms);
        let (pv, pa, ms_next, ms_total) = {
            let mut sp1 = AuthorSession::new(Engine::cpu(SmArch::Sm120), make_spec(24, 4));
            sp1.rebind_weights(Arc::new(CheckpointWeightStore::new()));
            let mut h = SessionRequestHost::new(&mut sp1)
                .with_yield_gate(Arc::clone(&gate_ms))
                .with_progress_cb(move |step, _total, _msg| {
                    if step == 2 {
                        gate_ms_trig.request_clean_yield();
                    }
                });
            with_request(&mut h, |r| {
                let xv = ready(r.import(HostTensor::from_f32(&init_v, [2]).unwrap())).unwrap();
                let xa = ready(r.import(HostTensor::from_f32(&init_a, [2]).unwrap())).unwrap();
                match ready(r.sample_streams_resumable(vec![xv, xa], &full_ms, &(), |ops, xs, _st, ()| {
                    Ok(vec![Some(ops.scale(xs[0], -0.5)?), Some(ops.scale(xs[1], 0.25)?)])
                }))
                .unwrap()
                {
                    SampleOutcome::Paused {
                        state_tensors,
                        next_step,
                        total_steps,
                    } => (
                        ready(r.readback(&state_tensors[0])).unwrap(),
                        ready(r.readback(&state_tensors[1])).unwrap(),
                        next_step,
                        total_steps,
                    ),
                    SampleOutcome::Completed(_) => panic!("expected multi-stream pause at step 2"),
                }
            })
        };
        assert_eq!((ms_next, ms_total), (2, 4));

        let rem_ms = crate::author::MultiStreamSampler::new(vec![
            crate::author::StreamUpdateSchedule::from_dts(dts_v[ms_next..].to_vec()).unwrap(),
            crate::author::StreamUpdateSchedule::from_dts(dts_a[ms_next..].to_vec()).unwrap(),
        ])
        .unwrap()
        .with_step_window(ms_next, ms_total)
        .unwrap()
        .with_progress_stage(Some("denoising"));
        let (res_v, res_a) = {
            let mut sp2 = AuthorSession::new(Engine::cpu(SmArch::Sm120), make_spec(25, 4));
            sp2.rebind_weights(Arc::new(CheckpointWeightStore::new()));
            let mut h = SessionRequestHost::new(&mut sp2);
            with_request(&mut h, |r| {
                let xv = ready(r.import(pv)).unwrap();
                let xa = ready(r.import(pa)).unwrap();
                match ready(r.sample_streams_resumable(vec![xv, xa], &rem_ms, &(), |ops, xs, _st, ()| {
                    Ok(vec![Some(ops.scale(xs[0], -0.5)?), Some(ops.scale(xs[1], 0.25)?)])
                }))
                .unwrap()
                {
                    SampleOutcome::Completed(outs) => (
                        ready(r.readback(&outs[0])).unwrap().to_f32().unwrap(),
                        ready(r.readback(&outs[1])).unwrap().to_f32().unwrap(),
                    ),
                    SampleOutcome::Paused { .. } => panic!("resumed multi-stream run must complete"),
                }
            })
        };
        assert_eq!((res_v, res_a), (exp_v, exp_a), "sample_streams_resumable pause+resume must match bit-for-bit");

        // 6. `sample_resumable` with `start_step > 0` MUST refuse stateful multistep samplers
        //    (`history_len > 0`) and APG momentum (`momentum != 0.0`) loudly instead of silently
        //    zeroing trajectory history/momentum on resume.
        let dpm_sampler = crate::author::Sampler::new(
            crate::author::SamplerKind::Dpm2m,
            crate::author::Grid::sigmas(vec![1.0, 0.75, 0.5, 0.25, 0.0], crate::author::SigmaSpace::Flow).unwrap(),
            crate::author::PredictionKind::Velocity,
        )
        .unwrap();
        let mut s_refuse = AuthorSession::new(Engine::cpu(SmArch::Sm120), make_spec(26, 4));
        s_refuse.rebind_weights(Arc::new(CheckpointWeightStore::new()));
        let mut h_refuse = SessionRequestHost::new(&mut s_refuse);
        with_request(&mut h_refuse, |r| {
            let x = ready(r.import(HostTensor::from_f32(&init_vals, [4]).unwrap())).unwrap();
            let err_hist = ready(r.sample_resumable(x.clone(), 1, &dpm_sampler, &(), |ops, cur, st, ()| {
                ops.scale_by(cur, st.sigma())
            }))
            .unwrap_err();
            assert!(
                matches!(err_hist, AuthorError::Unsupported { .. }),
                "expected Unsupported for Dpm2m resume at start_step=1, got {err_hist:?}"
            );

            let apg_guided = crate::author::Guided::new(
                (),
                (),
                crate::author::Guidance::Apg {
                    scale: 5.0,
                    momentum: -0.75,
                    norm_threshold: 2.5,
                },
            );
            let err_apg = ready(r.sample_resumable(x, 1, &sampler, &apg_guided, |ops, cur, st, _| {
                let p = ops.scale_by(cur, st.sigma())?;
                Ok(crate::author::Preds::joint(p, p))
            }))
            .unwrap_err();
            assert!(
                matches!(err_apg, AuthorError::Unsupported { .. }),
                "expected Unsupported for APG momentum resume at start_step=1, got {err_apg:?}"
            );
        });
    }

    #[test]
    fn live_vram_cap_step_boundary_shrinks_resident_invalidates_graphs_and_expands_cleanly() {
        use crate::yield_gate::{LiveVramCapController, StepYieldGate};

        // 16 blocks x (512 * 512 * 4 = 1 MiB) = 16 MiB total weights (> 4 MiB planner floor).
        const MIB: u64 = 1 << 20;
        const DIM: usize = 512;
        const BLOCKS: usize = 16;
        const TOTAL_WEIGHT_BYTES: u64 = (BLOCKS * DIM * DIM * 4) as u64;
        let store = Arc::new(CheckpointWeightStore::new());
        for idx in 0..BLOCKS {
            store
                .insert_f32(
                    "model",
                    format!("blocks.{idx}.proj.weight"),
                    [DIM, DIM],
                    &vec![0.01f32; DIM * DIM],
                )
                .unwrap();
        }
        let state = [("x", TensorDesc::contiguous([DIM, DIM], crate::DType::F32))];
        let g = Net::record(&state, &store, |net, xs| {
            let row = net.slice(xs[0], 0, 0, 1)?;
            (0..BLOCKS).try_fold(row, |h, i| {
                net.block(i, "blocks", |b| b.linear("proj", h, DIM))
            })
        })
        .unwrap();

        let engine = Engine::cpu_with_vram_budget(SmArch::Sm120, 64 * MIB);
        let spec = RequestSpec::new(
            1,
            OperationId::new("test", "live_vram_cap"),
            HardwareBudget {
                usable_vram_bytes: 64 * MIB,
                vram_cap_bytes: Some(64 * MIB),
                steps: 4,
            },
        );
        let mut session = AuthorSession::new(Arc::clone(&engine), spec);
        session.rebind_weights(Arc::clone(&store));

        // Execute the graph so all 16 block weights are pinned resident (16 MiB).
        let x_bytes: Vec<u8> = vec![1.0f32; DIM * DIM]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let inputs = BTreeMap::from([(g.inputs[0], x_bytes)]);
        let _ = session.execute_graph(&g, &inputs).unwrap();
        assert_eq!(session.backend().resident_pinned_bytes(), TOTAL_WEIGHT_BYTES);
        assert_eq!(session.backend().stats().cuda_graph_invalidations, 0);
        assert!(session.plan_cache.len() >= 1);

        // Attach LiveVramCapController via StepYieldGate and record applied callbacks.
        let controller = LiveVramCapController::new_arc();
        let applied_log: Arc<Mutex<Vec<(Option<u64>, u64, u64)>>> =
            Arc::new(Mutex::new(Vec::new()));
        {
            let log = Arc::clone(&applied_log);
            controller.set_on_applied(Some(Arc::new(move |cap, actual, seq| {
                log.lock().unwrap().push((cap, actual, seq));
            })));
        }
        let gate = StepYieldGate::new_arc_with_vram_cap(Arc::clone(&controller));

        // Request live shrink to 8 MiB while session is active; apply at step boundary via `on_step`.
        controller.request_cap(Some(8 * MIB), 7);
        assert!(controller.has_pending());
        {
            let mut host = SessionRequestHost::new(&mut session).with_yield_gate(Arc::clone(&gate));
            with_request(&mut host, |r| {
                r.sampled(1, 4, "denoise", true);
            });
        }
        assert!(!controller.has_pending());
        assert_eq!(session.spec.hw_budget.vram_cap_bytes, Some(8 * MIB));
        assert_eq!(engine.vram_budget_bytes(), 8 * MIB);
        assert!(
            session.backend().resident_pinned_bytes() <= 8 * MIB,
            "resident pinned bytes must drop <= 8 MiB after live shrink (got {})",
            session.backend().resident_pinned_bytes()
        );
        assert_eq!(session.backend().stats().cuda_graph_invalidations, 1);
        assert_eq!(session.plan_cache.len(), 0);
        {
            let log = applied_log.lock().unwrap();
            assert_eq!(log.len(), 1);
            assert_eq!(log[0].0, Some(8 * MIB));
            assert!(log[0].1 <= 8 * MIB);
            assert_eq!(log[0].2, 7);
        }

        // Next step executes cleanly inside the tighter 8 MiB streaming cap without aborting.
        let (out_shrunk, _) = session.execute_graph(&g, &inputs).unwrap();
        assert_eq!(out_shrunk.outputs[&g.outputs[0]].len(), DIM * 4);

        // Session stays alive and can immediately expand back to 64 MiB: verify both `vram_cap_bytes`
        // and `usable_vram_bytes` / `effective_cap_bytes()` widen cleanly so a job that started or
        // shrunk under 8 MiB exits streaming and re-pins all 16 MiB on the next step.
        assert_eq!(session.spec.hw_budget.usable_vram_bytes, 8 * MIB);
        assert_eq!(session.spec.hw_budget.effective_cap_bytes(), 8 * MIB);
        controller.request_cap(Some(64 * MIB), 8);
        assert!(session.apply_pending_live_vram_cap());
        assert_eq!(session.spec.hw_budget.vram_cap_bytes, Some(64 * MIB));
        assert_eq!(session.spec.hw_budget.usable_vram_bytes, 64 * MIB);
        assert_eq!(session.spec.hw_budget.effective_cap_bytes(), 64 * MIB);
        assert_eq!(engine.vram_budget_bytes(), 64 * MIB);
        assert_eq!(session.backend().stats().cuda_graph_invalidations, 2);
        let (out, _) = session.execute_graph(&g, &inputs).unwrap();
        assert_eq!(out.outputs[&g.outputs[0]].len(), DIM * 4);
        assert_eq!(
            session.backend().resident_pinned_bytes(),
            TOTAL_WEIGHT_BYTES,
            "widening back to 64 MiB must exit streaming and re-pin all 16 blocks"
        );
    }

    #[test]
    fn apply_live_vram_cap_returns_zero_invalidated_graphs_when_none_captured() {
        const MIB: u64 = 1 << 20;
        let engine = Engine::cpu_with_vram_budget(SmArch::Sm120, 64 * MIB);
        let spec = RequestSpec::new(
            1,
            OperationId::new("test", "zero_graphs_cap"),
            HardwareBudget {
                usable_vram_bytes: 64 * MIB,
                vram_cap_bytes: Some(64 * MIB),
                steps: 1,
            },
        );
        let mut session = AuthorSession::new(Arc::clone(&engine), spec);
        assert_eq!(session.backend().stats().captured_graph_count, 0);

        let (_, invalidated_graphs) = session.apply_live_vram_cap(Some(16 * MIB));
        assert_eq!(
            invalidated_graphs, 0,
            "apply_live_vram_cap must return exact 0 dropped graphs when no graphs were captured"
        );
        assert_eq!(engine.vram_budget_bytes(), 16 * MIB);
        assert_eq!(session.backend().oom_limit_bytes(), Some(16 * MIB));
    }

    #[test]
    fn mid_run_expand_vram_syncs_sibling_warm_session_budget() {
        use crate::yield_gate::LiveVramCapController;

        const GIB: u64 = 1 << 30;
        let controller = LiveVramCapController::new_arc();
        let make_session = |op: &'static str, req_id: u64| {
            let engine = Engine::cpu_with_vram_budget(SmArch::Sm120, 96 * GIB);
            let spec = RequestSpec::new(
                req_id,
                OperationId::new("test", op),
                HardwareBudget {
                    usable_vram_bytes: 94 * GIB,
                    vram_cap_bytes: Some(94 * GIB),
                    steps: 4,
                },
            );
            let mut s = AuthorSession::new(Arc::clone(&engine), spec)
                .with_vram_cap_controller(Arc::clone(&controller));
            s.rebind_weights(Arc::new(CheckpointWeightStore::new()));
            (engine, s)
        };

        let (klein_engine, mut klein) = make_session("klein", 1);
        let (h3_engine, mut h3) = make_session("h3", 2);

        // 1. Idle shrink sets both warm sessions to 24 GiB.
        controller.request_cap(Some(24 * GIB), 1);
        let p1 = controller.take_pending().expect("shrink pending");
        let _ = klein.apply_live_vram_cap(p1.cap_bytes);
        let _ = h3.apply_live_vram_cap(p1.cap_bytes);
        controller.mark_applied(p1.cap_bytes, 0, p1.cap_seq);
        assert_eq!(klein_engine.vram_budget_bytes(), 24 * GIB);
        assert_eq!(klein.backend().oom_limit_bytes(), Some(24 * GIB));
        assert_eq!(h3_engine.vram_budget_bytes(), 24 * GIB);
        assert_eq!(h3.backend().oom_limit_bytes(), Some(24 * GIB));

        // 2. H3 runs and consumes ExpandVram(94 GiB) mid-run, leaving no pending request.
        controller.request_cap(Some(94 * GIB), 2);
        assert!(h3.apply_pending_live_vram_cap());
        assert!(!controller.has_pending());
        assert_eq!(h3_engine.vram_budget_bytes(), 94 * GIB);
        assert_eq!(h3.backend().oom_limit_bytes(), Some(94 * GIB));

        // 3. Reproduce HostAuthorSession::run_request_configured on Klein: backend.oom_limit_bytes
        //    and spec.hw_budget.vram_cap_bytes are already updated to 94 GiB, while
        //    engine.vram_budget_bytes() and spec.hw_budget.usable_vram_bytes (derived from the
        //    stale engine budget) are still stuck at 24 GiB. apply_pending_live_vram_cap() must
        //    still detect the mismatch and widen both engine.vram_budget_bytes() and
        //    usable_vram_bytes to 94 GiB.
        klein.backend_mut().config_mut().oom_limit_bytes = Some(94 * GIB);
        klein.set_request_spec(RequestSpec::new(
            3,
            OperationId::new("test", "klein"),
            HardwareBudget {
                usable_vram_bytes: klein_engine.vram_budget_bytes(),
                vram_cap_bytes: Some(94 * GIB),
                steps: 4,
            },
        ));
        assert_eq!(klein_engine.vram_budget_bytes(), 24 * GIB);
        assert_eq!(klein.spec.hw_budget.usable_vram_bytes, 24 * GIB);
        assert_eq!(klein.spec.hw_budget.vram_cap_bytes, Some(94 * GIB));
        assert_eq!(klein.backend().oom_limit_bytes(), Some(94 * GIB));
        assert!(klein.has_pending_live_vram_cap());
        assert!(klein.apply_pending_live_vram_cap());
        assert_eq!(klein_engine.vram_budget_bytes(), 94 * GIB);
        assert_eq!(klein.backend().oom_limit_bytes(), Some(94 * GIB));
        assert_eq!(klein.spec.hw_budget.vram_cap_bytes, Some(94 * GIB));
        assert_eq!(klein.spec.hw_budget.usable_vram_bytes, 94 * GIB);
        assert!(!klein.has_pending_live_vram_cap());
    }

    /// Regression for MUST-FIX #6 & SHOULD-FIX #3:
    /// - When `spec.hw_budget.usable_vram_bytes` is honestly strictly less than
    ///   `expected_engine_budget` (as on CUDA due to safety slack / workspace reserve),
    ///   synchronizing to the same committed cap epoch MUST be a no-op with zero redundant
    ///   CUDA graph invalidations and zero `plan_cache` wipes.
    /// - Direct `apply_live_vram_cap` advances `last_synced_vram_cap_epoch` when matching the
    ///   controller's committed cap.
    /// - Out-of-order stale `mark_applied_with_epoch(..., cap_seq < last_applied_seq)` never
    ///   clobbers `current_cap`.
    #[test]
    fn cuda_safety_slack_usable_vram_does_not_trigger_redundant_invalidation_on_live_cap_sync() {
        use crate::yield_gate::LiveVramCapController;

        const MIB: u64 = 1 << 20;
        const DIM: usize = 64;

        let store = Arc::new(CheckpointWeightStore::new());
        let w_data = vec![0.01f32; DIM * DIM];
        store
            .insert_f32("model", "blocks.0.proj.weight", [DIM, DIM], &w_data)
            .unwrap();
        let state = [("x", TensorDesc::contiguous([DIM, DIM], crate::DType::F32))];
        let g = Net::record(&state, &store, |net, xs| {
            let row = net.slice(xs[0], 0, 0, 1)?;
            net.block(0, "blocks", |b| b.linear("proj", row, DIM))
        })
        .unwrap();

        let engine = Engine::cpu_with_vram_budget(SmArch::Sm120, 64 * MIB);
        let controller = LiveVramCapController::new_arc();
        let spec = RequestSpec::new(
            1,
            OperationId::new("test", "cuda_slack_sync"),
            HardwareBudget {
                usable_vram_bytes: 64 * MIB,
                vram_cap_bytes: Some(64 * MIB),
                steps: 4,
            },
        );
        let mut session = AuthorSession::new(Arc::clone(&engine), spec)
            .with_vram_cap_controller(Arc::clone(&controller));
        session.rebind_weights(Arc::clone(&store));

        // Shrink to 32 MiB via controller (seq=1), then populate plan_cache under 32 MiB.
        controller.request_cap(Some(32 * MIB), 1);
        assert!(session.apply_pending_live_vram_cap());
        let x_bytes: Vec<u8> = vec![1.0f32; DIM * DIM]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let inputs = BTreeMap::from([(g.inputs[0], x_bytes)]);
        let _ = session.execute_graph(&g, &inputs).unwrap();
        assert!(session.plan_cache.len() >= 1);
        let invalidations_before = session.backend().stats().cuda_graph_invalidations;

        // Model CUDA's `mgr.usable_capacity_bytes() < expected_engine_budget` (4 MiB safety slack)
        // and advance controller epoch at the SAME committed cap (seq=2).
        session.spec.hw_budget.usable_vram_bytes = 28 * MIB;
        let (_, ep2) = controller.mark_applied_with_epoch(Some(32 * MIB), 4 * MIB, 2);
        assert!(ep2 > 1);
        assert!(session.has_pending_live_vram_cap());

        // Sibling epoch sync MUST see no cap/budget mismatch -> zero invalidations, plan_cache intact!
        assert!(
            !session.apply_pending_live_vram_cap(),
            "CUDA safety slack below expected_engine_budget must not trigger redundant re-apply"
        );
        assert_eq!(
            session.backend().stats().cuda_graph_invalidations,
            invalidations_before
        );
        assert!(
            session.plan_cache.len() >= 1,
            "plan_cache must remain intact on no-op CUDA safety-slack sync"
        );
        assert_eq!(session.spec.hw_budget.usable_vram_bytes, 28 * MIB);
        assert!(!session.has_pending_live_vram_cap());

        // Out-of-order stale `mark_applied_with_epoch` (seq=1 < last_applied_seq=2) must NOT
        // clobber `current_cap` back to 64 MiB.
        let (_, ep_stale) = controller.mark_applied_with_epoch(Some(64 * MIB), 4 * MIB, 1);
        assert_eq!(ep_stale, ep2);
        assert_eq!(controller.current_cap(), Some(32 * MIB));

        // Direct `apply_live_vram_cap(Some(32 MiB))` after a new same-cap epoch preserves
        // `plan_cache` AND advances `last_synced_vram_cap_epoch`.
        let (_, ep3) = controller.mark_applied_with_epoch(Some(32 * MIB), 4 * MIB, 3);
        assert!(ep3 > ep2);
        let _ = session.apply_live_vram_cap(Some(32 * MIB));
        assert!(session.plan_cache.len() >= 1);
        assert_eq!(session.spec.hw_budget.usable_vram_bytes, 28 * MIB);
        assert!(!session.has_pending_live_vram_cap());
    }
}
