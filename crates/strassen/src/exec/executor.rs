//! Checked schedule executor, CPU reference backend, hybrid OOM-catch step-down runner,
//! and the `1P` proof suite (`strassen::exec::executor`, D0/D1/D17).
//!
//! Invariants enforced on every run:
//! 1. [`execute_plan`] never runs an op of a plan [`CompiledPlan::verify`] hasn't passed.
//! 2. Zero unplanned device allocations are allowed between `Ready` (after [`ExecBackend::prepare`])
//!    and `TerminalJoin` (asserted via [`ExecBackend::allocations_since_ready`]).
//! 3. [`OomStepDownRunner`] executes tier 0 (fastest optimistic plan) first; ONLY on
//!    [`ExecError::OutOfMemory`] does it give back what lacked, idle tensors first, then weights the
//!    plan doesn't read, and step down to the next lower-VRAM tier in the [`PlanLadder`] with the
//!    weights that are there. All of them leave only if that tier lacks memory too, or there is none.
//!    Correctness, verification, and unplanned-allocation errors fail fast.

#![forbid(unsafe_code)]

use std::cell::{Cell, LazyCell};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::exec::check::{CheckError, CheckReceipt};
use crate::exec::graph::{
    DType, ElementwiseOp, GraphFingerprint, NodeId, OpGraph, OpKind, OpNode, SlotId, TensorDesc,
    ValId, WeightRef,
};
use crate::exec::kernels::{ExecTarget, KernelChoice, PlanError};
use crate::exec::planner::{
    ArenaSlice, CompiledPlan, EventId, HardwareBudget, PlanLadder, ResidencyMode, RowTile,
    ScheduleOp, SlotRef, VMM_PAGE_GRANULARITY_BYTES, tiled_tensor_desc,
};
use crate::exec::tensor_store::{
    BoundExecOutput, BoundOutputValue, DeviceTensorId, ExecInput, ExecOutputBinding, TRAVELLING,
};
use crate::toolkit::diffusion::{bf16_bits_to_f32, f32_to_bf16_bits};
use crate::{Memory, ShortAt, Shortage};
use executor_api::whole_mib;

/// Typed execution failure surface.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ExecError {
    #[error("request canceled during execution")]
    Cancelled,
    #[error(transparent)]
    Plan(PlanError),
    #[error("schedule verification failed before execution: {0}")]
    CheckFailed(#[from] CheckError),
    #[error(
        "out of memory at {location}: requested {} MiB, available {} MiB",
        whole_mib(*.requested_bytes) >> 20,
        *.available_bytes >> 20
    )]
    OutOfMemory {
        location: String,
        requested_bytes: u64,
        available_bytes: u64,
        short: Shortage,
    },
    #[error("{context} need page-locked RAM: {short}")]
    OutOfPinnedRam { context: String, short: Shortage },
    #[error("unplanned allocation during Ready->Running window: {count} allocation(s) detected")]
    UnplannedAllocation { count: u64 },
    #[error("missing graph input value {0}")]
    MissingInput(ValId),
    #[error("missing weight '{key}' in slot '{slot}'")]
    MissingWeight { slot: String, key: String },
    #[error("byte-length mismatch at {context}: expected {expected} B, got {actual} B")]
    ByteLengthMismatch {
        context: String,
        expected: usize,
        actual: usize,
    },
    #[error("backend execution error at {context}: {detail}")]
    Backend { context: String, detail: String },
    #[error("kernel '{kernel_id}' refused node '{node}' before launch: {detail}")]
    KernelRefused {
        node: String,
        kernel_id: String,
        detail: String,
    },
    #[error("all {attempted} plan ladder tier(s) exhausted after OOM; last error: {last_error}")]
    LadderExhausted {
        attempted: usize,
        last_error: String,
        short: Shortage,
    },
    #[error(
        "CUDA execution required at {context}, but backend target is {actual_target} ({detail})"
    )]
    CudaRequired {
        context: String,
        actual_target: ExecTarget,
        detail: String,
    },
    #[error("tensor value {tensor_id} (gen {handle_generation}) lost: {reason}")]
    ValueLost {
        tensor_id: u64,
        handle_generation: u64,
        live_generation: u64,
        reason: String,
    },
    #[error("invalid tensor binding at {context}: {detail}")]
    InvalidTensorBinding { context: String, detail: String },
    #[error("unsupported execution configuration at {context}: {detail}")]
    Unsupported { context: String, detail: String },
}

impl ExecError {
    /// `limit` has no room for the `requested_bytes` that `location` needs of the GPU's memory.
    pub(crate) fn past_limit(location: String, requested_bytes: u64, limit: u64) -> Self {
        let short = Shortage { asked: Some(requested_bytes), limit: Some(limit), ..Shortage::of(Memory::Gpu, ShortAt::Prepare) };
        Self::OutOfMemory { location, requested_bytes, available_bytes: limit, short }
    }

    /// `budget` has no `bytes` of RAM left.
    pub(crate) fn out_of_ram(at: ShortAt, location: impl Into<String>, bytes: usize, budget: &varena::PinnedHostBudget) -> Self {
        let short = short_of_ram(at, bytes, budget);
        Self::OutOfMemory { location: location.into(), requested_bytes: bytes as u64, available_bytes: short.free.unwrap_or(0), short }
    }

    /// Where it happened, unless the error knows that already.
    pub(crate) fn at(mut self, place: ShortAt) -> Self {
        if let Some(short) = self.short_mut().filter(|short| short.at == ShortAt::Other) {
            short.at = place;
        }
        self
    }

    /// With what `backend` has to say of the memory that was short.
    pub(crate) fn measured_by(mut self, backend: &impl ExecBackend) -> Self {
        if let Some(short) = self.short_mut() {
            *short = backend.measured(*short);
        }
        self
    }

    /// Whether RAM was short, not the card.
    pub(crate) fn lacks_ram(&self) -> bool {
        self.out_of_memory().is_some_and(|full| full.short.memory == Memory::Ram)
    }

    fn short_mut(&mut self) -> Option<&mut Shortage> {
        match self {
            Self::OutOfMemory { short, .. } | Self::OutOfPinnedRam { short, .. } | Self::LadderExhausted { short, .. } => Some(short),
            _ => None,
        }
    }

    pub fn out_of_memory(&self) -> Option<crate::OutOfMemory> {
        match self {
            Self::OutOfMemory { short, .. } | Self::OutOfPinnedRam { short, .. } | Self::LadderExhausted { short, .. } => {
                Some(crate::OutOfMemory { short: *short, detail: self.to_string() })
            }
            Self::Plan(err) => err.out_of_memory(),
            _ => None,
        }
    }
}

impl From<PlanError> for ExecError {
    fn from(error: PlanError) -> Self {
        match error {
            PlanError::Cancelled => Self::Cancelled,
            error => Self::Plan(error),
        }
    }
}

/// What a backend's `err` at `location` is to a plan: one that lacks memory can step down.
pub(crate) fn map_strassen_err(location: &str, requested_bytes: u64, err: crate::Error) -> ExecError {
    let (location, requested_bytes, available_bytes, short) = match err {
        crate::Error::Cancelled => return ExecError::Cancelled,
        crate::Error::OutOfMemory(crate::OutOfMemory { short, detail }) => {
            let asked = short.asked.or(Some(requested_bytes).filter(|&bytes| bytes > 0));
            (format!("{location}: {detail}"), requested_bytes, 0, Shortage { asked, ..short })
        }
        crate::Error::ForeignMemoryPressure { requested_bytes, available_driver_bytes, .. } => {
            let (asked, free) = (requested_bytes as u64, available_driver_bytes as u64);
            let short = Shortage { asked: Some(asked), free: Some(free), others: true, ..Shortage::of(Memory::Gpu, ShortAt::Other) };
            (location.to_owned(), asked, free, short)
        }
        other => return ExecError::Backend { context: location.to_owned(), detail: other.to_string() },
    };
    ExecError::OutOfMemory { location, requested_bytes, available_bytes, short }
}

pub(crate) fn short_of_ram(at: ShortAt, bytes: usize, budget: &varena::PinnedHostBudget) -> Shortage {
    Shortage {
        asked: Some(bytes as u64),
        free: Some(budget.remaining_bytes() as u64),
        reserved: Some(budget.used_bytes() as u64),
        limit: Some(budget.limit_bytes() as u64),
        ..Shortage::of(Memory::Ram, at)
    }
}

/// Default maximum number of compiled plans retained in [`CompiledPlanCache`]
/// (aligned with `DEFAULT_GRAPHLET_CACHE_CAP = 256` so 50-block per-layer DiT runs across
/// capture, dense-cached, and sparse-cached regimes remain warm without plan/graph eviction).
pub const DEFAULT_COMPILED_PLAN_CACHE_CAP: usize = 256;

const PLAN_KEY_FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const PLAN_KEY_FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

struct PlanKeyFnv64(u64);

impl PlanKeyFnv64 {
    #[inline]
    fn new() -> Self {
        Self(PLAN_KEY_FNV_OFFSET)
    }
}

impl Hasher for PlanKeyFnv64 {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(PLAN_KEY_FNV_PRIME);
        }
        self.0 = h;
    }
}

#[inline]
fn quantize_budget_vmm(bytes: u64) -> u64 {
    if bytes < VMM_PAGE_GRANULARITY_BYTES {
        bytes
    } else {
        bytes & !(VMM_PAGE_GRANULARITY_BYTES - 1)
    }
}

/// Complete structural lookup key for [`CompiledPlanCache`] (`cr-469` Phase 2).
///
/// Keyed by recorded [`GraphFingerprint`] (encoding exact shapes/sequence length, ops, and
/// weights), [`ExecTarget`], Ulysses `world_size`, attention-policy digest (dense vs block-sparse
/// / Sol / causal masks & precision contracts), and quantized memory budget class.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CompiledPlanKey {
    pub graph_fingerprint: GraphFingerprint,
    pub target: ExecTarget,
    pub world_size: usize,
    pub attention_policy_digest: u64,
    pub mem_budget_class: u64,
}

impl CompiledPlanKey {
    /// Compute a discrete VMM-page-aligned memory budget class from `budget`.
    pub fn mem_budget_class_for(budget: &HardwareBudget) -> u64 {
        let mut h = PlanKeyFnv64::new();
        quantize_budget_vmm(budget.usable_vram_bytes).hash(&mut h);
        budget.vram_cap_bytes.map(quantize_budget_vmm).hash(&mut h);
        quantize_budget_vmm(budget.effective_cap_bytes()).hash(&mut h);
        h.finish()
    }

    /// Derive a deterministic structural digest of every attention site's mask, sparsity,
    /// precision contract, and sequence-parallel flag in `graph`.
    pub fn attention_policy_digest_for_graph(graph: &OpGraph) -> u64 {
        let mut h = PlanKeyFnv64::new();
        for node in &graph.nodes {
            match &node.op {
                OpKind::Attention(params) => {
                    0u8.hash(&mut h);
                    node.id.0.hash(&mut h);
                    node.sequence_parallel.hash(&mut h);
                    params.hash(&mut h);
                    node.precision.hash(&mut h);
                }
                OpKind::MaskedAttention { params, .. } => {
                    1u8.hash(&mut h);
                    node.id.0.hash(&mut h);
                    node.sequence_parallel.hash(&mut h);
                    params.hash(&mut h);
                    node.precision.hash(&mut h);
                }
                _ => {}
            }
        }
        h.finish()
    }

    /// Build a [`CompiledPlanKey`] directly from `(graph, target, budget)`, extracting
    /// `world_size` and the attention-policy digest from `graph`.
    pub fn from_graph(graph: &OpGraph, target: ExecTarget, budget: &HardwareBudget) -> Self {
        Self::from_graph_with_attention_policy(
            graph,
            target,
            budget,
            Self::attention_policy_digest_for_graph(graph),
        )
    }

    /// Build a [`CompiledPlanKey`] with an explicit caller-supplied `attention_policy_digest`.
    pub fn from_graph_with_attention_policy(
        graph: &OpGraph,
        target: ExecTarget,
        budget: &HardwareBudget,
        attention_policy_digest: u64,
    ) -> Self {
        Self {
            graph_fingerprint: graph.fingerprint,
            target,
            world_size: graph.ulysses_rank.world_size,
            attention_policy_digest,
            mem_budget_class: Self::mem_budget_class_for(budget),
        }
    }
}

/// Telemetry counters for [`CompiledPlanCache`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompiledPlanCacheStats {
    pub capacity: usize,
    pub len: usize,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
}

/// Bounded LRU cache of immutable `Arc<CompiledPlan>`s keyed by [`CompiledPlanKey`] (`cr-469`).
///
/// Warm executions of identical `(seq_len, world_size, sparse_mode, target, mem_budget_class)`
/// reuse the already-compiled `Arc<CompiledPlan>` in O(log N) (`< 1 ms`) instead of recompiling
/// the full residency schedule on every run.
#[derive(Debug)]
pub struct CompiledPlanCache {
    capacity: usize,
    tick: u64,
    entries: HashMap<CompiledPlanKey, (Arc<CompiledPlan>, u64)>,
    lru: BTreeMap<u64, CompiledPlanKey>,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl Default for CompiledPlanCache {
    fn default() -> Self {
        Self::new(DEFAULT_COMPILED_PLAN_CACHE_CAP)
    }
}

impl CompiledPlanCache {
    /// Create a bounded LRU cache retaining at most `capacity` compiled plans.
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            tick: 0,
            entries: HashMap::with_capacity(capacity.min(DEFAULT_COMPILED_PLAN_CACHE_CAP)),
            lru: BTreeMap::new(),
            hits: 0,
            misses: 0,
            evictions: 0,
        }
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    pub fn stats(&self) -> CompiledPlanCacheStats {
        CompiledPlanCacheStats {
            capacity: self.capacity,
            len: self.entries.len(),
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
        }
    }

    #[inline]
    fn next_tick(&mut self) -> u64 {
        self.tick = self.tick.wrapping_add(1);
        self.tick
    }

    /// Look up `key`, promoting it to most-recently-used on hit.
    pub fn get(&mut self, key: &CompiledPlanKey) -> Option<Arc<CompiledPlan>> {
        let Some(&(_, old_tick)) = self.entries.get(key) else {
            self.misses = self.misses.saturating_add(1);
            return None;
        };
        let new_tick = self.next_tick();
        self.lru.remove(&old_tick);
        self.lru.insert(new_tick, *key);
        let entry = self.entries.get_mut(key).expect("entry checked above");
        entry.1 = new_tick;
        self.hits = self.hits.saturating_add(1);
        Some(Arc::clone(&entry.0))
    }

    /// Insert `plan` under `key`, evicting the least-recently-used entry if at capacity.
    pub fn insert(&mut self, key: CompiledPlanKey, plan: Arc<CompiledPlan>) {
        if self.capacity == 0 {
            return;
        }
        if let Some((_, old_tick)) = self.entries.remove(&key) {
            self.lru.remove(&old_tick);
        }
        while self.entries.len() >= self.capacity {
            let Some((&oldest_tick, _)) = self.lru.iter().next() else {
                break;
            };
            if let Some(evicted_key) = self.lru.remove(&oldest_tick) {
                self.entries.remove(&evicted_key);
                self.evictions = self.evictions.saturating_add(1);
            }
        }
        let tick = self.next_tick();
        self.lru.insert(tick, key);
        self.entries.insert(key, (plan, tick));
    }

    /// Look up `key` or compile via `compile()`, returning `(plan, cache_hit)`.
    pub fn get_or_compile<F>(
        &mut self,
        key: CompiledPlanKey,
        compile: F,
    ) -> Result<(Arc<CompiledPlan>, bool), PlanError>
    where
        F: FnOnce() -> Result<CompiledPlan, PlanError>,
    {
        if let Some(hit) = self.get(&key) {
            return Ok((hit, true));
        }
        let compiled = Arc::new(compile()?);
        self.insert(key, Arc::clone(&compiled));
        Ok((compiled, false))
    }

    /// Evict all cached compiled plans.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.lru.clear();
    }
}

/// Output bytes and execution receipt returned by [`execute_plan`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecOutput {
    pub outputs: BTreeMap<ValId, Vec<u8>>,
    pub residency_mode: ResidencyMode,
    pub allocations_during_run: u64,
    pub check_receipt: CheckReceipt,
}

/// Backend contract consuming a verified [`CompiledPlan`] schedule.
pub trait ExecBackend {
    /// Target architecture implemented by this backend.
    fn target(&self) -> ExecTarget;

    /// Workspace bytes `choice` needs for `node`'s shapes, measured by preparing the kernel on
    /// this backend (D18: vendor plans are built here, never while running). Backends that
    /// measure nothing refuse, so planning cannot proceed on a guess.
    fn workspace_bytes(
        &self,
        graph: &OpGraph,
        node: &OpNode,
        choice: &KernelChoice,
    ) -> Result<u64, PlanError> {
        let _ = (graph, node);
        Err(PlanError::WorkspaceUnresolved {
            node_id: choice.node_id,
            kernel_id: choice.kernel_id.clone(),
            query: choice.workspace_query.clone().unwrap_or_default(),
        })
    }

    /// Verify that bound weight sources support all encoded weight layouts (`Int8`, `Fp8`,
    /// `NvFp4`) referenced by `graph` before planning completes (`review-5400-ulysses-kernels` S4).
    fn validate_weight_sources(&self, _graph: &OpGraph) -> Result<(), PlanError> {
        Ok(())
    }

    /// Provision static arena, pinned weights, and staging/ring slot backing (`Preparing -> Ready`).
    /// May return [`ExecError::OutOfMemory`] if the plan's footprint exceeds live headroom.
    fn prepare(&mut self, graph: &OpGraph, plan: &CompiledPlan) -> Result<(), ExecError>;

    /// Pre-allocate or reserve surviving device output buffers BEFORE `Ready` (before
    /// `allocations_since_ready` / `StreamAllocWitness` snapshots) so `retain_device_output`
    /// performs zero allocations after `Ready` (`cr-444` Standards #2/#4, `review-5400-exec` S4).
    fn prepare_device_outputs(
        &mut self,
        _graph: &OpGraph,
        _plan: &CompiledPlan,
        _output_bindings: &BTreeMap<ValId, ExecOutputBinding>,
    ) -> Result<(), ExecError> {
        Ok(())
    }

    /// Count of device/arena allocations performed since the `Ready` boundary.
    fn allocations_since_ready(&self) -> u64;

    /// Copy an external graph input into its planned arena slice.
    fn write_input(&mut self, slice: &ArenaSlice, bytes: &[u8]) -> Result<(), ExecError>;

    /// Copy an output tensor's bytes out of its planned arena slice after `TerminalJoin`.
    fn read_output(&self, slice: &ArenaSlice) -> Result<Vec<u8>, ExecError>;

    /// Execute an async H2D weight transfer into a pre-allocated staging/ring slot, with the block's `inputs` behind them
    /// ([`OpGraph::travels`]).
    fn weight_h2d(
        &mut self,
        slot: SlotRef,
        weights: &[WeightRef],
        inputs: &[(ValId, u64)],
        bytes: u64,
    ) -> Result<(), ExecError>;

    /// Record a copy-ready event on the copy stream.
    fn signal_copy_ready(&mut self, event: EventId, slot: SlotRef) -> Result<(), ExecError>;

    /// Wait on a copy-ready event on the compute stream.
    fn wait_copy_ready(&mut self, event: EventId, slot: SlotRef) -> Result<(), ExecError>;

    /// Execute one planned kernel node strictly inside pre-allocated arena slices (zero allocs).
    #[allow(clippy::too_many_arguments)]
    fn execute_node(
        &mut self,
        node: &OpNode,
        kernel_id: &str,
        input_descs: &[&TensorDesc],
        input_slices: &[(ValId, ArenaSlice)],
        output_descs: &[&TensorDesc],
        output_slices: &[(ValId, ArenaSlice)],
        workspace_slice: Option<&ArenaSlice>,
        weight_slot: Option<SlotRef>,
    ) -> Result<(), ExecError>;

    /// Record a copy-free event on the compute stream.
    fn signal_copy_free(&mut self, event: EventId, slot: SlotRef) -> Result<(), ExecError>;

    /// Wait on a copy-free event on the copy stream.
    fn wait_copy_free(&mut self, event: EventId, slot: SlotRef) -> Result<(), ExecError>;

    /// Drain all outstanding copy-stream operations at `TerminalJoin`.
    fn terminal_join(&mut self, drain_events: &[EventId]) -> Result<(), ExecError>;

    /// Drain in-flight work and release all ephemeral arena and staging buffers before retry/exit.
    fn drain_and_release_ephemeral(&mut self);

    /// Drain in-flight work and release ephemeral arena/staging buffers while keeping shared
    /// immutable pinned weights warm (`cr-434` §6 rule 6: canceling one borrower must not evict
    /// shared immutable weights). Defaults to [`Self::drain_and_release_ephemeral`].
    fn drain_ephemeral_keep_pinned(&mut self) {
        self.drain_and_release_ephemeral();
    }

    /// [`Self::drain_ephemeral_keep_pinned`] before another try, as the last one lacked memory on the GPU. The RAM that weights
    /// are copied through stays, as none was lacking.
    fn drain_for_another_try(&mut self) {
        self.drain_ephemeral_keep_pinned();
    }

    /// What the model may hold just now, with its weights and all tensors. `None`: no limit.
    fn room(&self) -> Option<u64> {
        None
    }

    /// What the model could hold at most, whatever holds it now. `None`: no limit.
    fn limit(&self) -> Option<u64> {
        None
    }

    /// Whether `bytes`, `kept` of them tensors, may have room although [`Self::room`] is less, as that counts whole pages of
    /// idle tensors as taken. Not where something of another model, chat or program could have to make way.
    fn may_fit(&self, _bytes: u64, _kept: u64, _in_use: &BTreeSet<u64>) -> bool {
        false
    }

    /// The model had no room beside `kept` bytes, so it isn't tried again beside as much. A chat only grows.
    fn refuse(&mut self, _kept: u64) {}

    /// What all tensors of this backend take, or would take on the device: at least [`Self::kept_bytes`], for any step.
    fn tensor_bytes(&self) -> u64 {
        0
    }

    /// What of [`Self::room`] stays taken beside a step that uses the tensors `in_use`. Its plans count those that are
    /// `planned` themselves.
    fn kept_bytes(&self, _in_use: &BTreeSet<u64>, _planned: &BTreeSet<u64>) -> u64 {
        0
    }

    /// Makes room for what `plan` lacked and for the weights it still has to load; more than 0 if anything left, so that
    /// it is tried again. The kept graphs go first, alone: a step down would drop them too. Then the longest idle
    /// tensors, none of them `in_use`, move to host memory: they cost one copy when next read, weights a read of their
    /// file. Last, weights leave that the plan doesn't read, or only those of other models. `stays` says what else has to
    /// stay. `peak` is the plan's with its outputs, `_lacked` what an allocation asked for and what it could have had
    /// (0: not known). No tensor and no weight leaves for a plan that is past the hard limit by itself.
    fn release_idle(
        &mut self,
        _graph: &OpGraph,
        _plan: &CompiledPlan,
        _peak: u64,
        _lacked: (u64, u64),
        _in_use: &BTreeSet<u64>,
        _stays: Stays,
    ) -> u64 {
        0
    }

    /// `short` with what this backend's GPU has free, holds and may hold, where `short` doesn't say.
    fn measured(&self, short: Shortage) -> Shortage {
        short
    }

    /// Calibrate `base` with any per-GPU measured cost feedback bound to this backend (`cr-431`).
    fn calibrate_budget(
        &self,
        _fp: Option<GraphFingerprint>,
        base: HardwareBudget,
    ) -> HardwareBudget {
        base
    }

    fn begin_run_telemetry(&mut self) {}
    fn record_host_output_readback(&mut self, _bytes: u64) {}

    fn validate_device_input(
        &self,
        _expected_desc: &TensorDesc,
        _expected_bytes: u64,
        _handle: &DeviceTensorId,
    ) -> Result<(), ExecError> {
        unsupported_device_tensors("validate_device_input")
    }

    fn copy_device_input(
        &mut self,
        _slice: &ArenaSlice,
        _expected_desc: &TensorDesc,
        _handle: &DeviceTensorId,
    ) -> Result<(), ExecError> {
        unsupported_device_tensors("copy_device_input")
    }

    fn bind_direct_device_input(
        &mut self,
        _val_id: ValId,
        slice: &ArenaSlice,
        expected_desc: &TensorDesc,
        handle: &DeviceTensorId,
    ) -> Result<(), ExecError> {
        self.copy_device_input(slice, expected_desc, handle)
    }

    /// Copies an output that has just been made to where it stays.
    fn output_leaves(&mut self, _val_id: ValId, _slice: &ArenaSlice) -> Result<(), ExecError> {
        unsupported_device_tensors("output_leaves")
    }

    fn retain_device_output(
        &mut self,
        _val_id: ValId,
        _slice: &ArenaSlice,
        _desc: &TensorDesc,
    ) -> Result<DeviceTensorId, ExecError> {
        unsupported_device_tensors("retain_device_output")
    }

    fn retain_device_tensor(&mut self, _handle: &DeviceTensorId) -> Result<usize, ExecError> {
        unsupported_device_tensors("retain_device_tensor")
    }

    fn release_device_tensor(&mut self, _handle: &DeviceTensorId) -> Result<usize, ExecError> {
        unsupported_device_tensors("release_device_tensor")
    }

    fn readback_device_tensor(&mut self, _handle: &DeviceTensorId) -> Result<Vec<u8>, ExecError> {
        unsupported_device_tensors("readback_device_tensor")
    }

    fn import_device_tensor(
        &mut self,
        _desc: TensorDesc,
        _bytes: &[u8],
    ) -> Result<DeviceTensorId, ExecError> {
        unsupported_device_tensors("import_device_tensor")
    }

    /// Execute one verified [`CompiledPlan`] with mixed host/device bindings.
    ///
    /// Defaults to the canonical eager walker [`execute_plan_inner`]; backends with CUDA Graph or
    /// streaming graphlet capture override this so [`OomStepDownRunner`] is the single recovery
    /// loop for both eager and captured runs (`cr-444` Standards #4, `review-5400-exec` S9).
    ///
    /// When `allow_graph_capture` is `false` (default for legacy [`OomStepDownRunner::run`],
    /// `L1`), backends MUST execute eagerly without capturing whole-plan CUDA graphs or streaming
    /// graphlets.
    fn execute_bound_plan(
        &mut self,
        graph: &OpGraph,
        plan: &CompiledPlan,
        inputs: &BTreeMap<ValId, ExecInput<'_>>,
        output_bindings: &BTreeMap<ValId, ExecOutputBinding>,
        build_ordered: bool,
        allow_graph_capture: bool,
    ) -> Result<BoundExecOutput, ExecError>
    where
        Self: Sized,
    {
        let _ = allow_graph_capture;
        execute_plan_inner(graph, plan, self, inputs, output_bindings, build_ordered)
    }
}

fn unsupported_device_tensors<T>(context: &str) -> Result<T, ExecError> {
    Err(ExecError::Backend {
        context: context.to_owned(),
        detail: "backend does not support device-resident tensors".to_owned(),
    })
}

/// Execute a single [`CompiledPlan`] after verifying its two-stream schedule, asserting zero
/// unplanned allocations between `Ready` and `TerminalJoin`.
pub fn execute_plan<B: ExecBackend>(
    graph: &OpGraph,
    plan: &CompiledPlan,
    backend: &mut B,
    inputs: &BTreeMap<ValId, Vec<u8>>,
) -> Result<ExecOutput, ExecError> {
    let bound_inputs: BTreeMap<ValId, ExecInput<'_>> = inputs
        .iter()
        .map(|(&val, bytes)| (val, ExecInput::Host(bytes.as_slice())))
        .collect();
    let bound_outputs = BTreeMap::new();
    let out = execute_plan_inner(graph, plan, backend, &bound_inputs, &bound_outputs, false)?;
    Ok(ExecOutput {
        outputs: out.host_outputs,
        residency_mode: out.residency_mode,
        allocations_during_run: out.allocations_during_run,
        check_receipt: out.check_receipt,
    })
}

/// Execute a single [`CompiledPlan`] accepting mixed host and backend-owned device inputs
/// ([`ExecInput`]) and retaining requested outputs directly on device ([`ExecOutputBinding`])
/// with zero per-step host round-trips and repeated-output alias refcounting (`cr-434` §6).
pub fn execute_plan_with_bindings<B: ExecBackend>(
    graph: &OpGraph,
    plan: &CompiledPlan,
    backend: &mut B,
    inputs: &BTreeMap<ValId, ExecInput<'_>>,
    output_bindings: &BTreeMap<ValId, ExecOutputBinding>,
) -> Result<BoundExecOutput, ExecError> {
    execute_plan_inner(graph, plan, backend, inputs, output_bindings, true)
}

/// A plan has no room for an `in_place` input: it is read where it is, or not at all.
pub(super) fn refuse_away_from_its_place(
    graph: &OpGraph,
    val: ValId,
    input: &ExecInput<'_>,
) -> Result<(), ExecError> {
    if graph.in_place.contains(&val) && !matches!(input, ExecInput::DeviceDirect(_)) {
        return Err(ExecError::Backend {
            context: format!("input {val}"),
            detail: "it is planned in place and must be bound there".to_owned(),
        });
    }
    Ok(())
}

pub(crate) fn outputs_leave<B: ExecBackend>(
    backend: &mut B,
    leaving: &BTreeSet<ValId>,
    after: &ScheduleOp,
) -> Result<(), ExecError> {
    if let ScheduleOp::ComputeNode { output_slices, .. } = after
        && !leaving.is_empty()
    {
        for (val, slice) in output_slices.iter().filter(|(val, _)| leaving.contains(val)) {
            backend.output_leaves(*val, slice)?;
        }
    }
    Ok(())
}

/// An output leaves for the device only: at the end it isn't in the arena any more.
pub(crate) fn refuse_leaving_for_host(
    graph: &OpGraph,
    output_bindings: &BTreeMap<ValId, ExecOutputBinding>,
) -> Result<(), ExecError> {
    match graph.leaving.iter().find(|val| output_bindings.get(val) != Some(&ExecOutputBinding::Device)) {
        None => Ok(()),
        Some(val) => Err(ExecError::Unsupported {
            context: format!("output {val}"),
            detail: "an output that leaves the arena early must stay on the device".to_owned(),
        }),
    }
}

pub(crate) fn execute_plan_inner<B: ExecBackend>(
    graph: &OpGraph,
    plan: &CompiledPlan,
    backend: &mut B,
    inputs: &BTreeMap<ValId, ExecInput<'_>>,
    output_bindings: &BTreeMap<ValId, ExecOutputBinding>,
    build_ordered: bool,
) -> Result<BoundExecOutput, ExecError> {
    // 1. Always verify schedule safety before touching backend resources.
    let check_receipt = plan.verify(graph)?;
    refuse_leaving_for_host(graph, output_bindings)?;

    // 2. Validate required graph inputs upfront (host lengths + device generation/descriptor)
    //    before prepare() mutates warm backend state. Refuse device bindings on tiled tiers
    //    rather than silently round-tripping through host RAM (`review-5400-exec` S6).
    let is_tiled = matches!(plan.residency_mode, ResidencyMode::ActivationStriped { .. });
    for &inp_val in &graph.inputs {
        let Some(input) = inputs.get(&inp_val) else {
            return Err(ExecError::MissingInput(inp_val));
        };
        let desc = graph.value_desc(inp_val).ok_or_else(|| ExecError::Backend {
            context: format!("input {inp_val}"),
            detail: "missing value descriptor".to_owned(),
        })?;
        let expected_u64 = if is_tiled {
            desc.byte_len().map_err(|e| ExecError::Backend {
                context: format!("input {inp_val}"),
                detail: e.to_string(),
            })?
        } else {
            let slice = plan.arena.value_slices.get(&inp_val).ok_or_else(|| {
                ExecError::Backend {
                    context: format!("input {inp_val}"),
                    detail: "missing planned arena slice".to_owned(),
                }
            })?;
            slice.len
        };
        refuse_away_from_its_place(graph, inp_val, input)?;
        match input {
            ExecInput::Host(bytes) => {
                let expected = usize::try_from(expected_u64).map_err(|_| ExecError::Backend {
                    context: format!("input {inp_val}"),
                    detail: "input length exceeds usize".to_owned(),
                })?;
                if bytes.len() != expected {
                    return Err(ExecError::ByteLengthMismatch {
                        context: format!("input {inp_val}"),
                        expected,
                        actual: bytes.len(),
                    });
                }
            }
            ExecInput::Device(handle) | ExecInput::DeviceDirect(handle) => {
                let (mut desc, mut expected_u64) = (desc, expected_u64);
                if let Some(rows) = graph.bound_desc(inp_val, handle.desc()).filter(|&d| d != desc) {
                    (desc, expected_u64) = (rows, handle.byte_len());
                }
                if is_tiled {
                    return Err(ExecError::Unsupported {
                        context: format!("ActivationStriped input {inp_val}"),
                        detail: "device-resident inputs are unsupported on ActivationStriped tiers (refusing silent host readback)".to_owned(),
                    });
                }
                backend.validate_device_input(desc, expected_u64, handle)?;
            }
        }
    }
    if is_tiled {
        for out_val in graph.unique_outputs() {
            if output_bindings.get(&out_val).copied() == Some(ExecOutputBinding::Device) {
                return Err(ExecError::Unsupported {
                    context: format!("ActivationStriped output {out_val}"),
                    detail: "device-resident outputs are unsupported on ActivationStriped tiers (refusing silent host round-trip)".to_owned(),
                });
            }
        }
    }

    // 3. Reset per-run transfer counters, provision physical backing, and pre-reserve surviving
    //    device output buffers (`Preparing -> Ready`).
    backend.begin_run_telemetry();
    let lacked = |err: ExecError| err.at(ShortAt::Prepare);
    backend.prepare(graph, plan).map_err(lacked)?;
    backend.prepare_device_outputs(graph, plan, output_bindings).map_err(lacked)?;

    // 4. Sample Ready baseline BEFORE any input copy (`review-5400-exec` S4) and bind inputs.
    let allocs_before = backend.allocations_since_ready();
    let mut tiled_outputs: BTreeMap<ValId, Vec<u8>> = BTreeMap::new();
    if is_tiled {
        for out_val in graph.unique_outputs() {
            let desc = graph.value_desc(out_val).ok_or_else(|| ExecError::Backend {
                context: format!("output {out_val}"),
                detail: "missing value descriptor".to_owned(),
            })?;
            let total_bytes = desc.byte_len().map_err(|e| ExecError::Backend {
                context: format!("output {out_val}"),
                detail: e.to_string(),
            })?;
            let len = usize::try_from(total_bytes).map_err(|_| ExecError::Backend {
                context: format!("output {out_val}"),
                detail: "output length exceeds usize".to_owned(),
            })?;
            tiled_outputs.insert(out_val, vec![0u8; len]);
        }
    } else {
        for &inp_val in &graph.inputs {
            let slice = &plan.arena.value_slices[&inp_val];
            match &inputs[&inp_val] {
                ExecInput::Host(bytes) => backend.write_input(slice, bytes)?,
                ExecInput::Device(handle) => {
                    let desc = graph.value_desc(inp_val).ok_or_else(|| ExecError::Backend {
                        context: format!("input {inp_val}"),
                        detail: "missing value descriptor".to_owned(),
                    })?;
                    backend.copy_device_input(slice, desc, handle)?;
                }
                ExecInput::DeviceDirect(handle) => {
                    let desc = graph.bound_desc(inp_val, handle.desc());
                    let desc = desc.ok_or_else(|| ExecError::Backend {
                        context: format!("input {inp_val}"),
                        detail: "missing value descriptor".to_owned(),
                    })?;
                    backend.bind_direct_device_input(inp_val, slice, desc, handle)?;
                }
            }
        }
    }

    // 5. Run the exact checked schedule with zero unplanned allocations permitted.
    let mut active_tile: Option<RowTile> = None;
    let live = graph.live_descs(|val| match inputs.get(&val) {
        Some(ExecInput::DeviceDirect(handle)) => Some(handle.desc()),
        _ => None,
    });
    let live_desc = |val: ValId| live.get(&val).or_else(|| graph.value_desc(val));

    for op in &plan.schedule {
        match op {
            ScheduleOp::WeightH2D {
                slot,
                weights,
                inputs,
                bytes,
                ..
            } => {
                backend.weight_h2d(*slot, weights, inputs, *bytes)?;
            }
            ScheduleOp::SignalCopyReady { event, slot, .. } => {
                backend.signal_copy_ready(*event, *slot)?;
            }
            ScheduleOp::WaitCopyReady { event, slot, .. } => {
                backend.wait_copy_ready(*event, *slot)?;
            }
            ScheduleOp::TileInputRead {
                val_id,
                tile,
                host_byte_offset,
                slice,
                ..
            } => {
                active_tile = Some(*tile);
                let host: &[u8] = match inputs.get(val_id).ok_or(ExecError::MissingInput(*val_id))? {
                    ExecInput::Host(bytes) => bytes,
                    ExecInput::Device(_) | ExecInput::DeviceDirect(_) => {
                        return Err(ExecError::Unsupported {
                            context: format!("TileInputRead({val_id})"),
                            detail: "device-resident inputs are unsupported on ActivationStriped tiers".to_owned(),
                        });
                    }
                };
                let start = usize::try_from(*host_byte_offset).map_err(|_| ExecError::Backend {
                    context: format!("TileInputRead({val_id})"),
                    detail: "host_byte_offset exceeds usize".to_owned(),
                })?;
                let len = usize::try_from(slice.len).map_err(|_| ExecError::Backend {
                    context: format!("TileInputRead({val_id})"),
                    detail: "tile slice len exceeds usize".to_owned(),
                })?;
                let end = start.checked_add(len).ok_or_else(|| ExecError::Backend {
                    context: format!("TileInputRead({val_id})"),
                    detail: "host slice end overflows usize".to_owned(),
                })?;
                let chunk = host.get(start..end).ok_or_else(|| ExecError::Backend {
                    context: format!("TileInputRead({val_id})"),
                    detail: format!("host range {start}..{end} out of bounds (len={})", host.len()),
                })?;
                backend.write_input(slice, chunk)?;
            }
            ScheduleOp::ComputeNode {
                node_id,
                kernel_id,
                input_slices,
                output_slices,
                workspace_slice,
                weight_slot,
                ..
            } => {
                let node = graph.node(*node_id).ok_or_else(|| ExecError::Backend {
                    context: format!("node {node_id}"),
                    detail: "node missing from graph".to_owned(),
                })?;
                if let Some(tile) = active_tile {
                    let mut owned_in_descs = Vec::with_capacity(node.inputs.len());
                    for &val_id in &node.inputs {
                        let desc = graph.value_desc(val_id).ok_or_else(|| ExecError::Backend {
                            context: format!("node {node_id} input {val_id}"),
                            detail: "value desc missing from graph".to_owned(),
                        })?;
                        owned_in_descs.push(tiled_tensor_desc(desc, tile.row_count).map_err(
                            |e| ExecError::Backend {
                                context: format!("node {node_id} input {val_id}"),
                                detail: e.to_string(),
                            },
                        )?);
                    }
                    let mut owned_out_descs = Vec::with_capacity(node.outputs.len());
                    for &val_id in &node.outputs {
                        let desc = graph.value_desc(val_id).ok_or_else(|| ExecError::Backend {
                            context: format!("node {node_id} output {val_id}"),
                            detail: "value desc missing from graph".to_owned(),
                        })?;
                        owned_out_descs.push(tiled_tensor_desc(desc, tile.row_count).map_err(
                            |e| ExecError::Backend {
                                context: format!("node {node_id} output {val_id}"),
                                detail: e.to_string(),
                            },
                        )?);
                    }
                    let input_descs: Vec<&TensorDesc> = owned_in_descs.iter().collect();
                    let output_descs: Vec<&TensorDesc> = owned_out_descs.iter().collect();
                    backend.execute_node(
                        node,
                        kernel_id,
                        &input_descs,
                        input_slices,
                        &output_descs,
                        output_slices,
                        workspace_slice.as_ref(),
                        *weight_slot,
                    )?;
                } else {
                    let mut input_descs = Vec::with_capacity(node.inputs.len());
                    for &val_id in &node.inputs {
                        let desc = live_desc(val_id).ok_or_else(|| ExecError::Backend {
                            context: format!("node {node_id} input {val_id}"),
                            detail: "value desc missing from graph".to_owned(),
                        })?;
                        input_descs.push(desc);
                    }
                    let mut output_descs = Vec::with_capacity(node.outputs.len());
                    for &val_id in &node.outputs {
                        let desc = live_desc(val_id).ok_or_else(|| ExecError::Backend {
                            context: format!("node {node_id} output {val_id}"),
                            detail: "value desc missing from graph".to_owned(),
                        })?;
                        output_descs.push(desc);
                    }
                    backend.execute_node(
                        node,
                        kernel_id,
                        &input_descs,
                        input_slices,
                        &output_descs,
                        output_slices,
                        workspace_slice.as_ref(),
                        *weight_slot,
                    )?;
                }
            }
            ScheduleOp::TileOutputWrite {
                val_id,
                host_byte_offset,
                slice,
                ..
            } => {
                let chunk = backend.read_output(slice)?;
                backend.record_host_output_readback(chunk.len() as u64);
                let dst_buf = tiled_outputs.get_mut(val_id).ok_or_else(|| ExecError::Backend {
                    context: format!("TileOutputWrite({val_id})"),
                    detail: "missing pre-allocated tiled host output buffer".to_owned(),
                })?;
                let start = usize::try_from(*host_byte_offset).map_err(|_| ExecError::Backend {
                    context: format!("TileOutputWrite({val_id})"),
                    detail: "host_byte_offset exceeds usize".to_owned(),
                })?;
                let end = start.checked_add(chunk.len()).ok_or_else(|| ExecError::Backend {
                    context: format!("TileOutputWrite({val_id})"),
                    detail: "host output range overflows usize".to_owned(),
                })?;
                let dst_len = dst_buf.len();
                let dst = dst_buf.get_mut(start..end).ok_or_else(|| ExecError::Backend {
                    context: format!("TileOutputWrite({val_id})"),
                    detail: format!(
                        "host range {start}..{end} out of bounds (len={dst_len})"
                    ),
                })?;
                dst.copy_from_slice(&chunk);
            }
            ScheduleOp::SignalCopyFree { event, slot, .. } => {
                backend.signal_copy_free(*event, *slot)?;
            }
            ScheduleOp::WaitCopyFree { event, slot, .. } => {
                backend.wait_copy_free(*event, *slot)?;
            }
            ScheduleOp::TerminalJoin { drain_events, .. } => {
                backend.terminal_join(drain_events)?;
            }
        }
        outputs_leave(backend, &graph.leaving, op)?;
    }

    // 6. Export declared graph outputs into host buffers and/or pre-allocated device buffers.
    let (host_outputs, device_outputs, ordered_outputs) = export_bound_outputs(
        graph,
        plan,
        backend,
        output_bindings,
        is_tiled.then_some(tiled_outputs),
        build_ordered,
    )?;

    // 7. Enforce zero unplanned allocations across the ENTIRE Ready -> output-export window!
    let allocs_after = backend.allocations_since_ready();
    let unplanned = allocs_after.saturating_sub(allocs_before);
    if unplanned > 0 {
        release_exported_device_outputs(backend, &device_outputs, &ordered_outputs);
        return Err(ExecError::UnplannedAllocation { count: unplanned });
    }

    Ok(BoundExecOutput {
        ordered_outputs,
        host_outputs,
        device_outputs,
        residency_mode: plan.residency_mode,
        allocations_during_run: unplanned,
        check_receipt,
    })
}

pub(crate) fn release_exported_device_outputs<B: ExecBackend>(
    backend: &mut B,
    device_outputs: &BTreeMap<ValId, DeviceTensorId>,
    ordered_outputs: &[BoundOutputValue],
) {
    let mut counts: BTreeMap<u64, usize> = BTreeMap::new();
    for item in ordered_outputs {
        if let BoundOutputValue::Device(h) = item {
            *counts.entry(h.id()).or_insert(0) += 1;
        }
    }
    for handle in device_outputs.values() {
        let n = counts.get(&handle.id()).copied().unwrap_or(1);
        for _ in 0..n {
            let _ = backend.release_device_tensor(handle);
        }
    }
}

pub(crate) fn export_bound_outputs<B: ExecBackend>(
    graph: &OpGraph,
    plan: &CompiledPlan,
    backend: &mut B,
    output_bindings: &BTreeMap<ValId, ExecOutputBinding>,
    mut tiled_outputs: Option<BTreeMap<ValId, Vec<u8>>>,
    build_ordered: bool,
) -> Result<
    (
        BTreeMap<ValId, Vec<u8>>,
        BTreeMap<ValId, DeviceTensorId>,
        Vec<BoundOutputValue>,
    ),
    ExecError,
> {
    let mut host_outputs = BTreeMap::new();
    let mut device_outputs = BTreeMap::new();
    let mut ordered_outputs = if build_ordered {
        Vec::with_capacity(graph.outputs.len())
    } else {
        Vec::new()
    };

    let res: Result<(), ExecError> = (|| {
        for out_val in graph.unique_outputs() {
            let binding = output_bindings
                .get(&out_val)
                .copied()
                .unwrap_or(ExecOutputBinding::Host);
            let desc = graph.value_desc(out_val).ok_or_else(|| ExecError::Backend {
                context: format!("output {out_val}"),
                detail: "missing value descriptor".to_owned(),
            })?;
            match binding {
                ExecOutputBinding::Host => {
                    let bytes = if let Some(ref mut tiled) = tiled_outputs {
                        tiled.remove(&out_val).ok_or_else(|| ExecError::Backend {
                            context: format!("output {out_val}"),
                            detail: "missing tiled output buffer".to_owned(),
                        })?
                    } else {
                        let slice = plan.arena.value_slices.get(&out_val).ok_or_else(|| {
                            ExecError::Backend {
                                context: format!("output {out_val}"),
                                detail: "missing planned arena slice".to_owned(),
                            }
                        })?;
                        let b = backend.read_output(slice)?;
                        backend.record_host_output_readback(b.len() as u64);
                        b
                    };
                    host_outputs.insert(out_val, bytes);
                }
                ExecOutputBinding::Device => {
                    let handle = if let Some(ref mut tiled) = tiled_outputs {
                        let bytes = tiled.remove(&out_val).ok_or_else(|| ExecError::Backend {
                            context: format!("output {out_val}"),
                            detail: "missing tiled output buffer".to_owned(),
                        })?;
                        backend.import_device_tensor(desc.clone(), &bytes)?
                    } else {
                        let slice = plan.arena.value_slices.get(&out_val).ok_or_else(|| {
                            ExecError::Backend {
                                context: format!("output {out_val}"),
                                detail: "missing planned arena slice".to_owned(),
                            }
                        })?;
                        backend.retain_device_output(out_val, slice, desc)?
                    };
                    device_outputs.insert(out_val, handle);
                }
            }
        }

        if build_ordered {
            let mut seen_device = BTreeSet::new();
            for &out_val in &graph.outputs {
                if let Some(handle) = device_outputs.get(&out_val) {
                    if !seen_device.insert(out_val) {
                        backend.retain_device_tensor(handle)?;
                    }
                    ordered_outputs.push(BoundOutputValue::Device(handle.clone()));
                } else if let Some(bytes) = host_outputs.get(&out_val) {
                    ordered_outputs.push(BoundOutputValue::Host(bytes.clone()));
                } else {
                    return Err(ExecError::Backend {
                        context: format!("output {out_val}"),
                        detail: "missing exported output".to_owned(),
                    });
                }
            }
        }
        Ok(())
    })();

    if let Err(err) = res {
        release_exported_device_outputs(backend, &device_outputs, &ordered_outputs);
        return Err(err);
    }

    Ok((host_outputs, device_outputs, ordered_outputs))
}

/// Outcome of one tier attempt in [`OomStepDownRunner`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum StepDownOutcome {
    Succeeded,
    OutOfMemory { reason: String },
}

/// Telemetry record for one attempted residency tier.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepDownAttempt {
    pub tier_index: usize,
    pub residency_mode: ResidencyMode,
    pub peak_total_vram_bytes: u64,
    pub outcome: StepDownOutcome,
}

/// Full telemetry receipt produced by [`OomStepDownRunner::run`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepDownReceipt {
    pub winning_tier_index: usize,
    pub winning_mode: ResidencyMode,
    pub step_downs: usize,
    pub attempts: Vec<StepDownAttempt>,
    pub fit: Fit,
}

/// How a graph's last run fitted, so that its next one doesn't fail the same way first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Fit {
    /// The largest of the ladder's plans that the GPU had memory for.
    pub rung: usize,
    /// The largest one that RAM was enough for. It counts until the request ends.
    pub ram_rung: usize,
    /// How much less there was than it seemed. It counts until that much more is free.
    pub lacked_bytes: u64,
    /// [`ExecBackend::room`] after the run.
    pub room_bytes: u64,
}

/// What stays when [`ExecBackend::release_idle`] makes room, beside the tensors the step uses and the plan's weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stays {
    Nothing,
    /// The tensors of all running requests.
    Running,
    /// Those, and all weights of the step's model: the caller has something to give up before them.
    RunningAndModel,
}

/// Runs the ladder's largest plan that fits beside the tensors the step uses. If memory lacks nevertheless, at
/// preparation or between blocks, it drains the ephemeral buffers and tries the largest plan that does without
/// what lacked.
///
/// `allow_graph_capture` defaults to `false` (eager execution) for legacy [`Self::run`] (`L1`)
/// so offloaded models never unexpectedly capture whole-plan graphs or streaming graphlets unless
/// explicitly opted in via [`Self::with_graph_capture`], [`Self::run_with_graph_capture`], or
/// [`Self::run_with_bindings`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OomStepDownRunner {
    pub allow_graph_capture: bool,
    pub last: Option<Fit>,
    /// Only the ladder's first plan runs, and if it lacks memory the model's weights stay: the caller has something to
    /// give up before them.
    pub first_plan_only: bool,
    /// What stays free beside the step for the ones after it.
    pub keep_free: u64,
    /// [`ExecBackend::room`], if it was asked for this step already: the driver takes long to answer.
    pub room: Option<u64>,
}

impl OomStepDownRunner {
    /// Construct a runner with `allow_graph_capture = false` (eager by default, `L1`).
    #[inline]
    pub const fn new() -> Self {
        Self {
            allow_graph_capture: false,
            last: None,
            first_plan_only: false,
            keep_free: 0,
            room: None,
        }
    }

    /// With how this graph's last run fitted.
    #[inline]
    pub const fn after(mut self, last: Option<Fit>) -> Self {
        self.last = last;
        self
    }

    /// Explicitly opt into (or out of) whole-plan / streaming CUDA Graph capture on this runner.
    #[inline]
    pub const fn with_graph_capture(mut self, allow_graph_capture: bool) -> Self {
        self.allow_graph_capture = allow_graph_capture;
        self
    }

    pub const fn with_first_plan_only(mut self, first_plan_only: bool) -> Self {
        self.first_plan_only = first_plan_only;
        self
    }

    pub const fn with_room(mut self, room: Option<u64>) -> Self {
        self.room = room;
        self
    }

    pub const fn keeping_free(mut self, bytes: u64) -> Self {
        self.keep_free = bytes;
        self
    }

    /// Execute `ladder` with host-only inputs. Defaults to eager (`allow_graph_capture = false`,
    /// `L1`) so legacy callers never trigger unplanned CUDA graph/graphlet capture.
    pub fn run<B: ExecBackend>(
        graph: &OpGraph,
        ladder: &PlanLadder,
        backend: &mut B,
        inputs: &BTreeMap<ValId, Vec<u8>>,
    ) -> Result<(ExecOutput, StepDownReceipt), ExecError> {
        Self::new().run_host(graph, ladder, backend, inputs)
    }

    /// Execute `ladder` with host-only inputs and an explicit `allow_graph_capture` opt-in (`L1`).
    pub fn run_with_graph_capture<B: ExecBackend>(
        graph: &OpGraph,
        ladder: &PlanLadder,
        backend: &mut B,
        inputs: &BTreeMap<ValId, Vec<u8>>,
        allow_graph_capture: bool,
    ) -> Result<(ExecOutput, StepDownReceipt), ExecError> {
        Self::new()
            .with_graph_capture(allow_graph_capture)
            .run_host(graph, ladder, backend, inputs)
    }

    /// Execute `ladder` with host-only inputs honoring `self.allow_graph_capture`.
    pub fn run_host<B: ExecBackend>(
        &self,
        graph: &OpGraph,
        ladder: &PlanLadder,
        backend: &mut B,
        inputs: &BTreeMap<ValId, Vec<u8>>,
    ) -> Result<(ExecOutput, StepDownReceipt), ExecError> {
        let bound_inputs: BTreeMap<ValId, ExecInput<'_>> = inputs
            .iter()
            .map(|(&val, bytes)| (val, ExecInput::Host(bytes.as_slice())))
            .collect();
        let (out, receipt) =
            self.run_inner(graph, ladder, backend, &bound_inputs, &BTreeMap::new(), false)?;
        Ok((
            ExecOutput {
                outputs: out.host_outputs,
                residency_mode: out.residency_mode,
                allocations_during_run: out.allocations_during_run,
                check_receipt: out.check_receipt,
            },
            receipt,
        ))
    }

    /// Execute `ladder` with mixed host/device [`ExecInput`]s and [`ExecOutputBinding`]s,
    /// stepping down cleanly on [`ExecError::OutOfMemory`] while preserving surviving
    /// device-resident tensors across retries (`cr-434` §6 & §7) and explicitly opting into
    /// CUDA Graph / streaming graphlet capture when enabled on `backend`.
    pub fn run_with_bindings<B: ExecBackend>(
        graph: &OpGraph,
        ladder: &PlanLadder,
        backend: &mut B,
        inputs: &BTreeMap<ValId, ExecInput<'_>>,
        output_bindings: &BTreeMap<ValId, ExecOutputBinding>,
    ) -> Result<(BoundExecOutput, StepDownReceipt), ExecError> {
        Self::new()
            .with_graph_capture(true)
            .run_bound(graph, ladder, backend, inputs, output_bindings)
    }

    /// Execute `ladder` with mixed host/device bindings honoring `self.allow_graph_capture`.
    pub fn run_bound<B: ExecBackend>(
        &self,
        graph: &OpGraph,
        ladder: &PlanLadder,
        backend: &mut B,
        inputs: &BTreeMap<ValId, ExecInput<'_>>,
        output_bindings: &BTreeMap<ValId, ExecOutputBinding>,
    ) -> Result<(BoundExecOutput, StepDownReceipt), ExecError> {
        self.run_inner(graph, ladder, backend, inputs, output_bindings, true)
    }

    /// Which of the ladder's plans a run would try first.
    pub(crate) fn first_rung<B: ExecBackend>(
        &self,
        graph: &OpGraph,
        ladder: &PlanLadder,
        backend: &B,
        inputs: &BTreeMap<ValId, ExecInput<'_>>,
        output_bindings: &BTreeMap<ValId, ExecOutputBinding>,
    ) -> usize {
        let (in_use, surviving) = (tensors_of(inputs), surviving_bytes(graph, output_bindings));
        let (room, kept) = self.count(ladder, backend, &in_use, &planned_tensors(graph, inputs), surviving);
        let (counted, _) = self.start(ladder, room, kept);
        self.first_or(counted, ladder, backend, room, kept, &in_use).max(self.ram_rung(ladder))
    }

    /// The room, and what is taken of it beside a step that uses the tensors `in_use` and leaves `surviving` bytes. Where the
    /// first plan has room beside all tensors, that is all of them, as looking at each takes time at every step.
    fn count<B: ExecBackend>(
        &self,
        ladder: &PlanLadder,
        backend: &B,
        in_use: &InUse<'_>,
        planned: &BTreeSet<u64>,
        surviving: u64,
    ) -> (u64, u64) {
        if self.first_plan_only {
            return (u64::MAX, 0);
        }
        let room = self.room.or_else(|| backend.room()).unwrap_or(u64::MAX);
        let more = surviving.saturating_add(self.keep_free);
        let most = backend.tensor_bytes().saturating_add(more);
        let all_fit = self.all_fit(ladder, room, most);
        (room, if all_fit { most } else { backend.kept_bytes(in_use, planned).saturating_add(more) })
    }

    /// Whether the first plan has room beside `most` bytes, whatever its pages round up to.
    pub(crate) fn all_fit(&self, ladder: &PlanLadder, room: u64, most: u64) -> bool {
        self.last.is_none_or(|last| last.lacked_bytes == 0) && ladder.peak(0).saturating_add(most) <= room
    }

    /// The first plan where it lacks less than a block by the count, as only a try tells whether it does. Not for a step that
    /// isn't repeated, nor with room kept for a draft head.
    pub(crate) fn first_or<B: ExecBackend>(
        &self,
        counted: usize,
        ladder: &PlanLadder,
        backend: &B,
        room: u64,
        kept: u64,
        in_use: &InUse<'_>,
    ) -> usize {
        let whole = ladder.taken(0).saturating_add(kept);
        let nearly = (room.saturating_add(1)..room.saturating_add(ladder.largest_block())).contains(&whole);
        let tries = counted > 0 && nearly && self.allow_graph_capture && self.keep_free == 0;
        if tries && backend.may_fit(whole, kept, in_use) { 0 } else { counted }
    }

    fn ram_rung(&self, ladder: &PlanLadder) -> usize {
        self.last.filter(|_| !self.first_plan_only).map_or(0, |last| last.ram_rung.min(ladder.last()))
    }

    /// The plan the GPU has memory for with `room` of which `kept` is taken, and what is known to lack.
    pub(crate) fn start(&self, ladder: &PlanLadder, room: u64, kept: u64) -> (usize, u64) {
        let left = room.saturating_sub(kept);
        let lacked = self.last.filter(|last| room < last.room_bytes.saturating_add(last.lacked_bytes));
        let lacked = lacked.map_or(0, |last| last.lacked_bytes);
        let rung = match self.first_plan_only {
            true => 0,
            false => ladder.start(left.saturating_sub(lacked), self.last.map(|last| last.rung)),
        };
        (rung, lacked)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_inner<B: ExecBackend>(
        &self,
        graph: &OpGraph,
        ladder: &PlanLadder,
        backend: &mut B,
        inputs: &BTreeMap<ValId, ExecInput<'_>>,
        output_bindings: &BTreeMap<ValId, ExecOutputBinding>,
        build_ordered: bool,
    ) -> Result<(BoundExecOutput, StepDownReceipt), ExecError> {
        let in_use = tensors_of(inputs);
        let surviving = surviving_bytes(graph, output_bindings);
        // Outputs lie beside the plan. If they don't fit with the smallest, no weight is loaded, or leaves, to find out.
        let least = ladder.peak(ladder.last()).saturating_add(surviving);
        if let Some(limit) = backend.limit().filter(|&limit| least > limit) {
            let err = ExecError::past_limit("the smallest plan with its outputs".to_owned(), least, limit);
            return Err(err.measured_by(backend));
        }
        let planned = planned_tensors(graph, inputs);
        let kept_by = |backend: &B| backend.kept_bytes(&in_use, &planned).saturating_add(surviving).saturating_add(self.keep_free);
        let (room, kept) = self.count(ladder, backend, &in_use, &planned, surviving);
        let (counted, lacked_bytes) = self.start(ladder, room, kept);
        let first = self.first_or(counted, ladder, backend, room, kept, &in_use);
        let mut fit = Fit { rung: first, ram_rung: self.ram_rung(ladder), lacked_bytes, room_bytes: room };
        let mut rung = first.max(fit.ram_rung);
        let mut attempts = Vec::new();
        let ram_stays = Cell::new(false);

        loop {
            let plan = ladder.plan(rung)?;
            let attempt = |backend: &mut B| {
                let done = backend.execute_bound_plan(
                    graph,
                    plan,
                    inputs,
                    output_bindings,
                    build_ordered,
                    self.allow_graph_capture,
                );
                done.map_err(|err| err.at(ShortAt::Step))
            };
            let last_try = !self.first_plan_only && rung == ladder.last();
            let stays = match last_try {
                _ if self.first_plan_only => Stays::RunningAndModel,
                true => Stays::Nothing,
                false => Stays::Running,
            };
            let release = |backend: &mut B, lacked: (u64, u64)| {
                let peak = plan.peak_total_vram_bytes.saturating_add(surviving);
                let freed = backend.release_idle(graph, plan, peak, lacked, &in_use, stays);
                if freed > 0 {
                    backend.drain_for_another_try();
                    ram_stays.set(true);
                }
                freed
            };
            let try_plan = |backend: &mut B| {
                let mut outcome = attempt_releasing(backend, attempt, release);
                // What stayed for the copies goes back before anything is refused for want of RAM.
                while ram_stays.take() && outcome.as_ref().is_err_and(ExecError::lacks_ram) {
                    backend.drain_ephemeral_keep_pinned();
                    outcome = attempt_releasing(backend, attempt, release);
                }
                outcome
            };
            let mut outcome = try_plan(backend);
            // Each smaller plan sends more of what travels to RAM.
            let no_ram_to_travel = matches!(&outcome, Err(ExecError::OutOfMemory { location, .. }) if location == TRAVELLING);
            // A smaller plan begins with the weights that are there: most of them are its own too. All of them
            // leave only before the smallest gives up.
            if last_try && !no_ram_to_travel && let Err(err @ ExecError::OutOfMemory { .. }) = &outcome {
                let lacked = err.to_string();
                backend.drain_and_release_ephemeral();
                outcome = try_plan(backend);
                if outcome.is_ok() {
                    tracing::info!("a step finished only at the second try of the smallest plan: {lacked}");
                }
            }
            let (location, requested_bytes, available_bytes, short) = match outcome {
                Ok(output) => {
                    let step_downs = attempts.len();
                    if fit.rung > counted || fit.lacked_bytes > 0 {
                        fit.room_bytes = backend.room().unwrap_or(u64::MAX);
                    }
                    if fit.rung > counted {
                        let kept = kept_by(backend);
                        let seemed = fit.room_bytes.min(room).saturating_sub(kept);
                        fit.lacked_bytes = seemed.saturating_sub(ladder.taken(fit.rung));
                    }
                    attempts.push(StepDownAttempt {
                        tier_index: rung,
                        residency_mode: plan.residency_mode,
                        peak_total_vram_bytes: plan.peak_total_vram_bytes,
                        outcome: StepDownOutcome::Succeeded,
                    });
                    return Ok((
                        output,
                        StepDownReceipt {
                            winning_tier_index: rung,
                            winning_mode: plan.residency_mode,
                            step_downs,
                            attempts,
                            fit,
                        },
                    ));
                }
                Err(ExecError::OutOfMemory { location, requested_bytes, available_bytes, short }) => {
                    (location, requested_bytes, available_bytes, short)
                }
                Err(non_oom) => {
                    let non_oom = non_oom.measured_by(backend);
                    backend.drain_ephemeral_keep_pinned();
                    return Err(non_oom);
                }
            };
            let reason = format!(
                "OOM at {location} (requested {} MiB, available {} MiB)",
                whole_mib(requested_bytes) >> 20,
                available_bytes >> 20
            );
            attempts.push(StepDownAttempt {
                tier_index: rung,
                residency_mode: plan.residency_mode,
                peak_total_vram_bytes: plan.peak_total_vram_bytes,
                outcome: StepDownOutcome::OutOfMemory { reason: reason.clone() },
            });
            if rung < counted {
                backend.refuse(kept);
            }
            let shortfall = requested_bytes.saturating_sub(available_bytes).max(1);
            let of_gpu = short.memory == Memory::Gpu;
            let next = match available_bytes {
                1.. if of_gpu => ladder.largest_within(plan.peak_total_vram_bytes.saturating_sub(shortfall)),
                // How much smaller a plan has to be isn't known: each further try goes further down.
                _ => ladder.last().min(rung + attempts.len()),
            };
            let next = next.max(counted);
            let keeps_weights = self.first_plan_only || no_ram_to_travel;
            let ends = keeps_weights || next <= rung;
            let short = backend.measured(short);
            if ends && !keeps_weights {
                backend.drain_and_release_ephemeral();
            } else if of_gpu {
                backend.drain_for_another_try();
                ram_stays.set(true);
            } else {
                backend.drain_ephemeral_keep_pinned();
            }
            if ends {
                // Without this no one can tell a card that's too small from a plan that's too large.
                let last_error = match backend.room().filter(|_| of_gpu && !self.first_plan_only) {
                    Some(room) => format!(
                        "{reason}; the smallest plan needs {} MiB of the GPU beside {} that stay, and {} are usable",
                        plan.peak_total_vram_bytes >> 20, kept_by(backend) >> 20, room >> 20
                    ),
                    None => reason,
                };
                return Err(ExecError::LadderExhausted { attempted: attempts.len(), last_error, short });
            }
            tracing::info!(
                graph = %graph.fingerprint,
                from = ?plan.residency_mode,
                from_mib = plan.peak_total_vram_bytes >> 20,
                to_mib = ladder.peak(next) >> 20,
                "a step takes a smaller plan: {reason}"
            );
            rung = next;
            match of_gpu {
                true => fit.rung = next,
                false => fit.ram_rung = next,
            }
        }
    }
}

/// The tensors a step uses, gathered once somebody asks: a step that fits needn't.
pub(crate) type InUse<'a> = LazyCell<BTreeSet<u64>, Box<dyn FnOnce() -> BTreeSet<u64> + 'a>>;

pub(crate) fn tensors_of<'a>(inputs: &'a BTreeMap<ValId, ExecInput<'_>>) -> InUse<'a> {
    let handles = inputs.values().filter_map(|input| match input {
        ExecInput::Host(_) => None,
        ExecInput::Device(handle) | ExecInput::DeviceDirect(handle) => Some(handle.id()),
    });
    LazyCell::new(Box::new(|| handles.collect()))
}

/// Those whose bytes are in the plans of `graph`, on the card or in a slot.
pub(crate) fn planned_tensors(graph: &OpGraph, inputs: &BTreeMap<ValId, ExecInput<'_>>) -> BTreeSet<u64> {
    let bound = graph.travels.keys().filter_map(|val| match inputs.get(val)? {
        ExecInput::DeviceDirect(handle) => Some(handle.id()),
        _ => None,
    });
    bound.collect()
}

/// Those that a step reads where they lie, so that they can't leave the card.
pub(crate) fn read_where_they_lie(inputs: &BTreeMap<ValId, ExecInput<'_>>) -> BTreeSet<u64> {
    let direct = inputs.values().filter_map(|input| match input {
        ExecInput::DeviceDirect(handle) => Some(handle.id()),
        _ => None,
    });
    direct.collect()
}

pub(crate) fn surviving_bytes(graph: &OpGraph, bindings: &BTreeMap<ValId, ExecOutputBinding>) -> u64 {
    let on_device = |(id, binding): (&ValId, &ExecOutputBinding)| {
        matches!(binding, ExecOutputBinding::Device).then_some(*id)
    };
    CompiledPlan::surviving_output_bytes(graph, bindings.iter().filter_map(on_device))
}

/// Attempts again each time `release` frees something of what the attempt lacked: an error names the
/// one allocation that failed, and the next may lack room too.
fn attempt_releasing<B, T>(
    backend: &mut B,
    mut attempt: impl FnMut(&mut B) -> Result<T, ExecError>,
    mut release: impl FnMut(&mut B, (u64, u64)) -> u64,
) -> Result<T, ExecError> {
    loop {
        let outcome = attempt(backend);
        let Err(err @ ExecError::OutOfMemory { requested_bytes, available_bytes, short, .. }) = &outcome else {
            return outcome;
        };
        // What leaves the GPU goes to RAM, or is read from there again.
        if short.memory != Memory::Gpu {
            return outcome;
        }
        if release(backend, (*requested_bytes, *available_bytes)) == 0 {
            return outcome;
        }
        tracing::info!("something idle left the card, as a step lacked memory: {err}");
    }
}

/// Fault-injection controls for negative-control testing on [`CpuRefBackend`].
#[derive(Debug, Clone, Default)]
pub struct CpuFaultInjector {
    /// Fail [`ExecBackend::prepare`] with `OutOfMemory` whenever `plan.peak_total_vram_bytes > limit`.
    pub oom_limit_bytes: Option<u64>,
    /// Inject a one-shot mid-run `OutOfMemory` when `execute_node` reaches this `NodeId`
    /// (cleared automatically by `drain_and_release_ephemeral`).
    pub inject_oom_once_at_node: Option<NodeId>,
    /// Inject one unplanned device allocation counter increment when `execute_node` reaches this
    /// `NodeId` (negative control for zero-allocation enforcement).
    pub inject_unplanned_alloc_at_node: Option<NodeId>,
}

struct StagedSlotBuffer {
    generation: u64,
    capacity_bytes: usize,
    storage: Vec<u8>,
    /// Maps `(slot_name, weight_key)` -> `(offset, len)` inside `storage`.
    offsets: BTreeMap<(String, String), (usize, usize)>,
}

/// Pure-Rust, zero-unsafe, allocation-tracked CPU reference implementation of [`ExecBackend`].
#[derive(Default)]
pub struct CpuRefBackend {
    host_weights: BTreeMap<(String, String), Vec<u8>>,
    arena: Vec<u8>,
    pinned_weights: BTreeMap<(String, String), Vec<u8>>,
    staged_slots: BTreeMap<SlotId, StagedSlotBuffer>,
    ready_events: BTreeSet<EventId>,
    free_events: BTreeSet<EventId>,
    total_device_allocations: u64,
    allocations_at_ready: u64,
    pub prepare_count: usize,
    pub drain_count: usize,
    pub fault_injector: CpuFaultInjector,
}

impl CpuRefBackend {
    pub fn new() -> Self {
        Self::default()
    }

    /// Physical arena byte length currently allocated by [`ExecBackend::prepare`].
    pub fn allocated_arena_bytes(&self) -> usize {
        self.arena.len()
    }

    /// Number of times [`ExecBackend::prepare`] has been invoked.
    pub fn prepare_count(&self) -> usize {
        self.prepare_count
    }

    /// Register raw host bytes for a weight `(slot, key)`.
    pub fn insert_weight_bytes(
        &mut self,
        slot: impl Into<String>,
        key: impl Into<String>,
        bytes: Vec<u8>,
    ) {
        self.host_weights.insert((slot.into(), key.into()), bytes);
    }

    /// Register `f32` host weights encoded as little-endian `F32` bytes.
    pub fn insert_weight_f32(
        &mut self,
        slot: impl Into<String>,
        key: impl Into<String>,
        values: &[f32],
    ) {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for &v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.insert_weight_bytes(slot, key, bytes);
    }

    /// Register `f32` host weights quantized to IEEE-754 little-endian `BF16` bytes.
    pub fn insert_weight_bf16(
        &mut self,
        slot: impl Into<String>,
        key: impl Into<String>,
        values: &[f32],
    ) {
        let mut bytes = Vec::with_capacity(values.len() * 2);
        for &v in values {
            bytes.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
        }
        self.insert_weight_bytes(slot, key, bytes);
    }
}

fn read_elem_f32(buf: &[u8], base: usize, idx: usize, dtype: DType) -> Result<f32, ExecError> {
    match dtype {
        DType::F32 => {
            let off = base + idx * 4;
            let bytes = buf.get(off..off + 4).ok_or_else(|| ExecError::Backend {
                context: "read_elem_f32(F32)".to_owned(),
                detail: format!("offset {off}..{} out of bounds (len={})", off + 4, buf.len()),
            })?;
            Ok(f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
        }
        DType::Bf16 => {
            let off = base + idx * 2;
            let bytes = buf.get(off..off + 2).ok_or_else(|| ExecError::Backend {
                context: "read_elem_f32(Bf16)".to_owned(),
                detail: format!("offset {off}..{} out of bounds (len={})", off + 2, buf.len()),
            })?;
            Ok(bf16_bits_to_f32(u16::from_le_bytes([bytes[0], bytes[1]])))
        }
        other => Err(ExecError::Backend {
            context: "read_elem_f32".to_owned(),
            detail: format!("unsupported CPU ref dtype {other}"),
        }),
    }
}

/// CPU reference of [`OpKind::GatedStreamSum`]: `at` is the arena offset of x, gate and output.
pub(super) fn gated_stream_sum_ref(
    arena: &mut [u8],
    [x, gate, out]: [usize; 3],
    shape: &[usize],
    dtype: DType,
    scale: f32,
) -> Result<(), ExecError> {
    let (streams, dim) = (shape[1], shape[2]);
    for t in 0..shape[0] {
        for c in 0..dim {
            let mut sum = 0.0_f32;
            for s in 0..streams {
                let i = (t * streams + s) * dim + c;
                sum += read_elem_f32(arena, x, i, dtype)?
                    * crate::exec::delta_net::sigmoid_f32(read_elem_f32(arena, gate, i, dtype)?);
            }
            write_elem_f32(arena, out, t * dim + c, dtype, scale * sum)?;
        }
    }
    Ok(())
}

/// CPU reference of [`OpKind::GatedStreamAdd`]: `at` is the arena offset of x, y, gate and output.
pub(super) fn gated_stream_add_ref(
    arena: &mut [u8],
    [x, y, gate, out]: [usize; 4],
    shape: &[usize],
    dtype: DType,
    scale: f32,
) -> Result<(), ExecError> {
    let (streams, dim) = (shape[1], shape[2]);
    for t in 0..shape[0] {
        for s in 0..streams {
            let g = scale
                * crate::exec::delta_net::sigmoid_f32(read_elem_f32(
                    arena,
                    gate,
                    t * streams + s,
                    dtype,
                )?);
            for c in 0..dim {
                let i = (t * streams + s) * dim + c;
                let v = read_elem_f32(arena, y, t * dim + c, dtype)? * g
                    + read_elem_f32(arena, x, i, dtype)?;
                write_elem_f32(arena, out, i, dtype, v)?;
            }
        }
    }
    Ok(())
}

fn write_elem_f32(
    buf: &mut [u8],
    base: usize,
    idx: usize,
    dtype: DType,
    val: f32,
) -> Result<(), ExecError> {
    match dtype {
        DType::F32 => {
            let off = base + idx * 4;
            let dst = buf.get_mut(off..off + 4).ok_or_else(|| ExecError::Backend {
                context: "write_elem_f32(F32)".to_owned(),
                detail: format!("offset {off}..{} out of bounds", off + 4),
            })?;
            dst.copy_from_slice(&val.to_le_bytes());
            Ok(())
        }
        DType::Bf16 => {
            let off = base + idx * 2;
            let dst = buf.get_mut(off..off + 2).ok_or_else(|| ExecError::Backend {
                context: "write_elem_f32(Bf16)".to_owned(),
                detail: format!("offset {off}..{} out of bounds", off + 2),
            })?;
            dst.copy_from_slice(&f32_to_bf16_bits(val).to_le_bytes());
            Ok(())
        }
        other => Err(ExecError::Backend {
            context: "write_elem_f32".to_owned(),
            detail: format!("unsupported CPU ref dtype {other}"),
        }),
    }
}

fn weight_dtype(w: &WeightRef) -> Result<DType, ExecError> {
    match w.encoding {
        crate::exec::graph::WeightEncoding::F32 => Ok(DType::F32),
        crate::exec::graph::WeightEncoding::Bf16 => Ok(DType::Bf16),
        other => Err(ExecError::Backend {
            context: format!("weight '{}'", w.key),
            detail: format!("unsupported CPU ref weight encoding {other}"),
        }),
    }
}

fn resolve_weight_slice<'a>(
    pinned_weights: &'a BTreeMap<(String, String), Vec<u8>>,
    staged_slots: &'a BTreeMap<SlotId, StagedSlotBuffer>,
    weight: &WeightRef,
    weight_slot: Option<SlotRef>,
) -> Result<&'a [u8], ExecError> {
    let key = (weight.slot.clone(), weight.key.clone());
    if let Some(slot_ref) = weight_slot {
        let staged = staged_slots
            .get(&slot_ref.slot)
            .ok_or_else(|| ExecError::Backend {
                context: format!("staged weight '{}'", weight.key),
                detail: format!("bound weight_slot {slot_ref} was never staged"),
            })?;
        if staged.generation != slot_ref.generation {
            return Err(ExecError::Backend {
                context: format!("staged weight '{}'", weight.key),
                detail: format!(
                    "slot {} generation mismatch: live={}, requested={}",
                    slot_ref.slot, staged.generation, slot_ref.generation
                ),
            });
        }
        if let Some(&(off, len)) = staged.offsets.get(&key) {
            return Ok(&staged.storage[off..off + len]);
        }
        // Only companion non-staged weights (e.g. a pinned bias alongside a staged weight) live in
        // `pinned_weights`; explicitly staged weights are never double-registered as pinned.
    }
    pinned_weights
        .get(&key)
        .map(Vec::as_slice)
        .ok_or_else(|| ExecError::MissingWeight {
            slot: weight.slot.clone(),
            key: weight.key.clone(),
        })
}

/// Both CPU implementations expose execute_node directly. Validate the
/// supplied views as well as the operation, before any slice is indexed.
pub(super) fn cpu_elementwise_len(
    node: &OpNode,
    op: ElementwiseOp,
    inputs: &[&TensorDesc],
    input_slices: &[(ValId, ArenaSlice)],
    outputs: &[&TensorDesc],
    output_slices: &[(ValId, ArenaSlice)],
    arena_bytes: usize,
) -> Result<usize, ExecError> {
    super::check::check_elementwise(
        node.id, op, inputs.iter().copied().map(Some), outputs.iter().copied().map(Some),
    )?;
    let invalid = |detail: &str| ExecError::Backend {
        context: node.name.clone(),
        detail: detail.to_owned(),
    };
    for (ids, descs, slices) in [
        (&node.inputs, inputs, input_slices),
        (&node.outputs, outputs, output_slices),
    ] {
        if ids.len() != descs.len() || slices.len() != descs.len() {
            return Err(invalid("wrong elementwise slice count"));
        }
        for ((&expected, desc), &(id, slice)) in ids.iter().zip(descs).zip(slices) {
            let len = desc
                .byte_len()
                .map_err(|_| invalid("invalid elementwise byte length"))?;
            if id != expected
                || slice.len != len
                || slice
                    .offset
                    .checked_add(len)
                    .is_none_or(|end| end > arena_bytes as u64)
            {
                return Err(invalid("invalid elementwise slice"));
            }
        }
    }
    outputs[0]
        .numel()
        .map_err(|_| invalid("invalid elementwise count"))
}

impl ExecBackend for CpuRefBackend {
    fn target(&self) -> ExecTarget {
        ExecTarget::CpuRef
    }

    fn prepare(&mut self, graph: &OpGraph, plan: &CompiledPlan) -> Result<(), ExecError> {
        self.prepare_count = self.prepare_count.saturating_add(1);
        if let Some(limit) = self.fault_injector.oom_limit_bytes {
            if plan.peak_total_vram_bytes > limit {
                let location = format!("prepare({:?})", plan.residency_mode);
                return Err(ExecError::past_limit(location, plan.peak_total_vram_bytes, limit));
            }
        }

        // Provision static arena once during Preparing -> Ready.
        let arena_len =
            usize::try_from(plan.arena.total_arena_bytes).map_err(|_| ExecError::Backend {
                context: "prepare arena".to_owned(),
                detail: "arena size exceeds usize".to_owned(),
            })?;
        self.arena = vec![0u8; arena_len];
        self.total_device_allocations = self.total_device_allocations.saturating_add(1);

        // Provision pinned non-block weights + resident blocks, failing loudly before Ready
        // if any required weight is absent (`#5259` MF3 / MF9).
        self.pinned_weights.clear();
        for w in &graph.pinned_weights {
            let key = (w.slot.clone(), w.key.clone());
            let bytes = self
                .host_weights
                .get(&key)
                .ok_or_else(|| ExecError::MissingWeight {
                    slot: w.slot.clone(),
                    key: w.key.clone(),
                })?;
            self.pinned_weights.insert(key, bytes.clone());
            self.total_device_allocations = self.total_device_allocations.saturating_add(1);
        }
        for block in plan.resident_blocks(graph) {
            for w in &block.weights {
                let key = (w.slot.clone(), w.key.clone());
                let bytes = self
                    .host_weights
                    .get(&key)
                    .ok_or_else(|| ExecError::MissingWeight {
                        slot: w.slot.clone(),
                        key: w.key.clone(),
                    })?;
                self.pinned_weights.insert(key, bytes.clone());
                self.total_device_allocations = self.total_device_allocations.saturating_add(1);
            }
        }

        // Pre-allocate every staging/ring slot buffer to its maximum planned H2D payload so
        // weight_h2d performs zero allocations during Ready -> Running, verifying every scheduled
        // weight exists before Ready!
        self.staged_slots.clear();
        let mut slot_max_bytes: BTreeMap<SlotId, usize> = BTreeMap::new();
        for op in &plan.schedule {
            if let ScheduleOp::WeightH2D { slot, weights, .. } = op {
                let mut payload_len: usize = 0;
                for w in weights {
                    let actual_len = self
                        .host_weights
                        .get(&(w.slot.clone(), w.key.clone()))
                        .ok_or_else(|| ExecError::MissingWeight {
                            slot: w.slot.clone(),
                            key: w.key.clone(),
                        })?
                        .len();
                    payload_len = payload_len.saturating_add(actual_len);
                }
                let entry = slot_max_bytes.entry(slot.slot).or_insert(0);
                if payload_len > *entry {
                    *entry = payload_len;
                }
            }
        }
        for (slot_id, cap) in slot_max_bytes {
            self.staged_slots.insert(
                slot_id,
                StagedSlotBuffer {
                    generation: 0,
                    capacity_bytes: cap,
                    storage: vec![0u8; cap],
                    offsets: BTreeMap::new(),
                },
            );
            self.total_device_allocations = self.total_device_allocations.saturating_add(1);
        }

        self.ready_events.clear();
        self.free_events.clear();

        // Snapshot allocation baseline at the Ready boundary.
        self.allocations_at_ready = self.total_device_allocations;
        Ok(())
    }

    fn allocations_since_ready(&self) -> u64 {
        self.total_device_allocations
            .saturating_sub(self.allocations_at_ready)
    }

    fn write_input(&mut self, slice: &ArenaSlice, bytes: &[u8]) -> Result<(), ExecError> {
        let off = slice.offset as usize;
        let len = slice.len as usize;
        if bytes.len() != len {
            return Err(ExecError::ByteLengthMismatch {
                context: "write_input".to_owned(),
                expected: len,
                actual: bytes.len(),
            });
        }
        let dst = self.arena.get_mut(off..off + len).ok_or_else(|| ExecError::Backend {
            context: "write_input".to_owned(),
            detail: "slice out of arena bounds".to_owned(),
        })?;
        dst.copy_from_slice(bytes);
        Ok(())
    }

    fn read_output(&self, slice: &ArenaSlice) -> Result<Vec<u8>, ExecError> {
        let off = slice.offset as usize;
        let len = slice.len as usize;
        let src = self.arena.get(off..off + len).ok_or_else(|| ExecError::Backend {
            context: "read_output".to_owned(),
            detail: "slice out of arena bounds".to_owned(),
        })?;
        Ok(src.to_vec())
    }

    fn weight_h2d(
        &mut self,
        slot: SlotRef,
        weights: &[WeightRef],
        inputs: &[(ValId, u64)],
        _bytes: u64,
    ) -> Result<(), ExecError> {
        if let Some(&(val, _)) = inputs.first() {
            return Err(ExecError::MissingInput(val));
        }
        let staged = self.staged_slots.get_mut(&slot.slot).ok_or_else(|| ExecError::Backend {
            context: format!("weight_h2d({slot})"),
            detail: "staging slot was not pre-allocated in prepare()".to_owned(),
        })?;

        staged.offsets.clear();
        let mut cursor = 0usize;
        for w in weights {
            let key = (w.slot.clone(), w.key.clone());
            let host = self.host_weights.get(&key).ok_or_else(|| ExecError::MissingWeight {
                slot: w.slot.clone(),
                key: w.key.clone(),
            })?;
            let end = cursor + host.len();
            if end > staged.capacity_bytes {
                // Unexpected growth past pre-allocated capacity counts as an unplanned allocation.
                self.total_device_allocations = self.total_device_allocations.saturating_add(1);
                staged.storage.resize(end, 0);
                staged.capacity_bytes = end;
            }
            staged.storage[cursor..end].copy_from_slice(host);
            staged.offsets.insert(key, (cursor, host.len()));
            cursor = end;
        }
        staged.generation = slot.generation;
        Ok(())
    }

    fn signal_copy_ready(&mut self, event: EventId, _slot: SlotRef) -> Result<(), ExecError> {
        self.ready_events.insert(event);
        Ok(())
    }

    fn wait_copy_ready(&mut self, event: EventId, _slot: SlotRef) -> Result<(), ExecError> {
        if !self.ready_events.contains(&event) {
            return Err(ExecError::Backend {
                context: format!("wait_copy_ready({event})"),
                detail: "event was never signaled on copy stream".to_owned(),
            });
        }
        Ok(())
    }

    fn execute_node(
        &mut self,
        node: &OpNode,
        _kernel_id: &str,
        input_descs: &[&TensorDesc],
        input_slices: &[(ValId, ArenaSlice)],
        output_descs: &[&TensorDesc],
        output_slices: &[(ValId, ArenaSlice)],
        _workspace_slice: Option<&ArenaSlice>,
        weight_slot: Option<SlotRef>,
    ) -> Result<(), ExecError> {
        if self.fault_injector.inject_oom_once_at_node == Some(node.id) {
            let full = crate::Error::OutOfMemory(crate::OutOfMemory::gpu("injected"));
            return Err(map_strassen_err(&format!("execute_node({})", node.id), self.arena.len() as u64, full));
        }
        if self.fault_injector.inject_unplanned_alloc_at_node == Some(node.id) {
            self.total_device_allocations = self.total_device_allocations.saturating_add(1);
        }

        match &node.op {
            OpKind::BlockEnter(_) | OpKind::BlockExit(_) | OpKind::WeightH2D { .. } => Ok(()),
            OpKind::RmsNorm {
                eps,
                weight,
                zero_centered,
                streams,
            } => {
                let in_desc = input_descs[0];
                let out_desc = output_descs[0];
                let in_off = input_slices[0].1.offset as usize;
                let out_off = output_slices[0].1.offset as usize;
                let dim = *in_desc.shape.last().ok_or_else(|| ExecError::Backend {
                    context: node.name.clone(),
                    detail: "rms_norm input cannot be rank-0".to_owned(),
                })?;
                let numel = in_desc.numel().map_err(|e| ExecError::Backend {
                    context: node.name.clone(),
                    detail: e.to_string(),
                })?;
                let rows = numel / dim;
                let weight_pair = match weight {
                    Some(w) => Some((
                        resolve_weight_slice(&self.pinned_weights, &self.staged_slots, w, weight_slot)?,
                        weight_dtype(w)?,
                    )),
                    None => None,
                };
                let eps_f32 = eps.to_f32();
                for r in 0..rows {
                    let row_base = r * dim;
                    let mut sum_sq = 0.0_f32;
                    for c in 0..dim {
                        let v = read_elem_f32(&self.arena, in_off, row_base + c, in_desc.dtype)?;
                        sum_sq += v * v;
                    }
                    let inv_rms = 1.0_f32 / (sum_sq / (dim as f32) + eps_f32).sqrt();
                    for c in 0..dim {
                        let v = read_elem_f32(&self.arena, in_off, row_base + c, in_desc.dtype)?;
                        let scale = match weight_pair {
                            Some((wb, wdt)) => {
                                let raw = read_elem_f32(wb, 0, (r % streams) * dim + c, wdt)?;
                                if *zero_centered { 1.0_f32 + raw } else { raw }
                            }
                            None => 1.0_f32,
                        };
                        write_elem_f32(
                            &mut self.arena,
                            out_off,
                            row_base + c,
                            out_desc.dtype,
                            v * inv_rms * scale,
                        )?;
                    }
                }
                Ok(())
            }
            OpKind::LayerNorm {
                eps,
                affine,
                weight,
                bias,
            } => {
                let in_desc = input_descs[0];
                let out_desc = output_descs[0];
                let in_off = input_slices[0].1.offset as usize;
                let out_off = output_slices[0].1.offset as usize;
                let dim = *in_desc.shape.last().ok_or_else(|| ExecError::Backend {
                    context: node.name.clone(),
                    detail: "layer_norm input cannot be rank-0".to_owned(),
                })?;
                let numel = in_desc.numel().map_err(|e| ExecError::Backend {
                    context: node.name.clone(),
                    detail: e.to_string(),
                })?;
                let rows = numel / dim;
                let weight_pair = match (*affine, weight) {
                    (true, Some(w)) => Some((
                        resolve_weight_slice(
                            &self.pinned_weights,
                            &self.staged_slots,
                            w,
                            weight_slot,
                        )?,
                        weight_dtype(w)?,
                    )),
                    _ => None,
                };
                let bias_pair = match (*affine, bias) {
                    (true, Some(b)) => Some((
                        resolve_weight_slice(
                            &self.pinned_weights,
                            &self.staged_slots,
                            b,
                            weight_slot,
                        )?,
                        weight_dtype(b)?,
                    )),
                    _ => None,
                };
                let eps_f32 = eps.to_f32();
                for r in 0..rows {
                    let row_base = r * dim;
                    let mut sum = 0.0_f32;
                    for c in 0..dim {
                        sum += read_elem_f32(&self.arena, in_off, row_base + c, in_desc.dtype)?;
                    }
                    let mean = sum / (dim as f32);
                    let mut var = 0.0_f32;
                    for c in 0..dim {
                        let d =
                            read_elem_f32(&self.arena, in_off, row_base + c, in_desc.dtype)? - mean;
                        var += d * d;
                    }
                    let inv_std = 1.0_f32 / (var / (dim as f32) + eps_f32).sqrt();
                    for c in 0..dim {
                        let v =
                            read_elem_f32(&self.arena, in_off, row_base + c, in_desc.dtype)? - mean;
                        let mut y = v * inv_std;
                        if let Some((wb, wdt)) = weight_pair {
                            y *= read_elem_f32(wb, 0, c, wdt)?;
                        }
                        if let Some((bb, bdt)) = bias_pair {
                            y += read_elem_f32(bb, 0, c, bdt)?;
                        }
                        write_elem_f32(&mut self.arena, out_off, row_base + c, out_desc.dtype, y)?;
                    }
                }
                Ok(())
            }
            OpKind::Linear {
                in_features,
                out_features,
                weight,
                bias,
            } => {
                let in_desc = input_descs[0];
                let out_desc = output_descs[0];
                let in_off = input_slices[0].1.offset as usize;
                let out_off = output_slices[0].1.offset as usize;
                let numel = in_desc.numel().map_err(|e| ExecError::Backend {
                    context: node.name.clone(),
                    detail: e.to_string(),
                })?;
                let rows = numel / *in_features;
                let w_bytes = resolve_weight_slice(
                    &self.pinned_weights,
                    &self.staged_slots,
                    weight,
                    weight_slot,
                )?;
                let w_dt = weight_dtype(weight)?;
                let bias_pair = match bias {
                    Some(b) => Some((
                        resolve_weight_slice(&self.pinned_weights, &self.staged_slots, b, weight_slot)?,
                        weight_dtype(b)?,
                    )),
                    None => None,
                };
                for m in 0..rows {
                    let x_row = m * *in_features;
                    let y_row = m * *out_features;
                    for n in 0..*out_features {
                        let mut acc = match bias_pair {
                            Some((bb, bdt)) => read_elem_f32(bb, 0, n, bdt)?,
                            None => 0.0_f32,
                        };
                        let w_row = n * *in_features;
                        for k in 0..*in_features {
                            let xv = read_elem_f32(&self.arena, in_off, x_row + k, in_desc.dtype)?;
                            let wv = read_elem_f32(w_bytes, 0, w_row + k, w_dt)?;
                            acc += xv * wv;
                        }
                        write_elem_f32(&mut self.arena, out_off, y_row + n, out_desc.dtype, acc)?;
                    }
                }
                Ok(())
            }
            OpKind::SiluMul => {
                let out_desc = output_descs[0];
                let out_off = output_slices[0].1.offset as usize;
                let out_numel = out_desc.numel().map_err(|e| ExecError::Backend {
                    context: node.name.clone(),
                    detail: e.to_string(),
                })?;
                let gate_desc = input_descs[0];
                let gate_off = input_slices[0].1.offset as usize;
                let up_desc = input_descs[1];
                let up_off = input_slices[1].1.offset as usize;
                for i in 0..out_numel {
                    let g = read_elem_f32(&self.arena, gate_off, i, gate_desc.dtype)?;
                    let u = read_elem_f32(&self.arena, up_off, i, up_desc.dtype)?;
                    let silu_g = g / (1.0_f32 + (-g).exp());
                    write_elem_f32(&mut self.arena, out_off, i, out_desc.dtype, silu_g * u)?;
                }
                Ok(())
            }
            OpKind::SwiGluPacked { gate_first } => {
                let in_desc = input_descs[0];
                let in_off = input_slices[0].1.offset as usize;
                let out_desc = output_descs[0];
                let out_off = output_slices[0].1.offset as usize;
                let dim = *out_desc.shape.last().unwrap_or(&1);
                let out_numel = out_desc.numel().map_err(|e| ExecError::Backend {
                    context: node.name.clone(),
                    detail: e.to_string(),
                })?;
                let rows = out_numel / dim.max(1);
                for r in 0..rows {
                    let in_row = r * 2 * dim;
                    let out_row = r * dim;
                    for c in 0..dim {
                        let a = read_elem_f32(&self.arena, in_off, in_row + c, in_desc.dtype)?;
                        let b = read_elem_f32(&self.arena, in_off, in_row + dim + c, in_desc.dtype)?;
                        let (g, u) = if *gate_first { (a, b) } else { (b, a) };
                        let silu_g = g / (1.0_f32 + (-g).exp());
                        write_elem_f32(&mut self.arena, out_off, out_row + c, out_desc.dtype, silu_g * u)?;
                    }
                }
                Ok(())
            }
            OpKind::SwiGluLinear {
                in_features,
                out_features,
                gate_first,
                weight,
                bias,
            } => {
                let in_desc = input_descs[0];
                let out_desc = output_descs[0];
                let in_off = input_slices[0].1.offset as usize;
                let out_off = output_slices[0].1.offset as usize;
                let rows = in_desc
                    .numel()
                    .map_err(|e| ExecError::Backend {
                        context: node.name.clone(),
                        detail: e.to_string(),
                    })?
                    / (2 * *in_features).max(1);
                let w_bytes = resolve_weight_slice(
                    &self.pinned_weights,
                    &self.staged_slots,
                    weight,
                    weight_slot,
                )?;
                let w_dt = weight_dtype(weight)?;
                let b_info = match bias {
                    Some(b) => Some((
                        resolve_weight_slice(&self.pinned_weights, &self.staged_slots, b, weight_slot)?,
                        weight_dtype(b)?,
                    )),
                    None => None,
                };
                let mut act_row = vec![0.0f32; *in_features];
                for r in 0..rows {
                    let in_row = r * 2 * *in_features;
                    for k in 0..*in_features {
                        let a = read_elem_f32(&self.arena, in_off, in_row + k, in_desc.dtype)?;
                        let b = read_elem_f32(
                            &self.arena,
                            in_off,
                            in_row + *in_features + k,
                            in_desc.dtype,
                        )?;
                        let (g, u) = if *gate_first { (a, b) } else { (b, a) };
                        act_row[k] = (g / (1.0_f32 + (-g).exp())) * u;
                    }
                    let y_row = r * *out_features;
                    for n in 0..*out_features {
                        let mut acc = match b_info {
                            Some((b_bytes, b_dt)) => read_elem_f32(b_bytes, 0, n, b_dt)?,
                            None => 0.0,
                        };
                        let w_row = n * *in_features;
                        for (k, &xv) in act_row.iter().enumerate() {
                            let wv = read_elem_f32(w_bytes, 0, w_row + k, w_dt)?;
                            acc += xv * wv;
                        }
                        write_elem_f32(&mut self.arena, out_off, y_row + n, out_desc.dtype, acc)?;
                    }
                }
                Ok(())
            }
            OpKind::Elementwise(ew) => {
                let numel = cpu_elementwise_len(
                    node, *ew, input_descs, input_slices, output_descs, output_slices,
                    self.arena.len(),
                )?;
                let in0_desc = input_descs[0];
                let in0_off = input_slices[0].1.offset as usize;
                let out_desc = output_descs[0];
                let out_off = output_slices[0].1.offset as usize;
                for i in 0..numel {
                    let a = read_elem_f32(&self.arena, in0_off, i, in0_desc.dtype)?;
                    let v = match ew {
                        ElementwiseOp::Add => {
                            let b = read_elem_f32(
                                &self.arena,
                                input_slices[1].1.offset as usize,
                                i,
                                input_descs[1].dtype,
                            )?;
                            a + b
                        }
                        ElementwiseOp::Sub => {
                            let b = read_elem_f32(
                                &self.arena,
                                input_slices[1].1.offset as usize,
                                i,
                                input_descs[1].dtype,
                            )?;
                            a - b
                        }
                        ElementwiseOp::Mul => {
                            let b = read_elem_f32(
                                &self.arena,
                                input_slices[1].1.offset as usize,
                                i,
                                input_descs[1].dtype,
                            )?;
                            a * b
                        }
                        ElementwiseOp::Silu => a / (1.0_f32 + (-a).exp()),
                        ElementwiseOp::Gelu => {
                            let c = (2.0_f32 / std::f32::consts::PI).sqrt();
                            0.5_f32 * a * (1.0_f32 + (c * (a + 0.044_715_f32 * a * a * a)).tanh())
                        }
                        ElementwiseOp::Scale(s) => a * s.to_f32(),
                        ElementwiseOp::Relu => a.max(0.0_f32),
                        ElementwiseOp::LeakyRelu(s) => {
                            if a >= 0.0_f32 { a } else { a * s.to_f32() }
                        }
                        ElementwiseOp::Sigmoid => 1.0_f32 / (1.0_f32 + (-a).exp()),
                        ElementwiseOp::TwoSigmoid => 2.0_f32 / (1.0_f32 + (-a).exp()),
                        ElementwiseOp::GeluErf => gelu_erf(a),
                        ElementwiseOp::Clamp { min, max } => {
                            let lo = min.to_f32();
                            let hi = max.to_f32();
                            if a < lo {
                                lo
                            } else if a > hi {
                                hi
                            } else {
                                a
                            }
                        }
                        ElementwiseOp::ScaleBy => {
                            let s = read_elem_f32(
                                &self.arena,
                                input_slices[1].1.offset as usize,
                                0,
                                input_descs[1].dtype,
                            )?;
                            a * s
                        }
                        ElementwiseOp::Softplus => {
                            crate::exec::delta_net::stable_softplus_f32(a)
                        }
                    };
                    write_elem_f32(&mut self.arena, out_off, i, out_desc.dtype, v)?;
                }
                Ok(())
            }
            OpKind::QuickGelu => {
                let in_desc = input_descs[0];
                let out_desc = output_descs[0];
                let in_off = input_slices[0].1.offset as usize;
                let out_off = output_slices[0].1.offset as usize;
                let numel = out_desc.numel().map_err(|e| ExecError::Backend {
                    context: node.name.clone(),
                    detail: e.to_string(),
                })?;
                for i in 0..numel {
                    let a = read_elem_f32(&self.arena, in_off, i, in_desc.dtype)?;
                    let gate = if in_desc.dtype == DType::Bf16 {
                        bf16_bits_to_f32(f32_to_bf16_bits(a * 1.702_f32))
                    } else {
                        a * 1.702_f32
                    };
                    let sig = 1.0_f32 / (1.0_f32 + (-gate).exp());
                    write_elem_f32(&mut self.arena, out_off, i, out_desc.dtype, a * sig)?;
                }
                Ok(())
            }
            OpKind::ScaleBy => {
                let x_desc = input_descs[0];
                let s_desc = input_descs[1];
                let out_desc = output_descs[0];
                let x_off = input_slices[0].1.offset as usize;
                let s_off = input_slices[1].1.offset as usize;
                let out_off = output_slices[0].1.offset as usize;
                let s = read_elem_f32(&self.arena, s_off, 0, s_desc.dtype)?;
                let numel = out_desc.numel().map_err(|e| ExecError::Backend {
                    context: node.name.clone(),
                    detail: e.to_string(),
                })?;
                for i in 0..numel {
                    let a = read_elem_f32(&self.arena, x_off, i, x_desc.dtype)?;
                    write_elem_f32(&mut self.arena, out_off, i, out_desc.dtype, a * s)?;
                }
                Ok(())
            }
            OpKind::Expand { target_shape } => {
                let in_desc = input_descs[0];
                let in_off = input_slices[0].1.offset as usize;
                let out_off = output_slices[0].1.offset as usize;
                let eb = in_desc.dtype.byte_size();
                let out_rank = target_shape.len();
                let in_rank = in_desc.shape.len();
                let pad = out_rank.saturating_sub(in_rank);
                let mut in_strides = vec![1usize; in_rank];
                for d in (0..in_rank.saturating_sub(1)).rev() {
                    in_strides[d] = in_strides[d + 1] * in_desc.shape[d + 1];
                }
                let out_numel: usize = target_shape.iter().product();
                for lin in 0..out_numel {
                    let mut rem = lin;
                    let mut src_idx = 0usize;
                    for d in (0..out_rank).rev() {
                        let dim = target_shape[d];
                        let coord = rem % dim;
                        rem /= dim;
                        if d >= pad {
                            let id = d - pad;
                            let in_dim = in_desc.shape[id];
                            let sc = if in_dim == 1 { 0 } else { coord };
                            src_idx += sc * in_strides[id];
                        }
                    }
                    let s_byte = in_off + src_idx * eb;
                    let d_byte = out_off + lin * eb;
                    self.arena.copy_within(s_byte..s_byte + eb, d_byte);
                }
                Ok(())
            }
            OpKind::ShardSequence { axis, global_len } => {
                let in_desc = input_descs[0];
                let out_desc = output_descs[0];
                let eb = in_desc.dtype.byte_size();
                let in_off = input_slices[0].1.offset as usize;
                let out_off = output_slices[0].1.offset as usize;
                let out_bytes = output_slices[0].1.len as usize;
                self.arena[out_off..out_off + out_bytes].fill(0);
                let outer: usize = in_desc.shape[..*axis].iter().product();
                let inner: usize = in_desc.shape[*axis + 1..].iter().product();
                let in_axis = in_desc.shape[*axis];
                let out_axis = out_desc.shape[*axis];
                let copy_len = (*global_len).min(in_axis).min(out_axis);
                let row_bytes = copy_len * inner * eb;
                for o in 0..outer {
                    let s = in_off + o * in_axis * inner * eb;
                    let d = out_off + o * out_axis * inner * eb;
                    self.arena.copy_within(s..s + row_bytes, d);
                }
                Ok(())
            }
            OpKind::GatherSequence { axis, global_len } => {
                let in_desc = input_descs[0];
                let out_desc = output_descs[0];
                let eb = in_desc.dtype.byte_size();
                let in_off = input_slices[0].1.offset as usize;
                let out_off = output_slices[0].1.offset as usize;
                let outer: usize = in_desc.shape[..*axis].iter().product();
                let inner: usize = in_desc.shape[*axis + 1..].iter().product();
                let in_axis = in_desc.shape[*axis];
                let out_axis = out_desc.shape[*axis];
                let copy_len = (*global_len).min(in_axis).min(out_axis);
                let row_bytes = copy_len * inner * eb;
                for o in 0..outer {
                    let s = in_off + o * in_axis * inner * eb;
                    let d = out_off + o * out_axis * inner * eb;
                    self.arena.copy_within(s..s + row_bytes, d);
                }
                Ok(())
            }
            OpKind::Moe {
                experts,
                top_k,
                in_features,
                hidden,
                act,
                router,
                router_weight,
                router_bias,
                pick_bias,
                expert_weights,
                packed_experts,
                shared_weights,
                ..
            } => {
                use crate::exec::cuda_backend::{dequantize_ggml_row_f32_pub, ggml_cpu_row_bytes_pub};
                use crate::exec::graph::{FfnAct, MoeExpertWeights};
                let in_desc = input_descs[0];
                let out_desc = output_descs[0];
                let in_off = input_slices[0].1.offset as usize;
                let out_off = output_slices[0].1.offset as usize;
                let numel = in_desc.numel().map_err(|e| ExecError::Backend {
                    context: node.name.clone(),
                    detail: e.to_string(),
                })?;
                let tokens = numel / (*in_features).max(1);
                let rw_bytes = resolve_weight_slice(
                    &self.pinned_weights,
                    &self.staged_slots,
                    router_weight,
                    weight_slot,
                )?;
                let rw_dt = weight_dtype(router_weight)?;
                let rb_pair = match router_bias {
                    Some(b) => Some((
                        resolve_weight_slice(
                            &self.pinned_weights,
                            &self.staged_slots,
                            b,
                            weight_slot,
                        )?,
                        weight_dtype(b)?,
                    )),
                    None => None,
                };
                let pick_bias = match pick_bias {
                    Some(b) => {
                        let bytes = resolve_weight_slice(&self.pinned_weights, &self.staged_slots, b, weight_slot)?;
                        let dtype = weight_dtype(b)?;
                        Some((0..*experts).map(|e| read_elem_f32(bytes, 0, e, dtype)).collect::<Result<Vec<_>, _>>()?)
                    }
                    None => None,
                };
                let dot_row = |w_ref: &crate::exec::graph::WeightRef,
                               w_bytes: &[u8],
                               row_idx: usize,
                               cols: usize,
                               x_vec: &[f32]|
                 -> Result<f32, ExecError> {
                    if w_ref.encoding.is_ggml() {
                        let rb = ggml_cpu_row_bytes_pub(w_ref.encoding, cols)?;
                        let start = row_idx * rb;
                        let mut row_f32 = vec![0.0_f32; cols];
                        dequantize_ggml_row_f32_pub(
                            w_ref.encoding,
                            &w_bytes[start..start + rb],
                            cols,
                            &mut row_f32,
                        )?;
                        let mut acc = 0.0_f32;
                        for (k, &xv) in x_vec.iter().enumerate() {
                            acc += xv * row_f32[k];
                        }
                        Ok(acc)
                    } else {
                        let w_dt = weight_dtype(w_ref)?;
                        let w_row = row_idx * cols;
                        let mut acc = 0.0_f32;
                        for (k, &xv) in x_vec.iter().enumerate() {
                            acc += xv * read_elem_f32(w_bytes, 0, w_row + k, w_dt)?;
                        }
                        Ok(acc)
                    }
                };
                let run_ffn = |ew: &MoeExpertWeights,
                               expert_offset: usize,
                               x_tok: &[f32]|
                 -> Result<Vec<f32>, ExecError> {
                    let up_b = resolve_weight_slice(
                        &self.pinned_weights,
                        &self.staged_slots,
                        &ew.up_proj,
                        weight_slot,
                    )?;
                    let dn_b = resolve_weight_slice(
                        &self.pinned_weights,
                        &self.staged_slots,
                        &ew.down_proj,
                        weight_slot,
                    )?;
                    let gate_b = match &ew.gate_proj {
                        Some(gw) => Some((
                            gw,
                            resolve_weight_slice(
                                &self.pinned_weights,
                                &self.staged_slots,
                                gw,
                                weight_slot,
                            )?,
                        )),
                        None => None,
                    };
                    let mut mid = vec![0.0_f32; *hidden];
                    let up_row_base = expert_offset * (*hidden);
                    for h in 0..*hidden {
                        let up_v = dot_row(&ew.up_proj, up_b, up_row_base + h, *in_features, x_tok)?;
                        mid[h] = match act {
                            FfnAct::SwiGlu => {
                                let (gw, gb) = gate_b.ok_or_else(|| ExecError::Backend {
                                    context: node.name.clone(),
                                    detail: "SwiGlu expert missing gate_proj".to_owned(),
                                })?;
                                let gv = dot_row(gw, gb, up_row_base + h, *in_features, x_tok)?;
                                (gv / (1.0_f32 + (-gv).exp())) * up_v
                            }
                            FfnAct::GeGlu => {
                                let (gw, gb) = gate_b.ok_or_else(|| ExecError::Backend {
                                    context: node.name.clone(),
                                    detail: "GeGlu expert missing gate_proj".to_owned(),
                                })?;
                                let gv = dot_row(gw, gb, up_row_base + h, *in_features, x_tok)?;
                                gelu_erf(gv) * up_v
                            }
                            FfnAct::Silu => up_v / (1.0_f32 + (-up_v).exp()),
                            FfnAct::Gelu => {
                                let k = (2.0_f32 / std::f32::consts::PI).sqrt();
                                0.5_f32
                                    * up_v
                                    * (1.0_f32
                                        + (k * (up_v + 0.044715_f32 * up_v * up_v * up_v)).tanh())
                            }
                            FfnAct::GeluErf => gelu_erf(up_v),
                            FfnAct::Relu2 => {
                                let r = up_v.max(0.0_f32);
                                r * r
                            }
                        };
                    }
                    let mut out_tok = vec![0.0_f32; *in_features];
                    let dn_row_base = expert_offset * (*in_features);
                    for (o, dst) in out_tok.iter_mut().enumerate() {
                        *dst = dot_row(&ew.down_proj, dn_b, dn_row_base + o, *hidden, &mid)?;
                    }
                    Ok(out_tok)
                };

                let mut x_tok = vec![0.0_f32; *in_features];
                let mut logits = vec![0.0_f32; *experts];
                let mut out_all = vec![0.0_f32; tokens * *in_features];
                for t in 0..tokens {
                    let base = t * *in_features;
                    for (k, dst) in x_tok.iter_mut().enumerate() {
                        *dst = read_elem_f32(&self.arena, in_off, base + k, in_desc.dtype)?;
                    }
                    for e in 0..*experts {
                        let mut acc = match rb_pair {
                            Some((bb, bdt)) => read_elem_f32(bb, 0, e, bdt)?,
                            None => 0.0_f32,
                        };
                        let w_row = e * *in_features;
                        for (k, &xv) in x_tok.iter().enumerate() {
                            acc += xv * read_elem_f32(rw_bytes, 0, w_row + k, rw_dt)?;
                        }
                        logits[e] = acc;
                    }
                    let chosen = router.picks(&logits, pick_bias.as_deref(), *top_k);
                    let acc_slice = &mut out_all[base..base + *in_features];
                    for &(e, w) in &chosen {
                        let e_out = match packed_experts {
                            Some(pe) => run_ffn(pe, e, &x_tok)?,
                            None => run_ffn(&expert_weights[e], 0, &x_tok)?,
                        };
                        for (dst, &v) in acc_slice.iter_mut().zip(e_out.iter()) {
                            *dst += w * v;
                        }
                    }
                    for sw in shared_weights {
                        let s_out = run_ffn(sw, 0, &x_tok)?;
                        for (dst, &v) in acc_slice.iter_mut().zip(s_out.iter()) {
                            *dst += v;
                        }
                    }
                }
                for (i, &val) in out_all.iter().enumerate() {
                    write_elem_f32(&mut self.arena, out_off, i, out_desc.dtype, val)?;
                }
                Ok(())
            }
            OpKind::GatedStreamSum { scale } => {
                let desc = input_descs[0];
                let at = [&input_slices[0], &input_slices[1], &output_slices[0]]
                    .map(|s| s.1.offset as usize);
                gated_stream_sum_ref(&mut self.arena, at, &desc.shape, desc.dtype, scale.to_f32())
            }
            OpKind::GatedStreamAdd { scale } => {
                let desc = input_descs[0];
                let at = [
                    &input_slices[0],
                    &input_slices[1],
                    &input_slices[2],
                    &output_slices[0],
                ]
                .map(|s| s.1.offset as usize);
                gated_stream_add_ref(&mut self.arena, at, &desc.shape, desc.dtype, scale.to_f32())
            }
            OpKind::PleGateValue => {
                let k_desc = input_descs[0];
                let out_desc = output_descs[0];
                let [nt, hc, d] = [k_desc.shape[0], k_desc.shape[1], k_desc.shape[2]];
                let k_off = input_slices[0].1.offset as usize;
                let q_off = input_slices[1].1.offset as usize;
                let v_off = input_slices[2].1.offset as usize;
                let out_off = output_slices[0].1.offset as usize;
                let inv_sd = 1.0_f32 / (d as f32).sqrt();
                for t in 0..nt {
                    for h in 0..hc {
                        let b = (t * hc + h) * d;
                        let mut dot = 0.0_f32;
                        for c in 0..d {
                            let kv = read_elem_f32(&self.arena, k_off, b + c, k_desc.dtype)?;
                            let qv = read_elem_f32(&self.arena, q_off, b + c, k_desc.dtype)?;
                            dot = kv.mul_add(qv, dot);
                        }
                        let s = dot * inv_sd;
                        let sgn = if s > 0.0 {
                            1.0_f32
                        } else if s < 0.0 {
                            -1.0_f32
                        } else {
                            0.0_f32
                        };
                        let gate = 1.0_f32 / (1.0_f32 + (-(sgn * s.abs().max(1e-6_f32).sqrt())).exp());
                        for c in 0..d {
                            let vv = read_elem_f32(&self.arena, v_off, t * d + c, k_desc.dtype)?;
                            write_elem_f32(&mut self.arena, out_off, b + c, out_desc.dtype, vv * gate)?;
                        }
                    }
                }
                Ok(())
            }
            OpKind::Cast { .. } => {
                let in_desc = input_descs[0];
                let out_desc = output_descs[0];
                let in_off = input_slices[0].1.offset as usize;
                let out_off = output_slices[0].1.offset as usize;
                let numel = out_desc.numel().map_err(|e| ExecError::Backend {
                    context: node.name.clone(),
                    detail: e.to_string(),
                })?;
                for i in 0..numel {
                    let v = read_elem_f32(&self.arena, in_off, i, in_desc.dtype)?;
                    write_elem_f32(&mut self.arena, out_off, i, out_desc.dtype, v)?;
                }
                Ok(())
            }
            OpKind::TimestepEmbedding {
                dim,
                scale,
                cos_first,
                shift,
                max_period,
                round_input,
            } => {
                let in_desc = input_descs[0];
                let out_desc = output_descs[0];
                let in_off = input_slices[0].1.offset as usize;
                let out_off = output_slices[0].1.offset as usize;
                let batch = in_desc.numel().map_err(|e| ExecError::Backend {
                    context: node.name.clone(),
                    detail: e.to_string(),
                })?;
                let half = *dim / 2;
                let denom = (half as f64 - f64::from(shift.to_f32())).max(1.0);
                let log_period = f64::from(max_period.to_f32().max(1.0)).ln();
                let sc = scale.to_f32();
                for b in 0..batch {
                    let raw = read_elem_f32(&self.arena, in_off, b, in_desc.dtype)?;
                    let t_eff = if *round_input {
                        let q = bf16_bits_to_f32(f32_to_bf16_bits(raw));
                        bf16_bits_to_f32(f32_to_bf16_bits(q * sc))
                    } else {
                        raw * sc
                    };
                    let base = b * *dim;
                    for i in 0..half {
                        let freq = (-log_period * (i as f64) / denom).exp();
                        let angle = f64::from(t_eff) * freq;
                        let s = angle.sin() as f32;
                        let c = angle.cos() as f32;
                        let (first, second) = if *cos_first { (c, s) } else { (s, c) };
                        write_elem_f32(&mut self.arena, out_off, base + i, out_desc.dtype, first)?;
                        write_elem_f32(
                            &mut self.arena,
                            out_off,
                            base + half + i,
                            out_desc.dtype,
                            second,
                        )?;
                    }
                    if *dim % 2 == 1 {
                        write_elem_f32(
                            &mut self.arena,
                            out_off,
                            base + *dim - 1,
                            out_desc.dtype,
                            0.0,
                        )?;
                    }
                }
                Ok(())
            }
            OpKind::Tap { .. } | OpKind::Reshape { .. } => {
                let in_slice = input_slices[0].1;
                let out_slice = output_slices[0].1;
                let len = in_slice.len as usize;
                if out_slice.len as usize != len {
                    return Err(ExecError::ByteLengthMismatch {
                        context: node.name.clone(),
                        expected: len,
                        actual: out_slice.len as usize,
                    });
                }
                let src_start = in_slice.offset as usize;
                let dst_start = out_slice.offset as usize;
                self.arena
                    .copy_within(src_start..src_start + len, dst_start);
                Ok(())
            }
            other => Err(ExecError::Backend {
                context: node.name.clone(),
                detail: format!("CpuRefBackend op '{}' not implemented yet", other.tag()),
            }),
        }
    }

    fn signal_copy_free(&mut self, event: EventId, _slot: SlotRef) -> Result<(), ExecError> {
        self.free_events.insert(event);
        Ok(())
    }

    fn wait_copy_free(&mut self, event: EventId, _slot: SlotRef) -> Result<(), ExecError> {
        if !self.free_events.contains(&event) {
            return Err(ExecError::Backend {
                context: format!("wait_copy_free({event})"),
                detail: "event was never signaled on compute stream".to_owned(),
            });
        }
        Ok(())
    }

    fn terminal_join(&mut self, drain_events: &[EventId]) -> Result<(), ExecError> {
        for &ev in drain_events {
            if !self.ready_events.contains(&ev) {
                return Err(ExecError::Backend {
                    context: format!("terminal_join({ev})"),
                    detail: "undrained copy-ready event".to_owned(),
                });
            }
        }
        Ok(())
    }

    fn drain_and_release_ephemeral(&mut self) {
        self.arena.clear();
        self.staged_slots.clear();
        self.ready_events.clear();
        self.free_events.clear();
        self.fault_injector.inject_oom_once_at_node = None;
        self.drain_count += 1;
    }
}

/// Exact `GELU(approximate="none")`, `0.5 x (1 + erf(x / sqrt(2)))`, evaluated in f64.
pub(crate) fn gelu_erf(x: f32) -> f32 {
    let x = f64::from(x);
    (0.5 * x * (1.0 + erf(x * std::f64::consts::FRAC_1_SQRT_2))) as f32
}

/// `erf(x)` to f64 precision: Maclaurin series up to |x| = 2.5, continued fraction beyond.
fn erf(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    if ax == 0.0 {
        return 0.0;
    }
    if ax <= 2.5 {
        let x2 = ax * ax;
        let mut term = ax;
        let mut sum = ax;
        for n in 1..=50 {
            term *= -x2 / (n as f64);
            let add = term / ((2 * n + 1) as f64);
            sum += add;
            if add.abs() < 1e-17 * sum.abs() {
                break;
            }
        }
        sign * (2.0 / std::f64::consts::PI.sqrt()) * sum
    } else {
        let mut cf = 0.0_f64;
        for k in (1..=48).rev() {
            cf = (0.5 * (k as f64)) / (ax + cf);
        }
        let erfc = (-ax * ax).exp() / std::f64::consts::PI.sqrt() / (ax + cf);
        sign * (1.0 - erfc)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exec::check::verify_schedule;
    use crate::exec::check::AliasHazard;
    use crate::exec::graph::{
        Accumulation, AccumulationMask, Approximation, AttentionMask, AttentionParams,
        Determinism, GraphBuilder, GraphError, OpTag, OperandQuant, OperandQuantMask,
        PrecisionEffects, PrecisionMismatch, PrecisionReq, Sparsity, SparsityMask, StateKind,
        TensorDesc, WeightEncoding, WeightFidelity,
    };
    use crate::exec::kernels::{
        DTypeMask, EncodingMatch, HeadDimConstraint, KernelRow, KernelSource, LayoutMask, PlanError,
        SmMask, WorkspaceRule, select_kernel_from_table, select_kernels_for_graph,
    };
    use crate::exec::planner::{
        HardwareBudget, VMM_PAGE_GRANULARITY_BYTES, VmmHandleRole, align_up_checked,
        aligned_offset_from_base, allocate_arena, compile_plan_ladder, plan_residency_ladder,
    };

    fn f32_to_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn bf16_to_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
        }
        out
    }

    fn eager_rms_norm_f32(x: &[f32], w: &[f32], rows: usize, dim: usize, eps: f32) -> Vec<f32> {
        let mut out = vec![0.0_f32; rows * dim];
        for r in 0..rows {
            let mut sum_sq = 0.0_f32;
            for c in 0..dim {
                let v = x[r * dim + c];
                sum_sq += v * v;
            }
            let inv = 1.0_f32 / (sum_sq / (dim as f32) + eps).sqrt();
            for c in 0..dim {
                out[r * dim + c] = x[r * dim + c] * inv * w[c];
            }
        }
        out
    }

    fn eager_linear_f32(
        x: &[f32],
        w: &[f32],
        bias: Option<&[f32]>,
        rows: usize,
        in_f: usize,
        out_f: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0_f32; rows * out_f];
        for m in 0..rows {
            for n in 0..out_f {
                let mut acc = bias.map_or(0.0_f32, |b| b[n]);
                for k in 0..in_f {
                    acc += x[m * in_f + k] * w[n * in_f + k];
                }
                out[m * out_f + n] = acc;
            }
        }
        out
    }

    /// 1P Criterion #1: `rms_norm -> linear -> WeightH2D` bit-equal against direct eager compute,
    /// plus minimal 3-row table missing-row refusal check.
    #[test]
    fn test_1p_rms_norm_linear_weight_h2d_bit_equal_to_eager() {
        let rows = 3usize;
        let in_f = 4usize;
        let out_f = 5usize;
        let eps = 1e-6_f32;

        let x_vals: Vec<f32> = (0..(rows * in_f))
            .map(|i| ((i as f32) - 5.5) * 0.25)
            .collect();
        let norm_w: Vec<f32> = vec![1.25, 0.75, 1.5, 0.5];
        let lin_w: Vec<f32> = (0..(out_f * in_f))
            .map(|i| ((i as f32) * 0.13) - 1.1)
            .collect();
        let lin_b: Vec<f32> = vec![0.1, -0.2, 0.3, -0.4, 0.5];
        let staged_w: Vec<f32> = vec![1.0; 8];

        // Build concrete 1P OpGraph: rms_norm -> linear -> WeightH2D.
        let mut gb = GraphBuilder::new();
        let x = gb.input("x", TensorDesc::contiguous(vec![rows, in_f], DType::F32));
        let w_norm_ref = WeightRef::new("pinned", "norm.weight", (in_f * 4) as u64, WeightEncoding::F32);
        let w_lin_ref = WeightRef::new("pinned", "proj.weight", (out_f * in_f * 4) as u64, WeightEncoding::F32);
        let b_lin_ref = WeightRef::new("pinned", "proj.bias", (out_f * 4) as u64, WeightEncoding::F32);
        let w_stage_ref = WeightRef::new("stage0", "next.weight", (staged_w.len() * 4) as u64, WeightEncoding::F32);

        let h = gb.rms_norm("norm0", x, eps, Some(w_norm_ref), PrecisionReq::strict_f32());
        let y = gb.linear(
            "proj0",
            h,
            in_f,
            out_f,
            w_lin_ref,
            Some(b_lin_ref),
            PrecisionReq::strict_f32(),
        );
        let _h2d_node = gb.weight_h2d("stage_next", w_stage_ref, SlotId(0));
        gb.mark_output(y);
        let graph = gb.finish().expect("valid 1P graph");

        // Verify minimal 3-row table works for these 3 ops and refuses any missing op.
        const MINIMAL_1P_TABLE: &[KernelRow] = &[
            KernelRow {
                kernel_id: "cpu_1p_rms_norm",
                source: KernelSource::CpuReference,
                activation: DTypeMask::FLOAT,
                layouts: LayoutMask::DENSE,
                op_tag: OpTag::RmsNorm,
                sm_mask: SmMask::CPU_REF,
                encoding: EncodingMatch::Exact(WeightEncoding::F32),
                head_dim: HeadDimConstraint::Any,
                supports_gqa: false,
                effects: PrecisionEffects::EXACT_DENSE_F32,
                workspace: WorkspaceRule::Zero,
                capture_safe: true,
                priority: 1,
            },
            KernelRow {
                kernel_id: "cpu_1p_linear",
                source: KernelSource::CpuReference,
                activation: DTypeMask::FLOAT,
                layouts: LayoutMask::DENSE,
                op_tag: OpTag::Linear,
                sm_mask: SmMask::CPU_REF,
                encoding: EncodingMatch::Exact(WeightEncoding::F32),
                head_dim: HeadDimConstraint::Any,
                supports_gqa: false,
                effects: PrecisionEffects::EXACT_DENSE_F32,
                workspace: WorkspaceRule::Zero,
                capture_safe: true,
                priority: 1,
            },
            KernelRow {
                kernel_id: "cpu_1p_h2d",
                source: KernelSource::CpuReference,
                activation: DTypeMask::FLOAT,
                layouts: LayoutMask::DENSE,
                op_tag: OpTag::WeightH2D,
                sm_mask: SmMask::CPU_REF,
                encoding: EncodingMatch::Any,
                head_dim: HeadDimConstraint::Any,
                supports_gqa: false,
                effects: PrecisionEffects::EXACT_DENSE_F32,
                workspace: WorkspaceRule::Zero,
                capture_safe: true,
                priority: 1,
            },
        ];
        // Confirm missing-row refusal on a SiluMul node against the 3-row table.
        let mut gb_missing = GraphBuilder::new();
        let a = gb_missing.input("a", TensorDesc::contiguous(vec![2, 4], DType::F32));
        let b = gb_missing.input("b", TensorDesc::contiguous(vec![2, 4], DType::F32));
        let _s = gb_missing.silu_mul("missing_silu", a, b, PrecisionReq::strict_f32());
        let g_missing = gb_missing.finish().unwrap();
        let err = select_kernel_from_table(
            MINIMAL_1P_TABLE,
            &g_missing.nodes[0],
            &[&g_missing.values[0].desc, &g_missing.values[1].desc],
            &[&g_missing.values[2].desc],
            ExecTarget::CpuRef,
            &g_missing.nodes[0].precision,
        )
        .expect_err("missing row must refuse");
        assert!(matches!(
            err,
            PlanError::KernelSelectionRefused {
                op_tag: OpTag::SiluMul,
                target: ExecTarget::CpuRef,
                ..
            }
        ));

        let budget = HardwareBudget {
            usable_vram_bytes: 1024 * 1024 * 1024,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 5.0,
        };
        let ladder = compile_plan_ladder(&graph, ExecTarget::CpuRef, &budget).expect("plan 1P");
        let plan = ladder.primary().expect("tier 0");

        let mut backend = CpuRefBackend::new();
        backend.insert_weight_f32("pinned", "norm.weight", &norm_w);
        backend.insert_weight_f32("pinned", "proj.weight", &lin_w);
        backend.insert_weight_f32("pinned", "proj.bias", &lin_b);
        backend.insert_weight_f32("stage0", "next.weight", &staged_w);

        let mut inputs = BTreeMap::new();
        inputs.insert(x, f32_to_bytes(&x_vals));

        let output = execute_plan(&graph, plan, &mut backend, &inputs).expect("1P run");
        assert_eq!(output.allocations_during_run, 0);

        let eager_norm = eager_rms_norm_f32(&x_vals, &norm_w, rows, in_f, eps);
        let eager_lin = eager_linear_f32(&eager_norm, &lin_w, Some(&lin_b), rows, in_f, out_f);
        let eager_bytes = f32_to_bytes(&eager_lin);

        assert_eq!(
            output.outputs[&y], eager_bytes,
            "1P rms_norm -> linear -> WeightH2D must be bit-equal to eager reference"
        );

        // Also test BF16 bit-equality.
        let mut gb_bf16 = GraphBuilder::new();
        let x_bf = gb_bf16.input("x", TensorDesc::contiguous(vec![rows, in_f], DType::Bf16));
        let w_n_bf = WeightRef::new("pinned", "n_bf", (in_f * 2) as u64, WeightEncoding::Bf16);
        let w_l_bf = WeightRef::new("pinned", "l_bf", (out_f * in_f * 2) as u64, WeightEncoding::Bf16);
        let h_bf = gb_bf16.rms_norm("n0", x_bf, eps, Some(w_n_bf), PrecisionReq::strict_f32());
        let y_bf = gb_bf16.linear("l0", h_bf, in_f, out_f, w_l_bf, None, PrecisionReq::strict_f32());
        gb_bf16.mark_output(y_bf);
        let g_bf16 = gb_bf16.finish().unwrap();
        let ladder_bf = compile_plan_ladder(&g_bf16, ExecTarget::CpuRef, &budget).unwrap();
        let mut be_bf = CpuRefBackend::new();
        be_bf.insert_weight_bf16("pinned", "n_bf", &norm_w);
        be_bf.insert_weight_bf16("pinned", "l_bf", &lin_w);
        let mut in_bf = BTreeMap::new();
        in_bf.insert(x_bf, bf16_to_bytes(&x_vals));
        let out_bf = execute_plan(&g_bf16, ladder_bf.primary().unwrap(), &mut be_bf, &in_bf).unwrap();

        let q_x: Vec<f32> = x_vals.iter().map(|&v| bf16_bits_to_f32(f32_to_bf16_bits(v))).collect();
        let q_nw: Vec<f32> = norm_w.iter().map(|&v| bf16_bits_to_f32(f32_to_bf16_bits(v))).collect();
        let q_lw: Vec<f32> = lin_w.iter().map(|&v| bf16_bits_to_f32(f32_to_bf16_bits(v))).collect();
        let ref_norm_bf: Vec<f32> = eager_rms_norm_f32(&q_x, &q_nw, rows, in_f, eps)
            .into_iter()
            .map(|v| bf16_bits_to_f32(f32_to_bf16_bits(v)))
            .collect();
        let ref_lin_bf = eager_linear_f32(&ref_norm_bf, &q_lw, None, rows, in_f, out_f);
        assert_eq!(out_bf.outputs[&y_bf], bf16_to_bytes(&ref_lin_bf));
    }

    /// 1P Criterion #2: zero unplanned allocations after Ready + negative control fails red.
    #[test]
    fn test_1p_zero_allocations_after_ready_and_negative_control() {
        let mut gb = GraphBuilder::new();
        let x = gb.input("x", TensorDesc::contiguous(vec![2, 4], DType::F32));
        let w = WeightRef::new("pinned", "w", 4 * 4 * 4, WeightEncoding::F32);
        let y = gb.linear("lin", x, 4, 4, w, None, PrecisionReq::strict_f32());
        gb.mark_output(y);
        let graph = gb.finish().unwrap();

        let budget = HardwareBudget {
            usable_vram_bytes: 512 * 1024 * 1024,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 5.0,
        };
        let ladder = compile_plan_ladder(&graph, ExecTarget::CpuRef, &budget).unwrap();
        let plan = ladder.primary().unwrap();

        let mut backend = CpuRefBackend::new();
        backend.insert_weight_f32("pinned", "w", &[1.0; 16]);
        let mut inputs = BTreeMap::new();
        inputs.insert(x, f32_to_bytes(&[1.0; 8]));

        // Clean run: strictly zero unplanned allocations.
        let ok = execute_plan(&graph, plan, &mut backend, &inputs).expect("clean zero-alloc run");
        assert_eq!(ok.allocations_during_run, 0);

        // Negative control: inject 1 unplanned allocation during node 0 -> must fail loudly!
        backend.fault_injector.inject_unplanned_alloc_at_node = Some(NodeId(0));
        let err = execute_plan(&graph, plan, &mut backend, &inputs)
            .expect_err("injected unplanned allocation must fail");
        assert_eq!(err, ExecError::UnplannedAllocation { count: 1 });
    }

    /// 1P Criterion #3: all 4 mandatory checker mutants REJECTED + redundant waits ACCEPTED.
    #[test]
    fn test_1p_checker_rejects_all_four_mutants_and_accepts_redundant_wait() {
        let mut gb = GraphBuilder::new();
        let x = gb.input("x", TensorDesc::contiguous(vec![2, 4], DType::F32));
        let w1 = WeightRef::new("ring_stage", "layer0.w", 4 * 4 * 4, WeightEncoding::F32);
        let w2 = WeightRef::new("ring_stage", "layer1.w", 4 * 4 * 4, WeightEncoding::F32);

        gb.weight_h2d("h2d_layer0", w1.clone(), SlotId(0));
        let h1 = gb.linear("layer0", x, 4, 4, w1, None, PrecisionReq::strict_f32());
        gb.weight_h2d("h2d_layer1", w2.clone(), SlotId(0));
        let h2 = gb.linear("layer1", h1, 4, 4, w2, None, PrecisionReq::strict_f32());
        gb.mark_output(h2);
        let graph = gb.finish().unwrap();

        let budget = HardwareBudget {
            usable_vram_bytes: 512 * 1024 * 1024,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 5.0,
        };
        let ladder = compile_plan_ladder(&graph, ExecTarget::CpuRef, &budget).unwrap();
        let base_plan = ladder.primary().unwrap().clone();

        // Baseline must pass cleanly.
        let receipt = verify_schedule(&graph, &base_plan).expect("baseline plan must verify");
        assert!(receipt.events_verified >= 4);

        // Mutant 1: remove WaitCopyReady -> MUST BE REJECTED.
        let mut m1 = base_plan.clone();
        let pos = m1
            .schedule
            .iter()
            .position(|op| matches!(op, ScheduleOp::WaitCopyReady { .. }))
            .expect("has WaitCopyReady");
        m1.schedule.remove(pos);
        let err1 = verify_schedule(&graph, &m1).expect_err("mutant 1 must be rejected");
        assert!(
            matches!(
                err1,
                CheckError::MissingCopyReadyWait { .. } | CheckError::StaleSlotGeneration { .. }
            ),
            "unexpected error for mutant 1: {err1:?}"
        );

        // Mutant 2a: remove WaitCopyFree (overwrite race on copy stream) -> MUST BE REJECTED.
        let mut m2a = base_plan.clone();
        let pos = m2a
            .schedule
            .iter()
            .position(|op| matches!(op, ScheduleOp::WaitCopyFree { .. }))
            .expect("has WaitCopyFree");
        m2a.schedule.remove(pos);
        let err2a = verify_schedule(&graph, &m2a).expect_err("mutant 2a must be rejected");
        assert!(
            matches!(err2a, CheckError::MissingCopyFreeWait { .. }),
            "unexpected error for mutant 2a: {err2a:?}"
        );

        // Mutant 2b: remove SignalCopyFree (host/slot release dropped) -> MUST BE REJECTED.
        let mut m2b = base_plan.clone();
        let pos = m2b
            .schedule
            .iter()
            .position(|op| matches!(op, ScheduleOp::SignalCopyFree { .. }))
            .expect("has SignalCopyFree");
        m2b.schedule.remove(pos);
        let err2b = verify_schedule(&graph, &m2b).expect_err("mutant 2b must be rejected");
        assert!(
            matches!(
                err2b,
                CheckError::MissingCopyFreeSignal { .. } | CheckError::UnreleasedSlot { .. }
            ),
            "unexpected error for mutant 2b: {err2b:?}"
        );

        // Mutant 3: stale slot generation on second ComputeNode (gen 1 instead of live gen 2).
        let mut m3 = base_plan.clone();
        let compute_gen2 = m3
            .schedule
            .iter_mut()
            .find(|op| {
                matches!(
                    op,
                    ScheduleOp::ComputeNode {
                        weight_slot: Some(SlotRef { generation: 2, .. }),
                        ..
                    }
                )
            })
            .expect("has compute node at gen 2");
        if let ScheduleOp::ComputeNode {
            weight_slot: Some(slot_ref),
            ..
        } = compute_gen2
        {
            slot_ref.generation = 1;
        }
        let err3 = verify_schedule(&graph, &m3).expect_err("mutant 3 must be rejected");
        assert!(
            matches!(
                err3,
                CheckError::StaleSlotGeneration {
                    expected_generation: 2,
                    found_generation: 1,
                    ..
                }
            ),
            "unexpected error for mutant 3: {err3:?}"
        );

        // Mutant 4: overlapping alias (mutate output slice offset onto live input slice).
        let mut m4 = base_plan.clone();
        let first_compute = m4
            .schedule
            .iter_mut()
            .find(|op| matches!(op, ScheduleOp::ComputeNode { .. }))
            .expect("has compute node");
        if let ScheduleOp::ComputeNode {
            input_slices,
            output_slices,
            ..
        } = first_compute
        {
            output_slices[0].1.offset = input_slices[0].1.offset;
        }
        let err4 = verify_schedule(&graph, &m4).expect_err("mutant 4 must be rejected");
        assert!(
            matches!(
                err4,
                CheckError::OverlappingArenaSlice {
                    hazard: AliasHazard::War,
                    ..
                }
            ),
            "unexpected error for mutant 4: {err4:?}"
        );

        // Positive control: redundant WaitCopyReady AND redundant WaitCopyFree MUST BE ACCEPTED.
        let mut redundant = base_plan.clone();
        let wait_ready_pos = redundant
            .schedule
            .iter()
            .position(|op| matches!(op, ScheduleOp::WaitCopyReady { .. }))
            .unwrap();
        let dup_ready = redundant.schedule[wait_ready_pos].clone();
        redundant.schedule.insert(wait_ready_pos + 1, dup_ready);

        let wait_free_pos = redundant
            .schedule
            .iter()
            .position(|op| matches!(op, ScheduleOp::WaitCopyFree { .. }))
            .unwrap();
        let dup_free = redundant.schedule[wait_free_pos].clone();
        redundant.schedule.insert(wait_free_pos + 1, dup_free);

        verify_schedule(&graph, &redundant)
            .expect("redundant WaitCopyReady and WaitCopyFree must be accepted (no false positives)");
    }

    /// 1P Criterion #4: 50-block H3-shaped model (~40 GiB weights) on 32 GiB GPU picks
    /// `PartialResidentPin`, keeping ~34 blocks and streaming only ~16
    /// (~3x-4x less H2D movement than naive LRU!), and `FullResident` moves 0 B warm-to-warm.
    #[test]
    fn test_memory_movement_50_block_h3_picks_partial_resident_pin_and_full_resident_moves_zero() {
        const MIB: u64 = 1024 * 1024;
        const GIB: u64 = 1024 * MIB;
        let block_weight_bytes = 800 * MIB; // 50 * 800 MiB = 40,000 MiB (~39.06 GiB)
        let pinned_embed_bytes = 1500 * MIB;

        let mut gb = GraphBuilder::new();
        // Activation shape representing realistic intermediate tensor (~16 MiB per tensor).
        let x0 = gb.input("latents", TensorDesc::contiguous(vec![1, 4096, 1024], DType::Bf16));
        let embed_w = WeightRef::new("pinned", "patch_embed", pinned_embed_bytes, WeightEncoding::Bf16);
        let mut cur = gb.linear(
            "patch_embed",
            x0,
            1024,
            1024,
            embed_w,
            None,
            PrecisionReq::exact_dense(),
        );

        for b in 0..50usize {
            let bid = gb.block_enter(format!("dit_block_{b}"));
            let w_b = WeightRef::new(
                format!("block_{b}"),
                format!("blocks.{b}.mlp.weight"),
                block_weight_bytes,
                WeightEncoding::Bf16,
            );
            cur = gb.linear(
                format!("blocks.{b}.proj"),
                cur,
                1024,
                1024,
                w_b,
                None,
                PrecisionReq::exact_dense(),
            );
            gb.block_exit(bid);
        }
        gb.mark_output(cur);
        let graph = gb.finish().expect("50-block graph");

        let budget_32g = HardwareBudget {
            usable_vram_bytes: 32 * GIB,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 20,
            block_compute_ms_hint: 15.0,
        };
        let ladder = compile_plan_ladder(&graph, ExecTarget::CpuRef, &budget_32g).expect("plan 50-block");
        let primary = ladder.primary().expect("primary tier");

        let pinned_k = match primary.residency_mode {
            ResidencyMode::PartialResidentPin { resident_blocks, ring_slots } => {
                assert_eq!(ring_slots, 2);
                resident_blocks
            }
            other => panic!("expected PartialResidentPin on 32 GiB for 50-block model, got {other:?}"),
        };

        assert!(
            (33..=37).contains(&pinned_k),
            "expected ~34-36 resident blocks on 32 GiB, got {pinned_k}"
        );

        let naive_lru_bytes_per_step = 50 * block_weight_bytes;
        let reduction_ratio = (naive_lru_bytes_per_step as f64) / (primary.bytes_moved_per_step as f64);
        assert!(
            reduction_ratio >= 3.0,
            "expected >= 3x H2D movement reduction vs naive LRU, got {reduction_ratio:.2}x (moved {} B vs naive {} B)",
            primary.bytes_moved_per_step,
            naive_lru_bytes_per_step
        );

        // Coarse VMM reservations: 1 handle per pinned block + 2 ring handles + pinned + arena.
        let pinned_handles = primary
            .vmm_reservations
            .iter()
            .filter(|r| matches!(r.role, VmmHandleRole::PinnedBlock(_)))
            .count();
        let ring_handles = primary
            .vmm_reservations
            .iter()
            .filter(|r| matches!(r.role, VmmHandleRole::RingSlot(_)))
            .count();
        assert_eq!(pinned_handles, pinned_k);
        assert_eq!(ring_handles, 2);

        // Verify liveness arena reuse: 50 blocks + 32 MiB initial linear workspace fit in <= 64 MiB
        // total arena (reusing ping-pong buffers instead of allocating 50x 8 MiB = 400+ MiB).
        assert!(
            primary.arena.total_arena_bytes <= 64 * MIB,
            "expected liveness reuse across 50 blocks (<= 64 MiB total arena), got {} B",
            primary.arena.total_arena_bytes
        );

        // Full 50-block 2-stream schedule must verify cleanly!
        verify_schedule(&graph, primary).expect("50-block PartialResidentPin schedule must verify");

        // On an 80 GiB GPU, the same 50-block model picks FullResident: 0 B/step, 0 B warm-to-warm!
        let budget_80g = HardwareBudget {
            usable_vram_bytes: 80 * GIB,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 20,
            block_compute_ms_hint: 15.0,
        };
        let ladder_80g = compile_plan_ladder(&graph, ExecTarget::CpuRef, &budget_80g).unwrap();
        let full = ladder_80g.primary().unwrap();
        assert_eq!(full.residency_mode, ResidencyMode::FullResident);
        assert_eq!(full.bytes_moved_per_step, 0);
        assert_eq!(full.warm_request_bytes_moved, 0);
        assert_eq!(full.estimated_transfer_stall_ms, 0.0);
        verify_schedule(&graph, full).expect("FullResident schedule must verify");
    }

    /// 1P Criterion #5: Hybrid OOM-catch step-down: optimistic `FullResident` hits injected
    /// `OutOfMemory` (both prepare-time and mid-run), drains cleanly, steps down to
    /// `PartialResidentPin` / `FullDoubleBuffered`, and succeeds bit-identically!
    #[test]
    fn test_hybrid_oom_catch_step_down_succeeds_bit_identically() {
        let rows = 2usize;
        let dim = 4usize;
        let num_blocks = 6usize;

        let mut gb = GraphBuilder::new();
        let x = gb.input("x", TensorDesc::contiguous(vec![rows, dim], DType::F32));
        let mut cur = x;
        let mut weights = Vec::new();
        for b in 0..num_blocks {
            let bid = gb.block_enter(format!("block_{b}"));
            let w_norm: Vec<f32> = (0..dim).map(|i| 0.8 + 0.1 * ((b + i) as f32)).collect();
            let w_lin: Vec<f32> = (0..(dim * dim))
                .map(|i| (((b * 7 + i) as f32) * 0.11) - 0.5)
                .collect();
            let wn_ref = WeightRef::new(
                format!("block_{b}"),
                format!("b{b}.norm"),
                (dim * 4) as u64,
                WeightEncoding::F32,
            );
            let wl_ref = WeightRef::new(
                format!("block_{b}"),
                format!("b{b}.lin"),
                (dim * dim * 4) as u64,
                WeightEncoding::F32,
            );
            let h = gb.rms_norm(format!("b{b}_norm"), cur, 1e-6, Some(wn_ref), PrecisionReq::strict_f32());
            cur = gb.linear(format!("b{b}_lin"), h, dim, dim, wl_ref, None, PrecisionReq::strict_f32());
            gb.block_exit(bid);
            weights.push((w_norm, w_lin));
        }
        gb.mark_output(cur);
        let graph = gb.finish().expect("6-block graph");

        let x_vals = vec![0.5_f32, -1.25, 0.75, 2.0, -0.5, 0.25, 1.5, -0.75];
        let mut inputs = BTreeMap::new();
        inputs.insert(x, f32_to_bytes(&x_vals));

        // Independent eager reference.
        let mut ref_cur = x_vals.clone();
        for (w_norm, w_lin) in &weights {
            let h = eager_rms_norm_f32(&ref_cur, w_norm, rows, dim, 1e-6);
            ref_cur = eager_linear_f32(&h, w_lin, None, rows, dim, dim);
        }
        let ref_bytes = f32_to_bytes(&ref_cur);

        let budget = HardwareBudget {
            usable_vram_bytes: 256 * 1024 * 1024,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 4,
            block_compute_ms_hint: 5.0,
        };
        let ladder = compile_plan_ladder(&graph, ExecTarget::CpuRef, &budget).unwrap();
        assert_eq!(ladder.primary().unwrap().residency_mode, ResidencyMode::FullResident);
        assert!(
            matches!(
                ladder.plans().unwrap()[1].residency_mode,
                ResidencyMode::PartialResidentPin { .. }
            ),
            "tier 1 should be PartialResidentPin step-down rung, got {:?}",
            ladder.plans().unwrap()[1].residency_mode
        );
        assert!(
            ladder.plans().unwrap()[1].peak_total_vram_bytes < ladder.primary().unwrap().peak_total_vram_bytes,
            "step-down tier must strictly reduce VRAM footprint"
        );

        let make_backend = || {
            let mut be = CpuRefBackend::new();
            for (b, (wn, wl)) in weights.iter().enumerate() {
                be.insert_weight_f32(format!("block_{b}"), format!("b{b}.norm"), wn);
                be.insert_weight_f32(format!("block_{b}"), format!("b{b}.lin"), wl);
            }
            be
        };

        // Case A: prepare-time OOM on FullResident -> steps down to PartialResidentPin.
        let mut be_a = make_backend();
        be_a.fault_injector.oom_limit_bytes = Some(ladder.plans().unwrap()[1].peak_total_vram_bytes);
        let (out_a, receipt_a) =
            OomStepDownRunner::run(&graph, &ladder, &mut be_a, &inputs).expect("step-down A");
        assert_eq!(receipt_a.step_downs, 1);
        assert_eq!(receipt_a.attempts[0].residency_mode, ResidencyMode::FullResident);
        assert!(matches!(
            receipt_a.attempts[0].outcome,
            StepDownOutcome::OutOfMemory { .. }
        ));
        assert_eq!(receipt_a.winning_mode, ladder.plans().unwrap()[1].residency_mode);
        assert_eq!(be_a.drain_count, 1);
        assert_eq!(out_a.allocations_during_run, 0);
        assert_eq!(out_a.outputs[&cur], ref_bytes);

        // Case B: mid-run OOM at block 2 boundary during FullResident -> drains cleanly, steps
        // down to PartialResidentPin, succeeds bit-identically!
        let mid_node_id = graph.blocks[2].enter_node;
        let mut be_b = make_backend();
        be_b.fault_injector.inject_oom_once_at_node = Some(mid_node_id);
        let (out_b, receipt_b) =
            OomStepDownRunner::run(&graph, &ladder, &mut be_b, &inputs).expect("step-down B");
        assert_eq!(receipt_b.step_downs, 1);
        assert_eq!(receipt_b.winning_mode, ladder.plans().unwrap()[1].residency_mode);
        assert_eq!(be_b.drain_count, 1);
        assert_eq!(out_b.allocations_during_run, 0);
        assert_eq!(out_b.outputs[&cur], ref_bytes);

        // Case C: tight OOM limit forces step-down past PartialResidentPin all the way to
        // FullDoubleBuffered -> still succeeds bit-identically!
        let db_plan = ladder
            .plans()
            .unwrap()
            .into_iter()
            .find(|p| matches!(p.residency_mode, ResidencyMode::FullDoubleBuffered { .. }))
            .expect("has FullDoubleBuffered tier");
        let mut be_c = make_backend();
        be_c.fault_injector.oom_limit_bytes = Some(db_plan.peak_total_vram_bytes);
        let (out_c, receipt_c) =
            OomStepDownRunner::run(&graph, &ladder, &mut be_c, &inputs).expect("step-down C");
        assert_eq!(receipt_c.winning_mode, db_plan.residency_mode);
        assert_eq!(out_c.outputs[&cur], ref_bytes);

        // Case D: a step with a single plan is tried once more after everything idle has left.
        let mut gb = GraphBuilder::new();
        let desc = TensorDesc::contiguous(vec![4], DType::F32);
        let x = gb.input("x", desc.clone());
        let add = OpKind::Elementwise(ElementwiseOp::Add);
        let sum = vec![("sum".to_owned(), desc)];
        let sum = gb.push_op("sum", add, vec![x, x], sum, PrecisionReq::exact_dense(), &[], &[])[0];
        gb.mark_output(sum);
        let graph = gb.finish().unwrap();
        let ladder = compile_plan_ladder(&graph, ExecTarget::CpuRef, &budget).unwrap();
        assert_eq!(ladder.last(), 0);
        let mut be_d = CpuRefBackend::new();
        be_d.fault_injector.inject_oom_once_at_node = Some(graph.nodes[0].id);
        let inputs = BTreeMap::from([(x, vec![0; 16])]);
        let (_, receipt_d) = OomStepDownRunner::run(&graph, &ladder, &mut be_d, &inputs).expect("second try D");
        assert_eq!((receipt_d.step_downs, be_d.drain_count), (0, 1));
    }

    /// 1P Criterion #6: Impossible minimum viable floor (`min_floor > cap`) is refused upfront.
    #[test]
    fn test_infeasible_floor_refused_upfront() {
        const GIB: u64 = 1024 * 1024 * 1024;
        let mut gb = GraphBuilder::new();
        let x = gb.input("x", TensorDesc::contiguous(vec![1, 16, 16], DType::Bf16));
        let bid = gb.block_enter("giant_block");
        let giant_w = WeightRef::new("block_0", "giant.w", 7 * GIB, WeightEncoding::Bf16);
        let y = gb.linear("proj", x, 16, 16, giant_w, None, PrecisionReq::exact_dense());
        gb.block_exit(bid);
        gb.mark_output(y);
        let graph = gb.finish().unwrap();

        let cap_6g = HardwareBudget {
            usable_vram_bytes: 24 * GIB,
            vram_cap_bytes: Some(6 * GIB),
            pcie_h2d_gbps: 25.0,
            steps: 10,
            block_compute_ms_hint: 10.0,
        };
        let err = compile_plan_ladder(&graph, ExecTarget::CpuRef, &cap_6g)
            .expect_err("7 GiB single block under 6 GiB cap must be refused upfront");
        match err {
            PlanError::InfeasibleFloor {
                min_floor_bytes,
                cap_bytes,
                largest_block_bytes,
                ..
            } => {
                assert_eq!(cap_bytes, 6 * GIB);
                assert_eq!(largest_block_bytes, 7 * GIB);
                assert!(min_floor_bytes > cap_bytes);
            }
            other => panic!("expected PlanError::InfeasibleFloor, got {other:?}"),
        }
    }

    /// Forensic + D2 + D5 + D8 invariants:
    /// - SM120 / SM86 / SM89 attention prefers zero-JIT native FA2 d=128 (dense & causal) & INT8
    ///   MMA over cuDNN runtime-compiled engines; non-128 exact BF16 falls back to VendorPrepared
    ///   cuDNN SDPA (D18); Hopper SM90 prefers FA3.
    /// - D5 independent precision refusal & empty intersection failure.
    /// - D2 exact checked aligned offset & overflow protection.
    /// - Deterministic GraphFingerprint & StateIn/StateOut monotonic versioning.
    #[test]
    fn test_forensic_attention_priority_d5_precision_d2_alignment_and_fingerprint() {
        // 1. Attention selection priority across SM120, SM89, SM86, SM90.
        let mut gb = GraphBuilder::new();
        let q = gb.input("q", TensorDesc::contiguous(vec![1, 64, 8, 128], DType::Bf16));
        let k = gb.input("k", TensorDesc::contiguous(vec![1, 64, 8, 128], DType::Bf16));
        let v = gb.input("v", TensorDesc::contiguous(vec![1, 64, 8, 128], DType::Bf16));
        let kv_state = gb.declare_state(
            "kv_cache",
            StateKind::KvCache,
            TensorDesc::contiguous(vec![1, 64, 8, 128], DType::Bf16),
        );

        let causal_out = gb.attention(
            "qwen_causal_d128",
            q,
            k,
            v,
            AttentionParams {
                heads: 8,
                kv_heads: 8,
                head_dim: 128,
                mask: AttentionMask::Causal,
                scale: None,
            },
            PrecisionReq::exact_dense().with_sparsity(SparsityMask::CAUSAL),
            &[kv_state],
            &[kv_state],
        );
        let dense_d128 = gb.attention(
            "dense_d128",
            q,
            k,
            v,
            AttentionParams {
                heads: 8,
                kv_heads: 8,
                head_dim: 128,
                mask: AttentionMask::Dense,
                scale: None,
            },
            PrecisionReq::exact_dense(),
            &[kv_state],
            &[],
        );
        let dense_int8 = gb.attention(
            "dense_int8_ok",
            q,
            k,
            v,
            AttentionParams {
                heads: 8,
                kv_heads: 8,
                head_dim: 128,
                mask: AttentionMask::Dense,
                scale: None,
            },
            PrecisionReq::exact_dense()
                .with_operand_quant(OperandQuantMask::FULL.union(OperandQuantMask::INT8)),
            &[],
            &[],
        );
        let dense_d64 = gb.attention(
            "dense_d64_vendor",
            q,
            k,
            v,
            AttentionParams {
                heads: 8,
                kv_heads: 8,
                head_dim: 64,
                mask: AttentionMask::Dense,
                scale: None,
            },
            PrecisionReq::exact_dense(),
            &[],
            &[],
        );
        gb.mark_output(causal_out);
        gb.mark_output(dense_d128);
        gb.mark_output(dense_int8);
        gb.mark_output(dense_d64);
        let graph = gb.finish().unwrap();

        // Check StateIn / StateOut versioning monotonicity!
        assert_eq!(graph.nodes[0].state_in[0].version, 0);
        assert_eq!(graph.nodes[0].state_out[0].version, 1);
        assert_eq!(graph.nodes[1].state_in[0].version, 1);

        // Exact kernels win even where INT8 is allowed; FA2 runs head_dim 128 on Ampere/Ada/sm_120
        // while Hopper/datacenter Blackwell (`sm_90`/`sm_100`/`sm_103`) prefer cuDNN 9 FA3/UMMA
        // (`cudnn_sdpa_bf16`), whose workspace stays unresolved until preparation queries it.
        for target in [ExecTarget::Sm86, ExecTarget::Sm90, ExecTarget::Sm120] {
            let choices = select_kernels_for_graph(&graph, target).unwrap();
            let picked: Vec<(&str, Option<u64>)> = choices
                .iter()
                .map(|c| (c.kernel_id.as_str(), c.workspace_bytes))
                .collect();
            let dense = if matches!(target, ExecTarget::Sm90 | ExecTarget::Sm100 | ExecTarget::Sm103) {
                ("cudnn_sdpa_bf16", None)
            } else {
                ("flash_attention_bf16", Some(0))
            };
            let causal = ("flash_attention_d128_causal", Some(0));
            assert_eq!(picked, [causal, dense, dense, ("cudnn_sdpa_bf16", None)]);
        }

        // 2. D5 precision refusal: exact F32 accumulation rejects FP16-acc-only table.
        const FP16_ONLY: &[KernelRow] = &[KernelRow {
            kernel_id: "fp16_acc_only",
            source: KernelSource::Sidecar,
            activation: DTypeMask::BF16,
            layouts: LayoutMask::BSHD,
            op_tag: OpTag::Attention,
            sm_mask: SmMask::ALL_CUDA,
            encoding: EncodingMatch::None,
            head_dim: HeadDimConstraint::Any,
            supports_gqa: false,
            effects: PrecisionEffects {
                operand_quant: OperandQuant::Full,
                weight_fidelity: WeightFidelity::Exact,
                accumulation: Accumulation::F16,
                approximation: Approximation::Exact,
                sparsity: Sparsity::Dense,
                determinism: Determinism::Deterministic,
            },
            workspace: WorkspaceRule::Zero,
            capture_safe: true,
            priority: 1,
        }];
        let err = select_kernel_from_table(
            FP16_ONLY,
            &graph.nodes[1],
            &[&graph.values[0].desc],
            &[&graph.values[4].desc],
            ExecTarget::Sm120,
            &PrecisionReq::strict_f32(),
        )
        .expect_err("F16 accumulation must be refused when F32 accumulation required");
        match err {
            PlanError::KernelSelectionRefused { rejections, .. } => {
                assert_eq!(rejections.len(), 1);
                assert!(matches!(
                    rejections[0].mismatches[0],
                    PrecisionMismatch::Accumulation {
                        kernel: Accumulation::F16,
                        ..
                    }
                ));
            }
            other => panic!("unexpected error: {other:?}"),
        }

        // D5 empty intersection fails loudly.
        let r_f32 = PrecisionReq::exact_dense().with_accumulation(AccumulationMask::F32);
        let r_f16 = PrecisionReq::exact_dense().with_accumulation(AccumulationMask::F16);
        assert_eq!(
            r_f32.intersect(&r_f16),
            Err(GraphError::EmptyPrecisionIntersection {
                field: "accumulation"
            })
        );

        // 3. D2 checked alignment & overflow safety.
        assert_eq!(aligned_offset_from_base(100, 1, 256).unwrap(), 156); // 100 + 156 = 256
        assert_eq!(align_up_checked(1, VMM_PAGE_GRANULARITY_BYTES).unwrap(), VMM_PAGE_GRANULARITY_BYTES);
        assert!(matches!(
            align_up_checked(u64::MAX, 256),
            Err(PlanError::ArithmeticOverflow { .. })
        ));
        assert!(matches!(
            align_up_checked(128, 0),
            Err(PlanError::InvalidAlignment { align: 0 })
        ));

        // 4. GraphFingerprint determinism & sensitivity + direct plan_residency_ladder call.
        assert_eq!(graph.fingerprint, graph.compute_fingerprint());
        let arena = allocate_arena(
            &graph,
            &select_kernels_for_graph(&graph, ExecTarget::CpuRef).unwrap(),
        )
        .unwrap();
        assert!(arena.peak_activation_bytes > 0);
        assert_eq!(arena.vmm_window_bytes % VMM_PAGE_GRANULARITY_BYTES, 0);
        let direct_budget = HardwareBudget {
            usable_vram_bytes: 1024 * 1024 * 1024,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 5.0,
        };
        let direct_ladder = plan_residency_ladder(&graph, &arena, &direct_budget).unwrap();
        assert_eq!(direct_ladder.primary().unwrap().graph_fingerprint, graph.fingerprint);
    }

    /// The thread that launches the card's work also copies weights, and waits in a copy until the block before has left the slot.
    /// So whatever else the card can compute meanwhile has to be launched by then.
    #[test]
    fn all_blocks_before_are_launched_when_a_streamed_one_is_copied() {
        const MIB: u64 = 1024 * 1024;
        let mut gb = GraphBuilder::new();
        let mut cur = gb.input("x", TensorDesc::contiguous(vec![2, 16], DType::F32));
        for at in 0..8 {
            let block = gb.block_enter(format!("blk_{at}"));
            let w = WeightRef::new("model", format!("blk.{at}.weight"), 2 * MIB, WeightEncoding::F32);
            cur = gb.linear(format!("lin_{at}"), cur, 16, 16, w, None, PrecisionReq::strict_f32());
            gb.block_exit(block);
        }
        gb.mark_output(cur);
        let graph = gb.finish().unwrap();
        let choices = select_kernels_for_graph(&graph, ExecTarget::CpuRef).unwrap();
        let arena = allocate_arena(&graph, &choices).unwrap();

        // Room for one slot, for two, and for two beside three blocks that stay.
        for (weights_mib, slots, streamed) in [(2, 1, 8), (4, 2, 8), (10, 2, 5)] {
            let budget = HardwareBudget {
                usable_vram_bytes: arena.vmm_window_bytes + weights_mib * MIB,
                vram_cap_bytes: None,
                pcie_h2d_gbps: 25.0,
                steps: 4,
                block_compute_ms_hint: 5.0,
            };
            let ladder = plan_residency_ladder(&graph, &arena, &budget).unwrap();
            let plan = ladder.primary().unwrap();
            assert_eq!((plan.ring_slots, plan.streamed_blocks.len()), (slots, streamed), "{:?}", plan.residency_mode);
            verify_schedule(&graph, plan).unwrap();

            let runs = |block: crate::exec::graph::BlockId, enter: bool| {
                plan.schedule.iter().position(|op| match op {
                    ScheduleOp::ComputeNode { node_id, .. } => match graph.node(*node_id).unwrap().op {
                        OpKind::BlockEnter(at) => enter && at == block,
                        OpKind::BlockExit(at) => !enter && at == block,
                        _ => false,
                    },
                    _ => false,
                })
            };
            let copied = |block: crate::exec::graph::BlockId| {
                plan.schedule.iter().position(|op| matches!(op, ScheduleOp::WeightH2D { block: Some(at), .. } if *at == block))
            };
            for &at in &plan.streamed_blocks[slots..] {
                let copied = copied(graph.blocks[at].id);
                assert!(copied > runs(graph.blocks[at - 1].id, false), "block {at} is copied before the last one is launched");
                assert!(copied < runs(graph.blocks[at].id, true), "block {at} runs before it is copied");
            }
        }
    }

    /// Numbers by MAGI-2's own lines (`magi2.py`, `MultiHeadMoE`): the bias changes which experts are chosen, not their weights.
    #[test]
    fn a_router_picks_by_the_biased_scores_and_weighs_by_the_others() {
        use crate::exec::graph::{CanonicalF32, Router, RouterScore};
        let logits = [
            [-0.820_134_5, 0.395_631_2, 1.926_368_1, -0.330_011_7, 0.198_445_1, 0.782_072_7],
            [1.039_107_7, -0.724_510_7, -0.848_908_6, -1.216_929_4, -1.815_728_7, -0.345_242],
            [-2.061_477_9, 0.674_100_7, -1.323_345_8, -1.359_769, -0.866_701_6, -0.564_006_7],
        ];
        let bias = [0.0, 0.3, -0.2, 0.05, 0.0, 0.6];
        let router = Router { score: RouterScore::Sigmoid, scale: CanonicalF32::new(5.16), ..Router::default() };
        let want = [
            [(5, 1.641_656), (1, 1.429_933_1), (2, 2.088_410_6)],
            [(5, 1.445_652_7), (0, 2.576_060_3), (1, 1.138_286_8)],
            [(5, 1.416_463_4), (1, 2.587_536_3), (4, 1.156)],
        ];
        for (logits, want) in logits.iter().zip(want) {
            for ((e, weight), (want_e, want_weight)) in router.picks(logits, Some(&bias), 3).into_iter().zip(want) {
                assert_eq!(e, want_e);
                assert!((weight - want_weight).abs() < 1e-6, "{weight} for {want_weight}");
            }
        }
        let unbiased = |logits: &[f32]| router.picks(logits, None, 3).into_iter().map(|(e, _)| e).collect::<Vec<_>>();
        assert_eq!(logits.map(|l| unbiased(&l)), [[2, 5, 1], [0, 5, 1], [1, 5, 4]]);
        // Two alike: the first. And unless they are to add up to 1, the weights are the scores.
        let plain = Router { renorm: false, ..Router::default() };
        assert_eq!(plain.picks(&[1.0; 4], None, 2), [(0, 0.25), (1, 0.25)]);
    }

    /// Codex Counterexample #1 (`design/strassen-model-cutover.md`):
    /// - Nonmonotonic aligned blocks `[2, 16, 2, 2, 2]` MiB in a `22 MiB` weight window MUST
    ///   discover `PartialResidentPin { resident_blocks: 2, ring_slots: 2 }`
    ///   (`2 + 16 + 2*2 = 22 MiB`).
    /// - Under a `32 MiB` weight window, `FullResident` needs `24 MiB`; `PlanLadder.plans` MUST be
    ///   strictly decreasing in `peak_total_vram_bytes` (a `32 MiB` two-slot streaming plan must
    ///   NEVER be emitted as a lower-memory retry below the `24 MiB` `FullResident` plan!).
    #[test]
    fn test_codex_counterexample_1_nonmonotonic_prefix_fit_and_strictly_decreasing_ladder() {
        const MIB: u64 = 1024 * 1024;
        let block_sizes_mib: [u64; 5] = [2, 16, 2, 2, 2];

        // Build concrete 5-block graph with aligned block weights [2, 16, 2, 2, 2] MiB and a
        // small 2 MiB activation arena window.
        let mut gb = GraphBuilder::new();
        let x0 = gb.input("x", TensorDesc::contiguous(vec![2, 16], DType::F32));
        let mut cur = x0;
        for (idx, &size_mib) in block_sizes_mib.iter().enumerate() {
            let bid = gb.block_enter(format!("blk_{idx}"));
            let w = WeightRef::new(
                format!("block_{idx}"),
                format!("blk.{idx}.weight"),
                size_mib * MIB,
                WeightEncoding::F32,
            );
            cur = gb.linear(
                format!("blk_{idx}_lin"),
                cur,
                16,
                16,
                w,
                None,
                PrecisionReq::strict_f32(),
            );
            gb.block_exit(bid);
        }
        gb.mark_output(cur);
        let graph = gb.finish().expect("5-block nonmonotonic graph");

        let choices = select_kernels_for_graph(&graph, ExecTarget::CpuRef).unwrap();
        let arena = allocate_arena(&graph, &choices).unwrap();
        let arena_vmm = arena.vmm_window_bytes;
        assert_eq!(arena_vmm, 2 * MIB);

        // Case A: 22 MiB weight window (+ 2 MiB arena = 24 MiB cap).
        let budget_22m_weights = HardwareBudget {
            usable_vram_bytes: arena_vmm + 22 * MIB,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 4,
            block_compute_ms_hint: 5.0,
        };
        let ladder_22 = plan_residency_ladder(&graph, &arena, &budget_22m_weights)
            .expect("22 MiB weight window must admit PartialResidentPin(k=2)");
        let primary_22 = ladder_22.primary().expect("non-empty ladder");
        assert_eq!(
            primary_22.residency_mode,
            ResidencyMode::PartialResidentPin {
                resident_blocks: 2,
                ring_slots: 2,
            },
            "expected PartialResidentPin(k=2, slots=2) in 22 MiB weight window"
        );
        assert_eq!(primary_22.peak_total_vram_bytes, arena_vmm + 22 * MIB);
        verify_schedule(&graph, primary_22).expect("PartialResidentPin(k=2) schedule must verify");
        for pair in ladder_22.plans().unwrap().windows(2) {
            assert!(
                pair[0].peak_total_vram_bytes > pair[1].peak_total_vram_bytes,
                "PlanLadder must be strictly decreasing: {} vs {}",
                pair[0].peak_total_vram_bytes,
                pair[1].peak_total_vram_bytes
            );
        }

        // Case B: 32 MiB weight window (+ 2 MiB arena = 34 MiB cap).
        // FullResident costs 24 MiB weights; FullDoubleBuffered costs 32 MiB weights and MUST
        // NEVER be emitted as a lower-memory retry below FullResident!
        let budget_32m_weights = HardwareBudget {
            usable_vram_bytes: arena_vmm + 32 * MIB,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 4,
            block_compute_ms_hint: 5.0,
        };
        let ladder_32 = plan_residency_ladder(&graph, &arena, &budget_32m_weights)
            .expect("32 MiB weight window must plan FullResident");
        assert_eq!(ladder_32.primary().unwrap().residency_mode, ResidencyMode::FullResident);
        assert_eq!(ladder_32.primary().unwrap().peak_total_vram_bytes, arena_vmm + 24 * MIB);
        assert!(
            !ladder_32
                .plans()
                .unwrap()
                .into_iter()
                .any(|p| matches!(p.residency_mode, ResidencyMode::FullDoubleBuffered { .. })),
            "32 MiB FullDoubleBuffered must NEVER be emitted below 24 MiB FullResident: {:?}",
            ladder_32
                .plans()
                .unwrap()
                .into_iter()
                .map(|p| (p.residency_mode, p.peak_total_vram_bytes))
                .collect::<Vec<_>>()
        );
        for pair in ladder_32.plans().unwrap().windows(2) {
            assert!(
                pair[0].peak_total_vram_bytes > pair[1].peak_total_vram_bytes,
                "PlanLadder at 32 MiB must be strictly decreasing: {} vs {}",
                pair[0].peak_total_vram_bytes,
                pair[1].peak_total_vram_bytes
            );
        }
        for plan in ladder_32.plans().unwrap() {
            verify_schedule(&graph, plan).expect("every rung in ladder must verify");
        }
    }

    /// Codex Counterexample #2 (`design/strassen-model-cutover.md`):
    /// - Weightless F32 `RmsNorm` over `[2048, 1024]` (`8 MiB` input + `8 MiB` output = `16 MiB`)
    ///   under a `4 MiB` grant MUST run as a real physically-tiled sequence whose allocated arena
    ///   (`plan.arena.total_arena_bytes`, `VmmReservation::ActivationArena`, and
    ///   `CpuRefBackend::allocated_arena_bytes()`) is `<= 4 MiB` AND whose output is bit-equal to
    ///   untiled eager `RmsNorm` (never allocating `16 MiB` under a `4 MiB` grant!).
    /// - Non-divisible row counts + multi-op `RmsNorm -> LayerNorm -> Linear -> SiluMul -> Elementwise`
    ///   likewise match untiled execution bit-for-bit.
    /// - Unstripeable ops (e.g. `Attention`) whose untiled arena exceeds the VRAM cap refuse
    ///   upfront with `PlanError::InfeasibleFloor` before preparation.
    #[test]
    fn test_codex_counterexample_2_real_physical_tiling_rms_norm_and_unstripeable_refusal() {
        use crate::exec::graph::CanonicalF32;

        const MIB: u64 = 1024 * 1024;
        let rows = 2048usize;
        let dim = 1024usize;
        let eps = 1e-5_f32;

        // 1. Exact Codex counterexample: weightless F32 RMSNorm over [2048, 1024] under 4 MiB cap.
        let mut gb = GraphBuilder::new();
        let x = gb.input("x", TensorDesc::contiguous(vec![rows, dim], DType::F32));
        let y = gb.rms_norm("rms_weightless", x, eps, None, PrecisionReq::strict_f32());
        gb.mark_output(y);
        let graph = gb.finish().expect("weightless RMSNorm graph");

        let budget_4m = HardwareBudget {
            usable_vram_bytes: 4 * MIB,
            vram_cap_bytes: Some(4 * MIB),
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 5.0,
        };
        let ladder = compile_plan_ladder(&graph, ExecTarget::CpuRef, &budget_4m)
            .expect("4 MiB grant must compile a physically-tiled 4-stripe plan");
        let plan = ladder.primary().expect("tiled plan");
        assert_eq!(plan.residency_mode, ResidencyMode::ActivationStriped { stripes: 4 });
        assert!(
            plan.arena.total_arena_bytes <= 4 * MIB,
            "tiled ArenaLayout must physically fit <= 4 MiB, got {} B",
            plan.arena.total_arena_bytes
        );
        assert!(
            plan.arena.vmm_window_bytes <= 4 * MIB && plan.peak_total_vram_bytes <= 4 * MIB,
            "tiled VMM window & peak VRAM must be <= 4 MiB"
        );
        assert!(
            plan.bytes_moved_per_step >= 16 * MIB,
            "tiled host/output IO accounting must record >= 16 MiB host<->device transfers"
        );
        let arena_res = plan
            .vmm_reservations
            .iter()
            .find(|r| r.role == VmmHandleRole::ActivationArena)
            .expect("ActivationArena reservation");
        assert!(arena_res.aligned_bytes <= 4 * MIB);

        // Execute physically-tiled schedule and compare bit-for-bit against untiled eager RMSNorm.
        let x_vals: Vec<f32> = (0..(rows * dim))
            .map(|i| (((i * 17 + 3) % 97) as f32 - 48.0) * 0.03125)
            .collect();
        let mut inputs = BTreeMap::new();
        inputs.insert(x, f32_to_bytes(&x_vals));

        let mut backend = CpuRefBackend::new();
        let output = execute_plan(&graph, plan, &mut backend, &inputs)
            .expect("physically-tiled execution must succeed");
        assert_eq!(output.allocations_during_run, 0);
        assert!(
            (backend.allocated_arena_bytes() as u64) <= 4 * MIB,
            "CpuRefBackend must physically allocate <= 4 MiB (NEVER 16 MiB!), got {} B",
            backend.allocated_arena_bytes()
        );

        let ones = vec![1.0_f32; dim];
        let eager = eager_rms_norm_f32(&x_vals, &ones, rows, dim, eps);
        assert_eq!(
            output.outputs[&y],
            f32_to_bytes(&eager),
            "physically-tiled RMSNorm output must be bit-equal to untiled eager reference"
        );

        // Under an impossible 2 MiB cap (< 4-stripe 4 MiB floor), refuse upfront before prepare.
        let budget_2m = HardwareBudget {
            usable_vram_bytes: 2 * MIB,
            vram_cap_bytes: Some(2 * MIB),
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 5.0,
        };
        let err_2m = compile_plan_ladder(&graph, ExecTarget::CpuRef, &budget_2m)
            .expect_err("2 MiB cap below 4-stripe 4 MiB floor must refuse upfront");
        assert!(matches!(err_2m, PlanError::InfeasibleFloor { .. }));

        // 2. Multi-op row-independent chain (RmsNorm -> LayerNorm -> Linear -> SiluMul -> Elementwise)
        //    with non-divisible row count (rows = 10, stripes = 4 -> tiles [3, 3, 3, 1]).
        let t_rows = 10usize;
        let t_dim = 4usize;
        let mut gb2 = GraphBuilder::new();
        let in_a = gb2.input("a", TensorDesc::contiguous(vec![t_rows, t_dim], DType::F32));
        let w_ln = WeightRef::new("pinned", "ln.w", (t_dim * 4) as u64, WeightEncoding::F32);
        let b_ln = WeightRef::new("pinned", "ln.b", (t_dim * 4) as u64, WeightEncoding::F32);
        let w_gate = WeightRef::new("pinned", "gate.w", (t_dim * t_dim * 4) as u64, WeightEncoding::F32);
        let w_up = WeightRef::new("pinned", "up.w", (t_dim * t_dim * 4) as u64, WeightEncoding::F32);
        let h_rms = gb2.rms_norm("rms", in_a, 1e-6, None, PrecisionReq::strict_f32());
        let h_ln = gb2.push_op(
            "ln",
            OpKind::LayerNorm {
                eps: CanonicalF32::new(1e-5),
                affine: true,
                weight: Some(w_ln),
                bias: Some(b_ln),
            },
            vec![h_rms],
            vec![(
                "ln_out".into(),
                TensorDesc::contiguous(vec![t_rows, t_dim], DType::F32),
            )],
            PrecisionReq::strict_f32(),
            &[],
            &[],
        )[0];
        let gate = gb2.linear("gate", h_ln, t_dim, t_dim, w_gate, None, PrecisionReq::strict_f32());
        let up = gb2.linear("up", h_ln, t_dim, t_dim, w_up, None, PrecisionReq::strict_f32());
        let swi = gb2.silu_mul("swi", gate, up, PrecisionReq::strict_f32());
        let out_add = gb2.push_op(
            "res_add",
            OpKind::Elementwise(ElementwiseOp::Add),
            vec![swi, in_a],
            vec![(
                "res_out".into(),
                TensorDesc::contiguous(vec![t_rows, t_dim], DType::F32),
            )],
            PrecisionReq::strict_f32(),
            &[],
            &[],
        )[0];
        gb2.mark_output(out_add);
        let g2 = gb2.finish().expect("multi-op stripeable graph");

        let untiled_ladder = compile_plan_ladder(
            &g2,
            ExecTarget::CpuRef,
            &HardwareBudget {
                usable_vram_bytes: 64 * MIB,
                vram_cap_bytes: None,
                pcie_h2d_gbps: 25.0,
                steps: 1,
                block_compute_ms_hint: 5.0,
            },
        )
        .unwrap();
        let mut be_untiled = CpuRefBackend::new();
        let mut be_tiled = CpuRefBackend::new();
        let ln_w = vec![1.1, 0.9, 1.2, 0.8];
        let ln_b = vec![0.05, -0.05, 0.1, -0.1];
        let g_w: Vec<f32> = (0..16).map(|i| ((i as f32) - 7.5) * 0.1).collect();
        let u_w: Vec<f32> = (0..16).map(|i| ((i as f32) - 5.0) * 0.08).collect();
        for be in [&mut be_untiled, &mut be_tiled] {
            be.insert_weight_f32("pinned", "ln.w", &ln_w);
            be.insert_weight_f32("pinned", "ln.b", &ln_b);
            be.insert_weight_f32("pinned", "gate.w", &g_w);
            be.insert_weight_f32("pinned", "up.w", &u_w);
        }
        let a_vals: Vec<f32> = (0..(t_rows * t_dim))
            .map(|i| ((i as f32) - 19.5) * 0.15)
            .collect();
        let in2 = BTreeMap::from([(in_a, f32_to_bytes(&a_vals))]);
        let untiled_out =
            execute_plan(&g2, untiled_ladder.primary().unwrap(), &mut be_untiled, &in2).unwrap();

        // Force a large-enough multi-op graph (> 4 MiB untiled) to exercise multi-op tiling!
        let big_rows = 2050usize; // non-divisible by 4 -> tiles [513, 513, 513, 511]
        let big_dim = 512usize;
        let mut gb3 = GraphBuilder::new();
        let bx = gb3.input("bx", TensorDesc::contiguous(vec![big_rows, big_dim], DType::F32));
        let b1 = gb3.rms_norm("b_rms", bx, 1e-6, None, PrecisionReq::strict_f32());
        let b2 = gb3.push_op(
            "b_ln",
            OpKind::LayerNorm {
                eps: CanonicalF32::new(1e-5),
                affine: false,
                weight: None,
                bias: None,
            },
            vec![b1],
            vec![(
                "b_ln_out".into(),
                TensorDesc::contiguous(vec![big_rows, big_dim], DType::F32),
            )],
            PrecisionReq::strict_f32(),
            &[],
            &[],
        )[0];
        let b3 = gb3.silu_mul("b_swi", b1, b2, PrecisionReq::strict_f32());
        let b4 = gb3.push_op(
            "b_add",
            OpKind::Elementwise(ElementwiseOp::Add),
            vec![b3, bx],
            vec![(
                "b_out".into(),
                TensorDesc::contiguous(vec![big_rows, big_dim], DType::F32),
            )],
            PrecisionReq::strict_f32(),
            &[],
            &[],
        )[0];
        gb3.mark_output(b4);
        let g3 = gb3.finish().unwrap();
        let big_untiled = compile_plan_ladder(
            &g3,
            ExecTarget::CpuRef,
            &HardwareBudget {
                usable_vram_bytes: 64 * MIB,
                vram_cap_bytes: None,
                pcie_h2d_gbps: 25.0,
                steps: 1,
                block_compute_ms_hint: 5.0,
            },
        )
        .unwrap();
        let tiled_tier = big_untiled
            .plans()
            .unwrap()
            .into_iter()
            .find(|p| matches!(p.residency_mode, ResidencyMode::ActivationStriped { stripes: 4 }))
            .expect("multi-op > 8 MiB arena must offer a 4-stripe physically-tiled rung");
        assert!(tiled_tier.arena.total_arena_bytes < big_untiled.primary().unwrap().arena.total_arena_bytes);
        let b_vals: Vec<f32> = (0..(big_rows * big_dim))
            .map(|i| (((i * 13 + 7) % 61) as f32 - 30.0) * 0.05)
            .collect();
        let in3 = BTreeMap::from([(bx, f32_to_bytes(&b_vals))]);
        let mut be3_u = CpuRefBackend::new();
        let mut be3_t = CpuRefBackend::new();
        let out3_u = execute_plan(&g3, &big_untiled.primary().unwrap(), &mut be3_u, &in3).unwrap();
        let out3_t = execute_plan(&g3, tiled_tier, &mut be3_t, &in3).unwrap();
        assert_eq!(out3_t.outputs[&b4], out3_u.outputs[&b4]);
        assert!(be3_t.allocated_arena_bytes() < be3_u.allocated_arena_bytes());
        assert!(!untiled_out.outputs[&out_add].is_empty());

        // 3. Unstripeable op (Attention) whose untiled arena exceeds the VRAM cap MUST refuse
        //    upfront with `PlanError::InfeasibleFloor` (never emit a fake divided estimate!).
        let mut gb_attn = GraphBuilder::new();
        let q = gb_attn.input("q", TensorDesc::contiguous(vec![1, 512, 8, 128], DType::F32));
        let k = gb_attn.input("k", TensorDesc::contiguous(vec![1, 512, 8, 128], DType::F32));
        let v = gb_attn.input("v", TensorDesc::contiguous(vec![1, 512, 8, 128], DType::F32));
        let attn_out = gb_attn.attention(
            "dense_attn",
            q,
            k,
            v,
            AttentionParams {
                heads: 8,
                kv_heads: 8,
                head_dim: 128,
                mask: AttentionMask::Dense,
                scale: None,
            },
            PrecisionReq::exact_dense(),
            &[],
            &[],
        );
        gb_attn.mark_output(attn_out);
        let g_attn = gb_attn.finish().unwrap();
        assert!(!g_attn.is_stripeable);
        let err_attn = compile_plan_ladder(&g_attn, ExecTarget::CpuRef, &budget_4m)
            .expect_err("unstripeable Attention exceeding 4 MiB cap must refuse upfront");
        assert!(matches!(err_attn, PlanError::InfeasibleFloor { .. }));
    }

    /// Codex Counterexample #3 (`design/strassen-model-cutover.md`):
    /// Complete descriptor & backing integrity checks in `verify_schedule` (all 5 negative-control
    /// mutants rejected BEFORE `backend.prepare()`, plus 1 passing control):
    /// 1. Shorten one `VmmReservation` (`ActivationArena` & `RingSlot`) -> `BackingOutOfBounds`
    /// 2. Swap two same-size weight keys -> `WeightBindingMismatch`
    /// 3. Substitute the kernel -> `UnapprovedKernel`
    /// 4. Change a slot generation (both stale single-op & shifted whole-slot) -> generation error
    /// 5. Omit a required operation while preserving the exact same event count -> `MissingGraphNode`
    #[test]
    fn test_codex_counterexample_3_wrong_descriptor_all_five_mutants_rejected_before_prepare() {
        const MIB: u64 = 1024 * 1024;
        // Build a 2-block graph where both blocks have identical weight byte size (4 MiB) so
        // swapping two same-size weight keys preserves every byte count and event count.
        let mut gb = GraphBuilder::new();
        let x = gb.input("x", TensorDesc::contiguous(vec![2, 4], DType::F32));
        let w0 = WeightRef::new("stage_slot", "blk0.weight", 4 * 4 * 4, WeightEncoding::F32);
        let w1 = WeightRef::new("stage_slot", "blk1.weight", 4 * 4 * 4, WeightEncoding::F32);

        gb.weight_h2d("h2d_0", w0.clone(), SlotId(0));
        let h0 = gb.rms_norm("norm0", x, 1e-6, None, PrecisionReq::strict_f32());
        let h1 = gb.linear("lin0", h0, 4, 4, w0, None, PrecisionReq::strict_f32());
        gb.weight_h2d("h2d_1", w1.clone(), SlotId(0));
        let h2 = gb.linear("lin1", h1, 4, 4, w1, None, PrecisionReq::strict_f32());
        gb.mark_output(h2);
        let graph = gb.finish().expect("control graph");

        let budget = HardwareBudget {
            usable_vram_bytes: 64 * MIB,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 5.0,
        };
        let ladder = compile_plan_ladder(&graph, ExecTarget::CpuRef, &budget).unwrap();
        let base_plan = ladder.primary().unwrap().clone();

        let make_backend = || {
            let mut be = CpuRefBackend::new();
            be.insert_weight_f32("stage_slot", "blk0.weight", &[1.0; 16]);
            be.insert_weight_f32("stage_slot", "blk1.weight", &[0.5; 16]);
            be
        };
        let inputs = BTreeMap::from([(x, f32_to_bytes(&[1.0; 8]))]);

        // Control: unmodified plan passes verification AND executes cleanly.
        let control_receipt = verify_schedule(&graph, &base_plan).expect("control must verify");
        let mut be_ctrl = make_backend();
        let ctrl_out = execute_plan(&graph, &base_plan, &mut be_ctrl, &inputs)
            .expect("control must execute");
        assert_eq!(be_ctrl.prepare_count(), 1);
        assert_eq!(ctrl_out.allocations_during_run, 0);

        // Mutant 1: shorten one VmmReservation (both partial truncation 4 MiB -> 2 MiB AND removal).
        let mut gb_4m = GraphBuilder::new();
        let big_x = gb_4m.input("x", TensorDesc::contiguous(vec![512, 1024], DType::F32)); // 2 MiB
        let big_y = gb_4m.rms_norm("rms_big", big_x, 1e-6, None, PrecisionReq::strict_f32()); // +2 MiB = 4 MiB
        gb_4m.mark_output(big_y);
        let g_4m = gb_4m.finish().unwrap();
        let plan_4m = compile_plan_ladder(&g_4m, ExecTarget::CpuRef, &budget)
            .unwrap()
            .primary()
            .unwrap()
            .clone();
        verify_schedule(&g_4m, &plan_4m).expect("4 MiB control passes");
        let mut m1_short = plan_4m.clone();
        let arena_res = m1_short
            .vmm_reservations
            .iter_mut()
            .find(|r| r.role == VmmHandleRole::ActivationArena)
            .expect("has ActivationArena");
        assert_eq!(arena_res.aligned_bytes, 4 * MIB);
        arena_res.aligned_bytes = 2 * MIB; // Valid 2 MiB alignment, but shortened below 4 MiB slices!
        let mut be_m1s = CpuRefBackend::new();
        let in_4m = BTreeMap::from([(big_x, vec![0u8; (2 * MIB) as usize])]);
        let err_m1s = execute_plan(&g_4m, &m1_short, &mut be_m1s, &in_4m)
            .expect_err("shortening ActivationArena from 4 MiB to 2 MiB must fail before prepare");
        assert_eq!(be_m1s.prepare_count(), 0, "must fail BEFORE prepare()");
        assert!(matches!(
            err_m1s,
            ExecError::CheckFailed(CheckError::BackingOutOfBounds {
                required_bytes,
                reservation_bytes,
                ..
            }) if required_bytes == 4 * MIB && reservation_bytes == 2 * MIB
        ));

        let mut m1_ring = base_plan.clone();
        m1_ring
            .vmm_reservations
            .retain(|r| !matches!(r.role, VmmHandleRole::RingSlot(_)));
        let mut be_m1r = make_backend();
        let err_m1r = execute_plan(&graph, &m1_ring, &mut be_m1r, &inputs)
            .expect_err("shortened/missing RingSlot reservation must fail before prepare");
        assert_eq!(be_m1r.prepare_count(), 0, "must fail BEFORE prepare()");
        assert!(matches!(
            err_m1r,
            ExecError::CheckFailed(CheckError::BackingOutOfBounds { .. })
        ));

        // Mutant 2: swap two same-size weight keys (`blk0.weight` <-> `blk1.weight`).
        let mut m2 = base_plan.clone();
        let h2d_positions: Vec<usize> = m2
            .schedule
            .iter()
            .enumerate()
            .filter_map(|(i, op)| matches!(op, ScheduleOp::WeightH2D { .. }).then_some(i))
            .collect();
        assert_eq!(h2d_positions.len(), 2);
        let w_first = match &m2.schedule[h2d_positions[0]] {
            ScheduleOp::WeightH2D { weights, .. } => weights.clone(),
            _ => unreachable!(),
        };
        let w_second = match &m2.schedule[h2d_positions[1]] {
            ScheduleOp::WeightH2D { weights, .. } => weights.clone(),
            _ => unreachable!(),
        };
        if let ScheduleOp::WeightH2D { weights, .. } = &mut m2.schedule[h2d_positions[0]] {
            *weights = w_second;
        }
        if let ScheduleOp::WeightH2D { weights, .. } = &mut m2.schedule[h2d_positions[1]] {
            *weights = w_first;
        }
        let mut be_m2 = make_backend();
        let err_m2 = execute_plan(&graph, &m2, &mut be_m2, &inputs)
            .expect_err("swapping two same-size weight keys must fail before prepare");
        assert_eq!(be_m2.prepare_count(), 0, "must fail BEFORE prepare()");
        assert!(matches!(
            err_m2,
            ExecError::CheckFailed(CheckError::WeightBindingMismatch { .. })
        ));

        // Mutant 3: substitute the kernel (in BOTH schedule ComputeNode AND arena.kernel_choices!).
        let mut m3 = base_plan.clone();
        let first_compute_node = m3
            .schedule
            .iter_mut()
            .find_map(|op| match op {
                ScheduleOp::ComputeNode {
                    node_id, kernel_id, ..
                } => Some((*node_id, kernel_id)),
                _ => None,
            })
            .expect("has ComputeNode");
        *first_compute_node.1 = "unapproved_fast_math_kernel".to_owned();
        m3.arena.kernel_choices[first_compute_node.0.index()].kernel_id =
            "unapproved_fast_math_kernel".to_owned();
        let mut be_m3 = make_backend();
        let err_m3 = execute_plan(&graph, &m3, &mut be_m3, &inputs)
            .expect_err("substituting an unapproved kernel must fail before prepare");
        assert_eq!(be_m3.prepare_count(), 0, "must fail BEFORE prepare()");
        assert!(matches!(
            err_m3,
            ExecError::CheckFailed(CheckError::UnapprovedKernel { .. })
        ));

        // Mutant 4: change a slot generation across every op referencing SlotId(0) (shifting 1->2, 2->3).
        let mut m4 = base_plan.clone();
        for op in &mut m4.schedule {
            match op {
                ScheduleOp::WeightH2D { slot, .. }
                | ScheduleOp::SignalCopyReady { slot, .. }
                | ScheduleOp::WaitCopyReady { slot, .. }
                | ScheduleOp::SignalCopyFree { slot, .. }
                | ScheduleOp::WaitCopyFree { slot, .. } => {
                    slot.generation += 1;
                }
                ScheduleOp::ComputeNode {
                    weight_slot: Some(slot),
                    ..
                } => {
                    slot.generation += 1;
                }
                _ => {}
            }
        }
        let mut be_m4 = make_backend();
        let err_m4 = execute_plan(&graph, &m4, &mut be_m4, &inputs)
            .expect_err("changing a slot generation must fail before prepare");
        assert_eq!(be_m4.prepare_count(), 0, "must fail BEFORE prepare()");
        assert!(matches!(
            err_m4,
            ExecError::CheckFailed(
                CheckError::NonMonotonicSlotGeneration { .. }
                    | CheckError::StaleSlotGeneration { .. }
            )
        ));

        // Mutant 5: omit a required operation (`norm0`) while preserving the exact same event count
        // (and even re-pointing `lin0` to read `x` so dataflow would still define `h2`).
        let mut m5 = base_plan.clone();
        let norm_node_id = graph
            .nodes
            .iter()
            .find(|n| matches!(n.op, OpKind::RmsNorm { .. }))
            .expect("has RmsNorm")
            .id;
        let orig_event_ops = m5
            .schedule
            .iter()
            .filter(|op| {
                matches!(
                    op,
                    ScheduleOp::SignalCopyReady { .. }
                        | ScheduleOp::WaitCopyReady { .. }
                        | ScheduleOp::SignalCopyFree { .. }
                        | ScheduleOp::WaitCopyFree { .. }
                )
            })
            .count();
        m5.schedule.retain(|op| {
            !matches!(op, ScheduleOp::ComputeNode { node_id, .. } if *node_id == norm_node_id)
        });
        let mutated_event_ops = m5
            .schedule
            .iter()
            .filter(|op| {
                matches!(
                    op,
                    ScheduleOp::SignalCopyReady { .. }
                        | ScheduleOp::WaitCopyReady { .. }
                        | ScheduleOp::SignalCopyFree { .. }
                        | ScheduleOp::WaitCopyFree { .. }
                )
            })
            .count();
        assert_eq!(
            orig_event_ops, mutated_event_ops,
            "mutant 5 preserves exact event count ({} verified events)",
            control_receipt.events_verified
        );
        let mut be_m5 = make_backend();
        let err_m5 = execute_plan(&graph, &m5, &mut be_m5, &inputs)
            .expect_err("omitting a required op with same event count must fail before prepare");
        assert_eq!(be_m5.prepare_count(), 0, "must fail BEFORE prepare()");
        assert!(matches!(
            err_m5,
            ExecError::CheckFailed(
                CheckError::MissingGraphNode { .. } | CheckError::ReadBeforeDef { .. }
            )
        ));

        // Also test omitting a required side-effect/leaf node with zero downstream readers while
        // keeping graph output defined and event count identical -> strictly `MissingGraphNode`!
        let mut gb_leaf = GraphBuilder::new();
        let lx = gb_leaf.input("x", TensorDesc::contiguous(vec![2, 4], DType::F32));
        let _unused = gb_leaf.rms_norm("required_norm", lx, 1e-6, None, PrecisionReq::strict_f32());
        let ly = gb_leaf.rms_norm("output_norm", lx, 1e-6, None, PrecisionReq::strict_f32());
        gb_leaf.mark_output(ly);
        let g_leaf = gb_leaf.finish().unwrap();
        let leaf_plan = compile_plan_ladder(&g_leaf, ExecTarget::CpuRef, &budget)
            .unwrap()
            .primary()
            .unwrap()
            .clone();
        verify_schedule(&g_leaf, &leaf_plan).expect("leaf control passes");
        let mut m5_leaf = leaf_plan.clone();
        m5_leaf.schedule.retain(|op| {
            !matches!(op, ScheduleOp::ComputeNode { node_id, .. } if *node_id == NodeId(0))
        });
        let err_m5_leaf = verify_schedule(&g_leaf, &m5_leaf)
            .expect_err("omitting required op must fail with MissingGraphNode");
        assert_eq!(
            err_m5_leaf,
            CheckError::MissingGraphNode { node_id: NodeId(0) }
        );
    }

    /// Both CPU backends run `GeluErf` in the exact erf form; the reference backend used the tanh
    /// approximation, off by up to 4.7e-4 near x = -2.7. References are x * Phi(x) in f64.
    #[test]
    fn cpu_ref_gelu_erf_matches_the_exact_erf_form() {
        use crate::author::{MemoryWeightResolver, Net};
        let cases: [(f32, f64); 6] = [
            (1.0, 0.841_344_746_068_542_9),
            (-1.0, -0.158_655_253_931_457_07),
            (-2.7, -0.009_360_829_268_209_82),
            (2.0, 1.954_499_736_103_641_6),
            (-0.5, -0.154_268_769_362_993_44),
            (4.0, 3.999_873_315_032_667_5),
        ];
        let desc = TensorDesc::contiguous(vec![cases.len()], DType::F32);
        let graph = Net::record(&[("x", desc)], &MemoryWeightResolver::new(), |net, x| {
            net.gelu_erf(x[0])
        })
        .unwrap();
        let budget = HardwareBudget {
            usable_vram_bytes: 1 << 30,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 1.0,
        };
        let ladder = compile_plan_ladder(&graph, ExecTarget::CpuRef, &budget).unwrap();
        let xs: Vec<f32> = cases.iter().map(|c| c.0).collect();
        let inputs = BTreeMap::from([(graph.inputs[0], f32_to_bytes(&xs))]);
        let plan = ladder.primary().unwrap();
        let cpu_ref = execute_plan(&graph, plan, &mut CpuRefBackend::new(), &inputs).unwrap();
        let mut live = crate::exec::LiveExecBackend::new(crate::Engine::cpu(crate::SmArch::Sm120));
        let live = execute_plan(&graph, plan, &mut live, &inputs).unwrap();
        for out in [cpu_ref, live] {
            let got = &out.outputs[&graph.outputs[0]];
            for (i, (x, want)) in cases.iter().enumerate() {
                let y = f32::from_le_bytes(got[4 * i..4 * i + 4].try_into().unwrap());
                assert!(
                    (f64::from(y) - want).abs() < 1e-6,
                    "GELU({x}) = {y}, want {want}"
                );
            }
        }
    }

    #[test]
    fn every_allocation_that_lacks_room_releases_idle_tensors() {
        // Each of a plan's two 64-byte allocations fails in turn, beside idle tensors of 64 bytes.
        let run = |idle: &mut Vec<u64>, wanted: usize, memory: Memory| {
            let all = idle.len();
            attempt_releasing(
                idle,
                |idle| match all - idle.len() {
                    freed if freed < wanted => Err(ExecError::OutOfMemory {
                        location: format!("allocation {freed}"),
                        requested_bytes: 100,
                        available_bytes: 36,
                        short: Shortage::of(memory, ShortAt::Step),
                    }),
                    freed => Ok(freed),
                },
                |idle, lacked| {
                    assert_eq!(lacked, (100, 36));
                    idle.pop().unwrap_or(0)
                },
            )
        };
        let mut idle = vec![64; 3];
        assert!(matches!(run(&mut idle, 2, Memory::Ram), Err(ExecError::OutOfMemory { .. })));
        assert_eq!(idle.len(), 3, "none leaves the GPU for RAM that ran short");
        assert_eq!(run(&mut idle, 2, Memory::Gpu), Ok(2));
        assert_eq!(idle.len(), 1, "no more leave than were needed");
        assert!(matches!(run(&mut idle, 2, Memory::Gpu), Err(ExecError::OutOfMemory { .. })));
        assert!(idle.is_empty());
    }

    #[derive(Default)]
    struct CaptureProbeBackend {
        inner: CpuRefBackend,
        captures: usize,
        eager_runs: usize,
        /// Its first try lacks memory on the GPU, and each one while RAM stays for the copies lacks RAM.
        lacks: bool,
        ram_stays: bool,
    }

    impl ExecBackend for CaptureProbeBackend {
        fn target(&self) -> ExecTarget {
            self.inner.target()
        }
        fn prepare(&mut self, graph: &OpGraph, plan: &CompiledPlan) -> Result<(), ExecError> {
            self.inner.prepare(graph, plan)
        }
        fn allocations_since_ready(&self) -> u64 {
            self.inner.allocations_since_ready()
        }
        fn write_input(&mut self, slice: &ArenaSlice, bytes: &[u8]) -> Result<(), ExecError> {
            self.inner.write_input(slice, bytes)
        }
        fn read_output(&self, slice: &ArenaSlice) -> Result<Vec<u8>, ExecError> {
            self.inner.read_output(slice)
        }
        fn weight_h2d(
            &mut self,
            slot: SlotRef,
            weights: &[WeightRef],
            inputs: &[(ValId, u64)],
            bytes: u64,
        ) -> Result<(), ExecError> {
            self.inner.weight_h2d(slot, weights, inputs, bytes)
        }
        fn signal_copy_ready(&mut self, event: EventId, slot: SlotRef) -> Result<(), ExecError> {
            self.inner.signal_copy_ready(event, slot)
        }
        fn wait_copy_ready(&mut self, event: EventId, slot: SlotRef) -> Result<(), ExecError> {
            self.inner.wait_copy_ready(event, slot)
        }
        fn execute_node(
            &mut self,
            node: &OpNode,
            kernel_id: &str,
            input_descs: &[&TensorDesc],
            input_slices: &[(ValId, ArenaSlice)],
            output_descs: &[&TensorDesc],
            output_slices: &[(ValId, ArenaSlice)],
            workspace_slice: Option<&ArenaSlice>,
            weight_slot: Option<SlotRef>,
        ) -> Result<(), ExecError> {
            self.inner.execute_node(
                node,
                kernel_id,
                input_descs,
                input_slices,
                output_descs,
                output_slices,
                workspace_slice,
                weight_slot,
            )
        }
        fn signal_copy_free(&mut self, event: EventId, slot: SlotRef) -> Result<(), ExecError> {
            self.inner.signal_copy_free(event, slot)
        }
        fn wait_copy_free(&mut self, event: EventId, slot: SlotRef) -> Result<(), ExecError> {
            self.inner.wait_copy_free(event, slot)
        }
        fn terminal_join(&mut self, drain_events: &[EventId]) -> Result<(), ExecError> {
            self.inner.terminal_join(drain_events)
        }
        fn drain_and_release_ephemeral(&mut self) {
            self.ram_stays = false;
            self.inner.drain_and_release_ephemeral();
        }
        fn drain_for_another_try(&mut self) {
            self.drain_and_release_ephemeral();
            self.ram_stays = true;
        }
        fn release_idle(
            &mut self,
            _: &OpGraph,
            _: &CompiledPlan,
            _: u64,
            _: (u64, u64),
            _: &BTreeSet<u64>,
            _: Stays,
        ) -> u64 {
            1
        }
        fn execute_bound_plan(
            &mut self,
            graph: &OpGraph,
            plan: &CompiledPlan,
            inputs: &BTreeMap<ValId, ExecInput<'_>>,
            output_bindings: &BTreeMap<ValId, ExecOutputBinding>,
            build_ordered: bool,
            allow_graph_capture: bool,
        ) -> Result<BoundExecOutput, ExecError> {
            if allow_graph_capture {
                self.captures += 1;
            } else {
                self.eager_runs += 1;
            }
            let memory = if self.ram_stays { Memory::Ram } else { Memory::Gpu };
            if self.lacks && (self.ram_stays || self.eager_runs == 1) {
                let short = Shortage::of(memory, ShortAt::Step);
                return Err(ExecError::OutOfMemory { location: TRAVELLING.into(), requested_bytes: 2, available_bytes: 1, short });
            }
            execute_plan_inner(graph, plan, self, inputs, output_bindings, build_ordered)
        }
    }

    #[test]
    fn ram_that_stayed_for_the_copies_goes_back_before_a_step_is_refused_for_want_of_it() {
        let mut gb = GraphBuilder::new();
        let x = gb.input("x", TensorDesc::contiguous(vec![1, 4], DType::F32));
        let y = gb.rms_norm("norm", x, 1e-6, None, PrecisionReq::strict_f32());
        gb.mark_output(y);
        let graph = gb.finish().unwrap();
        let budget = HardwareBudget {
            usable_vram_bytes: 64 << 20,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 1.0,
        };
        let ladder = compile_plan_ladder(&graph, ExecTarget::CpuRef, &budget).unwrap();
        let mut probe = CaptureProbeBackend { lacks: true, ..Default::default() };
        let inputs = BTreeMap::from([(x, f32_to_bytes(&[1.0, 2.0, 3.0, 4.0]))]);
        let (_, receipt) = OomStepDownRunner::run(&graph, &ladder, &mut probe, &inputs).unwrap();
        assert_eq!((probe.eager_runs, receipt.step_downs), (3, 0));
    }

    #[test]
    fn oom_step_down_runner_defaults_to_eager_and_requires_explicit_capture_opt_in() {
        // L1 regression test: legacy `OomStepDownRunner::run` MUST default to eager
        // (`allow_graph_capture == false`, `captures == 0`), while `run_with_graph_capture(..., true)`
        // and `run_with_bindings(...)` opt into capture explicitly.
        let mut gb = GraphBuilder::new();
        let x = gb.input("x", TensorDesc::contiguous(vec![1, 4], DType::F32));
        let y = gb.rms_norm("norm", x, 1e-6, None, PrecisionReq::strict_f32());
        gb.mark_output(y);
        let graph = gb.finish().unwrap();
        let budget = HardwareBudget {
            usable_vram_bytes: 64 << 20,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 1.0,
        };
        let ladder = compile_plan_ladder(&graph, ExecTarget::CpuRef, &budget).unwrap();
        let host_in = f32_to_bytes(&[1.0, 2.0, 3.0, 4.0]);
        let inputs = BTreeMap::from([(x, host_in.clone())]);

        let mut probe = CaptureProbeBackend::default();
        assert!(!OomStepDownRunner::default().allow_graph_capture);
        OomStepDownRunner::run(&graph, &ladder, &mut probe, &inputs).unwrap();
        assert_eq!(probe.captures, 0, "OomStepDownRunner::run must default to eager");
        assert_eq!(probe.eager_runs, 1);

        OomStepDownRunner::run_with_graph_capture(&graph, &ladder, &mut probe, &inputs, true)
            .unwrap();
        assert_eq!(probe.captures, 1);

        let bound_in = BTreeMap::from([(x, ExecInput::Host(host_in.as_slice()))]);
        OomStepDownRunner::run_with_bindings(&graph, &ladder, &mut probe, &bound_in, &BTreeMap::new())
            .unwrap();
        assert_eq!(probe.captures, 2, "run_with_bindings must opt into capture");
    }

    #[test]
    fn compiled_plan_cache_hits_invalidates_on_shape_world_size_sparse_and_evicts_lru() {
        use crate::exec::ulysses::UlyssesRankConfig;

        let build_attn_graph = |seq: usize, ws: usize, sparse: bool| {
            let mut gb = GraphBuilder::new();
            gb.set_ulysses_rank(UlyssesRankConfig::new(0, ws).unwrap());
            let heads = 56usize;
            let hd = 64usize;
            let d = TensorDesc::contiguous(vec![1, seq / ws, heads, hd], DType::Bf16);
            let (q, k, v) = (gb.input("q", d.clone()), gb.input("k", d.clone()), gb.input("v", d));
            let mask = if sparse {
                AttentionMask::sol_block_sparse(128, 1.0)
            } else {
                AttentionMask::Dense
            };
            let prec = if sparse {
                PrecisionReq::exact_dense()
                    .with_sparsity(SparsityMask::DENSE.union(SparsityMask::BLOCK_SPARSE))
            } else {
                PrecisionReq::exact_dense()
            };
            let o = if ws > 1 {
                gb.attention_sequence_parallel(
                    "sp_attn",
                    q,
                    k,
                    v,
                    AttentionParams {
                        heads,
                        kv_heads: heads,
                        head_dim: hd,
                        mask,
                        scale: None,
                    },
                    prec,
                    &[],
                    &[],
                )
            } else {
                gb.attention(
                    "attn",
                    q,
                    k,
                    v,
                    AttentionParams {
                        heads,
                        kv_heads: heads,
                        head_dim: hd,
                        mask,
                        scale: None,
                    },
                    prec,
                    &[],
                    &[],
                )
            };
            gb.mark_output(o);
            gb.finish().unwrap()
        };

        let budget_80g = HardwareBudget {
            usable_vram_bytes: 80 << 30,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 8,
            block_compute_ms_hint: 1.0,
        };
        let budget_24g = HardwareBudget {
            usable_vram_bytes: 24 << 30,
            ..budget_80g
        };

        let g_dense_w4 = build_attn_graph(256, 4, false);
        let g_sparse_w4 = build_attn_graph(256, 4, true);
        let g_dense_w4_long = build_attn_graph(512, 4, false);
        let g_dense_w8 = build_attn_graph(256, 8, false);

        let k_dense_w4 = CompiledPlanKey::from_graph(&g_dense_w4, ExecTarget::CpuRef, &budget_80g);
        let k_sparse_w4 = CompiledPlanKey::from_graph(&g_sparse_w4, ExecTarget::CpuRef, &budget_80g);
        let k_long_w4 =
            CompiledPlanKey::from_graph(&g_dense_w4_long, ExecTarget::CpuRef, &budget_80g);
        let k_dense_w8 = CompiledPlanKey::from_graph(&g_dense_w8, ExecTarget::CpuRef, &budget_80g);
        let k_dense_w4_24g =
            CompiledPlanKey::from_graph(&g_dense_w4, ExecTarget::CpuRef, &budget_24g);

        assert_ne!(k_dense_w4, k_sparse_w4, "dense vs sparse must produce distinct cache keys");
        assert_ne!(
            k_dense_w4.attention_policy_digest, k_sparse_w4.attention_policy_digest,
            "dense vs sparse attention_policy_digest must differ"
        );
        assert_ne!(k_dense_w4, k_long_w4, "seq_len change must invalidate cache key");
        assert_ne!(k_dense_w4, k_dense_w8, "world_size change must invalidate cache key");
        assert_ne!(k_dense_w4.world_size, k_dense_w8.world_size);
        assert_ne!(k_dense_w4, k_dense_w4_24g, "mem_budget_class change must invalidate cache key");

        // Bounded capacity = 2 LRU cache: compile dense + sparse, verify warm hit returns exact
        // Arc without recompiling, then verify LRU eviction keeps the most recently used entry.
        let mut cache = CompiledPlanCache::new(2);
        let mut compile_calls = 0usize;
        let compile_primary = |g: &OpGraph, b: &HardwareBudget, calls: &mut usize| {
            *calls += 1;
            compile_plan_ladder(g, ExecTarget::CpuRef, b)
                .map(|l| l.primary().unwrap().clone())
        };

        let (p_dense_1, hit1) = cache
            .get_or_compile(k_dense_w4, || compile_primary(&g_dense_w4, &budget_80g, &mut compile_calls))
            .unwrap();
        assert!(!hit1);
        assert_eq!(compile_calls, 1);

        let (p_sparse_1, hit2) = cache
            .get_or_compile(k_sparse_w4, || compile_primary(&g_sparse_w4, &budget_80g, &mut compile_calls))
            .unwrap();
        assert!(!hit2);
        assert_eq!(compile_calls, 2);

        // Warm hit on dense promotes `k_dense_w4` to MRU (making `k_sparse_w4` LRU).
        let (p_dense_2, hit3) = cache
            .get_or_compile(k_dense_w4, || unreachable!("warm dense hit must not recompile"))
            .unwrap();
        assert!(hit3);
        assert!(Arc::ptr_eq(&p_dense_1, &p_dense_2));
        assert_eq!(compile_calls, 2);

        // Inserting a 3rd distinct key (`seq_len = 512`) must evict LRU (`k_sparse_w4`), keeping
        // `k_dense_w4` warm and capping `len() == 2`.
        let (_p_long, hit4) = cache
            .get_or_compile(k_long_w4, || compile_primary(&g_dense_w4_long, &budget_80g, &mut compile_calls))
            .unwrap();
        assert!(!hit4);
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.stats().evictions, 1);
        assert!(cache.get(&k_dense_w4).is_some(), "MRU dense plan must survive LRU eviction");
        assert!(
            cache.get(&k_sparse_w4).is_none(),
            "LRU sparse plan must be evicted when capacity=2 is exceeded"
        );
        assert!(Arc::strong_count(&p_sparse_1) == 1);
    }
}
