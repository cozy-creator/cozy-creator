//! Checked schedule executor, CPU reference backend, hybrid OOM-catch step-down runner,
//! and the `1P` proof suite (`strassen::exec::executor`, D0/D1/D17).
//!
//! Invariants enforced on every run:
//! 1. [`execute_plan`] ALWAYS runs [`verify_schedule`] before executing a single op.
//! 2. Zero unplanned device allocations are allowed between `Ready` (after [`ExecBackend::prepare`])
//!    and `TerminalJoin` (asserted via [`ExecBackend::allocations_since_ready`]).
//! 3. [`OomStepDownRunner`] executes tier 0 (fastest optimistic plan) first; ONLY on
//!    [`ExecError::OutOfMemory`] does it drain ephemeral state via
//!    [`ExecBackend::drain_and_release_ephemeral`] and step down to the next lower-VRAM tier in
//!    the [`PlanLadder`]. Correctness, verification, and unplanned-allocation errors fail fast.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::exec::check::{CheckError, CheckReceipt, verify_schedule};
use crate::exec::graph::{
    DType, ElementwiseOp, NodeId, OpGraph, OpKind, OpNode, SlotId, TensorDesc, ValId, WeightRef,
};
use crate::exec::kernels::ExecTarget;
use crate::exec::planner::{
    ArenaSlice, CompiledPlan, EventId, PlanLadder, ResidencyMode, ScheduleOp, SlotRef,
};
use crate::toolkit::diffusion::{bf16_bits_to_f32, f32_to_bf16_bits};

/// Typed execution failure surface.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ExecError {
    #[error("schedule verification failed before execution: {0}")]
    CheckFailed(#[from] CheckError),
    #[error(
        "out of memory at {location}: requested {requested_bytes} B, available {available_bytes} B"
    )]
    OutOfMemory {
        location: String,
        requested_bytes: u64,
        available_bytes: u64,
    },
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
    #[error("all {attempted} plan ladder tier(s) exhausted after OOM; last error: {last_error}")]
    LadderExhausted {
        attempted: usize,
        last_error: String,
    },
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

    /// Provision static arena, pinned weights, and staging/ring slot backing (`Preparing -> Ready`).
    /// May return [`ExecError::OutOfMemory`] if the plan's footprint exceeds live headroom.
    fn prepare(&mut self, graph: &OpGraph, plan: &CompiledPlan) -> Result<(), ExecError>;

    /// Count of device/arena allocations performed since the `Ready` boundary.
    fn allocations_since_ready(&self) -> u64;

    /// Copy an external graph input into its planned arena slice.
    fn write_input(&mut self, slice: &ArenaSlice, bytes: &[u8]) -> Result<(), ExecError>;

    /// Copy an output tensor's bytes out of its planned arena slice after `TerminalJoin`.
    fn read_output(&self, slice: &ArenaSlice) -> Result<Vec<u8>, ExecError>;

    /// Execute an async H2D weight transfer into a pre-allocated staging/ring slot.
    fn weight_h2d(
        &mut self,
        slot: SlotRef,
        weights: &[WeightRef],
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
}

/// Execute a single [`CompiledPlan`] after verifying its two-stream schedule, asserting zero
/// unplanned allocations between `Ready` and `TerminalJoin`.
pub fn execute_plan<B: ExecBackend>(
    graph: &OpGraph,
    plan: &CompiledPlan,
    backend: &mut B,
    inputs: &BTreeMap<ValId, Vec<u8>>,
) -> Result<ExecOutput, ExecError> {
    // 1. Always verify schedule safety before touching backend resources.
    let check_receipt = verify_schedule(graph, plan)?;

    // 2. Validate required graph inputs upfront before prepare.
    for &inp_val in &graph.inputs {
        let Some(bytes) = inputs.get(&inp_val) else {
            return Err(ExecError::MissingInput(inp_val));
        };
        let slice = plan.arena.value_slices.get(&inp_val).ok_or_else(|| {
            ExecError::Backend {
                context: format!("input {inp_val}"),
                detail: "missing planned arena slice".to_owned(),
            }
        })?;
        let expected = usize::try_from(slice.len).map_err(|_| ExecError::Backend {
            context: format!("input {inp_val}"),
            detail: "slice length exceeds usize".to_owned(),
        })?;
        if bytes.len() != expected {
            return Err(ExecError::ByteLengthMismatch {
                context: format!("input {inp_val}"),
                expected,
                actual: bytes.len(),
            });
        }
    }

    // 3. Provision physical backing (`Preparing -> Ready`).
    backend.prepare(graph, plan)?;

    // 4. Upload external inputs into their planned slices.
    for &inp_val in &graph.inputs {
        let bytes = &inputs[&inp_val];
        let slice = &plan.arena.value_slices[&inp_val];
        backend.write_input(slice, bytes)?;
    }

    // 5. Run the exact checked schedule with zero unplanned allocations permitted.
    let allocs_before = backend.allocations_since_ready();

    for op in &plan.schedule {
        match op {
            ScheduleOp::WeightH2D {
                slot,
                weights,
                bytes,
                ..
            } => {
                backend.weight_h2d(*slot, weights, *bytes)?;
            }
            ScheduleOp::SignalCopyReady { event, slot, .. } => {
                backend.signal_copy_ready(*event, *slot)?;
            }
            ScheduleOp::WaitCopyReady { event, slot, .. } => {
                backend.wait_copy_ready(*event, *slot)?;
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
                let mut input_descs = Vec::with_capacity(node.inputs.len());
                for &val_id in &node.inputs {
                    let desc = graph.value_desc(val_id).ok_or_else(|| ExecError::Backend {
                        context: format!("node {node_id} input {val_id}"),
                        detail: "value desc missing from graph".to_owned(),
                    })?;
                    input_descs.push(desc);
                }
                let mut output_descs = Vec::with_capacity(node.outputs.len());
                for &val_id in &node.outputs {
                    let desc = graph.value_desc(val_id).ok_or_else(|| ExecError::Backend {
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
    }

    let allocs_after = backend.allocations_since_ready();
    let unplanned = allocs_after.saturating_sub(allocs_before);
    if unplanned > 0 {
        return Err(ExecError::UnplannedAllocation { count: unplanned });
    }

    // 6. Read declared graph outputs from their planned arena slices.
    let mut outputs = BTreeMap::new();
    for &out_val in &graph.outputs {
        let slice = plan.arena.value_slices.get(&out_val).ok_or_else(|| {
            ExecError::Backend {
                context: format!("output {out_val}"),
                detail: "missing planned arena slice".to_owned(),
            }
        })?;
        outputs.insert(out_val, backend.read_output(slice)?);
    }

    Ok(ExecOutput {
        outputs,
        residency_mode: plan.residency_mode,
        allocations_during_run: unplanned,
        check_receipt,
    })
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
}

/// Hybrid optimistic lookahead + OOM-catch step-down executor.
///
/// Runs tier 0 (fastest feasible residency plan) first; if `ExecError::OutOfMemory` occurs at
/// preparation or at a step/block boundary, cleanly drains ephemeral buffers and steps down to
/// progressively tighter residency tiers until execution succeeds or the ladder is exhausted.
pub struct OomStepDownRunner;

impl OomStepDownRunner {
    pub fn run<B: ExecBackend>(
        graph: &OpGraph,
        ladder: &PlanLadder,
        backend: &mut B,
        inputs: &BTreeMap<ValId, Vec<u8>>,
    ) -> Result<(ExecOutput, StepDownReceipt), ExecError> {
        let mut attempts = Vec::with_capacity(ladder.plans.len());
        let mut last_oom = String::from("empty plan ladder");

        for (tier_index, plan) in ladder.plans.iter().enumerate() {
            match execute_plan(graph, plan, backend, inputs) {
                Ok(output) => {
                    attempts.push(StepDownAttempt {
                        tier_index,
                        residency_mode: plan.residency_mode,
                        peak_total_vram_bytes: plan.peak_total_vram_bytes,
                        outcome: StepDownOutcome::Succeeded,
                    });
                    let receipt = StepDownReceipt {
                        winning_tier_index: tier_index,
                        winning_mode: plan.residency_mode,
                        step_downs: tier_index,
                        attempts,
                    };
                    return Ok((output, receipt));
                }
                Err(ExecError::OutOfMemory {
                    location,
                    requested_bytes,
                    available_bytes,
                }) => {
                    let reason = format!(
                        "OOM at {location} (requested {requested_bytes} B > available {available_bytes} B)"
                    );
                    last_oom = reason.clone();
                    attempts.push(StepDownAttempt {
                        tier_index,
                        residency_mode: plan.residency_mode,
                        peak_total_vram_bytes: plan.peak_total_vram_bytes,
                        outcome: StepDownOutcome::OutOfMemory { reason },
                    });
                    backend.drain_and_release_ephemeral();
                }
                Err(non_oom) => {
                    backend.drain_and_release_ephemeral();
                    return Err(non_oom);
                }
            }
        }

        Err(ExecError::LadderExhausted {
            attempted: attempts.len(),
            last_error: last_oom,
        })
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
    pub drain_count: usize,
    pub fault_injector: CpuFaultInjector,
}

impl CpuRefBackend {
    pub fn new() -> Self {
        Self::default()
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
        if let Some(staged) = staged_slots.get(&slot_ref.slot) {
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
        }
    }
    pinned_weights
        .get(&key)
        .map(Vec::as_slice)
        .ok_or_else(|| ExecError::MissingWeight {
            slot: weight.slot.clone(),
            key: weight.key.clone(),
        })
}

impl ExecBackend for CpuRefBackend {
    fn target(&self) -> ExecTarget {
        ExecTarget::CpuRef
    }

    fn prepare(&mut self, graph: &OpGraph, plan: &CompiledPlan) -> Result<(), ExecError> {
        if let Some(limit) = self.fault_injector.oom_limit_bytes {
            if plan.peak_total_vram_bytes > limit {
                return Err(ExecError::OutOfMemory {
                    location: format!("prepare({:?})", plan.residency_mode),
                    requested_bytes: plan.peak_total_vram_bytes,
                    available_bytes: limit,
                });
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

        // Provision pinned non-block weights + pinned prefix blocks.
        self.pinned_weights.clear();
        for w in &graph.pinned_weights {
            let key = (w.slot.clone(), w.key.clone());
            if let Some(bytes) = self.host_weights.get(&key) {
                self.pinned_weights.insert(key, bytes.clone());
                self.total_device_allocations = self.total_device_allocations.saturating_add(1);
            }
        }
        for block in graph.blocks.iter().take(plan.pinned_prefix_blocks) {
            for w in &block.weights {
                let key = (w.slot.clone(), w.key.clone());
                if let Some(bytes) = self.host_weights.get(&key) {
                    self.pinned_weights.insert(key, bytes.clone());
                    self.total_device_allocations = self.total_device_allocations.saturating_add(1);
                }
            }
        }

        // Pre-allocate every staging/ring slot buffer to its maximum planned H2D payload so
        // weight_h2d performs zero allocations during Ready -> Running!
        self.staged_slots.clear();
        let mut slot_max_bytes: BTreeMap<SlotId, usize> = BTreeMap::new();
        for op in &plan.schedule {
            if let ScheduleOp::WeightH2D { slot, weights, .. } = op {
                let mut payload_len: usize = 0;
                for w in weights {
                    let actual_len = self
                        .host_weights
                        .get(&(w.slot.clone(), w.key.clone()))
                        .map(Vec::len)
                        .unwrap_or(w.bytes as usize);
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
        _bytes: u64,
    ) -> Result<(), ExecError> {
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
            return Err(ExecError::OutOfMemory {
                location: format!("execute_node({})", node.id),
                requested_bytes: self.arena.len() as u64,
                available_bytes: 0,
            });
        }
        if self.fault_injector.inject_unplanned_alloc_at_node == Some(node.id) {
            self.total_device_allocations = self.total_device_allocations.saturating_add(1);
        }

        match &node.op {
            OpKind::BlockEnter(_) | OpKind::BlockExit(_) | OpKind::WeightH2D { .. } => Ok(()),
            OpKind::RmsNorm { eps, weight } => {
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
                            Some((wb, wdt)) => read_elem_f32(wb, 0, c, wdt)?,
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
            OpKind::Elementwise(ew) => {
                let in0_desc = input_descs[0];
                let in0_off = input_slices[0].1.offset as usize;
                let out_desc = output_descs[0];
                let out_off = output_slices[0].1.offset as usize;
                let numel = out_desc.numel().map_err(|e| ExecError::Backend {
                    context: node.name.clone(),
                    detail: e.to_string(),
                })?;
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
                        ElementwiseOp::GeluErf => {
                            let c = (2.0_f32 / std::f32::consts::PI).sqrt();
                            0.5_f32 * a * (1.0_f32 + (c * (a + 0.044_715_f32 * a * a * a)).tanh())
                        }
                    };
                    write_elem_f32(&mut self.arena, out_off, i, out_desc.dtype, v)?;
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
            OpKind::Reshape { .. } => {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exec::check::AliasHazard;
    use crate::exec::graph::{
        Accumulation, AccumulationMask, Approximation, AttentionMask, AttentionParams,
        Determinism, GraphBuilder, GraphError, OpTag, OperandQuant, OperandQuantMask,
        PrecisionEffects, PrecisionMismatch, PrecisionReq, Sparsity, SparsityMask, StateKind,
        TensorDesc, WeightEncoding, WeightFidelity,
    };
    use crate::exec::kernels::{
        EncodingMatch, HeadDimConstraint, KERNEL_TABLE, KernelRow, PlanError, SmMask,
        WorkspaceRule, select_kernel_from_table, select_kernels_for_graph,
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
                op_tag: OpTag::RmsNorm,
                sm_mask: SmMask::CPU_REF,
                encoding: EncodingMatch::Exact(WeightEncoding::F32),
                head_dim: HeadDimConstraint::Any,
                effects: PrecisionEffects::EXACT_DENSE_F32,
                workspace: WorkspaceRule::Zero,
                capture_safe: true,
                priority: 1,
            },
            KernelRow {
                kernel_id: "cpu_1p_linear",
                op_tag: OpTag::Linear,
                sm_mask: SmMask::CPU_REF,
                encoding: EncodingMatch::Exact(WeightEncoding::F32),
                head_dim: HeadDimConstraint::Any,
                effects: PrecisionEffects::EXACT_DENSE_F32,
                workspace: WorkspaceRule::FixedBytes(64),
                capture_safe: true,
                priority: 1,
            },
            KernelRow {
                kernel_id: "cpu_1p_h2d",
                op_tag: OpTag::WeightH2D,
                sm_mask: SmMask::CPU_REF,
                encoding: EncodingMatch::Any,
                head_dim: HeadDimConstraint::Any,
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
    /// `PartialResidentPin`, pinning ~34 blocks permanently and streaming only ~16 tail blocks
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
                WeightEncoding::Int8,
            );
            cur = gb.linear(
                format!("blocks.{b}.proj"),
                cur,
                1024,
                1024,
                w_b,
                None,
                PrecisionReq::for_weight_encoding(WeightEncoding::Int8),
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
        let ladder = compile_plan_ladder(&graph, ExecTarget::Sm120, &budget_32g).expect("plan 50-block");
        let primary = ladder.primary().expect("primary tier");

        let pinned_k = match primary.residency_mode {
            ResidencyMode::PartialResidentPin {
                pinned_prefix_blocks,
                tail_ring_slots,
            } => {
                assert_eq!(tail_ring_slots, 2);
                pinned_prefix_blocks
            }
            other => panic!("expected PartialResidentPin on 32 GiB for 50-block model, got {other:?}"),
        };

        assert!(
            (33..=37).contains(&pinned_k),
            "expected ~34-36 permanently pinned prefix blocks on 32 GiB, got {pinned_k}"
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
        let ladder_80g = compile_plan_ladder(&graph, ExecTarget::Sm120, &budget_80g).unwrap();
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
        assert_eq!(ladder.plans[0].residency_mode, ResidencyMode::FullResident);
        assert!(
            matches!(
                ladder.plans[1].residency_mode,
                ResidencyMode::PartialResidentPin { .. }
            ),
            "tier 1 should be PartialResidentPin step-down rung, got {:?}",
            ladder.plans[1].residency_mode
        );
        assert!(
            ladder.plans[1].peak_total_vram_bytes < ladder.plans[0].peak_total_vram_bytes,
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
        be_a.fault_injector.oom_limit_bytes = Some(ladder.plans[1].peak_total_vram_bytes);
        let (out_a, receipt_a) =
            OomStepDownRunner::run(&graph, &ladder, &mut be_a, &inputs).expect("step-down A");
        assert_eq!(receipt_a.step_downs, 1);
        assert_eq!(receipt_a.attempts[0].residency_mode, ResidencyMode::FullResident);
        assert!(matches!(
            receipt_a.attempts[0].outcome,
            StepDownOutcome::OutOfMemory { .. }
        ));
        assert_eq!(receipt_a.winning_mode, ladder.plans[1].residency_mode);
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
        assert_eq!(receipt_b.winning_mode, ladder.plans[1].residency_mode);
        assert_eq!(be_b.drain_count, 1);
        assert_eq!(out_b.allocations_during_run, 0);
        assert_eq!(out_b.outputs[&cur], ref_bytes);

        // Case C: tight OOM limit forces step-down past PartialResidentPin all the way to
        // FullDoubleBuffered -> still succeeds bit-identically!
        let db_plan = ladder
            .plans
            .iter()
            .find(|p| matches!(p.residency_mode, ResidencyMode::FullDoubleBuffered { .. }))
            .expect("has FullDoubleBuffered tier");
        let mut be_c = make_backend();
        be_c.fault_injector.oom_limit_bytes = Some(db_plan.peak_total_vram_bytes);
        let (out_c, receipt_c) =
            OomStepDownRunner::run(&graph, &ladder, &mut be_c, &inputs).expect("step-down C");
        assert_eq!(receipt_c.winning_mode, db_plan.residency_mode);
        assert_eq!(out_c.outputs[&cur], ref_bytes);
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
        let err = compile_plan_ladder(&graph, ExecTarget::Sm120, &cap_6g)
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

        for target in [ExecTarget::Sm86, ExecTarget::Sm89, ExecTarget::Sm120] {
            let choices = select_kernels_for_graph(&graph, target).unwrap();
            assert_eq!(choices[0].kernel_id, "strassen_flash_attn_d128_causal");
            assert!(!choices[0].vendor_prepared);
            assert_eq!(choices[1].kernel_id, "strassen_flash_attn_d128");
            assert!(!choices[1].vendor_prepared);
            assert_eq!(choices[2].kernel_id, "strassen_attn_int8_mma");
            assert!(!choices[2].vendor_prepared);
            assert_eq!(choices[3].kernel_id, "cudnn_sdpa_dense_prepared");
            assert!(choices[3].vendor_prepared);
        }

        // Hopper Sm90 prefers FA3!
        let sm90 = select_kernels_for_graph(&graph, ExecTarget::Sm90).unwrap();
        assert_eq!(sm90[0].kernel_id, "cudnn_sdpa_fa3_hopper_causal");
        assert_eq!(sm90[1].kernel_id, "cudnn_sdpa_fa3_hopper");

        // 2. D5 precision refusal: exact F32 accumulation rejects FP16-acc-only table.
        const FP16_ONLY: &[KernelRow] = &[KernelRow {
            kernel_id: "fp16_acc_only",
            op_tag: OpTag::Attention,
            sm_mask: SmMask::ALL_CUDA,
            encoding: EncodingMatch::None,
            head_dim: HeadDimConstraint::Any,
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
        assert_eq!(direct_ladder.graph_fingerprint, graph.fingerprint);

        // 5. Complete table coverage check: every OpTag has at least one row for CUDA and CpuRef.
        for &tag in OpTag::ALL {
            for &target in ExecTarget::ALL {
                let has_row = KERNEL_TABLE
                    .iter()
                    .any(|r| r.op_tag == tag && r.sm_mask.contains(target));
                assert!(
                    has_row,
                    "KERNEL_TABLE missing coverage for op={tag} target={target}"
                );
            }
        }
    }
}
