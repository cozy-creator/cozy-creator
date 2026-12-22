//! Greenfield D17 execution engine: concrete single-recording graph, pure `const` kernel table,
//! checked liveness arena, optimistic lookahead memory-movement residency planner, two-stream
//! schedule checker, and hybrid OOM-catch step-down executor (`strassen::exec`).
//!
//! Strictly `#![forbid(unsafe_code)]`, zero hardcoded model names, zero global interners.

#![forbid(unsafe_code)]

pub mod check;
pub mod cost_profile;
pub mod cuda_backend;
mod cuda_bind;
pub mod executor;
pub mod graph;
pub mod kernels;
pub mod planner;

pub use check::{AliasHazard, CheckError, CheckReceipt, verify_schedule};
pub use cost_profile::{
    BlockCostEntry, COST_PROFILE_SCHEMA_VERSION, CostProfileSource, CostProfileStore,
    DEFAULT_BLOCK_GROUP, DEFAULT_EMA_ALPHA, GpuCostProfile, GpuSkuKey, H2dTransferKind,
    MAX_BLOCK_COMPUTE_MS, MAX_CACHED_FINGERPRINTS, MAX_H2D_GBPS, MIN_BLOCK_COMPUTE_MS,
    MIN_H2D_GBPS, default_cost_profile_path,
};
pub use cuda_backend::{
    CudaExecBackend, LiveBackendConfig, LiveBackendStats, LiveExecBackend, WeightByteSource,
};
pub use executor::{
    CpuFaultInjector, CpuRefBackend, ExecBackend, ExecError, ExecOutput, OomStepDownRunner,
    StepDownAttempt, StepDownOutcome, StepDownReceipt, execute_plan,
};
pub use graph::{
    Accumulation, AccumulationMask, Approximation, AttentionMask, AttentionParams, BlockId,
    BlockSummary, CanonicalF32, Determinism, ElementwiseOp, GraphBuilder, GraphError,
    GraphFingerprint, NodeId, OpGraph, OpKind, OpNode, OpTag, OperandQuant, OperandQuantMask,
    PrecisionEffects, PrecisionMismatch, PrecisionReq, SlotId, Sparsity, SparsityMask, StateDecl,
    StateId, StateKind, StateUse, TensorDesc, ValId, ValueInfo, WeightEncoding, WeightFidelity,
    WeightFidelityMask, WeightRef,
};
pub use kernels::{
    CandidateRejection, DTypeMask, EncodingMatch, ExecTarget, HeadDimConstraint, KERNEL_TABLE,
    KernelChoice, KernelRow, KernelSource, LayoutMask, PlanError, SmMask, WorkspaceRule,
    resolve_workspaces, select_kernel, select_kernel_from_table, select_kernels_for_graph,
    select_kernels_for_graph_with_table,
};
pub use planner::{
    ArenaLayout, ArenaSlice, CompiledPlan, DEFAULT_TENSOR_ALIGN_BYTES, EventId, HardwareBudget,
    PlanLadder, ResidencyMode, ScheduleOp, SlotRef, StreamKind, VMM_PAGE_GRANULARITY_BYTES,
    VmmHandleRole, VmmReservation, align_up_checked, aligned_offset_from_base, allocate_arena,
    allocate_arena_with_base, compile_plan_ladder, compile_plan_ladder_prepared,
    plan_residency_ladder, round_vmm_window,
};
