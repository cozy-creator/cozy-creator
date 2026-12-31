//! Greenfield D17 execution engine: concrete single-recording graph, pure `const` kernel table,
//! checked liveness arena, optimistic lookahead memory-movement residency planner, two-stream
//! schedule checker, and hybrid OOM-catch step-down executor (`strassen::exec`).
//!
//! Strictly `#![forbid(unsafe_code)]`, zero hardcoded model names, zero global interners.

#![forbid(unsafe_code)]

pub mod adapter_cache;
mod cancel;
pub(crate) mod copies_ahead;
pub mod check;
pub mod cost_profile;
pub mod cuda_backend;
mod cuda_bind;
pub mod delta_net;
pub mod dit_moe_gpu;
pub mod dit_moe_kernels;
pub mod dma_stage;
pub mod executor;
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub mod expert_slots;
pub mod ggml_types;
#[cfg(feature = "cuda")]
mod gpu_merge;
pub mod graph;
pub mod graphlets;
pub mod finer;
pub mod heads;
pub mod kernels;
pub mod kv_cache;
pub mod metric;
mod moe_ref;
pub mod parts;
pub mod planner;
#[cfg(any(feature = "cuda", test))]
pub mod read_ahead;
pub mod schedule_opt;
pub mod signs;
pub mod tensor_store;
pub mod ulysses;
pub mod waiting;

pub use adapter_cache::{
    BakedWeightCache, BakedWeightCacheStats, BakedWeightKey, DEFAULT_BAKED_WEIGHT_CACHE_BYTES,
    DenseWeightSpec, WeightAdapters, bake_dense_weight_bytes, bake_fp8_rowwise_weight_bytes,
    bake_int8_convrot_weight_bytes, bake_nvfp4_weight_bytes, bake_weight_bytes,
    compute_adapter_stack_digest, compute_lora_set_digest, decode_fp8_rowwise_packed,
    decode_int8_convrot_packed, decode_nvfp4_packed, encode_fp8_rowwise_packed,
    encode_int8_convrot_packed, encode_nvfp4_packed, next_source_instance_id,
};
pub use cancel::with_request_cancellation;
pub use check::{AliasHazard, CheckError, CheckReceipt, verify_schedule};
pub use cost_profile::{
    BlockCostEntry, COST_PROFILE_SCHEMA_VERSION, CostProfileSource, CostProfileStore,
    DEFAULT_BLOCK_GROUP, DEFAULT_EMA_ALPHA, GpuCostProfile, GpuSkuKey, H2dTransferKind,
    MAX_BLOCK_COMPUTE_MS, MAX_CACHED_FINGERPRINTS, MAX_H2D_GBPS, MIN_BLOCK_COMPUTE_MS,
    MIN_H2D_GBPS, default_cost_profile_path,
};
pub use cuda_backend::{
    BackendWeightInvalidation, CudaExecBackend, LiveBackendConfig, LiveBackendStats,
    LiveExecBackend, TapSink, WeightByteSource,
};
pub use cuda_bind::bind_cuda_plan;
pub use delta_net::{
    ConvHistoryCheckpoint, ConvHistorySpec, ConvHistoryState, DeltaNetBatchInputs,
    DeltaNetCheckpoint, DeltaNetCudaPlan, DeltaNetError, DeltaNetReplayRecord, DeltaNetResult,
    DeltaNetSpec, DeltaNetState, RowMask, causal_depthwise_conv1d_f32,
    delta_net_forward_f32, delta_net_step_f32, gdn_decay_gate_f32, l2_norm_per_head_f32,
    sigmoid_f32, silu_f32, stable_softplus_f32,
};
#[cfg(feature = "cuda")]
pub use dit_moe_gpu::{DitGpuBuf, DitMoeGpuExecutor, QuantLinearWeight, Slab, SlabPart, ThreeTierWeightBank};
#[cfg(feature = "cuda")]
pub use read_ahead::Piece;
pub use dit_moe_gpu::{
    DitAttentionBackend, DitAttentionConfig, DitQuantFormat, DitStepMetrics, KernelParityEntry,
    KernelParityReport, MoeExpertSlabBatch, MoeExpertSlabLayout, MoeHeadConfig,
    QuantMatrixSlabLayout, SlabTier, SlabWeightHandle,
};
pub use dit_moe_kernels::{
    CONVROT_BLOCK_SIZE, MHC_NUM_STREAMS, MHC_SINKHORN_ITERS, MOE_SIGMOID_MAX_TOP_K,
    MoeSigmoidTopKOutput, QuantizedInt8Rows, attention_apply_sinks_gate_bf16,
    attention_apply_sinks_gate_f32, bf16_to_f32, exact_sigmoid_f32, f32_to_bf16_rn,
    flash_attention_bf16_lse_ref, int4_convrot_unpack_to_int8_ref, kron_regular_h4_256_f32,
    mhc_post_update4_bf16, mhc_post_update4_f32, mhc_pre_mix4_bf16, mhc_pre_mix4_f32,
    mhc_sinkhorn20_4x4_f32, mhc_sinkhorn20_4x4_with_mode_f32, moe_gather_bf16_ref,
    moe_topk_sigmoid_biased_f32, swiglu7_bf16,
    swiglu7_convrot256_quantize_int8_bf16, swiglu7_convrot256_quantize_int8_f32, swiglu7_f32,
    swiglu7_scalar_f32,
};
pub use dma_stage::{DEFAULT_PINNED_DMA_SLOT_BYTES, MAX_PINNED_DMA_STAGE_BYTES, PinnedDmaConfig};
pub use executor::{
    CompiledPlanCache, CompiledPlanCacheStats, CompiledPlanKey, CpuFaultInjector, CpuRefBackend,
    DEFAULT_COMPILED_PLAN_CACHE_CAP, ExecBackend, ExecError, ExecOutput, Fit,
    OomStepDownRunner, Stays, StepDownAttempt, StepDownOutcome, StepDownReceipt, execute_plan, execute_plan_with_bindings,
};
pub use graph::{
    Accumulation, AccumulationMask, Approximation, AttentionMask, AttentionParams, AttnBiasKind,
    AttnExtraMeta, AttnSegKind, BlockId, BlockSummary, CanonicalF32, Determinism, ElementwiseOp,
    GateMode, GraphBuilder, GraphError, GraphFingerprint, NodeId, NormKind, OpGraph, OpKind,
    OpNode, OpTag, OperandQuant, OperandQuantMask, PrecisionEffects, PrecisionMismatch,
    PrecisionReq, QUANT_PART_ALIGN, QuantLayout, QuantPart, SlotId, Sparsity, SparsityMask,
    StateDecl, StateId, StateKind, StateUse, TensorDesc, ValId, ValueInfo, WeightEncoding,
    WeightFidelity, WeightFidelityMask, WeightRef, staged_bytes, staged_weights_bytes,
};
pub use graphlets::{
    DEFAULT_GRAPHLET_CACHE_CAP, GraphletKey, ScheduleSegment, digest_pinned_vas,
    digest_plan_layout, digest_ring_slot_vas, digest_staged_offsets,
    partition_schedule_into_segments,
};
pub use kernels::{
    CandidateRejection, DTypeMask, EncodingMatch, ExecTarget, HeadDimConstraint, KERNEL_TABLE,
    KernelChoice, KernelRow, KernelSource, LayoutMask, PlanError, SmMask, WorkspaceRule,
    resolve_workspaces, select_kernel, select_kernel_from_table, select_kernels_for_graph,
    select_kernels_for_graph_with_table,
};
pub use kv_cache::{
    KvCacheConfig, KvCacheStats, KvEncodedTensor, KvExecContext, KvLayerInfo, KvResidencyPolicy,
    KvScaleGranularity, KvStorageDType, KvTier, StagingSlotState, TieredKvStore,
    decode_kv_from_bf16, dequantize_kv_from_fp8_e4m3, encode_kv_to_bf16, quantize_kv_to_fp8_e4m3,
    quantize_kv_to_fp8_e4m3_with_seq_axis,
};
pub use metric::{NumericDiff, checked_diff_f32, checked_exact_bytes, checked_max_abs_diff_f32};
pub use planner::{
    ArenaLayout, ArenaSlice, CompiledPlan, DEFAULT_TENSOR_ALIGN_BYTES, EventId, HardwareBudget,
    HostRamTierPlan, PlanLadder, ResidencyMode, ScheduleOp, SlotRef, StreamKind,
    VMM_PAGE_GRANULARITY_BYTES, VmmHandleRole, VmmReservation, align_up_checked,
    aligned_offset_from_base, allocate_arena, allocate_arena_with_base, compile_plan_ladder,
    compile_plan_ladder_prepared, plan_persistent_tensor_host_ram_tier, plan_residency_ladder,
    recommend_ffn_row_stripes, round_vmm_window,
};
pub use schedule_opt::{
    DecodeFusionPlan, DecodeScratchPlan, F32DecodeSlot, F32FullAttnPlan, F32GatedAttnSpec,
    F32GdnLayerPlan, F32ResidualChainPlan, F32ResidualStepPlan, FusedActPrologueKind,
    FusedActPrologueSpec, FusedAddRmsNormPlan, FusedAddRmsNormQ81Plan, FusedGdnDecayBetaPlan,
    FusedGdnOutGatePlan, FusedGdnQkL2Plan, FusedGgmlSwigluPlan, FusedLinearArgmaxPlan,
    FusedRmsNormQ81Plan, FusedSiblingLinearMember, FusedSiblingLinearPlan, FusedSigmoidGatePlan,
    FusedSsmConvPlan, ParallelQkAttnPlan, ScheduleOptPlan, SegmentOptEntry, SegmentedSlice,
    WeightMirror, ZeroCopyReshapeAliases, act_quant_layout, collect_zero_copy_reshape_aliases,
    estimate_full_resident_decode_scratch, full_resident_decode_scratch, is_scratch_in_ptr_consumer,
    plan_decode_fusions, plan_schedule_opt_range, plan_schedule_opt_range_for_mode,
    required_quant_act_scratch_bytes, sibling_linear_output_consumers_max_use, weight_mirror,
};
pub use tensor_store::{
    BoundExecOutput, BoundOutputValue, DeviceTensorId, DeviceTensorStore, ExecInput,
    ExecOutputBinding, SliceUndoRegion, StateSlot, StateSlotId,
};
pub use ulysses::{
    MAX_CACHED_ULYSSES_WORKSPACES, RankSegmentSlice, SequenceSegment, UlyssesCollectiveKind,
    UlyssesCollectiveOp, UlyssesGraphPlan, UlyssesRankConfig, UlyssesRowShardPlan,
    UlyssesShardPlan, build_local_row_runs, gather_row_runs_f32, plan_graph_ulysses,
    scatter_rank_shards_f32,
};
