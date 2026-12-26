//! Pure-Rust PyTorch-replacement library for Cozy native GPU inference (`crates/strassen`,
//! Cargo package `strassen`).
//!
//! Architecture invariants (Owner decisions 2026-12-06, 2026-12-07 & 2026-12-15):
//! - **Pure model-agnostic library boundary**: `crates/strassen` exposes a `#![forbid(unsafe_code)]`
//!   PyTorch-style developer surface at the crate root ([`author`], [`exec`], [`engine`],
//!   [`adapter`], [`diffusion`], and [`prelude`]).
//!   It has ZERO `executor-api`, ZERO CLI binary, and ZERO hardcoded Cozy model families.
//! - **Internals (`strassen::internal`)**: Low-level CUDA Driver / cuBLASLt / NCCL / Metal FFI,
//!   the per-SM C-ABI kernel sidecar loader (`internal::kernels`), checkpoint header parsing and
//!   the tokenizer live behind `#[doc(hidden)] pub mod internal`.
//! - **Model separation**: Flagship model topologies & GPU runners live under `crates/models/*`
//!   and depend only on `strassen` (plus `strassen-components` / `strassen-media`).
//! - **Worker separation**: The persistent `executor-api` GPU worker process lives in
//!   `crates/cozy-runtime` (`cozy-runtime`).
//! - **Localized FFI**: Crate root denies `unsafe_code`; all dynamic CUDA Driver / cuBLASLt /
//!   NCCL / Metal / sidecar C-ABI FFI is confined strictly to `cuda_ffi`, `metal_ffi`, `nccl_ffi`,
//!   and `kernels::abi`.

#![deny(unsafe_code)]
#![deny(unreachable_pub)]
#![deny(clippy::undocumented_unsafe_blocks)]

#[cfg(any(feature = "cuda", test))]
mod graph_nodes;
mod tokenizer_regex;
mod vocabulary;

pub mod adapter;
pub mod author;
pub mod engine;
pub mod exec;
pub mod manifest;
pub mod prelude;
pub mod shape;
pub mod shared_weights;
pub mod telemetry;
pub mod toolkit;
pub mod yield_gate;

#[doc(hidden)]
pub use author::facade::__bindings_private;
pub use author::{
    AdapterOverlay, Approx, AttentionPolicyRequest, Attn, AuthorError, AuthorResult, AuthorSession,
    Bias, Branches, Buckets, Cache, CallForm, CallFormFn, CancelToken, Causal, Chat,
    ChatDialectSpec, ChatRenderFn, CheckpointMount, CheckpointWeightStore, Child, ChildByteGrant,
    ChildDispatcher, ChildGrantBytes, ChildWaitPermit, Children, CompiledForward, ComputeHost,
    ContractBuilder, ContractWeight, DeltaNet, DetokenizeOpts, Distributed, DistributedPlan,
    DistributedRun, Draft, DraftFn, DraftMode, DraftPolicy, EncodedVideoOutput, ExecReceipt,
    FfnAct, FitMismatch, FitReport, ForwardFn, Function, GateMode, GenerateOptions, Generated,
    Generating, Grammar, Grid, Guidance, Guided, HostMedia, HostTableCtx, HostTableGatherFn,
    HostTableSpec, HostTensor, InPlaceCursor, Index, Interval, Kv, KvCache, KvCacheConfig,
    KvCacheNeeds, KvCacheStats, KvLayerInfo, KvResidencyPolicy, KvRows, KvScaleGranularity, KvStorageDType,
    KvTier, KvView, LeaderPrep,
    LlmRuntimeStats, Lm, LmOut, LocalComputeHost, Media,
    MediaAttention, MediaFn, MediaInfo, MediaKind, MediaLayout, MediaLayoutFn, MediaModel,
    MediaPiece, MediaPositions, MediaPositionsFn, MediaRows, MediaSpan, MediaTransform, MemoryPhase,
    MemorySnapshot, MemoryWeightResolver, Mod, Moe, MoeKeys, MultiStreamSampler, NdRope,
    NdRopeTables, Net, NoiseKey, NoiseSpec, NoiseStream, Norm, NormKind, NormWeight, NtkByParts,
    Operation, Ops, Part, PatchGrid, Patches, Penalties, PendingChild, PermitReleaseGuard, Pos,
    Prediction, PredictionKind, Preds, PromptBuilder, Reasoning, Request, RequestSpec, Rng,
    RopeAxisSpec, RopeLayout, RoundCostFn, Router, RouterScore, Rows, SafetensorsMountOptions, Sampler,
    SamplerKind, Sampling, SegKind, Seq, SeqLayout, SeqSegSpec, Session, SharedChildWaitPermit,
    SigmaSpace, SlotFacts, SourceRange, Step, StepInfo, StopReason, Stream, StreamUpdateSchedule,
    Tap, Taps, TargetInfo, TextDelta, ThinkingCutoffFn, TimeEmbed, TimeEmbedOrder, Tokens, Toks,
    ToolChoice, Tools, Truncation, Turn, Usage, UserPart, Value, WEIGHT_CONTRACT_SCHEMA_VERSION,
    WeightContract, WeightKeyFilterFn, WeightKeyMapFn, WeightMeta, WeightResolver, WeightSlot,
    check_header_fit, check_lora_fit, checked_max_abs_diff_f32, checked_max_abs_diff_tensors,
    default_quantizable, derive_weight_contract_from_graphs, hf_llm_to_gguf_key, is_lm_head_key,
};
#[doc(hidden)]
pub use cozy_plugin_spec;

/// Hidden macro-support re-exports used exclusively by `#[entrypoint]` and `#[derive(ModelInputs)]`
/// expansions so external packages compile with only `--extern strassen` and `use strassen::prelude::*;`.
#[doc(hidden)]
pub mod __private {
    pub use cozy_plugin_spec;
    pub use serde;
    pub use serde_json;

    pub use crate::author::registry::{
        DispatchToken, FallbackInputDecode, FallbackInputDecodeSchema, FallbackInputEncode,
        FallbackResolveStaged, InputDecodeProbe, InputDecodeSchemaProbe, InputEncodeProbe,
        InputResolveStagedProbe, ModelInputsInputDecode, ModelInputsInputDecodeSchema,
        ModelInputsInputEncode, ModelInputsOutputSchema, ModelInputsPayloadSchema,
        ModelInputsResolveStaged, OperationRegistration, OutputSchemaProbe, PayloadSchemaProbe,
        UnitInputDecode, UnitInputDecodeSchema, UnitInputEncode, WireSchemaOutputProbe,
        WireSchemaPayloadProbe, compute_wire_schema_hash,
    };
}

pub use exec::{
    BakedWeightCache, BakedWeightCacheStats, BakedWeightKey, BoundExecOutput, BoundOutputValue,
    CompiledPlan, CudaExecBackend, DenseWeightSpec, ExecInput, ExecOutputBinding, ExecTarget,
    GraphBuilder, HardwareBudget, KvEncodedTensor, KvExecContext, LiveBackendConfig,
    LiveBackendStats, OomStepDownRunner, OpGraph, PinnedDmaConfig, PlanLadder, ResidencyMode,
    SliceUndoRegion, StagingSlotState, StateSlot, StateSlotId, TapSink, TieredKvStore,
    execute_plan_with_bindings,
};
pub use toolkit::{
    VMM_PAGE_GRANULARITY_BYTES, diffusion, noise, round_up_vmm_page,
};

pub use crate::engine::{Engine, EngineConfig};
pub use executor_api::{Memory, ShortAt, Shortage};
pub use crate::internal::kernels::{QuantLane, SmArch};
pub use crate::internal::models::DenoiseGeometry;
pub use crate::author::facade::Tensor;
pub use crate::internal::tensor::DType;
pub use crate::shape::Layout;
pub use crate::manifest::{SideFileTable, TensorNeedSet, WeightManifest};
pub use crate::yield_gate::{
    StepYieldGate, StepYieldLoopGuard, StepYieldStats, YieldHandle, YieldWaitOutcome,
};

/// Internal low-level runtime and FFI modules.
///
/// Not part of the stable public `strassen` API; subject to change without notice.
#[doc(hidden)]
#[path = "."]
pub mod internal {
    pub mod cuda_errors;
    #[cfg(feature = "cuda")]
    pub mod cuda_ffi;
    pub mod dist;
    pub mod graph;
    pub mod kernels;
    #[cfg(feature = "metal")]
    pub mod metal_ffi;
    pub mod models;
    #[cfg(feature = "cuda")]
    pub mod nccl_ffi;
    pub mod tensor;
    pub mod tokenizer;
    pub mod weights;
}

// Crate-internal short paths to the modules above.
#[cfg(feature = "metal")]
pub(crate) use crate::internal::metal_ffi;
#[cfg(feature = "cuda")]
pub(crate) use crate::internal::{cuda_errors, cuda_ffi, nccl_ffi};
pub(crate) use crate::internal::{
    graph as raw_graph, weights as raw_weights,
};

/// Model declarations, shape metadata and lightweight diagnostics.
pub mod models {
    pub use crate::internal::models::{BlockGroupKind, DenoiseGeometry, LEAST_THIRDS_ON_ONE_GPU};
    pub use crate::internal::tensor::{
        LatentStats, read_peak_host_rss_bytes, summarize_bf16_latent,
    };
}

/// Kernel selection for model declarations. Raw dispatch stays private to the runtime.
pub mod kernels {
    pub(crate) use crate::internal::kernels::*;
    pub use crate::internal::kernels::{BlockKernelOp, QuantLane, SmArch};
}

/// Checkpoint component keys and read errors shared by model declarations and loaders.
pub mod weights {
    pub use crate::internal::weights::{
        COMPOSED_ADAPTER_GRAPH_ASSET, base_layer_alias_key, canonical_component_tensor_key,
        describe_checkpoint_read_error, resolve_component_tensor,
    };
}

/// Tokenization shared by model loaders and text encoders.
pub mod tokenizer {
    pub use crate::internal::tokenizer::{
        EncodeOptions, GgufTokenizerMetadata, Tokenizer, TokenizerKind,
    };
}

/// Public sequence-parallel layout, sequence sharding, and Ulysses All-to-All scratch helpers.
pub mod dist {
    pub use crate::internal::dist::UlyssesPlan;
    pub(crate) use crate::internal::dist::*;
}

use serde::{Deserialize, Serialize};
use tensorfs::format::Header;

use crate::kernels::KernelRegistry;
use crate::raw_graph::recommended_varena_lookahead_depth;
use crate::raw_weights::ResolvedModelWeights;

/// Number of available CUDA devices detected via the CUDA driver (`0` when built without
/// `--features cuda` or when no CUDA driver/device is present).
pub fn cuda_device_count() -> usize {
    #[cfg(feature = "cuda")]
    {
        if let Ok(drv) = crate::cuda_ffi::CudaDriver::load()
            && let Ok(n) = drv.device_count()
            && n > 0
        {
            return n as usize;
        }
    }
    0
}

/// Crate-wide result alias for `strassen`.
pub type Result<T> = std::result::Result<T, Error>;

/// Typed error surface for `strassen`.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    #[error("invalid configuration: {0}")]
    Config(String),
    #[error("unsupported architecture: {0}")]
    UnsupportedArchitecture(String),
    #[error("weight resolution failed: {0}")]
    Weights(String),
    #[error("VMM schedule invariant violated: {0}")]
    Schedule(String),
    #[error("kernel dispatch error: {0}")]
    Kernel(String),
    #[error("tensorfs store error: {0}")]
    Store(#[from] tensorfs::store::Error),
    #[error("tensorfs format error: {0}")]
    Format(#[from] tensorfs::format::Error),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("CUDA execution unavailable: {0}")]
    CudaUnavailable(String),
    #[error("{0}")]
    OutOfMemory(OutOfMemory),
    #[error(
        "foreign GPU memory pressure on shared GPU: requested {requested_bytes} B, driver free {available_driver_bytes} B, local cap remaining {cap_remaining_bytes} B, foreign used {foreign_used_bytes} B"
    )]
    ForeignMemoryPressure {
        requested_bytes: usize,
        available_driver_bytes: usize,
        cap_remaining_bytes: usize,
        foreign_used_bytes: usize,
    },
    #[error("sticky GPU/NCCL device fault: {0}")]
    DeviceFault(String),
    #[error("text encoder error: {0}")]
    TextEncoder(String),
    #[error("media error: {0}")]
    Media(String),
    #[error("runtime error: {0}")]
    Runtime(String),
    /// A run gives its GPU to one it calls while it waits, and it went wrong on the way there or back.
    #[error("the GPU wasn't handed over: {0}")]
    GpuHandover(String),
    #[error("unsupported: {0}")]
    Unsupported(String),
    #[error("cancelled")]
    Cancelled,
}

/// Memory that ran out: which and by how much, and in `detail` what refused.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{short}: {detail}")]
pub struct OutOfMemory {
    pub short: Shortage,
    pub detail: String,
}

impl OutOfMemory {
    /// The GPU's, as the driver or a library says it, without a number.
    pub fn gpu(detail: impl Into<String>) -> Self {
        Self { short: Shortage::of(Memory::Gpu, ShortAt::Other), detail: detail.into() }
    }
}

impl From<strassen_kernels::Error> for Error {
    fn from(err: strassen_kernels::Error) -> Self {
        match err {
            strassen_kernels::Error::Config(msg) => Self::Config(msg),
            strassen_kernels::Error::Kernel(msg) => Self::Kernel(msg),
        }
    }
}

impl Error {
    /// Returns `true` when this error is a typed sticky GPU or NCCL device fault (`cr-358`).
    #[inline]
    pub fn is_device_fault(&self) -> bool {
        matches!(self, Self::DeviceFault(_))
    }

    /// Returns `true` when this error is a recoverable GPU / varena out-of-memory error.
    #[inline]
    pub fn is_oom(&self) -> bool {
        matches!(self, Self::OutOfMemory(_))
    }

    /// What ran out, if it was memory, also where another program has it.
    pub fn out_of_memory(&self) -> Option<OutOfMemory> {
        match self {
            Self::OutOfMemory(full) => Some(full.clone()),
            &Self::ForeignMemoryPressure { requested_bytes, available_driver_bytes, .. } => Some(OutOfMemory {
                short: Shortage {
                    asked: Some(requested_bytes as u64),
                    free: Some(available_driver_bytes as u64),
                    others: true,
                    ..Shortage::of(Memory::Gpu, ShortAt::Other)
                },
                detail: self.to_string(),
            }),
            _ => None,
        }
    }
}

/// Offline inspection report produced by `--inspect-plan` on a `tensorfs` checkpoint.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct InspectPlanReport {
    pub family: String,
    pub variant: String,
    pub component: String,
    pub target_arch: SmArch,
    pub dominant_lane: QuantLane,
    pub total_tensors: usize,
    pub total_stored_bytes: u64,
    pub total_logical_bytes: u64,
    pub pinned_bytes: u64,
    pub block_count: usize,
    pub max_block_bytes: u64,
    pub geometry: DenoiseGeometry,
    pub steps: usize,
    pub turbo: bool,
    pub vram_bytes: u64,
    pub recommended_lookahead_depth: usize,
    pub selected_attention_kernel: String,
    pub selected_linear_kernel: String,
}

/// Inspect a parsed `cozytensors/2` [`Header`] directly from its pack-time `component_groups`
/// metadata (weight layout, block sizing, kernel selection, and recommended `varena` lookahead
/// depth), without `DitArchitecture` or dummy `OpGraph` recording (`tfs-324` Phase 3).
#[allow(clippy::too_many_arguments)]
pub fn inspect_v2_header(
    header: &Header,
    family: &str,
    variant: &str,
    component: &str,
    vram_bytes: u64,
    geometry: DenoiseGeometry,
    steps: usize,
    turbo: bool,
    arch: SmArch,
) -> Result<InspectPlanReport> {
    let weights = ResolvedModelWeights::from_v2_header(header, component)?;
    let max_block_bytes = weights
        .blocks
        .iter()
        .map(|b| b.aligned_bytes)
        .max()
        .unwrap_or(0);
    let recommended_lookahead_depth =
        recommended_varena_lookahead_depth(Some(vram_bytes), max_block_bytes);

    let registry = KernelRegistry::native_inventory();
    let attn = registry.select_attention(arch, weights.dominant_lane)?;
    let linear = registry.select_linear(arch, weights.dominant_lane)?;

    Ok(InspectPlanReport {
        family: family.to_owned(),
        variant: variant.to_owned(),
        component: component.to_owned(),
        target_arch: arch,
        dominant_lane: weights.dominant_lane,
        total_tensors: weights.total_tensors,
        total_stored_bytes: weights.total_stored_bytes,
        total_logical_bytes: weights.total_logical_bytes,
        pinned_bytes: weights.pinned.aligned_bytes,
        block_count: weights.blocks.len(),
        max_block_bytes,
        geometry,
        steps,
        turbo,
        vram_bytes,
        recommended_lookahead_depth,
        selected_attention_kernel: attn.id.to_owned(),
        selected_linear_kernel: linear.id.to_owned(),
    })
}
