//! Pure-Rust PyTorch-replacement library for Cozy native GPU inference (`crates/strassen`,
//! Cargo package `strassen`).
//!
//! Architecture invariants (Owner decisions 2026-12-06, 2026-12-07 & 2026-12-15):
//! - **Pure model-agnostic library boundary**: `crates/strassen` exposes a `#![forbid(unsafe_code)]`
//!   PyTorch-style developer surface at the crate root ([`tensor`], [`engine`], [`ctx`],
//!   [`weights`], [`nn`], [`graph`], [`adapter`], [`model`], [`diffusion`], and [`prelude`]).
//!   It has ZERO `executor-api`, ZERO CLI binary, and ZERO hardcoded Cozy model families.
//! - **Internal FFI & v0 compatibility (`strassen::internal`)**: Low-level CUDA Driver / cuBLASLt
//!   / NCCL / Metal FFI, per-SM C-ABI kernel
//!   sidecar loader (`internal::kernels`), raw v0 tensor/weight/graph plumbing, and tokenizer
//!   live behind `#[doc(hidden)] pub mod internal`.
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

#[cfg(feature = "metal")]
pub(crate) mod metal_ggml;
mod tokenizer_regex;
mod v1;

/// Transitional compatibility shim for untouched `plugin*.rs` / `strassen-model` callers.
/// New code must use [`crate::diffusion`] or the owning model crate's schedule directly.
#[deprecated(
    note = "use `strassen::diffusion` (or the owning model crate's schedule) instead of `strassen::scheduler`"
)]
#[allow(deprecated)]
pub mod scheduler {
    pub use crate::toolkit::diffusion::{bf16_bits_to_f32, f32_to_bf16_bits};

    #[derive(Debug, Clone, Copy, PartialEq)]
    pub enum FlowScheduleKind {
        Flux2Empirical { image_tokens: usize, turbo: bool },
    }

    pub fn build_schedule(kind: FlowScheduleKind, steps: usize) -> Vec<f64> {
        const TURBO_SIGMAS: [f64; 8] = [
            1.0, 0.6509, 0.4374, 0.2932, 0.1893, 0.1108, 0.0495, 0.00031,
        ];
        match kind {
            FlowScheduleKind::Flux2Empirical {
                image_tokens,
                turbo,
            } => crate::toolkit::diffusion::TimestepSchedule::empirical_mu(
                steps,
                image_tokens,
                turbo.then_some(&TURBO_SIGMAS[..]),
            )
            .into_sigmas(),
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct MossSnappedSchedule {
        pub num_train_timesteps: usize,
        pub shift: f64,
        pub training_shift: f64,
    }

    impl Default for MossSnappedSchedule {
        fn default() -> Self {
            Self {
                num_train_timesteps: 1000,
                shift: 5.0,
                training_shift: 1.0,
            }
        }
    }

    impl MossSnappedSchedule {
        pub fn sigmas(&self, steps: usize) -> Vec<f64> {
            crate::toolkit::diffusion::TimestepSchedule::snapped_grid(
                steps,
                self.num_train_timesteps,
                self.shift,
                self.training_shift,
            )
            .into_sigmas()
        }
    }
}
pub mod author;
pub mod exec;
pub mod toolkit;
pub use author::{
    AuthorError, AuthorResult, ComputeHost, DiffusionRunConfig, LocalComputeHost,
    MemoryWeightResolver, Net, Request, RequestSpec, Tiled2dConfig, Value, WeightMeta,
    WeightResolver, WeightSlot, run_diffusion_loop, run_tiled_2d,
};
pub use exec::{
    CompiledPlan, CudaExecBackend, ExecTarget, GraphBuilder, HardwareBudget, LiveBackendConfig,
    LiveBackendStats, LiveExecBackend, OomStepDownRunner, OpGraph, PlanLadder, ResidencyMode,
};
pub use toolkit::{diffusion, graph_cache, noise, plan, quant_cache};
pub use v1::{
    adapter, chunking, ctx, custom_kernel, engine, graph, model, nn, stepcache, telemetry, tensor,
    weights, yield_gate,
};

pub use crate::ctx::StepCtx;
pub use crate::custom_kernel::{
    CustomKernelFormat, CustomKernelModule, KernelArg, LaunchConfig,
};
pub use crate::engine::{Engine, EngineConfig};
pub use crate::graph::{RegimeStepGraphCache, StepGraph, StepGraphStats, io_tensors_sig};
pub use crate::internal::kernels::{QuantLane, SmArch};
pub use crate::internal::models::{DenoiseGeometry, DitArchitecture};
pub use crate::tensor::{DType, Layout, Tensor};
pub use crate::weights::{
    PinnedModule, SideFileTable, StreamedBlocks, TensorNeedSet, WeightLoader, WeightManifest,
};
pub use crate::yield_gate::{
    StepYieldGangGuard, StepYieldGate, StepYieldLoopGuard, StepYieldStats, YieldHandle,
    YieldWaitOutcome,
};

/// Convenient prelude of core `strassen` types and traits.
pub mod prelude {
    pub use crate::adapter::{
        AttentionPolicy, InferenceProfile, LokrFactor, LokrLayer, LokrSpec, LoraSet, QuantPolicy,
        SafetensorsArchive, SafetensorsTensorView, apply_lokr_delta,
    };
    pub use crate::chunking::{ChunkBudget, StripePlan};
    pub use crate::ctx::{Scope, StepCtx};
    pub use crate::custom_kernel::{
        CustomKernelFormat, CustomKernelModule, KernelArg, LaunchConfig,
    };
    pub use crate::dist::{SequenceShard, UlyssesScratch};
    pub use crate::engine::{Engine, EngineConfig};
    pub use crate::graph::{RegimeStepGraphCache, StepGraph, StepGraphStats, io_tensors_sig};
    pub use crate::internal::kernels::{QuantLane, SmArch};
    pub use crate::model::RunCallbacks;
    pub use crate::nn::{PrefixKvCache, PrefixKvCacheSpec, PrefixKvPlacement};
    pub use crate::tensor::{DType, Layout, Tensor};
    pub use crate::toolkit::diffusion::{
        CfgArgs, DiffusionSolver, DpmPlusPlus2M, Euler, EulerAncestral, FlashSampler,
        FlowMatchEuler, FlowMatchShift, PredictionKind, SchedulerSpec, SdxlSigmaSpacing, ShiftLaw,
        SigmaScheduleSpec, SolverKind, TimestepSchedule, UniPc, cfg_blend_f32,
        cfg_blend_f32_or_bf16, img2img_init, sinusoidal_timestep_embedding,
    };
    pub use crate::toolkit::graph_cache::{
        ExecutionRegime, GraphKey as StructuralGraphKey, RefSegmentMeta, TensorSig,
    };
    pub use crate::toolkit::noise::Noise;
    #[cfg(feature = "cuda")]
    pub use crate::toolkit::plan::CudaWorkspaceResolver;
    pub use crate::toolkit::plan::{
        AdmissionError, AdmissionReservation, DevicePrepPlan, DeviceRankCapacity, DryRunTape,
        DynamicBound, ObservedOp, OfflineUnknownResolver, StepVerificationCounts,
        StepVerificationMode, StepVerificationOutcome, StepVerificationReport,
        StepVerificationScopeGuard, StepVerificationScopeHandle, StepVerifier, TapeOp,
        VerificationFailure, WorkspaceResolver, clear_quarantined_plan_key,
        current_step_verification_scope, enter_step_verification_scope, is_plan_key_quarantined,
        quarantine_plan_key, quarantined_plan_key_count, record_step_verifier_mismatch,
        step_verifier_checked_steps_count, step_verifier_mismatch_count,
    };
    pub use crate::weights::{
        PinnedModule, SideFileTable, StreamedBlocks, TensorNeedSet, WeightLoader, WeightManifest,
    };
    pub use crate::yield_gate::{
        StepYieldGangGuard, StepYieldGate, StepYieldLoopGuard, StepYieldStats, YieldHandle,
        YieldWaitOutcome,
    };
    pub use crate::{Error, Result};
}

/// Internal low-level runtime, FFI, and v0 compatibility modules.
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
    pub mod ops;
    pub mod tensor;
    pub mod tokenizer;
    pub mod weights;
}

// Crate-internal aliases so existing submodules continue addressing `crate::{kernels,models,...}`
// and `crate::{raw_graph,raw_tensor,raw_weights}` cleanly while only exposing the flipped v1
// surface at the public crate root.
#[cfg(feature = "metal")]
pub(crate) use crate::internal::metal_ffi;
#[cfg(feature = "cuda")]
pub(crate) use crate::internal::{cuda_errors, cuda_ffi, nccl_ffi};
pub(crate) use crate::internal::{graph as raw_graph, ops, tensor as raw_tensor, weights as raw_weights};

/// Model declarations, shape metadata and lightweight diagnostics.
pub mod models {
    pub use crate::internal::models::{
        BlockGroupKind, BlockGroupSpec, DenoiseGeometry, DitArchitecture, ExpectedTensor,
    };
    pub use crate::internal::tensor::{LatentStats, read_peak_host_rss_bytes, summarize_bf16_latent};
}

/// Kernel selection for model declarations. Raw dispatch stays private to the runtime.
pub mod kernels {
    pub use crate::internal::kernels::{BlockKernelOp, QuantLane, SmArch};
    pub use crate::internal::ops::{AttnBackend, BenchWeightLane};
    pub(crate) use crate::internal::kernels::*;
}

/// Tokenization shared by model loaders and text encoders.
pub mod tokenizer {
    pub use crate::internal::tokenizer::{
        EncodeOptions, GgufTokenizerMetadata, Tokenizer, TokenizerKind, gguf_pre_tokenizer_regex,
    };
}

/// Public sequence-parallel layout, sequence sharding, and Ulysses All-to-All scratch helpers.
pub mod dist {
    pub use crate::internal::dist::UlyssesPlan;
    pub(crate) use crate::internal::dist::*;
    pub use crate::v1::dist::*;
}

use serde::{Deserialize, Serialize};
use tensorfs::format::Header;

use crate::kernels::KernelRegistry;
use crate::raw_graph::{
    BlockStreamSchedule, ScheduleVerification, StreamingPlanSummary, VmmBudget,
    build_block_stream_schedule, verify_schedule,
};
use crate::raw_weights::CheckpointResolver;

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
    #[error("GPU out of memory: {0}")]
    OutOfMemory(String),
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
    #[error("unsupported: {0}")]
    Unsupported(String),
    #[error("cancelled")]
    Cancelled,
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
    pub budget: VmmBudget,
    pub schedule_summary: StreamingPlanSummary,
    pub verification: ScheduleVerification,
    pub selected_attention_kernel: String,
    pub selected_linear_kernel: String,
}

/// Build and verify an offline VMM streaming + per-block `CUgraphExec` plan for a parsed
/// `cozytensors/1` [`Header`] using an explicit [`DitArchitecture`] implementation.
pub fn inspect_header_with_architecture(
    header: &Header,
    arch_ref: &dyn DitArchitecture,
    vram_bytes: u64,
    geometry: DenoiseGeometry,
    activation_bytes: u64,
    steps: usize,
    turbo: bool,
    arch: SmArch,
) -> Result<InspectPlanReport> {
    let weights = CheckpointResolver::resolve(header, arch_ref)?;
    let budget = VmmBudget::new(vram_bytes, weights.pinned.aligned_bytes, activation_bytes)?;
    let block_specs = weights
        .blocks
        .iter()
        .enumerate()
        .map(|(idx, layout)| {
            let mut spec = arch_ref.block_graph_spec(idx, &geometry, layout.dominant_lane);
            spec.region_bytes = layout.aligned_bytes;
            spec
        })
        .collect::<Vec<_>>();

    let schedule: BlockStreamSchedule = build_block_stream_schedule(&block_specs, &budget)?;
    let verification = verify_schedule(&schedule, &block_specs, &budget)?;

    let registry = KernelRegistry::native_inventory();
    let attn = registry.select_attention(arch, weights.dominant_lane)?;
    let linear = registry.select_linear(arch, weights.dominant_lane)?;

    Ok(InspectPlanReport {
        family: arch_ref.family().to_owned(),
        variant: arch_ref.variant_name(),
        component: arch_ref.component_name().to_owned(),
        target_arch: arch,
        dominant_lane: weights.dominant_lane,
        total_tensors: weights.total_tensors,
        total_stored_bytes: weights.total_stored_bytes,
        total_logical_bytes: weights.total_logical_bytes,
        pinned_bytes: weights.pinned.aligned_bytes,
        block_count: weights.blocks.len(),
        max_block_bytes: weights
            .blocks
            .iter()
            .map(|b| b.aligned_bytes)
            .max()
            .unwrap_or(0),
        geometry,
        steps,
        turbo,
        budget,
        schedule_summary: schedule.summary(),
        verification,
        selected_attention_kernel: attn.id.to_owned(),
        selected_linear_kernel: linear.id.to_owned(),
    })
}
