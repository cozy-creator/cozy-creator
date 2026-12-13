//! Pure-Rust PyTorch-replacement library for Cozy native GPU inference (`crates/strassen`,
//! Cargo package `strassen`).
//!
//! Architecture invariants (Owner decisions 2026-12-06 & 2026-12-07):
//! - **Pure library boundary**: `crates/strassen` provides tensors ([`tensor`]), SM-aware ops
//!   ([`ops`]), per-SM C-ABI sidecar CUDA kernels loaded via `dlopen` ([`kernels`], never
//!   `include_bytes!`), `cuGraph` + `varena` VMM streaming ([`graph`]), multi-GPU NCCL Ulysses
//!   sequence parallelism ([`dist`]), `cozytensors/1` weight layout & resolution ([`weights`]),
//!   flow-matching schedulers ([`scheduler`]), and the [`models::DitArchitecture`] trait.
//!   It has ZERO `executor-api`, ZERO CLI binary, and ZERO model-specific implementations.
//! - **Bottom-layer VMM & CPU ledger (`strassen::alloc`)**: `crates/varena` (`varena` / `libvarena.so`)
//!   remains the shared bottom-layer VMM + CPU ledger crate underneath `calcifer`, `tensorfs`,
//!   `llm`, and `strassen`, and is re-exported here as `strassen::alloc` under `#[cfg(feature = "cuda")]`
//!   (note: `varena::ledger` becomes unconditional once `#4155` lands).
//! - **Model separation**: Flagship model topologies & GPU runners live under `crates/models/*`
//!   (`flux-2`, `minimax-h3`, `ltx-2-5`, `qwen-image-2`, `sdxl`) and depend only on `strassen`.
//! - **Worker separation**: The persistent `executor-api` GPU worker process lives in
//!   `crates/cozy-runtime` (`cozy-runtime`), cleanly separated from `crates/strassen` and from the
//!   separate `libllama` LLM worker (`crates/llm`).
//! - **Localized FFI**: Crate root denies `unsafe_code`; all dynamic CUDA Driver / cuBLASLt /
//!   NCCL / sidecar C-ABI FFI is confined strictly to [`cuda_ffi`], [`nccl_ffi`], and
//!   [`kernels::abi`].

#![deny(unsafe_code)]
#![deny(unreachable_pub)]
#![deny(clippy::undocumented_unsafe_blocks)]

/// Re-export of the shared bottom-layer `varena` CUDA VMM allocator crate (`strassen::alloc`).
///
/// Hidden from public v1 developer docs: model crates MUST use `strassen::v1` (`Engine`,
/// `StepCtx`, `WeightLoader`, `StreamedBlocks`, `nn`) and never depend on `varena` directly.
#[cfg(feature = "cuda")]
#[doc(hidden)]
pub use varena as alloc;

pub mod cuda_errors;
#[cfg(feature = "cuda")]
#[doc(hidden)]
pub mod cuda_ffi;
#[cfg(feature = "metal")]
#[doc(hidden)]
pub mod metal_ffi;
pub mod dist;
pub mod graph;
pub mod kernels;
pub mod models;
#[cfg(feature = "cuda")]
#[doc(hidden)]
pub mod nccl_ffi;
pub mod ops;
pub mod scheduler;
pub mod tensor;
pub mod tokenizer;
pub mod v1;
pub mod weights;

pub use v1::{adapter, ctx, engine, model, nn};

use serde::{Deserialize, Serialize};
use tensorfs::format::Header;

use crate::graph::{
    BlockStreamSchedule, ScheduleVerification, StreamingPlanSummary, VmmBudget,
    build_block_stream_schedule, verify_schedule,
};
use crate::kernels::{KernelRegistry, QuantLane, SmArch};
use crate::models::{DenoiseGeometry, DitArchitecture, ModelFamily};
use crate::weights::CheckpointResolver;

/// Crate-wide result alias for `strassen`.
pub type Result<T> = std::result::Result<T, Error>;

/// Typed error surface for `strassen`.
#[derive(Debug, thiserror::Error)]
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

/// Offline inspection report produced by `--inspect-plan` on a `tensorfs` checkpoint.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InspectPlanReport {
    pub family: ModelFamily,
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
    pub timesteps: Vec<f64>,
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
    steps: usize,
    turbo: bool,
    arch: SmArch,
) -> Result<InspectPlanReport> {
    let weights = CheckpointResolver::resolve(header, arch_ref)?;
    let activation_bytes = arch_ref.estimate_activation_bytes(&geometry);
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
    let timesteps = arch_ref.default_schedule(&geometry, steps, turbo);

    let registry = KernelRegistry::native_inventory();
    let attn = registry.select_attention(arch, weights.dominant_lane)?;
    let linear = registry.select_linear(arch, weights.dominant_lane)?;

    Ok(InspectPlanReport {
        family: arch_ref.family(),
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
        timesteps,
        budget,
        schedule_summary: schedule.summary(),
        verification,
        selected_attention_kernel: attn.id.to_owned(),
        selected_linear_kernel: linear.id.to_owned(),
    })
}
