//! Zero-Python Rust DiT diffusion & video executor (`crates/dit`, package & binary `ember-dit`; `xs-232` Vertical Slice 1).
//!
//! `ember-dit` executes Cozy's flagship diffusion and video transformers directly from
//! `tensorfs` `cozytensors` checkpoints over `varena` CUDA VMM stable virtual addresses,
//! using explicit per-block `CUgraphExec` capture/replay (`cuGraphLaunch`) overlapped with
//! async copy-stream VMM prefetch and eviction behind the standard `executor-api` seam.
//!
//! Architecture invariants (Owner decisions 2026-12-06 & 2026-12-07):
//! - Zero Python, PyTorch, Triton, or `uv` runtime dependency. Precompiled CUDA kernels reused
//!   from `cozy-runtime/kernels/csrc/` are catalogued and loaded via `ember-kernels`
//!   (`crates/kernels`) from **per-SM C-ABI sidecar shared libraries**
//!   (`libember_kernels_sm{86,89,90,120}.so`, ~40–60 MiB per user GPU, ~150–250 MiB total across
//!   all SM targets) via `libloading` with thin `extern "C"` wrappers around the C++ host
//!   launchers — never baked into the Rust binary via `include_bytes!`. Raw `.fatbin` +
//!   `cuModuleLoad` is reserved for pure device elementwise kernels.
//! - Separate native executor binary from `ember-llm` (`crates/llm`, `libllama`, C++/CMake,
//!   Day-1 macOS Metal/Windows/Linux), both sharing the exact same `executor-api` wire seam
//!   inside the single `cozy-creator` Cargo workspace monorepo (where `varena-ledger` folds into
//!   `varena::ledger` behind an optional `cuda` feature).
//! - Flagship model topologies live under `crates/models/*` (starting with `crates/models/flux-2`,
//!   Cargo package `flux-2`).
//! - Per-block `CUgraphExec` granularity: WDDM-safe (<2 s TDR limit), instant cooperative
//!   block-boundary cancellation, and deterministic 6 GiB consumer-GPU VMM streaming.
//! - Crate root denies `unsafe_code`; all CUDA Driver / cuBLASLt / NCCL FFI lives exclusively
//!   inside `cuda_ffi` and `nccl_ffi` (gated behind `--features cuda`).

#![deny(unsafe_code)]
#![deny(unreachable_pub)]
#![deny(clippy::undocumented_unsafe_blocks)]

#[cfg(feature = "cuda")]
pub mod cuda_ffi;
pub mod flux2_runner;
pub mod graph;
pub use ember_kernels as kernels;
pub mod models;
#[cfg(feature = "cuda")]
pub mod nccl_ffi;
pub mod scheduler;
pub mod server;
pub mod ulysses;
pub mod weights;

use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::graph::{
    BlockStreamSchedule, ScheduleVerification, StreamingPlanSummary, VmmBudget,
    build_block_stream_schedule, verify_schedule,
};
use crate::kernels::{KernelRegistry, SmArch};
use crate::models::{DenoiseGeometry, DitArchitecture, ModelFamily, resolve_architecture};
use crate::weights::{CheckpointResolver, QuantLane, ResolvedModelWeights};

/// Crate-wide result alias.
pub type Result<T> = std::result::Result<T, Error>;

/// Typed error surface for `ember-dit`.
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
}

impl From<ember_kernels::Error> for Error {
    fn from(err: ember_kernels::Error) -> Self {
        match err {
            ember_kernels::Error::Config(msg) => Self::Config(msg),
            ember_kernels::Error::Kernel(msg) => Self::Kernel(msg),
        }
    }
}

impl From<flux_2::Flux2Error> for Error {
    fn from(err: flux_2::Flux2Error) -> Self {
        match err {
            flux_2::Flux2Error::Config(msg) => Self::Config(msg),
        }
    }
}

/// Offline inspection report produced by `--inspect-plan` on a real `tensorfs` checkpoint.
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

/// Inspect a local `.cozytensors` file or model folder offline, validating every weight key
/// against the detected flagship architecture and producing a verified 6 GiB (or custom VRAM)
/// per-block VMM streaming & `cuGraphLaunch` schedule.
pub fn inspect_checkpoint_plan(
    checkpoint_path: &Path,
    vram_bytes: u64,
    geometry: DenoiseGeometry,
    steps: usize,
    turbo: bool,
    arch: SmArch,
) -> Result<InspectPlanReport> {
    let checkpoint = tensorfs::store::Checkpoint::folder(checkpoint_path, None)?;
    inspect_header_plan(
        checkpoint.header(),
        vram_bytes,
        geometry,
        steps,
        turbo,
        arch,
    )
}

/// Inspect an already-parsed `tensorfs::format::Header` offline.
pub fn inspect_header_plan(
    header: &tensorfs::format::Header,
    vram_bytes: u64,
    geometry: DenoiseGeometry,
    steps: usize,
    turbo: bool,
    arch: SmArch,
) -> Result<InspectPlanReport> {
    let resolved_arch = resolve_architecture(header)?;
    let arch_ref: &dyn DitArchitecture = resolved_arch.as_ref();
    let weights: ResolvedModelWeights = CheckpointResolver::resolve(header, arch_ref)?;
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
