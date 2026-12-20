//! Strassen v1 PyTorch-inspired, `#![forbid(unsafe_code)]` developer API (`xs-237a`, `xs-237b`,
//! `xs-237e`).
//!
//! Re-exported at the `strassen` crate root (`strassen::{tensor, engine, ctx, weights, nn, graph,
//! adapter, model, scheduler, prelude}`):
//! - [`tensor`]: safe zero-copy strided [`tensor::Tensor`], [`tensor::DimVec`], [`tensor::Layout`],
//!   and deterministic scratch-epoch escape detection.
//! - [`engine`]: safe [`engine::Engine`] (live CUDA primary context + `cuBLASLt` + sidecars +
//!   `varena` OR deterministic CPU backend) and 1×–8× Ulysses [`engine::ProcessGroup`].
//! - [`ctx`]: [`ctx::StepCtx`], 256B-aligned [`ctx::ScratchArena`], RAII [`ctx::Scope`],
//!   `scoped_out`, and `chunked()` O(chunk) 6 GiB streaming.
//! - [`weights`]: declarative [`weights::WeightLoader`] (`manifest` dry-run single source of
//!   truth, `synthetic`, `from_safetensors`, `from_checkpoint`) and live `varena`
//!   [`weights::StreamedBlocks`].
//! - [`nn`]: PyTorch-familiar neural network layers (`Linear`, `Conv2d`, `Conv3d`, `Conv1d`,
//!   `ConvTranspose1d`, `RMSNorm`, `LayerNorm`, `GroupNorm`, `LayerScale`, `AdalnTable`,
//!   `RopeTable`, `Attention`, and activations/spatial ops).
//! - [`graph`]: [`graph::StepGraph`] and bounded-LRU [`graph::RegimeStepGraphCache`] warmup ->
//!   capture -> replay state machines with live `CUgraphExec` capture/replay, structural signature
//!   invalidation, and capture-mode guards.
//! - [`adapter`]: `#[non_exhaustive]` [`adapter::QuantPolicy`], [`adapter::AttentionPolicy`],
//!   zero-copy [`adapter::SafetensorsArchive`], LyCORIS [`adapter::LokrLayer`]/[`adapter::LokrSpec`],
//!   and generic [`adapter::LoraSet`]/[`adapter::LoraAdapter`] rank-merge baking & hot-swap.
//! - [`model`]: shared [`model::RunCallbacks`] / [`model::NoopCallbacks`] inference callback contract.

#![forbid(unsafe_code)]

pub mod adapter;
pub mod chunking;
pub mod ctx;
pub mod custom_kernel;
pub(crate) mod dist;
pub mod engine;
pub mod graph;
pub mod model;
pub mod nn;
pub mod stepcache;
pub mod telemetry;
pub mod tensor;
pub mod weights;
pub mod yield_gate;
