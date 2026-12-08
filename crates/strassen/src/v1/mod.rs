//! Strassen v1 PyTorch-inspired, `#![forbid(unsafe_code)]` developer API (`xs-237a`).
//!
//! Purely additive foundation alongside existing v0 modules until `xs-237e` flips the
//! crate boundary:
//! - [`tensor`]: safe zero-copy strided [`tensor::Tensor`], [`tensor::DimVec`], [`tensor::Layout`],
//!   and deterministic scratch-epoch escape detection.
//! - [`ctx`]: [`ctx::StepCtx`], 256B-aligned [`ctx::ScratchArena`], RAII [`ctx::Scope`],
//!   `scoped_out`, and `chunked()` O(chunk) 6 GiB streaming.
//! - [`weights`]: declarative [`weights::WeightLoader`] (`manifest` dry-run single source of
//!   truth, `synthetic`, `from_checkpoint`) and [`weights::StreamedBlocks`].
//! - [`graph`]: [`graph::StepGraph`] warmup -> capture -> replay state machine with
//!   geometry-hash invalidation and capture-mode guards.
//! - [`adapter`]: `#[non_exhaustive]` [`adapter::QuantPolicy`], [`adapter::AttentionPolicy`],
//!   and generic [`adapter::LoraSet`] / [`adapter::LoraAdapter`] rank-merge baking & hot-swap.
//! - [`model`]: `#[non_exhaustive]` multi-modal [`model::Pipeline`] contract.

#![forbid(unsafe_code)]

pub mod adapter;
pub mod ctx;
pub mod graph;
pub mod model;
pub mod tensor;
pub mod weights;
