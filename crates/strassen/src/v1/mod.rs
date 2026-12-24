//! Strassen v1 PyTorch-inspired, `#![forbid(unsafe_code)]` developer API (`xs-237a`, `xs-237b`,
//! `xs-237e`).
//!
//! Re-exported at the `strassen` crate root (`strassen::{tensor, ctx, weights, nn, graph}`):
//! - [`tensor`]: safe zero-copy strided [`tensor::Tensor`] and deterministic scratch-epoch escape
//!   detection.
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

#![forbid(unsafe_code)]

pub mod ctx;
pub(crate) mod dist;
pub mod graph;
pub mod nn;
pub mod tensor;
pub mod weights;
