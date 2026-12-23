//! Pure `#[entrypoint]` native Strassen LLM/VLM package crate (`_/qwen3.5`, `_/qwen3`, `_/qwen4`).
//!
//! Strictly `#![forbid(unsafe_code)]`, ZERO `ModelPlugin`, ZERO `ModelSession`, ZERO direct CUDA /
//! `Engine` / `varena` / scheduler calls — built exclusively on `strassen::prelude::*`,
//! `strassen_llm::{qwen3, qwen3_vl, qwen3_5, qwen4}`, and `strassen_model::EntrypointPackage`.

#![forbid(unsafe_code)]

pub mod entrypoints;

pub use entrypoints::{
    DEFAULT_CAPTION_PROMPT, TextBatchOutput, TextOutput, package, qwen3_5_ops, qwen3_ops,
    qwen4_ops,
};
