//! Consolidated Qwen native Strassen LLM/VLM crate (`_/qwen3`, `_/qwen3.5`, `_/qwen4`) (`cr-470`).
//!
//! Strictly `#![forbid(unsafe_code)]`, ZERO raw backend or scheduler dependencies:
//! - Pure-math Qwen architectures (`qwen3`, `qwen3_vl`, `qwen3_5`, `qwen4`) authored directly on
//!   `strassen::prelude::*` and exported for both generative chat and diffusion text encoding.
//! - Qwen [`strassen_model::LlmArchSpec`] registrations (`arch`).
//! - Three independent declarative [`strassen_model::TypedEntrypointPackage`]s (`qwen3_package`,
//!   `qwen3_5_package`, `qwen4_package`) built on `strassen_model::llm_package`.

#![forbid(unsafe_code)]

mod aliases;
mod common;
pub use aliases::hf_llm_to_gguf_key;

pub mod arch;
pub mod chat_dialect;
pub mod entrypoints;
pub mod qwen3;
pub mod qwen3_5;
pub mod qwen3_vl;
pub mod qwen4;

pub use arch::{
    ARCHITECTURES, QWEN3_5_ARCH, QWEN3_5_MOE_ARCH, QWEN3_ARCH, QWEN3_VL_ARCH, QWEN4_ARCH, Qwen35ArchSpec,
    Qwen3ArchSpec, Qwen3VlArchSpec, Qwen4ArchSpec, architectures, register_architectures,
    register_global_architectures,
};
pub use entrypoints::{
    qwen3_5_ops, qwen3_5_package, qwen3_ops, qwen3_package, qwen4_ops, qwen4_package,
};
pub use strassen_model::{DEFAULT_CAPTION_PROMPT, TextBatchOutput, TextOutput};
