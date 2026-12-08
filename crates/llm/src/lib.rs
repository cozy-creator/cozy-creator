//! Zero-Python Rust LLM executor wrapping `libllama` over TensorFS `cozytensors` (zero GGUF)
//! and `varena` unified GPU memory.
//!
//! Architecture:
//! - [`ffi`]: C-ABI bindings for `libllama` (`llama_model_init_from_user`,
//!   `cozy_llama_get_memory_breakdown` via `csrc/llama_shim.cpp`, decode/sampler lifecycle) and
//!   the patched `ggml-cuda` external allocator hooks
//!   (`patches/0001-ggml-cuda-external-device-memory.patch`).
//! - [`allocator`]: `extern "C"` alloc/free/release callbacks bridging `ggml-cuda` into `varena`'s
//!   unified GPU memory budget alongside diffusion pipelines.
//! - [`loader`]: TensorFS `cozytensors` → in-memory GGUF metadata & tensor-fill bridge (never
//!   writes a GGUF file to disk).
//! - [`engine`]: Real `libllama` tokenize / chunked prefill / decode / stop-sequence streaming
//!   runtime with strict `llama_free` → `llama_model_free` teardown order.
//! - [`server`]: `executor-api` IPC harness speaking TensorD's length-prefixed JSON seam.

#![deny(unsafe_code, clippy::undocumented_unsafe_blocks)]
#![deny(unreachable_pub)]

pub mod allocator;
pub mod engine;
pub mod ffi;
mod ffi_gen;
pub mod loader;
pub mod server;
