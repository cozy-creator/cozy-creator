//! Zero-Python Rust `cozy-llama` executor wrapping `libllama` + `libmtmd` over TensorFS
//! `cozytensors` (zero GGUF) and `varena` unified GPU memory.
//!
//! Architecture:
//! - [`ffi`]: C-ABI bindings for `libllama` (`llama_model_init_from_user`,
//!   `cozy_llama_get_memory_breakdown` via `csrc/llama_shim.cpp`, decode/sampler/embeddings
//!   lifecycle), `libmtmd` multimodal vision/video conditioning (`tools/mtmd/mtmd.h`), and the
//!   patched `ggml-cuda` external allocator hooks
//!   (`patches/0001-ggml-cuda-external-device-memory.patch`).
//! - [`allocator`]: `extern "C"` alloc/free/release callbacks bridging `ggml-cuda` into `varena`'s
//!   unified GPU memory budget alongside diffusion pipelines.
//! - [`hf_gguf`]: Zero-Python HuggingFace TensorFS `config` + tokenizer asset → GGUF KV
//!   synthesizer (`Qwen3VL`, `Qwen3`, `Qwen3.5`, `Mistral3`, `Gemma4`).
//! - [`loader`]: TensorFS `cozytensors` → in-memory GGUF metadata & tensor-fill bridge.
//! - [`gguf_cache`]: Content-addressed disk cache (`<root>/gguf-cache/`) for transcoded
//!   TensorFS → GGUF v3 checkpoints (eliminating repeated CPU transcode/Hadamard walls on
//!   warm reloads).
//! - [`mmproj`]: Automatic zero-Python TensorFS → cached `mmproj` GGUF v3 synthesizer for
//!   `libmtmd` vision encoders (`Qwen3VL` / `Qwen3.5` `qwen3vl_merger` and `Pixtral`).
//! - [`vision`]: 100% safe `libmtmd` multimodal vision/video wrapper and exact Qwen3-VL /
//!   MiniMax-H3 prompt & per-token modality-tag builder (`t2va`, `fl2va`, `ref2va`).
//! - [`engine`]: Real `libllama` tokenize / chunked prefill / decode / stop-sequence streaming
//!   and intermediate hidden-state extraction (`cb_eval` `l_out-{layer}` / multi-layer /
//!   `result_norm` + BF16/F32 safetensors spool writer) with strict teardown order.
//! - [`server`]: `executor-api` IPC harness speaking Engine's length-prefixed JSON seam for
//!   `"generate"`, `"encode_hidden_states"`, and `"ask"`/`"caption"`/`"write"`.

#![deny(unsafe_code, clippy::undocumented_unsafe_blocks)]
#![deny(unreachable_pub)]

pub mod allocator;
pub mod cli;
pub mod disk_cache;
pub mod engine;
pub mod ffi;
mod ffi_gen;
pub mod gguf_cache;
pub mod hf_gguf;
pub mod json_schema;
pub mod loader;
pub mod lora;
pub mod mmproj;
mod model_need;
pub mod qwen_vlm_app;
pub mod server;
pub mod vision;
