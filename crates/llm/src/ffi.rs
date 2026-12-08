//! C-ABI FFI bindings for `libllama` (llama.cpp `b12466`), `ggml`/`gguf`, and the patched
//! `ggml-cuda` external device memory hooks (`patches/0001-ggml-cuda-external-device-memory.patch`).
//!
//! All upstream C structs, enums, constants, and `extern "C"` declarations are generated offline
//! from the authoritative `llama.cpp b12466` headers (with patch `0001` applied) into
//! [`crate::ffi_gen`] via `crates/llm/scripts/gen_llama_ffi.sh`, keeping `Cargo.toml` and
//! `build.rs` 100% free of `bindgen` / `libclang` build dependencies.
//!
//! When compiled without the `llama` feature (the default CPU-checkable build), all `#[repr(C)]`
//! ABI structs, compile-time layout assertions, constants, and callback signatures remain compiled
//! and type-checked, while live FFI calls are gated behind `#[cfg(feature = "llama")]`.

#![allow(unsafe_code)]

use std::ffi::{c_char, c_int, c_void};

use crate::ffi_gen;

// --------------------------------------------------------------------------- C handles

pub use ffi_gen::ggml_backend_buffer as GgmlBackendBuffer;
pub use ffi_gen::ggml_backend_buffer_type as GgmlBackendBufferType;
pub use ffi_gen::ggml_backend_device as GgmlBackendDevice;
pub use ffi_gen::ggml_context as GgmlContext;
pub use ffi_gen::ggml_tensor as GgmlTensor;
pub use ffi_gen::gguf_context as GgufContext;
pub use ffi_gen::llama_context as LlamaContext;
pub use ffi_gen::llama_memory_i as LlamaMemory;
pub use ffi_gen::llama_model as LlamaModel;
pub use ffi_gen::llama_sampler as LlamaSampler;
pub use ffi_gen::llama_vocab as LlamaVocab;

// --------------------------------------------------------------------------- scalar typedefs & enums

pub use ffi_gen::ggml_type as GgmlTypeId;
pub use ffi_gen::gguf_type as GgufTypeId;
pub use ffi_gen::llama_pos as LlamaPos;
pub use ffi_gen::llama_seq_id as LlamaSeqId;
pub use ffi_gen::llama_token as LlamaToken;

/// Sentinel random seed (`LLAMA_DEFAULT_SEED`).
pub const LLAMA_DEFAULT_SEED: u32 = ffi_gen::LLAMA_DEFAULT_SEED;

/// Null/absent token sentinel (`LLAMA_TOKEN_NULL`).
pub const LLAMA_TOKEN_NULL: LlamaToken = ffi_gen::LLAMA_TOKEN_NULL;

/// `enum gguf_type` wire & C-API tags (`gguf.h`).
pub mod gguf_type {
    use super::{ffi_gen, GgufTypeId};

    pub const UINT8: GgufTypeId = ffi_gen::GGUF_TYPE_UINT8;
    pub const INT8: GgufTypeId = ffi_gen::GGUF_TYPE_INT8;
    pub const UINT16: GgufTypeId = ffi_gen::GGUF_TYPE_UINT16;
    pub const INT16: GgufTypeId = ffi_gen::GGUF_TYPE_INT16;
    pub const UINT32: GgufTypeId = ffi_gen::GGUF_TYPE_UINT32;
    pub const INT32: GgufTypeId = ffi_gen::GGUF_TYPE_INT32;
    pub const FLOAT32: GgufTypeId = ffi_gen::GGUF_TYPE_FLOAT32;
    pub const BOOL: GgufTypeId = ffi_gen::GGUF_TYPE_BOOL;
    pub const STRING: GgufTypeId = ffi_gen::GGUF_TYPE_STRING;
    pub const ARRAY: GgufTypeId = ffi_gen::GGUF_TYPE_ARRAY;
    pub const UINT64: GgufTypeId = ffi_gen::GGUF_TYPE_UINT64;
    pub const INT64: GgufTypeId = ffi_gen::GGUF_TYPE_INT64;
    pub const FLOAT64: GgufTypeId = ffi_gen::GGUF_TYPE_FLOAT64;
}

/// `enum llama_flash_attn_type` (`llama.h` b12466).
#[repr(i32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LlamaFlashAttnType {
    #[default]
    Auto = ffi_gen::LLAMA_FLASH_ATTN_TYPE_AUTO,
    Disabled = ffi_gen::LLAMA_FLASH_ATTN_TYPE_DISABLED,
    Enabled = ffi_gen::LLAMA_FLASH_ATTN_TYPE_ENABLED,
}

impl LlamaFlashAttnType {
    /// Convert to the raw `bindgen`-generated `llama_flash_attn_type` integer value.
    pub const fn to_raw(self) -> ffi_gen::llama_flash_attn_type {
        self as ffi_gen::llama_flash_attn_type
    }
}

/// `enum llama_split_mode` (`llama.h` b12466).
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LlamaSplitMode {
    None = ffi_gen::LLAMA_SPLIT_MODE_NONE,
    Layer = ffi_gen::LLAMA_SPLIT_MODE_LAYER,
    Row = ffi_gen::LLAMA_SPLIT_MODE_ROW,
    Tensor = ffi_gen::LLAMA_SPLIT_MODE_TENSOR,
}

impl LlamaSplitMode {
    /// Convert to the raw `bindgen`-generated `llama_split_mode` integer value.
    pub const fn to_raw(self) -> ffi_gen::llama_split_mode {
        self as ffi_gen::llama_split_mode
    }
}

/// `enum llama_load_mode` (`llama.h` b12466).
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LlamaLoadMode {
    Auto = ffi_gen::LLAMA_LOAD_MODE_AUTO,
    None = ffi_gen::LLAMA_LOAD_MODE_NONE,
    Mmap = ffi_gen::LLAMA_LOAD_MODE_MMAP,
    Mlock = ffi_gen::LLAMA_LOAD_MODE_MLOCK,
    MmapMlock = ffi_gen::LLAMA_LOAD_MODE_MMAP_MLOCK,
    DirectIo = ffi_gen::LLAMA_LOAD_MODE_DIRECT_IO,
}

impl LlamaLoadMode {
    /// Convert to the raw `bindgen`-generated `llama_load_mode` integer value.
    pub const fn to_raw(self) -> ffi_gen::llama_load_mode {
        self as ffi_gen::llama_load_mode
    }
}

/// `enum llama_lazy_mode` (`llama.h` b12466).
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LlamaLazyMode {
    Off = ffi_gen::LLAMA_LAZY_MODE_OFF,
    Auto = ffi_gen::LLAMA_LAZY_MODE_AUTO,
    On = ffi_gen::LLAMA_LAZY_MODE_ON,
}

impl LlamaLazyMode {
    /// Convert to the raw `bindgen`-generated `llama_lazy_mode` integer value.
    pub const fn to_raw(self) -> ffi_gen::llama_lazy_mode {
        self as ffi_gen::llama_lazy_mode
    }
}

/// `enum llama_context_type` (`llama.h` b12466).
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LlamaContextType {
    Default = ffi_gen::LLAMA_CONTEXT_TYPE_DEFAULT,
    Mtp = ffi_gen::LLAMA_CONTEXT_TYPE_MTP,
}

impl LlamaContextType {
    /// Convert to the raw `bindgen`-generated `llama_context_type` integer value.
    pub const fn to_raw(self) -> ffi_gen::llama_context_type {
        self as ffi_gen::llama_context_type
    }
}

/// `enum llama_pooling_type` (`llama.h` b12466).
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LlamaPoolingType {
    Unspecified = ffi_gen::LLAMA_POOLING_TYPE_UNSPECIFIED,
    None = ffi_gen::LLAMA_POOLING_TYPE_NONE,
    Mean = ffi_gen::LLAMA_POOLING_TYPE_MEAN,
    Cls = ffi_gen::LLAMA_POOLING_TYPE_CLS,
    Last = ffi_gen::LLAMA_POOLING_TYPE_LAST,
    Rank = ffi_gen::LLAMA_POOLING_TYPE_RANK,
}

impl LlamaPoolingType {
    /// Convert to the raw `bindgen`-generated `llama_pooling_type` integer value.
    pub const fn to_raw(self) -> ffi_gen::llama_pooling_type {
        self as ffi_gen::llama_pooling_type
    }
}

/// `enum llama_attention_type` (`llama.h` b12466).
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LlamaAttentionType {
    Unspecified = ffi_gen::LLAMA_ATTENTION_TYPE_UNSPECIFIED,
    Causal = ffi_gen::LLAMA_ATTENTION_TYPE_CAUSAL,
    NonCausal = ffi_gen::LLAMA_ATTENTION_TYPE_NON_CAUSAL,
}

impl LlamaAttentionType {
    /// Convert to the raw `bindgen`-generated `llama_attention_type` integer value.
    pub const fn to_raw(self) -> ffi_gen::llama_attention_type {
        self as ffi_gen::llama_attention_type
    }
}

// --------------------------------------------------------------------------- C-ABI structs & callbacks

/// `struct ggml_init_params` (`ggml.h`, auto-generated by `bindgen`).
pub use ffi_gen::ggml_init_params as GgmlInitParams;

/// `struct ggml_backend_cuda_allocator` from `patches/0001-ggml-cuda-external-device-memory.patch`
/// (auto-generated by `bindgen`).
pub use ffi_gen::ggml_backend_cuda_allocator as GgmlBackendCudaAllocator;
pub use ffi_gen::ggml_backend_cuda_place_fn as GgmlCudaPlaceFn;

pub type GgmlCudaAllocFn =
    unsafe extern "C" fn(ctx: *mut c_void, device: c_int, size: usize) -> *mut c_void;
pub type GgmlCudaFreeFn =
    unsafe extern "C" fn(ctx: *mut c_void, device: c_int, ptr: *mut c_void, size: usize);
pub type GgmlCudaReleaseFn = unsafe extern "C" fn(release_ctx: *mut c_void);

/// Tensor fill callback for `llama_model_init_from_user`.
pub use ffi_gen::llama_model_set_tensor_data_t as LlamaSetTensorDataFn;

/// Progress callback in `llama_model_params`.
pub use ffi_gen::llama_progress_callback as LlamaProgressCallback;

/// Abort callback in `llama_context_params`.
pub use ffi_gen::ggml_abort_callback as GgmlAbortCallback;

/// `struct llama_model_tensor_buft_override` (`llama.h` b12466, auto-generated by `bindgen`).
pub use ffi_gen::llama_model_tensor_buft_override as LlamaModelTensorBuftOverride;

/// `struct llama_model_kv_override` (`llama.h` b12466, auto-generated by `bindgen`).
pub use ffi_gen::llama_model_kv_override as LlamaModelKvOverride;

/// `struct llama_sampler_seq_config` (`llama.h` b12466, auto-generated by `bindgen`).
pub use ffi_gen::llama_sampler_seq_config as LlamaSamplerSeqConfig;

/// `struct llama_model_params` (`llama.h` b12466, auto-generated by `bindgen`).
///
/// Callers linking `libllama` MUST initialize this struct via `llama_model_default_params()`
/// before mutating individual fields so upstream defaults are preserved.
pub use ffi_gen::llama_model_params as LlamaModelParams;

/// `struct llama_context_params` (`llama.h` b12466, auto-generated by `bindgen`).
///
/// Callers linking `libllama` MUST initialize this struct via `llama_context_default_params()`.
pub use ffi_gen::llama_context_params as LlamaContextParams;

/// `struct llama_batch` (`llama.h` b12466, auto-generated by `bindgen`).
pub use ffi_gen::llama_batch as LlamaBatch;

/// `struct llama_sampler_chain_params` (`llama.h` b12466, auto-generated by `bindgen`).
pub use ffi_gen::llama_sampler_chain_params as LlamaSamplerChainParams;

// --------------------------------------------------------------------------- memory breakdown shim

/// Flat C-ABI projection of `llama_get_memory_breakdown(ctx)` (`llama-ext.h`).
///
/// Upstream `llama_get_memory_breakdown` returns a C++ `std::map<ggml_backend_buffer_type_t,
/// llama_memory_breakdown_data>`. Our C-ABI bridge reports one entry per buffer type with its
/// model, context (KV + recurrent state), and compute (graph scratch) byte footprints.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LlamaMemoryBreakdownEntry {
    pub buft_name: *const c_char,
    pub is_host: bool,
    pub model: usize,
    pub context: usize,
    pub compute: usize,
}

impl LlamaMemoryBreakdownEntry {
    /// Total bytes across model weights, KV/recurrent context, and compute scratch.
    pub fn total(&self) -> usize {
        self.model
            .saturating_add(self.context)
            .saturating_add(self.compute)
    }
}

/// Rust-owned summary of a `llama_get_memory_breakdown` snapshot.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct MemoryBreakdown {
    pub buffers: Vec<BufferBreakdown>,
    pub device_model_bytes: u64,
    pub device_context_bytes: u64,
    pub device_compute_bytes: u64,
    pub host_total_bytes: u64,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct BufferBreakdown {
    pub name: String,
    pub is_host: bool,
    pub model_bytes: u64,
    pub context_bytes: u64,
    pub compute_bytes: u64,
}

impl MemoryBreakdown {
    /// Aggregate non-host (GPU) bytes across weights, KV/recurrent state, and compute scratch.
    pub fn device_total_bytes(&self) -> u64 {
        self.device_model_bytes
            .saturating_add(self.device_context_bytes)
            .saturating_add(self.device_compute_bytes)
    }

    /// Build a `MemoryBreakdown` from raw C-ABI entries.
    ///
    /// # Safety
    /// Every non-null `buft_name` pointer in `entries` must point to a valid NUL-terminated C string.
    pub unsafe fn from_raw_entries(entries: &[LlamaMemoryBreakdownEntry]) -> Self {
        let mut out = Self::default();
        for entry in entries {
            let name = if entry.buft_name.is_null() {
                String::from("unknown")
            } else {
                // SAFETY: Caller guarantees non-null `buft_name` is a valid C string.
                unsafe { std::ffi::CStr::from_ptr(entry.buft_name) }
                    .to_string_lossy()
                    .into_owned()
            };
            let model_bytes = entry.model as u64;
            let context_bytes = entry.context as u64;
            let compute_bytes = entry.compute as u64;
            if entry.is_host {
                out.host_total_bytes = out
                    .host_total_bytes
                    .saturating_add(model_bytes)
                    .saturating_add(context_bytes)
                    .saturating_add(compute_bytes);
            } else {
                out.device_model_bytes = out.device_model_bytes.saturating_add(model_bytes);
                out.device_context_bytes = out.device_context_bytes.saturating_add(context_bytes);
                out.device_compute_bytes = out.device_compute_bytes.saturating_add(compute_bytes);
            }
            out.buffers.push(BufferBreakdown {
                name,
                is_host: entry.is_host,
                model_bytes,
                context_bytes,
                compute_bytes,
            });
        }
        out
    }
}

// --------------------------------------------------------------------------- live FFI re-exports

#[cfg(feature = "llama")]
pub use ffi_gen::{
    ggml_backend_tensor_set, ggml_free, ggml_get_name, ggml_init, ggml_nbytes, ggml_new_tensor,
    ggml_set_name, ggml_tensor_overhead, gguf_add_tensor, gguf_free, gguf_get_n_kv,
    gguf_get_n_tensors, gguf_init_empty, gguf_set_arr_data, gguf_set_arr_str, gguf_set_val_bool,
    gguf_set_val_f32, gguf_set_val_f64, gguf_set_val_i16, gguf_set_val_i32, gguf_set_val_i64,
    gguf_set_val_i8, gguf_set_val_str, gguf_set_val_u16, gguf_set_val_u32, gguf_set_val_u64,
    gguf_set_val_u8, llama_backend_free, llama_backend_init, llama_batch_free, llama_batch_get_one,
    llama_batch_init, llama_context_default_params, llama_decode, llama_free, llama_get_logits_ith,
    llama_get_memory, llama_init_from_model, llama_memory_clear, llama_model_default_params,
    llama_model_desc, llama_model_free, llama_model_get_vocab, llama_model_init_from_user,
    llama_model_load_from_file, llama_model_n_ctx_train, llama_model_n_params, llama_model_size,
    llama_n_batch, llama_n_ctx, llama_sampler_accept, llama_sampler_chain_add,
    llama_sampler_chain_default_params, llama_sampler_chain_init, llama_sampler_free,
    llama_sampler_init_dist, llama_sampler_init_greedy, llama_sampler_init_temp,
    llama_sampler_init_top_k, llama_sampler_init_top_p, llama_sampler_reset, llama_sampler_sample,
    llama_synchronize, llama_token_to_piece, llama_tokenize, llama_vocab_bos, llama_vocab_eos,
    llama_vocab_eot, llama_vocab_is_eog, llama_vocab_n_tokens,
};

#[cfg(all(feature = "llama", cozy_llama_shim))]
unsafe extern "C" {
    /// C-ABI bridge (`csrc/llama_shim.cpp`) over upstream's C++ `llama_get_memory_breakdown`
    /// (`src/llama-ext.h`). Writes up to `cap` entries into `out` and returns the total number of
    /// buffer types present in `ctx`.
    pub fn cozy_llama_get_memory_breakdown(
        ctx: *const LlamaContext,
        out: *mut LlamaMemoryBreakdownEntry,
        cap: usize,
    ) -> usize;
}

#[cfg(all(feature = "llama", feature = "cuda"))]
pub use ffi_gen::{
    ggml_backend_cuda_buffer_from_ptr, ggml_backend_cuda_buffer_type,
    ggml_backend_cuda_buffer_type_placed, ggml_backend_cuda_set_allocator,
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;
    use std::mem::{align_of, offset_of, size_of};

    #[test]
    fn memory_breakdown_aggregates_device_and_host_entries_and_handles_null_name() {
        let cuda_name = CString::new("CUDA0").expect("cstring");
        let host_name = CString::new("CPU_Host").expect("cstring");
        let raw = [
            LlamaMemoryBreakdownEntry {
                buft_name: cuda_name.as_ptr(),
                is_host: false,
                model: 1000,
                context: 200,
                compute: 50,
            },
            LlamaMemoryBreakdownEntry {
                buft_name: host_name.as_ptr(),
                is_host: true,
                model: 0,
                context: 30,
                compute: 10,
            },
            LlamaMemoryBreakdownEntry {
                buft_name: std::ptr::null(),
                is_host: false,
                model: 100,
                context: 0,
                compute: 0,
            },
        ];
        // SAFETY: All non-null `buft_name` pointers point to live NUL-terminated `CString`s.
        let summary = unsafe { MemoryBreakdown::from_raw_entries(&raw) };
        assert_eq!(summary.device_model_bytes, 1100);
        assert_eq!(summary.device_context_bytes, 200);
        assert_eq!(summary.device_compute_bytes, 50);
        assert_eq!(summary.device_total_bytes(), 1350);
        assert_eq!(summary.host_total_bytes, 40);
        assert_eq!(summary.buffers.len(), 3);
        assert_eq!(summary.buffers[0].name, "CUDA0");
        assert_eq!(summary.buffers[1].name, "CPU_Host");
        assert_eq!(summary.buffers[2].name, "unknown");
    }

    #[test]
    fn bindgen_test_layout_ggml_init_params() {
        assert_eq!(size_of::<GgmlInitParams>(), 24);
        assert_eq!(align_of::<GgmlInitParams>(), 8);
        assert_eq!(offset_of!(GgmlInitParams, mem_size), 0);
        assert_eq!(offset_of!(GgmlInitParams, mem_buffer), 8);
        assert_eq!(offset_of!(GgmlInitParams, no_alloc), 16);
    }

    #[test]
    fn bindgen_test_layout_ggml_tensor() {
        assert_eq!(size_of::<GgmlTensor>(), 336);
        assert_eq!(align_of::<GgmlTensor>(), 8);
        assert_eq!(offset_of!(GgmlTensor, type_), 0);
        assert_eq!(offset_of!(GgmlTensor, buffer), 8);
        assert_eq!(offset_of!(GgmlTensor, ne), 16);
        assert_eq!(offset_of!(GgmlTensor, nb), 48);
        assert_eq!(offset_of!(GgmlTensor, data), 248);
        assert_eq!(offset_of!(GgmlTensor, name), 256);
    }

    #[test]
    fn bindgen_test_layout_ggml_backend_cuda_allocator() {
        assert_eq!(size_of::<GgmlBackendCudaAllocator>(), 24);
        assert_eq!(align_of::<GgmlBackendCudaAllocator>(), 8);
        assert_eq!(offset_of!(GgmlBackendCudaAllocator, alloc), 0);
        assert_eq!(offset_of!(GgmlBackendCudaAllocator, free), 8);
        assert_eq!(offset_of!(GgmlBackendCudaAllocator, ctx), 16);
    }

    #[test]
    fn bindgen_test_layout_llama_batch() {
        assert_eq!(size_of::<LlamaBatch>(), 56);
        assert_eq!(align_of::<LlamaBatch>(), 8);
        assert_eq!(offset_of!(LlamaBatch, n_tokens), 0);
        assert_eq!(offset_of!(LlamaBatch, token), 8);
        assert_eq!(offset_of!(LlamaBatch, embd), 16);
        assert_eq!(offset_of!(LlamaBatch, pos), 24);
        assert_eq!(offset_of!(LlamaBatch, n_seq_id), 32);
        assert_eq!(offset_of!(LlamaBatch, seq_id), 40);
        assert_eq!(offset_of!(LlamaBatch, logits), 48);
    }

    #[test]
    fn bindgen_test_layout_llama_model_tensor_buft_override() {
        assert_eq!(size_of::<LlamaModelTensorBuftOverride>(), 16);
        assert_eq!(align_of::<LlamaModelTensorBuftOverride>(), 8);
        assert_eq!(offset_of!(LlamaModelTensorBuftOverride, pattern), 0);
        assert_eq!(offset_of!(LlamaModelTensorBuftOverride, buft), 8);
    }

    #[test]
    fn bindgen_test_layout_llama_model_kv_override() {
        assert_eq!(size_of::<LlamaModelKvOverride>(), 264);
        assert_eq!(align_of::<LlamaModelKvOverride>(), 8);
        assert_eq!(offset_of!(LlamaModelKvOverride, tag), 0);
        assert_eq!(offset_of!(LlamaModelKvOverride, key), 4);
    }

    #[test]
    fn bindgen_test_layout_llama_sampler_seq_config() {
        assert_eq!(size_of::<LlamaSamplerSeqConfig>(), 16);
        assert_eq!(align_of::<LlamaSamplerSeqConfig>(), 8);
        assert_eq!(offset_of!(LlamaSamplerSeqConfig, seq_id), 0);
        assert_eq!(offset_of!(LlamaSamplerSeqConfig, sampler), 8);
    }

    #[test]
    fn bindgen_test_layout_llama_model_params() {
        assert_eq!(size_of::<LlamaModelParams>(), 80);
        assert_eq!(align_of::<LlamaModelParams>(), 8);
        assert_eq!(offset_of!(LlamaModelParams, devices), 0);
        assert_eq!(offset_of!(LlamaModelParams, tensor_buft_overrides), 8);
        assert_eq!(offset_of!(LlamaModelParams, n_gpu_layers), 16);
        assert_eq!(offset_of!(LlamaModelParams, split_mode), 20);
        assert_eq!(offset_of!(LlamaModelParams, load_mode), 24);
        assert_eq!(offset_of!(LlamaModelParams, lazy_mode), 28);
        assert_eq!(offset_of!(LlamaModelParams, main_gpu), 32);
        assert_eq!(offset_of!(LlamaModelParams, tensor_split), 40);
        assert_eq!(offset_of!(LlamaModelParams, progress_callback), 48);
        assert_eq!(offset_of!(LlamaModelParams, progress_callback_user_data), 56);
        assert_eq!(offset_of!(LlamaModelParams, kv_overrides), 64);
        assert_eq!(offset_of!(LlamaModelParams, vocab_only), 72);
        assert_eq!(offset_of!(LlamaModelParams, check_tensors), 73);
        assert_eq!(offset_of!(LlamaModelParams, use_extra_bufts), 74);
        assert_eq!(offset_of!(LlamaModelParams, no_host), 75);
        assert_eq!(offset_of!(LlamaModelParams, no_alloc), 76);
        assert_eq!(offset_of!(LlamaModelParams, load_mtp), 77);
    }

    #[test]
    fn bindgen_test_layout_llama_context_params() {
        assert_eq!(size_of::<LlamaContextParams>(), 176);
        assert_eq!(align_of::<LlamaContextParams>(), 8);
        assert_eq!(offset_of!(LlamaContextParams, n_ctx), 0);
        assert_eq!(offset_of!(LlamaContextParams, n_batch), 4);
        assert_eq!(offset_of!(LlamaContextParams, n_ubatch), 8);
        assert_eq!(offset_of!(LlamaContextParams, n_seq_max), 12);
        assert_eq!(offset_of!(LlamaContextParams, n_rs_seq), 16);
        assert_eq!(offset_of!(LlamaContextParams, n_outputs_max), 20);
        assert_eq!(offset_of!(LlamaContextParams, n_outputs_max_per_seq), 24);
        assert_eq!(offset_of!(LlamaContextParams, n_threads), 28);
        assert_eq!(offset_of!(LlamaContextParams, n_threads_batch), 32);
        assert_eq!(offset_of!(LlamaContextParams, ctx_type), 36);
        assert_eq!(offset_of!(LlamaContextParams, rope_scaling_type), 40);
        assert_eq!(offset_of!(LlamaContextParams, pooling_type), 44);
        assert_eq!(offset_of!(LlamaContextParams, attention_type), 48);
        assert_eq!(offset_of!(LlamaContextParams, flash_attn_type), 52);
        assert_eq!(offset_of!(LlamaContextParams, rope_freq_base), 56);
        assert_eq!(offset_of!(LlamaContextParams, yarn_orig_ctx), 80);
        assert_eq!(offset_of!(LlamaContextParams, cb_eval), 88);
        assert_eq!(offset_of!(LlamaContextParams, cb_eval_user_data), 96);
        assert_eq!(offset_of!(LlamaContextParams, type_k), 104);
        assert_eq!(offset_of!(LlamaContextParams, type_v), 108);
        assert_eq!(offset_of!(LlamaContextParams, moe_cache_size), 112);
        assert_eq!(offset_of!(LlamaContextParams, moe_cache_cpu_share), 120);
        assert_eq!(offset_of!(LlamaContextParams, abort_callback), 128);
        assert_eq!(offset_of!(LlamaContextParams, abort_callback_data), 136);
        assert_eq!(offset_of!(LlamaContextParams, embeddings), 144);
        assert_eq!(offset_of!(LlamaContextParams, offload_kqv), 145);
        assert_eq!(offset_of!(LlamaContextParams, no_perf), 146);
        assert_eq!(offset_of!(LlamaContextParams, op_offload), 147);
        assert_eq!(offset_of!(LlamaContextParams, swa_full), 148);
        assert_eq!(offset_of!(LlamaContextParams, kv_unified), 149);
        assert_eq!(offset_of!(LlamaContextParams, samplers), 152);
        assert_eq!(offset_of!(LlamaContextParams, n_samplers), 160);
        assert_eq!(offset_of!(LlamaContextParams, ctx_other), 168);
    }

    #[test]
    fn bindgen_test_layout_llama_sampler_chain_params() {
        assert_eq!(size_of::<LlamaSamplerChainParams>(), 1);
        assert_eq!(align_of::<LlamaSamplerChainParams>(), 1);
        assert_eq!(offset_of!(LlamaSamplerChainParams, no_perf), 0);
    }

    #[test]
    fn bindgen_test_enum_widths_and_constants() {
        assert_eq!(size_of::<LlamaFlashAttnType>(), size_of::<ffi_gen::llama_flash_attn_type>());
        assert_eq!(size_of::<LlamaSplitMode>(), size_of::<ffi_gen::llama_split_mode>());
        assert_eq!(size_of::<LlamaLoadMode>(), size_of::<ffi_gen::llama_load_mode>());
        assert_eq!(size_of::<LlamaLazyMode>(), size_of::<ffi_gen::llama_lazy_mode>());
        assert_eq!(size_of::<LlamaContextType>(), size_of::<ffi_gen::llama_context_type>());
        assert_eq!(size_of::<LlamaPoolingType>(), size_of::<ffi_gen::llama_pooling_type>());
        assert_eq!(size_of::<LlamaAttentionType>(), size_of::<ffi_gen::llama_attention_type>());
        assert_eq!(LLAMA_DEFAULT_SEED, 0xFFFF_FFFF);
        assert_eq!(LLAMA_TOKEN_NULL, -1);
        assert_eq!(crate::loader::GGML_MAX_DIMS as u32, ffi_gen::GGML_MAX_DIMS);
        assert_eq!(
            crate::loader::GGUF_DEFAULT_ALIGNMENT as u32,
            ffi_gen::GGUF_DEFAULT_ALIGNMENT
        );
    }
}
