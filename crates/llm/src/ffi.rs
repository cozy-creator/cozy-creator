//! C-ABI FFI bindings for `libllama` (llama.cpp `b13235`), `ggml`/`gguf`, and the patched
//! `ggml-cuda` external device memory hooks (`patches/0001-ggml-cuda-external-device-memory.patch`).
//!
//! All upstream C structs, enums, constants, and `extern "C"` declarations are generated offline
//! from the authoritative `llama.cpp b13235` headers (with patch `0001` applied) into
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

/// Opaque handle for `struct ggml_backend` (`ggml-backend.h`).
#[repr(C)]
#[derive(Debug)]
pub struct GgmlBackend {
    _unused: [u8; 0],
}

pub use ffi_gen::ggml_backend_buffer as GgmlBackendBuffer;
pub use ffi_gen::ggml_backend_buffer_type as GgmlBackendBufferType;
pub use ffi_gen::ggml_backend_device as GgmlBackendDevice;
pub use ffi_gen::ggml_cgraph as GgmlCgraph;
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

pub const GGML_TYPE_F32: GgmlTypeId = ffi_gen::GGML_TYPE_F32;
pub const GGML_TYPE_F16: GgmlTypeId = ffi_gen::GGML_TYPE_F16;
pub const GGML_TYPE_BF16: GgmlTypeId = ffi_gen::GGML_TYPE_BF16;
pub const GGML_TYPE_F8_E4M3: GgmlTypeId = ffi_gen::GGML_TYPE_F8_E4M3;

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

/// `enum llama_flash_attn_type` (`llama.h` b13235).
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

/// `enum llama_split_mode` (`llama.h` b13235).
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

/// `enum llama_load_mode` (`llama.h` b13235).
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

/// `enum llama_lazy_mode` (`llama.h` b13235).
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

/// `enum llama_context_type` (`llama.h` b13235).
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

/// `enum llama_pooling_type` (`llama.h` b13235).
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

/// `enum llama_attention_type` (`llama.h` b13235).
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

pub type GgmlCudaAllocFn =
    unsafe extern "C" fn(ctx: *mut c_void, device: c_int, size: usize) -> *mut c_void;
pub type GgmlCudaFreeFn =
    unsafe extern "C" fn(ctx: *mut c_void, device: c_int, ptr: *mut c_void, size: usize);
pub type GgmlCudaReleaseFn = unsafe extern "C" fn(release_ctx: *mut c_void);

/// Tensor placement callback for `cozy_ggml_borrowed_cpu_buft_new` (`csrc/llama_shim.cpp`).
pub type CozyGgmlCpuPlaceFn = unsafe extern "C" fn(
    ctx: *mut c_void,
    tensors: *mut *mut GgmlTensor,
    n_tensors: c_int,
) -> *mut GgmlBackendBuffer;

/// Tensor fill callback for `llama_model_init_from_user`.
pub use ffi_gen::llama_model_set_tensor_data_t as LlamaSetTensorDataFn;

/// Progress callback in `llama_model_params`.
pub use ffi_gen::llama_progress_callback as LlamaProgressCallback;

/// Abort callback in `llama_context_params`.
pub use ffi_gen::ggml_abort_callback as GgmlAbortCallback;

/// Graph evaluation callback in `llama_context_params` and `mtmd_context_params`.
pub use ffi_gen::ggml_backend_sched_eval_callback as GgmlBackendSchedEvalCallback;

/// `struct llama_model_tensor_buft_override` (`llama.h` b13235, auto-generated by `bindgen`).
pub use ffi_gen::llama_model_tensor_buft_override as LlamaModelTensorBuftOverride;

/// `struct llama_model_kv_override` (`llama.h` b13235, auto-generated by `bindgen`).
pub use ffi_gen::llama_model_kv_override as LlamaModelKvOverride;

/// `struct llama_sampler_seq_config` (`llama.h` b13235, auto-generated by `bindgen`).
pub use ffi_gen::llama_sampler_seq_config as LlamaSamplerSeqConfig;

/// `struct llama_model_params` (`llama.h` b13235, auto-generated by `bindgen`).
///
/// Callers linking `libllama` MUST initialize this struct via `llama_model_default_params()`
/// before mutating individual fields so upstream defaults are preserved.
pub use ffi_gen::llama_model_params as LlamaModelParams;

/// `struct llama_context_params` (`llama.h` b13235, auto-generated by `bindgen`).
///
/// Callers linking `libllama` MUST initialize this struct via `llama_context_default_params()`.
pub use ffi_gen::llama_context_params as LlamaContextParams;

/// `struct llama_batch` (`llama.h` b13235, auto-generated by `bindgen`).
pub use ffi_gen::llama_batch as LlamaBatch;

/// `struct llama_sampler_chain_params` (`llama.h` b13235, auto-generated by `bindgen`).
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

// --------------------------------------------------------------------------- libmtmd C-ABI (b13235)

/// Opaque handle for `struct mtmd_context` (`tools/mtmd/mtmd.h` b13235).
#[repr(C)]
#[derive(Debug)]
pub struct MtmdContext {
    _unused: [u8; 0],
}

/// Opaque handle for `struct mtmd_bitmap` (`tools/mtmd/mtmd.h` b13235).
#[repr(C)]
#[derive(Debug)]
pub struct MtmdBitmap {
    _unused: [u8; 0],
}

/// Opaque handle for `struct mtmd_image_tokens` (`tools/mtmd/mtmd.h` b13235).
#[repr(C)]
#[derive(Debug)]
pub struct MtmdImageTokens {
    _unused: [u8; 0],
}

/// Opaque handle for `struct mtmd_input_chunk` (`tools/mtmd/mtmd.h` b13235).
#[repr(C)]
#[derive(Debug)]
pub struct MtmdInputChunk {
    _unused: [u8; 0],
}

/// Opaque handle for `struct mtmd_input_chunks` (`tools/mtmd/mtmd.h` b13235).
#[repr(C)]
#[derive(Debug)]
pub struct MtmdInputChunks {
    _unused: [u8; 0],
}

/// `enum mtmd_input_chunk_type` (`tools/mtmd/mtmd.h` b13235).
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MtmdInputChunkType {
    Text = 0,
    Image = 1,
    Audio = 2,
}

impl MtmdInputChunkType {
    /// Convert a raw C enum value returned by `mtmd_input_chunk_get_type`.
    pub fn from_raw(raw: c_int) -> Option<Self> {
        match raw {
            0 => Some(Self::Text),
            1 => Some(Self::Image),
            2 => Some(Self::Audio),
            _ => None,
        }
    }
}

/// `typedef bool (*mtmd_progress_callback)(float progress, void * user_data)`.
pub type MtmdProgressCallback =
    Option<unsafe extern "C" fn(progress: f32, user_data: *mut c_void) -> bool>;

/// `struct mtmd_input_text` (`tools/mtmd/mtmd.h` b13235).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MtmdInputText {
    pub text: *const c_char,
    pub text_len: usize,
    pub add_special: bool,
    pub parse_special: bool,
}

/// `struct mtmd_context_params` (`tools/mtmd/mtmd.h` b13235).
///
/// Live callers linking `libmtmd` MUST initialize via `mtmd_context_params_default()`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MtmdContextParams {
    pub use_gpu: bool,
    pub device: *mut GgmlBackendDevice,
    pub print_timings: bool,
    pub n_threads: c_int,
    pub image_marker: *const c_char,
    pub media_marker: *const c_char,
    pub flash_attn_type: ffi_gen::llama_flash_attn_type,
    pub warmup: bool,
    pub image_min_tokens: c_int,
    pub image_max_tokens: c_int,
    pub cb_eval: GgmlBackendSchedEvalCallback,
    pub cb_eval_user_data: *mut c_void,
    pub batch_max_tokens: i32,
    pub progress_callback: MtmdProgressCallback,
    pub progress_callback_user_data: *mut c_void,
}

#[cfg(all(feature = "llama", cozy_llama_mtmd))]
unsafe extern "C" {
    pub fn mtmd_default_marker() -> *const c_char;
    pub fn mtmd_context_params_default() -> MtmdContextParams;
    pub fn mtmd_init_from_file(
        mmproj_fname: *const c_char,
        text_model: *const LlamaModel,
        ctx_params: MtmdContextParams,
    ) -> *mut MtmdContext;
    pub fn mtmd_free(ctx: *mut MtmdContext);
    pub fn mtmd_support_vision(ctx: *const MtmdContext) -> bool;
    pub fn mtmd_decode_use_mrope(ctx: *const MtmdContext) -> bool;
    pub fn mtmd_get_marker(ctx: *const MtmdContext) -> *const c_char;

    pub fn mtmd_bitmap_init(nx: u32, ny: u32, data: *const u8) -> *mut MtmdBitmap;
    pub fn mtmd_bitmap_free(bitmap: *mut MtmdBitmap);
    pub fn mtmd_bitmap_set_id(bitmap: *mut MtmdBitmap, id: *const c_char);
    pub fn mtmd_bitmap_set_mergeable(bitmap: *mut MtmdBitmap, mergeable: bool);
    pub fn mtmd_bitmap_set_is_video(bitmap: *mut MtmdBitmap, is_video: bool);
    pub fn mtmd_bitmap_get_nx(bitmap: *const MtmdBitmap) -> u32;
    pub fn mtmd_bitmap_get_ny(bitmap: *const MtmdBitmap) -> u32;
    pub fn mtmd_bitmap_get_n_bytes(bitmap: *const MtmdBitmap) -> usize;

    pub fn mtmd_input_chunks_init() -> *mut MtmdInputChunks;
    pub fn mtmd_input_chunks_size(chunks: *const MtmdInputChunks) -> usize;
    pub fn mtmd_input_chunks_get(
        chunks: *const MtmdInputChunks,
        idx: usize,
    ) -> *const MtmdInputChunk;
    pub fn mtmd_input_chunks_free(chunks: *mut MtmdInputChunks);

    pub fn mtmd_input_chunk_get_type(chunk: *const MtmdInputChunk) -> c_int;
    pub fn mtmd_input_chunk_get_tokens_text(
        chunk: *const MtmdInputChunk,
        n_tokens_output: *mut usize,
    ) -> *const LlamaToken;
    pub fn mtmd_input_chunk_get_n_tokens(chunk: *const MtmdInputChunk) -> usize;
    pub fn mtmd_input_chunk_get_n_pos(chunk: *const MtmdInputChunk) -> LlamaPos;

    pub fn mtmd_tokenize(
        ctx: *const MtmdContext,
        output: *mut MtmdInputChunks,
        text: *const MtmdInputText,
        bitmaps: *const *const MtmdBitmap,
        n_bitmaps: usize,
    ) -> i32;

    pub fn mtmd_helper_get_n_tokens(chunks: *const MtmdInputChunks) -> usize;
    pub fn mtmd_helper_get_n_pos(chunks: *const MtmdInputChunks) -> LlamaPos;
    pub fn mtmd_helper_eval_chunks(
        ctx: *mut MtmdContext,
        lctx: *mut LlamaContext,
        chunks: *const MtmdInputChunks,
        n_past: LlamaPos,
        seq_id: LlamaSeqId,
        n_batch: i32,
        logits_last: bool,
        new_n_past: *mut LlamaPos,
    ) -> i32;
}

/// Safe RAII FFI bridge over `libmtmd` (`tools/mtmd/mtmd.h` b13235).
///
/// Isolates all `unsafe` `libmtmd` FFI calls inside `ffi.rs` so `crate::vision` remains 100%
/// safe Rust (preserving `unsafe-boundaries.txt`).
pub mod mtmd_bridge {
    use super::*;

    /// Per-chunk summary extracted from `mtmd_input_chunks` for modality-tag alignment.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct RawChunkSpan {
        pub kind: MtmdInputChunkType,
        pub n_tokens: usize,
        pub text_tokens: Vec<LlamaToken>,
    }

    /// Returns `true` when this binary was linked against `libmtmd`.
    pub const fn is_linked() -> bool {
        cfg!(all(feature = "llama", cozy_llama_mtmd))
    }

    /// Owned `mtmd_bitmap` handle (`mtmd_bitmap_free` on `Drop`).
    pub struct OwnedMtmdBitmap {
        #[cfg(all(feature = "llama", cozy_llama_mtmd))]
        ptr: *mut MtmdBitmap,
        width: u32,
        height: u32,
    }

    // SAFETY: `OwnedMtmdBitmap` holds exclusive ownership of its `mtmd_bitmap` allocation.
    unsafe impl Send for OwnedMtmdBitmap {}

    impl OwnedMtmdBitmap {
        /// Construct a bitmap from raw tightly-packed RGB24 bytes (`width * height * 3`).
        pub fn from_rgb(
            width: u32,
            height: u32,
            rgb: &[u8],
            id: Option<&str>,
            is_video: bool,
            mergeable: bool,
        ) -> Result<Self, String> {
            let expected = (width as usize)
                .checked_mul(height as usize)
                .and_then(|px| px.checked_mul(3))
                .ok_or_else(|| "bitmap dimensions overflow".to_owned())?;
            if width == 0 || height == 0 || rgb.len() != expected {
                return Err(format!(
                    "RGB buffer length {} does not match {}x{}x3 ({})",
                    rgb.len(),
                    width,
                    height,
                    expected
                ));
            }

            let cid = id
                .map(|id_str| {
                    std::ffi::CString::new(id_str)
                        .map_err(|_| "bitmap id contains NUL byte".to_owned())
                })
                .transpose()?;

            #[cfg(all(feature = "llama", cozy_llama_mtmd))]
            {
                // SAFETY: `rgb` has exact length `width * height * 3`; `mtmd_bitmap_init` copies
                // the pixel buffer internally. `cid` was already validated above so no error path
                // after `mtmd_bitmap_init` can leak `ptr`.
                let ptr = unsafe { mtmd_bitmap_init(width, height, rgb.as_ptr()) };
                if ptr.is_null() {
                    return Err("mtmd_bitmap_init returned null".into());
                }
                if let Some(cid) = &cid {
                    // SAFETY: `ptr` and `cid` are valid.
                    unsafe { mtmd_bitmap_set_id(ptr, cid.as_ptr()) };
                }
                // SAFETY: `ptr` is valid and uniquely owned.
                unsafe {
                    mtmd_bitmap_set_is_video(ptr, is_video);
                    mtmd_bitmap_set_mergeable(ptr, mergeable);
                }
                Ok(Self { ptr, width, height })
            }

            #[cfg(not(all(feature = "llama", cozy_llama_mtmd)))]
            {
                let _ = (cid, is_video, mergeable);
                Err("cozy-llama was built without `libmtmd` (`--features llama` + `libmtmd` in LLAMA_LIB_DIR)".into())
            }
        }

        pub const fn width(&self) -> u32 {
            self.width
        }

        pub const fn height(&self) -> u32 {
            self.height
        }

        #[cfg(all(feature = "llama", cozy_llama_mtmd))]
        pub(super) fn as_ptr(&self) -> *const MtmdBitmap {
            self.ptr
        }
    }

    impl Drop for OwnedMtmdBitmap {
        fn drop(&mut self) {
            #[cfg(all(feature = "llama", cozy_llama_mtmd))]
            if !self.ptr.is_null() {
                // SAFETY: `self.ptr` was returned by `mtmd_bitmap_init` and is freed once.
                unsafe { mtmd_bitmap_free(self.ptr) };
                self.ptr = std::ptr::null_mut();
            }
        }
    }

    /// Owned `mtmd_input_chunks` handle (`mtmd_input_chunks_free` on `Drop`).
    pub struct OwnedMtmdChunks {
        #[cfg(all(feature = "llama", cozy_llama_mtmd))]
        ptr: *mut MtmdInputChunks,
        spans: Vec<RawChunkSpan>,
        total_tokens: usize,
        total_pos: LlamaPos,
    }

    // SAFETY: `OwnedMtmdChunks` holds exclusive ownership of its `mtmd_input_chunks` handle.
    unsafe impl Send for OwnedMtmdChunks {}

    impl OwnedMtmdChunks {
        pub fn spans(&self) -> &[RawChunkSpan] {
            &self.spans
        }

        pub const fn total_tokens(&self) -> usize {
            self.total_tokens
        }

        pub const fn total_pos(&self) -> LlamaPos {
            self.total_pos
        }

        #[cfg(all(feature = "llama", cozy_llama_mtmd))]
        pub(super) fn as_ptr(&self) -> *const MtmdInputChunks {
            self.ptr
        }
    }

    impl Drop for OwnedMtmdChunks {
        fn drop(&mut self) {
            #[cfg(all(feature = "llama", cozy_llama_mtmd))]
            if !self.ptr.is_null() {
                // SAFETY: `self.ptr` was created by `mtmd_input_chunks_init` and is freed once.
                unsafe { mtmd_input_chunks_free(self.ptr) };
                self.ptr = std::ptr::null_mut();
            }
        }
    }

    /// Owned `mtmd_context` handle (`mtmd_free` on `Drop`).
    pub struct OwnedMtmdContext {
        #[cfg(all(feature = "llama", cozy_llama_mtmd))]
        ptr: *mut MtmdContext,
        marker: String,
        supports_vision: bool,
        uses_mrope: bool,
    }

    // SAFETY: `OwnedMtmdContext` owns exclusive mutable access to its `mtmd_context`.
    unsafe impl Send for OwnedMtmdContext {}

    impl OwnedMtmdContext {
        /// Load an `mmproj` projector GGUF file tied to a live `llama_model`.
        ///
        /// # Safety
        /// `text_model` must be a valid, live `*const LlamaModel` that outlives this
        /// `OwnedMtmdContext`.
        #[cfg(feature = "llama")]
        pub unsafe fn init_from_file(
            mmproj_path: &std::path::Path,
            text_model: *const LlamaModel,
            use_gpu: bool,
            n_threads: i32,
            flash_attn: LlamaFlashAttnType,
            media_marker: Option<&str>,
            image_max_tokens: Option<i32>,
        ) -> Result<Self, String> {
            #[cfg(cozy_llama_mtmd)]
            {
                let path_str = mmproj_path.to_str().ok_or_else(|| {
                    format!("non-UTF-8 mmproj path: {}", mmproj_path.display())
                })?;
                let cpath = std::ffi::CString::new(path_str)
                    .map_err(|_| format!("mmproj path contains NUL: {path_str}"))?;
                let cmarker = media_marker
                    .map(|m| {
                        std::ffi::CString::new(m)
                            .map_err(|_| "media_marker contains NUL byte".to_owned())
                    })
                    .transpose()?;

                // SAFETY: `mtmd_context_params_default` initializes all upstream defaults.
                let mut params = unsafe { mtmd_context_params_default() };
                params.use_gpu = use_gpu;
                params.print_timings = false;
                if n_threads > 0 {
                    params.n_threads = n_threads as c_int;
                }
                params.flash_attn_type = flash_attn.to_raw();
                params.warmup = false;
                if let Some(max_tok) = image_max_tokens
                    && max_tok > 0
                {
                    params.image_max_tokens = max_tok as c_int;
                }
                if let Some(cm) = &cmarker {
                    params.media_marker = cm.as_ptr();
                }

                // SAFETY: `cpath`, `text_model`, and `params` (including `cmarker` if set) are
                // valid for the duration of `mtmd_init_from_file` (which copies `media_marker`).
                let ptr = unsafe { mtmd_init_from_file(cpath.as_ptr(), text_model, params) };
                if ptr.is_null() {
                    return Err(format!(
                        "mtmd_init_from_file returned null for {}",
                        mmproj_path.display()
                    ));
                }

                // SAFETY: `ptr` is non-null and initialized.
                let (marker, supports_vision, uses_mrope) = unsafe {
                    let mptr = mtmd_get_marker(ptr);
                    let marker = if mptr.is_null() {
                        String::from("<__media__>")
                    } else {
                        std::ffi::CStr::from_ptr(mptr)
                            .to_string_lossy()
                            .into_owned()
                    };
                    (
                        marker,
                        mtmd_support_vision(ptr),
                        mtmd_decode_use_mrope(ptr),
                    )
                };

                Ok(Self {
                    ptr,
                    marker,
                    supports_vision,
                    uses_mrope,
                })
            }

            #[cfg(not(cozy_llama_mtmd))]
            {
                let _ = (
                    mmproj_path,
                    text_model,
                    use_gpu,
                    n_threads,
                    flash_attn,
                    media_marker,
                    image_max_tokens,
                );
                Err("cozy-llama was built without `libmtmd` (libmtmd not found in LLAMA_LIB_DIR)".into())
            }
        }

        pub fn marker(&self) -> &str {
            &self.marker
        }

        pub const fn supports_vision(&self) -> bool {
            self.supports_vision
        }

        pub const fn uses_mrope(&self) -> bool {
            self.uses_mrope
        }

        /// Tokenize a multimodal prompt containing `media_marker` placeholders + aligned bitmaps.
        pub fn tokenize(
            &self,
            prompt: &str,
            add_special: bool,
            parse_special: bool,
            bitmaps: &[OwnedMtmdBitmap],
        ) -> Result<OwnedMtmdChunks, String> {
            #[cfg(all(feature = "llama", cozy_llama_mtmd))]
            {
                let ctext = std::ffi::CString::new(prompt)
                    .map_err(|_| "multimodal prompt contains NUL byte".to_owned())?;
                let input = MtmdInputText {
                    text: ctext.as_ptr(),
                    text_len: prompt.len(),
                    add_special,
                    parse_special,
                };
                // SAFETY: `mtmd_input_chunks_init` allocates an empty chunk list.
                let chunks_ptr = unsafe { mtmd_input_chunks_init() };
                if chunks_ptr.is_null() {
                    return Err("mtmd_input_chunks_init returned null".into());
                }

                let bitmap_ptrs: Vec<*const MtmdBitmap> =
                    bitmaps.iter().map(OwnedMtmdBitmap::as_ptr).collect();
                let ptr_arg = if bitmap_ptrs.is_empty() {
                    std::ptr::null()
                } else {
                    bitmap_ptrs.as_ptr()
                };

                // SAFETY: `self.ptr`, `chunks_ptr`, `input`, and `bitmap_ptrs` are all valid.
                let rc = unsafe {
                    mtmd_tokenize(self.ptr, chunks_ptr, &input, ptr_arg, bitmap_ptrs.len())
                };
                if rc != 0 {
                    // SAFETY: Free allocated `chunks_ptr` on error.
                    unsafe { mtmd_input_chunks_free(chunks_ptr) };
                    return Err(match rc {
                        1 => "mtmd_tokenize failed: bitmap count does not match media marker count"
                            .into(),
                        2 => "mtmd_tokenize failed: media preprocessing error".into(),
                        other => format!("mtmd_tokenize failed with code {other}"),
                    });
                }

                // SAFETY: `chunks_ptr` was successfully populated by `mtmd_tokenize`.
                let count = unsafe { mtmd_input_chunks_size(chunks_ptr) };
                let mut spans = Vec::with_capacity(count);
                for idx in 0..count {
                    // SAFETY: `idx < count` for `chunks_ptr`.
                    let chunk = unsafe { mtmd_input_chunks_get(chunks_ptr, idx) };
                    if chunk.is_null() {
                        // SAFETY: Free `chunks_ptr` on error before returning.
                        unsafe { mtmd_input_chunks_free(chunks_ptr) };
                        return Err(format!("mtmd_input_chunks_get({idx}) returned null"));
                    }
                    // SAFETY: `chunk` is verified non-null and owned by `chunks_ptr`.
                    unsafe {
                        let raw_kind = mtmd_input_chunk_get_type(chunk);
                        let kind = MtmdInputChunkType::from_raw(raw_kind)
                            .unwrap_or(MtmdInputChunkType::Text);
                        let n_tokens = mtmd_input_chunk_get_n_tokens(chunk);
                        let mut text_tokens = Vec::new();
                        if kind == MtmdInputChunkType::Text {
                            let mut n_out: usize = 0;
                            let tok_ptr = mtmd_input_chunk_get_tokens_text(chunk, &mut n_out);
                            if !tok_ptr.is_null() && n_out > 0 {
                                text_tokens = std::slice::from_raw_parts(tok_ptr, n_out).to_vec();
                            }
                        }
                        spans.push(RawChunkSpan {
                            kind,
                            n_tokens,
                            text_tokens,
                        });
                    }
                }
                // SAFETY: `chunks_ptr` is valid and populated.
                let (total_tokens, total_pos) = unsafe {
                    (
                        mtmd_helper_get_n_tokens(chunks_ptr),
                        mtmd_helper_get_n_pos(chunks_ptr),
                    )
                };

                Ok(OwnedMtmdChunks {
                    ptr: chunks_ptr,
                    spans,
                    total_tokens,
                    total_pos,
                })
            }

            #[cfg(not(all(feature = "llama", cozy_llama_mtmd)))]
            {
                let _ = (prompt, add_special, parse_special, bitmaps);
                Err("cozy-llama was built without `libmtmd`".into())
            }
        }

        /// Evaluate tokenized multimodal chunks into `lctx` via `mtmd_helper_eval_chunks`.
        ///
        /// # Safety
        /// `lctx` must be a valid, live `*mut LlamaContext` created from the same `LlamaModel`.
        #[cfg(feature = "llama")]
        pub unsafe fn eval_chunks(
            &mut self,
            lctx: *mut LlamaContext,
            chunks: &OwnedMtmdChunks,
            n_past: LlamaPos,
            seq_id: LlamaSeqId,
            n_batch: i32,
            logits_last: bool,
        ) -> Result<LlamaPos, String> {
            #[cfg(cozy_llama_mtmd)]
            {
                let mut new_n_past: LlamaPos = n_past;
                // SAFETY: `self.ptr`, `lctx`, and `chunks.as_ptr()` are valid and exclusively
                // accessed; `new_n_past` is a valid out-pointer.
                let rc = unsafe {
                    mtmd_helper_eval_chunks(
                        self.ptr,
                        lctx,
                        chunks.as_ptr(),
                        n_past,
                        seq_id,
                        n_batch,
                        logits_last,
                        &mut new_n_past,
                    )
                };
                if rc != 0 {
                    return Err(format!("mtmd_helper_eval_chunks failed with code {rc}"));
                }
                Ok(new_n_past)
            }

            #[cfg(not(cozy_llama_mtmd))]
            {
                let _ = (lctx, chunks, n_past, seq_id, n_batch, logits_last);
                Err("cozy-llama was built without `libmtmd`".into())
            }
        }
    }

    impl Drop for OwnedMtmdContext {
        fn drop(&mut self) {
            #[cfg(all(feature = "llama", cozy_llama_mtmd))]
            if !self.ptr.is_null() {
                // SAFETY: `self.ptr` was returned by `mtmd_init_from_file` and is freed once.
                unsafe { mtmd_free(self.ptr) };
                self.ptr = std::ptr::null_mut();
            }
        }
    }
}

// --------------------------------------------------------------------------- live FFI re-exports

#[cfg(feature = "llama")]
pub use ffi_gen::{
    ggml_backend_cpu_buffer_type, ggml_backend_tensor_get, ggml_backend_tensor_set, ggml_free,
    ggml_get_name, ggml_init,
    ggml_nbytes, ggml_new_tensor, ggml_set_name, ggml_tensor_overhead, gguf_add_tensor, gguf_free,
    gguf_get_n_kv, gguf_get_n_tensors, gguf_init_empty, gguf_set_arr_data, gguf_set_arr_str,
    gguf_set_val_bool, gguf_set_val_f32, gguf_set_val_f64, gguf_set_val_i16, gguf_set_val_i32,
    gguf_set_val_i64, gguf_set_val_i8, gguf_set_val_str, gguf_set_val_u16, gguf_set_val_u32,
    gguf_set_val_u64, gguf_set_val_u8, llama_backend_free, llama_backend_init, llama_batch_free,
    llama_batch_get_one, llama_batch_init, llama_context_default_params, llama_decode, llama_free,
    llama_get_embeddings, llama_get_embeddings_ith, llama_get_embeddings_layer_inp,
    llama_get_embeddings_seq, llama_get_logits_ith, llama_get_memory, llama_init_from_model,
    llama_memory_clear, llama_model_default_params, llama_model_desc, llama_model_free,
    llama_model_get_vocab, llama_model_init_from_user, llama_model_load_from_file,
    llama_model_n_ctx_train, llama_model_n_embd, llama_model_n_layer, llama_model_n_params,
    llama_model_size, llama_n_batch, llama_n_ctx, llama_sampler_accept, llama_sampler_chain_add,
    llama_sampler_chain_default_params, llama_sampler_chain_init, llama_sampler_free,
    llama_sampler_init_dist, llama_sampler_init_greedy, llama_sampler_init_penalties,
    llama_sampler_init_temp, llama_sampler_init_top_k, llama_sampler_init_top_p,
    llama_sampler_reset, llama_sampler_sample, llama_set_embeddings,
    llama_set_embeddings_layer_inp, llama_synchronize, llama_token_to_piece, llama_tokenize,
    llama_vocab_bos, llama_vocab_eos, llama_vocab_eot, llama_vocab_is_eog, llama_vocab_n_tokens,
    llama_vocab_pad,
};

#[cfg(feature = "llama")]
unsafe extern "C" {
    pub fn ggml_backend_buft_alloc_buffer(
        buft: *mut GgmlBackendBufferType,
        size: usize,
    ) -> *mut GgmlBackendBuffer;
    pub fn ggml_backend_buffer_free(buffer: *mut GgmlBackendBuffer);
    pub fn ggml_backend_buffer_get_base(buffer: *mut GgmlBackendBuffer) -> *mut c_void;
    pub fn ggml_backend_buffer_get_type(
        buffer: *mut GgmlBackendBuffer,
    ) -> *mut GgmlBackendBufferType;
    pub fn ggml_backend_buffer_is_host(buffer: *mut GgmlBackendBuffer) -> bool;
    pub fn ggml_backend_tensor_alloc(
        buffer: *mut GgmlBackendBuffer,
        tensor: *mut GgmlTensor,
        addr: *mut c_void,
    ) -> c_int;
    pub fn ggml_backend_view_init(tensor: *mut GgmlTensor) -> c_int;
    pub fn ggml_add(
        ctx: *mut GgmlContext,
        a: *mut GgmlTensor,
        b: *mut GgmlTensor,
    ) -> *mut GgmlTensor;
    pub fn ggml_graph_overhead_custom(size: usize, grads: bool) -> usize;
    pub fn ggml_new_graph_custom(
        ctx: *mut GgmlContext,
        size: usize,
        grads: bool,
    ) -> *mut GgmlCgraph;
    pub fn ggml_build_forward_expand(cgraph: *mut GgmlCgraph, tensor: *mut GgmlTensor);
    pub fn ggml_backend_alloc_ctx_tensors(
        ctx: *mut GgmlContext,
        backend: *mut GgmlBackend,
    ) -> *mut GgmlBackendBuffer;
    pub fn ggml_backend_graph_compute(
        backend: *mut GgmlBackend,
        cgraph: *mut GgmlCgraph,
    ) -> c_int;
    pub fn ggml_backend_free(backend: *mut GgmlBackend);
    /// Initialize a GBNF grammar-constrained sampler (`llama.h` b13235). Returns null if
    /// `grammar_str` fails to parse or `grammar_root` is missing.
    pub fn llama_sampler_init_grammar(
        vocab: *const LlamaVocab,
        grammar_str: *const c_char,
        grammar_root: *const c_char,
    ) -> *mut LlamaSampler;
}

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

    /// Wrap caller-owned aligned host memory `[ptr, ptr + size)` in a CPU `ggml_backend_buffer_t`
    /// backed by the process-static `ggml_backend_cpu_buffer_type()` that invokes
    /// `release(release_ctx)` once when freed. Returns null without calling `release` on failure.
    pub fn cozy_ggml_borrowed_cpu_buffer_from_ptr(
        ptr: *mut c_void,
        size: usize,
        release: Option<GgmlCudaReleaseFn>,
        release_ctx: *mut c_void,
    ) -> *mut GgmlBackendBuffer;

    /// Allocate a temporary host `ggml_backend_buffer_type_t` whose `alloc_buffer_n` delegates
    /// placement to `place_fn(place_ctx, tensors, n_tensors)`. Free via
    /// [`cozy_ggml_borrowed_cpu_buft_free`] once `llama_model_init_from_user` returns.
    pub fn cozy_ggml_borrowed_cpu_buft_new(
        place_fn: Option<CozyGgmlCpuPlaceFn>,
        place_ctx: *mut c_void,
    ) -> *mut GgmlBackendBufferType;

    /// Free a temporary buffer type returned by [`cozy_ggml_borrowed_cpu_buft_new`].
    pub fn cozy_ggml_borrowed_cpu_buft_free(buft: *mut GgmlBackendBufferType);

    /// Combine multiple sub-buffers into one `ggml_backend_multi_buffer_alloc_buffer`.
    pub fn cozy_ggml_multi_buffer_alloc(
        buffers: *mut *mut GgmlBackendBuffer,
        n_buffers: usize,
    ) -> *mut GgmlBackendBuffer;
}

#[cfg(all(feature = "llama", feature = "cuda"))]
pub use ffi_gen::{
    ggml_backend_cuda_buffer_type, ggml_backend_cuda_get_device_count,
    ggml_backend_cuda_set_allocator,
};

#[cfg(all(feature = "llama", feature = "cuda"))]
unsafe extern "C" {
    pub fn ggml_backend_cuda_init(device: c_int) -> *mut GgmlBackend;
}

#[cfg(all(feature = "llama", feature = "metal", target_os = "macos"))]
unsafe extern "C" {
    pub fn ggml_backend_metal_init() -> *mut GgmlBackend;
}

/// Query macOS physical performance-core count via `sysctlbyname` (`hw.perflevel0.physicalcpu`,
/// falling back to `hw.physicalcpu`), matching upstream `llama.cpp` without external crates.
#[cfg(target_os = "macos")]
pub(crate) fn macos_physical_perf_cores() -> Option<usize> {
    unsafe extern "C" {
        fn sysctlbyname(
            name: *const c_char,
            oldp: *mut c_void,
            oldlenp: *mut usize,
            newp: *const c_void,
            newlen: usize,
        ) -> c_int;
    }
    for key in [c"hw.perflevel0.physicalcpu", c"hw.physicalcpu"] {
        let mut val: i32 = 0;
        let mut size = std::mem::size_of::<i32>();
        // SAFETY: `key` is a static NUL-terminated C string; `val` and `size` are valid writable
        // stack locations matching `sizeof(int32_t)`.
        let rc = unsafe {
            sysctlbyname(
                key.as_ptr(),
                (&mut val as *mut i32).cast::<c_void>(),
                &mut size,
                std::ptr::null(),
                0,
            )
        };
        if rc == 0 && val > 0 {
            return Some(val as usize);
        }
    }
    None
}

/// Execute a trivial 1-element `ggml_add` (`1.5 + 2.5 == 4.0`) on the active GPU backend so
/// `--self-check --require-gpu` actually launches a device kernel and catches missing SM/PTX
/// images (`CUDA_ERROR_NO_KERNEL_IMAGE_FOR_DEVICE` / `UNSUPPORTED_PTX_VERSION`) at install time
/// (`cr-384` `BD-1`).
#[cfg(all(
    feature = "llama",
    any(feature = "cuda", all(feature = "metal", target_os = "macos"))
))]
fn run_trivial_gpu_op_self_check() -> Result<(), String> {
    struct BackendGuard(*mut GgmlBackend);
    impl Drop for BackendGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: `self.0` was initialized by `ggml_backend_{cuda,metal}_init` and freed once.
                unsafe { ggml_backend_free(self.0) };
            }
        }
    }
    struct CtxGuard(*mut GgmlContext);
    impl Drop for CtxGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: `self.0` was returned by `ggml_init` and freed once.
                unsafe { ggml_free(self.0) };
            }
        }
    }
    struct BufGuard(*mut GgmlBackendBuffer);
    impl Drop for BufGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: `self.0` was returned by `ggml_backend_alloc_ctx_tensors` and freed once.
                unsafe { ggml_backend_buffer_free(self.0) };
            }
        }
    }

    let backend_ptr = {
        #[cfg(feature = "cuda")]
        {
            // SAFETY: Caller already verified `ggml_backend_cuda_get_device_count() > 0`.
            unsafe { ggml_backend_cuda_init(0) }
        }
        #[cfg(all(not(feature = "cuda"), feature = "metal", target_os = "macos"))]
        {
            // SAFETY: Initializes the default Metal GPU backend on macOS.
            unsafe { ggml_backend_metal_init() }
        }
    };
    if backend_ptr.is_null() {
        return Err("failed to initialize GPU ggml backend during --require-gpu self-check".into());
    }
    let backend = BackendGuard(backend_ptr);

    // SAFETY: Pure constant/sizing queries in `libggml-base`.
    let mem_size = unsafe {
        ggml_tensor_overhead()
            .saturating_mul(4)
            .saturating_add(ggml_graph_overhead_custom(8, false))
            .saturating_add(4096)
    };
    // SAFETY: Allocates an isolated metadata-only (`no_alloc = true`) `ggml_context`.
    let ctx_ptr = unsafe {
        ggml_init(GgmlInitParams {
            mem_size,
            mem_buffer: std::ptr::null_mut(),
            no_alloc: true,
        })
    };
    if ctx_ptr.is_null() {
        return Err("ggml_init returned null during --require-gpu self-check".into());
    }
    let ctx = CtxGuard(ctx_ptr);

    let ne: [i64; 1] = [1];
    // SAFETY: `ctx.0` is valid and `ne` holds 1 positive dimension for `n_dims = 1`.
    let (a, b, c) = unsafe {
        let a = ggml_new_tensor(ctx.0, GGML_TYPE_F32, 1, ne.as_ptr());
        let b = ggml_new_tensor(ctx.0, GGML_TYPE_F32, 1, ne.as_ptr());
        let c = if !a.is_null() && !b.is_null() {
            ggml_add(ctx.0, a, b)
        } else {
            std::ptr::null_mut()
        };
        (a, b, c)
    };
    if a.is_null() || b.is_null() || c.is_null() {
        return Err("ggml tensor/op creation failed during --require-gpu self-check".into());
    }

    // SAFETY: `ctx.0` and `backend.0` are valid; `_buf` drops before `ctx` and `backend`.
    let buf_ptr = unsafe { ggml_backend_alloc_ctx_tensors(ctx.0, backend.0) };
    if buf_ptr.is_null() {
        return Err("ggml_backend_alloc_ctx_tensors failed on GPU during --require-gpu self-check".into());
    }
    let _buf = BufGuard(buf_ptr);

    let lhs: f32 = 1.5;
    let rhs: f32 = 2.5;
    let mut out: f32 = 0.0;
    // SAFETY: `a`, `b`, `c` are allocated 1-element `f32` GPU tensors backed by `_buf`; `gf` lives
    // inside `ctx.0`; `ggml_backend_graph_compute` executes synchronously before reading `out`.
    let status = unsafe {
        ggml_backend_tensor_set(
            a,
            (&lhs as *const f32).cast::<c_void>(),
            0,
            std::mem::size_of::<f32>(),
        );
        ggml_backend_tensor_set(
            b,
            (&rhs as *const f32).cast::<c_void>(),
            0,
            std::mem::size_of::<f32>(),
        );
        let gf = ggml_new_graph_custom(ctx.0, 8, false);
        if gf.is_null() {
            return Err("ggml_new_graph_custom returned null during --require-gpu self-check".into());
        }
        ggml_build_forward_expand(gf, c);
        let rc = ggml_backend_graph_compute(backend.0, gf);
        if rc == 0 {
            ggml_backend_tensor_get(
                c,
                (&mut out as *mut f32).cast::<c_void>(),
                0,
                std::mem::size_of::<f32>(),
            );
        }
        rc
    };
    if status != 0 {
        return Err(format!(
            "ggml GPU kernel self-check failed with ggml_status={status} (check CUDA SM/PTX compatibility)"
        ));
    }
    if !out.is_finite() || (out - 4.0f32).abs() > 1e-4 {
        return Err(format!(
            "ggml GPU kernel self-check produced unexpected result {out} (expected 4.0)"
        ));
    }
    Ok(())
}

/// Result of `cozy-llama --self-check` (`cr-361`).
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct SelfCheckReport {
    pub version: &'static str,
    pub llama: bool,
    pub mtmd: bool,
    pub backend: &'static str,
    pub tensor_overhead: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cuda_devices: Option<i32>,
}

/// Verifies this `cozy-llama` binary was compiled with `--features llama` + `libmtmd` and can
/// resolve `libggml`, `libllama`, `libmtmd`, and backend symbols.
///
/// When `require_gpu` is `false` (default, safe on CPU-only arm64/x86_64 CI runners), does NOT
/// invoke CUDA driver APIs or require `libcuda.so.1`/GPU hardware. When `require_gpu` is `true`
/// (GPU-host sidecar installs), also verifies the CUDA backend reports at least one usable device.
pub fn self_check(require_gpu: bool) -> Result<SelfCheckReport, String> {
    #[cfg(not(feature = "llama"))]
    {
        let _ = require_gpu;
        Err("cozy-llama was compiled without --features llama and cannot load models".to_owned())
    }

    #[cfg(feature = "llama")]
    {
        // SAFETY: `ggml_tensor_overhead` reads a compile-time constant from `libggml-base`.
        let tensor_overhead = unsafe { ggml_tensor_overhead() };
        if tensor_overhead == 0 {
            return Err("libggml reported zero tensor overhead".to_owned());
        }

        // SAFETY: `llama_model_default_params` is a pure value constructor in `libllama`
        // requiring no GPU hardware or driver initialization.
        let model_params = unsafe { llama_model_default_params() };
        std::hint::black_box(&model_params);

        #[cfg(not(cozy_llama_mtmd))]
        {
            return Err(
                "cozy-llama was compiled without libmtmd support (multimodal vision unavailable)"
                    .to_owned(),
            );
        }

        #[cfg(cozy_llama_mtmd)]
        {
            // SAFETY: `mtmd_context_params_default` is a pure value constructor in `libmtmd`
            // requiring no GPU hardware.
            let mtmd_params = unsafe { mtmd_context_params_default() };
            std::hint::black_box(&mtmd_params);
        }

        let backend = if cfg!(feature = "cuda") {
            "cuda"
        } else if cfg!(feature = "metal") {
            "metal"
        } else {
            "cpu"
        };

        #[cfg(feature = "cuda")]
        let cuda_devices = {
            // Confirm `libggml-cuda` symbol resolution without calling into `libcuda.so.1`.
            let sym_addr = ggml_backend_cuda_set_allocator as usize;
            if sym_addr == 0 {
                return Err("libggml-cuda symbol ggml_backend_cuda_set_allocator resolved to null".to_owned());
            }
            if require_gpu {
                // SAFETY: `ggml_backend_cuda_get_device_count` queries the CUDA runtime and
                // returns 0 when no usable GPU is available.
                let count = unsafe { ggml_backend_cuda_get_device_count() };
                if count <= 0 {
                    return Err(format!(
                        "CUDA backend reported {count} usable GPU devices (--require-gpu)"
                    ));
                }
                run_trivial_gpu_op_self_check()?;
                Some(count)
            } else {
                None
            }
        };

        #[cfg(not(feature = "cuda"))]
        let cuda_devices = {
            if require_gpu {
                #[cfg(all(feature = "metal", target_os = "macos"))]
                {
                    run_trivial_gpu_op_self_check()?;
                }
                #[cfg(not(all(feature = "metal", target_os = "macos")))]
                {
                    return Err(
                        "cozy-llama was compiled without a GPU backend (--features cuda or metal)"
                            .to_owned(),
                    );
                }
            }
            None
        };

        Ok(SelfCheckReport {
            version: env!("CARGO_PKG_VERSION"),
            llama: true,
            mtmd: cfg!(cozy_llama_mtmd),
            backend,
            tensor_overhead,
            cuda_devices,
        })
    }
}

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

    #[test]
    fn bindgen_test_layout_mtmd_input_text() {
        assert_eq!(size_of::<MtmdInputText>(), 24);
        assert_eq!(align_of::<MtmdInputText>(), 8);
        assert_eq!(offset_of!(MtmdInputText, text), 0);
        assert_eq!(offset_of!(MtmdInputText, text_len), 8);
        assert_eq!(offset_of!(MtmdInputText, add_special), 16);
        assert_eq!(offset_of!(MtmdInputText, parse_special), 17);
    }

    #[test]
    fn bindgen_test_layout_mtmd_context_params() {
        assert_eq!(size_of::<MtmdContextParams>(), 96);
        assert_eq!(align_of::<MtmdContextParams>(), 8);
        assert_eq!(offset_of!(MtmdContextParams, use_gpu), 0);
        assert_eq!(offset_of!(MtmdContextParams, device), 8);
        assert_eq!(offset_of!(MtmdContextParams, print_timings), 16);
        assert_eq!(offset_of!(MtmdContextParams, n_threads), 20);
        assert_eq!(offset_of!(MtmdContextParams, image_marker), 24);
        assert_eq!(offset_of!(MtmdContextParams, media_marker), 32);
        assert_eq!(offset_of!(MtmdContextParams, flash_attn_type), 40);
        assert_eq!(offset_of!(MtmdContextParams, warmup), 44);
        assert_eq!(offset_of!(MtmdContextParams, image_min_tokens), 48);
        assert_eq!(offset_of!(MtmdContextParams, image_max_tokens), 52);
        assert_eq!(offset_of!(MtmdContextParams, cb_eval), 56);
        assert_eq!(offset_of!(MtmdContextParams, cb_eval_user_data), 64);
        assert_eq!(offset_of!(MtmdContextParams, batch_max_tokens), 72);
        assert_eq!(offset_of!(MtmdContextParams, progress_callback), 80);
        assert_eq!(offset_of!(MtmdContextParams, progress_callback_user_data), 88);
        assert_eq!(size_of::<MtmdInputChunkType>(), size_of::<c_int>());
    }

    #[test]
    fn mtmd_bitmap_rejects_interior_nul_id_before_ffi_allocation() {
        let err = mtmd_bridge::OwnedMtmdBitmap::from_rgb(
            2,
            2,
            &[0u8; 12],
            Some("bad\0id"),
            false,
            false,
        )
        .err()
        .expect("interior NUL id must be rejected");
        assert!(err.contains("NUL"), "{err}");
    }
}
