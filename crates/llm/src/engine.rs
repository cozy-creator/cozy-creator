//! Real `libllama` inference engine (zero-GGUF TensorFS loading, optional raw GGUF A/B loading,
//! chunked prefill, token-by-token decode, UTF-8-safe stop-sequence streaming, and strict teardown).
//!
//! Pure-Rust components (`EngineConfig`, `GenerationStats`, `GenerationOutput`, `StopStreamBuffer`,
//! `parse_first_device`) compile and unit-test on CPU without `--features llama`. Live `libllama`
//! execution is compiled under `#[cfg(feature = "llama")]`.

use serde::{Deserialize, Serialize};

use crate::ffi::{LlamaFlashAttnType, MemoryBreakdown};

/// Configuration for loading and running a `libllama` model/context pair.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngineConfig {
    /// Context window length in tokens (`llama_context_params::n_ctx`).
    pub n_ctx: u32,
    /// Logical batch size for chunked prefill (`llama_context_params::n_batch`).
    pub n_batch: u32,
    /// Physical micro-batch size (`llama_context_params::n_ubatch`).
    pub n_ubatch: u32,
    /// Number of layers offloaded to GPU (`-1` = all layers, `0` = CPU only).
    pub n_gpu_layers: i32,
    /// Primary GPU ordinal (`llama_model_params::main_gpu`).
    pub main_gpu: i32,
    /// CPU thread count (`0` = keep libllama default).
    pub n_threads: i32,
    /// Flash Attention policy (`Auto`, `Disabled`, `Enabled`).
    #[serde(skip)]
    pub flash_attn: LlamaFlashAttnType,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            n_ctx: 4096,
            n_batch: 512,
            n_ubatch: 512,
            n_gpu_layers: if cfg!(feature = "cuda") { -1 } else { 0 },
            main_gpu: 0,
            n_threads: 0,
            flash_attn: LlamaFlashAttnType::Auto,
        }
    }
}

/// Errors returned by the `libllama` inference engine.
#[derive(Debug, thiserror::Error)]
pub enum EngineError {
    #[error("loader error: {0}")]
    Loader(#[from] crate::loader::LoadError),
    #[error("model load failed: {0}")]
    ModelLoad(String),
    #[error("context initialization failed: {0}")]
    ContextInit(String),
    #[error("tokenization failed: {0}")]
    Tokenize(String),
    #[error("prompt length ({prompt_tokens} tokens) exceeds context window ({n_ctx} tokens)")]
    ContextExceeded { prompt_tokens: usize, n_ctx: u32 },
    #[error("llama_decode failed during {phase} with code {code}")]
    DecodeFailed { code: i32, phase: &'static str },
    #[error("detokenization failed for token {token}: {detail}")]
    Detokenize { token: i32, detail: String },
    #[error("stream callback I/O error: {0}")]
    StreamIo(#[from] std::io::Error),
}

/// Phase timings and weight-transfer throughput for loading a model + initializing its context.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LoadTimings {
    /// Time spent building `GgufMetadataPlan` from a TensorFS checkpoint (0.0 for raw `.gguf`).
    pub metadata_plan_ms: f64,
    /// Cumulative time reading TensorFS shards into host staging (`None` for raw `.gguf`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub disk_to_host_ms: Option<f64>,
    /// Cumulative time copying tensor bytes into device buffers (`None` for raw `.gguf`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub host_to_device_ms: Option<f64>,
    /// Wall time of `llama_model_init_from_user` or `llama_model_load_from_file`.
    pub model_load_ms: f64,
    /// Wall time of `llama_init_from_model` (KV cache + compute scratch allocation).
    pub context_init_ms: f64,
    /// Total model weight bytes loaded.
    pub weight_bytes_loaded: u64,
    /// Effective model-load throughput in GB/s (`weight_bytes_loaded / (model_load_ms / 1000) / 1e9`).
    pub load_gbps: f64,
}

/// Telemetry from a completed (or cancelled) generation call.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct GenerationStats {
    pub prompt_tokens: u32,
    pub generated_tokens: u32,
    pub decode_steps: u32,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub ttft_ms: f64,
    pub total_ms: f64,
    pub prompt_tok_per_s: f64,
    pub decode_tok_per_s: f64,
    pub finish_reason: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub memory_breakdown: Option<MemoryBreakdown>,
}

/// Complete output of a generation call.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct GenerationOutput {
    pub text: String,
    pub tokens: Vec<i32>,
    pub stats: GenerationStats,
}

/// Parse the first CUDA device ordinal from TensorD's `devices` string (e.g. `"0"`, `"1,2"`, `""`).
pub fn parse_first_device(devices: &str) -> i32 {
    devices
        .split(',')
        .map(str::trim)
        .find(|s| !s.is_empty())
        .and_then(|s| s.parse::<i32>().ok())
        .filter(|&d| d >= 0)
        .unwrap_or(0)
}

/// Read peak host resident set size (`VmHWM`) in bytes from `/proc/self/status` on Linux.
pub fn peak_host_rss_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let status = std::fs::read_to_string("/proc/self/status").ok()?;
        parse_proc_status_vm_hwm_bytes(&status)
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// Parse `VmHWM:` from Linux `/proc/self/status` contents into bytes.
pub fn parse_proc_status_vm_hwm_bytes(status: &str) -> Option<u64> {
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            let mut parts = rest.split_whitespace();
            let val: u64 = parts.next()?.parse().ok()?;
            let unit = parts.next().unwrap_or("kB");
            return match unit {
                "kB" | "KB" => val.checked_mul(1024),
                "mB" | "MB" => val.checked_mul(1024 * 1024),
                "B" => Some(val),
                _ => None,
            };
        }
    }
    None
}

/// Incremental UTF-8 decoder and stop-sequence holdback buffer for token-by-token streaming.
///
/// Guarantees:
/// - Multi-byte UTF-8 sequences split across consecutive BPE tokens are buffered until complete
///   and never emit spurious replacement characters mid-stream.
/// - When stop sequences are configured, up to `max_stop_len - 1` trailing bytes are held back so
///   a stop sequence (or partial prefix of one) is never prematurely flushed to the client.
pub struct StopStreamBuffer {
    stops: Vec<String>,
    holdback_bytes: usize,
    pending_bytes: Vec<u8>,
    pending_text: String,
    stopped: bool,
}

impl StopStreamBuffer {
    pub fn new(stops: &[String]) -> Self {
        let filtered: Vec<String> = stops
            .iter()
            .filter(|s| !s.is_empty())
            .cloned()
            .collect();
        let max_len = filtered.iter().map(String::len).max().unwrap_or(0);
        Self {
            stops: filtered,
            holdback_bytes: max_len.saturating_sub(1),
            pending_bytes: Vec::new(),
            pending_text: String::new(),
            stopped: false,
        }
    }

    /// Feed raw bytes from one decoded token piece.
    ///
    /// Returns `(delta_to_emit, matched_stop)`. Once `matched_stop` is `true`, subsequent calls
    /// return `(String::new(), true)`.
    pub fn push_bytes(&mut self, bytes: &[u8]) -> (String, bool) {
        if self.stopped {
            return (String::new(), true);
        }
        self.pending_bytes.extend_from_slice(bytes);
        self.drain_valid_utf8();

        if let Some(pos) = self.earliest_stop_pos() {
            let emitted = self.pending_text[..pos].to_owned();
            self.pending_text.clear();
            self.pending_bytes.clear();
            self.stopped = true;
            return (emitted, true);
        }

        if self.pending_text.len() <= self.holdback_bytes {
            return (String::new(), false);
        }

        let target = self.pending_text.len() - self.holdback_bytes;
        let split_at = floor_char_boundary(&self.pending_text, target);
        if split_at == 0 {
            return (String::new(), false);
        }
        let emitted: String = self.pending_text.drain(..split_at).collect();
        (emitted, false)
    }

    /// Flush any remaining buffered bytes/text at end-of-generation (EOG, max_tokens, or cancel).
    pub fn finish(&mut self) -> String {
        if self.stopped {
            return String::new();
        }
        if !self.pending_bytes.is_empty() {
            let tail = String::from_utf8_lossy(&self.pending_bytes);
            self.pending_text.push_str(&tail);
            self.pending_bytes.clear();
        }
        if let Some(pos) = self.earliest_stop_pos() {
            self.pending_text.truncate(pos);
            self.stopped = true;
        }
        std::mem::take(&mut self.pending_text)
    }

    fn earliest_stop_pos(&self) -> Option<usize> {
        self.stops
            .iter()
            .filter_map(|stop| self.pending_text.find(stop.as_str()))
            .min()
    }

    fn drain_valid_utf8(&mut self) {
        loop {
            match std::str::from_utf8(&self.pending_bytes) {
                Ok(valid) => {
                    self.pending_text.push_str(valid);
                    self.pending_bytes.clear();
                    break;
                }
                Err(err) => {
                    let valid_up_to = err.valid_up_to();
                    if valid_up_to > 0 {
                        let prefix = std::str::from_utf8(&self.pending_bytes[..valid_up_to])
                            .expect("valid_up_to guaranteed by Utf8Error");
                        self.pending_text.push_str(prefix);
                        self.pending_bytes.drain(..valid_up_to);
                    }
                    match err.error_len() {
                        Some(bad_len) => {
                            self.pending_text.push('\u{FFFD}');
                            self.pending_bytes.drain(..bad_len);
                        }
                        // Incomplete multi-byte sequence at tail; wait for next token.
                        None => break,
                    }
                }
            }
        }
    }
}

fn floor_char_boundary(s: &str, mut idx: usize) -> usize {
    if idx >= s.len() {
        return s.len();
    }
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

// --------------------------------------------------------------------------- live libllama engine

#[cfg(feature = "llama")]
#[allow(unsafe_code)]
pub mod live {
    //! Live `libllama` model/context wrapper with strict RAII teardown order.

    use std::ffi::{c_char, c_void, CStr, CString};
    use std::io;
    use std::path::Path;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, OnceLock};
    use std::time::Instant;

    use tensorfs::store::Checkpoint;

    use super::{
        EngineConfig, EngineError, GenerationOutput, GenerationStats, LoadTimings, StopStreamBuffer,
    };
    use crate::allocator::AllocatorBridge;
    use crate::ffi;
    use crate::loader::{self, GgufMetadataPlan};
    use crate::server::GenerationRequest;

    static LLAMA_BACKEND_INIT: OnceLock<()> = OnceLock::new();

    /// Initialize `libllama` + `ggml` backends once per process.
    ///
    /// When using `--features cuda,llama`, callers MUST call
    /// `AllocatorBridge::install_on_ggml_cuda(device)` BEFORE the first call to `init_backend()`.
    pub fn init_backend() {
        LLAMA_BACKEND_INIT.get_or_init(|| {
            // SAFETY: Called once per process via `OnceLock` before any model/context creation.
            unsafe {
                ffi::llama_backend_init();
            }
        });
    }

    struct SamplerGuard {
        ptr: *mut ffi::LlamaSampler,
    }

    impl Drop for SamplerGuard {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                // SAFETY: `self.ptr` was allocated by `llama_sampler_chain_init` and is freed once.
                unsafe {
                    ffi::llama_sampler_free(self.ptr);
                }
            }
        }
    }

    /// Live `libllama` model + context pair.
    ///
    /// Strict teardown invariant enforced in [`Drop`]: `llama_free(ctx)` ALWAYS runs BEFORE
    /// `llama_model_free(model)`, releasing every KV cache, compute pool, cuBLAS workspace, and
    /// weight buffer before the caller verifies `active_allocations == 0` and uninstalls the
    /// external `varena` allocator.
    pub struct LlamaEngine {
        ctx: *mut ffi::LlamaContext,
        model: *mut ffi::LlamaModel,
        vocab: *const ffi::LlamaVocab,
        n_ctx: u32,
        n_batch: u32,
        filled_bytes: u64,
        model_size_bytes: u64,
        model_desc: String,
        device: i32,
        load_timings: LoadTimings,
        // Keep the bridge alive at least as long as `ctx` and `model` so `ggml-cuda` free
        // callbacks invoked during `Drop` always observe a live `AllocatorBridge`.
        _allocator: Option<Arc<AllocatorBridge>>,
    }

    // SAFETY: `LlamaEngine` owns exclusive access to its `llama_context` and `llama_model`;
    // all inference calls require `&mut self`, preventing concurrent mutable access.
    unsafe impl Send for LlamaEngine {}

    impl Drop for LlamaEngine {
        fn drop(&mut self) {
            // SAFETY: Strict teardown order — free context (KV/scratch/backend pools) BEFORE model
            // (weight buffers). Both pointers are non-aliased and nulled after freeing.
            unsafe {
                if !self.ctx.is_null() {
                    ffi::llama_free(self.ctx);
                    self.ctx = std::ptr::null_mut();
                }
                if !self.model.is_null() {
                    ffi::llama_model_free(self.model);
                    self.model = std::ptr::null_mut();
                }
            }
        }
    }

    impl LlamaEngine {
        /// Load a model directly from a TensorFS `cozytensors` checkpoint in memory (zero `.gguf`
        /// files written to disk) via `llama_model_init_from_user`.
        pub fn load_from_checkpoint(
            checkpoint: &Checkpoint,
            plan: &GgufMetadataPlan,
            config: &EngineConfig,
            allocator: Option<Arc<AllocatorBridge>>,
        ) -> Result<Self, EngineError> {
            init_backend();

            let t_model = Instant::now();
            let gguf = loader::live::build_gguf_context(plan)?;
            let mut fill_ctx = loader::live::FillContext::new(checkpoint, plan);
            let mparams = build_model_params(config);

            // SAFETY: `gguf.gguf` is a valid in-memory `gguf_context`, `fill_tensor_data` is an
            // unwind-safe C-ABI callback, and `fill_ctx` outlives `llama_model_init_from_user`.
            let model = unsafe {
                ffi::llama_model_init_from_user(
                    gguf.gguf,
                    Some(loader::live::fill_tensor_data),
                    (&mut fill_ctx as *mut loader::live::FillContext<'_>).cast::<c_void>(),
                    mparams,
                )
            };

            // Release temporary GGUF/ggml descriptor metadata immediately after model load.
            drop(gguf);
            let model_load_ms = t_model.elapsed().as_secs_f64() * 1000.0;

            if let Some(fill_err) = fill_ctx.error() {
                if !model.is_null() {
                    // SAFETY: Free partially initialized model before surfacing tensor fill error.
                    unsafe {
                        ffi::llama_model_free(model);
                    }
                }
                return Err(EngineError::ModelLoad(format!(
                    "tensor fill failed: {fill_err}"
                )));
            }
            if model.is_null() {
                return Err(EngineError::ModelLoad(
                    "llama_model_init_from_user returned null".into(),
                ));
            }

            let filled_bytes = fill_ctx.filled_bytes();
            let load_gbps = if model_load_ms > 0.0 {
                (filled_bytes as f64) / (model_load_ms / 1000.0) / 1e9
            } else {
                0.0
            };
            let timings = LoadTimings {
                metadata_plan_ms: 0.0,
                disk_to_host_ms: Some(fill_ctx.disk_to_host_ms()),
                host_to_device_ms: Some(fill_ctx.host_to_device_ms()),
                model_load_ms,
                context_init_ms: 0.0,
                weight_bytes_loaded: filled_bytes,
                load_gbps,
            };
            Self::finish_init(model, filled_bytes, timings, config, allocator)
        }

        /// Load a model from a raw `.gguf` file on disk via `llama_model_load_from_file`
        /// (for A/B parity testing against stock `llama-cli` / `llama-server`).
        pub fn load_from_gguf_file(
            path: &Path,
            config: &EngineConfig,
            allocator: Option<Arc<AllocatorBridge>>,
        ) -> Result<Self, EngineError> {
            init_backend();

            let path_str = path.to_str().ok_or_else(|| {
                EngineError::ModelLoad(format!("non-UTF-8 GGUF path: {}", path.display()))
            })?;
            let cpath = CString::new(path_str).map_err(|_| {
                EngineError::ModelLoad(format!("GGUF path contains NUL: {path_str}"))
            })?;
            let mparams = build_model_params(config);
            let t_model = Instant::now();

            // SAFETY: `cpath` is a valid NUL-terminated string and `mparams` came from
            // `llama_model_default_params()`.
            let model = unsafe { ffi::llama_model_load_from_file(cpath.as_ptr(), mparams) };
            let model_load_ms = t_model.elapsed().as_secs_f64() * 1000.0;
            if model.is_null() {
                return Err(EngineError::ModelLoad(format!(
                    "llama_model_load_from_file returned null for {}",
                    path.display()
                )));
            }
            // SAFETY: `model` is non-null and valid.
            let model_size = unsafe { ffi::llama_model_size(model) };
            let load_gbps = if model_load_ms > 0.0 {
                (model_size as f64) / (model_load_ms / 1000.0) / 1e9
            } else {
                0.0
            };
            let timings = LoadTimings {
                metadata_plan_ms: 0.0,
                disk_to_host_ms: None,
                host_to_device_ms: None,
                model_load_ms,
                context_init_ms: 0.0,
                weight_bytes_loaded: model_size,
                load_gbps,
            };
            Self::finish_init(model, model_size, timings, config, allocator)
        }

        fn finish_init(
            model: *mut ffi::LlamaModel,
            filled_bytes: u64,
            mut load_timings: LoadTimings,
            config: &EngineConfig,
            allocator: Option<Arc<AllocatorBridge>>,
        ) -> Result<Self, EngineError> {
            // SAFETY: `model` is non-null.
            let vocab = unsafe { ffi::llama_model_get_vocab(model) };
            if vocab.is_null() {
                // SAFETY: Free `model` on error path.
                unsafe { ffi::llama_model_free(model) };
                return Err(EngineError::ModelLoad(
                    "llama_model_get_vocab returned null".into(),
                ));
            }

            let cparams = build_context_params(config);
            let t_ctx = Instant::now();
            // SAFETY: `model` is valid and `cparams` came from `llama_context_default_params()`.
            let ctx = unsafe { ffi::llama_init_from_model(model, cparams) };
            load_timings.context_init_ms = t_ctx.elapsed().as_secs_f64() * 1000.0;
            if ctx.is_null() {
                // SAFETY: Free `model` before returning context initialization error.
                unsafe { ffi::llama_model_free(model) };
                return Err(EngineError::ContextInit(
                    "llama_init_from_model returned null".into(),
                ));
            }

            // SAFETY: `ctx` and `model` are non-null and valid.
            let n_ctx = unsafe { ffi::llama_n_ctx(ctx) };
            // SAFETY: `ctx` is non-null and valid.
            let n_batch = unsafe { ffi::llama_n_batch(ctx) };
            // SAFETY: `model` is non-null and valid.
            let model_size_bytes = unsafe { ffi::llama_model_size(model) };
            let model_desc = read_model_desc(model);

            Ok(Self {
                ctx,
                model,
                vocab,
                n_ctx,
                n_batch,
                filled_bytes,
                model_size_bytes,
                model_desc,
                device: config.main_gpu,
                load_timings,
                _allocator: allocator,
            })
        }

        pub fn n_ctx(&self) -> u32 {
            self.n_ctx
        }

        pub fn n_batch(&self) -> u32 {
            self.n_batch
        }

        pub fn filled_bytes(&self) -> u64 {
            self.filled_bytes
        }

        pub fn model_size_bytes(&self) -> u64 {
            self.model_size_bytes
        }

        pub fn model_desc(&self) -> &str {
            &self.model_desc
        }

        pub fn device(&self) -> i32 {
            self.device
        }

        pub fn load_timings(&self) -> &LoadTimings {
            &self.load_timings
        }

        pub fn set_metadata_plan_ms(&mut self, metadata_plan_ms: f64) {
            self.load_timings.metadata_plan_ms = metadata_plan_ms;
        }

        /// Query `cozy_llama_get_memory_breakdown` (when `csrc/llama_shim.cpp` was linked).
        pub fn memory_breakdown(&self) -> Option<ffi::MemoryBreakdown> {
            #[cfg(cozy_llama_shim)]
            {
                // SAFETY: Query entry count with null output buffer.
                let total = unsafe {
                    ffi::cozy_llama_get_memory_breakdown(self.ctx, std::ptr::null_mut(), 0)
                };
                if total == 0 {
                    return Some(ffi::MemoryBreakdown::default());
                }
                let mut entries = vec![
                    ffi::LlamaMemoryBreakdownEntry {
                        buft_name: std::ptr::null(),
                        is_host: false,
                        model: 0,
                        context: 0,
                        compute: 0,
                    };
                    total
                ];
                // SAFETY: `entries` has capacity `total` for the breakdown snapshot.
                let count = unsafe {
                    ffi::cozy_llama_get_memory_breakdown(
                        self.ctx,
                        entries.as_mut_ptr(),
                        entries.len(),
                    )
                };
                let valid = count.min(entries.len());
                // SAFETY: `buft_name` pointers returned by `ggml_backend_buft_name` are valid C strings.
                Some(unsafe { ffi::MemoryBreakdown::from_raw_entries(&entries[..valid]) })
            }
            #[cfg(not(cozy_llama_shim))]
            {
                None
            }
        }

        /// Tokenize `text` using the model's vocabulary.
        pub fn tokenize(
            &self,
            text: &str,
            add_special: bool,
            parse_special: bool,
        ) -> Result<Vec<ffi::LlamaToken>, EngineError> {
            let text_len = i32::try_from(text.len())
                .map_err(|_| EngineError::Tokenize("prompt exceeds i32::MAX bytes".into()))?;
            let text_ptr = text.as_ptr().cast::<c_char>();

            // Pass 1: query required token count.
            // SAFETY: Passing `tokens = NULL, n_tokens_max = 0` queries the negative token count.
            let needed = unsafe {
                ffi::llama_tokenize(
                    self.vocab,
                    text_ptr,
                    text_len,
                    std::ptr::null_mut(),
                    0,
                    add_special,
                    parse_special,
                )
            };
            if needed == i32::MIN {
                return Err(EngineError::Tokenize("token count overflow".into()));
            }
            let cap = if needed < 0 {
                needed.checked_neg().ok_or_else(|| {
                    EngineError::Tokenize("token count negation overflow".into())
                })?
            } else {
                needed
            };
            if cap == 0 {
                return Ok(Vec::new());
            }

            let mut tokens = vec![0 as ffi::LlamaToken; cap as usize];
            // Pass 2: fill token buffer.
            // SAFETY: `tokens` has length `cap` matching `n_tokens_max`.
            let written = unsafe {
                ffi::llama_tokenize(
                    self.vocab,
                    text_ptr,
                    text_len,
                    tokens.as_mut_ptr(),
                    cap,
                    add_special,
                    parse_special,
                )
            };
            if written < 0 {
                return Err(EngineError::Tokenize(format!(
                    "llama_tokenize returned {written} for buffer capacity {cap}"
                )));
            }
            tokens.truncate(written as usize);
            Ok(tokens)
        }

        /// Convert a single token ID into its raw byte piece.
        pub fn token_to_bytes(&self, token: ffi::LlamaToken) -> Result<Vec<u8>, EngineError> {
            let mut stack_buf = [0u8; 64];
            // SAFETY: `self.vocab` is valid and `stack_buf` has 64 writable bytes.
            let n = unsafe {
                ffi::llama_token_to_piece(
                    self.vocab,
                    token,
                    stack_buf.as_mut_ptr().cast::<c_char>(),
                    stack_buf.len() as i32,
                    0,
                    false,
                )
            };
            if n >= 0 {
                return Ok(stack_buf[..n as usize].to_vec());
            }
            let needed = n.checked_neg().ok_or_else(|| EngineError::Detokenize {
                token,
                detail: "negative buffer length overflow".into(),
            })? as usize;
            let mut heap_buf = vec![0u8; needed];
            // SAFETY: `heap_buf` has `needed` writable bytes.
            let n2 = unsafe {
                ffi::llama_token_to_piece(
                    self.vocab,
                    token,
                    heap_buf.as_mut_ptr().cast::<c_char>(),
                    needed as i32,
                    0,
                    false,
                )
            };
            if n2 < 0 {
                return Err(EngineError::Detokenize {
                    token,
                    detail: format!("llama_token_to_piece returned {n2} after resize to {needed}"),
                });
            }
            heap_buf.truncate(n2 as usize);
            Ok(heap_buf)
        }

        /// Run full tokenize → chunked prefill → token-by-token decode, streaming valid UTF-8
        /// deltas via `on_delta` while honoring `max_tokens`, `temperature`, `top_p`, `seed`,
        /// stop sequences, and optional cancellation.
        pub fn generate<F>(
            &mut self,
            req: &GenerationRequest,
            cancel: Option<&AtomicBool>,
            mut on_delta: F,
        ) -> Result<GenerationOutput, EngineError>
        where
            F: FnMut(&str) -> io::Result<()>,
        {
            let t_start = Instant::now();

            // Clear KV / recurrent state from any previous request on this context.
            // SAFETY: `self.ctx` is valid and exclusively borrowed via `&mut self`.
            unsafe {
                let mem = ffi::llama_get_memory(self.ctx);
                if !mem.is_null() {
                    ffi::llama_memory_clear(mem, true);
                }
            }

            let mut prompt_tokens = self.tokenize(&req.prompt, true, true)?;
            if prompt_tokens.is_empty() {
                // SAFETY: `self.vocab` is valid.
                let bos = unsafe { ffi::llama_vocab_bos(self.vocab) };
                if bos != ffi::LLAMA_TOKEN_NULL {
                    prompt_tokens.push(bos);
                } else {
                    return Err(EngineError::Tokenize(
                        "prompt tokenized to 0 tokens and vocab has no BOS token".into(),
                    ));
                }
            }

            let n_prompt = prompt_tokens.len();
            if n_prompt >= self.n_ctx as usize {
                return Err(EngineError::ContextExceeded {
                    prompt_tokens: n_prompt,
                    n_ctx: self.n_ctx,
                });
            }

            let sampler = build_sampler(req)?;

            // Chunked prefill (respects `n_batch` even for prompts > n_batch).
            let batch_cap = (self.n_batch as usize).max(1);
            let mut offset = 0usize;
            while offset < n_prompt {
                if is_cancelled(cancel) {
                    return Ok(GenerationOutput {
                        text: String::new(),
                        tokens: Vec::new(),
                        stats: GenerationStats {
                            prompt_tokens: n_prompt as u32,
                            total_ms: t_start.elapsed().as_secs_f64() * 1000.0,
                            finish_reason: "cancelled".into(),
                            memory_breakdown: self.memory_breakdown(),
                            ..GenerationStats::default()
                        },
                    });
                }
                let end = (offset + batch_cap).min(n_prompt);
                let chunk = &mut prompt_tokens[offset..end];
                // SAFETY: `chunk` is live for the duration of `llama_decode`; `llama_batch_get_one`
                // sets `pos = NULL` (auto-tracked) and `logits = NULL` (outputs logits for last token).
                let rc = unsafe {
                    let batch = ffi::llama_batch_get_one(chunk.as_mut_ptr(), chunk.len() as i32);
                    ffi::llama_decode(self.ctx, batch)
                };
                if rc != 0 {
                    return Err(EngineError::DecodeFailed {
                        code: rc,
                        phase: "prefill",
                    });
                }
                offset = end;
            }

            let prefill_ms = t_start.elapsed().as_secs_f64() * 1000.0;

            if is_cancelled(cancel) {
                return Ok(GenerationOutput {
                    text: String::new(),
                    tokens: Vec::new(),
                    stats: GenerationStats {
                        prompt_tokens: n_prompt as u32,
                        prefill_ms,
                        total_ms: t_start.elapsed().as_secs_f64() * 1000.0,
                        prompt_tok_per_s: if prefill_ms > 0.0 {
                            (n_prompt as f64) / (prefill_ms / 1000.0)
                        } else {
                            0.0
                        },
                        finish_reason: "cancelled".into(),
                        memory_breakdown: self.memory_breakdown(),
                        ..GenerationStats::default()
                    },
                });
            }

            // Sample first token from the last prompt token's logits (index -1).
            // SAFETY: Prefill succeeded with logits enabled for the final token; `sampler.ptr` is valid.
            let mut next_token = unsafe { ffi::llama_sampler_sample(sampler.ptr, self.ctx, -1) };
            let ttft_ms = t_start.elapsed().as_secs_f64() * 1000.0;

            let max_gen = req
                .max_tokens
                .min((self.n_ctx as usize).saturating_sub(n_prompt) as u32);
            let mut generated_tokens = Vec::with_capacity(max_gen as usize);
            let mut full_text = String::new();
            let mut stop_buf = StopStreamBuffer::new(&req.stop);
            let mut finish_reason = "length";
            let mut decode_steps = 0u32;

            let t_decode = Instant::now();
            for step in 0..max_gen {
                if is_cancelled(cancel) {
                    finish_reason = "cancelled";
                    break;
                }
                // SAFETY: `self.vocab` is valid.
                if unsafe { ffi::llama_vocab_is_eog(self.vocab, next_token) } {
                    finish_reason = "stop";
                    break;
                }

                generated_tokens.push(next_token);
                let piece = self.token_to_bytes(next_token)?;
                let (delta, hit_stop) = stop_buf.push_bytes(&piece);
                if !delta.is_empty() {
                    full_text.push_str(&delta);
                    on_delta(&delta)?;
                }
                if hit_stop {
                    finish_reason = "stop";
                    break;
                }

                if step + 1 >= max_gen {
                    finish_reason = "length";
                    break;
                }

                // Re-check cancellation before launching the next GPU forward pass.
                if is_cancelled(cancel) {
                    finish_reason = "cancelled";
                    break;
                }

                let mut single = [next_token];
                // SAFETY: `single` is live for the `llama_decode` call.
                let rc = unsafe {
                    let batch = ffi::llama_batch_get_one(single.as_mut_ptr(), 1);
                    ffi::llama_decode(self.ctx, batch)
                };
                if rc != 0 {
                    return Err(EngineError::DecodeFailed {
                        code: rc,
                        phase: "decode",
                    });
                }
                decode_steps += 1;
                // SAFETY: Single-token decode succeeded; sample from index -1.
                next_token = unsafe { ffi::llama_sampler_sample(sampler.ptr, self.ctx, -1) };
            }
            let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;

            let tail = stop_buf.finish();
            if !tail.is_empty() {
                full_text.push_str(&tail);
                on_delta(&tail)?;
            }

            let total_ms = t_start.elapsed().as_secs_f64() * 1000.0;
            let prompt_tok_per_s = if prefill_ms > 0.0 {
                (n_prompt as f64) / (prefill_ms / 1000.0)
            } else {
                0.0
            };
            let decode_tok_per_s = if decode_ms > 0.0 && decode_steps > 0 {
                f64::from(decode_steps) / (decode_ms / 1000.0)
            } else {
                0.0
            };

            let n_generated = generated_tokens.len() as u32;

            Ok(GenerationOutput {
                text: full_text,
                tokens: generated_tokens,
                stats: GenerationStats {
                    prompt_tokens: n_prompt as u32,
                    generated_tokens: n_generated,
                    decode_steps,
                    prefill_ms,
                    decode_ms,
                    ttft_ms,
                    total_ms,
                    prompt_tok_per_s,
                    decode_tok_per_s,
                    finish_reason: finish_reason.to_owned(),
                    memory_breakdown: self.memory_breakdown(),
                },
            })
        }
    }

    fn is_cancelled(cancel: Option<&AtomicBool>) -> bool {
        cancel.is_some_and(|flag| flag.load(Ordering::Acquire))
    }

    fn build_model_params(config: &EngineConfig) -> ffi::LlamaModelParams {
        // SAFETY: Always initialize from `llama_model_default_params()` to preserve ABI defaults.
        let mut params = unsafe { ffi::llama_model_default_params() };
        params.n_gpu_layers = config.n_gpu_layers;
        params.split_mode = ffi::LlamaSplitMode::None.to_raw();
        params.main_gpu = config.main_gpu;
        params
    }

    fn build_context_params(config: &EngineConfig) -> ffi::LlamaContextParams {
        // SAFETY: Always initialize from `llama_context_default_params()` to preserve ABI defaults.
        let mut params = unsafe { ffi::llama_context_default_params() };
        params.n_ctx = config.n_ctx;
        params.n_batch = config.n_batch.max(1);
        params.n_ubatch = config.n_ubatch.min(params.n_batch).max(1);
        params.n_seq_max = 1;
        params.flash_attn_type = config.flash_attn.to_raw();
        params.offload_kqv = config.n_gpu_layers != 0;
        params.no_perf = true;
        if config.n_threads > 0 {
            params.n_threads = config.n_threads;
            params.n_threads_batch = config.n_threads;
        }
        params
    }

    fn build_sampler(req: &GenerationRequest) -> Result<SamplerGuard, EngineError> {
        // SAFETY: `llama_sampler_chain_default_params` and `llama_sampler_chain_init` have no preconditions.
        let chain = unsafe {
            let sparams = ffi::llama_sampler_chain_default_params();
            ffi::llama_sampler_chain_init(sparams)
        };
        if chain.is_null() {
            return Err(EngineError::ContextInit(
                "llama_sampler_chain_init returned null".into(),
            ));
        }
        let guard = SamplerGuard { ptr: chain };
        // SAFETY: `guard.ptr` is a valid sampler chain; each `llama_sampler_chain_add` transfers
        // ownership of the child sampler into `guard.ptr`.
        unsafe {
            if req.temperature <= 0.0 {
                ffi::llama_sampler_chain_add(guard.ptr, ffi::llama_sampler_init_greedy());
            } else {
                if req.top_p < 1.0 {
                    ffi::llama_sampler_chain_add(guard.ptr, ffi::llama_sampler_init_top_p(req.top_p, 1));
                }
                ffi::llama_sampler_chain_add(guard.ptr, ffi::llama_sampler_init_temp(req.temperature));
                ffi::llama_sampler_chain_add(guard.ptr, ffi::llama_sampler_init_dist(req.seed));
            }
        }
        Ok(guard)
    }

    fn read_model_desc(model: *const ffi::LlamaModel) -> String {
        let mut buf = [0u8; 256];
        // SAFETY: `model` is valid and `buf` has 256 writable bytes.
        let n = unsafe {
            ffi::llama_model_desc(model, buf.as_mut_ptr().cast::<c_char>(), buf.len())
        };
        if n <= 0 {
            return String::new();
        }
        CStr::from_bytes_until_nul(&buf)
            .map(|cstr| cstr.to_string_lossy().into_owned())
            .unwrap_or_else(|_| {
                let len = (n as usize).min(buf.len());
                String::from_utf8_lossy(&buf[..len]).into_owned()
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_first_device_handles_empty_single_and_csv() {
        assert_eq!(parse_first_device(""), 0);
        assert_eq!(parse_first_device("0"), 0);
        assert_eq!(parse_first_device("2"), 2);
        assert_eq!(parse_first_device(" 1 , 3 "), 1);
        assert_eq!(parse_first_device("-1"), 0);
        assert_eq!(parse_first_device("bad"), 0);
    }

    #[test]
    fn stop_stream_buffer_reassembles_split_utf8_without_replacement() {
        // 4-byte emoji '🚀' = [0xF0, 0x9F, 0x9A, 0x80] split across 2 tokens.
        let mut buf = StopStreamBuffer::new(&[]);
        let (d1, stop1) = buf.push_bytes(&[b'h', b'i', b' ', 0xF0, 0x9F]);
        assert_eq!(d1, "hi ");
        assert!(!stop1);

        let (d2, stop2) = buf.push_bytes(&[0x9A, 0x80, b'!']);
        assert_eq!(d2, "🚀!");
        assert!(!stop2);

        assert_eq!(buf.finish(), "");
    }

    #[test]
    fn stop_stream_buffer_matches_stop_sequence_spanning_multiple_tokens() {
        let mut buf = StopStreamBuffer::new(&["<|end|>".to_owned(), "\n\n".to_owned()]);
        let mut emitted = String::new();

        let (d, s) = buf.push_bytes(b"Hello ");
        assert!(!s);
        emitted.push_str(&d);

        let (d, s) = buf.push_bytes(b"world<|");
        assert!(!s);
        emitted.push_str(&d);
        assert!(!emitted.contains("<|"), "must not leak partial stop prefix");

        let (d, s) = buf.push_bytes(b"end|>trailing");
        assert!(s, "must stop once full sequence arrives");
        emitted.push_str(&d);
        emitted.push_str(&buf.finish());

        assert_eq!(emitted, "Hello world");
    }

    #[test]
    fn stop_stream_buffer_flushes_non_matching_partial_prefix_on_finish() {
        let mut buf = StopStreamBuffer::new(&["STOP".to_owned()]);
        let mut emitted = String::new();

        let (d, s) = buf.push_bytes(b"almost STO");
        assert!(!s);
        emitted.push_str(&d);
        assert_eq!(emitted, "almost ");

        emitted.push_str(&buf.finish());
        assert_eq!(emitted, "almost STO");
    }

    #[test]
    fn parses_proc_status_vm_hwm_bytes() {
        let sample = "Name:\tcozy-llm\nVmPeak:\t  512000 kB\nVmHWM:\t  123456 kB\nVmRSS:\t  100000 kB\n";
        assert_eq!(
            parse_proc_status_vm_hwm_bytes(sample),
            Some(123_456 * 1024)
        );
        assert_eq!(parse_proc_status_vm_hwm_bytes("VmHWM:\t4 MB\n"), Some(4 * 1024 * 1024));
        assert_eq!(parse_proc_status_vm_hwm_bytes("Name:\tempty\n"), None);
        #[cfg(target_os = "linux")]
        assert!(peak_host_rss_bytes().is_some_and(|b| b > 0));
    }
}
