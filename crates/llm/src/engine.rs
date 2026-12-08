//! Real `libllama` inference engine (zero-GGUF TensorFS loading, optional raw GGUF A/B loading,
//! chunked prefill, token-by-token decode, UTF-8-safe stop-sequence streaming, and strict teardown).
//!
//! Pure-Rust components (`EngineConfig`, `GenerationStats`, `GenerationOutput`, `StopStreamBuffer`,
//! `parse_first_device`) compile and unit-test on CPU without `--features llama`. Live `libllama`
//! execution is compiled under `#[cfg(feature = "llama")]`.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};
use tensorfs::sha256::hex_digest;

use crate::ffi::{
    GgmlTypeId, LlamaFlashAttnType, MemoryBreakdown, GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_F32,
};
use crate::vision::{TOKEN_TAG_TEXT, TOKEN_TAG_VISION};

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
    /// Optional `mmproj` GGUF projector path for `libmtmd` multimodal vision conditioning.
    #[serde(default)]
    pub mmproj_path: Option<PathBuf>,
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
            mmproj_path: None,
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
    #[error("hidden-state extraction failed: {0}")]
    HiddenState(String),
    #[error("multimodal vision error: {0}")]
    Vision(#[from] crate::vision::VisionError),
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

// --------------------------------------------------------------------------- intermediate hidden states

/// Output element dtype for extracted hidden states.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum HiddenStateDtype {
    #[default]
    Bf16,
    F32,
}

impl HiddenStateDtype {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::F32 => "f32",
        }
    }

    pub const fn safetensors_dtype(self) -> &'static str {
        match self {
            Self::Bf16 => "BF16",
            Self::F32 => "F32",
        }
    }

    pub const fn element_bytes(self) -> usize {
        match self {
            Self::Bf16 => 2,
            Self::F32 => 4,
        }
    }

    pub fn parse(s: &str) -> Result<Self, EngineError> {
        match s.to_ascii_lowercase().as_str() {
            "bf16" | "bfloat16" => Ok(Self::Bf16),
            "f32" | "fp32" | "float32" => Ok(Self::F32),
            other => Err(EngineError::HiddenState(format!(
                "unsupported hidden-state dtype `{other}` (expected `bf16` or `f32`)"
            ))),
        }
    }
}

/// On-disk spool artifact format for extracted hidden states.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum HiddenStateSpoolFormat {
    #[default]
    Safetensors,
    Bin,
}

impl HiddenStateSpoolFormat {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Safetensors => "safetensors",
            Self::Bin => "bin",
        }
    }

    pub const fn default_filename(self) -> &'static str {
        match self {
            Self::Safetensors => "hidden_states.safetensors",
            Self::Bin => "hidden_states.bin",
        }
    }

    pub fn parse(s: &str) -> Result<Self, EngineError> {
        match s.to_ascii_lowercase().as_str() {
            "safetensors" => Ok(Self::Safetensors),
            "bin" | "raw" => Ok(Self::Bin),
            other => Err(EngineError::HiddenState(format!(
                "unsupported spool format `{other}` (expected `safetensors` or `bin`)"
            ))),
        }
    }
}

/// Which tensor in the `llama.cpp` compute graph to capture during hidden-state extraction.
///
/// Note on `llama.cpp` vs HuggingFace layer numbering:
/// - `llama.cpp` names each transformer block's pre-final-norm output `"l_out-{i}"` (0-based block
///   index `0..n_layer`).
/// - HuggingFace `outputs.hidden_states[0]` is token embeddings (`inp_embd`) and
///   `outputs.hidden_states[k]` (`k >= 1`) is the output after the `k`-th block (`l_out-{k - 1}`).
///   Use [`HiddenStateTarget::from_hf_hidden_state`] when translating a 1-based HF index (e.g.,
///   MiniMax-H3's `outputs.hidden_states[50]` -> `l_out-49`), or [`HiddenStateTarget::LayerOut`]
///   for direct `l_out-{layer}` targeting.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", content = "index", rename_all = "snake_case")]
pub enum HiddenStateTarget {
    /// Post-final-RMSNorm embeddings (`result_norm`, or `llama_get_embeddings_ith`).
    FinalNorm,
    /// Pre-final-norm output of transformer block `layer` (`l_out-{layer}`).
    LayerOut(usize),
    /// Token embedding output prior to layer 0 (`embd`, HF `hidden_states[0]`).
    ///
    /// Note: in `llama.cpp b12466` (`src/llama-graph.cpp`), `"inp_embd"` is a graph leaf that
    /// `cb_eval` never visits, whereas `cb(inpL, "embd", -1)` emits the evaluated embedding tensor.
    InputEmbeddings,
}

impl HiddenStateTarget {
    /// Translate a HuggingFace `outputs.hidden_states[hf_idx]` index into the corresponding
    /// `llama.cpp` graph tensor (`0 => embd`, `k >= 1 => l_out-{k - 1}`).
    pub const fn from_hf_hidden_state(hf_idx: usize) -> Self {
        match hf_idx {
            0 => Self::InputEmbeddings,
            k => Self::LayerOut(k - 1),
        }
    }

    /// Exact `ggml_tensor::name` emitted by `llama.cpp` graph builders (`cb(cur, name, il)`).
    pub fn tensor_name(self) -> String {
        match self {
            Self::FinalNorm => String::from("result_norm"),
            Self::LayerOut(layer) => format!("l_out-{layer}"),
            Self::InputEmbeddings => String::from("embd"),
        }
    }
}

/// Specification governing an intermediate or final hidden-state extraction pass.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HiddenStateSpec {
    /// Ordered graph tensors to capture (e.g. `[LayerOut(50)]`, `[LayerOut(9), LayerOut(18),
    /// LayerOut(27)]`, or `[FinalNorm]`).
    pub targets: Vec<HiddenStateTarget>,
    /// Output element precision (`bf16` or `f32`).
    pub dtype: HiddenStateDtype,
    /// When capturing multiple layers, concatenate per-token rows along the hidden dimension
    /// (`[seq_len, layers * hidden_dim]`, matching FLUX.2 Klein / Mistral-3.2). When `false`,
    /// layers are stacked sequentially (`[layers * seq_len, hidden_dim]`).
    pub concat_layers: bool,
    /// Whether `llama_tokenize` / `mtmd_tokenize` prepends model special tokens (default `false`
    /// for Qwen3-VL / MiniMax-H3).
    pub add_special_tokens: bool,
    /// Whether special token strings (e.g. `<|vision_start|>`) are parsed.
    pub parse_special: bool,
    /// Artifact format when written into an `executor-api` request spool directory.
    pub format: HiddenStateSpoolFormat,
    /// Optional explicit output filename within the spool directory (validated against traversal).
    #[serde(default)]
    pub output_filename: Option<String>,
}

impl Default for HiddenStateSpec {
    fn default() -> Self {
        Self {
            targets: vec![HiddenStateTarget::FinalNorm],
            dtype: HiddenStateDtype::Bf16,
            concat_layers: true,
            add_special_tokens: false,
            parse_special: true,
            format: HiddenStateSpoolFormat::Safetensors,
            output_filename: None,
        }
    }
}

impl HiddenStateSpec {
    /// Resolve the validated output filename inside the spool directory.
    pub fn resolved_filename(&self) -> Result<&str, EngineError> {
        let name = self
            .output_filename
            .as_deref()
            .unwrap_or_else(|| self.format.default_filename());
        validate_spool_filename(name)?;
        Ok(name)
    }
}

/// Telemetry from a hidden-state extraction pass.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct HiddenStateStats {
    pub prompt_tokens: u32,
    pub vision_tokens: u32,
    pub text_tokens: u32,
    pub encode_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub memory_breakdown: Option<MemoryBreakdown>,
}

/// Receipt returned when hidden states are written to a validated spool artifact.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpoolWriteReceipt {
    pub path: PathBuf,
    pub filename: String,
    pub format: HiddenStateSpoolFormat,
    pub digest: String,
    pub length: u64,
}

/// Payload backing a [`HiddenStateOutput`]: raw tensor bytes in memory or a persisted spool file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HiddenStateData {
    Bytes(Vec<u8>),
    SpoolFile(SpoolWriteReceipt),
}

/// Typed output of intermediate or final hidden-state extraction.
#[derive(Clone, Debug, PartialEq)]
pub struct HiddenStateOutput {
    /// Tensor shape `[seq_len, hidden_dim]` (with `hidden_dim = per_layer_dim * n_layers` when
    /// multiple layers are concatenated along the feature dimension).
    pub shape: [usize; 2],
    /// Element precision (`Bf16` or `F32`).
    pub dtype: HiddenStateDtype,
    /// Per-token modality tags (`0` = vision, `1` = text); length equals `shape[0]`.
    pub token_tags: Vec<u8>,
    /// Exact captured tensor names in order (e.g. `["l_out-50"]`, `["l_out-9", "l_out-18", "l_out-27"]`).
    pub captured_layers: Vec<String>,
    /// Raw little-endian tensor bytes or persisted spool receipt.
    pub data: HiddenStateData,
    /// Timing and memory telemetry.
    pub stats: HiddenStateStats,
}

impl HiddenStateOutput {
    /// Access in-memory raw tensor bytes (`None` if already materialized only as a spool receipt).
    pub fn bytes(&self) -> Option<&[u8]> {
        match &self.data {
            HiddenStateData::Bytes(b) => Some(b.as_slice()),
            HiddenStateData::SpoolFile(_) => None,
        }
    }

    /// Expected raw byte length of `hidden_states` (`shape[0] * shape[1] * dtype.element_bytes()`).
    pub fn expected_tensor_bytes(&self) -> Option<usize> {
        self.shape[0]
            .checked_mul(self.shape[1])
            .and_then(|elems| elems.checked_mul(self.dtype.element_bytes()))
    }
}

/// IEEE-754 float32 → bfloat16 conversion with round-to-nearest-even (preserving quiet NaNs).
pub fn f32_to_bf16_rne(value: f32) -> u16 {
    let bits = value.to_bits();
    // Preserve NaN (set quiet bit so signaling NaN doesn't turn into infinity).
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    // Round-to-nearest-even bias: 0x7FFF + LSB of upper 16 bits.
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

/// Convert IEEE-754 bfloat16 bits to float32.
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Convert IEEE-754 float16 (binary16) bits to float32.
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal binary16: value = (-1)^sign * 2^-14 * (mant / 2^10).
        let mut m = mant;
        let mut e: i32 = -14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let f32_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f32_exp | (m << 13));
    }
    if exp == 31 {
        let f32_mant = if mant == 0 { 0 } else { (mant << 13) | 0x0040_0000 };
        return f32::from_bits(sign | 0x7F80_0000 | f32_mant);
    }
    let f32_exp = (exp + 112) << 23;
    f32::from_bits(sign | f32_exp | (mant << 13))
}

/// Stateful tensor-capture collector driven by `llama.cpp`'s `cb_eval` graph evaluation hook
/// (and directly unit-testable on CPU without `libllama`).
///
/// Supports:
/// - Single intermediate layer (`l_out-50`, `l_out-49`, `l_out-35`),
/// - Multi-layer extraction (`[9, 18, 27]` -> `l_out-9`, `l_out-18`, `l_out-27`),
/// - Pre-final-norm (`l_out-{i}`) vs post-final-norm (`result_norm`) vs embeddings (`inp_embd`),
/// - Multi-chunk prefill accumulation (appending rows across consecutive `llama_decode` batches).
#[derive(Clone, Debug)]
pub struct HiddenStateCaptureState {
    target_names: Vec<String>,
    buffers: Vec<LayerCaptureBuffer>,
    error: Option<String>,
}

#[derive(Clone, Debug, Default)]
struct LayerCaptureBuffer {
    hidden_dim: Option<usize>,
    seq_len: usize,
    values: Vec<f32>,
}

impl HiddenStateCaptureState {
    /// Initialize a capture state for the ordered `targets` list.
    pub fn new(targets: &[HiddenStateTarget]) -> Result<Self, EngineError> {
        if targets.is_empty() {
            return Err(EngineError::HiddenState(
                "at least one hidden-state capture target is required".into(),
            ));
        }
        let mut target_names = Vec::with_capacity(targets.len());
        for t in targets {
            let name = t.tensor_name();
            if target_names.contains(&name) {
                return Err(EngineError::HiddenState(format!(
                    "duplicate hidden-state target `{name}`"
                )));
            }
            target_names.push(name);
        }
        let buffers = vec![LayerCaptureBuffer::default(); target_names.len()];
        Ok(Self {
            target_names,
            buffers,
            error: None,
        })
    }

    /// Ordered tensor names watched by this capture state.
    pub fn target_names(&self) -> &[String] {
        &self.target_names
    }

    /// Callback predicate (`ask == true` in `ggml_backend_sched_eval_callback`): returns `true`
    /// only for requested target tensor names so non-target ops incur zero copy overhead.
    pub fn should_observe(&self, tensor_name: &str) -> bool {
        self.error.is_none() && self.target_names.iter().any(|n| n == tensor_name)
    }

    /// Record an evaluated tensor's F32 values (shape `[n_tokens, hidden_dim]` row-major, matching
    /// ggml `ne[0] = hidden_dim, ne[1] = n_tokens`).
    pub fn record_f32_rows(
        &mut self,
        tensor_name: &str,
        hidden_dim: usize,
        n_tokens: usize,
        data: &[f32],
    ) -> Result<(), EngineError> {
        let Some(slot_idx) = self.target_names.iter().position(|n| n == tensor_name) else {
            return Ok(());
        };
        if hidden_dim == 0 || n_tokens == 0 {
            let msg = format!(
                "captured tensor `{tensor_name}` has zero dimension [{n_tokens}, {hidden_dim}]"
            );
            self.error = Some(msg.clone());
            return Err(EngineError::HiddenState(msg));
        }
        let expected = hidden_dim.checked_mul(n_tokens).ok_or_else(|| {
            EngineError::HiddenState(format!(
                "tensor `{tensor_name}` shape [{n_tokens}, {hidden_dim}] overflows"
            ))
        })?;
        if data.len() != expected {
            let msg = format!(
                "tensor `{tensor_name}` length {} disagrees with shape [{n_tokens}, {hidden_dim}] ({expected})",
                data.len()
            );
            self.error = Some(msg.clone());
            return Err(EngineError::HiddenState(msg));
        }
        let buf = &mut self.buffers[slot_idx];
        match buf.hidden_dim {
            None => buf.hidden_dim = Some(hidden_dim),
            Some(prev) if prev != hidden_dim => {
                let msg = format!(
                    "tensor `{tensor_name}` hidden_dim changed mid-prefill ({prev} -> {hidden_dim})"
                );
                self.error = Some(msg.clone());
                return Err(EngineError::HiddenState(msg));
            }
            Some(_) => {}
        }
        buf.values.extend_from_slice(data);
        buf.seq_len += n_tokens;
        Ok(())
    }

    /// Record an external callback error so `assemble()` surfaces it cleanly.
    pub fn record_error(&mut self, msg: impl Into<String>) {
        if self.error.is_none() {
            self.error = Some(msg.into());
        }
    }

    fn fail(&mut self, msg: String) -> EngineError {
        self.record_error(msg.clone());
        EngineError::HiddenState(msg)
    }

    /// Record raw little-endian bytes read via `ggml_backend_tensor_get` for F32, BF16, or F16.
    pub fn record_raw_ggml_bytes(
        &mut self,
        tensor_name: &str,
        ggml_type: GgmlTypeId,
        hidden_dim: usize,
        n_tokens: usize,
        bytes: &[u8],
    ) -> Result<(), EngineError> {
        if !self.should_observe(tensor_name) {
            return Ok(());
        }
        let Some(elems) = hidden_dim.checked_mul(n_tokens) else {
            return Err(self.fail(format!(
                "tensor `{tensor_name}` element count overflow"
            )));
        };
        let f32_vals: Vec<f32> = match ggml_type {
            GGML_TYPE_F32 => {
                let Some(expected_bytes) = elems.checked_mul(4) else {
                    return Err(self.fail("f32 byte length overflow".into()));
                };
                if bytes.len() != expected_bytes {
                    return Err(self.fail(format!(
                        "F32 tensor `{tensor_name}` byte length {} != {expected_bytes}",
                        bytes.len()
                    )));
                }
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&c| f32::from_le_bytes(c))
                    .collect()
            }
            GGML_TYPE_BF16 => {
                let Some(expected_bytes) = elems.checked_mul(2) else {
                    return Err(self.fail("bf16 byte length overflow".into()));
                };
                if bytes.len() != expected_bytes {
                    return Err(self.fail(format!(
                        "BF16 tensor `{tensor_name}` byte length {} != {expected_bytes}",
                        bytes.len()
                    )));
                }
                bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&c| bf16_to_f32(u16::from_le_bytes(c)))
                    .collect()
            }
            GGML_TYPE_F16 => {
                let Some(expected_bytes) = elems.checked_mul(2) else {
                    return Err(self.fail("f16 byte length overflow".into()));
                };
                if bytes.len() != expected_bytes {
                    return Err(self.fail(format!(
                        "F16 tensor `{tensor_name}` byte length {} != {expected_bytes}",
                        bytes.len()
                    )));
                }
                bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&c| f16_to_f32(u16::from_le_bytes(c)))
                    .collect()
            }
            other => {
                return Err(self.fail(format!(
                    "unsupported ggml_type {other} for captured hidden-state tensor `{tensor_name}` (expected F32, BF16, or F16)"
                )));
            }
        };
        self.record_f32_rows(tensor_name, hidden_dim, n_tokens, &f32_vals)
    }

    /// Returns `true` if every requested target has captured at least one token row.
    pub fn all_captured(&self) -> bool {
        self.buffers.iter().all(|b| b.seq_len > 0 && b.hidden_dim.is_some())
    }

    /// Surface any error recorded inside the C-ABI callback.
    pub fn take_error(&mut self) -> Option<String> {
        self.error.take()
    }

    /// Assemble captured layer buffers into a typed [`HiddenStateOutput`].
    pub fn assemble(
        self,
        dtype: HiddenStateDtype,
        concat_layers: bool,
        token_tags: Vec<u8>,
        mut stats: HiddenStateStats,
    ) -> Result<HiddenStateOutput, EngineError> {
        if let Some(err) = self.error {
            return Err(EngineError::HiddenState(err));
        }

        let mut seq_len: Option<usize> = None;
        let mut hidden_dim: Option<usize> = None;
        for (name, buf) in self.target_names.iter().zip(self.buffers.iter()) {
            let Some(h) = buf.hidden_dim else {
                return Err(EngineError::HiddenState(format!(
                    "target tensor `{name}` was never captured during evaluation (check layer index against model depth)"
                )));
            };
            if buf.seq_len == 0 {
                return Err(EngineError::HiddenState(format!(
                    "target tensor `{name}` captured 0 tokens"
                )));
            }
            match seq_len {
                None => seq_len = Some(buf.seq_len),
                Some(prev) if prev != buf.seq_len => {
                    return Err(EngineError::HiddenState(format!(
                        "captured layer `{name}` seq_len ({}) disagrees with previous layer ({prev})",
                        buf.seq_len
                    )));
                }
                Some(_) => {}
            }
            match hidden_dim {
                None => hidden_dim = Some(h),
                Some(prev) if prev != h => {
                    return Err(EngineError::HiddenState(format!(
                        "captured layer `{name}` hidden_dim ({h}) disagrees with previous layer ({prev})"
                    )));
                }
                Some(_) => {}
            }
        }

        let seq_len = seq_len.ok_or_else(|| {
            EngineError::HiddenState("no hidden states were captured".into())
        })?;
        let per_layer_dim = hidden_dim.expect("verified above");
        let n_layers = self.buffers.len();

        let tags = if token_tags.is_empty() {
            vec![TOKEN_TAG_TEXT; seq_len]
        } else {
            if token_tags.len() != seq_len {
                return Err(EngineError::HiddenState(format!(
                    "token_tags length ({}) does not match captured seq_len ({seq_len})",
                    token_tags.len()
                )));
            }
            token_tags
        };

        let vision_tokens = tags.iter().filter(|&&t| t == TOKEN_TAG_VISION).count() as u32;
        let text_tokens = tags.iter().filter(|&&t| t == TOKEN_TAG_TEXT).count() as u32;
        stats.prompt_tokens = seq_len as u32;
        stats.vision_tokens = vision_tokens;
        stats.text_tokens = text_tokens;

        let (shape, f32_packed): ([usize; 2], Vec<f32>) = if n_layers == 1 {
            ([seq_len, per_layer_dim], self.buffers.into_iter().next().unwrap().values)
        } else if concat_layers {
            let total_dim = per_layer_dim.checked_mul(n_layers).ok_or_else(|| {
                EngineError::HiddenState("concatenated hidden_dim overflow".into())
            })?;
            let total_elems = seq_len.checked_mul(total_dim).ok_or_else(|| {
                EngineError::HiddenState("concatenated element count overflow".into())
            })?;
            let mut out = Vec::with_capacity(total_elems);
            for tok in 0..seq_len {
                let row_start = tok * per_layer_dim;
                let row_end = row_start + per_layer_dim;
                for buf in &self.buffers {
                    out.extend_from_slice(&buf.values[row_start..row_end]);
                }
            }
            ([seq_len, total_dim], out)
        } else {
            let stacked_rows = seq_len.checked_mul(n_layers).ok_or_else(|| {
                EngineError::HiddenState("stacked seq_len overflow".into())
            })?;
            let total_elems = stacked_rows.checked_mul(per_layer_dim).ok_or_else(|| {
                EngineError::HiddenState("stacked element count overflow".into())
            })?;
            let mut out = Vec::with_capacity(total_elems);
            for buf in &self.buffers {
                out.extend_from_slice(&buf.values);
            }
            ([stacked_rows, per_layer_dim], out)
        };

        let raw_bytes = encode_f32_slice_as_dtype(&f32_packed, dtype);

        Ok(HiddenStateOutput {
            shape,
            dtype,
            token_tags: tags,
            captured_layers: self.target_names,
            data: HiddenStateData::Bytes(raw_bytes),
            stats,
        })
    }
}

/// Validated 2D `ggml_tensor` layout returned by [`validate_ggml_2d_tensor_layout`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ggml2dTensorLayout {
    pub hidden_dim: usize,
    pub n_tokens: usize,
    pub elem_bytes: usize,
    pub row_bytes: usize,
    pub row_stride_bytes: usize,
    pub is_contiguous: bool,
}

/// Validate a captured `ggml_tensor`'s shape, element type, and row strides before calling
/// `ggml_backend_tensor_get`.
///
/// Enforces:
/// - 2D tensor (`ne[0] > 0`, `ne[1] > 0`, `ne[2] == 1`, `ne[3] == 1`),
/// - Supported float dtype (`F32`, `BF16`, or `F16`),
/// - Dense innermost element stride (`nb[0] == elem_bytes`),
/// - Non-overlapping row stride (`nb[1] >= ne[0] * elem_bytes`),
/// - All accessed bytes fall within `nbytes` (supporting both contiguous tensors and strided
///   `ggml_view_2d` rows such as Qwen3-VL `embd` / deepstack views).
pub fn validate_ggml_2d_tensor_layout(
    tensor_name: &str,
    ggml_type: GgmlTypeId,
    ne: [i64; 4],
    nb: [usize; 4],
    nbytes: usize,
) -> Result<Ggml2dTensorLayout, EngineError> {
    let elem_bytes = match ggml_type {
        GGML_TYPE_F32 => 4usize,
        GGML_TYPE_BF16 | GGML_TYPE_F16 => 2usize,
        other => {
            return Err(EngineError::HiddenState(format!(
                "unsupported ggml_type {other} for captured tensor `{tensor_name}` (expected F32, BF16, or F16)"
            )));
        }
    };
    if ne[0] <= 0 || ne[1] <= 0 || ne[2] != 1 || ne[3] != 1 {
        return Err(EngineError::HiddenState(format!(
            "captured tensor `{tensor_name}` has unsupported shape {:?} (expected [hidden_dim, n_tokens, 1, 1])",
            ne
        )));
    }
    let hidden_dim = usize::try_from(ne[0]).map_err(|_| {
        EngineError::HiddenState(format!("captured tensor `{tensor_name}` ne[0] overflow"))
    })?;
    let n_tokens = usize::try_from(ne[1]).map_err(|_| {
        EngineError::HiddenState(format!("captured tensor `{tensor_name}` ne[1] overflow"))
    })?;
    if nb[0] != elem_bytes {
        return Err(EngineError::HiddenState(format!(
            "captured tensor `{tensor_name}` is not element-contiguous: nb[0]={} != {elem_bytes}",
            nb[0]
        )));
    }
    let row_bytes = hidden_dim.checked_mul(elem_bytes).ok_or_else(|| {
        EngineError::HiddenState(format!("captured tensor `{tensor_name}` row_bytes overflow"))
    })?;
    let row_stride_bytes = nb[1];
    if row_stride_bytes < row_bytes {
        return Err(EngineError::HiddenState(format!(
            "captured tensor `{tensor_name}` row stride nb[1]={row_stride_bytes} < row_bytes={row_bytes}"
        )));
    }
    let last_row_offset = n_tokens
        .saturating_sub(1)
        .checked_mul(row_stride_bytes)
        .ok_or_else(|| {
            EngineError::HiddenState(format!("captured tensor `{tensor_name}` stride offset overflow"))
        })?;
    let required_span = last_row_offset.checked_add(row_bytes).ok_or_else(|| {
        EngineError::HiddenState(format!("captured tensor `{tensor_name}` span overflow"))
    })?;
    if nbytes < required_span {
        return Err(EngineError::HiddenState(format!(
            "captured tensor `{tensor_name}` backing nbytes={nbytes} < required span={required_span}"
        )));
    }
    Ok(Ggml2dTensorLayout {
        hidden_dim,
        n_tokens,
        elem_bytes,
        row_bytes,
        row_stride_bytes,
        is_contiguous: row_stride_bytes == row_bytes,
    })
}

/// Validate whether `llama_get_embeddings_ith(ctx, i)` fallback is safe for `FinalNorm`.
///
/// `llama_get_embeddings_ith` only exposes outputs from the most recent `llama_decode` batch;
/// indexing past `n_batch` or across multimodal `mtmd_helper_eval_chunks` sub-batches triggers
/// `GGML_ABORT` inside `libllama`. Returns `Ok(Some(total_elems))` only for single-batch text
/// prefill, `Ok(None)` when not applicable, or `Err` with an explicit diagnostic when a fallback
/// would be unsafe.
pub fn check_final_norm_ith_fallback(
    targets: &[HiddenStateTarget],
    used_multimodal: bool,
    n_tokens: usize,
    n_batch: usize,
    n_embd: usize,
) -> Result<Option<usize>, EngineError> {
    if targets != [HiddenStateTarget::FinalNorm] || n_embd == 0 {
        return Ok(None);
    }
    if used_multimodal {
        return Err(EngineError::HiddenState(
            "target `result_norm` was not captured by cb_eval during multimodal eval; cannot safely fall back to llama_get_embeddings_ith across mtmd sub-batches"
                .into(),
        ));
    }
    if n_tokens > n_batch {
        return Err(EngineError::HiddenState(format!(
            "target `result_norm` was not captured by cb_eval and prompt length ({n_tokens} tokens) exceeds single-batch limit n_batch ({n_batch}); cannot safely fall back to llama_get_embeddings_ith"
        )));
    }
    let total_elems = n_tokens.checked_mul(n_embd).ok_or_else(|| {
        EngineError::HiddenState(format!(
            "embedding buffer size overflow for n_tokens={n_tokens}, n_embd={n_embd}"
        ))
    })?;
    Ok(Some(total_elems))
}

/// Encode an F32 slice into little-endian raw tensor bytes for `dtype` (`Bf16` or `F32`).
pub fn encode_f32_slice_as_dtype(values: &[f32], dtype: HiddenStateDtype) -> Vec<u8> {
    match dtype {
        HiddenStateDtype::Bf16 => {
            let mut out = Vec::with_capacity(values.len() * 2);
            for &v in values {
                out.extend_from_slice(&f32_to_bf16_rne(v).to_le_bytes());
            }
            out
        }
        HiddenStateDtype::F32 => {
            let mut out = Vec::with_capacity(values.len() * 4);
            for &v in values {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out
        }
    }
}

/// Encode a [`HiddenStateOutput`] into standard HuggingFace `.safetensors` binary format
/// (`hidden_states` in `BF16`|`F32` + `token_tags` in `U8` + `__metadata__`).
pub fn encode_hidden_states_safetensors(output: &HiddenStateOutput) -> Result<Vec<u8>, EngineError> {
    let hidden_bytes = output.bytes().ok_or_else(|| {
        EngineError::HiddenState(
            "cannot serialize HiddenStateOutput to safetensors: tensor bytes already materialized to spool"
                .into(),
        )
    })?;
    let expected = output.expected_tensor_bytes().ok_or_else(|| {
        EngineError::HiddenState("hidden_states byte length overflow".into())
    })?;
    if hidden_bytes.len() != expected {
        return Err(EngineError::HiddenState(format!(
            "hidden_states byte length {} does not match shape {:?} x {}",
            hidden_bytes.len(),
            output.shape,
            output.dtype.as_str()
        )));
    }

    let tags_bytes = output.token_tags.as_slice();
    let hidden_end = hidden_bytes.len();
    let tags_end = hidden_end
        .checked_add(tags_bytes.len())
        .ok_or_else(|| EngineError::HiddenState("safetensors data offset overflow".into()))?;

    let mut header = BTreeMap::<String, serde_json::Value>::new();
    header.insert(
        "__metadata__".into(),
        serde_json::json!({
            "format": "cozy-llama.hidden_states/1",
            "dtype": output.dtype.as_str(),
            "captured_layers": output.captured_layers.join(","),
        }),
    );
    header.insert(
        "hidden_states".into(),
        serde_json::json!({
            "dtype": output.dtype.safetensors_dtype(),
            "shape": [output.shape[0], output.shape[1]],
            "data_offsets": [0usize, hidden_end],
        }),
    );
    header.insert(
        "token_tags".into(),
        serde_json::json!({
            "dtype": "U8",
            "shape": [tags_bytes.len()],
            "data_offsets": [hidden_end, tags_end],
        }),
    );

    let header_json = serde_json::to_vec(&header).map_err(|e| {
        EngineError::HiddenState(format!("serialize safetensors header: {e}"))
    })?;
    let header_len = u64::try_from(header_json.len()).map_err(|_| {
        EngineError::HiddenState("safetensors header exceeds u64".into())
    })?;

    let total_len = 8usize
        .checked_add(header_json.len())
        .and_then(|n| n.checked_add(tags_end))
        .ok_or_else(|| EngineError::HiddenState("safetensors file size overflow".into()))?;
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&header_len.to_le_bytes());
    out.extend_from_slice(&header_json);
    out.extend_from_slice(hidden_bytes);
    out.extend_from_slice(tags_bytes);
    Ok(out)
}

/// Validate a single spool artifact filename against path traversal, separators, and NUL bytes.
pub fn validate_spool_filename(filename: &str) -> Result<(), EngineError> {
    if filename.is_empty() {
        return Err(EngineError::HiddenState(
            "spool artifact filename must not be empty".into(),
        ));
    }
    if filename.contains('\0') || filename.contains('/') || filename.contains('\\') {
        return Err(EngineError::HiddenState(format!(
            "spool artifact filename `{filename}` contains forbidden path separator or NUL byte"
        )));
    }
    if filename == "." || filename == ".." || filename.starts_with("..") {
        return Err(EngineError::HiddenState(format!(
            "spool artifact filename `{filename}` is a path traversal"
        )));
    }
    let mut comps = Path::new(filename).components();
    match (comps.next(), comps.next()) {
        (Some(Component::Normal(_)), None) => Ok(()),
        _ => Err(EngineError::HiddenState(format!(
            "spool artifact filename `{filename}` must be a single normal filename"
        ))),
    }
}

/// Validate `spool` directory and `filename` against path traversal and symlink redirection.
///
/// Refuses:
/// - Any `..` component in `spool` or `filename`.
/// - Any symlink on `spool` itself or an existing target file at `<spool>/<filename>`.
/// - Any parent-directory mismatch after canonicalizing `spool`.
pub fn resolve_safe_spool_path(spool: &Path, filename: &str) -> Result<PathBuf, EngineError> {
    validate_spool_filename(filename)?;

    if spool.as_os_str().is_empty() {
        return Err(EngineError::HiddenState(
            "spool directory path must not be empty".into(),
        ));
    }
    for comp in spool.components() {
        if matches!(comp, Component::ParentDir) {
            return Err(EngineError::HiddenState(format!(
                "spool path `{}` must not contain `..` traversal components",
                spool.display()
            )));
        }
    }

    // Walk every existing prefix component of `spool` and reject any symlinked intermediate
    // parent directory OR symlinked spool directory BEFORE calling `create_dir_all`.
    // (On macOS, OS-owned root links `/var` -> `/private/var` and `/tmp` -> `/private/tmp` are
    // standard system paths returned by `std::env::temp_dir()`.)
    let mut probe = PathBuf::new();
    for comp in spool.components() {
        probe.push(comp);
        if let Ok(meta) = fs::symlink_metadata(&probe)
            && meta.file_type().is_symlink()
        {
            #[cfg(target_os = "macos")]
            let is_macos_root_alias =
                probe == Path::new("/var") || probe == Path::new("/tmp");
            #[cfg(not(target_os = "macos"))]
            let is_macos_root_alias = false;

            if !is_macos_root_alias {
                return Err(EngineError::HiddenState(format!(
                    "spool path `{}` traverses symlink `{}`",
                    spool.display(),
                    probe.display()
                )));
            }
        }
    }

    if let Ok(meta) = fs::symlink_metadata(spool) {
        if meta.file_type().is_symlink() {
            return Err(EngineError::HiddenState(format!(
                "spool directory `{}` must not be a symlink",
                spool.display()
            )));
        }
        if !meta.is_dir() {
            return Err(EngineError::HiddenState(format!(
                "spool path `{}` exists and is not a directory",
                spool.display()
            )));
        }
    } else {
        fs::create_dir_all(spool).map_err(|e| {
            EngineError::HiddenState(format!("create spool dir `{}`: {e}", spool.display()))
        })?;
    }

    // Re-check after creation to close symlink race on the spool leaf itself.
    let spool_meta = fs::symlink_metadata(spool).map_err(|e| {
        EngineError::HiddenState(format!("stat spool dir `{}`: {e}", spool.display()))
    })?;
    if spool_meta.file_type().is_symlink() || !spool_meta.is_dir() {
        return Err(EngineError::HiddenState(format!(
            "spool directory `{}` must be a real directory, not a symlink",
            spool.display()
        )));
    }

    let canonical_spool = fs::canonicalize(spool).map_err(|e| {
        EngineError::HiddenState(format!("canonicalize spool dir `{}`: {e}", spool.display()))
    })?;
    let target = canonical_spool.join(filename);
    if target.parent() != Some(canonical_spool.as_path()) {
        return Err(EngineError::HiddenState(format!(
            "resolved artifact path `{}` escapes spool `{}`",
            target.display(),
            canonical_spool.display()
        )));
    }

    if let Ok(target_meta) = fs::symlink_metadata(&target) {
        if target_meta.file_type().is_symlink() {
            return Err(EngineError::HiddenState(format!(
                "refusing to write through symlink `{}` inside spool",
                target.display()
            )));
        }
        if !target_meta.is_file() {
            return Err(EngineError::HiddenState(format!(
                "spool target `{}` exists and is not a regular file",
                target.display()
            )));
        }
    }

    Ok(target)
}

/// Write a [`HiddenStateOutput`] to `<spool>/<filename>` in `.safetensors` or raw `.bin` format,
/// validating against path traversal and symlink redirection, and return its digest receipt.
pub fn write_hidden_states_to_spool(
    spool: &Path,
    filename: &str,
    format: HiddenStateSpoolFormat,
    output: &HiddenStateOutput,
) -> Result<SpoolWriteReceipt, EngineError> {
    let target = resolve_safe_spool_path(spool, filename)?;
    let bytes = match format {
        HiddenStateSpoolFormat::Safetensors => encode_hidden_states_safetensors(output)?,
        HiddenStateSpoolFormat::Bin => output
            .bytes()
            .ok_or_else(|| {
                EngineError::HiddenState(
                    "hidden_states output has no in-memory bytes to write".into(),
                )
            })?
            .to_vec(),
    };

    write_file_no_symlink(&target, &bytes)?;
    let digest = format!("sha256:{}", hex_digest(&bytes));
    Ok(SpoolWriteReceipt {
        path: target,
        filename: filename.to_owned(),
        format,
        digest,
        length: bytes.len() as u64,
    })
}

pub(crate) fn write_file_no_symlink(path: &Path, bytes: &[u8]) -> Result<(), EngineError> {
    use std::io::Write as _;

    let mut opts = fs::OpenOptions::new();
    opts.write(true).create(true).truncate(true);
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        // `O_NOFOLLOW` on Linux x86_64 (`0x20000`) atomically refuses symlink targets.
        opts.custom_flags(0x20000);
    }
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        // `O_NOFOLLOW` on Linux aarch64 (`0x10000`) atomically refuses symlink targets.
        opts.custom_flags(0x10000);
    }
    #[cfg(target_os = "macos")]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        // `O_NOFOLLOW` on macOS (`0x0100`) atomically refuses symlink targets.
        opts.custom_flags(0x0100);
    }

    // Double-check symlink metadata on all platforms before opening.
    if let Ok(meta) = fs::symlink_metadata(path)
        && meta.file_type().is_symlink()
    {
        return Err(EngineError::HiddenState(format!(
            "refusing to write through symlink `{}`",
            path.display()
        )));
    }

    let mut file = opts.open(path).map_err(|e| {
        EngineError::HiddenState(format!("open spool artifact `{}`: {e}", path.display()))
    })?;
    file.write_all(bytes).map_err(|e| {
        EngineError::HiddenState(format!("write spool artifact `{}`: {e}", path.display()))
    })?;
    file.flush().map_err(|e| {
        EngineError::HiddenState(format!("flush spool artifact `{}`: {e}", path.display()))
    })?;
    Ok(())
}

// --------------------------------------------------------------------------- live libllama engine

#[cfg(feature = "llama")]
#[allow(unsafe_code)]
pub mod live {
    //! Live `libllama` model/context wrapper with strict RAII teardown order.

    use std::ffi::{c_char, c_void, CStr, CString};
    use std::io;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex, OnceLock};
    use std::time::Instant;

    use tensorfs::store::Checkpoint;

    use super::{
        check_final_norm_ith_fallback, validate_ggml_2d_tensor_layout, EngineConfig, EngineError,
        GenerationOutput, GenerationStats, HiddenStateCaptureState, HiddenStateOutput,
        HiddenStateSpec, HiddenStateStats, HiddenStateTarget, LoadTimings, StopStreamBuffer,
    };
    use crate::allocator::AllocatorBridge;
    use crate::ffi;
    use crate::loader::{self, GgufMetadataPlan};
    use crate::server::GenerationRequest;
    use crate::vision::{
        build_token_tags_from_mtmd_chunks, MtmdVisionContext, MultimodalPayload,
        DEFAULT_MEDIA_MARKER, TOKEN_TAG_TEXT, VISION_END_TOKEN, VISION_START_TOKEN,
    };

    type CaptureSlot = Mutex<Option<HiddenStateCaptureState>>;

    /// RAII guard that arms a [`CaptureSlot`] and guarantees disarming even on early error or panic.
    struct CaptureSlotGuard {
        slot: Arc<CaptureSlot>,
        disarmed: bool,
    }

    impl CaptureSlotGuard {
        fn arm(slot: Arc<CaptureSlot>, state: HiddenStateCaptureState) -> Result<Self, EngineError> {
            {
                let mut guard = slot
                    .lock()
                    .map_err(|_| EngineError::HiddenState("capture slot lock poisoned".into()))?;
                *guard = Some(state);
            }
            Ok(Self {
                slot,
                disarmed: false,
            })
        }

        fn disarm_and_take(mut self) -> Result<HiddenStateCaptureState, EngineError> {
            self.disarmed = true;
            let mut guard = self
                .slot
                .lock()
                .map_err(|_| EngineError::HiddenState("capture slot lock poisoned".into()))?;
            guard.take().ok_or_else(|| {
                EngineError::HiddenState("capture slot unexpectedly empty".into())
            })
        }
    }

    impl Drop for CaptureSlotGuard {
        fn drop(&mut self) {
            if !self.disarmed
                && let Ok(mut guard) = self.slot.lock()
            {
                *guard = None;
            }
        }
    }

    /// Unwind-safe `ggml_backend_sched_eval_callback` trampoline installed once on `LlamaEngine`'s
    /// `llama_context`. When no hidden-state extraction is active (`CaptureSlot` is `None`),
    /// returns `false` on `ask == true` in one check with zero tensor copies.
    unsafe extern "C" fn hidden_state_eval_callback(
        tensor: *mut ffi::GgmlTensor,
        ask: bool,
        user_data: *mut c_void,
    ) -> bool {
        if tensor.is_null() || user_data.is_null() {
            return false;
        }
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            // SAFETY: `user_data` is `Arc::as_ptr(&capture_slot)` from `LlamaEngine`, which stays
            // live until after `llama_free(self.ctx)` in `Drop` (no `Box`/`Unique` aliasing UB).
            let slot = unsafe { &*user_data.cast::<CaptureSlot>() };
            let Ok(mut guard) = slot.lock() else {
                return false;
            };
            let Some(state) = guard.as_mut() else {
                return false;
            };

            // SAFETY: `tensor` is a live `ggml_tensor` passed by ggml's backend scheduler.
            let name_ptr = unsafe { ffi::ggml_get_name(tensor) };
            if name_ptr.is_null() {
                return false;
            }
            // SAFETY: `ggml_get_name` returns a NUL-terminated C string inside `tensor->name`.
            let Ok(name) = unsafe { CStr::from_ptr(name_ptr) }.to_str() else {
                return false;
            };

            if ask {
                return state.should_observe(name);
            }

            if !state.should_observe(name) {
                return true;
            }

            // SAFETY: `tensor` has just finished evaluating; validate backing storage & layout
            // before calling `ggml_backend_tensor_get`.
            let (ggml_type, ne, nb, nbytes, has_backing) = unsafe {
                let t = &*tensor;
                let backing_buf = !t.buffer.is_null()
                    || (!t.view_src.is_null() && !(*t.view_src).buffer.is_null());
                (
                    t.type_,
                    t.ne,
                    t.nb,
                    ffi::ggml_nbytes(tensor),
                    !t.data.is_null() && backing_buf,
                )
            };
            if !has_backing {
                state.record_error(format!(
                    "captured tensor `{name}` has null data pointer or unbacked buffer"
                ));
                return false;
            }
            let layout = match validate_ggml_2d_tensor_layout(name, ggml_type, ne, nb, nbytes) {
                Ok(l) => l,
                Err(err) => {
                    state.record_error(err.to_string());
                    return false;
                }
            };

            let Some(dense_bytes) = layout.row_bytes.checked_mul(layout.n_tokens) else {
                state.record_error(format!("captured tensor `{name}` dense byte size overflow"));
                return false;
            };
            let mut host_buf = vec![0u8; dense_bytes];
            if layout.is_contiguous {
                // SAFETY: `layout` verified dense contiguity and `dense_bytes <= nbytes`, and
                // `has_backing` verified non-null data + backing buffer.
                unsafe {
                    ffi::ggml_backend_tensor_get(
                        tensor,
                        host_buf.as_mut_ptr().cast::<c_void>(),
                        0,
                        dense_bytes,
                    );
                }
            } else {
                // Strided 2D view (e.g. `ggml_view_2d`): copy each dense row at its exact offset.
                for row in 0..layout.n_tokens {
                    let src_offset = row * layout.row_stride_bytes;
                    let dst_offset = row * layout.row_bytes;
                    // SAFETY: `validate_ggml_2d_tensor_layout` proved
                    // `src_offset + layout.row_bytes <= nbytes`, and `dst_offset + row_bytes <= dense_bytes`.
                    unsafe {
                        ffi::ggml_backend_tensor_get(
                            tensor,
                            host_buf[dst_offset..].as_mut_ptr().cast::<c_void>(),
                            src_offset,
                            layout.row_bytes,
                        );
                    }
                }
            }

            if state
                .record_raw_ggml_bytes(
                    name,
                    ggml_type,
                    layout.hidden_dim,
                    layout.n_tokens,
                    &host_buf,
                )
                .is_err()
            {
                return false;
            }
            true
        }))
        .unwrap_or(false)
    }

    struct EmbeddingsModeGuard {
        ctx: *mut ffi::LlamaContext,
    }

    impl Drop for EmbeddingsModeGuard {
        fn drop(&mut self) {
            if !self.ctx.is_null() {
                // SAFETY: Restore standard decode mode after hidden-state extraction completes.
                unsafe { ffi::llama_set_embeddings(self.ctx, false) };
            }
        }
    }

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

    /// Live `libllama` model + context pair (with optional `libmtmd` vision projector and
    /// zero-overhead `cb_eval` hidden-state capture trampoline).
    ///
    /// Strict teardown invariant enforced in [`Drop`]: `llama_free(ctx)` and `mtmd_free(mtmd)`
    /// ALWAYS run BEFORE `llama_model_free(model)` and BEFORE dropping `capture_slot`, releasing
    /// every KV cache, compute pool, cuBLAS workspace, projector buffer, and weight buffer before
    /// the caller verifies `active_allocations == 0` and uninstalls the external `varena` allocator.
    pub struct LlamaEngine {
        ctx: *mut ffi::LlamaContext,
        model: *mut ffi::LlamaModel,
        vocab: *const ffi::LlamaVocab,
        mtmd: Option<MtmdVisionContext>,
        loaded_mmproj_path: Option<PathBuf>,
        // Arc-backed slot whose stable pointer (`Arc::as_ptr`) is passed to
        // `llama_context_params::cb_eval_user_data` (avoids `Box`/`Unique` aliasing UB on move).
        // Dropped strictly AFTER `llama_free(self.ctx)`.
        capture_slot: Option<Arc<CaptureSlot>>,
        n_ctx: u32,
        n_batch: u32,
        n_embd: usize,
        n_layer: usize,
        filled_bytes: u64,
        model_size_bytes: u64,
        model_desc: String,
        device: i32,
        n_threads: i32,
        use_gpu: bool,
        flash_attn: ffi::LlamaFlashAttnType,
        load_timings: LoadTimings,
        // Keep the bridge alive at least as long as `ctx` and `model` so `ggml-cuda` free
        // callbacks invoked during `Drop` always observe a live `AllocatorBridge`.
        _allocator: Option<Arc<AllocatorBridge>>,
    }

    // SAFETY: `LlamaEngine` owns exclusive access to its `llama_context`, `llama_model`, and
    // optional `mtmd_context`; all inference calls require `&mut self`.
    unsafe impl Send for LlamaEngine {}

    impl Drop for LlamaEngine {
        fn drop(&mut self) {
            // 1. Free `mtmd` projector before `llama_model` (mtmd borrows `text_model`).
            self.mtmd = None;
            // 2. SAFETY: Strict teardown order — free context (KV/scratch/backend pools) BEFORE
            // model (weight buffers) and BEFORE releasing `capture_slot`.
            unsafe {
                if !self.ctx.is_null() {
                    ffi::llama_free(self.ctx);
                    self.ctx = std::ptr::null_mut();
                }
                self.capture_slot = None;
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

            let capture_slot = Arc::new(Mutex::new(None));
            let capture_ptr = Arc::as_ptr(&capture_slot) as *mut c_void;

            let mut cparams = build_context_params(config);
            cparams.cb_eval = Some(hidden_state_eval_callback);
            cparams.cb_eval_user_data = capture_ptr;

            let t_ctx = Instant::now();
            // SAFETY: `model` is valid, `cparams` came from `llama_context_default_params()`, and
            // `capture_slot` (`Arc`) keeps its allocation address valid across moves of `Self`
            // until after `llama_free(ctx)` in `Drop`.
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
            let n_embd = unsafe { ffi::llama_model_n_embd(model) }.max(0) as usize;
            // SAFETY: `model` is non-null and valid.
            let n_layer = unsafe { ffi::llama_model_n_layer(model) }.max(0) as usize;
            // SAFETY: `model` is non-null and valid.
            let model_size_bytes = unsafe { ffi::llama_model_size(model) };
            let model_desc = read_model_desc(model);

            let mut engine = Self {
                ctx,
                model,
                vocab,
                mtmd: None,
                loaded_mmproj_path: None,
                capture_slot: Some(capture_slot),
                n_ctx,
                n_batch,
                n_embd,
                n_layer,
                filled_bytes,
                model_size_bytes,
                model_desc,
                device: config.main_gpu,
                n_threads: config.n_threads,
                use_gpu: config.n_gpu_layers != 0,
                flash_attn: config.flash_attn,
                load_timings,
                _allocator: allocator,
            };

            if let Some(mmproj) = &config.mmproj_path {
                engine.load_mmproj(mmproj)?;
            }

            Ok(engine)
        }

        /// Load (or reload) a trusted `libmtmd` vision projector (`mmproj` GGUF) bound to this model.
        ///
        /// Caches the canonical path to skip redundant reloads, and initializes the replacement
        /// projector BEFORE dropping any previously loaded one so a load failure never leaves an
        /// active projector torn down.
        pub fn load_mmproj(&mut self, mmproj_path: &Path) -> Result<(), EngineError> {
            let canonical = MtmdVisionContext::validate_mmproj_path(mmproj_path)?;
            if self.mtmd.is_some()
                && self.loaded_mmproj_path.as_deref() == Some(canonical.as_path())
            {
                return Ok(());
            }
            // SAFETY: `self.model` is valid and `self.mtmd` is always dropped before `self.model`.
            let owned = unsafe {
                ffi::mtmd_bridge::OwnedMtmdContext::init_from_file(
                    &canonical,
                    self.model,
                    self.use_gpu,
                    self.n_threads,
                    self.flash_attn,
                    Some(DEFAULT_MEDIA_MARKER),
                )
            }
            .map_err(|msg| {
                if ffi::mtmd_bridge::is_linked() {
                    EngineError::Vision(crate::vision::VisionError::Mtmd(msg))
                } else {
                    EngineError::Vision(crate::vision::VisionError::MtmdUnavailable(msg))
                }
            })?;
            // Swap only after the new projector initializes cleanly.
            self.mtmd = Some(MtmdVisionContext::from_owned(owned));
            self.loaded_mmproj_path = Some(canonical);
            Ok(())
        }

        pub fn n_embd(&self) -> usize {
            self.n_embd
        }

        pub fn n_layer(&self) -> usize {
            self.n_layer
        }

        pub fn has_mtmd(&self) -> bool {
            self.mtmd.is_some()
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

            // Optional multimodal prefill (`libmtmd`) when images/video frames are supplied.
            let n_prompt = if let Some(mm) = req.multimodal.as_ref().filter(|m| m.has_media_or_mode()) {
                let default_marker = self
                    .mtmd
                    .as_ref()
                    .map(|m| m.marker().to_owned())
                    .unwrap_or_else(|| DEFAULT_MEDIA_MARKER.to_owned());
                let (mm_prompt, bitmaps, plan) =
                    mm.build_prompt_and_bitmaps(&req.prompt, &default_marker)?;

                if !bitmaps.is_empty() {
                    let add_special = plan.as_ref().is_none_or(|p| p.add_special_tokens);
                    let parse_special = plan.as_ref().is_none_or(|p| p.parse_special);
                    let mtmd = self.mtmd.as_mut().ok_or_else(|| {
                        EngineError::Vision(crate::vision::VisionError::MtmdUnavailable(
                            "multimodal request contains visual inputs but no `mmproj` projector is loaded"
                                .into(),
                        ))
                    })?;
                    let chunks = mtmd.tokenize(&mm_prompt, add_special, parse_special, &bitmaps)?;
                    let n_tokens = chunks.total_tokens();
                    if n_tokens >= self.n_ctx as usize {
                        return Err(EngineError::ContextExceeded {
                            prompt_tokens: n_tokens,
                            n_ctx: self.n_ctx,
                        });
                    }
                    // SAFETY: `self.ctx` belongs to the same `self.model` that owns `mtmd`.
                    unsafe {
                        mtmd.inner_mut().eval_chunks(
                            self.ctx,
                            &chunks,
                            0,
                            0,
                            (self.n_batch as i32).max(1),
                            true,
                        )
                    }
                    .map_err(|e| EngineError::Vision(crate::vision::VisionError::Mtmd(e)))?;
                    n_tokens
                } else {
                    let add_special = plan.as_ref().is_none_or(|p| p.add_special_tokens);
                    let parse_special = plan.as_ref().is_none_or(|p| p.parse_special);
                    let mut prompt_tokens = self.tokenize(&mm_prompt, add_special, parse_special)?;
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
                    if self.prefill_text_tokens(&mut prompt_tokens, cancel, &t_start)? {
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
                    n_prompt
                }
            } else {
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

                if self.prefill_text_tokens(&mut prompt_tokens, cancel, &t_start)? {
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
                n_prompt
            };

            let sampler = build_sampler(req)?;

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

        /// Prefill a slice of text tokens in `n_batch`-sized chunks. Returns `Ok(true)` if
        /// cancelled mid-prefill.
        fn prefill_text_tokens(
            &mut self,
            prompt_tokens: &mut [ffi::LlamaToken],
            cancel: Option<&AtomicBool>,
            _t_start: &Instant,
        ) -> Result<bool, EngineError> {
            let n_prompt = prompt_tokens.len();
            let batch_cap = (self.n_batch as usize).max(1);
            let mut offset = 0usize;
            while offset < n_prompt {
                if is_cancelled(cancel) {
                    return Ok(true);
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
            Ok(false)
        }

        /// Extract intermediate or final hidden states (`[seq_len, hidden_dim]`) via
        /// `llama_set_embeddings` + `cb_eval` tensor capture (`l_out-{layer}` / multi-layer
        /// `[9, 18, 27]` / `result_norm` / `inp_embd`) with optional `libmtmd` vision/video
        /// conditioning and exact per-token modality tags (`0` = vision, `1` = text).
        pub fn extract_hidden_states(
            &mut self,
            prompt: &str,
            spec: &HiddenStateSpec,
            multimodal: Option<&MultimodalPayload>,
            cancel: Option<&AtomicBool>,
        ) -> Result<HiddenStateOutput, EngineError> {
            let t_start = Instant::now();

            // Validate requested layer targets against the loaded model depth when known.
            if self.n_layer > 0 {
                for target in &spec.targets {
                    if let HiddenStateTarget::LayerOut(idx) = target
                        && *idx >= self.n_layer
                    {
                        return Err(EngineError::HiddenState(format!(
                            "requested layer l_out-{idx} out of range for model with {} layers (0..{})",
                            self.n_layer,
                            self.n_layer - 1
                        )));
                    }
                }
            }

            // Clear KV / recurrent state before encoding.
            // SAFETY: `self.ctx` is valid and exclusively borrowed via `&mut self`.
            unsafe {
                let mem = ffi::llama_get_memory(self.ctx);
                if !mem.is_null() {
                    ffi::llama_memory_clear(mem, true);
                }
                ffi::llama_set_embeddings(self.ctx, true);
            }
            let _embd_guard = EmbeddingsModeGuard { ctx: self.ctx };

            let capture_state = HiddenStateCaptureState::new(&spec.targets)?;
            let capture_slot = self.capture_slot.as_ref().cloned().ok_or_else(|| {
                EngineError::HiddenState("capture slot unavailable on LlamaEngine".into())
            })?;
            // RAII guard ensures `capture_slot` is disarmed even if eval returns early or panics.
            let capture_guard = CaptureSlotGuard::arm(capture_slot, capture_state)?;

            let (n_tokens, token_tags, used_multimodal) =
                if let Some(mm) = multimodal.filter(|m| m.has_media_or_mode()) {
                    let default_marker = self
                        .mtmd
                        .as_ref()
                        .map(|m| m.marker().to_owned())
                        .unwrap_or_else(|| DEFAULT_MEDIA_MARKER.to_owned());
                    let (mm_prompt, bitmaps, plan) =
                        mm.build_prompt_and_bitmaps(prompt, &default_marker)?;
                    let add_special = plan
                        .as_ref()
                        .map_or(spec.add_special_tokens, |p| p.add_special_tokens);
                    let parse_special = plan
                        .as_ref()
                        .map_or(spec.parse_special, |p| p.parse_special);

                    if !bitmaps.is_empty() {
                        let vision_start_id = self.single_special_token(VISION_START_TOKEN);
                        let vision_end_id = self.single_special_token(VISION_END_TOKEN);
                        let mtmd = self.mtmd.as_mut().ok_or_else(|| {
                            EngineError::Vision(crate::vision::VisionError::MtmdUnavailable(
                                "multimodal hidden-state extraction requires a loaded `mmproj` projector"
                                    .into(),
                            ))
                        })?;
                        let chunks =
                            mtmd.tokenize(&mm_prompt, add_special, parse_special, &bitmaps)?;
                        let total_tokens = chunks.total_tokens();
                        if total_tokens == 0 {
                            return Err(EngineError::HiddenState(
                                "multimodal prompt tokenized to 0 tokens".into(),
                            ));
                        }
                        if total_tokens > self.n_ctx as usize {
                            return Err(EngineError::ContextExceeded {
                                prompt_tokens: total_tokens,
                                n_ctx: self.n_ctx,
                            });
                        }
                        let token_tags = build_token_tags_from_mtmd_chunks(
                            chunks.spans(),
                            vision_start_id,
                            vision_end_id,
                        );
                        // SAFETY: `self.ctx` belongs to the same `self.model` that owns `mtmd`.
                        unsafe {
                            mtmd.inner_mut().eval_chunks(
                                self.ctx,
                                &chunks,
                                0,
                                0,
                                (self.n_batch as i32).max(1),
                                true,
                            )
                        }
                        .map_err(|e| EngineError::Vision(crate::vision::VisionError::Mtmd(e)))?;
                        (total_tokens, token_tags, true)
                    } else {
                        let mut tokens = self.tokenize(&mm_prompt, add_special, parse_special)?;
                        if tokens.is_empty() {
                            return Err(EngineError::HiddenState(
                                "prompt tokenized to 0 tokens".into(),
                            ));
                        }
                        let n_tokens = tokens.len();
                        if n_tokens > self.n_ctx as usize {
                            return Err(EngineError::ContextExceeded {
                                prompt_tokens: n_tokens,
                                n_ctx: self.n_ctx,
                            });
                        }
                        if self.prefill_text_tokens(&mut tokens, cancel, &t_start)? {
                            return Err(EngineError::HiddenState(
                                "hidden-state extraction cancelled".into(),
                            ));
                        }
                        (n_tokens, vec![TOKEN_TAG_TEXT; n_tokens], false)
                    }
                } else {
                    let mut tokens =
                        self.tokenize(prompt, spec.add_special_tokens, spec.parse_special)?;
                    if tokens.is_empty() {
                        return Err(EngineError::HiddenState(
                            "prompt tokenized to 0 tokens".into(),
                        ));
                    }
                    let n_tokens = tokens.len();
                    if n_tokens > self.n_ctx as usize {
                        return Err(EngineError::ContextExceeded {
                            prompt_tokens: n_tokens,
                            n_ctx: self.n_ctx,
                        });
                    }
                    if self.prefill_text_tokens(&mut tokens, cancel, &t_start)? {
                        return Err(EngineError::HiddenState(
                            "hidden-state extraction cancelled".into(),
                        ));
                    }
                    (n_tokens, vec![TOKEN_TAG_TEXT; n_tokens], false)
                };

            let mut captured = capture_guard.disarm_and_take()?;

            // Guarded `FinalNorm` fallback: strictly single-batch non-multimodal text prefill so
            // `llama_get_embeddings_ith(ctx, i)` never indexes past `last_batch_tokens` (`GGML_ABORT`).
            if !captured.all_captured()
                && let Some(total_elems) = check_final_norm_ith_fallback(
                    &spec.targets,
                    used_multimodal,
                    n_tokens,
                    self.n_batch as usize,
                    self.n_embd,
                )?
            {
                let mut rows = Vec::with_capacity(total_elems);
                let mut fallback_ok = true;
                for i in 0..n_tokens {
                    // SAFETY: Single-batch text decode (`n_tokens <= n_batch`) completed with
                    // embeddings enabled; valid ptr covers `self.n_embd` contiguous `f32` values.
                    let ptr = unsafe { ffi::llama_get_embeddings_ith(self.ctx, i as i32) };
                    if ptr.is_null() {
                        fallback_ok = false;
                        break;
                    }
                    // SAFETY: `ptr` is non-null and points to `self.n_embd` contiguous `f32` values.
                    let slice = unsafe { std::slice::from_raw_parts(ptr, self.n_embd) };
                    rows.extend_from_slice(slice);
                }
                if fallback_ok {
                    captured.record_f32_rows("result_norm", self.n_embd, n_tokens, &rows)?;
                }
            }

            let stats = HiddenStateStats {
                prompt_tokens: n_tokens as u32,
                vision_tokens: 0,
                text_tokens: 0,
                encode_ms: t_start.elapsed().as_secs_f64() * 1000.0,
                memory_breakdown: self.memory_breakdown(),
            };
            captured.assemble(spec.dtype, spec.concat_layers, token_tags, stats)
        }

        /// Resolve a single special token string (e.g. `<|vision_start|>`) to its token ID.
        fn single_special_token(&self, token_str: &str) -> Option<ffi::LlamaToken> {
            let ids = self.tokenize(token_str, false, true).ok()?;
            if ids.len() == 1 {
                Some(ids[0])
            } else {
                None
            }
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

    #[test]
    fn bf16_rne_and_f16_conversions_preserve_precision_and_ties() {
        // Exact BF16 values round-trip cleanly.
        for &v in &[0.0f32, -0.0, 1.0, -2.5, 42.0, 1024.0] {
            let bf = f32_to_bf16_rne(v);
            assert_eq!(bf16_to_f32(bf).to_bits(), v.to_bits());
        }
        // Round-to-nearest-even tie check: 1.0 = 0x3F80_0000; half ULP = 0x3F80_8000 -> rounds to even 0x3F80.
        assert_eq!(f32_to_bf16_rne(f32::from_bits(0x3F80_8000)), 0x3F80);
        // Odd LSB tie: 0x3F81_8000 -> rounds up to even 0x3F82.
        assert_eq!(f32_to_bf16_rne(f32::from_bits(0x3F81_8000)), 0x3F82);
        // Quiet NaN stays NaN.
        assert!(bf16_to_f32(f32_to_bf16_rne(f32::NAN)).is_nan());

        // IEEE-754 binary16 conversions: 0.0, 1.0 (0x3C00), -2.0 (0xC000), 0.5 (0x3800), smallest subnormal (0x0001).
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f16_to_f32(0xC000), -2.0);
        assert_eq!(f16_to_f32(0x3800), 0.5);
        assert!((f16_to_f32(0x0001) - 2.0f32.powi(-24)).abs() < 1e-12);
    }

    #[test]
    fn hidden_state_capture_selects_l_out_50_and_distinguishes_pre_vs_final_norm() {
        // Direct l_out-50 target (pre-final-norm hook).
        let mut cap =
            HiddenStateCaptureState::new(&[HiddenStateTarget::LayerOut(50)]).expect("capture");
        assert!(cap.should_observe("l_out-50"));
        assert!(!cap.should_observe("l_out-49"));
        assert!(!cap.should_observe("result_norm"));
        assert!(!cap.should_observe("ffn_out-50"));

        // Verify HF 1-based helper maps hidden_states[50] -> l_out-49 and hidden_states[0] -> embd.
        assert_eq!(
            HiddenStateTarget::from_hf_hidden_state(50).tensor_name(),
            "l_out-49"
        );
        assert_eq!(
            HiddenStateTarget::from_hf_hidden_state(0).tensor_name(),
            "embd"
        );
        assert_eq!(HiddenStateTarget::FinalNorm.tensor_name(), "result_norm");

        // Simulate 2-chunk prefill (2 tokens then 1 token, hidden_dim = 4).
        cap.record_f32_rows("l_out-49", 4, 2, &[99.0; 8])
            .expect("ignored non-target");
        cap.record_f32_rows("l_out-50", 4, 2, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
            .expect("chunk 1");
        cap.record_f32_rows("l_out-50", 4, 1, &[9.0, 10.0, 11.0, 12.0])
            .expect("chunk 2");
        cap.record_f32_rows("result_norm", 4, 3, &[0.0; 12])
            .expect("ignored final norm");

        let out = cap
            .assemble(
                HiddenStateDtype::F32,
                true,
                vec![TOKEN_TAG_TEXT, TOKEN_TAG_VISION, TOKEN_TAG_TEXT],
                HiddenStateStats::default(),
            )
            .expect("assemble");
        assert_eq!(out.shape, [3, 4]);
        assert_eq!(out.dtype, HiddenStateDtype::F32);
        assert_eq!(out.captured_layers, vec!["l_out-50"]);
        assert_eq!(
            out.token_tags,
            vec![TOKEN_TAG_TEXT, TOKEN_TAG_VISION, TOKEN_TAG_TEXT]
        );
        assert_eq!(out.stats.prompt_tokens, 3);
        assert_eq!(out.stats.vision_tokens, 1);
        assert_eq!(out.stats.text_tokens, 2);
        let decoded: Vec<f32> = out
            .bytes()
            .expect("bytes")
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        assert_eq!(
            decoded,
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0]
        );
    }

    #[test]
    fn hidden_state_capture_multi_layer_9_18_27_concatenates_per_token() {
        let targets = [
            HiddenStateTarget::LayerOut(9),
            HiddenStateTarget::LayerOut(18),
            HiddenStateTarget::LayerOut(27),
        ];
        let mut cap = HiddenStateCaptureState::new(&targets).expect("capture");
        assert!(cap.should_observe("l_out-9"));
        assert!(cap.should_observe("l_out-18"));
        assert!(cap.should_observe("l_out-27"));
        assert!(!cap.should_observe("l_out-10"));

        // 2 tokens, hidden_dim = 2 per layer -> concatenated [2, 6].
        cap.record_f32_rows("l_out-9", 2, 2, &[1.0, 2.0, 3.0, 4.0])
            .expect("l9");
        // Test BF16 raw bytes path for l_out-18.
        let l18_bf16 = encode_f32_slice_as_dtype(&[10.0, 20.0, 30.0, 40.0], HiddenStateDtype::Bf16);
        cap.record_raw_ggml_bytes("l_out-18", GGML_TYPE_BF16, 2, 2, &l18_bf16)
            .expect("l18");
        cap.record_f32_rows("l_out-27", 2, 2, &[100.0, 200.0, 300.0, 400.0])
            .expect("l27");

        let out = cap
            .assemble(
                HiddenStateDtype::Bf16,
                true,
                vec![TOKEN_TAG_TEXT, TOKEN_TAG_TEXT],
                HiddenStateStats::default(),
            )
            .expect("assemble");
        assert_eq!(out.shape, [2, 6]);
        assert_eq!(out.captured_layers, vec!["l_out-9", "l_out-18", "l_out-27"]);
        let vals: Vec<f32> = out
            .bytes()
            .expect("bytes")
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| bf16_to_f32(u16::from_le_bytes(c)))
            .collect();
        // Token 0: [l9_0, l18_0, l27_0], Token 1: [l9_1, l18_1, l27_1]
        assert_eq!(
            vals,
            vec![1.0, 2.0, 10.0, 20.0, 100.0, 200.0, 3.0, 4.0, 30.0, 40.0, 300.0, 400.0]
        );
    }

    #[test]
    fn hidden_state_capture_supports_final_norm_target() {
        let mut cap =
            HiddenStateCaptureState::new(&[HiddenStateTarget::FinalNorm]).expect("capture");
        assert!(cap.should_observe("result_norm"));
        assert!(!cap.should_observe("l_out-0"));
        cap.record_f32_rows("result_norm", 3, 2, &[0.5, -1.0, 2.0, 1.5, 0.0, -0.5])
            .expect("record");
        let out = cap
            .assemble(
                HiddenStateDtype::F32,
                true,
                Vec::new(),
                HiddenStateStats::default(),
            )
            .expect("assemble");
        assert_eq!(out.shape, [2, 3]);
        assert_eq!(out.captured_layers, vec!["result_norm"]);
        assert_eq!(out.token_tags, vec![TOKEN_TAG_TEXT, TOKEN_TAG_TEXT]);
    }

    #[test]
    fn safetensors_spool_writer_round_trips_bf16_and_f32_and_blocks_traversal_and_symlinks() {
        let dir = tempfile::tempdir().expect("tempdir");
        let spool = dir.path().join("spool-hs");

        let mut cap =
            HiddenStateCaptureState::new(&[HiddenStateTarget::LayerOut(50)]).expect("capture");
        cap.record_f32_rows("l_out-50", 4, 2, &[1.0, -2.0, 3.5, 4.0, -0.5, 6.0, 7.0, 8.0])
            .expect("record");
        let out_bf16 = cap
            .assemble(
                HiddenStateDtype::Bf16,
                true,
                vec![TOKEN_TAG_TEXT, TOKEN_TAG_VISION],
                HiddenStateStats::default(),
            )
            .expect("assemble bf16");

        let receipt = write_hidden_states_to_spool(
            &spool,
            "hidden_states.safetensors",
            HiddenStateSpoolFormat::Safetensors,
            &out_bf16,
        )
        .expect("write safetensors");
        assert!(receipt.digest.starts_with("sha256:"));
        assert_eq!(receipt.format, HiddenStateSpoolFormat::Safetensors);

        // Parse safetensors binary layout: 8-byte LE header len + JSON header + raw tensor bytes.
        let raw = fs::read(&receipt.path).expect("read safetensors");
        assert_eq!(raw.len() as u64, receipt.length);
        let header_len = u64::from_le_bytes(raw[..8].try_into().unwrap()) as usize;
        let header: serde_json::Value =
            serde_json::from_slice(&raw[8..8 + header_len]).expect("valid safetensors json");
        assert_eq!(header["hidden_states"]["dtype"], "BF16");
        assert_eq!(header["hidden_states"]["shape"], serde_json::json!([2, 4]));
        assert_eq!(header["hidden_states"]["data_offsets"], serde_json::json!([0, 16]));
        assert_eq!(header["token_tags"]["dtype"], "U8");
        assert_eq!(header["token_tags"]["shape"], serde_json::json!([2]));
        assert_eq!(header["token_tags"]["data_offsets"], serde_json::json!([16, 18]));
        assert_eq!(header["__metadata__"]["captured_layers"], "l_out-50");

        let data_section = &raw[8 + header_len..];
        assert_eq!(&data_section[..16], out_bf16.bytes().unwrap());
        assert_eq!(&data_section[16..18], &[TOKEN_TAG_TEXT, TOKEN_TAG_VISION]);

        // Raw `.bin` F32 spool write.
        let mut cap_f32 =
            HiddenStateCaptureState::new(&[HiddenStateTarget::FinalNorm]).expect("capture f32");
        cap_f32
            .record_f32_rows("result_norm", 2, 1, &[0.25, -0.75])
            .expect("record f32");
        let out_f32 = cap_f32
            .assemble(
                HiddenStateDtype::F32,
                true,
                vec![TOKEN_TAG_TEXT],
                HiddenStateStats::default(),
            )
            .expect("assemble f32");
        let bin_receipt = write_hidden_states_to_spool(
            &spool,
            "hidden_states.bin",
            HiddenStateSpoolFormat::Bin,
            &out_f32,
        )
        .expect("write bin");
        assert_eq!(bin_receipt.length, 8);
        assert_eq!(fs::read(&bin_receipt.path).expect("read bin"), out_f32.bytes().unwrap());

        // Path traversal rejections on filename and spool path.
        assert!(write_hidden_states_to_spool(
            &spool,
            "../escape.safetensors",
            HiddenStateSpoolFormat::Safetensors,
            &out_bf16
        )
        .is_err());
        assert!(write_hidden_states_to_spool(
            &spool,
            "sub/nested.safetensors",
            HiddenStateSpoolFormat::Safetensors,
            &out_bf16
        )
        .is_err());
        assert!(write_hidden_states_to_spool(
            &dir.path().join("spool-hs").join("..").join("escape"),
            "hidden_states.safetensors",
            HiddenStateSpoolFormat::Safetensors,
            &out_bf16
        )
        .is_err());

        // Symlink rejections (both symlinked target file inside spool AND symlinked spool dir).
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let outside_file = dir.path().join("outside.txt");
            fs::write(&outside_file, b"untouched").expect("write outside");
            let sym_target = spool.join("link.safetensors");
            symlink(&outside_file, &sym_target).expect("create target symlink");
            assert!(write_hidden_states_to_spool(
                &spool,
                "link.safetensors",
                HiddenStateSpoolFormat::Safetensors,
                &out_bf16
            )
            .is_err());
            assert_eq!(fs::read(&outside_file).expect("outside intact"), b"untouched");

            let outside_dir = dir.path().join("outside-dir");
            fs::create_dir(&outside_dir).expect("mkdir outside");
            let sym_spool = dir.path().join("spool-link");
            symlink(&outside_dir, &sym_spool).expect("create spool symlink");
            assert!(write_hidden_states_to_spool(
                &sym_spool,
                "hidden_states.safetensors",
                HiddenStateSpoolFormat::Safetensors,
                &out_bf16
            )
            .is_err());

            // Intermediate parent symlink before `create_dir_all` must also be refused!
            let nested_under_sym = sym_spool.join("nested").join("leaf");
            assert!(write_hidden_states_to_spool(
                &nested_under_sym,
                "hidden_states.safetensors",
                HiddenStateSpoolFormat::Safetensors,
                &out_bf16
            )
            .is_err());
            assert!(
                !outside_dir.join("nested").exists(),
                "must not create directories through an intermediate symlink"
            );
        }
    }

    #[test]
    fn ggml_2d_tensor_layout_and_callback_error_recording_and_fallback_guards() {
        // Dense F32 [4, 3, 1, 1] -> contiguous.
        let dense = validate_ggml_2d_tensor_layout(
            "l_out-50",
            GGML_TYPE_F32,
            [4, 3, 1, 1],
            [4, 16, 48, 48],
            48,
        )
        .expect("dense F32");
        assert!(dense.is_contiguous);
        assert_eq!(dense.hidden_dim, 4);
        assert_eq!(dense.n_tokens, 3);

        // Strided 2D view (e.g. `ggml_view_2d` on Qwen3-VL `embd`): nb[1] = 32 > row_bytes = 16.
        let strided = validate_ggml_2d_tensor_layout(
            "embd",
            GGML_TYPE_F32,
            [4, 3, 1, 1],
            [4, 32, 96, 96],
            96,
        )
        .expect("strided 2D view");
        assert!(!strided.is_contiguous);
        assert_eq!(strided.row_stride_bytes, 32);

        // Reject 3D/4D shapes (`ne[2] != 1` or `ne[3] != 1`).
        assert!(validate_ggml_2d_tensor_layout(
            "l_out-50",
            GGML_TYPE_F32,
            [4, 3, 2, 1],
            [4, 16, 48, 96],
            96
        )
        .is_err());
        // Reject non-contiguous innermost stride `nb[0] != elem_bytes`.
        assert!(validate_ggml_2d_tensor_layout(
            "l_out-50",
            GGML_TYPE_BF16,
            [4, 2, 1, 1],
            [4, 16, 32, 32],
            32
        )
        .is_err());
        // Reject truncated backing `nbytes`.
        assert!(validate_ggml_2d_tensor_layout(
            "l_out-50",
            GGML_TYPE_F32,
            [4, 3, 1, 1],
            [4, 32, 96, 96],
            64
        )
        .is_err());

        // `record_raw_ggml_bytes` must record `self.error` on byte length mismatch so `assemble()` surfaces it.
        let mut cap =
            HiddenStateCaptureState::new(&[HiddenStateTarget::LayerOut(50)]).expect("cap");
        assert!(cap
            .record_raw_ggml_bytes("l_out-50", GGML_TYPE_F32, 4, 2, &[0u8; 12])
            .is_err());
        assert!(!cap.should_observe("l_out-50"));
        let err = cap
            .assemble(
                HiddenStateDtype::F32,
                true,
                Vec::new(),
                HiddenStateStats::default(),
            )
            .unwrap_err();
        assert!(err.to_string().contains("byte length"), "{err}");

        // Guarded FinalNorm fallback: single-batch text allowed; multi-batch & multimodal refused.
        assert_eq!(
            check_final_norm_ith_fallback(&[HiddenStateTarget::FinalNorm], false, 8, 512, 64)
                .expect("single batch"),
            Some(512)
        );
        assert!(
            check_final_norm_ith_fallback(&[HiddenStateTarget::FinalNorm], false, 600, 512, 64)
                .is_err()
        );
        assert!(
            check_final_norm_ith_fallback(&[HiddenStateTarget::FinalNorm], true, 8, 512, 64)
                .is_err()
        );
        assert!(
            check_final_norm_ith_fallback(
                &[HiddenStateTarget::FinalNorm],
                false,
                usize::MAX,
                usize::MAX,
                64
            )
            .is_err()
        );
    }
}
