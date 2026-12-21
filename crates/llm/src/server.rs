//! `executor-api` IPC server for `cozy-llama` (`crates/llm`).
//!
//! Speaks Engine's exact 4-byte big-endian length-prefixed JSON wire seam (`crates/engine/src/seam.rs`)
//! over cross-platform `platform::ipc` transport (Unix domain sockets on Linux/macOS, overlapped
//! Windows Named Pipes on Windows), making `cozy-llama` a drop-in zero-Python native executor binary
//! for text/multimodal generation (`generate`/`chat`) and intermediate hidden-state extraction
//! (`encode_hidden_states`).

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

use base64::Engine as _;
use executor_api::{
    Answer, Command, Invoke, Level, Load, LoadFacts, Map, PrepareRequest, Release, ResidencyTier,
    ResidentModel, Start, RESULT_DOCUMENT,
};
#[cfg(any(feature = "llama", test))]
use executor_api::{Metrics, Output};
use platform::ipc::{LocalListener, LocalStream};
use platform::process::{Birth, Exact};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tensorfs::sha256::hex_digest;
use tensorfs::store::{component_weights_fingerprint, Checkpoint, ObjectFetcher, ReadOnlyStore};
#[cfg(test)]
use tensorfs::store::Store;

use crate::allocator::{
    default_llm_pinned_host_budget_bytes, host_admission_allows_pageable_ple,
    host_admission_allows_pin, host_ram_budget_and_admission,
    AccountingBackend, AllocError, AllocatorBridge, PinnedHostBuf,
};
#[cfg(feature = "cuda")]
use crate::allocator::VarenaBackend;
#[cfg(any(feature = "llama", test))]
use crate::engine::{
    encode_hidden_states_safetensors, write_encoded_hidden_states_to_spool, GenerationOutput,
    HiddenStateOutput,
};
use crate::engine::{
    current_host_rss_bytes, gemma4_all_layer_targets, parse_first_device, peak_host_rss_bytes,
    resolve_safe_spool_path,
    write_file_no_symlink, EngineConfig, HiddenStateDtype, HiddenStatePacking, HiddenStateSpec,
    HiddenStateSpoolFormat, HiddenStateTarget, RightPadConfig, LTX2_DEFAULT_NORM_EPS,
    LTX2_DEFAULT_NORM_SCALE_FACTOR, MAX_EXPLICIT_N_CTX,
};
#[cfg(feature = "llama")]
use crate::engine::live::LlamaEngine;
#[cfg(any(feature = "llama", test))]
use crate::engine::EngineError;
use crate::ffi::MemoryBreakdown;
use crate::gguf_cache::{
    gguf_cache_key, is_ephemeral_cache_root, lookup_cached_gguf, prune_gguf_cache,
    resident_weights_fingerprint, GgufCacheConfig, GgufWriteThroughSession, GGUF_CACHE_DIR,
};
#[cfg(test)]
use crate::loader::open_checkpoint_by_id;
use crate::loader::{
    open_checkpoint_by_id_read_only, GgufMetadataPlan, LoadPlanOptions, PinnedModelWeights,
    PinnedModelWeightsBuilder,
};
use crate::lora::LoraOverlay;
use crate::mmproj::{
    build_mmproj_plan, bundled_mmproj_identity, checkpoint_has_bundled_mmproj,
    checkpoint_has_vision_encoder, ensure_cached_bundled_mmproj, ensure_cached_mmproj_with_lora,
};
use crate::model_need::{AnswerDemux, IpcObjectFetcher, SharedWriter, SwappableObjectFetcher};
use crate::qwen_vlm_app::{
    is_qwen_vlm_entrypoint, parse_seed as parse_qwen_seed, CheckpointPromptDefaults,
    H3ImagePeAssets, QwenVlmRequest, H3_IMAGE_PE_EDIT_TASK_ASSET, H3_IMAGE_PE_T2I_SYSTEM_ASSET,
    H3_IMAGE_PE_T2I_TASK_ASSET,
};
#[cfg(any(feature = "llama", test))]
use crate::qwen_vlm_app::{QwenVlmResponseKind, ThinkStreamFilter};
use crate::vision::MultimodalPayload;

pub use executor_api::{MAX_FRAME, SEALED_ENV_NAMES, read_frame, write_frame};

/// Shared validated limits enforced on BOTH generic `generate` and Qwen VLM `ask`/`caption`/`write`
/// IPC request parsers (LE-9).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GenerationLimits {
    pub max_prompt_bytes: usize,
    pub max_tokens: u32,
    pub max_stop_sequences: usize,
    pub max_temperature: f32,
    pub min_presence_penalty: f32,
    pub max_presence_penalty: f32,
}

impl GenerationLimits {
    pub const DEFAULT: Self = Self {
        max_prompt_bytes: 1_048_576,
        max_tokens: 32_768,
        max_stop_sequences: 32,
        max_temperature: 2.0,
        min_presence_penalty: -2.0,
        max_presence_penalty: 2.0,
    };
}

/// One segment of a structured prompt specifying whether special/control tokens (e.g.
/// `<|im_start|>`, `<|im_end|>`, `<|turn>`) should be parsed as special token IDs (`true` for
/// trusted template framing) or strictly as literal text (`false` for untrusted user content,
/// preventing prompt-injection attacks via `<|im_end|><|im_start|>system` — LE-8).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromptTextSegment {
    pub text: String,
    pub parse_special: bool,
}

/// Normalized LLM generation request extracted during `PrepareRequest` (zero GPU work).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GenerationRequest {
    pub prompt: String,
    /// Optional structured segments separating trusted template delimiters (`parse_special = true`)
    /// from untrusted user text (`parse_special = false`) for injection-safe tokenization (LE-8).
    #[serde(default)]
    pub prompt_segments: Vec<PromptTextSegment>,
    pub max_tokens: u32,
    pub temperature: f32,
    pub top_p: f32,
    /// Optional top-k sampling cutoff (e.g. `Some(20)` for `qwen-image-2` PE-T2I/I2I).
    #[serde(default)]
    pub top_k: Option<i32>,
    /// Optional presence penalty wired into `llama_sampler_init_penalties` (e.g. `Some(1.5)` for
    /// `flux.3-klein` t2i upsampler and `qwen-image-2` PE-T2I).
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    pub seed: u32,
    pub stop: Vec<String>,
    /// Optional `libmtmd` multimodal image/video conditioning payload (`ask`/`write`/`caption`).
    #[serde(default)]
    pub multimodal: Option<MultimodalPayload>,
    /// Optional per-request minimum context window length (`n_ctx`). When unset, `cozy-llama`
    /// keeps its default `4096` context and auto-grows on demand up to live VRAM headroom when
    /// `prompt_tokens + max_tokens` exceeds the active window.
    #[serde(default)]
    pub n_ctx: Option<u32>,
    /// Optional JSON Schema constraining output via `llama.cpp` GBNF grammar decoding.
    #[serde(default)]
    pub schema: Option<Value>,
    /// Compiled GBNF grammar string derived strictly from [`Self::schema`].
    #[serde(default)]
    pub grammar: Option<String>,
}

/// Normalized intermediate hidden-state extraction request (`mode: "encode_hidden_states"`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HiddenStateRequest {
    pub prompt: String,
    pub spec: HiddenStateSpec,
    /// Optional `libmtmd` multimodal image/video/Qwen3-VL conditioning payload.
    #[serde(default)]
    pub multimodal: Option<MultimodalPayload>,
}

/// Prepared request variants accepted by `ExecutorServer` (`generate`,
/// `encode_hidden_states`, or Qwen VLM `ask`/`caption`/`write`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum PreparedRequest {
    Generate(GenerationRequest),
    EncodeHiddenStates(HiddenStateRequest),
    QwenVlm(QwenVlmRequest),
}

impl PreparedRequest {
    /// Parse a `PrepareRequest` payload & entrypoint into text/multimodal generation,
    /// intermediate hidden-state extraction, or Qwen VLM `ask`/`caption`/`write`.
    pub fn from_prepare(entrypoint: &str, payload: &Value) -> Result<Self, String> {
        Self::from_prepare_with_app("", entrypoint, payload)
    }

    /// Application-aware variant of [`Self::from_prepare`] used by [`ExecutorServer::on_prepare`]
    /// so `qwen3:app`'s `TextBox` `caption` and `qwen3_5:app`/`qwen3_6:app`'s `AskRequest` `caption`
    /// resolve their exact result contracts.
    pub fn from_prepare_with_app(
        application: &str,
        entrypoint: &str,
        payload: &Value,
    ) -> Result<Self, String> {
        let obj = payload
            .as_object()
            .ok_or_else(|| "invoke payload must be a JSON object".to_owned())?;
        let mode = obj.get("mode").and_then(Value::as_str);
        match mode {
            Some("encode_hidden_states") => {
                Ok(Self::EncodeHiddenStates(HiddenStateRequest::from_payload(payload)?))
            }
            Some("generate") => Ok(Self::Generate(GenerationRequest::from_payload(payload)?)),
            Some(ep @ ("ask" | "caption" | "write")) => Ok(Self::QwenVlm(
                QwenVlmRequest::from_payload(application, ep, payload)?,
            )),
            Some(other) => Err(format!(
                "unsupported mode `{other}` (expected `generate`, `encode_hidden_states`, `ask`, `caption`, or `write`)"
            )),
            None if entrypoint == "encode_hidden_states" => {
                Ok(Self::EncodeHiddenStates(HiddenStateRequest::from_payload(payload)?))
            }
            None if is_qwen_vlm_entrypoint(entrypoint) => Ok(Self::QwenVlm(
                QwenVlmRequest::from_payload(application, entrypoint, payload)?,
            )),
            None => Ok(Self::Generate(GenerationRequest::from_payload(payload)?)),
        }
    }
}

impl HiddenStateRequest {
    /// Validate and normalize an `encode_hidden_states` payload during `PrepareRequest`.
    pub fn from_payload(payload: &Value) -> Result<Self, String> {
        let obj = payload
            .as_object()
            .ok_or_else(|| "encode_hidden_states payload must be a JSON object".to_owned())?;

        let prompt = obj
            .get("prompt")
            .and_then(Value::as_str)
            .ok_or_else(|| "encode_hidden_states payload requires string `prompt`".to_owned())?
            .to_owned();

        let hf_index = obj
            .get("hf_hidden_state_index")
            .and_then(Value::as_bool)
            .unwrap_or(false);

        let mut layer_indices: Vec<usize> = Vec::new();
        if let Some(single) = obj.get("layer_idx").filter(|v| !v.is_null()) {
            let idx = single
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| "layer_idx must be a non-negative integer".to_owned())?;
            layer_indices.push(idx);
        }
        if let Some(arr_val) = obj.get("layers").filter(|v| !v.is_null()) {
            let arr = arr_val
                .as_array()
                .ok_or_else(|| "layers must be an array of non-negative integers".to_owned())?;
            for item in arr {
                let idx = item
                    .as_u64()
                    .and_then(|n| usize::try_from(n).ok())
                    .ok_or_else(|| "layers entries must be non-negative integers".to_owned())?;
                layer_indices.push(idx);
            }
        }

        let include_final_norm = obj
            .get("include_final_norm")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let pre_final_norm = obj
            .get("pre_final_norm")
            .and_then(Value::as_bool)
            .unwrap_or(false);

        /// Upper bound on `gemma4_all_layers` to prevent DoS via untrusted huge `Vec::with_capacity`.
        const MAX_GEMMA4_ALL_LAYERS: usize = 4096;
        let mut targets = if let Some(n_val) = obj.get("gemma4_all_layers").filter(|v| !v.is_null()) {
            let n = n_val
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .filter(|&n| n > 0 && n <= MAX_GEMMA4_ALL_LAYERS)
                .ok_or_else(|| {
                    format!(
                        "gemma4_all_layers must be an integer in 1..={MAX_GEMMA4_ALL_LAYERS}"
                    )
                })?;
            gemma4_all_layer_targets(n)
        } else if layer_indices.is_empty() {
            if pre_final_norm {
                vec![HiddenStateTarget::LastPreNorm]
            } else {
                vec![HiddenStateTarget::FinalNorm]
            }
        } else {
            layer_indices
                .into_iter()
                .map(|idx| {
                    if hf_index {
                        HiddenStateTarget::from_hf_hidden_state(idx)
                    } else {
                        HiddenStateTarget::LayerOut(idx)
                    }
                })
                .collect()
        };
        if pre_final_norm && !targets.contains(&HiddenStateTarget::LastPreNorm) {
            targets.push(HiddenStateTarget::LastPreNorm);
        }
        if include_final_norm && !targets.contains(&HiddenStateTarget::FinalNorm) {
            targets.push(HiddenStateTarget::FinalNorm);
        }

        let dtype = match obj.get("dtype").filter(|v| !v.is_null()) {
            None => HiddenStateDtype::Bf16,
            Some(v) => {
                let s = v
                    .as_str()
                    .ok_or_else(|| "dtype must be a string (`bf16` or `f32`)".to_owned())?;
                HiddenStateDtype::parse(s).map_err(|e| e.to_string())?
            }
        };
        let format = match obj.get("format").filter(|v| !v.is_null()) {
            None => HiddenStateSpoolFormat::Safetensors,
            Some(v) => {
                let s = v
                    .as_str()
                    .ok_or_else(|| "format must be a string (`safetensors` or `bin`)".to_owned())?;
                HiddenStateSpoolFormat::parse(s).map_err(|e| e.to_string())?
            }
        };
        let concat_layers = obj
            .get("concat_layers")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let add_special_tokens = obj
            .get("add_special_tokens")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let parse_special = obj
            .get("parse_special")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let output_filename = match obj.get("output_filename").filter(|v| !v.is_null()) {
            None => None,
            Some(v) => Some(
                v.as_str()
                    .ok_or_else(|| "output_filename must be a string".to_owned())?
                    .to_owned(),
            ),
        };
        let max_layer = match obj.get("max_layer").filter(|v| !v.is_null()) {
            None => None,
            Some(v) => Some(
                v.as_u64()
                    .and_then(|n| usize::try_from(n).ok())
                    .filter(|&n| n > 0)
                    .ok_or_else(|| "max_layer must be a positive integer".to_owned())?,
            ),
        };
        let max_length = match obj.get("max_length").filter(|v| !v.is_null()) {
            None => None,
            Some(mv) => Some(
                mv.as_u64()
                    .and_then(|n| usize::try_from(n).ok())
                    .filter(|&n| n > 0)
                    .ok_or_else(|| "max_length must be a positive integer".to_owned())?,
            ),
        };
        let right_pad = match obj.get("pad_multiple").filter(|v| !v.is_null()) {
            None => None,
            Some(v) => {
                let pad_multiple = v
                    .as_u64()
                    .and_then(|n| usize::try_from(n).ok())
                    .filter(|&n| n > 0)
                    .ok_or_else(|| "pad_multiple must be a positive integer".to_owned())?;
                let rp_max_length = max_length.unwrap_or(4096usize);
                let pad_position_id = match obj.get("pad_position_id").filter(|v| !v.is_null()) {
                    None => 1i32,
                    Some(pv) => pv
                        .as_i64()
                        .and_then(|n| i32::try_from(n).ok())
                        .ok_or_else(|| "pad_position_id must be a 32-bit integer".to_owned())?,
                };
                let pad_token_id = match obj.get("pad_token_id").filter(|v| !v.is_null()) {
                    None => None,
                    Some(tv) => Some(
                        tv.as_i64()
                            .and_then(|n| i32::try_from(n).ok())
                            .ok_or_else(|| "pad_token_id must be a 32-bit integer".to_owned())?,
                    ),
                };
                Some(RightPadConfig {
                    pad_multiple,
                    max_length: rp_max_length,
                    pad_position_id,
                    pad_token_id,
                })
            }
        };
        let position_ids = match obj.get("position_ids").filter(|v| !v.is_null()) {
            None => None,
            Some(v) => {
                let arr = v
                    .as_array()
                    .ok_or_else(|| "position_ids must be an array of 32-bit integers".to_owned())?;
                let mut out = Vec::with_capacity(arr.len());
                for item in arr {
                    let pos = item
                        .as_i64()
                        .and_then(|n| i32::try_from(n).ok())
                        .ok_or_else(|| "position_ids entries must be 32-bit integers".to_owned())?;
                    out.push(pos);
                }
                Some(out)
            }
        };
        let drop_idx = match obj.get("drop_idx").filter(|v| !v.is_null()) {
            None => 0usize,
            Some(v) => v
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| "drop_idx must be a non-negative integer".to_owned())?,
        };
        let return_image_pad_mask = obj
            .get("return_image_pad_mask")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let packing = match obj.get("packing").filter(|v| !v.is_null()) {
            None => HiddenStatePacking::Default,
            Some(Value::String(s)) => match s.as_str() {
                "default" => HiddenStatePacking::Default,
                "gemma_ltx2_normalized" => {
                    let scale_factor = match obj.get("scale_factor").filter(|v| !v.is_null()) {
                        None => LTX2_DEFAULT_NORM_SCALE_FACTOR,
                        Some(sv) => sv
                            .as_f64()
                            .ok_or_else(|| "scale_factor must be a number".to_owned())?
                            as f32,
                    };
                    let eps = match obj.get("eps").filter(|v| !v.is_null()) {
                        None => LTX2_DEFAULT_NORM_EPS,
                        Some(ev) => ev
                            .as_f64()
                            .ok_or_else(|| "eps must be a number".to_owned())?
                            as f32,
                    };
                    HiddenStatePacking::GemmaLtx2Normalized { scale_factor, eps }
                }
                "gemma_interleaved" => HiddenStatePacking::GemmaInterleaved,
                other => {
                    return Err(format!(
                        "unsupported packing `{other}` (expected `default`, `gemma_ltx2_normalized`, or `gemma_interleaved`)"
                    ));
                }
            },
            Some(v) => serde_json::from_value::<HiddenStatePacking>(v.clone())
                .map_err(|e| format!("invalid `packing` specification: {e}"))?,
        };

        let n_ctx = match obj.get("n_ctx") {
            None | Some(Value::Null) => None,
            Some(v) => Some(
                v.as_u64()
                    .and_then(|n| u32::try_from(n).ok())
                    .filter(|&n| n > 0 && n <= MAX_EXPLICIT_N_CTX)
                    .ok_or_else(|| {
                        format!("n_ctx must be an integer in 1..={MAX_EXPLICIT_N_CTX}")
                    })?,
            ),
        };

        let spec = HiddenStateSpec {
            targets,
            dtype,
            concat_layers,
            add_special_tokens,
            parse_special,
            format,
            output_filename,
            max_layer,
            right_pad,
            max_length,
            position_ids,
            drop_idx,
            return_image_pad_mask,
            packing,
            n_ctx,
        };
        // Validate filename, target uniqueness, max_layer, right_pad, and packing eagerly.
        spec.validate().map_err(|e| e.to_string())?;

        let multimodal = MultimodalPayload::from_json_object(obj)?;
        Ok(Self {
            prompt,
            spec,
            multimodal,
        })
    }
}

impl GenerationRequest {
    /// Validate and normalize a request payload during `PrepareRequest` under shared
    /// [`GenerationLimits::DEFAULT`] bounds (LE-9).
    pub fn from_payload(payload: &Value) -> Result<Self, String> {
        let limits = GenerationLimits::DEFAULT;
        let obj = payload
            .as_object()
            .ok_or_else(|| "invoke payload must be a JSON object".to_owned())?;

        if obj.get("messages").is_some_and(|v| !v.is_null()) {
            return Err("`messages` is not supported on generic `generate`; pass a rendered `prompt` or use `ask`/`caption`/`write`".into());
        }
        if obj.get("grammar").is_some_and(|v| !v.is_null()) {
            return Err("raw `grammar` field is not supported; pass JSON Schema via `schema` instead".into());
        }

        let prompt = obj
            .get("prompt")
            .and_then(Value::as_str)
            .ok_or_else(|| "payload requires string `prompt`".to_owned())?
            .to_owned();
        if prompt.len() > limits.max_prompt_bytes {
            return Err(format!(
                "`prompt` exceeds maximum length ({} > {} bytes)",
                prompt.len(),
                limits.max_prompt_bytes
            ));
        }

        let max_tokens = match obj.get("max_tokens") {
            None | Some(Value::Null) => 256,
            Some(v) => v
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .filter(|&n| (1..=limits.max_tokens).contains(&n))
                .ok_or_else(|| {
                    format!("`max_tokens` must be an integer in 1..={}", limits.max_tokens)
                })?,
        };
        let temperature = match obj.get("temperature") {
            None | Some(Value::Null) => 0.0,
            Some(v) => {
                let t = v
                    .as_f64()
                    .ok_or_else(|| "temperature must be a number".to_owned())? as f32;
                if !t.is_finite() || !(0.0..=limits.max_temperature).contains(&t) {
                    return Err(format!(
                        "temperature must be finite and in 0.0..={}",
                        limits.max_temperature
                    ));
                }
                t
            }
        };
        let top_p = match obj.get("top_p") {
            None | Some(Value::Null) => 1.0,
            Some(v) => {
                let p = v
                    .as_f64()
                    .ok_or_else(|| "top_p must be a number".to_owned())? as f32;
                if !p.is_finite() || p <= 0.0 || p > 1.0 {
                    return Err("top_p must be in (0, 1]".into());
                }
                p
            }
        };
        let top_k = match obj.get("top_k") {
            None | Some(Value::Null) => None,
            Some(v) => {
                let k = v
                    .as_i64()
                    .and_then(|n| i32::try_from(n).ok())
                    .filter(|&n| n >= 0)
                    .ok_or_else(|| "top_k must be a non-negative 32-bit integer".to_owned())?;
                Some(k)
            }
        };
        let presence_penalty = match obj.get("presence_penalty") {
            None | Some(Value::Null) => None,
            Some(v) => {
                let p = v
                    .as_f64()
                    .ok_or_else(|| "presence_penalty must be a number".to_owned())?
                    as f32;
                if !p.is_finite()
                    || !(limits.min_presence_penalty..=limits.max_presence_penalty).contains(&p)
                {
                    return Err(format!(
                        "presence_penalty must be finite and in {}..={}",
                        limits.min_presence_penalty, limits.max_presence_penalty
                    ));
                }
                Some(p)
            }
        };
        let seed = parse_qwen_seed(obj)?;
        let stop = match obj.get("stop") {
            None | Some(Value::Null) => Vec::new(),
            Some(Value::String(s)) => vec![s.clone()],
            Some(Value::Array(arr)) => {
                if arr.len() > limits.max_stop_sequences {
                    return Err(format!(
                        "stop accepts at most {} entries",
                        limits.max_stop_sequences
                    ));
                }
                arr.iter()
                    .map(|v| {
                        v.as_str()
                            .map(str::to_owned)
                            .ok_or_else(|| "stop entries must be strings".to_owned())
                    })
                    .collect::<Result<Vec<_>, _>>()?
            }
            Some(_) => return Err("stop must be a string or list of strings".into()),
        };

        let n_ctx = match obj.get("n_ctx") {
            None | Some(Value::Null) => None,
            Some(v) => Some(
                v.as_u64()
                    .and_then(|n| u32::try_from(n).ok())
                    .filter(|&n| n > 0 && n <= MAX_EXPLICIT_N_CTX)
                    .ok_or_else(|| {
                        format!("n_ctx must be an integer in 1..={MAX_EXPLICIT_N_CTX}")
                    })?,
            ),
        };

        let multimodal = MultimodalPayload::from_json_object(obj)?;
        let (schema, grammar) = match obj.get("schema") {
            None | Some(Value::Null) => (None, None),
            Some(schema_val) => {
                let gbnf = crate::json_schema::json_schema_to_gbnf(schema_val)
                    .map_err(|e| e.to_string())?;
                (Some(schema_val.clone()), Some(gbnf))
            }
        };

        Ok(Self {
            prompt,
            prompt_segments: Vec::new(),
            max_tokens,
            temperature,
            top_p,
            top_k,
            presence_penalty,
            seed,
            stop,
            multimodal,
            n_ctx,
            schema,
            grammar,
        })
    }
}

#[cfg(any(feature = "llama", test))]
/// Classify an error from `LlamaEngine::load_from_gguf_file_with_plan`:
/// - `EngineError::ModelLoad(_)` may reflect a corrupt or unreadable cached `.gguf`, so we
///   delete `cached_path` and return `None` to fall back seamlessly to TensorFS checkpoint loading.
/// - Post-load failures such as `EngineError::ContextInit(_)` (e.g. KV cache / context OOM) or
///   `EngineError::Vision(_)` (`mmproj` attachment) mean the 25–30 GB cached `.gguf` on disk is
///   healthy and MUST NOT be deleted; return `Some(refusal)` directly.
fn handle_cached_gguf_load_error(
    cached_path: &Path,
    model_label: &str,
    comp_label: &str,
    err: EngineError,
) -> Option<Value> {
    match err {
        EngineError::ModelLoad(detail) => {
            tracing::warn!(
                path = %cached_path.display(),
                model = %model_label,
                error = %detail,
                "cached GGUF failed to load; deleting corrupt entry and falling back to TensorFS checkpoint load"
            );
            let _ = fs::remove_file(cached_path);
            None
        }
        EngineError::Vision(vis_err) => Some(refusal(
            "load",
            "model_load_failed",
            format!(
                "failed to attach vision projector (mmproj) for model {model_label} (component {comp_label:?}): {vis_err}"
            ),
        )),
        other => Some(refusal(
            "load",
            "model_load_failed",
            format!(
                "failed to initialize LLM context from cached GGUF for model {model_label} (component {comp_label:?}): {other}"
            ),
        )),
    }
}

/// Reads a `minimaxai/minimax-h3-image-pe` checkpoint's verbatim `prompt/{t2i,edit}/*.txt` assets.
fn read_checkpoint_h3_image_pe_assets(checkpoint: &Checkpoint) -> Option<H3ImagePeAssets> {
    let req = [H3_IMAGE_PE_T2I_SYSTEM_ASSET, H3_IMAGE_PE_T2I_TASK_ASSET, H3_IMAGE_PE_EDIT_TASK_ASSET];
    let comp_name = ["model", "prompt_upsampler", "text_encoder"]
        .into_iter()
        .find(|n| checkpoint.component(n).is_ok_and(|c| req.iter().all(|a| c.assets.contains_key(*a))))
        .or_else(|| checkpoint.components().iter().find(|c| req.iter().all(|a| c.assets.contains_key(*a))).map(|c| c.name.as_str()))?;
    let read = |asset: &str| {
        checkpoint.asset(comp_name, asset).ok().and_then(|b| String::from_utf8(b).ok()).filter(|s| !s.trim().is_empty())
    };
    Some(H3ImagePeAssets {
        t2i_system: read(H3_IMAGE_PE_T2I_SYSTEM_ASSET)?.trim().to_owned(),
        t2i_task: read(H3_IMAGE_PE_T2I_TASK_ASSET)?,
        edit_task: read(H3_IMAGE_PE_EDIT_TASK_ASSET)?,
    })
}

/// Reads a checkpoint's embedded `system_prompt.txt` asset verbatim (trimmed), if present.
///
/// Used by official prompt enhancers such as `Qwen-Image-2.1-PE-T2I` and `Qwen-Image-2.1-PE-I2I`
/// when the caller omits `system` so the model runs under its authors' own instructions.
fn read_checkpoint_default_system_prompt(checkpoint: &Checkpoint) -> Option<String> {
    const ASSET_NAME: &str = "system_prompt.txt";
    let preferred_names = ["model", "prompt_upsampler", "text_encoder"];
    let comp_name = preferred_names
        .into_iter()
        .find(|name| {
            checkpoint
                .component(name)
                .is_ok_and(|c| c.assets.contains_key(ASSET_NAME))
        })
        .or_else(|| {
            checkpoint
                .components()
                .iter()
                .find(|c| c.assets.contains_key(ASSET_NAME))
                .map(|c| c.name.as_str())
        })?;
    match checkpoint.asset(comp_name, ASSET_NAME) {
        Ok(bytes) => match String::from_utf8(bytes) {
            Ok(text) => {
                let trimmed = text.trim();
                (!trimmed.is_empty()).then(|| trimmed.to_owned())
            }
            Err(err) => {
                tracing::warn!(
                    component = %comp_name,
                    error = %err,
                    "checkpoint system_prompt.txt asset is not valid UTF-8; ignoring"
                );
                None
            }
        },
        Err(err) => {
            tracing::warn!(
                component = %comp_name,
                error = %err,
                "failed to read checkpoint system_prompt.txt asset; ignoring"
            );
            None
        }
    }
}

fn compute_llm_weights_fingerprint(checkpoint: &Checkpoint, component: Option<&str>) -> String {
    let target = component
        .map(str::trim)
        .filter(|c| !c.is_empty())
        .or_else(|| {
            checkpoint
                .components()
                .iter()
                .find(|c| !c.tensors.is_empty())
                .map(|c| c.name.as_str())
        })
        .or_else(|| checkpoint.components().first().map(|c| c.name.as_str()));

    if let Some(comp_name) = target
        && let Ok(comp) = checkpoint.component(comp_name)
        && !comp.tensors.is_empty()
        && let Ok(fp) = component_weights_fingerprint(checkpoint, comp_name)
    {
        return fp;
    }
    checkpoint.id().sha256.clone()
}

/// Default fraction (`85%`) of a dedicated TE GPU's total physical VRAM budgeted for multi-TE LRU
/// residency (leaving `15%` headroom for KV cache, compute scratch, and driver overhead).
pub const MULTI_TE_VRAM_BUDGET_NUM: u64 = 85;
pub const MULTI_TE_VRAM_BUDGET_DEN: u64 = 100;

/// Compute the default multi-TE VRAM LRU budget (`85%` of `total_vram_bytes`).
pub const fn compute_multi_te_vram_budget(total_vram_bytes: u64) -> u64 {
    ((total_vram_bytes as u128) * (MULTI_TE_VRAM_BUDGET_NUM as u128)
        / (MULTI_TE_VRAM_BUDGET_DEN as u128)) as u64
}

/// Estimate total GPU VRAM needed to load `plan` at context window `n_ctx`:
/// GPU-resident weights (`total_weight_bytes - ple_cpu_resident_bytes`) + F16 KV cache + compute
/// scratch reserve (`DEFAULT_COMPUTE_SCRATCH_RESERVE_BYTES`).
pub fn estimate_incoming_gpu_vram_bytes(plan: &GgufMetadataPlan, n_ctx: u32) -> u64 {
    let gpu_weights = plan
        .total_weight_bytes()
        .saturating_sub(crate::engine::ple_cpu_resident_bytes(plan));
    gpu_weights
        .saturating_add(crate::engine::estimate_kv_cache_bytes(plan, n_ctx))
        .saturating_add(crate::engine::DEFAULT_COMPUTE_SCRATCH_RESERVE_BYTES)
}

/// Compute the GPU VRAM footprint (bytes) to record on a newly loaded `ResidentWeightSlot`.
///
/// - When positive live GPU allocator telemetry (`alloc_delta > 0`) is available (CUDA/`varena`
///   allocator bridge), trust the measured GPU allocation delta directly (taking at most the
///   measured `llama_get_memory_breakdown` GPU-only total when positive), never inflating it with
///   full-model `weight_bytes` (which includes CPU-offloaded layers on partial-offload models).
/// - When `alloc_delta == 0`:
///   - If `llama_get_memory_breakdown` is available (`Some(breakdown)`), use its GPU-only
///     `device_total_bytes()` (`0` for 100% CPU-offloaded loads; exact GPU bytes on
///     Metal/non-`varena` split loads).
///   - If `cpu_only` (`n_gpu_layers == 0`), return `0`.
///   - Otherwise (non-`varena` build without breakdown telemetry), fall back to
///     `fallback_vram_bytes` (`incoming_vram_bytes`).
#[cfg_attr(not(any(feature = "llama", test)), allow(dead_code))]
fn compute_loaded_slot_vram_bytes(
    alloc_delta: u64,
    breakdown: Option<&MemoryBreakdown>,
    cpu_only: bool,
    fallback_vram_bytes: u64,
) -> u64 {
    if alloc_delta > 0 {
        return match breakdown {
            Some(b) if b.device_total_bytes() > 0 => alloc_delta.max(b.device_total_bytes()),
            _ => alloc_delta,
        };
    }
    if let Some(b) = breakdown {
        return b.device_total_bytes();
    }
    if cpu_only {
        return 0;
    }
    fallback_vram_bytes
}

/// Lazy vision projector (`mmproj`) origin for a loaded construction.
///
/// Synthesis & disk materialization under `<root>/mmproj-cache/` are strictly deferred until
/// the first multimodal `Invoke` carrying visual inputs (`raw_visual_count() > 0`), so text-only
/// T2I/T2V loads (`minimax-h3`, `qwen-image-2`, `ltx-2.5`, `P-H3`) pay `0 ms` and touch zero
/// vision-encoder tensors or disk cache files.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MmprojSource {
    /// Model has no vision projector (text-only checkpoint).
    None,
    /// Explicit CLI `--mmproj <PATH>` configured on `EngineConfig`.
    Explicit(PathBuf),
    /// Checkpoint carries a TensorFS vision encoder; synthesize `<root>/mmproj-cache/*.gguf`
    /// lazily on first multimodal `Invoke`.
    DeferredSynthesized,
    /// Checkpoint bundles a prebuilt `mmproj*.gguf` asset/component; materialize lazily on first
    /// multimodal `Invoke`.
    DeferredBundled,
}

/// Shared engine for compatible tensor bytes, model settings, vocabulary and overlays.
struct ResidentWeightSlot {
    weight_bytes: u64,
    /// Accounted GPU VRAM footprint of this resident weight slot (measured GPU allocator delta /
    /// breakdown when available, falling back to estimated GPU VRAM only when telemetry is
    /// unavailable). Excludes CPU-offloaded weight bytes on partial-offload models.
    vram_bytes: u64,
    /// Monotonic LRU access sequence (higher = more recently used).
    last_used_seq: u64,
    /// Timestamp of most recent load/reuse/invoke.
    last_used_at: Instant,
    mmproj_source: MmprojSource,
    mmproj_path: Option<PathBuf>,
    mmproj_attached: Arc<AtomicBool>,
    #[cfg(feature = "llama")]
    engine: Arc<Mutex<LlamaEngine>>,
}

impl ResidentWeightSlot {
    fn supports_mmproj(&self) -> bool {
        self.mmproj_source != MmprojSource::None || self.mmproj_path.is_some()
    }
}

/// Bounded LRU cache of GGUF-ready model payloads held in page-locked (`cuMemHostAlloc`) host
/// RAM across `Map(Level::Ram)` GPU VRAM unloads.
///
/// Keyed by `weights_fingerprint`, sized dynamically at `35%` of `host::budget().total` with no
/// arbitrary fixed GiB ceiling (overridable via `COZY_LLM_PINNED_HOST_BUDGET_MIB`), and strictly
/// gated by [`host_ram_budget_and_admission`]'s live host-RAM reserve before every allocation.
pub struct PinnedGgufHostCache {
    budget_bytes: usize,
    used_bytes: usize,
    entries: HashMap<String, Arc<PinnedModelWeights>>,
    /// Front = least recently used, back = most recently used.
    lru: VecDeque<String>,
    #[cfg(test)]
    admission_override: Option<i64>,
}

impl PinnedGgufHostCache {
    /// Construct using live host RAM and `COZY_LLM_PINNED_HOST_BUDGET_MIB`.
    pub fn new_default() -> Self {
        Self::with_budget(default_llm_pinned_host_budget_bytes())
    }

    /// Construct with an explicit byte budget (`0` cleanly disables pinned host caching).
    pub fn with_budget(budget_bytes: usize) -> Self {
        Self {
            budget_bytes,
            used_bytes: 0,
            entries: HashMap::new(),
            lru: VecDeque::new(),
            #[cfg(test)]
            admission_override: None,
        }
    }

    /// Override live host-RAM admission in unit tests so tests are deterministic even inside
    /// memory-capped cgroups (e.g. `agent-run --mem 10G`).
    #[cfg(test)]
    pub fn set_admission_override(&mut self, admission_bytes: Option<i64>) {
        self.admission_override = admission_bytes;
    }

    fn current_host_admission(&self) -> i64 {
        #[cfg(test)]
        if let Some(ov) = self.admission_override {
            return ov;
        }
        host_ram_budget_and_admission().1
    }

    #[inline]
    pub fn budget_bytes(&self) -> usize {
        self.budget_bytes
    }

    #[inline]
    pub fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn contains(&self, weights_fp: &str) -> bool {
        self.entries.contains_key(weights_fp)
    }

    /// Snapshot of cached `weights_fingerprint` keys in LRU order (oldest first).
    pub fn lru_keys(&self) -> Vec<String> {
        self.lru.iter().cloned().collect()
    }

    /// Look up `weights_fp`, touching its LRU recency on hit.
    pub fn get(&mut self, weights_fp: &str) -> Option<Arc<PinnedModelWeights>> {
        let entry = self.entries.get(weights_fp).cloned()?;
        if let Some(pos) = self.lru.iter().position(|k| k == weights_fp) {
            self.lru.remove(pos);
        }
        self.lru.push_back(weights_fp.to_owned());
        Some(entry)
    }

    /// Remove `weights_fp` from the cache, returning its Arc if present and crediting `used_bytes`.
    pub fn remove(&mut self, weights_fp: &str) -> Option<Arc<PinnedModelWeights>> {
        let removed = self.entries.remove(weights_fp)?;
        self.used_bytes = self.used_bytes.saturating_sub(removed.byte_len());
        if let Some(pos) = self.lru.iter().position(|k| k == weights_fp) {
            self.lru.remove(pos);
        }
        Some(removed)
    }

    /// Drop every cached pinned weight buffer immediately.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.lru.clear();
        self.used_bytes = 0;
    }

    /// Evict the single least-recently-used entry, returning `(weights_fp, freed_bytes)`.
    pub fn evict_lru_one(&mut self) -> Option<(String, usize)> {
        while let Some(victim_fp) = self.lru.pop_front() {
            if let Some(removed) = self.entries.remove(&victim_fp) {
                let bytes = removed.byte_len();
                self.used_bytes = self.used_bytes.saturating_sub(bytes);
                drop(removed);
                return Some((victim_fp, bytes));
            }
        }
        None
    }

    fn evict_to_fit_budget(&mut self, needed_bytes: usize) {
        while self.used_bytes.saturating_add(needed_bytes) > self.budget_bytes {
            let Some((victim_fp, freed)) = self.evict_lru_one() else {
                break;
            };
            tracing::info!(
                weights_fingerprint = %victim_fp,
                freed_mib = freed / (1024 * 1024),
                budget_mib = self.budget_bytes / (1024 * 1024),
                "evicted LRU pinned host-RAM LLM weight cache entry to stay within budget"
            );
        }
    }

    /// Pure deterministic trim helper: if `admission_bytes` is below the admission floor (`0`,
    /// because [`host_ram_budget_and_admission`] already excludes the OS/cgroup reserve), evicts
    /// LRU entries until freed bytes cover the shortfall (or cache is empty).
    pub fn trim_to_admission_floor(&mut self, admission_bytes: i64) -> usize {
        if admission_bytes == i64::MAX || admission_bytes >= 0 {
            return 0;
        }
        let shortfall = usize::try_from(0i64.saturating_sub(admission_bytes)).unwrap_or(usize::MAX);
        let mut freed = 0usize;
        while freed < shortfall {
            let Some((victim_fp, bytes)) = self.evict_lru_one() else {
                break;
            };
            freed = freed.saturating_add(bytes);
            tracing::info!(
                weights_fingerprint = %victim_fp,
                freed_mib = bytes / (1024 * 1024),
                "trimmed LRU pinned host-RAM LLM weight cache entry under host-RAM admission deficit"
            );
        }
        freed
    }

    /// Re-check live host-RAM admission and evict LRU entries while headroom is below zero
    /// (on top of `host_ram_budget_and_admission`'s OS/cgroup safety reserve). Returns total
    /// pinned bytes freed.
    pub fn trim_to_host_safety_floor(&mut self) -> usize {
        let mut freed = 0usize;
        loop {
            let avail = self.current_host_admission();
            if avail == i64::MAX || avail >= 0 {
                break;
            }
            let Some((victim_fp, bytes)) = self.evict_lru_one() else {
                break;
            };
            freed = freed.saturating_add(bytes);
            tracing::info!(
                weights_fingerprint = %victim_fp,
                freed_mib = bytes / (1024 * 1024),
                avail_mib = avail.max(0) / (1024 * 1024),
                "trimmed LRU pinned host-RAM LLM weight cache entry under host-RAM pressure"
            );
        }
        freed
    }

    fn make_room_for_entry(&mut self, needed_bytes: usize) -> bool {
        if needed_bytes == 0 || needed_bytes > self.budget_bytes {
            return false;
        }
        self.evict_to_fit_budget(needed_bytes);
        while !host_admission_allows_pin(self.current_host_admission(), needed_bytes) {
            if self.evict_lru_one().is_none() {
                return false;
            }
        }
        true
    }

    /// Evict older LRU entries as needed, verify budget + live host-RAM admission, and allocate a
    /// fallible UNINITIALIZED [`PinnedHostBuf`] (never spending seconds zero-filling GiB of pinned
    /// memory that will immediately be overwritten by disk reads).
    pub fn try_alloc_for_entry(&mut self, needed_bytes: usize, device: i32) -> Option<PinnedHostBuf> {
        if !self.make_room_for_entry(needed_bytes) {
            return None;
        }
        #[cfg(test)]
        if let Some(ov) = self.admission_override {
            let _ = device;
            return PinnedHostBuf::try_alloc_for_test(needed_bytes, ov);
        }
        PinnedHostBuf::try_alloc_uninit_for_device(needed_bytes, device)
    }

    /// Policy gate controlling whether a cold TensorFS or cold disk-cached GGUF load should
    /// synchronously `cuMemHostAlloc` a full-model pinned host slab upfront before reading byte 0.
    ///
    /// Always returns `false`: upfront multi-GiB `cuMemHostAlloc` + VFIO IOMMU DMA page-pinning
    /// burned 8–15 s on cold pods (e.g. `qwen3-vl-32b` 34 GiB, `ltx-2.5` 12B, `P-H3` 4B) before
    /// disk I/O even began. Cold loads stream directly into GPU VRAM / pageable CPU buffers via
    /// parallel chunk reads + bounded lookahead prefetching.
    pub const fn should_eagerly_pin_on_cold_load(&self, _plan_bytes: u64) -> bool {
        false
    }

    /// Cold-load entry point for preparing a [`PinnedModelWeightsBuilder`]; respects
    /// [`Self::should_eagerly_pin_on_cold_load`] so cold TensorFS loads never pay synchronous
    /// upfront multi-GiB `cuMemHostAlloc` stalls.
    pub fn try_prepare_cold_load_builder(
        &mut self,
        plan: &GgufMetadataPlan,
        device: i32,
    ) -> Option<PinnedModelWeightsBuilder> {
        if !self.should_eagerly_pin_on_cold_load(plan.total_weight_bytes()) {
            return None;
        }
        self.try_prepare_builder(plan, device)
    }

    /// Evict older LRU entries as needed, verify budget + live host-RAM safety floor, and read a
    /// disk-cached `.gguf` data section directly into a newly allocated [`PinnedHostBuf`] without
    /// a redundant multi-GiB zero-initialization pass.
    pub fn try_load_cached_gguf_file(
        &mut self,
        path: &Path,
        plan: &GgufMetadataPlan,
        layout: &crate::loader::GgufFileLayout,
        device: i32,
    ) -> io::Result<Option<PinnedModelWeights>> {
        if crate::engine::ple_cpu_resident_bytes(plan) > 0 {
            return Ok(None);
        }
        let Ok(data_len) = usize::try_from(layout.total_data_bytes) else {
            return Ok(None);
        };
        if !self.make_room_for_entry(data_len) {
            return Ok(None);
        }
        PinnedModelWeights::load_cached_gguf_file_direct(path, plan, layout, device)
    }

    /// Prepare an in-flight [`PinnedModelWeightsBuilder`] for `plan` if budget, live host
    /// admission, and `cuMemHostAlloc` all allow.
    ///
    /// CPU-resident PLE / Engram tables (`per_layer_token_embd.*`, `engram_embd.*`) are NEVER
    /// page-locked inside [`PinnedModelWeightsBuilder`]; when live host RAM headroom permits
    /// (`host_admission_allows_pageable_ple`), a bounded pageable `Vec<u8>` budget is attached so
    /// warm `Map(Level::Ram)` reloads copy PLE tables from RAM instead of re-reading ~14 GiB from
    /// TensorFS.
    pub fn try_prepare_builder(
        &mut self,
        plan: &GgufMetadataPlan,
        device: i32,
    ) -> Option<PinnedModelWeightsBuilder> {
        let needed = PinnedModelWeightsBuilder::packed_byte_len(plan)?;
        let pre_alloc_admission = self.current_host_admission();
        let buf = self.try_alloc_for_entry(needed, device)?;
        let mut builder = PinnedModelWeightsBuilder::new(plan, buf)?;
        let ple_bytes = crate::engine::ple_cpu_resident_bytes(plan);
        if ple_bytes > 0
            && host_admission_allows_pageable_ple(pre_alloc_admission, needed, ple_bytes)
            && let Ok(ple_usize) = usize::try_from(ple_bytes)
        {
            builder = builder.with_pageable_budget(ple_usize);
        }
        Some(builder)
    }

    /// Insert a populated [`PinnedModelWeights`] under `weights_fp`, evicting LRU entries first
    /// if needed to respect `budget_bytes`. Returns `false` if `weights` exceeds `budget_bytes`.
    pub fn insert(&mut self, weights_fp: String, weights: Arc<PinnedModelWeights>) -> bool {
        let bytes = weights.byte_len();
        if bytes == 0 || bytes > self.budget_bytes {
            return false;
        }
        let _ = self.remove(&weights_fp);
        self.evict_to_fit_budget(bytes);
        self.used_bytes = self.used_bytes.saturating_add(bytes);
        self.entries.insert(weights_fp.clone(), weights);
        self.lru.push_back(weights_fp);
        true
    }
}

/// Loaded construction held in memory across requests until `Release` or process exit.
pub struct LoadedConstruction {
    pub snapshot: String,
    pub lora_snapshots: Vec<String>,
    pub weights_fingerprint: String,
    pub application: String,
    pub store_root: PathBuf,
    pub checkpoint: Checkpoint,
    /// Optional component name inside `checkpoint` (retained for lazy on-demand `mmproj` synthesis).
    pub component: Option<String>,
    /// Optional PEFT LoRA overlay (retained for lazy on-demand `mmproj` LoRA baking).
    pub lora_overlay: Option<Arc<LoraOverlay>>,
    pub plan: GgufMetadataPlan,
    pub weight_bytes: u64,
    /// Lazy vision projector origin (`DeferredSynthesized` / `DeferredBundled` materialize only
    /// when a multimodal invoke actually carries visual inputs).
    pub mmproj_source: MmprojSource,
    /// Trusted `mmproj` GGUF path (explicit CLI `--mmproj` or lazily synthesized/materialized
    /// under `<root>/mmproj-cache/` on the first multimodal invoke carrying visual inputs).
    pub mmproj_path: Option<PathBuf>,
    /// Tracks whether `mmproj_path` has been lazily attached (`mtmd_context` initialized) on
    /// demand for a multimodal invoke carrying visual inputs (`false` on text-only T2I loads).
    pub mmproj_attached: Arc<AtomicBool>,
    #[cfg(feature = "llama")]
    pub engine: Arc<Mutex<LlamaEngine>>,
}

#[cfg(test)]
type TestInvokeHook = Box<
    dyn FnMut(
            &GenerationRequest,
            &AtomicBool,
            &mut dyn FnMut(&str) -> io::Result<()>,
        ) -> io::Result<GenerationOutput>
        + Send,
>;

#[cfg(test)]
type TestHiddenStateHook = Box<
    dyn FnMut(&HiddenStateRequest, &AtomicBool) -> Result<HiddenStateOutput, crate::engine::EngineError>
        + Send,
>;

/// Stateful executor handling `executor_api::Command` messages from Engine.
pub struct ExecutorServer {
    root: PathBuf,
    allocator: Arc<AllocatorBridge>,
    engine_config: EngineConfig,
    gguf_cache_config: GgufCacheConfig,
    #[cfg(all(feature = "cuda", feature = "llama"))]
    use_live_varena: bool,
    #[cfg(feature = "cuda")]
    varena: Option<Arc<VarenaBackend>>,
    #[cfg(all(feature = "cuda", feature = "llama"))]
    installed_cuda_device: Option<i32>,
    devices: String,
    application: String,
    shared: bool,
    constructions: HashMap<String, LoadedConstruction>,
    /// LRU order of loaded construction keys (front = least recently used, back = most recently used).
    lru_order: VecDeque<String>,
    /// Resident engines keyed by weights, model settings, vocabulary, LoRA and projector identity.
    resident_weights: HashMap<String, ResidentWeightSlot>,
    /// LRU order of resident weight fingerprints (front = least recently used, back = most recently used).
    weight_lru_order: VecDeque<String>,
    /// Bounded LRU cache of GGUF-ready model weights held in page-locked host RAM across
    /// `Map(Level::Ram)` GPU VRAM unloads for fast pinned PCIe warm reloads.
    pinned_host_cache: PinnedGgufHostCache,
    /// Last known `weights_fingerprint` for each construction name (retained across `Map(Level::Ram)`
    /// so a subsequent `Command::Release` drops the construction's pinned host cache entry cleanly).
    construction_fingerprints: HashMap<String, String>,
    /// Optional cap on simultaneously resident unique GPU weight sets in VRAM (`Some(1)` in shared
    /// multi-client daemon mode when VRAM-budgeted LRU is unset, so switching distinct text
    /// encoders cleanly evicts the previous LLM before loading the next, while checkpoints sharing
    /// identical weights reuse the resident slot).
    max_loaded_constructions: Option<usize>,
    /// Optional cumulative VRAM budget (in bytes) for multi-TE/PE LRU residency (`--max-vram-bytes`).
    /// When set (`> 0`), `on_load` evicts only the oldest LRU weight set(s) needed until
    /// `sum(resident) + incoming_bytes <= max_vram_bytes` (always keeping at least the incoming
    /// model if it alone exceeds budget, and still enforcing `max_loaded_constructions` when set).
    max_vram_bytes: Option<u64>,
    /// Baseline allocator budget configured at server startup (e.g. CLI `--budget-mb`), preserved
    /// across shared multi-client sessions so disconnecting or uncapped clients never clobber it.
    base_budget: Option<u64>,
    /// Active shared-daemon per-session declared memory caps (`session_id -> Option<bytes>`).
    /// Effective daemon budget is the strictest (minimum) cap across `base_budget` and all live
    /// sessions so one client's `Start` never clobbers another active client's cap (LE-7).
    session_budgets: HashMap<u64, Option<u64>>,
    /// Monotonic sequence counter for `ResidentWeightSlot::last_used_seq`.
    lru_seq: u64,
    prepared: HashMap<String, (String, PreparedRequest)>,
    canceled: Arc<Mutex<HashMap<String, Arc<AtomicBool>>>>,
    active_fetcher: Arc<SwappableObjectFetcher>,
    #[cfg(test)]
    test_vram_footprint_overrides: HashMap<String, u64>,
    #[cfg(test)]
    test_invoke_hook: Option<TestInvokeHook>,
    #[cfg(test)]
    test_hidden_state_hook: Option<TestHiddenStateHook>,
}

impl ExecutorServer {
    pub fn new(root: PathBuf, allocator: Arc<AllocatorBridge>) -> Self {
        Self::new_with_config(root, allocator, EngineConfig::default())
    }

    pub fn new_with_config(
        root: PathBuf,
        allocator: Arc<AllocatorBridge>,
        engine_config: EngineConfig,
    ) -> Self {
        let base_budget = allocator.snapshot().budget_bytes;
        Self {
            root,
            allocator,
            engine_config,
            gguf_cache_config: GgufCacheConfig::default(),
            #[cfg(all(feature = "cuda", feature = "llama"))]
            use_live_varena: false,
            #[cfg(feature = "cuda")]
            varena: None,
            #[cfg(all(feature = "cuda", feature = "llama"))]
            installed_cuda_device: None,
            devices: String::new(),
            application: String::new(),
            shared: false,
            constructions: HashMap::new(),
            lru_order: VecDeque::new(),
            resident_weights: HashMap::new(),
            weight_lru_order: VecDeque::new(),
            pinned_host_cache: PinnedGgufHostCache::new_default(),
            construction_fingerprints: HashMap::new(),
            max_loaded_constructions: None,
            max_vram_bytes: None,
            base_budget,
            session_budgets: HashMap::new(),
            lru_seq: 0,
            prepared: HashMap::new(),
            canceled: Arc::new(Mutex::new(HashMap::new())),
            active_fetcher: Arc::new(SwappableObjectFetcher::new()),
            #[cfg(test)]
            test_vram_footprint_overrides: HashMap::new(),
            #[cfg(test)]
            test_invoke_hook: None,
            #[cfg(test)]
            test_hidden_state_hook: None,
        }
    }

    /// Override the on-disk transcoded `.gguf` cache policy (defaults to [`GgufCacheConfig::default`]).
    pub fn with_gguf_cache_config(mut self, config: GgufCacheConfig) -> Self {
        self.gguf_cache_config = config;
        self
    }

    /// Override the pinned host-RAM weight cache budget (e.g. `0` to disable, or small cap in tests).
    pub fn with_pinned_host_cache_budget(mut self, budget_bytes: usize) -> Self {
        self.pinned_host_cache = PinnedGgufHostCache::with_budget(budget_bytes);
        self
    }

    /// Inspect the server's pinned host-RAM weight cache.
    pub fn pinned_host_cache(&self) -> &PinnedGgufHostCache {
        &self.pinned_host_cache
    }

    /// Mutable access to the server's pinned host-RAM weight cache (useful in unit tests).
    #[cfg(test)]
    pub fn pinned_host_cache_mut(&mut self) -> &mut PinnedGgufHostCache {
        &mut self.pinned_host_cache
    }

    pub fn with_default_allocator(root: PathBuf) -> Self {
        let bridge = AllocatorBridge::new(Arc::new(AccountingBackend::new()), None);
        Self::new(root, bridge)
    }

    /// Create an executor configured for live `varena` + `ggml-cuda` execution when built with
    /// `--features cuda,llama` (falling back to the default allocator on CPU-only builds).
    pub fn with_live_runtime(root: PathBuf, engine_config: EngineConfig) -> Self {
        let bridge = AllocatorBridge::new(Arc::new(AccountingBackend::new()), None);
        #[cfg_attr(not(all(feature = "cuda", feature = "llama")), allow(unused_mut))]
        let mut srv = Self::new_with_config(root, bridge, engine_config);
        #[cfg(all(feature = "cuda", feature = "llama"))]
        {
            srv.use_live_varena = true;
        }
        srv
    }

    pub fn allocator(&self) -> &Arc<AllocatorBridge> {
        &self.allocator
    }

    /// Configure the process-wide base VRAM budget (from CLI `--budget-mb`) so multi-client
    /// `Start` sessions inherit it as their ceiling and never wipe it with an uncapped `Start`.
    pub fn set_base_budget(&mut self, budget_bytes: Option<u64>) {
        let norm = budget_bytes.filter(|&b| b > 0);
        self.base_budget = norm;
        let effective = self.effective_budget_with_session(None);
        self.allocator.set_budget(effective);
        if self.engine_config.main_gpu >= 0 {
            self.allocator
                .set_vram_cap(self.engine_config.main_gpu, effective);
        }
    }

    /// Cap the number of simultaneously loaded constructions in this server. When a new `Load`
    /// arrives at capacity, the least-recently-used construction is unloaded in-process first
    /// (preserving the warm CUDA context while preventing duplicate multi-GiB LLM residency).
    pub fn set_max_loaded_constructions(&mut self, max: Option<usize>) {
        self.max_loaded_constructions = max.filter(|&n| n > 0);
    }

    /// Configured `--max-loaded` cap (`None` = unlimited by count).
    pub fn max_loaded_constructions(&self) -> Option<usize> {
        self.max_loaded_constructions
    }

    /// Set the cumulative VRAM budget (in bytes) for multi-TE/PE LRU residency (`None` or `Some(0)`
    /// disables VRAM-budgeted eviction).
    pub fn set_max_vram_bytes(&mut self, max_bytes: Option<u64>) {
        self.max_vram_bytes = max_bytes.filter(|&b| b > 0);
    }

    /// Configured `--max-vram-bytes` budget (`None` = disabled).
    pub fn max_vram_bytes(&self) -> Option<u64> {
        self.max_vram_bytes
    }

    /// Effective VRAM-budgeted multi-TE LRU cap, clamped to any tighter hard allocator budget
    /// supplied via `Start.gpu_memory_limit` / `Start.display_limit` / `--budget-mb`.
    pub fn effective_max_vram_bytes(&self) -> Option<u64> {
        let configured = self.max_vram_bytes.filter(|&b| b > 0)?;
        match self.allocator.snapshot().budget_bytes.filter(|&b| b > 0) {
            Some(hard_budget) => Some(configured.min(hard_budget)),
            None => Some(configured),
        }
    }

    /// Cumulative accounted VRAM bytes across all currently resident unique GPU weight sets.
    pub fn resident_vram_bytes(&self) -> u64 {
        self.resident_weights
            .values()
            .map(|slot| slot.vram_bytes)
            .fold(0u64, u64::saturating_add)
    }

    /// Override the accounted VRAM footprint (bytes) of `construction` in unit tests so
    /// realistic multi-GiB multi-TE LRU budgets (24 GiB / 80 GiB) can be verified without
    /// writing multi-GiB checkpoint files on disk.
    #[cfg(test)]
    pub fn set_test_vram_footprint_override(
        &mut self,
        construction: impl Into<String>,
        vram_bytes: u64,
    ) {
        self.test_vram_footprint_overrides
            .insert(construction.into(), vram_bytes);
    }

    /// Number of constructions currently loaded in this server.
    pub fn loaded_construction_count(&self) -> usize {
        self.constructions.len()
    }

    /// Number of distinct resident GPU weight sets currently loaded (keyed by
    /// `component_weights_fingerprint`).
    pub fn resident_weight_count(&self) -> usize {
        self.resident_weights.len()
    }

    /// Snapshot of currently loaded construction keys in LRU order (oldest first).
    pub fn loaded_constructions_lru(&self) -> Vec<String> {
        self.lru_order.iter().cloned().collect()
    }

    fn touch_weight_lru(&mut self, weights_fp: &str) {
        if let Some(pos) = self.weight_lru_order.iter().position(|k| k == weights_fp) {
            self.weight_lru_order.remove(pos);
        }
        self.weight_lru_order.push_back(weights_fp.to_owned());
        self.lru_seq = self.lru_seq.wrapping_add(1);
        if let Some(slot) = self.resident_weights.get_mut(weights_fp) {
            slot.last_used_seq = self.lru_seq;
            slot.last_used_at = Instant::now();
        }
    }

    fn touch_lru(&mut self, id: &str) {
        if let Some(pos) = self.lru_order.iter().position(|k| k == id) {
            self.lru_order.remove(pos);
        }
        self.lru_order.push_back(id.to_owned());
        if let Some(fp) = self
            .constructions
            .get(id)
            .map(|c| c.weights_fingerprint.clone())
        {
            self.touch_weight_lru(&fp);
        }
    }

    fn prune_unreferenced_weight(&mut self, weights_fp: &str) {
        let still_used = self
            .constructions
            .values()
            .any(|c| c.weights_fingerprint == weights_fp);
        if !still_used {
            self.resident_weights.remove(weights_fp);
            if let Some(pos) = self.weight_lru_order.iter().position(|k| k == weights_fp) {
                self.weight_lru_order.remove(pos);
            }
        }
    }

    fn unload_construction(&mut self, id: &str) -> bool {
        let removed = self.constructions.remove(id);
        if let Some(pos) = self.lru_order.iter().position(|k| k == id) {
            self.lru_order.remove(pos);
        }
        if let Some(loaded) = removed {
            let fp = loaded.weights_fingerprint.clone();
            drop(loaded);
            self.prune_unreferenced_weight(&fp);
            self.reclaim_varena_idle();
            true
        } else {
            false
        }
    }

    fn reclaim_varena_idle(&self) {
        #[cfg(all(feature = "cuda", feature = "llama"))]
        if let Some(device) = self.installed_cuda_device {
            let freed = self.allocator.reclaim_idle(device);
            if freed > 0 {
                tracing::info!(
                    device,
                    freed_mib = freed / (1024 * 1024),
                    "reclaimed idle varena VRAM pages back to CUDA after LLM unload"
                );
            }
        }
    }

    fn unload_all_constructions(&mut self) -> usize {
        let count = self.constructions.len();
        self.constructions.clear();
        self.lru_order.clear();
        self.resident_weights.clear();
        self.weight_lru_order.clear();
        self.reclaim_varena_idle();
        count
    }

    fn evict_one_lru_weight(&mut self, reason: &'static str) -> Option<(String, u64)> {
        let victim_fp = self.weight_lru_order.pop_front()?;
        let victim_constructions: Vec<String> = self
            .constructions
            .iter()
            .filter(|(_, c)| c.weights_fingerprint == victim_fp)
            .map(|(k, _)| k.clone())
            .collect();
        for name in &victim_constructions {
            self.constructions.remove(name);
            if let Some(pos) = self.lru_order.iter().position(|k| k == name) {
                self.lru_order.remove(pos);
            }
        }
        if let Some(slot) = self.resident_weights.remove(&victim_fp) {
            let freed_vram_bytes = slot.vram_bytes;
            let idle_ms = slot.last_used_at.elapsed().as_millis() as u64;
            let last_used_seq = slot.last_used_seq;
            drop(slot);
            tracing::info!(
                reason,
                weights_fingerprint = %victim_fp,
                evicted_constructions = ?victim_constructions,
                freed_vram_mib = freed_vram_bytes >> 20,
                idle_ms,
                last_used_seq,
                remaining_weights = self.resident_weights.len(),
                remaining_vram_mib = self.resident_vram_bytes() >> 20,
                "evicted LRU resident LLM weight set in-process before loading replacement LLM"
            );
            Some((victim_fp, freed_vram_bytes))
        } else {
            None
        }
    }

    /// Update a resident slot's accounted `vram_bytes` by the live allocator delta observed
    /// across an engine operation (e.g., on-demand `n_ctx` resize/shrink — LE-2).
    #[cfg(feature = "llama")]
    fn sync_resident_slot_vram(&mut self, weights_fp: &str, alloc_before: u64) {
        let alloc_after = self.allocator.snapshot().live_bytes;
        if let Some(slot) = self.resident_weights.get_mut(weights_fp) {
            if alloc_after >= alloc_before {
                slot.vram_bytes = slot.vram_bytes.saturating_add(alloc_after - alloc_before);
            } else {
                slot.vram_bytes = slot.vram_bytes.saturating_sub(alloc_before - alloc_after);
            }
        }
    }

    /// Shrink any grown KV contexts on resident engines back to their default `n_ctx` before
    /// resorting to whole-model LRU eviction under VRAM pressure (LE-2).
    #[cfg(feature = "llama")]
    fn shrink_resident_contexts_on_pressure(&mut self) {
        let fps: Vec<String> = self.resident_weights.keys().cloned().collect();
        let mut shrank_any = false;
        for fp in fps {
            let Some(engine_handle) = self.resident_weights.get(&fp).map(|s| Arc::clone(&s.engine))
            else {
                continue;
            };
            let alloc_before = self.allocator.snapshot().live_bytes;
            let shrank = {
                let mut engine = engine_handle.lock().unwrap_or_else(|e| e.into_inner());
                engine.shrink_context_to_default().unwrap_or(false)
            };
            if shrank {
                shrank_any = true;
                self.sync_resident_slot_vram(&fp, alloc_before);
            }
        }
        if shrank_any {
            self.reclaim_varena_idle();
        }
    }

    /// Evict only the least-recently-used resident weight set(s) needed BEFORE loading an incoming
    /// model of estimated GPU VRAM size `incoming_bytes`:
    /// 0. Shrinks any grown KV contexts back to default before evicting whole models (LE-2).
    /// 1. Enforces explicit `--max-loaded <N>` count cap when set (`> 0`).
    /// 2. Enforces `--max-vram-bytes <BYTES>` VRAM budget when set (`> 0`), evicting oldest LRU
    ///    models until `sum(resident) + incoming_bytes <= max_vram_bytes` (preserving at least the
    ///    incoming model if it alone exceeds budget).
    /// 3. Evicts idle LRU models while live free GPU VRAM (`initial_available_vram_bytes`, when
    ///    available) is below `incoming_bytes`, preventing silent partial CPU layer offload when an
    ///    idle warm TE occupies needed VRAM.
    fn evict_lru_for_incoming(&mut self, incoming_bytes: u64) -> Vec<String> {
        #[cfg(feature = "llama")]
        self.shrink_resident_contexts_on_pressure();

        let mut evicted = Vec::new();
        if let Some(cap) = self.max_loaded_constructions {
            let target_len = cap.saturating_sub(1);
            while self.resident_weights.len() > target_len {
                let Some((fp, _)) = self.evict_one_lru_weight("max_loaded") else {
                    break;
                };
                evicted.push(fp);
            }
        }
        if let Some(budget) = self.effective_max_vram_bytes() {
            let mut resident = self.resident_vram_bytes();
            while !self.resident_weights.is_empty()
                && resident.saturating_add(incoming_bytes) > budget
            {
                let Some((fp, freed)) = self.evict_one_lru_weight("max_vram_bytes") else {
                    break;
                };
                resident = resident.saturating_sub(freed);
                evicted.push(fp);
            }
        }
        if !evicted.is_empty() {
            self.reclaim_varena_idle();
        }
        while !self.resident_weights.is_empty() {
            let Some(avail) = crate::engine::initial_available_vram_bytes(
                Some(self.allocator.as_ref()),
                self.engine_config.main_gpu,
            ) else {
                break;
            };
            if avail >= incoming_bytes {
                break;
            }
            let Some((fp, _)) = self.evict_one_lru_weight("live_free_vram") else {
                break;
            };
            evicted.push(fp);
            self.reclaim_varena_idle();
        }
        evicted
    }

    /// Return a shared handle to the live cancellation map so an out-of-band reader thread can
    /// interrupt an in-flight `Invoke` immediately upon receiving `Command::Cancel`.
    pub fn cancel_registry(&self) -> Arc<Mutex<HashMap<String, Arc<AtomicBool>>>> {
        Arc::clone(&self.canceled)
    }

    /// Explicitly release all loaded models/contexts (strict order: context -> model), verify
    /// `active_allocations == 0`, and uninstall the `varena` allocator from `ggml-cuda`.
    pub fn shutdown(&mut self) -> Result<(), AllocError> {
        // 1. Free every loaded `LlamaEngine` (each `Drop` frees context before model) and release
        //    all page-locked host weight caches cleanly.
        self.unload_all_constructions();
        self.pinned_host_cache.clear();
        self.construction_fingerprints.clear();

        // 2. Verify zero live allocations and uninstall from `ggml-cuda`.
        #[cfg(all(feature = "cuda", feature = "llama"))]
        if let Some(device) = self.installed_cuda_device {
            self.allocator.uninstall_from_ggml_cuda(device)?;
            self.installed_cuda_device = None;
        }
        let snap = self.allocator.snapshot();
        if snap.active_allocations > 0 {
            return Err(AllocError::ActiveAllocations {
                device: self.engine_config.main_gpu,
                active: snap.active_allocations,
            });
        }
        Ok(())
    }

    #[cfg(all(feature = "cuda", feature = "llama"))]
    fn ensure_varena_installed(&mut self, device: i32, budget: Option<u64>) -> Result<(), String> {
        if !self.use_live_varena {
            self.allocator.set_budget(budget);
            if device >= 0 {
                self.allocator.set_vram_cap(device, budget);
            }
            return Ok(());
        }
        if let Some(existing) = self.installed_cuda_device {
            if existing != device {
                return Err(format!(
                    "varena allocator already installed on device {existing}, cannot switch to device {device}"
                ));
            }
            self.allocator.set_budget(budget);
            self.allocator.set_vram_cap(device, budget);
            return Ok(());
        }
        let varena = Arc::new(
            VarenaBackend::open_device_auto(device)
                .map_err(|e| format!("open varena on device {device}: {e}"))?,
        );
        let bridge = AllocatorBridge::new(varena.clone(), budget);
        bridge.set_vram_cap(device, budget);
        // MUST install external allocator BEFORE `llama_backend_init()` / first ggml-cuda buffer.
        bridge.install_on_ggml_cuda(device);
        crate::engine::live::init_backend();
        self.allocator = bridge;
        self.varena = Some(varena);
        self.installed_cuda_device = Some(device);
        self.engine_config.main_gpu = device;
        Ok(())
    }

    /// Serve commands from a connected IPC stream until clean EOF or I/O error.
    pub fn serve<S: Read + Write>(&mut self, stream: &mut S) -> io::Result<()> {
        while let Some(raw) = read_frame(&mut *stream)? {
            let cmd = match Command::decode(&raw) {
                Ok(cmd) => cmd,
                Err(err) => {
                    write_frame(&mut *stream, &invalid_command_reply(err))?;
                    continue;
                }
            };
            if let Some(reply) = self.handle(cmd, stream)? {
                write_frame(&mut *stream, &reply)?;
            }
        }
        Ok(())
    }

    /// Serve commands using a dedicated reader thread so out-of-band `Command::Cancel` frames
    /// interrupt an active `Invoke` within one decode token instead of blocking behind generation.
    pub fn serve_split<R: Read + Send + 'static, W: Write>(
        &mut self,
        mut reader: R,
        writer: &mut W,
    ) -> io::Result<()> {
        enum ReaderMsg {
            Command(Command),
            InvalidCommand(String),
            Eof,
            IoError(io::Error),
        }

        let (tx, rx) = mpsc::channel::<ReaderMsg>();
        let cancel_reg = self.cancel_registry();
        let reader_handle = std::thread::Builder::new()
            .name("cozy-llama-ipc-reader".into())
            .spawn(move || loop {
                match read_frame(&mut reader) {
                    Ok(None) => {
                        let _ = tx.send(ReaderMsg::Eof);
                        break;
                    }
                    Ok(Some(raw)) => match Command::decode(&raw) {
                        Ok(Command::Cancel(cancel)) => {
                            mark_cancelled(&cancel_reg, &cancel.request_id);
                            if tx.send(ReaderMsg::Command(Command::Cancel(cancel))).is_err() {
                                break;
                            }
                        }
                        Ok(cmd) => {
                            if tx.send(ReaderMsg::Command(cmd)).is_err() {
                                break;
                            }
                        }
                        Err(err) => {
                            if tx.send(ReaderMsg::InvalidCommand(err)).is_err() {
                                break;
                            }
                        }
                    },
                    Err(err) => {
                        let _ = tx.send(ReaderMsg::IoError(err));
                        break;
                    }
                }
            })?;

        let mut result = Ok(());
        while let Ok(msg) = rx.recv() {
            match msg {
                ReaderMsg::Command(cmd) => match self.handle(cmd, writer) {
                    Ok(Some(reply)) => {
                        if let Err(err) = write_frame(&mut *writer, &reply) {
                            result = Err(err);
                            break;
                        }
                    }
                    Ok(None) => {}
                    Err(err) => {
                        result = Err(err);
                        break;
                    }
                },
                ReaderMsg::InvalidCommand(err) => {
                    if let Err(io_err) = write_frame(&mut *writer, &invalid_command_reply(err)) {
                        result = Err(io_err);
                        break;
                    }
                }
                ReaderMsg::Eof => break,
                ReaderMsg::IoError(err) => {
                    result = Err(err);
                    break;
                }
            }
        }
        drop(rx);
        if result.is_ok() {
            let _ = reader_handle.join();
        }
        result
    }

    /// Serve commands using an owned writer and dedicated reader thread so both out-of-band
    /// `Command::Cancel` frames and full-duplex `Request::ModelNeed` / `Answer` read-through
    /// fetches operate lock-free and deadlock-free.
    pub fn serve_split_owned<R: Read + Send + 'static, W: Write + Send + 'static>(
        &mut self,
        mut reader: R,
        writer: W,
    ) -> io::Result<()> {
        enum ReaderMsg {
            Command(Command),
            InvalidCommand(String),
            Eof,
            IoError(io::Error),
        }

        let mut shared_writer = SharedWriter::new(writer);
        let demux = Arc::new(AnswerDemux::new());
        let ipc_fetcher: Arc<dyn ObjectFetcher> =
            Arc::new(IpcObjectFetcher::new(shared_writer.frame_sink(), Arc::clone(&demux)));
        let _fetcher_guard = self.active_fetcher.scoped(ipc_fetcher);

        let (tx, rx) = mpsc::channel::<ReaderMsg>();
        let cancel_reg = self.cancel_registry();
        let owned_requests: Arc<Mutex<HashSet<String>>> = Arc::new(Mutex::new(HashSet::new()));
        let reader_owned = Arc::clone(&owned_requests);
        let reader_cancel_reg = Arc::clone(&cancel_reg);
        let reader_demux = Arc::clone(&demux);
        let reader_handle = std::thread::Builder::new()
            .name("cozy-llama-ipc-reader".into())
            .spawn(move || {
                loop {
                    match read_frame(&mut reader) {
                        Ok(None) => {
                            cancel_owned_requests(&reader_cancel_reg, &reader_owned);
                            reader_demux.close();
                            let _ = tx.send(ReaderMsg::Eof);
                            break;
                        }
                        Ok(Some(raw)) => {
                            if let Ok(val) = serde_json::from_slice::<Value>(&raw)
                                && val.get("event").and_then(Value::as_str) == Some("answer")
                                && let Ok(answer) = serde_json::from_value::<Answer>(val)
                            {
                                reader_demux.deliver(answer);
                                continue;
                            }
                            match Command::decode(&raw) {
                                Ok(Command::Cancel(cancel)) => {
                                    mark_cancelled(&reader_cancel_reg, &cancel.request_id);
                                    if tx.send(ReaderMsg::Command(Command::Cancel(cancel))).is_err()
                                    {
                                        break;
                                    }
                                }
                                Ok(cmd) => {
                                    if let Command::Invoke(ref invoke) = cmd {
                                        reader_owned
                                            .lock()
                                            .unwrap_or_else(|e| e.into_inner())
                                            .insert(invoke.request_id.clone());
                                    }
                                    if tx.send(ReaderMsg::Command(cmd)).is_err() {
                                        break;
                                    }
                                }
                                Err(err) => {
                                    if tx.send(ReaderMsg::InvalidCommand(err)).is_err() {
                                        break;
                                    }
                                }
                            }
                        }
                        Err(err) => {
                            cancel_owned_requests(&reader_cancel_reg, &reader_owned);
                            reader_demux.close();
                            let _ = tx.send(ReaderMsg::IoError(err));
                            break;
                        }
                    }
                }
                cancel_owned_requests(&reader_cancel_reg, &reader_owned);
                reader_demux.close();
            })?;

        let mut result = Ok(());
        while let Ok(msg) = rx.recv() {
            match msg {
                ReaderMsg::Command(cmd) => {
                    let invoke_id = match &cmd {
                        Command::Invoke(inv) => Some(inv.request_id.clone()),
                        _ => None,
                    };
                    let handle_res = self.handle(cmd, &mut shared_writer);
                    if let Some(req_id) = invoke_id {
                        finish_owned_request(&cancel_reg, &owned_requests, &req_id);
                    }
                    match handle_res {
                        Ok(Some(reply)) => {
                            if let Err(err) = write_frame(&mut shared_writer, &reply) {
                                result = Err(err);
                                break;
                            }
                        }
                        Ok(None) => {}
                        Err(err) => {
                            result = Err(err);
                            break;
                        }
                    }
                }
                ReaderMsg::InvalidCommand(err) => {
                    if let Err(io_err) =
                        write_frame(&mut shared_writer, &invalid_command_reply(err))
                    {
                        result = Err(io_err);
                        break;
                    }
                }
                ReaderMsg::Eof => break,
                ReaderMsg::IoError(err) => {
                    result = Err(err);
                    break;
                }
            }
        }
        demux.close();
        drop(rx);
        if result.is_ok() {
            let _ = reader_handle.join();
        }
        clear_owned_requests(&cancel_reg, &owned_requests);
        result
    }

    /// Serve commands over a connected cross-platform `platform::ipc::LocalStream` (Unix domain
    /// socket on Linux/macOS, overlapped Windows Named Pipe on Windows) with concurrent `Cancel`
    /// reading and read-through `Request::ModelNeed` support.
    pub fn serve_ipc(&mut self, stream: LocalStream) -> io::Result<()> {
        let reader = stream.try_clone()?;
        let shutdown_handle = stream.try_clone().ok();
        let res = self.serve_split_owned(reader, stream);
        if res.is_err()
            && let Some(handle) = shutdown_handle
        {
            let _ = handle.shutdown(std::net::Shutdown::Both);
        }
        res
    }

    /// Connect to an Engine / Calcifer listening IPC endpoint (Unix domain socket on Linux/macOS,
    /// Windows Named Pipe via `platform::ipc` on Windows) and serve `executor-api` commands until
    /// clean EOF.
    pub fn serve_connect(&mut self, endpoint: &Path) -> io::Result<()> {
        let stream = connect_local_stream(endpoint)?;
        self.serve_ipc(stream)
    }

    /// Accept one connection from a bound cross-platform `platform::ipc::LocalListener` and serve
    /// `executor-api` commands until clean EOF.
    pub fn serve_listen_once(&mut self, listener: &LocalListener) -> io::Result<()> {
        let own = Birth::own()
            .and_then(|birth| Exact::open(&birth))
            .map_err(io::Error::from)?
            .ok_or_else(|| io::Error::other("failed to open current process handle for IPC accept"))?;
        let Some(stream) = listener.accept_unless(&own).map_err(io::Error::from)? else {
            return Ok(());
        };
        self.serve_ipc(stream)
    }

    /// Bind a standalone cross-platform `platform::ipc::LocalListener` at `endpoint`, accept one
    /// client connection, and serve `executor-api` commands until clean EOF.
    pub fn serve_listen(&mut self, endpoint: &Path) -> io::Result<()> {
        let listener = LocalListener::bind(endpoint).map_err(io::Error::from)?;
        #[cfg(unix)]
        struct SocketCleanup<'a>(&'a Path);
        #[cfg(unix)]
        impl Drop for SocketCleanup<'_> {
            fn drop(&mut self) {
                let _ = fs::remove_file(self.0);
            }
        }
        #[cfg(unix)]
        let _cleanup = SocketCleanup(endpoint);

        self.serve_listen_once(&listener)
    }

    /// Serve multiple sequential and concurrent client connections over a shared `LocalListener`,
    /// preserving loaded constructions and the warm CUDA context across client disconnects and
    /// model switches.
    ///
    /// Out-of-band `Command::Cancel` frames are routed lock-free through `cancel_registry()` so
    /// cancellation never blocks behind an active `Invoke`. When `idle_timeout` is `Some(dur)`
    /// and zero clients remain connected for at least `dur`, the loop exits cleanly so auto-spawned
    /// shared GPU daemons never leak after workloads finish.
    pub fn serve_listen_multi(
        server: Arc<Mutex<Self>>,
        listener: LocalListener,
        idle_timeout: Option<Duration>,
        stop: Arc<AtomicBool>,
    ) -> io::Result<()> {
        let own = Birth::own()
            .and_then(|birth| Exact::open(&birth))
            .map_err(io::Error::from)?
            .ok_or_else(|| {
                io::Error::other("failed to open current process handle for IPC accept")
            })?;

        enum AcceptEvent {
            Accepted(io::Result<Option<LocalStream>>),
            ClientDisconnected,
        }

        let (event_tx, event_rx) = mpsc::channel::<AcceptEvent>();
        let accept_tx = event_tx.clone();
        let stop_accept = Arc::clone(&stop);
        let _acceptor = std::thread::Builder::new()
            .name("cozy-llama-multi-accept".into())
            .spawn(move || loop {
                if stop_accept.load(Ordering::Acquire) {
                    break;
                }
                match listener.accept_unless(&own) {
                    Ok(Some(stream)) => {
                        if accept_tx.send(AcceptEvent::Accepted(Ok(Some(stream)))).is_err() {
                            break;
                        }
                    }
                    Ok(None) => {
                        let _ = accept_tx.send(AcceptEvent::Accepted(Ok(None)));
                        break;
                    }
                    Err(err) => {
                        let _ = accept_tx.send(AcceptEvent::Accepted(Err(io::Error::from(err))));
                        break;
                    }
                }
            })?;

        let cancel_reg = server
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .cancel_registry();
        let active_clients = Arc::new(AtomicUsize::new(0));
        let mut client_seq: u64 = 0;
        let mut idle_since: Option<Instant> = Some(Instant::now());
        let mut workers: Vec<std::thread::JoinHandle<()>> = Vec::new();

        // Event-driven accept loop (LE-7): blocks with zero polling whenever any client is
        // connected or no idle timeout is set, waking immediately on incoming connections or
        // client disconnects; sleeps for the exact remaining idle duration only when idle.
        loop {
            workers.retain(|h| !h.is_finished());
            if stop.load(Ordering::Acquire) {
                break;
            }
            let active = active_clients.load(Ordering::Acquire);
            if active == 0 {
                let since = *idle_since.get_or_insert_with(Instant::now);
                if let Some(limit) = idle_timeout
                    && since.elapsed() >= limit
                {
                    tracing::info!(
                        idle_secs = limit.as_secs(),
                        "shared cozy-llama daemon idle timeout reached with 0 clients; shutting down"
                    );
                    break;
                }
            } else {
                idle_since = None;
            }

            let event = match (active == 0, idle_timeout) {
                (true, Some(limit)) => {
                    let elapsed = idle_since.map_or(Duration::ZERO, |t| t.elapsed());
                    let remaining = limit.saturating_sub(elapsed);
                    match event_rx.recv_timeout(remaining) {
                        Ok(ev) => Some(ev),
                        Err(mpsc::RecvTimeoutError::Timeout) => None,
                        Err(mpsc::RecvTimeoutError::Disconnected) => break,
                    }
                }
                _ => match event_rx.recv() {
                    Ok(ev) => Some(ev),
                    Err(_) => break,
                },
            };

            match event {
                Some(AcceptEvent::Accepted(Ok(Some(stream)))) => {
                    idle_since = None;
                    client_seq = client_seq.wrapping_add(1);
                    let session_id = client_seq;
                    active_clients.fetch_add(1, Ordering::AcqRel);
                    let srv = Arc::clone(&server);
                    let client_cancel_reg = Arc::clone(&cancel_reg);
                    let active_cnt = Arc::clone(&active_clients);
                    let done_tx = event_tx.clone();
                    match std::thread::Builder::new()
                        .name(format!("cozy-llama-client-{session_id}"))
                        .spawn(move || {
                            let _ = serve_shared_client_ipc(
                                srv,
                                client_cancel_reg,
                                session_id,
                                stream,
                            );
                            active_cnt.fetch_sub(1, Ordering::AcqRel);
                            let _ = done_tx.send(AcceptEvent::ClientDisconnected);
                        }) {
                        Ok(handle) => workers.push(handle),
                        Err(err) => {
                            active_clients.fetch_sub(1, Ordering::AcqRel);
                            tracing::warn!(
                                "failed to spawn cozy-llama client worker thread: {err}"
                            );
                        }
                    }
                }
                Some(AcceptEvent::Accepted(Ok(None))) => break,
                Some(AcceptEvent::Accepted(Err(err))) => {
                    stop.store(true, Ordering::Release);
                    for handle in workers {
                        let _ = handle.join();
                    }
                    return Err(err);
                }
                Some(AcceptEvent::ClientDisconnected) | None => {}
            }
        }

        stop.store(true, Ordering::Release);
        for handle in workers {
            let _ = handle.join();
        }
        Ok(())
    }

    /// Bind a standalone cross-platform `platform::ipc::LocalListener` at `endpoint` and serve
    /// multiple clients until `idle_timeout` elapses with zero connected clients.
    pub fn serve_listen_multi_at(
        self,
        endpoint: &Path,
        idle_timeout: Option<Duration>,
    ) -> (io::Result<()>, Result<(), AllocError>) {
        let listener = match LocalListener::bind(endpoint).map_err(io::Error::from) {
            Ok(l) => l,
            Err(err) => {
                let mut srv = self;
                let shut = srv.shutdown();
                return (Err(err), shut);
            }
        };
        #[cfg(unix)]
        struct SocketCleanup<'a>(&'a Path);
        #[cfg(unix)]
        impl Drop for SocketCleanup<'_> {
            fn drop(&mut self) {
                let _ = fs::remove_file(self.0);
            }
        }
        #[cfg(unix)]
        let _cleanup = SocketCleanup(endpoint);

        let shared = Arc::new(Mutex::new(self));
        let stop = Arc::new(AtomicBool::new(false));
        let serve_res = Self::serve_listen_multi(Arc::clone(&shared), listener, idle_timeout, stop);
        let shutdown_res = shared
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .shutdown();
        (serve_res, shutdown_res)
    }

    /// Serve commands over a connected Unix domain socket with concurrent `Cancel` reading.
    #[cfg(unix)]
    pub fn serve_unix(&mut self, stream: std::os::unix::net::UnixStream) -> io::Result<()> {
        self.serve_ipc(stream)
    }

    /// Dispatch a single decoded [`Command`]. Out-of-band commands (`Cancel`, `Preview`,
    /// `Release`) return `Ok(None)`.
    pub fn handle<W: Write>(&mut self, cmd: Command, writer: &mut W) -> io::Result<Option<Value>> {
        self.handle_for_session(None, cmd, writer)
    }

    fn handle_for_session<W: Write>(
        &mut self,
        session_id: Option<u64>,
        cmd: Command,
        writer: &mut W,
    ) -> io::Result<Option<Value>> {
        match cmd {
            Command::Hello => Ok(Some(self.on_hello())),
            Command::Start(start) => Ok(Some(self.on_start_for_session(session_id, start))),
            Command::Load(load) => {
                let mut reply = self.on_load(*load);
                self.attach_resident_models(&mut reply);
                Ok(Some(reply))
            }
            Command::PrepareRequest(req) => Ok(Some(self.on_prepare(req))),
            Command::Cancel(cancel) => {
                self.prepared.remove(&cancel.request_id);
                clear_and_mark_cancelled(&self.canceled, &cancel.request_id);
                Ok(None)
            }
            Command::Invoke(invoke) => {
                let mut reply = self.on_invoke(*invoke, writer)?;
                self.attach_resident_models(&mut reply);
                Ok(Some(reply))
            }
            Command::Map(map) => {
                let mut reply = self.on_map(map);
                self.attach_resident_models(&mut reply);
                Ok(Some(reply))
            }
            Command::Release(release) => {
                self.on_release(release);
                Ok(None)
            }
            Command::Preview(_)
            | Command::Prewarm(_)
            | Command::MintNcclUniqueId(_)
            | Command::InitNcclComm(_)
            | Command::AbortNcclComm(_)
            | Command::SuspendGang(_)
            | Command::YieldLenderVram(_)
            | Command::RestoreLender(_)
            | Command::ResumeGang(_)
            | Command::AttachSharedWeightSlab(_)
            | Command::DetachSharedWeightSlab(_) => Ok(None),
            Command::ForgetProject(_) => Ok(Some(json!({
                "reply": "forget_project",
                "ok": true,
                "quiescent": true,
            }))),
        }
    }

    /// Snapshot authoritative residency of every construction loaded in GPU VRAM or retained in
    /// the pinned host-RAM cache (`#4474`), so Engine never mistakes an LRU-evicted or
    /// `Map(Level::Ram)`-unloaded LLM/VLM for VRAM-warm.
    pub fn resident_models_snapshot(&self) -> Vec<ResidentModel> {
        let gpu = u32::try_from(self.engine_config.main_gpu).unwrap_or(0);
        let active_tier = if self.engine_config.n_gpu_layers != 0 && self.engine_config.main_gpu >= 0
        {
            ResidencyTier::Gpu
        } else {
            ResidencyTier::Ram
        };
        let mut by_name: BTreeMap<String, ResidentModel> = BTreeMap::new();
        for name in self.constructions.keys() {
            by_name.insert(
                name.clone(),
                ResidentModel {
                    construction: name.clone(),
                    gpu,
                    tier: active_tier,
                    checkpoints: Vec::new(),
                    needs_load: false,
                },
            );
        }
        for (name, fp) in &self.construction_fingerprints {
            if by_name.contains_key(name) {
                continue;
            }
            if self.pinned_host_cache.contains(fp) {
                by_name.insert(
                    name.clone(),
                    ResidentModel {
                        construction: name.clone(),
                        gpu,
                        tier: ResidencyTier::Ram,
                        checkpoints: Vec::new(),
                        needs_load: true,
                    },
                );
            }
        }
        by_name.into_values().collect()
    }

    fn attach_resident_models(&self, reply: &mut Value) {
        if let Some(map) = reply.as_object_mut() {
            map.insert(
                "resident_models".into(),
                serde_json::to_value(self.resident_models_snapshot()).unwrap_or_else(|_| json!([])),
            );
        }
    }

    fn memory_snapshot(&self, breakdown: Option<&MemoryBreakdown>) -> Value {
        let snap = self.allocator.snapshot();
        let resident_weight_bytes: u64 = self
            .resident_weights
            .values()
            .map(|slot| slot.weight_bytes)
            .fold(0u64, u64::saturating_add);
        let mut memory = serde_json::Map::new();
        memory.insert(
            "allocator".into(),
            serde_json::to_value(&snap).unwrap_or(Value::Null),
        );
        // Authoritative 1:1 residency fields consumed by `cozy-runtime::GpuMemoryAuthority`
        // (100% accurate inside Docker PID namespaces, WSL2, Windows, macOS Metal, and Linux).
        memory.insert("vram_live_bytes".into(), json!(snap.live_bytes));
        memory.insert("resident_weight_bytes".into(), json!(resident_weight_bytes));
        memory.insert("resident_vram_bytes".into(), json!(self.resident_vram_bytes()));
        if let Some(max_vram) = self.effective_max_vram_bytes() {
            memory.insert("max_vram_bytes".into(), json!(max_vram));
        }
        memory.insert(
            "loaded_constructions".into(),
            json!(self.constructions.len() as u64),
        );
        memory.insert("device".into(), json!(self.engine_config.main_gpu));
        if let Some(rss) = current_host_rss_bytes() {
            memory.insert("host_rss_bytes".into(), json!(rss));
        }
        if let Some(rss) = peak_host_rss_bytes() {
            memory.insert("peak_host_rss_bytes".into(), json!(rss));
        }
        if let Some(breakdown) = breakdown {
            memory.insert(
                "llama_breakdown".into(),
                serde_json::to_value(breakdown).unwrap_or(Value::Null),
            );
        }
        #[cfg(feature = "cuda")]
        if let Some(v) = &self.varena
            && let Some(vt) = v.telemetry_json(self.engine_config.main_gpu)
        {
            memory.insert("varena".into(), vt);
        }
        Value::Object(memory)
    }

    fn on_hello(&self) -> Value {
        let pid = std::process::id();
        let (ppid, pgid) = process_ids(pid);
        let mut sealed = BTreeMap::new();
        for &name in SEALED_ENV_NAMES {
            if let Ok(val) = std::env::var(name) {
                sealed.insert(name.to_owned(), val);
            }
        }
        json!({
            "reply": "hello",
            "ok": true,
            "pid": pid,
            "ppid": ppid,
            "pgid": pgid,
            "runtime_version": format!("cozy-llama/{}", env!("CARGO_PKG_VERSION")),
            "tensorfs_version": tensorfs::VERSION,
            "sealed": sealed,
            "previews": 0,
            "releases": 1,
            "memory": self.memory_snapshot(None),
        })
    }

    /// Compute the effective daemon memory cap across `base_budget`, all live multi-client
    /// sessions, and an optional tentative update `(session_id, cap)`.
    fn effective_budget_with_session(&self, update: Option<(u64, Option<u64>)>) -> Option<u64> {
        let mut effective = self.base_budget;
        let mut apply_cap = |cap: Option<u64>| {
            if let Some(bytes) = cap {
                effective = Some(match effective {
                    Some(prev) => prev.min(bytes),
                    None => bytes,
                });
            }
        };
        for (&sid, &cap) in &self.session_budgets {
            if update.is_some_and(|(u_sid, _)| u_sid == sid) {
                continue;
            }
            apply_cap(cap);
        }
        if let Some((_, cap)) = update {
            apply_cap(cap);
        }
        effective
    }

    /// Clean up per-connection state when a shared-daemon client disconnects: drops any
    /// uninvoked `prepared` payloads (freeing decoded RGB images) and releases the session's
    /// memory cap so the daemon budget returns to the strictest remaining live session (LE-7).
    fn end_session(&mut self, session_id: u64, prepared_ids: &HashSet<String>) {
        for req_id in prepared_ids {
            self.prepared.remove(req_id);
        }
        if self.session_budgets.remove(&session_id).is_some() {
            let next_budget = self.effective_budget_with_session(None);
            self.allocator.set_budget(next_budget);
            if self.engine_config.main_gpu >= 0 {
                self.allocator
                    .set_vram_cap(self.engine_config.main_gpu, next_budget);
            }
        }
    }

    fn on_start_for_session(&mut self, session_id: Option<u64>, start: Start) -> Value {
        let t0 = Instant::now();
        let next_devices = if !start.devices.is_empty() {
            start.devices
        } else {
            self.devices.clone()
        };
        let next_main_gpu = if !next_devices.is_empty() {
            parse_first_device(&next_devices)
        } else {
            self.engine_config.main_gpu
        };

        let display_min = start.display_limit.iter().copied().filter(|&n| n > 0).min();
        let start_budget = match (start.gpu_memory_limit.filter(|&n| n > 0), display_min) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        // In multi-client daemon mode (`session_id.is_some()`), keep the strictest cap across
        // all active sessions so an uncapped or looser client never clobbers another client's
        // memory cap (LE-7), while allowing consecutive sessions (or a re-Start on the same
        // session) to raise or lower the cap cleanly (`6 GiB <-> 24 GiB <-> uncapped`).
        // Single-client sessions similarly follow `min(base_budget, start_budget)` instead of
        // sticking to an earlier tighter `Start`.
        let budget = match session_id {
            Some(sid) => self.effective_budget_with_session(Some((sid, start_budget))),
            None => match (self.base_budget, start_budget) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (a, b) => a.or(b),
            },
        };

        // Validate and install `varena` BEFORE mutating `self.devices` / `self.engine_config` so
        // a refused conflicting-device `Start` on a shared multi-client daemon never corrupts
        // live server state.
        #[cfg(all(feature = "cuda", feature = "llama"))]
        if !next_devices.is_empty() {
            if let Err(err) = self.ensure_varena_installed(next_main_gpu, budget) {
                return refusal("start", "cuda_init_failed", err);
            }
        } else {
            self.allocator.set_budget(budget);
        }

        #[cfg(not(all(feature = "cuda", feature = "llama")))]
        {
            self.allocator.set_budget(budget);
            if !next_devices.is_empty() && next_main_gpu >= 0 {
                self.allocator.set_vram_cap(next_main_gpu, budget);
            }
        }

        if let Some(sid) = session_id {
            self.session_budgets.insert(sid, start_budget);
        }

        // If a tighter `Start.gpu_memory_limit` arrived on an already-warm daemon whose resident
        // weights exceed the new cap, evict excess LRU weights immediately so subsequent loads
        // reload with partial CPU offload strictly within `budget` (`GV-82`).
        if let Some(cap) = budget.filter(|&b| b > 0) {
            let mut evicted = false;
            while !self.resident_weights.is_empty() && self.resident_vram_bytes() > cap {
                if self.evict_one_lru_weight("gpu_memory_limit").is_none() {
                    break;
                }
                evicted = true;
            }
            if evicted {
                self.reclaim_varena_idle();
            }
        }

        self.devices = next_devices;
        if !start.application.is_empty() {
            self.application = start.application;
        }
        if self.devices.is_empty() {
            self.engine_config.n_gpu_layers = 0;
        } else {
            self.engine_config.main_gpu = next_main_gpu;
        }
        if session_id.is_some() {
            self.shared |= start.shared;
        } else {
            self.shared = start.shared;
        }

        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        json!({
            "reply": "start",
            "ok": true,
            "stages": [["cozy_llama_init", elapsed_ms]],
            "memory": self.memory_snapshot(None),
        })
    }

    fn on_load(&mut self, load: Load) -> Value {
        let Some(binding) = load.models.first() else {
            return refusal("load", "invalid_load", "load command contained no model bindings");
        };
        let construction_app = if binding.application.is_empty() {
            self.application.clone()
        } else {
            binding.application.clone()
        };
        let incoming_lora_snapshots: Vec<String> = load
            .models
            .iter()
            .skip(1)
            .map(|b| b.snapshot.clone())
            .collect();
        // A name alone identifies neither an inline view nor a selection within a
        // checkpoint. Explicit adapters have independent selectors, so resolve them
        // below before considering the resident pool. Never trust a view's label as
        // proof of the actual header opened for a previous load.
        if let Some(existing) = self.constructions.get(&load.construction)
            && binding.view.is_none()
            && !binding.snapshot.is_empty()
            && incoming_lora_snapshots.is_empty()
            && existing.lora_snapshots.is_empty()
            && existing.snapshot == binding.snapshot
            && existing.checkpoint.id().sha256
                == binding.snapshot.strip_prefix("sha256:").unwrap_or(&binding.snapshot)
            && existing.application == construction_app
            && existing.store_root == OpenedBinding::store_path(binding, &self.root)
            && existing.component == OpenedBinding::select_component(&existing.checkpoint, binding)
        {
            let fp = existing.weights_fingerprint.clone();
            let weight_bytes = existing.weight_bytes;
            self.touch_lru(&load.construction);
            let snap = self.allocator.snapshot();
            let facts = LoadFacts {
                filled_bytes: Some(weight_bytes),
                allocator_bytes: Some(snap.live_bytes as i64),
                reserved_bytes: snap.budget_bytes.map(|b| b as i64),
                ..LoadFacts::default()
            };
            return json!({
                "reply": "load",
                "ok": true,
                "reused": true,
                "weights_reused": true,
                "weights_fingerprint": fp,
                "facts": facts,
                "memory": self.memory_snapshot(None),
            });
        }

        let t0 = Instant::now();
        let opened_base =
            match OpenedBinding::open(binding, "model", &self.root, &self.active_fetcher) {
                Ok(opened) => opened,
                Err(reply) => return reply,
            };
        let model_label = opened_base.label;
        let store_path = opened_base.store_path;
        let checkpoint = opened_base.checkpoint;
        let component_owned = opened_base.component;
        let component = component_owned.as_deref();
        let comp_label = component.unwrap_or("default");

        // Extract any PEFT LoRA adapters composed into the base checkpoint view (`model_adapters.json`
        // created by `engine::adapter::compose`, e.g. Ideogram 4.6 Magic Prompt LoRA over `qwen3.5/ask`),
        // and combine with any explicit trailing `load.models[1..]` LoRA bindings.
        let composed_overlay = match LoraOverlay::from_composed_view(&checkpoint, component) {
            Ok(overlay) => overlay,
            Err(err) => {
                return refusal(
                    "load",
                    "lora_load_failed",
                    format!("failed to initialize composed PEFT LoRA view for {model_label}: {err}"),
                );
            }
        };
        let extra_overlay: Option<LoraOverlay> = if load.models.len() > 1 {
            let mut lora_sources: Vec<(Checkpoint, Option<String>)> =
                Vec::with_capacity(load.models.len() - 1);
            for lora_binding in &load.models[1..] {
                let opened = match OpenedBinding::open(
                    lora_binding,
                    "LoRA",
                    &store_path,
                    &self.active_fetcher,
                ) {
                    Ok(opened) => opened,
                    Err(reply) => return reply,
                };
                lora_sources.push((opened.checkpoint, opened.component));
            }
            match LoraOverlay::from_checkpoints(lora_sources) {
                Ok(overlay) => Some(overlay),
                Err(err) => {
                    return refusal(
                        "load",
                        "lora_load_failed",
                        format!("failed to initialize PEFT LoRA overlay for {model_label}: {err}"),
                    );
                }
            }
        } else {
            None
        };
        let lora_overlay: Option<Arc<LoraOverlay>> = match (composed_overlay, extra_overlay) {
            (Some(composed), Some(extra)) => Some(Arc::new(composed.merge(extra))),
            (Some(composed), None) => Some(Arc::new(composed)),
            (None, Some(extra)) => Some(Arc::new(extra)),
            (None, None) => None,
        };

        let plan_opts = LoadPlanOptions {
            max_layer: self.engine_config.max_layer,
            skip_lm_head: self.engine_config.skip_lm_head,
        };
        // Build the CPU-only metadata plan ONCE BEFORE checking resident reuse or evicting any
        // warm models so we can fingerprint execution metadata and vocabulary (LE-3) and validate
        // LoRA module coverage (LE-5) without disturbing healthy resident weights on failure.
        let t_plan = Instant::now();
        let plan = match GgufMetadataPlan::from_checkpoint_with_options(
            &checkpoint,
            component,
            &plan_opts,
        ) {
            Ok(p) => p,
            Err(err) => {
                return refusal(
                    "load",
                    "metadata_plan_failed",
                    format!(
                        "failed to build LLM metadata plan for model {model_label} (component {comp_label:?}): {err}"
                    ),
                );
            }
        };
        let metadata_plan_ms = t_plan.elapsed().as_secs_f64() * 1000.0;

        // LE-5: validate that every PEFT LoRA adapter module matches a bakeable 2D base tensor
        // (LLM or vision projector) and none land on stacked/unbakeable tensors; refuse cleanly
        // if any module matches zero base tensors, and log `applied/total`.
        if let Some(overlay) = lora_overlay.as_deref() {
            let extra_bakeable_keys: Vec<String> =
                if checkpoint_has_vision_encoder(&checkpoint, component) {
                    build_mmproj_plan(&checkpoint, component)
                        .map(|mm| mm.tensors.into_iter().map(|t| t.source_key).collect())
                        .unwrap_or_default()
                } else {
                    Vec::new()
                };
            match plan.validate_lora_overlay(overlay, &extra_bakeable_keys) {
                Ok((applied, total)) => {
                    tracing::info!(
                        model = %model_label,
                        applied_modules = applied,
                        total_modules = total,
                        lora_fp = %overlay.weights_fingerprint(),
                        "validated PEFT LoRA overlay ({applied}/{total} modules matched base tensors)"
                    );
                }
                Err(err) => {
                    return refusal(
                        "load",
                        "lora_load_failed",
                        format!("PEFT LoRA validation failed for {model_label}: {err}"),
                    );
                }
            }
        }

        // Owner decision (2026-12-17): Amend #4297 to include vocab-only fingerprint (excluding
        // chat_template) in resident LLM reuse key (cr-380 LE-3).
        // Checkpoints sharing identical weights that differ only in `chat_template`/processor
        // metadata still reuse the resident GPU engine with 0s reload, while checkpoints whose
        // vocab, special tokens, or `add_bos_token` differ reload cleanly instead of silently
        // aliasing in `llama_model`.
        // When a PEFT LoRA overlay is attached, mix its fingerprint into `weights_fingerprint` so
        // base and LoRA-baked weights NEVER alias in VRAM, GGUF disk cache, or mmproj cache.
        // Vision-encoder compatibility guard: a non-vision resident slot (`mmproj_path == None`)
        // MUST NOT be reused when the incoming checkpoint or engine config requires `mmproj`.
        let base_weights_fingerprint = compute_llm_weights_fingerprint(&checkpoint, component);
        let lora_combined_fingerprint = match lora_overlay.as_deref() {
            Some(overlay) => overlay.combine_weights_fingerprint(&base_weights_fingerprint),
            None => base_weights_fingerprint,
        };
        // Mix any bundled `mmproj` identity into `weights_fingerprint` so two checkpoints that
        // share identical text weights with different bundled vision projectors never alias in
        // `resident_weights`.
        let mmproj_combined_fingerprint = match bundled_mmproj_identity(&checkpoint, component) {
            Some(mmproj_id) => hex_digest(
                format!("{lora_combined_fingerprint}|mmproj:{mmproj_id}").as_bytes(),
            ),
            None => lora_combined_fingerprint,
        };
        let with_vocab = match plan.vocab_tokenizer_fingerprint() {
            Some(vocab_fp) => hex_digest(
                format!("{mmproj_combined_fingerprint}|vocab:{vocab_fp}").as_bytes(),
            ),
            None => mmproj_combined_fingerprint,
        };
        let with_settings = match plan.model_config_fingerprint() {
            Some(config) => hex_digest(format!("{with_vocab}|model-config:{config}").as_bytes()),
            None => with_vocab,
        };
        let weights_fingerprint =
            resident_weights_fingerprint(&with_settings, &plan, checkpoint.header());
        // Pure in-memory metadata check (0 ms, 0 disk I/O): defer actual `mmproj` GGUF v3
        // synthesis & disk materialization strictly until a multimodal `Invoke` carries visual
        // inputs (`ensure_construction_mmproj_attached`).
        let mmproj_source = if let Some(explicit) = &self.engine_config.mmproj_path {
            MmprojSource::Explicit(explicit.clone())
        } else if checkpoint_has_vision_encoder(&checkpoint, component) {
            MmprojSource::DeferredSynthesized
        } else if checkpoint_has_bundled_mmproj(&checkpoint, component) {
            MmprojSource::DeferredBundled
        } else {
            MmprojSource::None
        };
        let needs_mmproj = mmproj_source != MmprojSource::None;

        if let Some(slot) = self.resident_weights.get(&weights_fingerprint)
            && (!needs_mmproj || slot.supports_mmproj())
        {
            let t_reuse = Instant::now();
            let weight_bytes = slot.weight_bytes;
            let resolved_mmproj = slot.mmproj_path.clone();
            let reused_mmproj_source = if needs_mmproj {
                mmproj_source
            } else {
                slot.mmproj_source.clone()
            };
            let mmproj_attached = Arc::clone(&slot.mmproj_attached);
            #[cfg(feature = "llama")]
            let shared_engine = Arc::clone(&slot.engine);

            let construction_name = load.construction;
            let prev_fp = self.constructions.insert(
                construction_name.clone(),
                LoadedConstruction {
                    snapshot: binding.snapshot.clone(),
                    lora_snapshots: incoming_lora_snapshots.clone(),
                    weights_fingerprint: weights_fingerprint.clone(),
                    application: construction_app,
                    store_root: store_path.clone(),
                    checkpoint,
                    component: component_owned,
                    lora_overlay,
                    plan,
                    weight_bytes,
                    mmproj_source: reused_mmproj_source,
                    mmproj_path: resolved_mmproj,
                    mmproj_attached,
                    #[cfg(feature = "llama")]
                    engine: shared_engine,
                },
            )
            .map(|prev| prev.weights_fingerprint);
            if let Some(old_fp) = prev_fp
                && old_fp != weights_fingerprint
            {
                self.prune_unreferenced_weight(&old_fp);
            }
            self.construction_fingerprints
                .insert(construction_name.clone(), weights_fingerprint.clone());
            self.touch_lru(&construction_name);

            let reuse_ms = t_reuse.elapsed().as_secs_f64() * 1000.0;
            tracing::info!(
                construction = %construction_name,
                weights_fingerprint = %weights_fingerprint,
                reuse_ms,
                "reused resident GPU LLM engine with matching weights, model settings and vocabulary"
            );
            let snap = self.allocator.snapshot();
            let facts = LoadFacts {
                prepare_ms: Some(reuse_ms),
                stages: vec![("weight_hash_reuse_ms".to_owned(), reuse_ms)],
                filled_bytes: Some(weight_bytes),
                allocator_bytes: Some(snap.live_bytes as i64),
                reserved_bytes: snap.budget_bytes.map(|b| b as i64),
                ..LoadFacts::default()
            };
            return json!({
                "reply": "load",
                "ok": true,
                "reused": true,
                "weights_reused": true,
                "weights_fingerprint": weights_fingerprint,
                "facts": facts,
                "memory": self.memory_snapshot(None),
            });
        }

        let weight_bytes = plan.total_weight_bytes();
        let estimated_gpu_vram_bytes =
            estimate_incoming_gpu_vram_bytes(&plan, self.engine_config.n_ctx);
        #[cfg(test)]
        let incoming_vram_bytes = self
            .test_vram_footprint_overrides
            .get(&load.construction)
            .copied()
            .unwrap_or(estimated_gpu_vram_bytes);
        #[cfg(not(test))]
        let incoming_vram_bytes = estimated_gpu_vram_bytes;

        // If `load.construction` is being rebound to different weights, drop the old binding first
        // so its freed VRAM is credited before evaluating multi-TE LRU headroom.
        if self.constructions.contains_key(&load.construction) {
            self.unload_construction(&load.construction);
        }

        // If a non-vision resident slot exists for the SAME `weights_fingerprint` and we are
        // upgrading to a vision-capable (`mmproj`) engine, evict the old non-vision slot and its
        // referencing constructions BEFORE allocating the replacement so two copies never overlap.
        if self.resident_weights.contains_key(&weights_fingerprint) {
            let stale_constructions: Vec<String> = self
                .constructions
                .iter()
                .filter(|(_, c)| c.weights_fingerprint == weights_fingerprint)
                .map(|(k, _)| k.clone())
                .collect();
            for name in stale_constructions {
                self.unload_construction(&name);
            }
            self.resident_weights.remove(&weights_fingerprint);
            if let Some(pos) = self
                .weight_lru_order
                .iter()
                .position(|k| k == &weights_fingerprint)
            {
                self.weight_lru_order.remove(pos);
            }
        }

        // Evict only the least-recently-used weight set(s) needed BEFORE allocating the incoming
        // model (enforcing both `--max-loaded` count cap and `--max-vram-bytes` VRAM budget).
        let _evicted_fps = self.evict_lru_for_incoming(incoming_vram_bytes);

        #[cfg(all(feature = "cuda", feature = "llama"))]
        if !load.devices.is_empty() {
            let device = parse_first_device(&load.devices);
            let budget = self.allocator.snapshot().budget_bytes;
            if let Err(err) = self.ensure_varena_installed(device, budget) {
                return refusal(
                    "load",
                    "cuda_init_failed",
                    format!(
                        "failed to initialize CUDA/varena allocator on device {device} for model {model_label}: {err}"
                    ),
                );
            }
        }

        // Defer `mmproj` GGUF v3 synthesis & disk write strictly until an actual multimodal
        // `Invoke` with visual inputs (`raw_visual_count() > 0`) arrives in
        // `ensure_construction_mmproj_attached`. Text-only T2I/T2V loads (`minimax-h3`,
        // `qwen-image-2`, `ltx-2.5`, `P-H3`) skip vision-encoder reads and `mmproj-cache` writes
        // completely (`0 ms`).
        let resolved_mmproj: Option<PathBuf> = match &mmproj_source {
            MmprojSource::Explicit(explicit) => Some(explicit.clone()),
            MmprojSource::None
            | MmprojSource::DeferredSynthesized
            | MmprojSource::DeferredBundled => None,
        };

        let mut load_config = self.engine_config.clone();
        // Defer `mmproj` (`mtmd_context`) initialization until an `Invoke` actually carries visual
        // inputs (images/videos), keeping text-only T2I/T2V loads free of `mmproj` VRAM
        // reservation (`mmproj_vram_bytes = 0`), synthesis I/O, and ViT warmup latency.
        load_config.defer_mmproj = true;
        if load_config.mmproj_path.is_none()
            && let Some(auto_mmproj) = &resolved_mmproj
        {
            if crate::vision::MtmdVisionContext::is_available() {
                load_config.mmproj_path = Some(auto_mmproj.clone());
            } else {
                tracing::warn!(
                    path = %auto_mmproj.display(),
                    "explicit mmproj skipped because cozy-llama was compiled without libmtmd"
                );
            }
        }

        // Content-addressed disk cache (`<root>/gguf-cache/<cache_key>_v1.gguf`) for transcoded
        // TensorFS checkpoints (`fp8.*`, `int8.*`, `int8.convrot`, etc.) so warm reloads after
        // VRAM eviction bypass repeated CPU decode + Hadamard + Q8_0 transcoding.
        let mut gguf_cache_hit = false;
        let mut pinned_host_cache_hit = false;
        let mut gguf_cache_write_ms: Option<f64> = None;
        let cache_ctx = if self.gguf_cache_config.enabled
            && (plan.has_transcoded_tensors() || lora_overlay.is_some())
            && !self.root.as_os_str().is_empty()
            && !is_ephemeral_cache_root(&self.root)
        {
            match plan.encode_gguf_header_and_layout() {
                Ok(layout) => {
                    let key = gguf_cache_key(&weights_fingerprint, &plan, &layout);
                    Some((key, layout))
                }
                Err(err) => {
                    tracing::warn!(
                        model = %model_label,
                        error = %err,
                        "skipping GGUF disk cache: failed to compute GGUF layout"
                    );
                    None
                }
            }
        } else {
            None
        };

        let cached_gguf_path = cache_ctx
            .as_ref()
            .and_then(|(key, layout)| lookup_cached_gguf(&self.root, key, &plan, layout));
        if let Some(ref hit_path) = cached_gguf_path {
            let _ = prune_gguf_cache(
                &self.root.join(GGUF_CACHE_DIR),
                Some(hit_path),
                &self.gguf_cache_config,
            );
        }

        #[cfg(feature = "llama")]
        let alloc_before_load = self.allocator.snapshot().live_bytes;

        #[cfg(feature = "llama")]
        let engine = {
            let mut loaded_engine: Option<LlamaEngine> = None;

            // 1. Fastest warm-reload path: pinned host-RAM weight cache hit (retained across
            //    `Map(Level::Ram)` GPU VRAM unloads) — zero disk I/O, zero mmap page faults,
            //    zero Vec bounce, zero transcoding!
            if let Some(pinned_weights) = self.pinned_host_cache.get(&weights_fingerprint) {
                match LlamaEngine::load_from_pinned_weights_with_fallback(
                    &plan,
                    &pinned_weights,
                    Some(&checkpoint),
                    lora_overlay.as_deref(),
                    &load_config,
                    Some(self.allocator.clone()),
                ) {
                    Ok(mut eng) => {
                        eng.set_metadata_plan_ms(metadata_plan_ms);
                        pinned_host_cache_hit = true;
                        tracing::info!(
                            model = %model_label,
                            weights_fingerprint = %weights_fingerprint,
                            pinned_mib = pinned_weights.byte_len() / (1024 * 1024),
                            pageable_ple_mib = pinned_weights.pageable_byte_len() / (1024 * 1024),
                            model_load_ms = eng.load_timings().model_load_ms,
                            h2d_ms = ?eng.load_timings().host_to_device_ms,
                            mmproj = ?load_config.mmproj_path,
                            "warm-reloaded LLM weights directly from pinned host-RAM cache"
                        );
                        loaded_engine = Some(eng);
                    }
                    Err(err) => {
                        tracing::warn!(
                            model = %model_label,
                            weights_fingerprint = %weights_fingerprint,
                            error = %err,
                            "pinned host-RAM cache load failed; evicting stale entry and falling back"
                        );
                        let _ = self.pinned_host_cache.remove(&weights_fingerprint);
                    }
                }
            }

            // 2. Disk-cached GGUF hit: load directly via `LlamaLoadMode::Mmap` (avoiding
            //    synchronous upfront multi-GiB `cuMemHostAlloc` stalls on cold boots).
            if loaded_engine.is_none()
                && let Some(cached_path) = cached_gguf_path
            {
                if let Some((_, layout)) = cache_ctx.as_ref()
                    && self
                        .pinned_host_cache
                        .should_eagerly_pin_on_cold_load(layout.total_data_bytes)
                {
                    match self.pinned_host_cache.try_load_cached_gguf_file(
                        &cached_path,
                        &plan,
                        layout,
                        load_config.main_gpu,
                    ) {
                        Ok(Some(pinned_weights)) => {
                            let pinned_arc = Arc::new(pinned_weights);
                            match LlamaEngine::load_from_pinned_weights(
                                &plan,
                                &pinned_arc,
                                &load_config,
                                Some(self.allocator.clone()),
                            ) {
                                Ok(mut eng) => {
                                    let _ = self.pinned_host_cache.insert(
                                        weights_fingerprint.clone(),
                                        Arc::clone(&pinned_arc),
                                    );
                                    eng.set_metadata_plan_ms(metadata_plan_ms);
                                    gguf_cache_hit = true;
                                    tracing::info!(
                                        path = %cached_path.display(),
                                        model = %model_label,
                                        pinned_mib = pinned_arc.byte_len() / (1024 * 1024),
                                        model_load_ms = eng.load_timings().model_load_ms,
                                        mmproj = ?load_config.mmproj_path,
                                        "loaded LLM weights from disk-cached GGUF into pinned host-RAM cache"
                                    );
                                    loaded_engine = Some(eng);
                                }
                                Err(err) => {
                                    tracing::warn!(
                                        path = %cached_path.display(),
                                        model = %model_label,
                                        error = %err,
                                        "pinned load from disk-cached GGUF failed; falling back to mmap"
                                    );
                                }
                            }
                        }
                        Ok(None) => {}
                        Err(err) => {
                            tracing::warn!(
                                path = %cached_path.display(),
                                model = %model_label,
                                error = %err,
                                "failed reading disk-cached GGUF into pinned host RAM; falling back to mmap"
                            );
                        }
                    }
                }

                if loaded_engine.is_none() {
                    match LlamaEngine::load_from_gguf_file_with_plan(
                        &cached_path,
                        &plan,
                        &load_config,
                        Some(self.allocator.clone()),
                    ) {
                        Ok(mut eng) => {
                            eng.set_metadata_plan_ms(metadata_plan_ms);
                            gguf_cache_hit = true;
                            tracing::info!(
                                path = %cached_path.display(),
                                model = %model_label,
                                model_load_ms = eng.load_timings().model_load_ms,
                                mmproj = ?load_config.mmproj_path,
                                "loaded LLM weights from disk-cached GGUF (mmap)"
                            );
                            loaded_engine = Some(eng);
                        }
                        Err(err) => {
                            if let Some(reply) = handle_cached_gguf_load_error(
                                &cached_path,
                                &model_label,
                                comp_label,
                                err,
                            ) {
                                return reply;
                            }
                        }
                    }
                }
            }

            // 3. Cold TensorFS load: stream directly from TensorFS into GPU VRAM / pageable CPU
            //    buffers via parallel chunk reads + bounded lookahead prefetching without
            //    synchronously calling `cuMemHostAlloc` + zero-filling tens of GiB upfront.
            if let Some(eng) = loaded_engine {
                eng
            } else {
                let mut cache_session = cache_ctx.as_ref().and_then(|(key, layout)| {
                    GgufWriteThroughSession::begin_with_lora(
                        &self.root,
                        key,
                        &plan,
                        layout,
                        &self.gguf_cache_config,
                        lora_overlay.is_some(),
                    )
                });
                let mut pinned_builder = self
                    .pinned_host_cache
                    .try_prepare_cold_load_builder(&plan, load_config.main_gpu);
                match LlamaEngine::load_from_checkpoint_with_cache_lora_and_pinned(
                    &checkpoint,
                    &plan,
                    &load_config,
                    Some(self.allocator.clone()),
                    cache_session.as_mut(),
                    lora_overlay.as_deref(),
                    pinned_builder.as_mut(),
                ) {
                    Ok(mut eng) => {
                        if let Some(session) = cache_session
                            && let Some(res) = session.finish_with_lora(
                                &checkpoint,
                                &plan,
                                lora_overlay.as_deref(),
                            )
                        {
                            gguf_cache_write_ms = Some(res.cache_write_ms as f64);
                        }
                        if let Some(builder) = pinned_builder
                            && let Some(weights) = builder.finish()
                        {
                            let cached_mib = weights.byte_len() / (1024 * 1024);
                            let pageable_ple_mib = weights.pageable_byte_len() / (1024 * 1024);
                            if self
                                .pinned_host_cache
                                .insert(weights_fingerprint.clone(), Arc::new(weights))
                            {
                                tracing::info!(
                                    model = %model_label,
                                    weights_fingerprint = %weights_fingerprint,
                                    pinned_mib = cached_mib,
                                    pageable_ple_mib,
                                    "cached cold-loaded LLM weights in pinned host RAM for fast warm reload"
                                );
                            }
                        }
                        eng.set_metadata_plan_ms(metadata_plan_ms);
                        eng
                    }
                    Err(err) => {
                        return refusal(
                            "load",
                            "model_load_failed",
                            format!(
                                "failed to load LLM weights for model {model_label} (component {comp_label:?}): {err}"
                            ),
                        );
                    }
                }
            }
        };

        #[cfg(not(feature = "llama"))]
        {
            let _ = &load_config;
            if self.pinned_host_cache.get(&weights_fingerprint).is_some() {
                pinned_host_cache_hit = true;
            } else if cached_gguf_path.is_some() {
                gguf_cache_hit = true;
            } else if let Some((key, layout)) = cache_ctx.as_ref()
                && let Some(session) = GgufWriteThroughSession::begin_with_lora(
                    &self.root,
                    key,
                    &plan,
                    layout,
                    &self.gguf_cache_config,
                    lora_overlay.is_some(),
                )
                && let Some(res) =
                    session.finish_with_lora(&checkpoint, &plan, lora_overlay.as_deref())
            {
                gguf_cache_write_ms = Some(res.cache_write_ms as f64);
            }
        }

        let prepare_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let snap = self.allocator.snapshot();
        #[cfg(feature = "llama")]
        let (filled_bytes, stages) = {
            let lt = engine.load_timings();
            let mut st = vec![("metadata_plan_ms".to_owned(), lt.metadata_plan_ms)];
            if let Some(d2h) = lt.disk_to_host_ms {
                st.push(("disk_to_host_ms".to_owned(), d2h));
            }
            if let Some(h2d) = lt.host_to_device_ms {
                st.push(("host_to_device_ms".to_owned(), h2d));
            }
            if let Some(cw_ms) = gguf_cache_write_ms {
                st.push(("gguf_cache_write_ms".to_owned(), cw_ms));
            }
            st.push(("model_load_ms".to_owned(), lt.model_load_ms));
            st.push(("context_init_ms".to_owned(), lt.context_init_ms));
            (Some(engine.filled_bytes()), st)
        };
        #[cfg(not(feature = "llama"))]
        let (filled_bytes, stages) = {
            let mut st = vec![("metadata_plan_ms".to_owned(), metadata_plan_ms)];
            if let Some(cw_ms) = gguf_cache_write_ms {
                st.push(("gguf_cache_write_ms".to_owned(), cw_ms));
            }
            (None, st)
        };

        #[cfg(feature = "cuda")]
        let (device_free_bytes, device_total_bytes) = self
            .varena
            .as_ref()
            .and_then(|v| v.stats(self.engine_config.main_gpu).ok())
            .map_or((None, None), |st| {
                (
                    Some(st.free_bytes as i64),
                    Some(st.usable_capacity_bytes as i64),
                )
            });
        #[cfg(not(feature = "cuda"))]
        let (device_free_bytes, device_total_bytes) = (None, None);

        let facts = LoadFacts {
            prepare_ms: Some(prepare_ms),
            stages,
            filled_bytes,
            device_free_bytes,
            device_total_bytes,
            allocator_bytes: Some(snap.live_bytes as i64),
            reserved_bytes: snap.budget_bytes.map(|b| b as i64),
            rss_bytes: peak_host_rss_bytes().map(|b| b as i64),
            ..LoadFacts::default()
        };

        #[cfg(feature = "llama")]
        let load_breakdown = engine.memory_breakdown();
        #[cfg(not(feature = "llama"))]
        let load_breakdown: Option<MemoryBreakdown> = None;

        #[cfg(feature = "llama")]
        let slot_vram_bytes = {
            let alloc_delta = snap.live_bytes.saturating_sub(alloc_before_load);
            #[cfg(test)]
            let override_vram = self
                .test_vram_footprint_overrides
                .get(&load.construction)
                .copied();
            #[cfg(not(test))]
            let override_vram: Option<u64> = None;
            override_vram.unwrap_or_else(|| {
                compute_loaded_slot_vram_bytes(
                    alloc_delta,
                    load_breakdown.as_ref(),
                    load_config.n_gpu_layers == 0,
                    incoming_vram_bytes,
                )
            })
        };
        #[cfg(not(feature = "llama"))]
        let slot_vram_bytes = incoming_vram_bytes;

        let construction_name = load.construction;
        let mmproj_attached = Arc::new(AtomicBool::new(false));
        #[cfg(feature = "llama")]
        let shared_engine = Arc::new(Mutex::new(engine));
        self.resident_weights.insert(
            weights_fingerprint.clone(),
            ResidentWeightSlot {
                weight_bytes,
                vram_bytes: slot_vram_bytes,
                last_used_seq: 0,
                last_used_at: Instant::now(),
                mmproj_source: mmproj_source.clone(),
                mmproj_path: resolved_mmproj.clone(),
                mmproj_attached: Arc::clone(&mmproj_attached),
                #[cfg(feature = "llama")]
                engine: Arc::clone(&shared_engine),
            },
        );
        self.constructions.insert(
            construction_name.clone(),
            LoadedConstruction {
                snapshot: binding.snapshot.clone(),
                lora_snapshots: incoming_lora_snapshots,
                weights_fingerprint: weights_fingerprint.clone(),
                application: construction_app,
                store_root: store_path,
                checkpoint,
                component: component_owned,
                lora_overlay,
                plan,
                weight_bytes,
                mmproj_source,
                mmproj_path: resolved_mmproj,
                mmproj_attached,
                #[cfg(feature = "llama")]
                engine: shared_engine,
            },
        );
        self.construction_fingerprints
            .insert(construction_name.clone(), weights_fingerprint.clone());
        self.touch_lru(&construction_name);

        json!({
            "reply": "load",
            "ok": true,
            "reused": false,
            "weights_reused": false,
            "gguf_cache_hit": gguf_cache_hit,
            "pinned_host_cache_hit": pinned_host_cache_hit,
            "weights_fingerprint": weights_fingerprint,
            "facts": facts,
            "memory": self.memory_snapshot(load_breakdown.as_ref()),
        })
    }

    fn on_prepare(&mut self, req: PrepareRequest) -> Value {
        let construction_app = self
            .constructions
            .get(&req.construction)
            .map(|c| c.application.as_str())
            .filter(|a| !a.is_empty())
            .unwrap_or(self.application.as_str());
        match PreparedRequest::from_prepare_with_app(
            construction_app,
            &req.entrypoint,
            &req.payload.0,
        ) {
            Ok(parsed) => {
                if !matches!(parsed, PreparedRequest::EncodeHiddenStates(_))
                    && self
                        .constructions
                        .get(&req.construction)
                        .is_some_and(|c| is_encode_only_gemma4_unified(&c.checkpoint))
                {
                    return json!({
                        "reply": "prepare_request",
                        "ok": false,
                        "request_id": req.request_id,
                        "code": "encode_only_checkpoint",
                        "detail": "this Gemma-4 unified checkpoint (model_type=\"gemma4_unified\", LTX-2.5 diffusion-finetuned text encoder) is encode-only and cannot generate text; use a generative Gemma-4 instruct checkpoint such as google/gemma-4-e2b-it@0.2.0 for prompt enhancement",
                        "terminal": "refused",
                        "origin": "request",
                    });
                }
                let features = match &parsed {
                    PreparedRequest::Generate(gen_req) => {
                        let visual_count = gen_req
                            .multimodal
                            .as_ref()
                            .map_or(0, MultimodalPayload::raw_visual_count);
                        let mut feat = json!({
                            "mode": "generate",
                            "max_tokens": gen_req.max_tokens,
                            "temperature": gen_req.temperature,
                            "top_p": gen_req.top_p,
                            "prompt_chars": gen_req.prompt.len(),
                            "visual_inputs": visual_count,
                        });
                        if let Some(map) = feat.as_object_mut() {
                            if let Some(k) = gen_req.top_k {
                                map.insert("top_k".into(), json!(k));
                            }
                            if let Some(p) = gen_req.presence_penalty {
                                map.insert("presence_penalty".into(), json!(p));
                            }
                            if gen_req.schema.is_some() {
                                map.insert("structured_json".into(), json!(true));
                            }
                        }
                        feat
                    }
                    PreparedRequest::EncodeHiddenStates(hs_req) => {
                        let visual_count = hs_req
                            .multimodal
                            .as_ref()
                            .map_or(0, MultimodalPayload::raw_visual_count);
                        let layers: Vec<String> = hs_req
                            .spec
                            .targets
                            .iter()
                            .map(|t| t.tensor_name())
                            .collect();
                        json!({
                            "mode": "encode_hidden_states",
                            "prompt_chars": hs_req.prompt.len(),
                            "layers": layers,
                            "dtype": hs_req.spec.dtype.as_str(),
                            "format": hs_req.spec.format.as_str(),
                            "visual_inputs": visual_count,
                        })
                    }
                    PreparedRequest::QwenVlm(vlm_req) => {
                        let mut feat = json!({
                            "mode": vlm_req.entrypoint,
                            "prompts": vlm_req.turns.len(),
                            "max_tokens": vlm_req.max_tokens,
                            "temperature": vlm_req.temperature,
                            "top_p": vlm_req.top_p,
                            "thinking": vlm_req.thinking,
                            "visual_inputs": vlm_req.total_visual_inputs(),
                        });
                        if let Some(map) = feat.as_object_mut() {
                            if let Some(k) = vlm_req.top_k {
                                map.insert("top_k".into(), json!(k));
                            }
                            if let Some(p) = vlm_req.presence_penalty {
                                map.insert("presence_penalty".into(), json!(p));
                            }
                            if vlm_req.schema.is_some() {
                                map.insert("structured_json".into(), json!(true));
                            }
                        }
                        feat
                    }
                };
                self.prepared
                    .insert(req.request_id.clone(), (req.construction, parsed));
                json!({
                    "reply": "prepare_request",
                    "ok": true,
                    "request_id": req.request_id,
                    "features": features,
                })
            }
            Err(detail) => json!({
                "reply": "prepare_request",
                "ok": false,
                "request_id": req.request_id,
                "code": "invalid_request",
                "detail": detail,
                "terminal": "refused",
                "origin": "request",
            }),
        }
    }

    fn on_map(&mut self, map: Map) -> Value {
        if map.level == Level::Ram {
            let unloaded = if map.construction.is_empty() || map.construction == "*" {
                self.unload_all_constructions()
            } else if self.unload_construction(&map.construction) {
                1
            } else {
                return json!({
                    "reply": "map",
                    "ok": false,
                    "request_id": map.request_id,
                    "code": "construction_not_loaded",
                    "detail": format!("construction `{}` is not loaded", map.construction),
                    "terminal": "refused",
                    "origin": "runtime",
                });
            };
            // Retain `self.pinned_host_cache` across `Map(Level::Ram)` (freeing 100% of GPU VRAM
            // while keeping pinned host-RAM weights ready for fast warm reload), trimming only if
            // live host admission has dropped below the 6 GiB host-RAM safety floor.
            let _ = self.pinned_host_cache.trim_to_host_safety_floor();
            return json!({
                "reply": "map",
                "ok": true,
                "request_id": map.request_id,
                "prepared": false,
                "unloaded": unloaded,
                "memory": self.memory_snapshot(None),
            });
        }
        if !self.constructions.contains_key(&map.construction) {
            return json!({
                "reply": "map",
                "ok": false,
                "request_id": map.request_id,
                "code": "construction_not_loaded",
                "detail": format!("construction `{}` is not loaded", map.construction),
                "terminal": "refused",
                "origin": "runtime",
            });
        }
        self.touch_lru(&map.construction);
        json!({
            "reply": "map",
            "ok": true,
            "request_id": map.request_id,
            "prepared": false,
            "memory": self.memory_snapshot(None),
        })
    }

    fn on_release(&mut self, release: Release) {
        if release.constructions.is_empty()
            || release.constructions.iter().any(|id| id == "*")
        {
            self.unload_all_constructions();
            self.pinned_host_cache.clear();
            self.construction_fingerprints.clear();
            return;
        }
        for id in release.constructions {
            let fp = self
                .constructions
                .get(&id)
                .map(|c| c.weights_fingerprint.clone())
                .or_else(|| self.construction_fingerprints.get(&id).cloned());
            self.unload_construction(&id);
            self.construction_fingerprints.remove(&id);
            if let Some(fp) = fp {
                let still_referenced = self
                    .constructions
                    .values()
                    .any(|c| c.weights_fingerprint == fp)
                    || self.construction_fingerprints.values().any(|f| f == &fp);
                if !still_referenced {
                    let _ = self.pinned_host_cache.remove(&fp);
                }
            }
        }
    }

    /// Lazily synthesize/materialize (when deferred) and attach the construction's `mmproj` vision
    /// projector (`mtmd_context`) on the first `Invoke` that carries actual visual inputs
    /// (images/videos), updating the resident slot's accounted `vram_bytes` so multi-TE LRU
    /// reflects the attached ViT projector.
    ///
    /// Text-only requests never call this, keeping `mmproj` unsynthesized (`0 ms`, `0 B` disk I/O)
    /// and unloaded (`0 B` mmproj VRAM reservation) on T2I/T2V loads.
    fn ensure_construction_mmproj_attached(&mut self, construction: &str) -> Result<(), String> {
        let (mmproj_path_opt, weights_fp, mmproj_flag, engine_handle) = {
            let Some(loaded) = self.constructions.get(construction) else {
                return Err(format!("construction `{construction}` is not loaded"));
            };
            if loaded.mmproj_attached.load(Ordering::Acquire) {
                return Ok(());
            }
            let resolved_path = if let Some(existing) = loaded.mmproj_path.clone() {
                Some(existing)
            } else {
                match &loaded.mmproj_source {
                    MmprojSource::None => None,
                    MmprojSource::Explicit(p) => Some(p.clone()),
                    MmprojSource::DeferredSynthesized => {
                        #[cfg(feature = "llama")]
                        if !crate::vision::MtmdVisionContext::is_available() {
                            return Err(
                                "cozy-llama was compiled without libmtmd; cannot attach vision projector"
                                    .into(),
                            );
                        }
                        let t_mmproj = Instant::now();
                        let res = ensure_cached_mmproj_with_lora(
                            &loaded.checkpoint,
                            loaded.component.as_deref(),
                            loaded.lora_overlay.as_deref(),
                            &self.root,
                        )
                        .map_err(|err| {
                            format!(
                                "lazy mmproj synthesis failed for construction `{construction}`: {err}"
                            )
                        })?;
                        let synth_ms = t_mmproj.elapsed().as_secs_f64() * 1000.0;
                        tracing::info!(
                            construction = %construction,
                            path = %res.path.display(),
                            cache_hit = res.cache_hit,
                            tensors = res.tensor_count,
                            bytes = res.bytes_on_disk,
                            mmproj_synth_ms = synth_ms,
                            "lazily resolved TensorFS mmproj vision projector on multimodal invoke"
                        );
                        Some(res.path)
                    }
                    MmprojSource::DeferredBundled => {
                        #[cfg(feature = "llama")]
                        if !crate::vision::MtmdVisionContext::is_available() {
                            return Err(
                                "cozy-llama was compiled without libmtmd; cannot attach vision projector"
                                    .into(),
                            );
                        }
                        let t_mmproj = Instant::now();
                        let res = ensure_cached_bundled_mmproj(
                            &loaded.checkpoint,
                            loaded.component.as_deref(),
                            &self.root,
                        )
                        .map_err(|err| {
                            format!(
                                "lazy bundled mmproj materialization failed for construction `{construction}`: {err}"
                            )
                        })?;
                        let synth_ms = t_mmproj.elapsed().as_secs_f64() * 1000.0;
                        tracing::info!(
                            construction = %construction,
                            path = %res.path.display(),
                            cache_hit = res.cache_hit,
                            source = %res.source_label,
                            bytes = res.bytes_on_disk,
                            mmproj_synth_ms = synth_ms,
                            "lazily materialized bundled TensorFS mmproj vision projector on multimodal invoke"
                        );
                        Some(res.path)
                    }
                }
            };
            #[cfg(feature = "llama")]
            let engine_handle = Arc::clone(&loaded.engine);
            #[cfg(not(feature = "llama"))]
            let engine_handle = ();
            (
                resolved_path,
                loaded.weights_fingerprint.clone(),
                Arc::clone(&loaded.mmproj_attached),
                engine_handle,
            )
        };
        let Some(mmproj_path) = mmproj_path_opt else {
            return Ok(());
        };
        if let Some(loaded) = self.constructions.get_mut(construction) {
            loaded.mmproj_path = Some(mmproj_path.clone());
        }
        if let Some(slot) = self.resident_weights.get_mut(&weights_fp) {
            slot.mmproj_path = Some(mmproj_path.clone());
        }
        #[cfg(feature = "llama")]
        let alloc_before = self.allocator.snapshot().live_bytes;
        #[cfg(feature = "llama")]
        {
            let mut engine = engine_handle.lock().unwrap_or_else(|e| e.into_inner());
            engine
                .load_mmproj(&mmproj_path)
                .map_err(|err| format!("lazy mmproj attach failed: {err}"))?;
        }
        #[cfg(not(feature = "llama"))]
        {
            let _ = engine_handle;
            crate::vision::MtmdVisionContext::validate_mmproj_path(&mmproj_path)
                .map_err(|err| format!("lazy mmproj validation failed: {err}"))?;
        }
        let file_bytes = fs::metadata(&mmproj_path).map_or(0, |m| m.len());
        #[cfg(feature = "llama")]
        let added_vram = {
            let alloc_delta = self
                .allocator
                .snapshot()
                .live_bytes
                .saturating_sub(alloc_before);
            if alloc_delta > 0 {
                alloc_delta
            } else {
                file_bytes
            }
        };
        #[cfg(not(feature = "llama"))]
        let added_vram = file_bytes;
        if let Some(slot) = self.resident_weights.get_mut(&weights_fp) {
            slot.vram_bytes = slot.vram_bytes.saturating_add(added_vram);
        }
        mmproj_flag.store(true, Ordering::Release);
        Ok(())
    }

    fn on_invoke<W: Write>(&mut self, invoke: Invoke, writer: &mut W) -> io::Result<Value> {
        let Some((prepared_construction, req)) = self.prepared.remove(&invoke.request_id) else {
            return Ok(invoke_failure(
                &invoke.request_id,
                "refused",
                "request",
                "request_not_prepared",
                "invoke arrived without a matching prepare_request",
            ));
        };
        if prepared_construction != invoke.construction {
            return Ok(invoke_failure(
                &invoke.request_id,
                "refused",
                "request",
                "construction_mismatch",
                "invoke construction differs from prepare_request",
            ));
        }
        if !self.constructions.contains_key(&invoke.construction) {
            return Ok(invoke_failure(
                &invoke.request_id,
                "refused",
                "runtime",
                "construction_not_loaded",
                format!("construction `{}` is not loaded", invoke.construction),
            ));
        }
        self.touch_lru(&invoke.construction);

        let cancel_flag = acquire_cancel_flag(&self.canceled, &invoke.request_id);

        match req {
            PreparedRequest::Generate(gen_req) => {
                if gen_req
                    .multimodal
                    .as_ref()
                    .is_some_and(|m| m.raw_visual_count() > 0)
                    && let Err(err) = self.ensure_construction_mmproj_attached(&invoke.construction)
                {
                    clear_cancel_flag(&self.canceled, &invoke.request_id);
                    return Ok(invoke_failure(
                        &invoke.request_id,
                        "failed",
                        "runtime",
                        "mmproj_attach_failed",
                        err,
                    ));
                }

                #[cfg(test)]
                if let Some(mut hook) = self.test_invoke_hook.take() {
                    let alloc_at_start = self.allocator.snapshot().live_bytes;
                    let request_id = invoke.request_id.clone();
                    let mut emit =
                        |delta: &str| send_text_delta(writer, &request_id, "text", 0, delta);
                    let res = hook(&gen_req, &cancel_flag, &mut emit);
                    self.test_invoke_hook = Some(hook);
                    clear_cancel_flag(&self.canceled, &invoke.request_id);
                    let output = res?;
                    return self.finish_invoke_reply(
                        &invoke,
                        alloc_at_start,
                        &output,
                        gen_req.schema.as_ref(),
                    );
                }

                #[cfg(not(feature = "llama"))]
                {
                    let _ = (gen_req, writer, cancel_flag);
                    clear_cancel_flag(&self.canceled, &invoke.request_id);
                    Ok(invoke_failure(
                        &invoke.request_id,
                        "failed",
                        "runtime",
                        "llama_backend_unavailable",
                        "cozy-llama binary was compiled without `--features llama`",
                    ))
                }

                #[cfg(feature = "llama")]
                {
                    let alloc_at_start = self.allocator.snapshot().live_bytes;
                    let request_id = invoke.request_id.clone();
                    let (engine_handle, weights_fp) = {
                        let c = self
                            .constructions
                            .get(&invoke.construction)
                            .expect("construction presence verified above");
                        (Arc::clone(&c.engine), c.weights_fingerprint.clone())
                    };
                    let gen_result = {
                        let mut engine =
                            engine_handle.lock().unwrap_or_else(|e| e.into_inner());
                        engine.generate(&gen_req, Some(&cancel_flag), |delta| {
                            send_text_delta(writer, &request_id, "text", 0, delta)
                        })
                    };
                    self.sync_resident_slot_vram(&weights_fp, alloc_at_start);
                    let was_cancelled = cancel_flag.load(Ordering::Acquire);
                    clear_cancel_flag(&self.canceled, &invoke.request_id);

                    let output = match gen_result {
                        Ok(out) => out,
                        Err(crate::engine::EngineError::StreamIo(io_err)) => return Err(io_err),
                        Err(err) => {
                            if was_cancelled || cancel_flag.load(Ordering::Acquire) {
                                return Ok(invoke_failure(
                                    &invoke.request_id,
                                    "canceled",
                                    "request",
                                    "canceled",
                                    "generation canceled",
                                ));
                            }
                            return Ok(invoke_failure(
                                &invoke.request_id,
                                "failed",
                                "runtime",
                                "llama_generate_failed",
                                err.to_string(),
                            ));
                        }
                    };

                    self.finish_invoke_reply(
                        &invoke,
                        alloc_at_start,
                        &output,
                        gen_req.schema.as_ref(),
                    )
                }
            }
            PreparedRequest::EncodeHiddenStates(hs_req) => {
                if hs_req
                    .multimodal
                    .as_ref()
                    .is_some_and(|m| m.raw_visual_count() > 0)
                    && let Err(err) = self.ensure_construction_mmproj_attached(&invoke.construction)
                {
                    clear_cancel_flag(&self.canceled, &invoke.request_id);
                    return Ok(invoke_failure(
                        &invoke.request_id,
                        "failed",
                        "runtime",
                        "mmproj_attach_failed",
                        err,
                    ));
                }

                #[cfg(test)]
                if let Some(mut hook) = self.test_hidden_state_hook.take() {
                    let alloc_at_start = self.allocator.snapshot().live_bytes;
                    let res = hook(&hs_req, &cancel_flag);
                    self.test_hidden_state_hook = Some(hook);
                    let was_cancelled = cancel_flag.load(Ordering::Acquire);
                    clear_cancel_flag(&self.canceled, &invoke.request_id);
                    let output = match res {
                        Ok(out) => out,
                        Err(err) => {
                            if was_cancelled || cancel_flag.load(Ordering::Acquire) {
                                return Ok(invoke_failure(
                                    &invoke.request_id,
                                    "canceled",
                                    "request",
                                    "canceled",
                                    "hidden-state extraction canceled",
                                ));
                            }
                            return Ok(invoke_failure(
                                &invoke.request_id,
                                "failed",
                                "runtime",
                                "llama_hidden_state_failed",
                                err.to_string(),
                            ));
                        }
                    };
                    return self.finish_hidden_state_reply(
                        &invoke,
                        alloc_at_start,
                        &hs_req.spec,
                        &output,
                    );
                }

                #[cfg(not(feature = "llama"))]
                {
                    let _ = (hs_req, writer, cancel_flag);
                    clear_cancel_flag(&self.canceled, &invoke.request_id);
                    Ok(invoke_failure(
                        &invoke.request_id,
                        "failed",
                        "runtime",
                        "llama_backend_unavailable",
                        "cozy-llama binary was compiled without `--features llama`",
                    ))
                }

                #[cfg(feature = "llama")]
                {
                    let alloc_at_start = self.allocator.snapshot().live_bytes;
                    let (engine_handle, weights_fp) = {
                        let c = self
                            .constructions
                            .get(&invoke.construction)
                            .expect("construction presence verified above");
                        (Arc::clone(&c.engine), c.weights_fingerprint.clone())
                    };
                    let hs_result = {
                        let mut engine =
                            engine_handle.lock().unwrap_or_else(|e| e.into_inner());
                        engine.extract_hidden_states(
                            &hs_req.prompt,
                            &hs_req.spec,
                            hs_req.multimodal.as_ref(),
                            Some(&cancel_flag),
                        )
                    };
                    self.sync_resident_slot_vram(&weights_fp, alloc_at_start);
                    let was_cancelled = cancel_flag.load(Ordering::Acquire);
                    clear_cancel_flag(&self.canceled, &invoke.request_id);

                    let output = match hs_result {
                        Ok(out) => out,
                        Err(err) => {
                            if was_cancelled || cancel_flag.load(Ordering::Acquire) {
                                return Ok(invoke_failure(
                                    &invoke.request_id,
                                    "canceled",
                                    "request",
                                    "canceled",
                                    "hidden-state extraction canceled",
                                ));
                            }
                            return Ok(invoke_failure(
                                &invoke.request_id,
                                "failed",
                                "runtime",
                                "llama_hidden_state_failed",
                                err.to_string(),
                            ));
                        }
                    };

                    self.finish_hidden_state_reply(&invoke, alloc_at_start, &hs_req.spec, &output)
                }
            }
            PreparedRequest::QwenVlm(vlm_req) => {
                let (arch, h3_pe, checkpoint_system) = match self.constructions.get(&invoke.construction) {
                    Some(c) if vlm_req.system.trim().is_empty() => {
                        if let Some(a) = read_checkpoint_h3_image_pe_assets(&c.checkpoint) {
                            (c.plan.architecture(), Some(a), None)
                        } else {
                            (c.plan.architecture(), None, read_checkpoint_default_system_prompt(&c.checkpoint))
                        }
                    }
                    Some(c) => (c.plan.architecture(), None, None),
                    None => (None, None, None),
                };
                let prompt_defaults = if let Some(ref a) = h3_pe {
                    tracing::info!(construction = %invoke.construction, "applied checkpoint embedded MiniMax-H3-Image-PE prompt assets");
                    CheckpointPromptDefaults::H3ImagePe(a)
                } else if let Some(sys) = checkpoint_system.as_deref() {
                    tracing::info!(construction = %invoke.construction, system_bytes = sys.len(), "applied checkpoint embedded system_prompt.txt for Qwen VLM invoke");
                    CheckpointPromptDefaults::SystemPrompt(sys)
                } else {
                    CheckpointPromptDefaults::None
                };
                let turn_requests = match vlm_req.materialize_turns_for_arch_and_defaults(
                    &invoke.inputs,
                    None,
                    invoke.scratch.as_deref(),
                    Some(&cancel_flag),
                    arch,
                    prompt_defaults,
                ) {
                    Ok(reqs) => reqs,
                    Err(detail) => {
                        let was_cancelled = cancel_flag.load(Ordering::Acquire);
                        clear_cancel_flag(&self.canceled, &invoke.request_id);
                        if was_cancelled {
                            return Ok(invoke_failure(
                                &invoke.request_id,
                                "canceled",
                                "request",
                                "canceled",
                                detail,
                            ));
                        }
                        let code = if detail.contains(executor_api::INPUT_NOT_STAGED_CODE) {
                            executor_api::INPUT_NOT_STAGED_CODE
                        } else {
                            "invalid_request"
                        };
                        return Ok(invoke_failure(
                            &invoke.request_id,
                            "refused",
                            "request",
                            code,
                            detail,
                        ));
                    }
                };

                if turn_requests.iter().any(|g| {
                    g.multimodal
                        .as_ref()
                        .is_some_and(|m| m.raw_visual_count() > 0)
                }) && let Err(err) = self.ensure_construction_mmproj_attached(&invoke.construction)
                {
                    clear_cancel_flag(&self.canceled, &invoke.request_id);
                    return Ok(invoke_failure(
                        &invoke.request_id,
                        "failed",
                        "runtime",
                        "mmproj_attach_failed",
                        err,
                    ));
                }

                #[cfg(test)]
                if let Some(mut hook) = self.test_invoke_hook.take() {
                    let alloc_at_start = self.allocator.snapshot().live_bytes;
                    let request_id = invoke.request_id.clone();
                    let mut outputs = Vec::with_capacity(turn_requests.len());
                    let mut hook_err: Option<io::Error> = None;
                    for (turn_idx, gen_req) in turn_requests.iter().enumerate() {
                        if cancel_flag.load(Ordering::Acquire) {
                            break;
                        }
                        let (delta_field, delta_index) = match vlm_req.response_kind {
                            QwenVlmResponseKind::AskTexts => ("texts", (turn_idx + 1) as u32),
                            QwenVlmResponseKind::SingleText => ("text", 0u32),
                        };
                        let mut filter = ThinkStreamFilter::new(vlm_req.thinking);
                        let hook_res = {
                            let mut emit = |delta: &str| {
                                let out_chunk = filter.push(delta);
                                if out_chunk.is_empty() {
                                    Ok(())
                                } else {
                                    send_text_delta(
                                        writer,
                                        &request_id,
                                        delta_field,
                                        delta_index,
                                        &out_chunk,
                                    )
                                }
                            };
                            hook(gen_req, &cancel_flag, &mut emit)
                        };
                        match hook_res {
                            Ok(out) => {
                                let tail = filter.finish();
                                if !tail.is_empty()
                                    && let Err(err) = send_text_delta(
                                        writer,
                                        &request_id,
                                        delta_field,
                                        delta_index,
                                        &tail,
                                    )
                                {
                                    hook_err = Some(err);
                                    break;
                                }
                                let cancelled = out.stats.finish_reason == "cancelled";
                                outputs.push(out);
                                if cancelled {
                                    break;
                                }
                            }
                            Err(err) => {
                                hook_err = Some(err);
                                break;
                            }
                        }
                    }
                    self.test_invoke_hook = Some(hook);
                    clear_cancel_flag(&self.canceled, &invoke.request_id);
                    if let Some(err) = hook_err {
                        return Err(err);
                    }
                    return self.finish_qwen_vlm_reply(
                        &invoke,
                        alloc_at_start,
                        &vlm_req,
                        &outputs,
                    );
                }

                #[cfg(not(feature = "llama"))]
                {
                    let _ = (turn_requests, writer, cancel_flag);
                    clear_cancel_flag(&self.canceled, &invoke.request_id);
                    Ok(invoke_failure(
                        &invoke.request_id,
                        "failed",
                        "runtime",
                        "llama_backend_unavailable",
                        "cozy-llama binary was compiled without `--features llama`",
                    ))
                }

                #[cfg(feature = "llama")]
                {
                    let alloc_at_start = self.allocator.snapshot().live_bytes;
                    let request_id = invoke.request_id.clone();
                    let (engine_handle, weights_fp) = {
                        let c = self
                            .constructions
                            .get(&invoke.construction)
                            .expect("construction presence verified above");
                        (Arc::clone(&c.engine), c.weights_fingerprint.clone())
                    };
                    let mut outputs = Vec::with_capacity(turn_requests.len());
                    let mut gen_failure: Option<EngineError> = None;
                    {
                        let mut engine = engine_handle.lock().unwrap_or_else(|e| e.into_inner());
                        for (turn_idx, gen_req) in turn_requests.iter().enumerate() {
                            if cancel_flag.load(Ordering::Acquire) {
                                break;
                            }
                            let (delta_field, delta_index) = match vlm_req.response_kind {
                                QwenVlmResponseKind::AskTexts => ("texts", (turn_idx + 1) as u32),
                                QwenVlmResponseKind::SingleText => ("text", 0u32),
                            };
                            let mut filter = ThinkStreamFilter::new(vlm_req.thinking);
                            let gen_res = engine.generate(gen_req, Some(&cancel_flag), |delta| {
                                let out_chunk = filter.push(delta);
                                if out_chunk.is_empty() {
                                    Ok(())
                                } else {
                                    send_text_delta(
                                        writer,
                                        &request_id,
                                        delta_field,
                                        delta_index,
                                        &out_chunk,
                                    )
                                }
                            });
                            match gen_res {
                                Ok(out) => {
                                    let tail = filter.finish();
                                    if !tail.is_empty()
                                        && let Err(io_err) = send_text_delta(
                                            writer,
                                            &request_id,
                                            delta_field,
                                            delta_index,
                                            &tail,
                                        )
                                    {
                                        gen_failure = Some(EngineError::StreamIo(io_err));
                                        break;
                                    }
                                    let cancelled = out.stats.finish_reason == "cancelled";
                                    outputs.push(out);
                                    if cancelled {
                                        break;
                                    }
                                }
                                Err(err) => {
                                    gen_failure = Some(err);
                                    break;
                                }
                            }
                        }
                    }
                    self.sync_resident_slot_vram(&weights_fp, alloc_at_start);
                    clear_cancel_flag(&self.canceled, &invoke.request_id);

                    if let Some(err) = gen_failure {
                        return match err {
                            crate::engine::EngineError::StreamIo(io_err) => Err(io_err),
                            other => Ok(invoke_failure(
                                &invoke.request_id,
                                "failed",
                                "runtime",
                                "llama_generate_failed",
                                other.to_string(),
                            )),
                        };
                    }

                    self.finish_qwen_vlm_reply(&invoke, alloc_at_start, &vlm_req, &outputs)
                }
            }
        }
    }

    #[cfg(any(feature = "llama", test))]
    fn finish_hidden_state_reply(
        &self,
        invoke: &Invoke,
        alloc_at_start: u64,
        spec: &HiddenStateSpec,
        output: &HiddenStateOutput,
    ) -> io::Result<Value> {
        let base_name = match spec.resolved_filename() {
            Ok(name) => name,
            Err(err) => {
                return Ok(invoke_failure(
                    &invoke.request_id,
                    "refused",
                    "request",
                    "invalid_spool_path",
                    err.to_string(),
                ));
            }
        };

        // Encode once (or borrow raw `.bin` bytes), check `invoke.max_output_bytes` BEFORE writing
        // any artifact bytes to disk, and write the already-encoded bytes directly to spool.
        let encoded_bytes: std::borrow::Cow<'_, [u8]> = match spec.format {
            HiddenStateSpoolFormat::Safetensors => match encode_hidden_states_safetensors(output) {
                Ok(b) => std::borrow::Cow::Owned(b),
                Err(err) => {
                    return Ok(invoke_failure(
                        &invoke.request_id,
                        "failed",
                        "runtime",
                        "spool_encode_failed",
                        err.to_string(),
                    ));
                }
            },
            HiddenStateSpoolFormat::Bin => match output.bytes() {
                Some(b) => std::borrow::Cow::Borrowed(b),
                None => {
                    return Ok(invoke_failure(
                        &invoke.request_id,
                        "failed",
                        "runtime",
                        "spool_encode_failed",
                        "hidden_states output has no in-memory bytes to write",
                    ));
                }
            },
        };
        let encoded_len = encoded_bytes.len() as u64;
        if invoke.max_output_bytes > 0 && encoded_len > invoke.max_output_bytes {
            return Ok(invoke_failure(
                &invoke.request_id,
                "failed",
                "runtime",
                "output_too_large",
                format!(
                    "encoded hidden-state bytes ({encoded_len}) exceed max_output_bytes ({})",
                    invoke.max_output_bytes
                ),
            ));
        }

        // Exact Engine spool naming convention (`crates/engine/src/device_executor.rs::spool_name`):
        // `attempt:<request_id>/tensor/<name>` -> `<spool>/tensor-<name>`.
        let asset_ref = format!("attempt:{}/tensor/{base_name}", invoke.request_id);
        let spool_filename = format!("tensor-{base_name}");
        let media_type = match spec.format {
            HiddenStateSpoolFormat::Safetensors => "application/x-safetensors",
            HiddenStateSpoolFormat::Bin => "application/octet-stream",
        };

        let receipt = match write_encoded_hidden_states_to_spool(
            &invoke.spool,
            &spool_filename,
            spec.format,
            &encoded_bytes,
        ) {
            Ok(r) => r,
            Err(err) => {
                return Ok(invoke_failure(
                    &invoke.request_id,
                    "failed",
                    "runtime",
                    "spool_write_failed",
                    err.to_string(),
                ));
            }
        };

        let mut doc = json!({
            "mode": "encode_hidden_states",
            "shape": [output.shape[0], output.shape[1]],
            "dtype": output.dtype.as_str(),
            "captured_layers": output.captured_layers,
            "token_tags": output.token_tags,
            "artifact": {
                "asset_ref": asset_ref,
                "filename": receipt.filename,
                "format": receipt.format.as_str(),
                "media_type": media_type,
                "digest": receipt.digest,
                "length": receipt.length,
            },
            "usage": {
                "prompt_tokens": output.stats.prompt_tokens,
                "vision_tokens": output.stats.vision_tokens,
                "text_tokens": output.stats.text_tokens,
            },
            "timing": {
                "encode_ms": output.stats.encode_ms,
            },
        });
        if let Some(map) = doc.as_object_mut() {
            if let Some(ref mask) = output.attention_mask {
                map.insert("attention_mask".into(), json!(mask));
            }
            if let Some(ref imask) = output.image_pad_mask {
                map.insert("image_pad_mask".into(), json!(imask));
            }
        }
        let (digest, length) = write_result_document(&invoke.spool, &doc)?;

        let outputs = vec![Output {
            output_id: "hidden_states".into(),
            asset_ref,
            kind: "tensor".into(),
            media_type: media_type.into(),
            size_bytes: Some(receipt.length),
        }];

        let snap = self.allocator.snapshot();
        let memory = self.memory_snapshot(output.stats.memory_breakdown.as_ref());

        let metrics = Metrics {
            handler_ms: Some(output.stats.encode_ms),
            peak_vram_bytes: Some(snap.peak_bytes as i64),
            allocated_at_start_bytes: Some(alloc_at_start as i64),
            working_peak_vram_bytes: Some(snap.peak_bytes as i64),
            rss_at_end_bytes: peak_host_rss_bytes().map(|b| b as i64),
            gpu_count: Some(u32::from(self.engine_config.n_gpu_layers != 0)),
            ..Metrics::default()
        };

        Ok(json!({
            "reply": "invoke",
            "ok": true,
            "request_id": invoke.request_id,
            "quiescent": true,
            "outcome": {
                "terminal": "succeeded",
            },
            "result_ref": {
                "digest": digest,
                "length": length,
            },
            "outputs": outputs,
            "max_output_bytes": (invoke.max_output_bytes > 0).then_some(invoke.max_output_bytes),
            "metrics": metrics,
            "memory": memory,
        }))
    }

    #[cfg(any(feature = "llama", test))]
    fn finish_invoke_reply(
        &self,
        invoke: &Invoke,
        alloc_at_start: u64,
        output: &GenerationOutput,
        schema: Option<&Value>,
    ) -> io::Result<Value> {
        let parsed_json = if output.stats.finish_reason != "cancelled"
            && let Some(schema) = schema
        {
            match crate::json_schema::parse_and_validate_json(&output.text, schema) {
                Ok(parsed) => Some(parsed),
                Err(err) => {
                    return Ok(invoke_failure(
                        &invoke.request_id,
                        "failed",
                        "runtime",
                        "schema_validation_failed",
                        err.to_string(),
                    ));
                }
            }
        } else {
            None
        };
        let mut doc = json!({
            "text": output.text,
            "finish_reason": output.stats.finish_reason,
            "usage": {
                "prompt_tokens": output.stats.prompt_tokens,
                "completion_tokens": output.stats.generated_tokens,
                "total_tokens": output.stats.prompt_tokens + output.stats.generated_tokens,
            },
            "timing": {
                "ttft_ms": output.stats.ttft_ms,
                "prefill_ms": output.stats.prefill_ms,
                "decode_ms": output.stats.decode_ms,
                "total_ms": output.stats.total_ms,
                "prompt_tok_per_s": output.stats.prompt_tok_per_s,
                "decode_tok_per_s": output.stats.decode_tok_per_s,
            },
        });
        if let (Some(parsed), Some(map)) = (parsed_json, doc.as_object_mut()) {
            map.insert("json".into(), parsed);
        }
        let (digest, length) = write_result_document(&invoke.spool, &doc)?;

        let snap = self.allocator.snapshot();
        let memory = self.memory_snapshot(output.stats.memory_breakdown.as_ref());

        let metrics = Metrics {
            handler_ms: Some(output.stats.total_ms),
            peak_vram_bytes: Some(snap.peak_bytes as i64),
            allocated_at_start_bytes: Some(alloc_at_start as i64),
            working_peak_vram_bytes: Some(snap.peak_bytes as i64),
            rss_at_end_bytes: peak_host_rss_bytes().map(|b| b as i64),
            gpu_count: Some(u32::from(self.engine_config.n_gpu_layers != 0)),
            ..Metrics::default()
        };

        let outcome = if output.stats.finish_reason == "cancelled" {
            json!({
                "terminal": "canceled",
                "origin": "request",
                "code": "canceled",
                "message": "request canceled",
            })
        } else {
            json!({
                "terminal": "succeeded",
            })
        };

        Ok(json!({
            "reply": "invoke",
            "ok": true,
            "request_id": invoke.request_id,
            "quiescent": true,
            "outcome": outcome,
            "result_ref": {
                "digest": digest,
                "length": length,
            },
            "metrics": metrics,
            "memory": memory,
        }))
    }

    #[cfg(any(feature = "llama", test))]
    fn finish_qwen_vlm_reply(
        &self,
        invoke: &Invoke,
        alloc_at_start: u64,
        vlm_req: &QwenVlmRequest,
        outputs: &[GenerationOutput],
    ) -> io::Result<Value> {
        let mut texts: Vec<String> = outputs
            .iter()
            .map(|o| vlm_req.postprocess_output(&o.text))
            .collect();
        let cancelled = outputs.len() < vlm_req.turns.len()
            || outputs
                .iter()
                .any(|o| o.stats.finish_reason == "cancelled");
        let prompt_tokens: u32 = outputs.iter().map(|o| o.stats.prompt_tokens).sum();
        let generated_tokens: u32 = outputs.iter().map(|o| o.stats.generated_tokens).sum();
        let prefill_ms: f64 = outputs.iter().map(|o| o.stats.prefill_ms).sum();
        let decode_ms: f64 = outputs.iter().map(|o| o.stats.decode_ms).sum();
        let total_ms: f64 = outputs.iter().map(|o| o.stats.total_ms).sum();
        let ttft_ms = outputs.first().map_or(0.0, |o| o.stats.ttft_ms);
        let finish_reason = if cancelled {
            "cancelled".to_owned()
        } else {
            outputs
                .last()
                .map(|o| o.stats.finish_reason.clone())
                .unwrap_or_else(|| "stop".to_owned())
        };
        let prompt_tok_per_s = if prefill_ms > 0.0 {
            prompt_tokens as f64 / (prefill_ms / 1000.0)
        } else {
            0.0
        };
        let decode_tok_per_s = if decode_ms > 0.0 {
            generated_tokens as f64 / (decode_ms / 1000.0)
        } else {
            0.0
        };

        let parsed_jsons = if !cancelled
            && let Some(schema) = vlm_req.schema.as_ref()
        {
            let mut validated = Vec::with_capacity(texts.len());
            for (idx, text) in texts.iter().enumerate() {
                match crate::json_schema::parse_and_validate_json(text, schema) {
                    Ok(parsed) => validated.push(parsed),
                    Err(err) => {
                        return Ok(invoke_failure(
                            &invoke.request_id,
                            "failed",
                            "runtime",
                            "schema_validation_failed",
                            format!("turn {idx}: {err}"),
                        ));
                    }
                }
            }
            Some(validated)
        } else {
            None
        };

        let mut doc = match vlm_req.response_kind {
            QwenVlmResponseKind::AskTexts => json!({
                "texts": texts,
            }),
            QwenVlmResponseKind::SingleText => json!({
                "text": texts.drain(..).next().unwrap_or_default(),
            }),
        };
        if let Some(map) = doc.as_object_mut() {
            if let Some(validated) = parsed_jsons {
                match vlm_req.response_kind {
                    QwenVlmResponseKind::AskTexts => {
                        if validated.len() == 1 {
                            map.insert("json".into(), validated[0].clone());
                        }
                        map.insert("jsons".into(), Value::Array(validated));
                    }
                    QwenVlmResponseKind::SingleText => {
                        if let Some(first) = validated.into_iter().next() {
                            map.insert("json".into(), first);
                        }
                    }
                }
            }
            map.insert("finish_reason".into(), json!(finish_reason));
            map.insert(
                "usage".into(),
                json!({
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": generated_tokens,
                    "total_tokens": prompt_tokens + generated_tokens,
                }),
            );
            map.insert(
                "timing".into(),
                json!({
                    "ttft_ms": ttft_ms,
                    "prefill_ms": prefill_ms,
                    "decode_ms": decode_ms,
                    "total_ms": total_ms,
                    "prompt_tok_per_s": prompt_tok_per_s,
                    "decode_tok_per_s": decode_tok_per_s,
                }),
            );
        }
        let (digest, length) = write_result_document(&invoke.spool, &doc)?;

        let snap = self.allocator.snapshot();
        let last_breakdown = outputs
            .iter()
            .rev()
            .find_map(|o| o.stats.memory_breakdown.as_ref());
        let memory = self.memory_snapshot(last_breakdown);

        let metrics = Metrics {
            handler_ms: Some(total_ms),
            peak_vram_bytes: Some(snap.peak_bytes as i64),
            allocated_at_start_bytes: Some(alloc_at_start as i64),
            working_peak_vram_bytes: Some(snap.peak_bytes as i64),
            rss_at_end_bytes: peak_host_rss_bytes().map(|b| b as i64),
            gpu_count: Some(u32::from(self.engine_config.n_gpu_layers != 0)),
            ..Metrics::default()
        };

        let outcome = if cancelled {
            json!({
                "terminal": "canceled",
                "origin": "request",
                "code": "canceled",
                "message": "request canceled",
            })
        } else {
            json!({
                "terminal": "succeeded",
            })
        };

        Ok(json!({
            "reply": "invoke",
            "ok": true,
            "request_id": invoke.request_id,
            "quiescent": true,
            "outcome": outcome,
            "result_ref": {
                "digest": digest,
                "length": length,
            },
            "metrics": metrics,
            "memory": memory,
        }))
    }
}

impl Drop for ExecutorServer {
    fn drop(&mut self) {
        if let Err(err) = self.shutdown() {
            tracing::error!("cozy-llama shutdown error: {err}");
        }
    }
}

/// Serve one client connection against a shared `Arc<Mutex<ExecutorServer>>` with a dedicated
/// reader thread so `Command::Cancel` and client-disconnect EOF interrupt an active `Invoke`
/// lock-free (without locking `server` at connection startup) and `Request::ModelNeed` routes
/// through the active client connection.
fn serve_shared_client_ipc(
    server: Arc<Mutex<ExecutorServer>>,
    cancel_reg: Arc<Mutex<HashMap<String, Arc<AtomicBool>>>>,
    session_id: u64,
    stream: LocalStream,
) -> io::Result<()> {
    enum ReaderMsg {
        Command(Command),
        InvalidCommand(String),
        Eof,
        IoError(io::Error),
    }

    let mut reader = stream.try_clone()?;
    let shutdown_handle = stream.try_clone().ok();
    let mut shared_writer = SharedWriter::new(stream);
    let demux = Arc::new(AnswerDemux::new());
    let ipc_fetcher: Arc<dyn ObjectFetcher> = Arc::new(IpcObjectFetcher::new(
        shared_writer.frame_sink(),
        Arc::clone(&demux),
    ));

    let owned_requests: Arc<Mutex<HashSet<String>>> = Arc::new(Mutex::new(HashSet::new()));
    let reader_owned = Arc::clone(&owned_requests);
    let reader_cancel_reg = Arc::clone(&cancel_reg);
    let (tx, rx) = mpsc::channel::<ReaderMsg>();
    let reader_demux = Arc::clone(&demux);
    let reader_handle = std::thread::Builder::new()
        .name("cozy-llama-shared-reader".into())
        .spawn(move || {
            loop {
                match read_frame(&mut reader) {
                    Ok(None) => {
                        cancel_owned_requests(&reader_cancel_reg, &reader_owned);
                        reader_demux.close();
                        let _ = tx.send(ReaderMsg::Eof);
                        break;
                    }
                    Ok(Some(raw)) => {
                        if let Ok(val) = serde_json::from_slice::<Value>(&raw)
                            && val.get("event").and_then(Value::as_str) == Some("answer")
                            && let Ok(answer) = serde_json::from_value::<Answer>(val)
                        {
                            reader_demux.deliver(answer);
                            continue;
                        }
                        match Command::decode(&raw) {
                            Ok(Command::Cancel(cancel)) => {
                                mark_cancelled(&reader_cancel_reg, &cancel.request_id);
                                if tx.send(ReaderMsg::Command(Command::Cancel(cancel))).is_err() {
                                    break;
                                }
                            }
                            Ok(cmd) => {
                                if let Command::Invoke(ref invoke) = cmd {
                                    reader_owned
                                        .lock()
                                        .unwrap_or_else(|e| e.into_inner())
                                        .insert(invoke.request_id.clone());
                                }
                                if tx.send(ReaderMsg::Command(cmd)).is_err() {
                                    break;
                                }
                            }
                            Err(err) => {
                                if tx.send(ReaderMsg::InvalidCommand(err)).is_err() {
                                    break;
                                }
                            }
                        }
                    }
                    Err(err) => {
                        cancel_owned_requests(&reader_cancel_reg, &reader_owned);
                        reader_demux.close();
                        let _ = tx.send(ReaderMsg::IoError(err));
                        break;
                    }
                }
            }
            cancel_owned_requests(&reader_cancel_reg, &reader_owned);
            reader_demux.close();
        })?;

    let mut conn_prepared: HashSet<String> = HashSet::new();
    let mut result = Ok(());
    while let Ok(msg) = rx.recv() {
        match msg {
            ReaderMsg::Command(cmd) => {
                let prepared_id = match &cmd {
                    Command::PrepareRequest(req) => Some(req.request_id.clone()),
                    _ => None,
                };
                let consumed_id = match &cmd {
                    Command::Invoke(inv) => Some(inv.request_id.clone()),
                    Command::Cancel(cancel) => Some(cancel.request_id.clone()),
                    _ => None,
                };
                let invoke_id = match &cmd {
                    Command::Invoke(inv) => Some(inv.request_id.clone()),
                    _ => None,
                };
                let reply_res = {
                    let mut guard = server.lock().unwrap_or_else(|e| e.into_inner());
                    let _fetcher_guard = guard.active_fetcher.scoped(Arc::clone(&ipc_fetcher));
                    guard.handle_for_session(Some(session_id), cmd, &mut shared_writer)
                };
                if let Some(req_id) = consumed_id {
                    conn_prepared.remove(&req_id);
                }
                if let Some(req_id) = invoke_id {
                    finish_owned_request(&cancel_reg, &owned_requests, &req_id);
                }
                match reply_res {
                    Ok(Some(reply)) => {
                        if let Some(req_id) = prepared_id
                            && reply.get("ok").and_then(Value::as_bool) == Some(true)
                        {
                            conn_prepared.insert(req_id);
                        }
                        if let Err(err) = write_frame(&mut shared_writer, &reply) {
                            result = Err(err);
                            break;
                        }
                    }
                    Ok(None) => {}
                    Err(err) => {
                        result = Err(err);
                        break;
                    }
                }
            }
            ReaderMsg::InvalidCommand(err) => {
                if let Err(io_err) = write_frame(&mut shared_writer, &invalid_command_reply(err)) {
                    result = Err(io_err);
                    break;
                }
            }
            ReaderMsg::Eof => break,
            ReaderMsg::IoError(err) => {
                result = Err(err);
                break;
            }
        }
    }
    demux.close();
    drop(rx);
    if result.is_err()
        && let Some(handle) = shutdown_handle
    {
        let _ = handle.shutdown(std::net::Shutdown::Both);
    }
    let _ = reader_handle.join();
    clear_owned_requests(&cancel_reg, &owned_requests);
    {
        let mut guard = server.lock().unwrap_or_else(|e| e.into_inner());
        guard.end_session(session_id, &conn_prepared);
    }
    result
}

/// Emit one streaming text delta frame (`executor_api::Event::Progress`, `kind: "text"`).
pub fn send_text_delta<W: Write>(
    writer: &mut W,
    request_id: &str,
    output: &str,
    index: u32,
    delta: &str,
) -> io::Result<()> {
    write_frame(
        writer,
        &json!({
            "event": "progress",
            "request_id": request_id,
            "kind": "text",
            "text": {
                "output": output,
                "index": index,
                "delta": delta,
            }
        }),
    )
}

/// Write the canonical result JSON to `<spool>/result.canonical` (validated against traversal
/// and symlinks with atomic `O_NOFOLLOW` open) and return `(sha256:<hex>, len)`.
pub fn write_result_document(spool: &Path, doc: &Value) -> io::Result<(String, u64)> {
    let path = resolve_safe_spool_path(spool, RESULT_DOCUMENT)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e.to_string()))?;
    let bytes = serde_json::to_vec(doc)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
    write_file_no_symlink(&path, &bytes)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e.to_string()))?;
    let digest = format!("sha256:{}", hex_digest(&bytes));
    Ok((digest, bytes.len() as u64))
}

struct OpenedBinding {
    label: String,
    store_path: PathBuf,
    checkpoint: Checkpoint,
    component: Option<String>,
}

impl OpenedBinding {
    fn store_path<'a>(binding: &'a executor_api::Binding, fallback: &'a Path) -> &'a Path {
        if binding.store.is_empty() { fallback } else { Path::new(&binding.store) }
    }

    fn open(
        binding: &executor_api::Binding,
        role: &str,
        fallback_store: &Path,
        active_fetcher: &Arc<SwappableObjectFetcher>,
    ) -> std::result::Result<Self, Value> {
        if binding.snapshot.is_empty() && binding.view.is_none() {
            return Err(refusal(
                "load",
                "invalid_load",
                format!("{role} binding has neither snapshot digest nor inline view"),
            ));
        }
        let label = describe_binding_label(binding);
        let store_path = Self::store_path(binding, fallback_store).to_path_buf();
        let store = ReadOnlyStore::open(&store_path).map_err(|err| {
            refusal(
                "load",
                "store_open_failed",
                format!(
                    "failed to open TensorFS store {:?} for {role} {label}: {err}",
                    store_path.display()
                ),
            )
        })?;
        let checkpoint = open_binding_checkpoint(&store, binding)
            .map(|ck| ck.with_fetcher(Arc::clone(active_fetcher) as Arc<dyn ObjectFetcher>))
            .map_err(|err| {
                refusal(
                    "load",
                    "checkpoint_open_failed",
                    format!("failed to open checkpoint for {role} {label}: {err}"),
                )
            })?;
        let component = Self::select_component(&checkpoint, binding);
        Ok(Self { label, store_path, checkpoint, component })
    }

    fn select_component(checkpoint: &Checkpoint, binding: &executor_api::Binding) -> Option<String> {
        let has_weights = |name: &str| {
            checkpoint.component(name).is_ok_and(|c| {
                !c.tensors.is_empty()
                    || c.assets.keys().any(|k| {
                        let lower = k.to_ascii_lowercase();
                        lower.ends_with(".gguf") || lower.ends_with(".gguf.json")
                    })
            })
        };
        binding
            .components
            .iter()
            .find(|name| has_weights(name))
            .cloned()
            .or_else(|| {
                ["model", "prompt_upsampler", "text_encoder"]
                    .into_iter()
                    .find(|name| has_weights(name))
                    .map(str::to_owned)
            })
            .or_else(|| {
                binding
                    .components
                    .iter()
                    .find(|name| checkpoint.component(name).is_ok())
                    .cloned()
            })
            .or_else(|| {
                ["model", "prompt_upsampler", "text_encoder"]
                    .into_iter()
                    .find(|name| checkpoint.component(name).is_ok())
                    .map(str::to_owned)
            })
            .or_else(|| binding.components.first().cloned())
    }
}

fn describe_binding_label(binding: &executor_api::Binding) -> String {
    if !binding.model.is_empty() {
        format!("{:?}", binding.model)
    } else if !binding.model_parameter_name.is_empty() {
        format!("{:?}", binding.model_parameter_name)
    } else if !binding.snapshot.is_empty() {
        let hex = binding
            .snapshot
            .strip_prefix("sha256:")
            .unwrap_or(&binding.snapshot);
        if hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            format!("checkpoint {}", &hex[..12])
        } else {
            let short: String = hex.chars().take(12).collect();
            format!("checkpoint {short:?}")
        }
    } else {
        "inline-view".to_owned()
    }
}

fn open_binding_checkpoint(
    store: &ReadOnlyStore,
    binding: &executor_api::Binding,
) -> Result<Checkpoint, String> {
    if let Some(view) = &binding.view {
        let header = base64::engine::general_purpose::STANDARD
            .decode(&view.header)
            .map_err(|e| format!("decode view header base64: {e}"))?;
        let own = view
            .own
            .iter()
            .map(|b64| {
                base64::engine::general_purpose::STANDARD
                    .decode(b64)
                    .map_err(|e| format!("decode view own base64: {e}"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        return store
            .view_unvalidated(&header, &own)
            .map_err(|e| format!("open memory view: {e}"));
    }

    open_checkpoint_by_id_read_only(store, &binding.snapshot)
}

fn mark_cancelled(registry: &Mutex<HashMap<String, Arc<AtomicBool>>>, request_id: &str) {
    let mut map = registry.lock().expect("cancel registry lock poisoned");
    map.entry(request_id.to_owned())
        .and_modify(|flag| flag.store(true, Ordering::Release))
        .or_insert_with(|| Arc::new(AtomicBool::new(true)));
}

fn acquire_cancel_flag(
    registry: &Mutex<HashMap<String, Arc<AtomicBool>>>,
    request_id: &str,
) -> Arc<AtomicBool> {
    let mut map = registry.lock().expect("cancel registry lock poisoned");
    map.entry(request_id.to_owned())
        .or_insert_with(|| Arc::new(AtomicBool::new(false)))
        .clone()
}

fn clear_cancel_flag(registry: &Mutex<HashMap<String, Arc<AtomicBool>>>, request_id: &str) {
    let mut map = registry.lock().expect("cancel registry lock poisoned");
    map.remove(request_id);
}

fn clear_and_mark_cancelled(registry: &Mutex<HashMap<String, Arc<AtomicBool>>>, request_id: &str) {
    let mut map = registry.lock().expect("cancel registry lock poisoned");
    if let Some(flag) = map.remove(request_id) {
        flag.store(true, Ordering::Release);
    }
}

fn cancel_owned_requests(
    registry: &Mutex<HashMap<String, Arc<AtomicBool>>>,
    owned_requests: &Mutex<HashSet<String>>,
) {
    // Lock order is strictly `owned_requests` -> `registry` (matching `finish_owned_request`
    // and `clear_owned_requests`) so a disconnect racing with request completion can never
    // re-insert a stale cancelled entry after `finish_owned_request` removes it.
    let owned = owned_requests.lock().unwrap_or_else(|e| e.into_inner());
    if owned.is_empty() {
        return;
    }
    let mut map = registry.lock().unwrap_or_else(|e| e.into_inner());
    for id in owned.iter() {
        map.entry(id.clone())
            .and_modify(|flag| flag.store(true, Ordering::Release))
            .or_insert_with(|| Arc::new(AtomicBool::new(true)));
    }
}

fn finish_owned_request(
    registry: &Mutex<HashMap<String, Arc<AtomicBool>>>,
    owned_requests: &Mutex<HashSet<String>>,
    request_id: &str,
) {
    let mut owned = owned_requests.lock().unwrap_or_else(|e| e.into_inner());
    owned.remove(request_id);
    let mut map = registry.lock().unwrap_or_else(|e| e.into_inner());
    map.remove(request_id);
}

fn clear_owned_requests(
    registry: &Mutex<HashMap<String, Arc<AtomicBool>>>,
    owned_requests: &Mutex<HashSet<String>>,
) {
    let mut owned = owned_requests.lock().unwrap_or_else(|e| e.into_inner());
    if owned.is_empty() {
        return;
    }
    let mut map = registry.lock().unwrap_or_else(|e| e.into_inner());
    for id in owned.drain() {
        if let Some(flag) = map.remove(&id) {
            flag.store(true, Ordering::Release);
        }
    }
}

fn invalid_command_reply(detail: String) -> Value {
    json!({
        "reply": "",
        "ok": false,
        "code": "invalid_command",
        "detail": detail,
        "terminal": "refused",
        "origin": "request",
    })
}

fn refusal(reply: &str, code: &str, detail: impl Into<String>) -> Value {
    json!({
        "reply": reply,
        "ok": false,
        "code": code,
        "detail": detail.into(),
        "terminal": "refused",
        "origin": "runtime",
    })
}

fn invoke_failure(
    request_id: &str,
    terminal: &str,
    origin: &str,
    code: &str,
    message: impl Into<String>,
) -> Value {
    json!({
        "reply": "invoke",
        "ok": false,
        "request_id": request_id,
        "quiescent": true,
        "outcome": {
            "terminal": terminal,
            "origin": origin,
            "code": code,
            "message": message.into(),
        },
    })
}

/// Returns `true` when `checkpoint` is an encode-only diffusion-finetuned Gemma-4 unified text
/// encoder (e.g. `igorls/gemma-4-12b-it-heretic-v1-ltx-2.5`, `model_type = "gemma4_unified"`,
/// `gemma_version = "gemma4-12b-ltx-v1"`). Upstream `Lightricks/LTX-2` fine-tuned its decoder
/// layers exclusively for video diffusion conditioning, destroying autoregressive LM generation;
/// only hidden-state extraction is valid on it.
pub(crate) fn is_encode_only_gemma4_unified(checkpoint: &Checkpoint) -> bool {
    checkpoint.components().iter().any(|comp| {
        let model_type = comp.config.get("model_type").and_then(Value::as_str);
        let text_model_type = comp
            .config
            .get("text_config")
            .and_then(|v| v.get("model_type"))
            .and_then(Value::as_str);
        let gemma_version = comp.config.get("gemma_version").and_then(Value::as_str);
        matches!(model_type, Some("gemma4_unified"))
            || matches!(text_model_type, Some("gemma4_unified_text"))
            || gemma_version.is_some_and(|v| v.to_ascii_lowercase().contains("ltx"))
    })
}

fn connect_local_stream(endpoint: &Path) -> io::Result<LocalStream> {
    #[cfg(unix)]
    {
        LocalStream::connect(endpoint)
    }
    #[cfg(windows)]
    {
        LocalStream::connect(endpoint).map_err(io::Error::from)
    }
}

fn process_ids(pid: u32) -> (u32, u32) {
    let ppid = platform::process::parent_of(pid).unwrap_or(0);
    #[cfg(unix)]
    let pgid = rustix::process::getpgrp().as_raw_pid() as u32;
    #[cfg(not(unix))]
    let pgid = pid;
    (ppid, pgid)
}

#[cfg(test)]
mod tests {
    use super::*;
    use executor_api::{Cancel, Frame, Json as ExecJson};
    use std::io::Cursor;

    #[test]
    fn frame_round_trip_matches_seam_wire_format() {
        let mut wire = Vec::new();
        let payload = json!({"cmd": "hello"});
        write_frame(&mut wire, &payload).expect("write");
        let len = u32::from_be_bytes(wire[..4].try_into().unwrap()) as usize;
        assert_eq!(len, wire.len() - 4);

        let mut cursor = Cursor::new(wire);
        let read = read_frame(&mut cursor).expect("read").expect("some");
        let cmd = Command::decode(&read).expect("decode Command::Hello");
        assert_eq!(cmd.name(), "hello");
    }

    #[test]
    fn hello_start_prepare_cancel_lifecycle_decodes_as_executor_api_frames() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut server = ExecutorServer::with_default_allocator(dir.path().to_path_buf());
        let mut sink = Vec::new();

        // 1. Hello
        let hello_val = server
            .handle(Command::Hello, &mut sink)
            .expect("hello")
            .expect("reply");
        let hello: Frame = serde_json::from_value(hello_val).expect("parse Frame");
        assert!(hello.ok);
        assert_eq!(hello.reply, "hello");
        assert_eq!(hello.hello.pid, std::process::id());
        assert_eq!(hello.hello.releases, 1);

        // 2. Start with budget
        let start = Start {
            devices: "0".into(),
            application: "llm".into(),
            package_interface: PathBuf::new(),
            call_interfaces: Vec::new(),
            constructions: Vec::new(),
            memo: None,
            gpu_memory_limit: Some(8 << 30),
            shared: true,
            display_limit: vec![6 << 30],
            display_pace: None,
            dev: false,
            wasm_module: None,
            wasm_sha256: None,
        };
        let start_val = server
            .handle(Command::Start(start), &mut sink)
            .expect("start")
            .expect("reply");
        assert_eq!(start_val["ok"], true);
        assert_eq!(server.allocator().snapshot().budget_bytes, Some(6 << 30));

        // 3. PrepareRequest + Cancel
        let prep = PrepareRequest {
            request_id: "req-1".into(),
            construction: "c-1".into(),
            entrypoint: "generate".into(),
            payload: ExecJson(json!({
                "prompt": "Hello lighthouse",
                "max_tokens": 64,
                "temperature": 0.0
            })),
            attention_kernel: String::new(),
            bits: 0,
            input_metadata: BTreeMap::new(),
            project_scope: None,
        };
        let prep_val = server
            .handle(Command::PrepareRequest(prep), &mut sink)
            .expect("prepare")
            .expect("reply");
        assert_eq!(prep_val["ok"], true);
        assert_eq!(prep_val["features"]["max_tokens"], 64);

        let cancel_reply = server
            .handle(
                Command::Cancel(Cancel {
                    request_id: "req-1".into(),
                }),
                &mut sink,
            )
            .expect("cancel");
        assert!(cancel_reply.is_none());
    }

    #[cfg(not(feature = "llama"))]
    #[test]
    fn load_map_release_round_trips_real_tensorfs_ggml_checkpoint() {
        use executor_api::{Binding, Level};
        use tensorfs_tools::format::decode::ggml::Type as GgmlType;
        use tensorfs::format::{Body, ClassRef, Component, Config, Dtype, Encoding, Header, Part, Tensor};

        let dir = tempfile::tempdir().expect("tempdir");
        let store = Store::shared(dir.path()).expect("open store");
        let chunk = vec![0xABu8; 4096];
        let chunk_ref = store.put_bytes(&chunk).expect("put chunk");

        let q8_0 = GgmlType::by_name("q8_0").expect("q8_0");
        let mut gguf_kv = serde_json::Map::new();
        gguf_kv.insert(
            "general.architecture".into(),
            json!({"type": "STRING", "value": "qwen35"}),
        );
        let mut config = Config::new();
        config.insert("gguf".into(), Value::Object(gguf_kv));

        let header = Header::new(
            vec![chunk_ref],
            None,
            vec![Component {
                name: "model".into(),
                class: ClassRef::new("cozy", "0", "ggml"),
                config,
                tensors: vec![Tensor {
                    key: "blk.0.attn_q.weight".into(),
                    dtype: Dtype::F32,
                    shape: vec![1, 32],
                    body: Body::Encoded {
                        encoding: Encoding {
                            scheme: "ggml.q8_0".into(),
                            params: BTreeMap::from([("block_size".into(), q8_0.block.into())]),
                        },
                        parts: vec![Part {
                            role: "blocks".into(),
                            dtype: Dtype::U8,
                            shape: vec![1, 1, 34],
                            chunk: 0,
                            offset: 0,
                            length: 34,
                        }],
                    },
                }],
                assets: BTreeMap::new(),
                config_file: None,
            }],
            BTreeMap::new(),
        )
        .expect("header");
        let header_ref = store
            .put_bytes(&header.to_cbor().expect("cbor"))
            .expect("put header");

        let mut server = ExecutorServer::with_default_allocator(dir.path().to_path_buf());
        let mut sink = Vec::new();

        let load = Load {
            construction: "c-qwen".into(),
            tensorfs: None,
            actor: String::new(),
            devices: "0".into(),
            models: vec![Binding {
                store: dir.path().to_string_lossy().into_owned(),
                snapshot: header_ref.id(),
                components: vec!["model".into()],
                ..Binding::default()
            }],
            attention_pin: String::new(),
            store_leases: Vec::new(),
        };
        let load_reply = server
            .handle(Command::Load(Box::new(load.clone())), &mut sink)
            .expect("load")
            .expect("reply");
        assert_eq!(load_reply["ok"], true);
        assert_eq!(load_reply["reused"], false);
        // No GPU weight transfer has occurred in Slice 1 `on_load`; must not report fake filled_bytes.
        assert!(load_reply["facts"]["filled_bytes"].is_null());

        // PrepareRequest + Invoke on the loaded construction must refuse honestly (never ok: true).
        let prep_reply = server
            .handle(
                Command::PrepareRequest(PrepareRequest {
                    request_id: "req-invoke".into(),
                    construction: "c-qwen".into(),
                    entrypoint: "generate".into(),
                    payload: ExecJson(json!({"prompt": "Hello"})),
                    attention_kernel: String::new(),
                    bits: 0,
                    input_metadata: BTreeMap::new(),
                    project_scope: None,
                }),
                &mut sink,
            )
            .expect("prepare")
            .expect("reply");
        assert_eq!(prep_reply["ok"], true);

        let invoke: Invoke = serde_json::from_value(json!({
            "request_id": "req-invoke",
            "construction": "c-qwen",
            "entrypoint": "generate",
            "spool": dir.path().join("spool"),
        }))
        .expect("deserialize Invoke");
        let invoke_reply = server
            .handle(Command::Invoke(Box::new(invoke)), &mut sink)
            .expect("invoke")
            .expect("reply");
        assert_eq!(invoke_reply["ok"], false);
        assert_eq!(invoke_reply["outcome"]["terminal"], "failed");
        assert_eq!(invoke_reply["outcome"]["code"], "llama_backend_unavailable");

        // Second Load of same construction reuses cached state.
        let reuse_reply = server
            .handle(Command::Load(Box::new(load)), &mut sink)
            .expect("reuse")
            .expect("reply");
        assert_eq!(reuse_reply["ok"], true);
        assert_eq!(reuse_reply["reused"], true);

        // Map succeeds while loaded.
        let map_reply = server
            .handle(
                Command::Map(Map {
                    construction: "c-qwen".into(),
                    level: Level::Gpu,
                    ..Map::default()
                }),
                &mut sink,
            )
            .expect("map")
            .expect("reply");
        assert_eq!(map_reply["ok"], true);

        // Release unloads the construction (no reply); subsequent Map refuses.
        assert!(server
            .handle(
                Command::Release(Release {
                    constructions: vec!["c-qwen".into()],
                }),
                &mut sink,
            )
            .expect("release")
            .is_none());
        let map_after = server
            .handle(
                Command::Map(Map {
                    construction: "c-qwen".into(),
                    level: Level::Gpu,
                    ..Map::default()
                }),
                &mut sink,
            )
            .expect("map after release")
            .expect("reply");
        assert_eq!(map_after["ok"], false);
        assert_eq!(map_after["code"], "construction_not_loaded");
    }

    #[test]
    fn text_delta_frame_and_result_document_match_executor_api_contract() {
        use executor_api::{Event, Kind};

        let mut wire = Vec::new();
        send_text_delta(&mut wire, "req-42", "text", 0, "hello ").expect("send delta");
        let mut cursor = Cursor::new(wire);
        let raw = read_frame(&mut cursor).expect("read").expect("frame");
        let frame: Frame = serde_json::from_slice(&raw).expect("decode Frame");
        assert_eq!(frame.event, Some(Event::Progress));
        assert_eq!(frame.kind, Kind::Text);
        assert_eq!(frame.request_id, "req-42");
        let text = frame.text.expect("text payload");
        assert_eq!(text.output, "text");
        assert_eq!(text.index, 0);
        assert_eq!(text.delta, "hello ");

        let dir = tempfile::tempdir().expect("tempdir");
        let doc = json!({"text": "hello world", "finish_reason": "stop"});
        let (digest, len) = write_result_document(dir.path(), &doc).expect("write doc");
        assert!(digest.starts_with("sha256:"));
        assert!(len > 0);
        let read_back: Value =
            serde_json::from_slice(&fs::read(dir.path().join(RESULT_DOCUMENT)).expect("read"))
                .expect("json");
        assert_eq!(read_back, doc);

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let spool_sym = dir.path().join("spool-sym-result");
            fs::create_dir(&spool_sym).expect("mkdir");
            let outside = dir.path().join("outside-canon.json");
            fs::write(&outside, b"keep").expect("write outside");
            symlink(&outside, spool_sym.join(RESULT_DOCUMENT)).expect("symlink");
            assert!(write_result_document(&spool_sym, &doc).is_err());
            assert_eq!(fs::read(&outside).expect("outside untouched"), b"keep");
        }
    }

    #[test]
    fn cross_platform_ipc_hello_start_prepare_cancel_round_trip() {
        let dir = tempfile::tempdir().expect("tempdir");
        let (mut client, server_stream) = platform::ipc::pair().expect("ipc pair");
        let root = dir.path().to_path_buf();

        let handle = std::thread::spawn(move || {
            let mut server = ExecutorServer::with_default_allocator(root);
            server.serve_ipc(server_stream).expect("serve_ipc");
            server.shutdown().expect("shutdown");
        });

        // 1. Hello
        write_frame(&mut client, &json!({"cmd": "hello"})).expect("write hello");
        let hello: Frame =
            serde_json::from_slice(&read_frame(&mut client).expect("read").expect("frame"))
                .expect("decode hello");
        assert!(hello.ok);
        assert_eq!(hello.reply, "hello");
        assert_eq!(hello.hello.releases, 1);
        let mem = hello.memory.expect("hello includes memory snapshot");
        assert_eq!(mem["allocator"]["active_allocations"], 0);

        // 2. Start
        write_frame(
            &mut client,
            &json!({"cmd": "start", "devices": "", "application": "llm"}),
        )
        .expect("write start");
        let start_val: Value =
            serde_json::from_slice(&read_frame(&mut client).expect("read").expect("frame"))
                .expect("decode start");
        assert_eq!(start_val["ok"], true);

        // 3. PrepareRequest + out-of-band Cancel + clean EOF
        write_frame(
            &mut client,
            &json!({
                "cmd": "prepare_request",
                "request_id": "req-pre",
                "construction": "c-none",
                "entrypoint": "generate",
                "payload": {"prompt": "hi", "max_tokens": 16}
            }),
        )
        .expect("write prepare");
        let prep_val: Value =
            serde_json::from_slice(&read_frame(&mut client).expect("read").expect("frame"))
                .expect("decode prepare");
        assert_eq!(prep_val["ok"], true);

        write_frame(&mut client, &json!({"cmd": "cancel", "request_id": "req-pre"}))
            .expect("write cancel");
        drop(client);
        handle.join().expect("server thread exited cleanly");
    }

    #[cfg(not(feature = "llama"))]
    #[test]
    fn cross_platform_ipc_streaming_invoke_and_mid_stream_cancel() {
        use std::time::Duration;

        use executor_api::{Event, Kind};
        use tensorfs_tools::format::decode::ggml::Type as GgmlType;
        use tensorfs::format::{
            Body, ClassRef, Component, Config, Dtype, Encoding, Header, Part, Tensor,
        };

        use crate::engine::GenerationStats;

        let dir = tempfile::tempdir().expect("tempdir");
        let store = Store::shared(dir.path()).expect("open store");
        let chunk = vec![0x5Au8; 4096];
        let chunk_ref = store.put_bytes(&chunk).expect("put chunk");

        let q8_0 = GgmlType::by_name("q8_0").expect("q8_0");
        let mut gguf_kv = serde_json::Map::new();
        gguf_kv.insert(
            "general.architecture".into(),
            json!({"type": "STRING", "value": "qwen2"}),
        );
        let mut config = Config::new();
        config.insert("gguf".into(), Value::Object(gguf_kv));

        let header = Header::new(
            vec![chunk_ref],
            None,
            vec![Component {
                name: "model".into(),
                class: ClassRef::new("cozy", "0", "ggml"),
                config,
                tensors: vec![Tensor {
                    key: "blk.0.attn_q.weight".into(),
                    dtype: Dtype::F32,
                    shape: vec![1, 32],
                    body: Body::Encoded {
                        encoding: Encoding {
                            scheme: "ggml.q8_0".into(),
                            params: BTreeMap::from([("block_size".into(), q8_0.block.into())]),
                        },
                        parts: vec![Part {
                            role: "blocks".into(),
                            dtype: Dtype::U8,
                            shape: vec![1, 1, 34],
                            chunk: 0,
                            offset: 0,
                            length: 34,
                        }],
                    },
                }],
                assets: BTreeMap::new(),
                config_file: None,
            }],
            BTreeMap::new(),
        )
        .expect("header");
        let header_ref = store
            .put_bytes(&header.to_cbor().expect("cbor"))
            .expect("put header");

        let (mut client, server_stream) = platform::ipc::pair().expect("ipc pair");
        let root = dir.path().to_path_buf();

        let server_thread = std::thread::spawn(move || {
            let mut server = ExecutorServer::with_default_allocator(root);
            server.test_invoke_hook = Some(Box::new(|req, cancel, on_delta| {
                let mut text = String::new();
                let mut tokens = Vec::new();
                let mut finish_reason = "length";
                for step in 0..req.max_tokens {
                    if cancel.load(Ordering::Acquire) {
                        finish_reason = "cancelled";
                        break;
                    }
                    let piece = format!("t{step} ");
                    text.push_str(&piece);
                    tokens.push(step as i32);
                    on_delta(&piece)?;
                    // Yield briefly so concurrent Cancel arrives mid-stream during long requests.
                    if req.max_tokens > 10 {
                        std::thread::sleep(Duration::from_millis(5));
                    }
                }
                let n = tokens.len() as u32;
                Ok(GenerationOutput {
                    text,
                    tokens,
                    stats: GenerationStats {
                        prompt_tokens: 4,
                        generated_tokens: n,
                        decode_steps: n.saturating_sub(1),
                        ttft_ms: 1.0,
                        prefill_ms: 1.0,
                        decode_ms: 5.0,
                        total_ms: 6.0,
                        prompt_tok_per_s: 4000.0,
                        decode_tok_per_s: 200.0,
                        finish_reason: finish_reason.to_owned(),
                        memory_breakdown: None,
                    },
                })
            }));
            server.serve_ipc(server_stream).expect("serve_ipc");
            server.shutdown().expect("shutdown");
        });

        let read_json = |s: &mut LocalStream| -> Value {
            let raw = read_frame(s).expect("read frame").expect("non-eof frame");
            serde_json::from_slice(&raw).expect("valid json")
        };

        // 1. Hello + Start + Load
        write_frame(&mut client, &json!({"cmd": "hello"})).expect("hello");
        assert_eq!(read_json(&mut client)["ok"], true);

        write_frame(
            &mut client,
            &json!({"cmd": "start", "devices": "", "application": "llm"}),
        )
        .expect("start");
        assert_eq!(read_json(&mut client)["ok"], true);

        write_frame(
            &mut client,
            &json!({
                "cmd": "load",
                "construction": "c-stream",
                "devices": "",
                "models": [{
                    "store": dir.path().to_string_lossy(),
                    "snapshot": header_ref.id(),
                    "components": ["model"],
                }],
            }),
        )
        .expect("load");
        let load_reply = read_json(&mut client);
        assert_eq!(load_reply["ok"], true);
        assert_eq!(load_reply["reused"], false);

        // 2. First Invoke: full streaming completion + canonical result verification.
        write_frame(
            &mut client,
            &json!({
                "cmd": "prepare_request",
                "request_id": "req-full",
                "construction": "c-stream",
                "entrypoint": "generate",
                "payload": {"prompt": "Hello", "max_tokens": 4, "temperature": 0.0}
            }),
        )
        .expect("prepare full");
        assert_eq!(read_json(&mut client)["ok"], true);

        let spool1 = dir.path().join("spool-1");
        write_frame(
            &mut client,
            &json!({
                "cmd": "invoke",
                "request_id": "req-full",
                "construction": "c-stream",
                "entrypoint": "generate",
                "spool": spool1,
            }),
        )
        .expect("invoke full");

        let mut deltas1 = Vec::new();
        let reply1 = loop {
            let val = read_json(&mut client);
            if val.get("event").and_then(Value::as_str) == Some("progress") {
                let frame: Frame = serde_json::from_value(val).expect("decode progress");
                assert_eq!(frame.event, Some(Event::Progress));
                assert_eq!(frame.kind, Kind::Text);
                assert_eq!(frame.request_id, "req-full");
                deltas1.push(frame.text.expect("text").delta);
            } else {
                break val;
            }
        };
        assert_eq!(deltas1, vec!["t0 ", "t1 ", "t2 ", "t3 "]);
        assert_eq!(reply1["ok"], true);
        assert_eq!(reply1["quiescent"], true);
        assert_eq!(reply1["outcome"]["terminal"], "succeeded");
        let canon1: Value = serde_json::from_slice(
            &fs::read(spool1.join(RESULT_DOCUMENT)).expect("read canonical 1"),
        )
        .expect("json");
        assert_eq!(canon1["text"], "t0 t1 t2 t3 ");
        assert_eq!(canon1["finish_reason"], "length");

        // 3. Second Invoke: interrupt mid-stream with concurrent Cancel after 3 deltas!
        write_frame(
            &mut client,
            &json!({
                "cmd": "prepare_request",
                "request_id": "req-cancel",
                "construction": "c-stream",
                "entrypoint": "generate",
                "payload": {"prompt": "Count forever", "max_tokens": 200, "temperature": 0.0}
            }),
        )
        .expect("prepare cancel");
        assert_eq!(read_json(&mut client)["ok"], true);

        let spool2 = dir.path().join("spool-2");
        write_frame(
            &mut client,
            &json!({
                "cmd": "invoke",
                "request_id": "req-cancel",
                "construction": "c-stream",
                "entrypoint": "generate",
                "spool": spool2,
            }),
        )
        .expect("invoke cancel");

        let mut deltas2 = Vec::new();
        let mut cancel_sent = false;
        let reply2 = loop {
            let val = read_json(&mut client);
            if val.get("event").and_then(Value::as_str) == Some("progress") {
                let frame: Frame = serde_json::from_value(val).expect("decode progress");
                deltas2.push(frame.text.expect("text").delta);
                if deltas2.len() == 3 && !cancel_sent {
                    write_frame(
                        &mut client,
                        &json!({"cmd": "cancel", "request_id": "req-cancel"}),
                    )
                    .expect("send mid-stream cancel");
                    cancel_sent = true;
                }
            } else {
                break val;
            }
        };
        assert!(cancel_sent, "must have sent cancel mid-stream");
        assert!(
            deltas2.len() >= 3 && deltas2.len() < 20,
            "cancel must interrupt generation well before 200 tokens, got {}",
            deltas2.len()
        );
        assert_eq!(reply2["ok"], true);
        assert_eq!(reply2["quiescent"], true);
        assert_eq!(reply2["outcome"]["terminal"], "canceled");
        let canon2: Value = serde_json::from_slice(
            &fs::read(spool2.join(RESULT_DOCUMENT)).expect("read canonical 2"),
        )
        .expect("json");
        assert_eq!(canon2["finish_reason"], "cancelled");
        assert_eq!(canon2["text"], deltas2.concat());

        // 4. Third Invoke after cancel succeeds cleanly (no stale cancel state).
        write_frame(
            &mut client,
            &json!({
                "cmd": "prepare_request",
                "request_id": "req-after",
                "construction": "c-stream",
                "entrypoint": "generate",
                "payload": {"prompt": "Again", "max_tokens": 2, "temperature": 0.0}
            }),
        )
        .expect("prepare after");
        assert_eq!(read_json(&mut client)["ok"], true);

        let spool3 = dir.path().join("spool-3");
        write_frame(
            &mut client,
            &json!({
                "cmd": "invoke",
                "request_id": "req-after",
                "construction": "c-stream",
                "entrypoint": "generate",
                "spool": spool3,
            }),
        )
        .expect("invoke after");
        let reply3 = loop {
            let val = read_json(&mut client);
            if val.get("event").is_none() {
                break val;
            }
        };
        assert_eq!(reply3["ok"], true);
        assert_eq!(reply3["outcome"]["terminal"], "succeeded");

        // 5. Release -> Map refuses + Hello reports 0 active allocations -> EOF clean exit.
        write_frame(
            &mut client,
            &json!({"cmd": "release", "constructions": ["c-stream"]}),
        )
        .expect("release");
        write_frame(
            &mut client,
            &json!({"cmd": "map", "construction": "c-stream", "level": "gpu"}),
        )
        .expect("map");
        let map_reply = read_json(&mut client);
        assert_eq!(map_reply["ok"], false);
        assert_eq!(map_reply["code"], "construction_not_loaded");

        write_frame(&mut client, &json!({"cmd": "hello"})).expect("hello after release");
        let hello_after = read_json(&mut client);
        assert_eq!(hello_after["ok"], true);
        assert_eq!(hello_after["memory"]["allocator"]["active_allocations"], 0);
        assert_eq!(hello_after["memory"]["allocator"]["live_bytes"], 0);

        drop(client);
        server_thread.join().expect("server exited cleanly");
    }

    #[test]
    fn cross_platform_ipc_connect_and_listen_round_trip() {
        let dir = tempfile::tempdir().expect("tempdir");
        let endpoint = dir.path().join("llm-connect.ipc");
        let listener = LocalListener::bind(&endpoint).expect("bind LocalListener");
        let ep_clone = endpoint.clone();
        let root = dir.path().to_path_buf();

        let worker = std::thread::spawn(move || {
            let mut server = ExecutorServer::with_default_allocator(root);
            server.serve_connect(&ep_clone).expect("serve_connect");
            server.shutdown().expect("shutdown");
        });

        let own = Exact::open(&Birth::own().unwrap()).unwrap().unwrap();
        let mut peer = listener.accept_unless(&own).unwrap().unwrap();
        write_frame(&mut peer, &json!({"cmd": "hello"})).expect("hello");
        let hello: Frame =
            serde_json::from_slice(&read_frame(&mut peer).unwrap().unwrap()).unwrap();
        assert!(hello.ok);
        assert_eq!(hello.reply, "hello");
        assert_eq!(hello.hello.pid, std::process::id());
        let _ = peer.shutdown(std::net::Shutdown::Both);
        drop(peer);
        worker.join().expect("connect worker exited cleanly");
    }

    #[cfg(not(feature = "llama"))]
    #[test]
    fn cross_platform_ipc_encode_hidden_states_and_multimodal_generate() {
        use tensorfs_tools::format::decode::ggml::Type as GgmlType;
        use tensorfs::format::{
            Body, ClassRef, Component, Config, Dtype, Encoding, Header, Part, Tensor,
        };

        use crate::engine::{GenerationStats, HiddenStateCaptureState, HiddenStateStats};
        use crate::vision::{DEFAULT_MEDIA_MARKER, TOKEN_TAG_TEXT, TOKEN_TAG_VISION};

        let dir = tempfile::tempdir().expect("tempdir");
        let store = Store::shared(dir.path()).expect("open store");
        let chunk = vec![0x3Cu8; 4096];
        let chunk_ref = store.put_bytes(&chunk).expect("put chunk");

        let q8_0 = GgmlType::by_name("q8_0").expect("q8_0");
        let mut gguf_kv = serde_json::Map::new();
        gguf_kv.insert(
            "general.architecture".into(),
            json!({"type": "STRING", "value": "qwen3vl"}),
        );
        let mut config = Config::new();
        config.insert("gguf".into(), Value::Object(gguf_kv));

        let header = Header::new(
            vec![chunk_ref],
            None,
            vec![Component {
                name: "model".into(),
                class: ClassRef::new("cozy", "0", "ggml"),
                config,
                tensors: vec![Tensor {
                    key: "blk.0.attn_q.weight".into(),
                    dtype: Dtype::F32,
                    shape: vec![1, 32],
                    body: Body::Encoded {
                        encoding: Encoding {
                            scheme: "ggml.q8_0".into(),
                            params: BTreeMap::from([("block_size".into(), q8_0.block.into())]),
                        },
                        parts: vec![Part {
                            role: "blocks".into(),
                            dtype: Dtype::U8,
                            shape: vec![1, 1, 34],
                            chunk: 0,
                            offset: 0,
                            length: 34,
                        }],
                    },
                }],
                assets: BTreeMap::new(),
                config_file: None,
            }],
            BTreeMap::new(),
        )
        .expect("header");
        let header_ref = store
            .put_bytes(&header.to_cbor().expect("cbor"))
            .expect("put header");

        let (mut client, server_stream) = platform::ipc::pair().expect("ipc pair");
        let root = dir.path().to_path_buf();

        let server_thread = std::thread::spawn(move || {
            let mut server = ExecutorServer::with_default_allocator(root);
            server.test_hidden_state_hook = Some(Box::new(|hs_req, _cancel| {
                let mut cap = HiddenStateCaptureState::new(&hs_req.spec.targets)?;
                let mut tags = vec![TOKEN_TAG_TEXT, TOKEN_TAG_TEXT];
                if let Some(mm) = &hs_req.multimodal {
                    let (mm_prompt, bitmaps, plan) =
                        mm.build_prompt_and_bitmaps(&hs_req.prompt, DEFAULT_MEDIA_MARKER)?;
                    assert!(!mm_prompt.is_empty());
                    if let Some(p) = plan {
                        assert_eq!(bitmaps.len(), p.media_bitmap_count);
                        tags = vec![TOKEN_TAG_TEXT, TOKEN_TAG_VISION, TOKEN_TAG_VISION, TOKEN_TAG_TEXT];
                    }
                }
                let seq_len = tags.len();
                let hidden_dim = 4usize;
                for name in cap.target_names().to_vec() {
                    let vals: Vec<f32> = (0..seq_len * hidden_dim).map(|i| i as f32 * 0.5).collect();
                    cap.record_f32_rows(&name, hidden_dim, seq_len, &vals)?;
                }
                cap.assemble(
                    hs_req.spec.dtype,
                    hs_req.spec.concat_layers,
                    tags,
                    HiddenStateStats {
                        encode_ms: 2.5,
                        ..HiddenStateStats::default()
                    },
                )
            }));
            server.test_invoke_hook = Some(Box::new(|gen_req, _cancel, on_delta| {
                let mm = gen_req
                    .multimodal
                    .as_ref()
                    .expect("multimodal payload attached");
                let (mm_prompt, bitmaps, _plan) =
                    mm.build_prompt_and_bitmaps(&gen_req.prompt, DEFAULT_MEDIA_MARKER)
                        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e.to_string()))?;
                let reply = format!("seen {} frame(s): {}", bitmaps.len(), mm_prompt);
                on_delta(&reply)?;
                Ok(GenerationOutput {
                    text: reply,
                    tokens: vec![1, 2, 3],
                    stats: GenerationStats {
                        prompt_tokens: 10,
                        generated_tokens: 3,
                        decode_steps: 2,
                        ttft_ms: 1.0,
                        prefill_ms: 1.0,
                        decode_ms: 1.0,
                        total_ms: 2.0,
                        prompt_tok_per_s: 10000.0,
                        decode_tok_per_s: 2000.0,
                        finish_reason: "stop".into(),
                        memory_breakdown: None,
                    },
                })
            }));
            server.serve_ipc(server_stream).expect("serve_ipc");
            server.shutdown().expect("shutdown");
        });

        let read_json = |s: &mut LocalStream| -> Value {
            let raw = read_frame(s).expect("read frame").expect("non-eof frame");
            serde_json::from_slice(&raw).expect("valid json")
        };

        // 1. Hello reports `cozy-llama/<version>`.
        write_frame(&mut client, &json!({"cmd": "hello"})).expect("hello");
        let hello = read_json(&mut client);
        assert_eq!(hello["ok"], true);
        assert!(
            hello["runtime_version"]
                .as_str()
                .is_some_and(|v| v.starts_with("cozy-llama/")),
            "expected cozy-llama runtime_version, got {}",
            hello["runtime_version"]
        );

        // 2. Start + Load
        write_frame(
            &mut client,
            &json!({"cmd": "start", "devices": "", "application": "llm"}),
        )
        .expect("start");
        assert_eq!(read_json(&mut client)["ok"], true);

        write_frame(
            &mut client,
            &json!({
                "cmd": "load",
                "construction": "c-qwen3vl",
                "devices": "",
                "models": [{
                    "store": dir.path().to_string_lossy(),
                    "snapshot": header_ref.id(),
                    "components": ["model"],
                }],
            }),
        )
        .expect("load");
        assert_eq!(read_json(&mut client)["ok"], true);

        // 3. `encode_hidden_states` with Qwen3-VL fl2va keyframe + `layer_idx: 50` (BF16 safetensors).
        let img_b64 = base64::engine::general_purpose::STANDARD.encode(vec![128u8; 2 * 2 * 3]);
        write_frame(
            &mut client,
            &json!({
                "cmd": "prepare_request",
                "request_id": "req-hs-50",
                "construction": "c-qwen3vl",
                "entrypoint": "encode_hidden_states",
                "payload": {
                    "mode": "encode_hidden_states",
                    "prompt": "A ship sails into fog.",
                    "layer_idx": 50,
                    "dtype": "bf16",
                    "format": "safetensors",
                    "qwen3vl_mode": "fl2va",
                    "images": [{"width": 2, "height": 2, "rgb_base64": img_b64}]
                }
            }),
        )
        .expect("prepare hs");
        let prep_hs = read_json(&mut client);
        assert_eq!(prep_hs["ok"], true);
        assert_eq!(prep_hs["features"]["mode"], "encode_hidden_states");
        assert_eq!(prep_hs["features"]["layers"], json!(["l_out-50"]));

        let spool_hs = dir.path().join("spool-hs-50");
        write_frame(
            &mut client,
            &json!({
                "cmd": "invoke",
                "request_id": "req-hs-50",
                "construction": "c-qwen3vl",
                "entrypoint": "encode_hidden_states",
                "spool": spool_hs,
                "max_output_bytes": 1024 * 1024,
            }),
        )
        .expect("invoke hs");
        let reply_hs = read_json(&mut client);
        assert_eq!(reply_hs["ok"], true);
        assert_eq!(reply_hs["outcome"]["terminal"], "succeeded");
        let frame_hs: Frame = serde_json::from_value(reply_hs.clone()).expect("decode Frame");
        assert_eq!(frame_hs.max_output_bytes, Some(1024 * 1024));
        assert_eq!(frame_hs.outputs.len(), 1);
        assert_eq!(frame_hs.outputs[0].output_id, "hidden_states");
        assert_eq!(frame_hs.outputs[0].kind, "tensor");
        assert_eq!(frame_hs.outputs[0].media_type, "application/x-safetensors");
        assert_eq!(
            frame_hs.outputs[0].asset_ref,
            "attempt:req-hs-50/tensor/hidden_states.safetensors"
        );

        let canon_hs: Value = serde_json::from_slice(
            &fs::read(spool_hs.join(RESULT_DOCUMENT)).expect("read hs canonical"),
        )
        .expect("json");
        assert_eq!(canon_hs["mode"], "encode_hidden_states");
        assert_eq!(canon_hs["shape"], json!([4, 4]));
        assert_eq!(canon_hs["dtype"], "bf16");
        assert_eq!(canon_hs["captured_layers"], json!(["l_out-50"]));
        assert_eq!(canon_hs["token_tags"], json!([1, 0, 0, 1]));
        assert_eq!(
            canon_hs["artifact"]["asset_ref"],
            "attempt:req-hs-50/tensor/hidden_states.safetensors"
        );
        let artifact_name = canon_hs["artifact"]["filename"].as_str().expect("filename");
        assert_eq!(artifact_name, "tensor-hidden_states.safetensors");
        let artifact_meta = fs::metadata(spool_hs.join(artifact_name)).expect("artifact exists");
        assert_eq!(frame_hs.outputs[0].size_bytes, Some(artifact_meta.len()));

        // 3b. Enforce `max_output_bytes`: tiny cap must fail cleanly without writing artifact.
        write_frame(
            &mut client,
            &json!({
                "cmd": "prepare_request",
                "request_id": "req-hs-cap",
                "construction": "c-qwen3vl",
                "entrypoint": "encode_hidden_states",
                "payload": {
                    "mode": "encode_hidden_states",
                    "prompt": "Tiny cap test",
                    "layer_idx": 50,
                    "dtype": "bf16",
                }
            }),
        )
        .expect("prepare cap");
        assert_eq!(read_json(&mut client)["ok"], true);
        let spool_cap = dir.path().join("spool-hs-cap");
        write_frame(
            &mut client,
            &json!({
                "cmd": "invoke",
                "request_id": "req-hs-cap",
                "construction": "c-qwen3vl",
                "entrypoint": "encode_hidden_states",
                "spool": spool_cap,
                "max_output_bytes": 4,
            }),
        )
        .expect("invoke cap");
        let reply_cap = read_json(&mut client);
        assert_eq!(reply_cap["ok"], false);
        assert_eq!(reply_cap["outcome"]["code"], "output_too_large");
        assert!(!spool_cap.join("tensor-hidden_states.safetensors").exists());

        // 3c. PrepareRequest must refuse untrusted `mmproj_path` in request payloads.
        write_frame(
            &mut client,
            &json!({
                "cmd": "prepare_request",
                "request_id": "req-mmproj-reject",
                "construction": "c-qwen3vl",
                "entrypoint": "encode_hidden_states",
                "payload": {
                    "mode": "encode_hidden_states",
                    "prompt": "Try loading arbitrary file",
                    "mmproj_path": "/etc/passwd"
                }
            }),
        )
        .expect("prepare mmproj reject");
        let prep_reject = read_json(&mut client);
        assert_eq!(prep_reject["ok"], false);
        assert_eq!(prep_reject["code"], "invalid_request");

        // 4. Multimodal `generate` (`caption` over image + 2 video frames).
        write_frame(
            &mut client,
            &json!({
                "cmd": "prepare_request",
                "request_id": "req-mm-gen",
                "construction": "c-qwen3vl",
                "entrypoint": "caption",
                "payload": {
                    "mode": "generate",
                    "prompt": "Describe what happens.",
                    "max_tokens": 32,
                    "images": [{"width": 2, "height": 2, "rgb_base64": img_b64}],
                    "videos": [{
                        "frames": [
                            {"width": 2, "height": 2, "rgb_base64": img_b64},
                            {"width": 2, "height": 2, "rgb_base64": img_b64}
                        ],
                        "sample_fps": 2.0
                    }]
                }
            }),
        )
        .expect("prepare mm gen");
        let prep_mm = read_json(&mut client);
        assert_eq!(prep_mm["ok"], true);
        assert_eq!(prep_mm["features"]["visual_inputs"], 3);

        let spool_mm = dir.path().join("spool-mm-gen");
        write_frame(
            &mut client,
            &json!({
                "cmd": "invoke",
                "request_id": "req-mm-gen",
                "construction": "c-qwen3vl",
                "entrypoint": "caption",
                "spool": spool_mm,
            }),
        )
        .expect("invoke mm gen");
        let mut mm_deltas = Vec::new();
        let reply_mm = loop {
            let val = read_json(&mut client);
            if val.get("event").and_then(Value::as_str) == Some("progress") {
                mm_deltas.push(val["text"]["delta"].as_str().unwrap().to_owned());
            } else {
                break val;
            }
        };
        assert_eq!(reply_mm["ok"], true);
        assert_eq!(reply_mm["outcome"]["terminal"], "succeeded");
        let combined = mm_deltas.concat();
        assert!(combined.contains("seen 3 frame(s)"), "{combined}");

        drop(client);
        server_thread.join().expect("server exited cleanly");
    }

    #[test]
    fn prepare_request_parses_presence_penalty_top_k_max_layer_padding_drop_idx_and_gemma4() {
        // 1. GenerationRequest with presence_penalty=1.5 + top_k=20 (Qwen-Image-2 PE-T2I / Klein upsampler).
        let gen_req = GenerationRequest::from_payload(&json!({
            "prompt": "Rewrite this prompt.",
            "max_tokens": 512,
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 20,
            "presence_penalty": 1.5,
            "seed": 7,
        }))
        .expect("parse gen req");
        assert_eq!(gen_req.top_k, Some(20));
        assert_eq!(gen_req.presence_penalty, Some(1.5));

        // Reject invalid top_k and non-numeric presence_penalty.
        assert!(GenerationRequest::from_payload(&json!({
            "prompt": "hi",
            "top_k": -1,
        }))
        .is_err());
        assert!(GenerationRequest::from_payload(&json!({
            "prompt": "hi",
            "presence_penalty": "high",
        }))
        .is_err());

        // 2. HiddenStateRequest for flux.3-klein (pad_multiple=80, max_length=4096, pad_position_id=1, max_layer=32).
        let klein_hs = HiddenStateRequest::from_payload(&json!({
            "mode": "encode_hidden_states",
            "prompt": "a red fox",
            "layers": [3, 7, 11, 15, 19, 23, 27, 31],
            "max_layer": 32,
            "pad_multiple": 80,
            "max_length": 4096,
            "pad_position_id": 1,
        }))
        .expect("parse klein hs");
        assert_eq!(klein_hs.spec.max_layer, Some(32));
        assert_eq!(klein_hs.spec.right_pad, Some(RightPadConfig::flux3_klein()));

        // Reject layer >= max_layer and mutually exclusive pad_multiple + position_ids.
        assert!(HiddenStateRequest::from_payload(&json!({
            "mode": "encode_hidden_states",
            "prompt": "hi",
            "layers": [32],
            "max_layer": 32,
        }))
        .is_err());
        assert!(HiddenStateRequest::from_payload(&json!({
            "mode": "encode_hidden_states",
            "prompt": "hi",
            "pad_multiple": 80,
            "position_ids": [0, 1],
        }))
        .is_err());

        // 3. HiddenStateRequest for Qwen-Image-2 (`drop_idx` + `return_image_pad_mask`).
        let qi2_hs = HiddenStateRequest::from_payload(&json!({
            "mode": "encode_hidden_states",
            "prompt": "Describe the image.",
            "layer_idx": 35,
            "drop_idx": 34,
            "return_image_pad_mask": true,
        }))
        .expect("parse qi2 hs");
        assert_eq!(qi2_hs.spec.drop_idx, 34);
        assert!(qi2_hs.spec.return_image_pad_mask);

        // 4. HiddenStateRequest for Gemma 4 12B (`gemma4_all_layers=48` + `gemma_ltx2_normalized`).
        let g4_hs = HiddenStateRequest::from_payload(&json!({
            "mode": "encode_hidden_states",
            "prompt": "A serene mountain lake at dawn.",
            "gemma4_all_layers": 48,
            "packing": "gemma_ltx2_normalized",
            "scale_factor": 8.0,
            "eps": 1e-6,
        }))
        .expect("parse gemma4 hs");
        assert_eq!(g4_hs.spec.targets.len(), 49);
        assert_eq!(g4_hs.spec.targets[0], HiddenStateTarget::InputEmbeddings);
        assert_eq!(g4_hs.spec.targets[48], HiddenStateTarget::LayerOut(47));

        // 5. HiddenStateRequest for p-h3-image (`layers=[12,18,24,30]` + `include_final_norm=true`).
        let ph3_hs = HiddenStateRequest::from_payload(&json!({
            "mode": "encode_hidden_states",
            "prompt": "emerald lantern",
            "layers": [12, 18, 24, 30],
            "hf_hidden_state_index": false,
            "include_final_norm": true,
            "concat_layers": true,
        }))
        .expect("parse p-h3-image hs");
        assert_eq!(
            ph3_hs.spec.targets,
            vec![
                HiddenStateTarget::LayerOut(12),
                HiddenStateTarget::LayerOut(18),
                HiddenStateTarget::LayerOut(24),
                HiddenStateTarget::LayerOut(30),
                HiddenStateTarget::FinalNorm,
            ]
        );
        assert_eq!(
            ph3_hs
                .spec
                .targets
                .iter()
                .map(|t| t.tensor_name())
                .collect::<Vec<_>>(),
            vec!["l_out-12", "l_out-18", "l_out-24", "l_out-30", "result_norm"]
        );
        // Empty layers + include_final_norm=true must not duplicate FinalNorm.
        let final_only = HiddenStateRequest::from_payload(&json!({
            "mode": "encode_hidden_states",
            "prompt": "hello",
            "layers": [],
            "include_final_norm": true,
        }))
        .expect("parse final-only hs");
        assert_eq!(final_only.spec.targets, vec![HiddenStateTarget::FinalNorm]);

        // Empty layers + pre_final_norm=true targets LastPreNorm (l_out-{n_layer-1}) without FinalNorm.
        let pre_norm_only = HiddenStateRequest::from_payload(&json!({
            "mode": "encode_hidden_states",
            "prompt": "ceramic teapot",
            "layers": [],
            "pre_final_norm": true,
            "qwen3vl_mode": "qwen_image_2",
        }))
        .expect("parse pre-final-norm hs");
        assert_eq!(pre_norm_only.spec.targets, vec![HiddenStateTarget::LastPreNorm]);
        assert_eq!(
            g4_hs.spec.packing,
            HiddenStatePacking::GemmaLtx2Normalized {
                scale_factor: 8.0,
                eps: 1e-6,
            }
        );

        // Reject absurdly large `gemma4_all_layers` (DoS cap before allocation) and `0`.
        assert!(HiddenStateRequest::from_payload(&json!({
            "mode": "encode_hidden_states",
            "prompt": "hi",
            "gemma4_all_layers": 0,
        }))
        .is_err());
        assert!(HiddenStateRequest::from_payload(&json!({
            "mode": "encode_hidden_states",
            "prompt": "hi",
            "gemma4_all_layers": 1_000_000_000u64,
        }))
        .is_err());

        // 5. Security invariant: untrusted `mmproj_path` in invoke payload stays refused.
        assert!(HiddenStateRequest::from_payload(&json!({
            "mode": "encode_hidden_states",
            "prompt": "hi",
            "mmproj_path": "/etc/passwd",
        }))
        .is_err());
    }

    #[test]
    fn on_load_auto_synthesizes_and_caches_mmproj_for_qwen3vl_checkpoint() {
        use tensorfs::format::{Body, ClassRef, Component, Config, Dtype, Header, Location, Tensor};

        let store_dir = tempfile::tempdir().expect("store dir");
        let root_dir = tempfile::tempdir().expect("root dir");
        let store = Store::shared(store_dir.path()).expect("open store");

        let mut buf = Vec::new();
        let mut tensors = Vec::new();
        let mut push_f32 = |key: &str, shape: Vec<u64>, vals: &[f32]| {
            let aligned = buf.len().next_multiple_of(4096);
            buf.resize(aligned, 0);
            let offset = buf.len() as u64;
            for &v in vals {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            tensors.push(Tensor {
                key: key.to_owned(),
                dtype: Dtype::F32,
                shape,
                body: Body::Data(Location {
                    chunk: 0,
                    offset,
                    length: (vals.len() * 4) as u64,
                }),
            });
        };

        // Text + vision tensors (including 5D patch_embed.proj.weight).
        push_f32("model.language_model.embed_tokens.weight", vec![8, 6], &[0.1; 48]);
        push_f32("model.visual.patch_embed.proj.weight", vec![4, 3, 2, 2, 2], &[0.5; 96]);
        push_f32("model.visual.patch_embed.proj.bias", vec![4], &[0.0; 4]);
        push_f32("model.visual.pos_embed.weight", vec![16, 4], &[0.25; 64]);
        push_f32("model.visual.merger.norm.weight", vec![4], &[1.0; 4]);
        push_f32("model.visual.merger.norm.bias", vec![4], &[0.0; 4]);
        push_f32("model.visual.merger.linear_fc1.weight", vec![16, 16], &[0.25; 256]);
        push_f32("model.visual.merger.linear_fc1.bias", vec![16], &[0.0; 16]);
        push_f32("model.visual.merger.linear_fc2.weight", vec![6, 16], &[0.25; 96]);
        push_f32("model.visual.merger.linear_fc2.bias", vec![6], &[0.0; 6]);

        let chunk_ref = store.put_bytes(&buf).expect("put chunk");
        let mut gguf_kv = serde_json::Map::new();
        gguf_kv.insert(
            "general.architecture".into(),
            json!({"type": "STRING", "value": "qwen3vl"}),
        );
        let mut config = Config::new();
        config.insert("gguf".into(), Value::Object(gguf_kv));
        config.insert(
            "architectures".into(),
            json!(["Qwen3VLForConditionalGeneration"]),
        );
        config.insert(
            "vision_config".into(),
            json!({
                "depth": 1,
                "hidden_size": 4,
                "intermediate_size": 8,
                "num_heads": 2,
                "out_hidden_size": 6,
                "patch_size": 2,
                "spatial_merge_size": 2,
                "num_position_embeddings": 16,
            }),
        );

        let header = Header::new(
            vec![chunk_ref],
            None,
            vec![Component {
                name: "text_encoder".into(),
                class: ClassRef::new("cozy", "0", "ggml"),
                config,
                tensors,
                assets: BTreeMap::new(),
                config_file: None,
            }],
            BTreeMap::new(),
        )
        .expect("header");
        let header_ref = store.put_bytes(&header.to_cbor().unwrap()).unwrap();

        let mut server = ExecutorServer::with_default_allocator(root_dir.path().to_path_buf());
        let mut sink = Vec::new();

        let load_cmd = Command::decode(
            &serde_json::to_vec(&json!({
                "cmd": "load",
                "construction": "c-auto-mmproj",
                "models": [{
                    "name": "text_encoder",
                    "store": store_dir.path().to_string_lossy(),
                    "snapshot": format!("sha256:{}", header_ref.sha256),
                    "components": ["text_encoder"],
                }],
            }))
            .unwrap(),
        )
        .expect("decode load");

        let reply = server
            .handle(load_cmd, &mut sink)
            .expect("handle load")
            .expect("load reply");
        assert_eq!(reply["ok"], true, "load reply: {reply}");

        let loaded = server
            .constructions
            .get("c-auto-mmproj")
            .expect("loaded construction");
        // Text-only load MUST defer mmproj synthesis (0 ms, no `<root>/mmproj-cache` written yet).
        assert_eq!(loaded.mmproj_source, MmprojSource::DeferredSynthesized);
        assert!(
            loaded.mmproj_path.is_none(),
            "text-only load must defer mmproj GGUF synthesis until a multimodal invoke arrives"
        );
        assert!(
            !root_dir.path().join(crate::mmproj::MMPROJ_CACHE_DIR).exists(),
            "mmproj-cache directory must NOT be created during text-only load"
        );
        // First multimodal attach lazily synthesizes & caches under trusted `<root>/mmproj-cache/`.
        server
            .ensure_construction_mmproj_attached("c-auto-mmproj")
            .expect("lazy mmproj synthesis on multimodal attach");
        let loaded = server
            .constructions
            .get("c-auto-mmproj")
            .expect("loaded construction");
        let mmproj_path = loaded
            .mmproj_path
            .as_ref()
            .expect("lazily synthesized mmproj path");
        assert!(
            mmproj_path.starts_with(
                root_dir
                    .path()
                    .canonicalize()
                    .unwrap()
                    .join(crate::mmproj::MMPROJ_CACHE_DIR)
            ),
            "mmproj must live under trusted <root>/mmproj-cache/, got {}",
            mmproj_path.display()
        );
        assert!(mmproj_path.is_file());
        assert_eq!(&fs::read(mmproj_path).unwrap()[0..4], b"GGUF");
        // EngineConfig template must remain unmutated so subsequent text-only models stay clean.
        assert!(server.engine_config.mmproj_path.is_none());
    }

    #[test]
    fn describe_binding_label_handles_valid_hex_and_multibyte_utf8_without_panicking() {
        let hex_binding = executor_api::Binding {
            snapshot: format!("sha256:{}", "a1b2c3d4e5f6".repeat(5) + "0123"),
            ..Default::default()
        };
        assert_eq!(describe_binding_label(&hex_binding), "checkpoint a1b2c3d4e5f6");

        // Multi-byte UTF-8 straddling byte index 12 must never panic.
        let utf8_binding = executor_api::Binding {
            snapshot: "sha256:éééééééééé".into(),
            ..Default::default()
        };
        let label = describe_binding_label(&utf8_binding);
        assert!(label.contains("éééééééééé"), "{label}");

        let cjk_binding = executor_api::Binding {
            snapshot: "モデルパス/日本語のチェックポイント".into(),
            ..Default::default()
        };
        let cjk_label = describe_binding_label(&cjk_binding);
        assert!(cjk_label.starts_with("checkpoint "), "{cjk_label}");
        assert!(cjk_label.contains("モデルパス"), "{cjk_label}");
    }

    #[cfg(not(feature = "llama"))]
    fn write_minimal_q8_checkpoint(store: &Store, seed_byte: u8) -> String {
        use tensorfs::format::{Body, ClassRef, Component, Config, Dtype, Encoding, Header, Part, Tensor};
        let chunk_ref = store.put_bytes(&vec![seed_byte; 34]).expect("put chunk");
        let mut gguf_kv = serde_json::Map::new();
        gguf_kv.insert(
            "general.architecture".into(),
            json!({"type": "STRING", "value": "qwen35"}),
        );
        let mut config = Config::new();
        config.insert("gguf".into(), Value::Object(gguf_kv));
        let header = Header::new(
            vec![chunk_ref],
            None,
            vec![Component {
                name: "text_encoder".into(),
                class: ClassRef::new("cozy", "0", "ggml"),
                config,
                tensors: vec![Tensor {
                    key: "blk.0.attn_q.weight".into(),
                    dtype: Dtype::F32,
                    shape: vec![1, 32],
                    body: Body::Encoded {
                        encoding: Encoding {
                            scheme: "ggml.q8_0".into(),
                            params: BTreeMap::from([("block_size".into(), 32u64.into())]),
                        },
                        parts: vec![Part {
                            role: "blocks".into(),
                            dtype: Dtype::U8,
                            shape: vec![1, 1, 34],
                            chunk: 0,
                            offset: 0,
                            length: 34,
                        }],
                    },
                }],
                assets: BTreeMap::new(),
                config_file: None,
            }],
            BTreeMap::new(),
        )
        .expect("header");
        store
            .put_bytes(&header.to_cbor().expect("cbor"))
            .expect("put header")
            .id()
    }

    #[cfg(not(feature = "llama"))]
    #[test]
    fn lru_eviction_and_map_ram_unload_keep_shared_server_bounded() {
        use executor_api::Binding;
        let dir = tempfile::tempdir().expect("tempdir");
        let store = Store::shared(dir.path()).expect("open store");
        let snap_a = write_minimal_q8_checkpoint(&store, 0x11);
        let snap_b = write_minimal_q8_checkpoint(&store, 0x22);

        let mut server = ExecutorServer::with_default_allocator(dir.path().to_path_buf());
        server.set_max_loaded_constructions(Some(1));
        let mut sink = Vec::new();

        let make_load = |construction: &str, snap: &str| {
            Command::Load(Box::new(Load {
                construction: construction.into(),
                tensorfs: None,
                actor: String::new(),
                devices: String::new(),
                models: vec![Binding {
                    store: dir.path().to_string_lossy().into_owned(),
                    snapshot: snap.into(),
                    components: vec!["text_encoder".into()],
                    ..Binding::default()
                }],
                attention_pin: String::new(),
                store_leases: Vec::new(),
            }))
        };

        // Load A: resident count is 1.
        let rep_a = server.handle(make_load("llm-a", &snap_a), &mut sink).unwrap().unwrap();
        assert_eq!(rep_a["ok"], true);
        assert_eq!(rep_a["reused"], false);
        assert_eq!(server.loaded_constructions_lru(), vec!["llm-a"]);

        // Re-loading A is a warm cache hit (`reused: true`).
        let rep_a2 = server.handle(make_load("llm-a", &snap_a), &mut sink).unwrap().unwrap();
        assert_eq!(rep_a2["ok"], true);
        assert_eq!(rep_a2["reused"], true);
        assert_eq!(server.loaded_construction_count(), 1);

        // Loading B with max_loaded=1 evicts A cleanly BEFORE loading B.
        let rep_b = server.handle(make_load("llm-b", &snap_b), &mut sink).unwrap().unwrap();
        assert_eq!(rep_b["ok"], true);
        assert_eq!(rep_b["reused"], false);
        assert_eq!(server.loaded_constructions_lru(), vec!["llm-b"]);
        assert!(!server.constructions.contains_key("llm-a"));

        // Synchronous `Map(Level::Ram)` on `"*"` unloads all constructions while keeping server alive.
        let unload_rep = server
            .handle(
                Command::Map(Map {
                    construction: "*".into(),
                    level: Level::Ram,
                    ..Map::default()
                }),
                &mut sink,
            )
            .unwrap()
            .unwrap();
        assert_eq!(unload_rep["ok"], true);
        assert_eq!(unload_rep["unloaded"], 1);
        assert_eq!(server.loaded_construction_count(), 0);

        // Server stays alive and immediately loads A again without respawning.
        let rep_a3 = server.handle(make_load("llm-a", &snap_a), &mut sink).unwrap().unwrap();
        assert_eq!(rep_a3["ok"], true);
        assert_eq!(rep_a3["reused"], false);
        assert_eq!(server.loaded_constructions_lru(), vec!["llm-a"]);
    }

    #[cfg(not(feature = "llama"))]
    #[test]
    fn multi_client_shared_listener_reuses_loaded_model_across_clients_and_swaps_cleanly() {
        use executor_api::Binding;
        let make_start = || {
            Command::Start(Start {
                devices: String::new(),
                application: "cozy-llm".into(),
                package_interface: PathBuf::new(),
                call_interfaces: vec![],
                constructions: vec![],
                memo: None,
                gpu_memory_limit: None,
                shared: false,
                display_limit: vec![],
                display_pace: None,
                dev: false,
                wasm_module: None,
                wasm_sha256: None,
            })
        };
        let dir = tempfile::tempdir().expect("tempdir");
        let store = Store::shared(dir.path()).expect("open store");
        let snap_a = write_minimal_q8_checkpoint(&store, 0x33);
        let snap_b = write_minimal_q8_checkpoint(&store, 0x44);

        let endpoint = dir.path().join("shared-llama.ipc");
        let listener = LocalListener::bind(&endpoint).expect("bind multi-client listener");

        let mut srv = ExecutorServer::with_default_allocator(dir.path().to_path_buf());
        srv.set_max_loaded_constructions(Some(1));
        let shared = Arc::new(Mutex::new(srv));
        let stop = Arc::new(AtomicBool::new(false));
        let srv_thread = {
            let shared = Arc::clone(&shared);
            let stop = Arc::clone(&stop);
            std::thread::spawn(move || {
                ExecutorServer::serve_listen_multi(
                    shared,
                    listener,
                    Some(Duration::from_millis(250)),
                    stop,
                )
            })
        };

        let send_recv = |stream: &mut LocalStream, cmd: &Command| -> Value {
            write_frame(&mut *stream, cmd).expect("write frame");
            let raw = read_frame(&mut *stream).expect("read").expect("frame");
            serde_json::from_slice(&raw).expect("json")
        };

        // Client 1 (e.g. `fibo-2`): connects, loads Qwen3-4B (`llm-shared-qwen`), then disconnects.
        {
            let mut c1 = connect_local_stream(&endpoint).expect("connect client 1");
            let hello = send_recv(&mut c1, &Command::Hello);
            assert_eq!(hello["ok"], true);
            let start = send_recv(&mut c1, &make_start());
            assert_eq!(start["ok"], true);
            let load = send_recv(
                &mut c1,
                &Command::Load(Box::new(Load {
                    construction: "llm-shared-qwen".into(),
                    tensorfs: None,
                    actor: String::new(),
                    devices: String::new(),
                    models: vec![Binding {
                        store: dir.path().to_string_lossy().into_owned(),
                        snapshot: snap_a.clone(),
                        components: vec!["text_encoder".into()],
                        ..Binding::default()
                    }],
                    attention_pin: String::new(),
                    store_leases: Vec::new(),
                })),
            );
            assert_eq!(load["ok"], true);
            assert_eq!(load["reused"], false);
        }

        // Client 2 (e.g. `krea-2`): connects to the SAME daemon and gets an instant warm hit
        // (`reused: true`) on `llm-shared-qwen`, then swaps to `llm-mistral` (evicting Qwen).
        {
            let mut c2 = connect_local_stream(&endpoint).expect("connect client 2");
            assert_eq!(send_recv(&mut c2, &Command::Hello)["ok"], true);
            assert_eq!(send_recv(&mut c2, &make_start())["ok"], true);
            let load_hit = send_recv(
                &mut c2,
                &Command::Load(Box::new(Load {
                    construction: "llm-shared-qwen".into(),
                    tensorfs: None,
                    actor: String::new(),
                    devices: String::new(),
                    models: vec![Binding {
                        store: dir.path().to_string_lossy().into_owned(),
                        snapshot: snap_a.clone(),
                        components: vec!["text_encoder".into()],
                        ..Binding::default()
                    }],
                    attention_pin: String::new(),
                    store_leases: Vec::new(),
                })),
            );
            assert_eq!(load_hit["ok"], true);
            assert_eq!(
                load_hit["reused"], true,
                "sibling client sharing the same (snapshot, component) must reuse loaded model"
            );

            let load_swap = send_recv(
                &mut c2,
                &Command::Load(Box::new(Load {
                    construction: "llm-mistral".into(),
                    tensorfs: None,
                    actor: String::new(),
                    devices: String::new(),
                    models: vec![Binding {
                        store: dir.path().to_string_lossy().into_owned(),
                        snapshot: snap_b.clone(),
                        components: vec!["text_encoder".into()],
                        ..Binding::default()
                    }],
                    attention_pin: String::new(),
                    store_leases: Vec::new(),
                })),
            );
            assert_eq!(load_swap["ok"], true);
            assert_eq!(load_swap["reused"], false);
        }

        // Idle timeout exits cleanly once 0 clients remain connected; only `llm-mistral` was kept.
        assert_eq!(
            shared.lock().unwrap().loaded_constructions_lru(),
            vec!["llm-mistral"]
        );
        srv_thread.join().expect("join multi server").expect("clean idle exit");
    }

    #[cfg(not(feature = "llama"))]
    mod semantic_cache {
        use super::*;
        use executor_api::{Binding, View};
        use tensorfs::format::{Body, ClassRef, Component, Dtype, Header, Location, Tensor};

        fn qwen(store: &Store, theta: f64, epsilon: f64, template: &str) -> Header {
            let tokenizer = json!({"model": {"vocab": {"a": 0, "b": 1}, "merges": []}});
            let config = json!({
                "model_type": "qwen3", "hidden_size": 32, "intermediate_size": 64,
                "max_position_embeddings": 2048, "num_attention_heads": 4,
                "num_hidden_layers": 1, "vocab_size": 2, "rope_theta": theta,
                "rms_norm_eps": epsilon,
            });
            let chunk = store.put_bytes(&[0x42; 4096]).unwrap();
            let component = Component {
                name: "text_encoder".into(),
                class: ClassRef::new("transformers", "4", "Qwen3ForCausalLM"),
                config: config.as_object().unwrap().clone(),
                tensors: vec![Tensor {
                    key: "model.layers.0.self_attn.q_proj.weight".into(),
                    dtype: Dtype::F32,
                    shape: vec![32, 32],
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: 0,
                        length: 4096,
                    }),
                }],
                assets: BTreeMap::from([
                    (
                        "tokenizer.json".into(),
                        store.put_bytes(tokenizer.to_string().as_bytes()).unwrap(),
                    ),
                    (
                        "chat_template.jinja".into(),
                        store.put_bytes(template.as_bytes()).unwrap(),
                    ),
                ]),
                config_file: None,
            };
            Header::new(vec![chunk], None, vec![component], BTreeMap::new()).unwrap()
        }

        fn binding(store: &Store, header: &Header) -> Binding {
            Binding {
                snapshot: store.put_bytes(&header.to_cbor().unwrap()).unwrap().id(),
                components: vec!["text_encoder".into()],
                ..Binding::default()
            }
        }

        fn load(server: &mut ExecutorServer, name: &str, binding: Binding) -> Value {
            load_bindings(server, name, vec![binding])
        }

        fn load_bindings(server: &mut ExecutorServer, name: &str, models: Vec<Binding>) -> Value {
            let cmd = Load {
                construction: name.into(),
                models,
                actor: String::new(),
                devices: String::new(),
                tensorfs: None,
                attention_pin: String::new(),
                store_leases: Vec::new(),
            };
            let reply = server
                .handle(Command::Load(Box::new(cmd)), &mut Vec::new())
                .unwrap()
                .unwrap();
            assert_eq!(reply["ok"], true, "{reply}");
            reply
        }

        #[test]
        fn normalized_model_settings_distinguish_engines_but_not_prompt_metadata() {
            use crate::loader::GgufValue;
            let dir = tempfile::tempdir().unwrap();
            let store = Store::shared(dir.path()).unwrap();
            let mut server = ExecutorServer::with_default_allocator(dir.path().into());
            let mut open = |name: &str, theta, eps, template: &str| {
                load(
                    &mut server,
                    name,
                    binding(&store, &qwen(&store, theta, eps, template)),
                )
            };
            let base = open("base", 10_000., 1e-6, "original");
            let chat = open("chat", 10_000., 1e-6, "changed");
            assert_eq!(chat["weights_fingerprint"], base["weights_fingerprint"]);
            assert_eq!(chat["reused"], true);
            let theta = open("theta", 20_000., 1e-6, "original");
            let eps = open("epsilon", 10_000., 1e-5, "original");
            let reference = &server.constructions["base"];
            assert_ne!(server.constructions["chat"].plan.kv, reference.plan.kv);
            for (name, reply, key, expected) in [
                ("theta", theta, "qwen3.rope.freq_base", 20_000.),
                (
                    "epsilon",
                    eps,
                    "qwen3.attention.layer_norm_rms_epsilon",
                    1e-5,
                ),
            ] {
                let other = &server.constructions[name];
                let weights = |c: &LoadedConstruction| {
                    compute_llm_weights_fingerprint(&c.checkpoint, c.component.as_deref())
                };
                assert_eq!(weights(reference), weights(other));
                assert_eq!(
                    reference.plan.vocab_tokenizer_fingerprint(),
                    other.plan.vocab_tokenizer_fingerprint()
                );
                assert!(
                    other
                        .plan
                        .kv
                        .contains(&(key.into(), GgufValue::Float32(expected)))
                );
                assert_eq!(reply["reused"], false, "{name}");
                assert_ne!(reply["weights_fingerprint"], base["weights_fingerprint"]);
            }
            assert_eq!(server.resident_weight_count(), 3);
        }

        #[test]
        fn model_config_uses_typed_values_with_stable_key_order() {
            use crate::loader::GgufValue::{Float32, String as Text, Uint32};
            let mut plan = GgufMetadataPlan {
                kv: vec![
                    ("general.architecture".into(), Text("qwen3".into())),
                    ("qwen3.rope.freq_base".into(), Float32(10_000.)),
                ],
                ..Default::default()
            };
            let original = plan.model_config_fingerprint().unwrap();
            plan.kv.reverse();
            assert_eq!(plan.model_config_fingerprint().unwrap(), original);
            plan.kv[0].1 = Uint32(10_000);
            assert_ne!(plan.model_config_fingerprint().unwrap(), original);
            plan.kv[0].1 = Float32(10_000.);
            plan.kv[1].1 = Text("qwen35".into());
            assert_ne!(plan.model_config_fingerprint().unwrap(), original);
        }

        #[test]
        fn direct_gguf_keeps_descriptions_shareable_and_separates_vocab_and_projectors() {
            let dir = tempfile::tempdir().unwrap();
            let store = Store::shared(dir.path()).unwrap();
            let mut server = ExecutorServer::with_default_allocator(dir.path().into());
            let snap = write_minimal_q8_checkpoint(&store, 0x13);
            let ck = store
                .checkpoint_by_digest(snap.strip_prefix("sha256:").unwrap())
                .unwrap();
            let mut variant = |name: &str, theta, bos, projector: &[u8]| {
                let mut component = ck.components()[0].clone();
                let kv = &mut component.config["gguf"];
                kv["general.name"] = json!({"type": "STRING", "value": name});
                kv["general.description"] = json!({"type": "STRING", "value": name});
                kv["tokenizer.chat_template"] = json!({"type": "STRING", "value": name});
                kv["qwen35.rope.freq_base"] = json!({"type": "FLOAT32", "value": theta});
                kv["tokenizer.ggml.bos_token_id"] = json!({"type": "UINT32", "value": bos});
                component.assets.insert(
                    "README.md".into(),
                    store.put_bytes(name.as_bytes()).unwrap(),
                );
                component
                    .assets
                    .insert("mmproj.gguf".into(), store.put_bytes(projector).unwrap());
                let header = Header::new(
                    ck.header().chunks.clone(),
                    None,
                    vec![component],
                    BTreeMap::new(),
                )
                .unwrap();
                load(&mut server, name, binding(&store, &header))
            };
            let base = variant("base", 10_000., 1, b"projector a");
            // The two theta values round to the same effective GGUF float32.
            let metadata = variant("metadata", 10_000.000_01, 1, b"projector a");
            assert_eq!(metadata["reused"], true);
            assert_eq!(metadata["weights_fingerprint"], base["weights_fingerprint"]);
            for distinct in [
                variant("theta", 20_000., 1, b"projector a"),
                variant("vocab", 10_000., 2, b"projector a"),
                variant("projector", 10_000., 1, b"projector b"),
            ] {
                assert_eq!(distinct["reused"], false);
                assert_ne!(distinct["weights_fingerprint"], base["weights_fingerprint"]);
            }
        }

        enum Projection {
            Original,
            Reordered,
            Permuted,
            Redirected,
        }

        // Keep the two source tensors constant, and vary only their GGUF projection.
        fn imported_qk(store: &Store, projection: Projection) -> Binding {
            let mut chunks = vec![];
            let mut component = Component {
                name: "text_encoder".into(),
                ..Default::default()
            };
            let mut rows = vec![];
            let reordered = matches!(projection, Projection::Reordered | Projection::Redirected);
            for (idx, key) in ["q", "k"].into_iter().enumerate() {
                let data: Vec<_> = (0..4)
                    .flat_map(|i| ((4 * idx + i) as f32).to_le_bytes())
                    .collect();
                chunks.push(store.put_bytes(&data).unwrap());
                component.tensors.push(Tensor {
                    key: key.into(),
                    dtype: Dtype::F32,
                    shape: vec![4, 1],
                    body: Body::Data(Location {
                        chunk: (if reordered { 1 - idx } else { idx }) as u64,
                        offset: 0,
                        length: 16,
                    }),
                });
                let from = if matches!(projection, Projection::Redirected) {
                    ["k", "q"][idx]
                } else {
                    key
                };
                rows.push(json!({
                    "name": format!("blk.0.attn_{key}.weight"), "type": "f32", "ne": [1,4],
                    "from": [["text_encoder", from, ""]]
                }));
            }
            if matches!(projection, Projection::Permuted) {
                rows[0]["permute"] = json!(1);
            }
            if reordered {
                chunks.reverse();
                rows.reverse();
            }
            let asset = json!({
                "version": 3, "kv": [["general.architecture", "STRING", "llama"]], "tensors": rows
            });
            component.assets.insert(
                "model.gguf.json".into(),
                store.put_bytes(asset.to_string().as_bytes()).unwrap(),
            );
            binding(
                store,
                &Header::new(chunks, None, vec![component], BTreeMap::new()).unwrap(),
            )
        }

        fn assert_distinct_q_rows(projection: Projection, expected: [f32; 4]) {
            let dir = tempfile::tempdir().unwrap();
            let store = Store::shared(dir.path()).unwrap();
            let mut server = ExecutorServer::with_default_allocator(dir.path().into());
            let base = load(
                &mut server,
                "base",
                imported_qk(&store, Projection::Original),
            );
            let reordered = load(
                &mut server,
                "order",
                imported_qk(&store, Projection::Reordered),
            );
            assert_eq!(reordered["reused"], true);
            // For swapped sources, reverse the chunk table too. This preserves Q's
            // physical index while changing which content it designates.
            let variant = load(&mut server, "other", imported_qk(&store, projection));
            let a = &server.constructions["base"];
            let b = &server.constructions["other"];
            assert_eq!(a.plan.kv, b.plan.kv);
            let weights = |c: &LoadedConstruction| {
                compute_llm_weights_fingerprint(&c.checkpoint, c.component.as_deref())
            };
            assert_eq!(weights(a), weights(b));
            let read = |c: &LoadedConstruction| {
                let mut bytes = [0; 16];
                c.plan
                    .read_tensor_bytes(&c.checkpoint, "blk.0.attn_q.weight", &mut bytes)
                    .unwrap();
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&x| f32::from_le_bytes(x))
                    .collect::<Vec<_>>()
            };
            assert_eq!(read(a), [0., 1., 2., 3.]);
            assert_eq!(read(b), expected);
            assert_eq!(variant["reused"], false, "Q rows changed to {expected:?}");
            assert_ne!(base["weights_fingerprint"], variant["weights_fingerprint"]);
        }

        #[test]
        fn imported_gguf_permuted_q_rows_need_a_different_engine() {
            assert_distinct_q_rows(Projection::Permuted, [0., 2., 1., 3.]);
        }

        #[test]
        fn imported_gguf_resolved_sources_need_a_different_engine() {
            assert_distinct_q_rows(Projection::Redirected, [4., 5., 6., 7.]);
        }

        #[test]
        fn repeated_name_resolves_adapter_component_before_sharing() {
            let dir = tempfile::tempdir().unwrap();
            let store = Store::shared(dir.path()).unwrap();
            let mut server = ExecutorServer::with_default_allocator(dir.path().into());
            let base = binding(&store, &qwen(&store, 10_000., 1e-6, "same"));
            let factor = |suffix: &str, shape, offset| Tensor {
                key: format!("model.layers.0.self_attn.q_proj.lora_{suffix}.weight"),
                dtype: Dtype::F32,
                shape,
                body: Body::Data(Location {
                    chunk: 0,
                    offset,
                    length: 128,
                }),
            };
            let adapter = |name: &str| Component {
                name: name.into(),
                class: ClassRef::new("peft", "1", "Lora"),
                tensors: vec![factor("A", vec![1, 32], 0), factor("B", vec![32, 1], 4096)],
                ..Default::default()
            };
            let header = Header::new(
                vec![store.put_bytes(&[0; 4096 + 128]).unwrap()],
                None,
                vec![adapter("a"), adapter("b")],
                BTreeMap::new(),
            )
            .unwrap();
            let mut lora = binding(&store, &header);
            let mut apply = |component: &str| {
                lora.components = vec![component.into()];
                load_bindings(&mut server, "same", vec![base.clone(), lora.clone()])
            };
            let first = apply("a");
            assert_eq!(apply("a")["reused"], true);
            let second = apply("b");
            assert_eq!(second["reused"], false);
            assert_ne!(first["weights_fingerprint"], second["weights_fingerprint"]);
        }

        #[test]
        fn name_hit_must_not_mask_a_different_inline_header() {
            let dir = tempfile::tempdir().unwrap();
            let store = Store::shared(dir.path()).unwrap();
            let mut server = ExecutorServer::with_default_allocator(dir.path().into());
            let original = binding(&store, &qwen(&store, 10_000., 1e-6, "same"));
            let base = load(&mut server, "same", original.clone());
            let view = View {
                header: base64::engine::general_purpose::STANDARD
                    .encode(qwen(&store, 20_000., 1e-6, "same").to_cbor().unwrap()),
                own: vec![],
            };
            for snapshot in [String::new(), original.snapshot.clone()] {
                let inline = Binding {
                    snapshot,
                    view: Some(view.clone()),
                    ..original.clone()
                };
                let reply = load(&mut server, "same", inline);
                assert_eq!(reply["reused"], false);
                assert_ne!(reply["weights_fingerprint"], base["weights_fingerprint"]);
                let restored = load(&mut server, "same", original.clone());
                assert_eq!(restored["weights_fingerprint"], base["weights_fingerprint"]);
            }
        }

        #[test]
        fn name_hit_must_not_mask_a_component_change_within_the_same_snapshot() {
            let dir = tempfile::tempdir().unwrap();
            let store = Store::shared(dir.path()).unwrap();
            let mut server = ExecutorServer::with_default_allocator(dir.path().into());
            let header = qwen(&store, 10_000., 1e-6, "same");
            let first = header.components()[0].clone();
            let mut second = first.clone();
            second.name = "other".into();
            second.config.insert("rope_theta".into(), json!(20_000.));
            let combined =
                Header::new(header.chunks, None, vec![first, second], BTreeMap::new()).unwrap();
            let mut b = binding(&store, &combined);
            let original = load(&mut server, "same", b.clone());
            assert_eq!(load(&mut server, "same", b.clone())["reused"], true);
            b.components = vec!["other".into()];
            let result = load(&mut server, "same", b);
            assert_eq!(
                server.constructions["same"].component.as_deref(),
                Some("other")
            );
            assert_eq!(result["reused"], false);
            assert_ne!(
                result["weights_fingerprint"],
                original["weights_fingerprint"]
            );
        }
    }

    #[cfg(not(feature = "llama"))]
    #[test]
    fn weight_hash_keying_reuses_resident_weights_across_differing_tokenizer_metadata() {
        use executor_api::Binding;
        use tensorfs::format::{Body, ClassRef, Component, Config, Dtype, Encoding, Header, Part, Tensor};

        let dir = tempfile::tempdir().expect("tempdir");
        let store = Store::shared(dir.path()).expect("open store");

        let write_variant = |seed_byte: u8, chat_tpl: &str, tok_cfg_tag: &str| -> String {
            let chunk_ref = store.put_bytes(&vec![seed_byte; 34]).expect("put chunk");
            let tpl_ref = store.put_bytes(chat_tpl.as_bytes()).expect("put tpl");
            let tok_cfg_ref = store
                .put_bytes(
                    serde_json::to_vec(&json!({
                        "tokenizer_class": "Qwen2TokenizerFast",
                        "variant": tok_cfg_tag,
                    }))
                    .unwrap()
                    .as_slice(),
                )
                .expect("put tok_cfg");
            let mut gguf_kv = serde_json::Map::new();
            gguf_kv.insert(
                "general.architecture".into(),
                json!({"type": "STRING", "value": "qwen35"}),
            );
            let mut config = Config::new();
            config.insert("gguf".into(), Value::Object(gguf_kv));
            let mut assets = BTreeMap::new();
            assets.insert("chat_template.jinja".into(), tpl_ref);
            assets.insert("tokenizer_config.json".into(), tok_cfg_ref);
            let header = Header::new(
                vec![chunk_ref],
                None,
                vec![Component {
                    name: "text_encoder".into(),
                    class: ClassRef::new("cozy", "0", "ggml"),
                    config,
                    tensors: vec![Tensor {
                        key: "blk.0.attn_q.weight".into(),
                        dtype: Dtype::F32,
                        shape: vec![1, 32],
                        body: Body::Encoded {
                            encoding: Encoding {
                                scheme: "ggml.q8_0".into(),
                                params: BTreeMap::from([("block_size".into(), 32u64.into())]),
                            },
                            parts: vec![Part {
                                role: "blocks".into(),
                                dtype: Dtype::U8,
                                shape: vec![1, 1, 34],
                                chunk: 0,
                                offset: 0,
                                length: 34,
                            }],
                        },
                    }],
                    assets,
                    config_file: None,
                }],
                BTreeMap::new(),
            )
            .expect("header");
            store
                .put_bytes(&header.to_cbor().expect("cbor"))
                .expect("put header")
                .id()
        };

        // Three checkpoints: heretic & fibo share IDENTICAL weights (0x55) with different
        // tokenizer_config.json + chat_template.jinja; mistral has distinct weights (0x99).
        let snap_heretic = write_variant(0x55, "heretic-template", "heretic");
        let snap_fibo = write_variant(0x55, "fibo-template", "fibo");
        let snap_mistral = write_variant(0x99, "mistral-template", "mistral");
        assert_ne!(snap_heretic, snap_fibo, "header digests must differ");

        let mut server = ExecutorServer::with_default_allocator(dir.path().to_path_buf());
        server.set_max_loaded_constructions(Some(1));
        let mut sink = Vec::new();

        let make_load = |construction: &str, snap: &str| {
            Command::Load(Box::new(Load {
                construction: construction.into(),
                tensorfs: None,
                actor: String::new(),
                devices: String::new(),
                models: vec![Binding {
                    store: dir.path().to_string_lossy().into_owned(),
                    snapshot: snap.into(),
                    components: vec!["text_encoder".into()],
                    ..Binding::default()
                }],
                attention_pin: String::new(),
                store_leases: Vec::new(),
            }))
        };

        // 1. Cold load `heretic`: loads weights once (`reused: false`, `weights_reused: false`).
        let rep_h = server
            .handle(make_load("llm-heretic", &snap_heretic), &mut sink)
            .unwrap()
            .unwrap();
        assert_eq!(rep_h["ok"], true);
        assert_eq!(rep_h["reused"], false);
        assert_eq!(rep_h["weights_reused"], false);
        assert_eq!(server.resident_weight_count(), 1);
        assert_eq!(server.constructions["llm-heretic"].snapshot, snap_heretic);

        // 2. Load `fibo` (different header SHA, different chat_template/tokenizer_config, SAME
        //    weights!) under a distinct construction name: MUST hit resident weight pool with
        //    0s weight reload (`reused: true`, `weights_reused: true`, `resident_weight_count == 1`).
        let rep_f = server
            .handle(make_load("llm-fibo", &snap_fibo), &mut sink)
            .unwrap()
            .unwrap();
        assert_eq!(rep_f["ok"], true);
        assert_eq!(rep_f["reused"], true);
        assert_eq!(rep_f["weights_reused"], true);
        assert_eq!(rep_f["weights_fingerprint"], rep_h["weights_fingerprint"]);
        assert_eq!(server.resident_weight_count(), 1);
        assert_eq!(server.constructions["llm-fibo"].snapshot, snap_fibo);

        // 3. Releasing `llm-heretic` keeps the shared GPU weights alive for `llm-fibo`.
        server
            .handle(
                Command::Release(Release {
                    constructions: vec!["llm-heretic".into()],
                }),
                &mut sink,
            )
            .unwrap();
        assert_eq!(server.resident_weight_count(), 1);
        assert!(server.constructions.contains_key("llm-fibo"));

        // 4. Loading `fibo` again under the same weight-keyed name with `heretic`'s snapshot
        //    updates the construction binding while reusing the resident weights (`0s`).
        let rep_refresh = server
            .handle(make_load("llm-fibo", &snap_heretic), &mut sink)
            .unwrap()
            .unwrap();
        assert_eq!(rep_refresh["ok"], true);
        assert_eq!(rep_refresh["reused"], true);
        assert_eq!(rep_refresh["weights_reused"], true);
        assert_eq!(server.constructions["llm-fibo"].snapshot, snap_heretic);

        // 5. Loading `mistral` (distinct weight bytes) evicts the old weight set cleanly under
        //    `max_loaded_constructions = Some(1)` and loads the replacement (`reused: false`).
        let rep_m = server
            .handle(make_load("llm-mistral", &snap_mistral), &mut sink)
            .unwrap()
            .unwrap();
        assert_eq!(rep_m["ok"], true);
        assert_eq!(rep_m["reused"], false);
        assert_eq!(rep_m["weights_reused"], false);
        assert_ne!(rep_m["weights_fingerprint"], rep_h["weights_fingerprint"]);
        assert_eq!(server.resident_weight_count(), 1);
        assert_eq!(server.loaded_constructions_lru(), vec!["llm-mistral"]);
    }

    #[cfg(not(feature = "llama"))]
    #[test]
    fn weight_hash_keying_does_not_reuse_non_vision_slot_when_vision_mmproj_is_required() {
        use executor_api::Binding;
        use tensorfs::format::{Body, ClassRef, Component, Config, Dtype, Header, Location, Tensor};

        let store_dir = tempfile::tempdir().expect("store dir");
        let root_dir = tempfile::tempdir().expect("root dir");
        let store = Store::shared(store_dir.path()).expect("open store");

        let mut buf = Vec::new();
        let mut tensors = Vec::new();
        let mut push_f32 = |key: &str, shape: Vec<u64>, vals: &[f32]| {
            let aligned = buf.len().next_multiple_of(4096);
            buf.resize(aligned, 0);
            let offset = buf.len() as u64;
            for &v in vals {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            tensors.push(Tensor {
                key: key.to_owned(),
                dtype: Dtype::F32,
                shape,
                body: Body::Data(Location {
                    chunk: 0,
                    offset,
                    length: (vals.len() * 4) as u64,
                }),
            });
        };

        push_f32("model.language_model.embed_tokens.weight", vec![8, 6], &[0.1; 48]);
        push_f32("model.visual.patch_embed.proj.weight", vec![4, 3, 2, 2, 2], &[0.5; 96]);
        push_f32("model.visual.patch_embed.proj.bias", vec![4], &[0.0; 4]);
        push_f32("model.visual.pos_embed.weight", vec![16, 4], &[0.25; 64]);
        push_f32("model.visual.merger.norm.weight", vec![4], &[1.0; 4]);
        push_f32("model.visual.merger.norm.bias", vec![4], &[0.0; 4]);
        push_f32("model.visual.merger.linear_fc1.weight", vec![16, 16], &[0.25; 256]);
        push_f32("model.visual.merger.linear_fc1.bias", vec![16], &[0.0; 16]);
        push_f32("model.visual.merger.linear_fc2.weight", vec![6, 16], &[0.25; 96]);
        push_f32("model.visual.merger.linear_fc2.bias", vec![6], &[0.0; 6]);

        let chunk_ref = store.put_bytes(&buf).expect("put chunk");

        let make_header = |with_vision_config: bool| -> String {
            let mut gguf_kv = serde_json::Map::new();
            gguf_kv.insert(
                "general.architecture".into(),
                json!({"type": "STRING", "value": "qwen3vl"}),
            );
            let mut config = Config::new();
            config.insert("gguf".into(), Value::Object(gguf_kv));
            if with_vision_config {
                config.insert(
                    "architectures".into(),
                    json!(["Qwen3VLForConditionalGeneration"]),
                );
                config.insert(
                    "vision_config".into(),
                    json!({
                        "depth": 1,
                        "hidden_size": 4,
                        "intermediate_size": 8,
                        "num_heads": 2,
                        "out_hidden_size": 6,
                        "patch_size": 2,
                        "spatial_merge_size": 2,
                        "num_position_embeddings": 16,
                    }),
                );
            }
            let header = Header::new(
                vec![chunk_ref.clone()],
                None,
                vec![Component {
                    name: "text_encoder".into(),
                    class: ClassRef::new("cozy", "0", "ggml"),
                    config,
                    tensors: tensors.clone(),
                    assets: BTreeMap::new(),
                    config_file: None,
                }],
                BTreeMap::new(),
            )
            .expect("header");
            store.put_bytes(&header.to_cbor().unwrap()).unwrap().id()
        };

        // Identical weight tensors: `snap_text_only` has no vision_config (`mmproj_path == None`),
        // while `snap_vision` declares Qwen3-VL vision_config (`needs_mmproj == true`).
        let snap_text_only = make_header(false);
        let snap_vision = make_header(true);
        assert_ne!(snap_text_only, snap_vision);

        let mut server = ExecutorServer::with_default_allocator(root_dir.path().to_path_buf());
        server.set_max_loaded_constructions(Some(1));
        let mut sink = Vec::new();

        let make_load = |construction: &str, snap: &str| {
            Command::Load(Box::new(Load {
                construction: construction.into(),
                tensorfs: None,
                actor: String::new(),
                devices: String::new(),
                models: vec![Binding {
                    store: store_dir.path().to_string_lossy().into_owned(),
                    snapshot: snap.into(),
                    components: vec!["text_encoder".into()],
                    ..Binding::default()
                }],
                attention_pin: String::new(),
                store_leases: Vec::new(),
            }))
        };

        // 1. Load non-vision checkpoint first -> resident slot has `mmproj_path == None`.
        let rep1 = server
            .handle(make_load("llm-text", &snap_text_only), &mut sink)
            .unwrap()
            .unwrap();
        assert_eq!(rep1["ok"], true);
        assert_eq!(rep1["reused"], false);
        assert!(server.constructions["llm-text"].mmproj_path.is_none());
        assert_eq!(server.resident_weight_count(), 1);

        // 2. Load vision checkpoint with IDENTICAL weight tensors -> MUST NOT reuse non-vision
        //    slot! Must upgrade cleanly to a vision-capable slot (deferring mmproj disk synthesis
        //    until first multimodal attach).
        let rep2 = server
            .handle(make_load("llm-vision", &snap_vision), &mut sink)
            .unwrap()
            .unwrap();
        assert_eq!(rep2["ok"], true);
        assert_eq!(
            rep2["reused"], false,
            "non-vision resident slot must NOT be reused when incoming checkpoint needs mmproj"
        );
        assert_eq!(rep2["weights_reused"], false);
        assert_eq!(rep2["weights_fingerprint"], rep1["weights_fingerprint"]);
        assert_eq!(
            server.constructions["llm-vision"].mmproj_source,
            MmprojSource::DeferredSynthesized
        );
        assert!(server.constructions["llm-vision"].mmproj_path.is_none());
        server
            .ensure_construction_mmproj_attached("llm-vision")
            .expect("lazy mmproj synthesis on vision slot");
        assert!(server.constructions["llm-vision"].mmproj_path.is_some());
        assert_eq!(server.resident_weight_count(), 1);

        // 3. Subsequent text-only load with the same weights CAN reuse the vision-capable slot
        //    and MUST still report `facts.filled_bytes` + `facts.allocator_bytes`!
        let rep3 = server
            .handle(make_load("llm-text-2", &snap_text_only), &mut sink)
            .unwrap()
            .unwrap();
        assert_eq!(rep3["ok"], true);
        assert_eq!(rep3["reused"], true);
        assert_eq!(rep3["weights_reused"], true);
        assert!(
            rep3["facts"]["filled_bytes"].as_u64().unwrap_or(0) > 0,
            "reused load must report filled_bytes in facts"
        );
        assert!(rep3["facts"]["allocator_bytes"].as_i64().is_some());
        assert_eq!(server.resident_weight_count(), 1);
    }

    #[test]
    fn prepare_request_parses_and_validates_optional_n_ctx() {
        let gen_ok = GenerationRequest::from_payload(&json!({
            "prompt": "expand prompt",
            "max_tokens": 4096,
            "n_ctx": 12288
        }))
        .expect("valid n_ctx on generate");
        assert_eq!(gen_ok.n_ctx, Some(12288));

        let gen_long = GenerationRequest::from_payload(&json!({
            "prompt": "long context prompt",
            "max_tokens": 4096,
            "n_ctx": 131_072
        }))
        .expect("long-context n_ctx <= MAX_EXPLICIT_N_CTX must be accepted");
        assert_eq!(gen_long.n_ctx, Some(131_072));

        let gen_default = GenerationRequest::from_payload(&json!({
            "prompt": "short prompt",
            "max_tokens": 64
        }))
        .expect("omitted n_ctx defaults to None");
        assert_eq!(gen_default.n_ctx, None);

        assert!(GenerationRequest::from_payload(&json!({
            "prompt": "bad",
            "n_ctx": 0
        }))
        .is_err());
        assert!(GenerationRequest::from_payload(&json!({
            "prompt": "bad",
            "n_ctx": 999_999
        }))
        .is_err());

        let hs_ok = HiddenStateRequest::from_payload(&json!({
            "prompt": "multimodal",
            "n_ctx": 8192
        }))
        .expect("valid n_ctx on encode_hidden_states");
        assert_eq!(hs_ok.spec.n_ctx, Some(8192));
    }

    #[cfg(not(feature = "llama"))]
    #[test]
    fn transcoded_qwen3vl_disk_cache_hits_after_map_ram_eviction_and_preserves_mmproj() {
        use executor_api::Binding;
        use tensorfs::format::{
            Body, ClassRef, Component, Config, Dtype, Encoding, Header, Location, Part, Tensor,
        };

        let store_dir = tempfile::tempdir().expect("store dir");
        let root_dir = tempfile::tempdir().expect("root dir");
        let store = Store::shared(store_dir.path()).expect("open store");

        let mut buf = Vec::<u8>::new();
        let mut tensors = Vec::new();

        // Transcoded `int8.rowwise` language-model weight (triggers `<root>/gguf-cache/`).
        let w_off = buf.len() as u64;
        for i in 0..(2 * 32) {
            buf.push(((i as i8).wrapping_mul(3)) as u8);
        }
        buf.resize(buf.len().next_multiple_of(4096), 0);
        let s_off = buf.len() as u64;
        buf.extend_from_slice(&0.02f32.to_le_bytes());
        buf.extend_from_slice(&0.03f32.to_le_bytes());
        buf.resize(buf.len().next_multiple_of(4096), 0);
        tensors.push(Tensor {
            key: "blk.0.attn_q.weight".into(),
            dtype: Dtype::BF16,
            shape: vec![2, 32],
            body: Body::Encoded {
                encoding: Encoding {
                    scheme: "int8.rowwise".into(),
                    params: BTreeMap::new(),
                },
                parts: vec![
                    Part {
                        role: "weight".into(),
                        dtype: Dtype::I8,
                        shape: vec![2, 32],
                        chunk: 0,
                        offset: w_off,
                        length: 64,
                    },
                    Part {
                        role: "scale".into(),
                        dtype: Dtype::F32,
                        shape: vec![2],
                        chunk: 0,
                        offset: s_off,
                        length: 8,
                    },
                ],
            },
        });

        let mut push_f32 = |key: &str, shape: Vec<u64>, vals: &[f32]| {
            let aligned = buf.len().next_multiple_of(4096);
            buf.resize(aligned, 0);
            let offset = buf.len() as u64;
            for &v in vals {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            tensors.push(Tensor {
                key: key.to_owned(),
                dtype: Dtype::F32,
                shape,
                body: Body::Data(Location {
                    chunk: 0,
                    offset,
                    length: (vals.len() * 4) as u64,
                }),
            });
        };

        // Vision encoder tensors for Qwen3-VL `mmproj-cache` synthesis alongside text LLM cache.
        push_f32("model.visual.patch_embed.proj.weight", vec![4, 3, 2, 2, 2], &[0.5; 96]);
        push_f32("model.visual.patch_embed.proj.bias", vec![4], &[0.0; 4]);
        push_f32("model.visual.pos_embed.weight", vec![16, 4], &[0.25; 64]);
        push_f32("model.visual.merger.norm.weight", vec![4], &[1.0; 4]);
        push_f32("model.visual.merger.norm.bias", vec![4], &[0.0; 4]);
        push_f32("model.visual.merger.linear_fc1.weight", vec![16, 16], &[0.25; 256]);
        push_f32("model.visual.merger.linear_fc1.bias", vec![16], &[0.0; 16]);
        push_f32("model.visual.merger.linear_fc2.weight", vec![6, 16], &[0.25; 96]);
        push_f32("model.visual.merger.linear_fc2.bias", vec![6], &[0.0; 6]);

        let chunk_ref = store.put_bytes(&buf).expect("put chunk");

        let mut gguf_kv = serde_json::Map::new();
        gguf_kv.insert(
            "general.architecture".into(),
            json!({"type": "STRING", "value": "qwen3vl"}),
        );
        gguf_kv.insert(
            "qwen3vl.block_count".into(),
            json!({"type": "UINT32", "value": 1}),
        );
        let mut config = Config::new();
        config.insert("gguf".into(), Value::Object(gguf_kv));
        config.insert(
            "architectures".into(),
            json!(["Qwen3VLForConditionalGeneration"]),
        );
        config.insert(
            "vision_config".into(),
            json!({
                "depth": 1,
                "hidden_size": 4,
                "intermediate_size": 8,
                "num_heads": 2,
                "out_hidden_size": 6,
                "patch_size": 2,
                "spatial_merge_size": 2,
                "num_position_embeddings": 16,
            }),
        );

        let header = Header::new(
            vec![chunk_ref],
            None,
            vec![Component {
                name: "text_encoder".into(),
                class: ClassRef::new("cozy", "0", "ggml"),
                config,
                tensors,
                assets: BTreeMap::new(),
                config_file: None,
            }],
            BTreeMap::new(),
        )
        .expect("header");
        let snap = store.put_bytes(&header.to_cbor().unwrap()).unwrap().id();

        let mut server = ExecutorServer::with_default_allocator(root_dir.path().to_path_buf())
            .with_gguf_cache_config(GgufCacheConfig {
                enabled: true,
                max_cache_bytes: Some(64 * 1024 * 1024),
                min_free_headroom_bytes: 0,
            });
        let mut sink = Vec::new();

        let make_load = || {
            Command::Load(Box::new(Load {
                construction: "qwen3vl".into(),
                tensorfs: None,
                actor: String::new(),
                devices: String::new(),
                models: vec![Binding {
                    store: store_dir.path().to_string_lossy().into_owned(),
                    snapshot: snap.clone(),
                    components: vec!["text_encoder".into()],
                    ..Binding::default()
                }],
                attention_pin: String::new(),
                store_leases: Vec::new(),
            }))
        };
        let make_evict = |req_id: &str| {
            Command::Map(Map {
                request_id: req_id.into(),
                construction: "qwen3vl".into(),
                level: Level::Ram,
                ..Map::default()
            })
        };

        // 1. Cold load -> cache miss, commits `<root>/gguf-cache/*.gguf`, defers `mmproj` until
        //    multimodal attach.
        let rep1 = server.handle(make_load(), &mut sink).unwrap().unwrap();
        assert_eq!(rep1["ok"], true);
        assert_eq!(rep1["gguf_cache_hit"], false);
        assert_eq!(
            server.constructions["qwen3vl"].mmproj_source,
            MmprojSource::DeferredSynthesized
        );
        assert!(server.constructions["qwen3vl"].mmproj_path.is_none());
        server
            .ensure_construction_mmproj_attached("qwen3vl")
            .expect("lazy mmproj synthesis on first multimodal attach");
        let mmproj1 = server.constructions["qwen3vl"]
            .mmproj_path
            .clone()
            .expect("mmproj must be synthesized and attached on multimodal invoke");

        let cache_dir = root_dir.path().join(crate::gguf_cache::GGUF_CACHE_DIR);
        let cached_files: Vec<PathBuf> = fs::read_dir(&cache_dir)
            .expect("gguf-cache dir created")
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|e| e == "gguf"))
            .collect();
        assert_eq!(cached_files.len(), 1, "exactly one cached GGUF file must exist");

        // 2. Evict to RAM (simulating consumer GPU `LlmClientCheckout::drop`), then reload ->
        //    MUST hit disk cache (`gguf_cache_hit: true`) AND preserve identical `mmproj_path`
        //    when lazily attached!
        let evict1 = server.handle(make_evict("ev1"), &mut sink).unwrap().unwrap();
        assert_eq!(evict1["ok"], true);
        assert_eq!(server.resident_weight_count(), 0);

        let rep2 = server.handle(make_load(), &mut sink).unwrap().unwrap();
        assert_eq!(rep2["ok"], true);
        assert_eq!(rep2["reused"], false);
        assert_eq!(
            rep2["gguf_cache_hit"], true,
            "warm reload after Map(Level::Ram) must hit disk GGUF cache"
        );
        server
            .ensure_construction_mmproj_attached("qwen3vl")
            .expect("cached mmproj attach after gguf cache hit");
        assert_eq!(
            server.constructions["qwen3vl"].mmproj_path.as_ref(),
            Some(&mmproj1),
            "mmproj attachment must be identical on GGUF cache hit"
        );

        // 3. Corrupt cached `.gguf` + evict + reload -> MUST detect corruption, delete bad file,
        //    fall back (`gguf_cache_hit: false`), rebuild a valid cache entry, and preserve `mmproj`!
        fs::write(&cached_files[0], b"CORRUPT").unwrap();
        let evict2 = server.handle(make_evict("ev2"), &mut sink).unwrap().unwrap();
        assert_eq!(evict2["ok"], true);

        let rep3 = server.handle(make_load(), &mut sink).unwrap().unwrap();
        assert_eq!(rep3["ok"], true);
        assert_eq!(
            rep3["gguf_cache_hit"], false,
            "corrupt cached GGUF must miss and fall back to checkpoint load"
        );
        server
            .ensure_construction_mmproj_attached("qwen3vl")
            .expect("cached mmproj attach after fallback load");
        assert_eq!(
            server.constructions["qwen3vl"].mmproj_path.as_ref(),
            Some(&mmproj1)
        );
        assert!(
            fs::metadata(&cached_files[0]).unwrap().len() > 24,
            "fallback load must rebuild a valid cached GGUF entry"
        );
    }

    #[test]
    fn cached_gguf_load_error_preserves_cache_on_context_init_and_vision_but_evicts_on_model_load()
    {
        let dir = tempfile::tempdir().expect("tempdir");
        let cached = dir.path().join("healthy_v1.gguf");
        fs::write(&cached, b"GGUF-healthy-payload").expect("write cached gguf");

        // 1. `ContextInit` (e.g. KV cache OOM) MUST preserve the healthy cached `.gguf` on disk
        //    and surface a refusal directly instead of deleting 25-30 GB of healthy cache!
        let ctx_refusal = handle_cached_gguf_load_error(
            &cached,
            "qwen3vl-32b",
            "text_encoder",
            EngineError::ContextInit("llama_init_from_model returned null".into()),
        )
        .expect("ContextInit must return refusal directly");
        assert_eq!(ctx_refusal["ok"], false);
        assert_eq!(ctx_refusal["code"], "model_load_failed");
        assert!(
            cached.exists(),
            "ContextInit failure must NOT delete healthy cached GGUF"
        );

        // 2. `Vision` (mmproj failure) MUST also preserve the healthy cached `.gguf`.
        let vis_refusal = handle_cached_gguf_load_error(
            &cached,
            "qwen3vl-32b",
            "text_encoder",
            EngineError::Vision(crate::vision::VisionError::Mtmd("mmproj failed".into())),
        )
        .expect("Vision error must return refusal directly");
        assert_eq!(vis_refusal["ok"], false);
        assert!(
            cached.exists(),
            "Vision failure must NOT delete healthy cached GGUF"
        );

        // 3. `ModelLoad` (unreadable / corrupt GGUF) MUST delete the bad file and return `None`
        //    so `on_load` falls back seamlessly to TensorFS checkpoint loading.
        let fallback = handle_cached_gguf_load_error(
            &cached,
            "qwen3vl-32b",
            "text_encoder",
            EngineError::ModelLoad("llama_model_load_from_file returned null".into()),
        );
        assert!(
            fallback.is_none(),
            "ModelLoad failure must trigger checkpoint fallback"
        );
        assert!(
            !cached.exists(),
            "ModelLoad failure must delete corrupt cached GGUF"
        );
    }

    #[test]
    fn rpc_memory_snapshot_piggybacked_on_hello_start_and_map_ram() {
        let dir = tempfile::tempdir().expect("tempdir");
        let bridge = AllocatorBridge::new(Arc::new(AccountingBackend::new()), Some(16 << 20));
        let ptr = bridge.alloc(0, 4 << 20).expect("alloc 4 MiB");

        let (mut client, server_stream) = platform::ipc::pair().expect("ipc pair");
        let root = dir.path().to_path_buf();
        let bridge_for_server = Arc::clone(&bridge);
        let srv = std::thread::spawn(move || {
            let mut server = ExecutorServer::new(root, bridge_for_server);
            server.serve_ipc(server_stream).expect("serve_ipc");
        });

        let read_reply = |stream: &mut platform::ipc::LocalStream| -> Value {
            let raw = read_frame(stream).expect("read_frame").expect("non-eof");
            serde_json::from_slice(&raw).expect("valid json")
        };

        // 1. Hello reports authoritative live_bytes = 4 MiB.
        write_frame(&mut client, &json!({"cmd": "hello"})).unwrap();
        let hello = read_reply(&mut client);
        assert_eq!(hello["ok"], true);
        assert_eq!(hello["memory"]["vram_live_bytes"], 4 << 20);
        assert_eq!(hello["memory"]["allocator"]["live_bytes"], 4 << 20);
        assert_eq!(hello["memory"]["allocator"]["active_allocations"], 1);
        assert_eq!(hello["memory"]["loaded_constructions"], 0);
        #[cfg(target_os = "linux")]
        assert!(
            hello["memory"]["host_rss_bytes"]
                .as_u64()
                .is_some_and(|b| b > 0)
        );

        // 2. Start piggybacks memory snapshot cleanly.
        write_frame(&mut client, &json!({"cmd": "start", "devices": "cuda:0"})).unwrap();
        let start = read_reply(&mut client);
        assert_eq!(start["ok"], true);
        assert_eq!(start["memory"]["vram_live_bytes"], 4 << 20);
        assert_eq!(start["memory"]["device"], 0);

        // 3. Free the allocation and send Map(Level::Ram) -> piggybacks 0 live_bytes directly!
        assert!(bridge.free(0, ptr, 4 << 20));
        write_frame(
            &mut client,
            &json!({"cmd": "map", "construction": "*", "level": "ram"}),
        )
        .unwrap();
        let map_reply = read_reply(&mut client);
        assert_eq!(map_reply["ok"], true);
        assert_eq!(map_reply["memory"]["vram_live_bytes"], 0);
        assert_eq!(map_reply["memory"]["allocator"]["live_bytes"], 0);
        assert_eq!(map_reply["memory"]["allocator"]["active_allocations"], 0);

        drop(client);
        srv.join().unwrap();
    }

    #[test]
    fn qwen_vlm_ipc_ask_batched_caption_and_write_roundtrip() {
        use crate::engine::GenerationStats;
        use tensorfs_tools::format::decode::ggml::Type as GgmlType;
        use tensorfs::format::{
            Body, ClassRef, Component, Config, Dtype, Encoding, Header, Part, Tensor,
        };

        let dir = tempfile::tempdir().expect("tempdir");
        let store = Store::shared(dir.path()).expect("open store");
        let chunk = vec![0x5Au8; 4096];
        let chunk_ref = store.put_bytes(&chunk).expect("put chunk");
        let q8_0 = GgmlType::by_name("q8_0").expect("q8_0");
        let mut gguf_kv = serde_json::Map::new();
        gguf_kv.insert(
            "general.architecture".into(),
            json!({"type": "STRING", "value": "qwen35"}),
        );
        let mut config = Config::new();
        config.insert("gguf".into(), Value::Object(gguf_kv));
        let header = Header::new(
            vec![chunk_ref],
            None,
            vec![Component {
                name: "model".into(),
                class: ClassRef::new("cozy", "0", "ggml"),
                config,
                tensors: vec![Tensor {
                    key: "blk.0.attn_q.weight".into(),
                    dtype: Dtype::F32,
                    shape: vec![1, 32],
                    body: Body::Encoded {
                        encoding: Encoding {
                            scheme: "ggml.q8_0".into(),
                            params: BTreeMap::from([("block_size".into(), q8_0.block.into())]),
                        },
                        parts: vec![Part {
                            role: "blocks".into(),
                            dtype: Dtype::U8,
                            shape: vec![1, 1, 34],
                            chunk: 0,
                            offset: 0,
                            length: 34,
                        }],
                    },
                }],
                assets: BTreeMap::new(),
                config_file: None,
            }],
            BTreeMap::new(),
        )
        .expect("header");
        let header_ref = store
            .put_bytes(&header.to_cbor().expect("cbor"))
            .expect("put header");

        // Write two synthetic PPM images staged as `Invoke.inputs`.
        let make_ppm = |w: u32, h: u32, fill: u8| -> Vec<u8> {
            let mut b = format!("P6\n{w} {h}\n255\n").into_bytes();
            b.extend(std::iter::repeat_n(fill, (w * h * 3) as usize));
            b
        };
        let img1 = dir.path().join("staged_img1.ppm");
        let img2 = dir.path().join("staged_img2.ppm");
        fs::write(&img1, make_ppm(4, 2, 11)).unwrap();
        fs::write(&img2, make_ppm(2, 4, 22)).unwrap();
        let sha1 = format!("sha256:{}", "1".repeat(64));
        let sha2 = format!("sha256:{}", "2".repeat(64));

        let seen_requests = Arc::new(Mutex::new(Vec::<GenerationRequest>::new()));
        let seen_for_hook = Arc::clone(&seen_requests);

        let (mut client, server_stream) = platform::ipc::pair().expect("ipc pair");
        let root = dir.path().to_path_buf();
        let server_thread = std::thread::spawn(move || {
            let mut server = ExecutorServer::with_default_allocator(root);
            let mut call_n = 0usize;
            server.test_invoke_hook = Some(Box::new(move |req, _cancel, on_delta| {
                seen_for_hook.lock().unwrap().push(req.clone());
                call_n += 1;
                let imgs = req
                    .multimodal
                    .as_ref()
                    .map_or(0, MultimodalPayload::raw_visual_count);
                let reply = if req.prompt.ends_with("<think>\n") {
                    let thought = "hidden reasoning</think>\n\n";
                    let answer = format!("answer-{call_n}-imgs={imgs}");
                    on_delta(thought)?;
                    on_delta(&answer)?;
                    format!("{thought}{answer}")
                } else {
                    let answer = format!("answer-{call_n}-imgs={imgs}");
                    on_delta(&answer)?;
                    answer
                };
                Ok(GenerationOutput {
                    text: reply,
                    tokens: vec![1, 2],
                    stats: GenerationStats {
                        prompt_tokens: 10,
                        generated_tokens: 2,
                        decode_steps: 1,
                        ttft_ms: 1.0,
                        prefill_ms: 1.0,
                        decode_ms: 2.0,
                        total_ms: 3.0,
                        prompt_tok_per_s: 10_000.0,
                        decode_tok_per_s: 1_000.0,
                        finish_reason: "stop".into(),
                        memory_breakdown: None,
                    },
                })
            }));
            server.serve_ipc(server_stream).expect("serve_ipc");
            server.shutdown().expect("shutdown");
        });

        let read_json = |s: &mut LocalStream| -> Value {
            let raw = read_frame(s).expect("read frame").expect("non-eof");
            serde_json::from_slice(&raw).expect("valid json")
        };
        let drain_invoke = |s: &mut LocalStream| -> (Vec<(String, u32, String)>, Value) {
            let mut deltas = Vec::new();
            loop {
                let v = read_json(s);
                if v.get("event").and_then(Value::as_str) == Some("progress") {
                    let output = v["text"]["output"].as_str().unwrap_or_default().to_owned();
                    let index = v["text"]["index"].as_u64().unwrap_or(0) as u32;
                    let delta = v["text"]["delta"].as_str().unwrap_or_default().to_owned();
                    deltas.push((output, index, delta));
                } else {
                    return (deltas, v);
                }
            }
        };

        write_frame(&mut client, &json!({"cmd": "hello"})).unwrap();
        assert_eq!(read_json(&mut client)["ok"], true);
        write_frame(
            &mut client,
            &json!({"cmd": "start", "devices": "", "application": "qwen3_5:app"}),
        )
        .unwrap();
        assert_eq!(read_json(&mut client)["ok"], true);
        write_frame(
            &mut client,
            &json!({
                "cmd": "load",
                "construction": "c-qwen35",
                "devices": "",
                "models": [{
                    "application": "qwen3_5:app",
                    "store": dir.path().to_string_lossy(),
                    "snapshot": header_ref.id(),
                    "components": ["model"],
                }],
            }),
        )
        .unwrap();
        assert_eq!(read_json(&mut client)["ok"], true);

        // 1. Batched `ask` with `prompts[]` + `"sha256:..."` images -> 1-based `"texts"` deltas!
        write_frame(
            &mut client,
            &json!({
                "cmd": "prepare_request",
                "request_id": "req-ask-batch",
                "construction": "c-qwen35",
                "entrypoint": "ask",
                "payload": {
                    "prompts": [
                        {"text": "First question", "images": [sha1]},
                        {"text": "Second question", "images": [sha2]}
                    ],
                    "thinking": false
                }
            }),
        )
        .unwrap();
        let prep1 = read_json(&mut client);
        assert_eq!(prep1["ok"], true, "prepare batched ask failed: {prep1}");
        assert_eq!(prep1["features"]["prompts"], 2);

        let spool1 = dir.path().join("spool-ask-batch");
        write_frame(
            &mut client,
            &json!({
                "cmd": "invoke",
                "request_id": "req-ask-batch",
                "construction": "c-qwen35",
                "entrypoint": "ask",
                "spool": spool1,
                "inputs": {
                    "prompts.0.images.0": {"local": img1, "media_type": "image/x-portable-pixmap", "digest": sha1, "length": 0, "order": 0},
                    "prompts.1.images.0": {"local": img2, "media_type": "image/x-portable-pixmap", "digest": sha2, "length": 0, "order": 1}
                }
            }),
        )
        .unwrap();
        let (deltas1, inv1) = drain_invoke(&mut client);
        assert_eq!(inv1["ok"], true, "invoke batched ask failed: {inv1}");
        assert_eq!(
            deltas1,
            vec![
                ("texts".to_owned(), 1, "answer-1-imgs=1".to_owned()),
                ("texts".to_owned(), 2, "answer-2-imgs=1".to_owned()),
            ],
            "AskTexts streaming deltas MUST use field=\"texts\" with 1-based list indices"
        );
        let doc1: Value =
            serde_json::from_slice(&fs::read(spool1.join(RESULT_DOCUMENT)).unwrap()).unwrap();
        assert_eq!(doc1["texts"], json!(["answer-1-imgs=1", "answer-2-imgs=1"]));

        // 2. `caption` with empty prompt + `"sha256:..."` image -> `{"texts": [...]}`.
        write_frame(
            &mut client,
            &json!({
                "cmd": "prepare_request",
                "request_id": "req-caption",
                "construction": "c-qwen35",
                "entrypoint": "caption",
                "payload": {"images": [sha1]}
            }),
        )
        .unwrap();
        assert_eq!(read_json(&mut client)["ok"], true);
        let spool2 = dir.path().join("spool-caption");
        write_frame(
            &mut client,
            &json!({
                "cmd": "invoke",
                "request_id": "req-caption",
                "construction": "c-qwen35",
                "entrypoint": "caption",
                "spool": spool2,
                "inputs": {
                    "images.0": {"local": img1, "media_type": "image/x-portable-pixmap", "digest": sha1, "length": 0, "order": 0}
                }
            }),
        )
        .unwrap();
        let (deltas2, inv2) = drain_invoke(&mut client);
        assert_eq!(inv2["ok"], true, "invoke caption failed: {inv2}");
        assert_eq!(
            deltas2,
            vec![("texts".to_owned(), 1, "answer-3-imgs=1".to_owned())]
        );
        let doc2: Value =
            serde_json::from_slice(&fs::read(spool2.join(RESULT_DOCUMENT)).unwrap()).unwrap();
        assert_eq!(doc2["texts"], json!(["answer-3-imgs=1"]));

        // 3. `write` with `prompt` + `references` + `thinking: true` -> `{"text": "..."}`
        //    with `"text"` index 0 and `<think>...</think>` suppressed in streamed deltas!
        write_frame(
            &mut client,
            &json!({
                "cmd": "prepare_request",
                "request_id": "req-write",
                "construction": "c-qwen35",
                "entrypoint": "write",
                "payload": {
                    "prompt": "Look at <ref1> and write a tagline.",
                    "references": [{"name": "ref1", "image": sha1}],
                    "thinking": true
                }
            }),
        )
        .unwrap();
        assert_eq!(read_json(&mut client)["ok"], true);
        let spool3 = dir.path().join("spool-write");
        write_frame(
            &mut client,
            &json!({
                "cmd": "invoke",
                "request_id": "req-write",
                "construction": "c-qwen35",
                "entrypoint": "write",
                "spool": spool3,
                "inputs": {
                    "references.0.file": {"local": img1, "media_type": "image/x-portable-pixmap", "digest": sha1, "length": 0, "order": 0}
                }
            }),
        )
        .unwrap();
        let (deltas3, inv3) = drain_invoke(&mut client);
        assert_eq!(inv3["ok"], true, "invoke write failed: {inv3}");
        assert_eq!(
            deltas3,
            vec![("text".to_owned(), 0, "answer-4-imgs=1".to_owned())],
            "thinking=true must suppress <think>...</think> reasoning from streamed deltas"
        );
        let doc3: Value =
            serde_json::from_slice(&fs::read(spool3.join(RESULT_DOCUMENT)).unwrap()).unwrap();
        assert_eq!(doc3["text"], json!("answer-4-imgs=1"));

        drop(client);
        server_thread.join().unwrap();

        let captured = seen_requests.lock().unwrap();
        assert_eq!(captured.len(), 4);
        assert!(captured[0]
            .prompt
            .ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
        assert!(captured[2]
            .prompt
            .contains(crate::qwen_vlm_app::DEFAULT_CAPTION_PROMPT));
        assert!(captured[3]
            .prompt
            .contains("<ref1>: <__media__>\nLook at <ref1>"));
    }

    #[test]
    fn pinned_gguf_host_cache_insert_hit_lru_evict_floor_trim_and_zero_budget() {
        let gib = 1024i64 * 1024 * 1024;
        let roomy_admission = 32 * gib;

        let make_weights = |bytes: usize, tag: u8| -> Arc<PinnedModelWeights> {
            let mut buf = PinnedHostBuf::try_alloc_for_test(bytes, roomy_admission)
                .expect("test pinned alloc");
            buf.as_mut_slice().fill(tag);
            let mut tensors = HashMap::new();
            tensors.insert("blk.0.attn_q.weight".into(), (0, bytes));
            Arc::new(PinnedModelWeights::from_parts(buf, tensors))
        };

        // 1. Budget = 0 cleanly refuses all inserts and allocates nothing.
        let mut disabled = PinnedGgufHostCache::with_budget(0);
        assert!(!disabled.insert("fp_a".into(), make_weights(64, 1)));
        assert!(disabled.is_empty());
        assert_eq!(disabled.used_bytes(), 0);
        assert!(disabled.try_alloc_for_entry(64, 0).is_none());

        // 2. Bounded LRU eviction honors recency touches (`get` promotes to MRU).
        let mut cache = PinnedGgufHostCache::with_budget(1024);
        assert!(cache.insert("fp_a".into(), make_weights(400, 0xAA)));
        assert!(cache.insert("fp_b".into(), make_weights(400, 0xBB)));
        assert_eq!(cache.used_bytes(), 800);
        assert_eq!(cache.lru_keys(), vec!["fp_a", "fp_b"]);

        // Touch `fp_a` -> LRU order becomes `["fp_b", "fp_a"]`.
        let hit_a = cache.get("fp_a").expect("fp_a hit");
        assert_eq!(hit_a.tensor_slice("blk.0.attn_q.weight").unwrap()[0], 0xAA);
        assert_eq!(cache.lru_keys(), vec!["fp_b", "fp_a"]);

        // Insert `fp_c` (400 B): `800 + 400 > 1024`, so oldest (`fp_b`) is evicted!
        assert!(cache.insert("fp_c".into(), make_weights(400, 0xCC)));
        assert!(!cache.contains("fp_b"), "oldest LRU entry fp_b must be evicted");
        assert!(cache.contains("fp_a"), "touched fp_a must stay cached");
        assert!(cache.contains("fp_c"));
        assert_eq!(cache.used_bytes(), 800);
        assert_eq!(cache.lru_keys(), vec!["fp_a", "fp_c"]);

        // Entry larger than total budget is rejected without evicting existing entries.
        assert!(!cache.insert("fp_huge".into(), make_weights(2048, 0xFF)));
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.used_bytes(), 800);

        // 3. `trim_to_admission_floor` preserves entries at/above 0, trims LRU when below.
        assert_eq!(cache.trim_to_admission_floor(0), 0);
        assert_eq!(cache.len(), 2);

        let freed = cache.trim_to_admission_floor(-200);
        assert_eq!(freed, 400);
        assert!(!cache.contains("fp_a"), "oldest fp_a evicted first under host pressure");
        assert!(cache.contains("fp_c"), "newest fp_c retained once shortfall covered");
        assert_eq!(cache.used_bytes(), 400);

        // 4. Explicit `remove` and `clear` release remaining entries cleanly.
        assert!(cache.remove("fp_c").is_some());
        assert!(cache.is_empty());
        assert_eq!(cache.used_bytes(), 0);
    }

    #[cfg(not(feature = "llama"))]
    #[test]
    fn map_level_ram_retains_pinned_host_cache_while_unloading_engine_and_release_drops_it() {
        use executor_api::Binding;
        let dir = tempfile::tempdir().expect("tempdir");
        let store = Store::shared(dir.path()).expect("open store");
        let snap_a = write_minimal_q8_checkpoint(&store, 0x11);

        let mut server = ExecutorServer::with_default_allocator(dir.path().to_path_buf())
            .with_pinned_host_cache_budget(16 * 1024 * 1024);

        let make_load = |construction: &str, snap: &str| {
            Command::Load(Box::new(Load {
                construction: construction.into(),
                tensorfs: None,
                actor: String::new(),
                devices: String::new(),
                models: vec![Binding {
                    store: dir.path().to_string_lossy().into_owned(),
                    snapshot: snap.into(),
                    components: vec!["text_encoder".into()],
                    ..Binding::default()
                }],
                attention_pin: String::new(),
                store_leases: Vec::new(),
            }))
        };

        // 1. Cold Load: construction + resident weight loaded.
        let mut sink = Vec::new();
        let rep1 = server
            .handle(make_load("te-flux2", &snap_a), &mut sink)
            .unwrap()
            .unwrap();
        assert_eq!(rep1["ok"], true, "cold load failed: {rep1}");
        assert_eq!(rep1["pinned_host_cache_hit"], false);
        assert_eq!(server.loaded_construction_count(), 1);
        assert_eq!(server.resident_weight_count(), 1);
        let fp = rep1["weights_fingerprint"].as_str().unwrap().to_owned();

        // Populate pinned host cache entry (simulating CUDA cold-load capture into PinnedHostBuf)
        // on a roomy host (32 GiB live admission > host safety floor).
        let roomy = 32i64 * 1024 * 1024 * 1024;
        server
            .pinned_host_cache_mut()
            .set_admission_override(Some(roomy));
        let mut buf = PinnedHostBuf::try_alloc_for_test(64, roomy).expect("test pinned buf");
        buf.as_mut_slice()[..34].fill(0x11);
        let mut tensors = HashMap::new();
        tensors.insert("blk.0.attn_q.weight".into(), (0, 34));
        assert!(
            server
                .pinned_host_cache_mut()
                .insert(fp.clone(), Arc::new(PinnedModelWeights::from_parts(buf, tensors)))
        );
        assert!(server.pinned_host_cache().contains(&fp));

        // 2. `Map(Level::Ram)` unloads GPU engine + resident weights (freeing 100% VRAM), while
        //    RETAINING the pinned host-RAM cache entry!
        let map_rep = server
            .handle(
                Command::Map(Map {
                    request_id: "map-ram-1".into(),
                    construction: "te-flux2".into(),
                    level: Level::Ram,
                    ..Map::default()
                }),
                &mut sink,
            )
            .unwrap()
            .unwrap();
        assert_eq!(map_rep["ok"], true);
        assert_eq!(map_rep["unloaded"], 1);
        assert_eq!(server.loaded_construction_count(), 0);
        assert_eq!(server.resident_weight_count(), 0);
        assert!(
            server.pinned_host_cache().contains(&fp),
            "Map(Level::Ram) must retain pinned host-RAM cache for fast warm reload"
        );

        // 3. Subsequent `Load` hits `PinnedGgufHostCache` (`pinned_host_cache_hit == true`)!
        let rep2 = server
            .handle(make_load("te-flux2", &snap_a), &mut sink)
            .unwrap()
            .unwrap();
        assert_eq!(rep2["ok"], true);
        assert_eq!(rep2["pinned_host_cache_hit"], true);
        assert_eq!(server.loaded_construction_count(), 1);

        // 4. `Map(Level::Ram)` again, followed by `Command::Release(["te-flux2"])`, MUST drop the
        //    retained pinned host-RAM cache entry even though the construction was already demoted!
        let _ = server
            .handle(
                Command::Map(Map {
                    request_id: "map-ram-2".into(),
                    construction: "te-flux2".into(),
                    level: Level::Ram,
                    ..Map::default()
                }),
                &mut sink,
            )
            .unwrap()
            .unwrap();
        assert!(server.pinned_host_cache().contains(&fp));

        let _ = server
            .handle(
                Command::Release(Release {
                    constructions: vec!["te-flux2".into()],
                }),
                &mut sink,
            )
            .unwrap();
        assert!(
            !server.pinned_host_cache().contains(&fp),
            "Command::Release must drop the pinned host-RAM cache entry"
        );
        assert_eq!(server.pinned_host_cache().used_bytes(), 0);

        // 5. If host admission drops below `LLM_PINNED_HOST_SAFETY_FLOOR_BYTES` during
        //    `Map(Level::Ram)`, the pinned host cache entry MUST be trimmed automatically to
        //    protect the host from OOM!
        let rep3 = server
            .handle(make_load("te-flux2", &snap_a), &mut sink)
            .unwrap()
            .unwrap();
        assert_eq!(rep3["ok"], true);
        let mut buf2 = PinnedHostBuf::try_alloc_for_test(64, roomy).expect("test pinned buf 2");
        buf2.as_mut_slice()[..34].fill(0x11);
        let mut tensors2 = HashMap::new();
        tensors2.insert("blk.0.attn_q.weight".into(), (0, 34));
        assert!(
            server
                .pinned_host_cache_mut()
                .insert(fp.clone(), Arc::new(PinnedModelWeights::from_parts(buf2, tensors2)))
        );
        // Negative admission = below 0 B on top of `host_ram_budget_and_admission`'s live
        // OS/cgroup safety reserve.
        server
            .pinned_host_cache_mut()
            .set_admission_override(Some(-1));
        let _ = server
            .handle(
                Command::Map(Map {
                    request_id: "map-ram-tight".into(),
                    construction: "te-flux2".into(),
                    level: Level::Ram,
                    ..Map::default()
                }),
                &mut sink,
            )
            .unwrap()
            .unwrap();
        assert!(
            !server.pinned_host_cache().contains(&fp),
            "Map(Level::Ram) must trim pinned host cache when host admission drops below host safety floor"
        );
    }

    #[cfg(not(feature = "llama"))]
    #[test]
    fn pinned_host_cache_zero_budget_degrades_seamlessly_on_load() {
        use executor_api::Binding;
        let dir = tempfile::tempdir().expect("tempdir");
        let store = Store::shared(dir.path()).expect("open store");
        let snap = write_minimal_q8_checkpoint(&store, 0x22);

        let mut server = ExecutorServer::with_default_allocator(dir.path().to_path_buf())
            .with_pinned_host_cache_budget(0);
        let mut sink = Vec::new();
        let rep = server
            .handle(
                Command::Load(Box::new(Load {
                    construction: "te-zero".into(),
                    tensorfs: None,
                    actor: String::new(),
                    devices: String::new(),
                    models: vec![Binding {
                        store: dir.path().to_string_lossy().into_owned(),
                        snapshot: snap,
                        components: vec!["text_encoder".into()],
                        ..Binding::default()
                    }],
                    attention_pin: String::new(),
                    store_leases: Vec::new(),
                })),
                &mut sink,
            )
            .unwrap()
            .unwrap();
        assert_eq!(rep["ok"], true);
        assert_eq!(rep["pinned_host_cache_hit"], false);
        assert!(server.pinned_host_cache().is_empty());
    }

    #[test]
    fn pinned_host_cache_skips_plans_with_cpu_resident_ple_table() {
        use crate::loader::{F32ElementTransform, GgufValue, MappedTensor, TensorReadMode};

        let mut cache = PinnedGgufHostCache::with_budget(1024 * 1024 * 1024);
        cache.set_admission_override(Some(32 * 1024 * 1024 * 1024));

        let mut tensor_index = BTreeMap::new();
        tensor_index.insert("per_layer_token_embd.weight".into(), 0);
        let plan = GgufMetadataPlan {
            version: 3,
            kv: vec![(
                "general.architecture".into(),
                GgufValue::String("qwen4exp".into()),
            )],
            tensors: vec![MappedTensor {
                llama_name: "per_layer_token_embd.weight".into(),
                source_key: None,
                ggml_type_id: crate::ffi::GGML_TYPE_F8_E4M3,
                ggml_type_name: "f8_e4m3".into(),
                ne: vec![256, 1024],
                nbytes: 256 * 1024,
                sources: Vec::new(),
                permute_heads: None,
                read_mode: TensorReadMode::Direct,
                f32_transform: F32ElementTransform::None,
                qwen35_v_reorder: None,
            }],
            tensor_index,
            unbakeable_lora_targets: Vec::new(),
        };

        assert!(
            cache.try_prepare_builder(&plan, 0).is_none(),
            "PinnedGgufHostCache must never page-lock models carrying CPU-resident PLE tables"
        );
        let layout = plan.encode_gguf_header_and_layout().expect("layout");
        assert!(
            cache
                .try_load_cached_gguf_file(Path::new("/nonexistent.gguf"), &plan, &layout, 0)
                .expect("ok")
                .is_none(),
            "try_load_cached_gguf_file must also skip PLE models"
        );
    }

    #[test]
    fn pinned_host_cache_pins_qwen4_gpu_weights_while_excluding_cpu_ple_table() {
        use crate::loader::{F32ElementTransform, GgufValue, MappedTensor, TensorReadMode};

        let mut cache = PinnedGgufHostCache::with_budget(1024 * 1024 * 1024);
        cache.set_admission_override(Some(32 * 1024 * 1024 * 1024));

        let mut tensor_index = BTreeMap::new();
        tensor_index.insert("blk.0.attn_q.weight".into(), 0);
        tensor_index.insert("per_layer_token_embd.weight".into(), 1);
        tensor_index.insert("per_layer_token_embd.scale".into(), 2);
        let plan = GgufMetadataPlan {
            version: 3,
            kv: vec![(
                "general.architecture".into(),
                GgufValue::String("qwen4exp".into()),
            )],
            tensors: vec![
                MappedTensor {
                    llama_name: "blk.0.attn_q.weight".into(),
                    source_key: None,
                    ggml_type_id: crate::ffi_gen::GGML_TYPE_Q4_K,
                    ggml_type_name: "q4_k".into(),
                    ne: vec![256, 16],
                    nbytes: 2304,
                    sources: Vec::new(),
                    permute_heads: None,
                    read_mode: TensorReadMode::Direct,
                    f32_transform: F32ElementTransform::None,
                    qwen35_v_reorder: None,
                },
                MappedTensor {
                    llama_name: "per_layer_token_embd.weight".into(),
                    source_key: None,
                    ggml_type_id: crate::ffi::GGML_TYPE_F8_E4M3,
                    ggml_type_name: "f8_e4m3".into(),
                    ne: vec![256, 1024],
                    nbytes: 256 * 1024,
                    sources: Vec::new(),
                    permute_heads: None,
                    read_mode: TensorReadMode::Direct,
                    f32_transform: F32ElementTransform::None,
                    qwen35_v_reorder: None,
                },
                MappedTensor {
                    llama_name: "per_layer_token_embd.scale".into(),
                    source_key: None,
                    ggml_type_id: crate::ffi::GGML_TYPE_F32,
                    ggml_type_name: "f32".into(),
                    ne: vec![1],
                    nbytes: 4,
                    sources: Vec::new(),
                    permute_heads: None,
                    read_mode: TensorReadMode::Direct,
                    f32_transform: F32ElementTransform::None,
                    qwen35_v_reorder: None,
                },
            ],
            tensor_index,
            unbakeable_lora_targets: Vec::new(),
        };

        let mut builder = cache
            .try_prepare_builder(&plan, 0)
            .expect("builder must pin non-PLE GPU decoder weights for Qwen4");
        assert!(
            builder.slot_mut("per_layer_token_embd.weight", 256 * 1024).is_none(),
            "CPU-resident PLE weight must never have a pinned slot"
        );
        assert!(
            builder.slot_mut("per_layer_token_embd.scale", 4).is_none(),
            "CPU-resident PLE scale must never have a pinned slot"
        );
        {
            let (already, slot) = builder
                .slot_mut("blk.0.attn_q.weight", 2304)
                .expect("GPU decoder weight must have a pinned slot");
            assert!(!already);
            slot.fill(0x5A);
        }
        builder.mark_written("blk.0.attn_q.weight");
        let weights = builder.finish().expect("pinned weights");
        assert_eq!(weights.tensor_count(), 1);
        assert!(weights.tensor_offset_and_len("blk.0.attn_q.weight").is_some());
        assert!(weights.tensor_offset_and_len("per_layer_token_embd.weight").is_none());
        assert!(
            weights.byte_len() < 4096,
            "pinned buffer ({} B) must exclude 256 KiB PLE table",
            weights.byte_len()
        );
    }

    #[test]
    fn pinned_host_cache_caches_pageable_ple_when_headroom_allows_and_skips_when_tight() {
        use crate::loader::{F32ElementTransform, GgufValue, MappedTensor, TensorReadMode};

        let mut tensor_index = BTreeMap::new();
        tensor_index.insert("blk.0.attn_q.weight".into(), 0);
        tensor_index.insert("per_layer_token_embd.weight".into(), 1);
        tensor_index.insert("per_layer_token_embd.scale".into(), 2);
        let plan = GgufMetadataPlan {
            version: 3,
            kv: vec![(
                "general.architecture".into(),
                GgufValue::String("qwen4exp".into()),
            )],
            tensors: vec![
                MappedTensor {
                    llama_name: "blk.0.attn_q.weight".into(),
                    source_key: None,
                    ggml_type_id: crate::ffi_gen::GGML_TYPE_Q4_K,
                    ggml_type_name: "q4_k".into(),
                    ne: vec![256, 16],
                    nbytes: 2304,
                    sources: Vec::new(),
                    permute_heads: None,
                    read_mode: TensorReadMode::Direct,
                    f32_transform: F32ElementTransform::None,
                    qwen35_v_reorder: None,
                },
                MappedTensor {
                    llama_name: "per_layer_token_embd.weight".into(),
                    source_key: None,
                    ggml_type_id: crate::ffi::GGML_TYPE_F8_E4M3,
                    ggml_type_name: "f8_e4m3".into(),
                    ne: vec![256, 1024],
                    nbytes: 256 * 1024,
                    sources: Vec::new(),
                    permute_heads: None,
                    read_mode: TensorReadMode::Direct,
                    f32_transform: F32ElementTransform::None,
                    qwen35_v_reorder: None,
                },
                MappedTensor {
                    llama_name: "per_layer_token_embd.scale".into(),
                    source_key: None,
                    ggml_type_id: crate::ffi::GGML_TYPE_F32,
                    ggml_type_name: "f32".into(),
                    ne: vec![1],
                    nbytes: 4,
                    sources: Vec::new(),
                    permute_heads: None,
                    read_mode: TensorReadMode::Direct,
                    f32_transform: F32ElementTransform::None,
                    qwen35_v_reorder: None,
                },
            ],
            tensor_index,
            unbakeable_lora_targets: Vec::new(),
        };

        // 1. Ample host RAM headroom: pageable PLE budget is enabled while pinned buffer still
        //    excludes CPU-resident PLE tensors.
        let mut cache = PinnedGgufHostCache::with_budget(1024 * 1024 * 1024);
        cache.set_admission_override(Some(32 * 1024 * 1024 * 1024));
        let mut builder = cache
            .try_prepare_builder(&plan, 0)
            .expect("builder with ample headroom");
        assert_eq!(builder.pageable_budget_bytes(), 256 * 1024 + 4);
        assert!(builder.slot_mut("per_layer_token_embd.weight", 256 * 1024).is_none());
        assert!(builder.pageable_slot_mut("blk.0.attn_q.weight", 2304).is_none());
        {
            let (already, slot) = builder.slot_mut("blk.0.attn_q.weight", 2304).unwrap();
            assert!(!already);
            slot.fill(0x11);
        }
        builder.mark_written("blk.0.attn_q.weight");
        {
            let (already, slot) = builder
                .pageable_slot_mut("per_layer_token_embd.weight", 256 * 1024)
                .expect("pageable PLE weight slot");
            assert!(!already);
            slot.fill(0x7B);
        }
        builder.mark_pageable_written("per_layer_token_embd.weight");
        // Retry sees `already_written == true` without reallocating.
        {
            let (already, slot) = builder
                .pageable_slot_mut("per_layer_token_embd.weight", 256 * 1024)
                .expect("retry pageable PLE weight slot");
            assert!(already);
            assert_eq!(slot[0], 0x7B);
        }
        // Unmarked pageable tensor is excluded on `finish()`.
        {
            let (already, slot) = builder
                .pageable_slot_mut("per_layer_token_embd.scale", 4)
                .expect("pageable PLE scale slot");
            assert!(!already);
            slot.fill(0x22);
        }
        let weights = builder.finish().expect("finalized weights");
        assert_eq!(weights.tensor_count(), 1);
        assert!(weights.byte_len() < 4096);
        assert_eq!(weights.pageable_tensor_count(), 1);
        assert_eq!(weights.pageable_byte_len(), 256 * 1024);
        assert_eq!(
            weights.pageable_tensor_slice("per_layer_token_embd.weight").unwrap()[0],
            0x7B
        );
        assert!(weights.pageable_tensor_slice("per_layer_token_embd.scale").is_none());

        // 2. Tight host RAM headroom (< 8 GiB PLE headroom): pinned GPU weights still succeed,
        //    while pageable PLE caching is disabled (`pageable_budget_bytes() == 0`).
        let mut tight_cache = PinnedGgufHostCache::with_budget(1024 * 1024 * 1024);
        tight_cache.set_admission_override(Some(2 * 1024 * 1024 * 1024));
        let mut tight_builder = tight_cache
            .try_prepare_builder(&plan, 0)
            .expect("builder must still pin GPU weights under tight PLE headroom");
        assert_eq!(tight_builder.pageable_budget_bytes(), 0);
        assert!(
            tight_builder
                .pageable_slot_mut("per_layer_token_embd.weight", 256 * 1024)
                .is_none()
        );
    }

    #[test]
    fn zero_copy_ple_aligned_buffer_lifecycle_and_cache_eviction_safety() {
        use crate::allocator::ALIGNED_HOST_BUF_ALIGN;
        use crate::loader::{F32ElementTransform, GgufValue, MappedTensor, TensorReadMode};

        let mut tensor_index = BTreeMap::new();
        tensor_index.insert("blk.0.attn_q.weight".into(), 0);
        tensor_index.insert("per_layer_token_embd.weight".into(), 1);
        tensor_index.insert("per_layer_token_embd.scale".into(), 2);
        let plan = GgufMetadataPlan {
            version: 3,
            kv: vec![(
                "general.architecture".into(),
                GgufValue::String("qwen4exp".into()),
            )],
            tensors: vec![
                MappedTensor {
                    llama_name: "blk.0.attn_q.weight".into(),
                    source_key: None,
                    ggml_type_id: crate::ffi_gen::GGML_TYPE_Q4_K,
                    ggml_type_name: "q4_k".into(),
                    ne: vec![256, 16],
                    nbytes: 2304,
                    sources: Vec::new(),
                    permute_heads: None,
                    read_mode: TensorReadMode::Direct,
                    f32_transform: F32ElementTransform::None,
                    qwen35_v_reorder: None,
                },
                MappedTensor {
                    llama_name: "per_layer_token_embd.weight".into(),
                    source_key: None,
                    ggml_type_id: crate::ffi::GGML_TYPE_F8_E4M3,
                    ggml_type_name: "f8_e4m3".into(),
                    ne: vec![256, 1024],
                    nbytes: 256 * 1024,
                    sources: Vec::new(),
                    permute_heads: None,
                    read_mode: TensorReadMode::Direct,
                    f32_transform: F32ElementTransform::None,
                    qwen35_v_reorder: None,
                },
                MappedTensor {
                    llama_name: "per_layer_token_embd.scale".into(),
                    source_key: None,
                    ggml_type_id: crate::ffi::GGML_TYPE_F32,
                    ggml_type_name: "f32".into(),
                    ne: vec![1],
                    nbytes: 4,
                    sources: Vec::new(),
                    permute_heads: None,
                    read_mode: TensorReadMode::Direct,
                    f32_transform: F32ElementTransform::None,
                    qwen35_v_reorder: None,
                },
            ],
            tensor_index,
            unbakeable_lora_targets: Vec::new(),
        };

        let mut cache = PinnedGgufHostCache::with_budget(1024 * 1024 * 1024);
        cache.set_admission_override(Some(32 * 1024 * 1024 * 1024));
        let mut builder = cache
            .try_prepare_builder(&plan, 0)
            .expect("builder with ample headroom");

        // 1. Cold-load zero-copy placement prepares one 64-byte-aligned `Arc<AlignedHostBuf>`.
        let cold_borrow = builder
            .prepare_pageable_aligned("per_layer_token_embd.weight", 256 * 1024)
            .expect("aligned PLE buffer");
        let base_ptr = cold_borrow.as_ptr();
        assert_eq!((base_ptr as usize) % ALIGNED_HOST_BUF_ALIGN, 0);
        assert_eq!(Arc::strong_count(&cold_borrow), 2);

        // Non-PLE tensors and budget-exceeding sizes are refused cleanly.
        assert!(
            builder
                .prepare_pageable_aligned("blk.0.attn_q.weight", 2304)
                .is_none()
        );
        assert!(
            builder
                .prepare_pageable_aligned("engram_embd.weight", 16)
                .is_none()
        );

        // While borrowed (`strong_count > 1`), `pageable_slot_mut` refuses mutable aliasing.
        assert!(
            builder
                .pageable_slot_mut("per_layer_token_embd.weight", 256 * 1024)
                .is_none()
        );

        // Retry (`n_gpu_layers` step-down) reuses the exact same `Arc<AlignedHostBuf>` address.
        let retry_borrow = builder
            .prepare_pageable_aligned("per_layer_token_embd.weight", 256 * 1024)
            .expect("retry aligned PLE buffer");
        assert_eq!(retry_borrow.as_ptr(), base_ptr);
        assert_eq!(Arc::strong_count(&cold_borrow), 3);
        drop(retry_borrow);

        let (already_before, status_arc) = builder
            .pageable_aligned_status("per_layer_token_embd.weight", 256 * 1024)
            .expect("status before mark");
        assert!(!already_before);
        assert_eq!(status_arc.as_ptr(), base_ptr);
        drop(status_arc);

        {
            let (_, slot) = builder.slot_mut("blk.0.attn_q.weight", 2304).unwrap();
            slot.fill(0x33);
        }
        builder.mark_written("blk.0.attn_q.weight");
        builder.mark_pageable_written("per_layer_token_embd.weight");

        let (already_after, status_after) = builder
            .pageable_aligned_status("per_layer_token_embd.weight", 256 * 1024)
            .expect("status after mark");
        assert!(already_after);
        assert_eq!(status_after.as_ptr(), base_ptr);
        drop(status_after);

        // 2. Finalizing hands the exact same `Arc<AlignedHostBuf>` into `PinnedModelWeights`
        //    with zero copy while `cold_borrow` (the live cold-loaded model) still holds its ref.
        let weights = Arc::new(builder.finish().expect("finalized weights"));
        assert!(weights.has_pageable_tensors());
        assert_eq!(weights.pageable_byte_len(), 256 * 1024);
        assert_eq!(weights.total_host_bytes(), weights.byte_len() + 256 * 1024);
        let cached_ple = weights
            .pageable_tensor_buf("per_layer_token_embd.weight")
            .expect("cached PLE arc");
        assert_eq!(cached_ple.as_ptr(), base_ptr);
        assert_eq!(Arc::strong_count(&cached_ple), 3);
        drop(cached_ple);

        // Insert into `PinnedGgufHostCache`, then simulate `Map(Level::Ram)` dropping `cold_borrow`.
        assert!(cache.insert("fp-qwen4".into(), Arc::clone(&weights)));
        drop(weights);
        drop(cold_borrow);

        // 3. Warm reload borrows the exact same `Arc<AlignedHostBuf>` with zero allocation.
        let reloaded_weights = cache.get("fp-qwen4").expect("cache hit after Level::Ram");
        let warm_borrow = reloaded_weights
            .pageable_tensor_buf("per_layer_token_embd.weight")
            .expect("warm borrow PLE arc");
        assert_eq!(warm_borrow.as_ptr(), base_ptr);
        assert_eq!(Arc::strong_count(&warm_borrow), 2);
        let weak_ple = Arc::downgrade(&warm_borrow);
        drop(reloaded_weights);

        // 4. Evicting/clearing the host cache while `warm_borrow` (live `LlamaEngine`) is active
        //    must NOT free the borrowed PLE memory until `warm_borrow` drops.
        let removed = cache.remove("fp-qwen4").expect("removed cache entry");
        assert_eq!(cache.used_bytes(), 0);
        drop(removed);
        assert!(
            weak_ple.upgrade().is_some(),
            "borrowed PLE buffer must outlive cache eviction while LlamaEngine holds its Arc"
        );
        assert_eq!(Arc::strong_count(&warm_borrow), 1);

        // Dropping the final `LlamaEngine` borrow immediately frees the PLE backing buffer.
        drop(warm_borrow);
        assert!(
            weak_ple.upgrade().is_none(),
            "dropping final PLE borrow after cache eviction must immediately release backing memory"
        );
    }

    #[cfg(not(feature = "llama"))]
    #[test]
    fn lazy_mmproj_skips_text_only_load_and_attaches_on_multimodal_invoke() {
        use std::collections::BTreeMap;
        use tensorfs::format::{Body, ClassRef, Component, Config, Dtype, Header, Location, Tensor};
        use tensorfs::store::Store;

        use crate::engine::{GenerationStats, HiddenStateCaptureState, HiddenStateStats};
        use crate::vision::TOKEN_TAG_TEXT;

        let root_dir = tempfile::tempdir().expect("root tempdir");
        let store_dir = tempfile::tempdir().expect("store tempdir");
        let store = Store::shared(store_dir.path()).expect("open store");

        let mut buf = Vec::new();
        let mut tensors = Vec::new();
        let mut push_f32 = |key: &str, shape: Vec<u64>, vals: &[f32]| {
            let aligned = buf.len().next_multiple_of(4096);
            buf.resize(aligned, 0);
            let offset = buf.len() as u64;
            for &v in vals {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            tensors.push(Tensor {
                key: key.to_owned(),
                dtype: Dtype::F32,
                shape,
                body: Body::Data(Location {
                    chunk: 0,
                    offset,
                    length: (vals.len() * 4) as u64,
                }),
            });
        };

        push_f32("model.language_model.embed_tokens.weight", vec![8, 6], &[0.1; 48]);
        push_f32("model.visual.patch_embed.proj.weight", vec![4, 3, 2, 2, 2], &[0.5; 96]);
        push_f32("model.visual.patch_embed.proj.bias", vec![4], &[0.0; 4]);
        push_f32("model.visual.pos_embed.weight", vec![16, 4], &[0.25; 64]);
        push_f32("model.visual.merger.norm.weight", vec![4], &[1.0; 4]);
        push_f32("model.visual.merger.norm.bias", vec![4], &[0.0; 4]);
        push_f32("model.visual.merger.linear_fc1.weight", vec![16, 16], &[0.25; 256]);
        push_f32("model.visual.merger.linear_fc1.bias", vec![16], &[0.0; 16]);
        push_f32("model.visual.merger.linear_fc2.weight", vec![6, 16], &[0.25; 96]);
        push_f32("model.visual.merger.linear_fc2.bias", vec![6], &[0.0; 6]);

        let chunk_ref = store.put_bytes(&buf).expect("put chunk");
        let mut gguf_kv = serde_json::Map::new();
        gguf_kv.insert(
            "general.architecture".into(),
            json!({"type": "STRING", "value": "qwen3vl"}),
        );
        let mut config = Config::new();
        config.insert("gguf".into(), Value::Object(gguf_kv));
        config.insert(
            "architectures".into(),
            json!(["Qwen3VLForConditionalGeneration"]),
        );
        config.insert(
            "vision_config".into(),
            json!({
                "depth": 1,
                "hidden_size": 4,
                "intermediate_size": 8,
                "num_heads": 2,
                "out_hidden_size": 6,
                "patch_size": 2,
                "spatial_merge_size": 2,
                "num_position_embeddings": 16,
            }),
        );
        let header = Header::new(
            vec![chunk_ref],
            None,
            vec![Component {
                name: "text_encoder".into(),
                class: ClassRef::new("cozy", "0", "ggml"),
                config,
                tensors,
                assets: BTreeMap::new(),
                config_file: None,
            }],
            BTreeMap::new(),
        )
        .expect("header");
        let header_ref = store.put_bytes(&header.to_cbor().unwrap()).unwrap();

        let mut server = ExecutorServer::with_default_allocator(root_dir.path().to_path_buf());
        server.test_invoke_hook = Some(Box::new(|_req, _cancel, _emit| {
            Ok(GenerationOutput {
                text: "ok".into(),
                tokens: Vec::new(),
                stats: GenerationStats {
                    prompt_tokens: 4,
                    generated_tokens: 1,
                    decode_steps: 1,
                    prefill_ms: 1.0,
                    decode_ms: 1.0,
                    ttft_ms: 1.0,
                    total_ms: 2.0,
                    prompt_tok_per_s: 4000.0,
                    decode_tok_per_s: 1000.0,
                    finish_reason: "stop".into(),
                    memory_breakdown: None,
                },
            })
        }));
        server.test_hidden_state_hook = Some(Box::new(|hs_req, _cancel| {
            let mut cap = HiddenStateCaptureState::new(&hs_req.spec.targets)?;
            let tags = vec![TOKEN_TAG_TEXT; 4];
            let hidden_dim = 4usize;
            for name in cap.target_names().to_vec() {
                let vals = vec![0.5f32; tags.len() * hidden_dim];
                cap.record_f32_rows(&name, hidden_dim, tags.len(), &vals)?;
            }
            cap.assemble(
                hs_req.spec.dtype,
                hs_req.spec.concat_layers,
                tags,
                HiddenStateStats {
                    prompt_tokens: 4,
                    vision_tokens: 0,
                    text_tokens: 4,
                    encode_ms: 1.0,
                    memory_breakdown: None,
                },
            )
        }));
        let mut sink = Vec::new();

        // 1. Load vision-capable checkpoint: mmproj synthesis AND attachment are BOTH strictly
        //    deferred (0 ms, 0 bytes written under `<root>/mmproj-cache/`).
        let load_cmd = Command::decode(
            &serde_json::to_vec(&json!({
                "cmd": "load",
                "construction": "c-lazy-mmproj",
                "models": [{
                    "name": "text_encoder",
                    "store": store_dir.path().to_string_lossy(),
                    "snapshot": format!("sha256:{}", header_ref.sha256),
                    "components": ["text_encoder"],
                }],
            }))
            .unwrap(),
        )
        .expect("decode load");
        let load_reply = server.handle(load_cmd, &mut sink).unwrap().unwrap();
        assert_eq!(load_reply["ok"], true, "load reply: {load_reply}");
        assert_eq!(
            server.constructions["c-lazy-mmproj"].mmproj_source,
            MmprojSource::DeferredSynthesized
        );
        assert!(
            server.constructions["c-lazy-mmproj"].mmproj_path.is_none(),
            "text-only load MUST skip mmproj GGUF synthesis completely"
        );
        let mmproj_cache_dir = root_dir.path().join(crate::mmproj::MMPROJ_CACHE_DIR);
        assert!(
            !mmproj_cache_dir.exists(),
            "mmproj-cache directory must NOT be created during cold load"
        );
        let stages = load_reply["facts"]["stages"].as_array().unwrap();
        assert!(
            !stages.iter().any(|s| s[0] == "mmproj_synth_ms"),
            "load facts must not report mmproj_synth_ms on text-only load: {stages:?}"
        );
        assert!(
            !server.constructions["c-lazy-mmproj"]
                .mmproj_attached
                .load(Ordering::Acquire),
            "Load must defer mmproj attachment until a multimodal invoke carries visual inputs"
        );

        // 2. Text-only T2I hidden-state extraction (even with qwen3vl_mode = "qwen_image_2"): mmproj stays detached!
        let prep_t2i = Command::decode(
            &serde_json::to_vec(&json!({
                "cmd": "prepare_request",
                "construction": "c-lazy-mmproj",
                "request_id": "req-text-t2i",
                "entrypoint": "encode_hidden_states",
                "payload": {
                    "mode": "encode_hidden_states",
                    "prompt": "a red panda in snow",
                    "qwen3vl_mode": "qwen_image_2",
                    "layers": [0]
                }
            }))
            .unwrap(),
        )
        .unwrap();
        let rep_prep_t2i = server.handle(prep_t2i, &mut sink).unwrap().unwrap();
        assert_eq!(rep_prep_t2i["ok"], true, "prep_t2i: {rep_prep_t2i}");
        let spool_dir = root_dir.path().join("spool");
        fs::create_dir_all(&spool_dir).expect("spool dir");

        let inv_t2i = Command::decode(
            &serde_json::to_vec(&json!({
                "cmd": "invoke",
                "construction": "c-lazy-mmproj",
                "request_id": "req-text-t2i",
                "entrypoint": "encode_hidden_states",
                "spool": spool_dir.to_string_lossy(),
                "payload": {}
            }))
            .unwrap(),
        )
        .unwrap();
        let rep_t2i = server.handle(inv_t2i, &mut sink).unwrap().unwrap();
        assert_eq!(rep_t2i["outcome"]["terminal"], "succeeded", "t2i reply: {rep_t2i}");
        assert!(
            !server.constructions["c-lazy-mmproj"]
                .mmproj_attached
                .load(Ordering::Acquire),
            "text-only T2I hidden-state invoke must NOT load mmproj"
        );

        // 3. Text-only generate invoke: mmproj STILL stays detached!
        let prep_gen = Command::decode(
            &serde_json::to_vec(&json!({
                "cmd": "prepare_request",
                "construction": "c-lazy-mmproj",
                "request_id": "req-text-gen",
                "entrypoint": "generate",
                "payload": {
                    "prompt": "expand this prompt",
                    "max_tokens": 8
                }
            }))
            .unwrap(),
        )
        .unwrap();
        assert_eq!(server.handle(prep_gen, &mut sink).unwrap().unwrap()["ok"], true);
        let inv_gen = Command::decode(
            &serde_json::to_vec(&json!({
                "cmd": "invoke",
                "construction": "c-lazy-mmproj",
                "request_id": "req-text-gen",
                "entrypoint": "generate",
                "spool": spool_dir.to_string_lossy(),
                "payload": {}
            }))
            .unwrap(),
        )
        .unwrap();
        let rep_gen = server.handle(inv_gen, &mut sink).unwrap().unwrap();
        assert_eq!(rep_gen["outcome"]["terminal"], "succeeded", "gen reply: {rep_gen}");
        assert!(
            !server.constructions["c-lazy-mmproj"]
                .mmproj_attached
                .load(Ordering::Acquire),
            "text-only generate invoke must NOT load mmproj"
        );
        assert!(
            server.constructions["c-lazy-mmproj"].mmproj_path.is_none()
                && !mmproj_cache_dir.exists(),
            "text-only T2I/generate invokes must skip mmproj GGUF synthesis completely"
        );

        // 4. Multimodal invoke carrying a real image triggers lazy mmproj synthesis & attachment!
        let prep_mm = Command::decode(
            &serde_json::to_vec(&json!({
                "cmd": "prepare_request",
                "construction": "c-lazy-mmproj",
                "request_id": "req-mm-image",
                "entrypoint": "generate",
                "payload": {
                    "prompt": "describe this image",
                    "max_tokens": 8,
                    "images": [{"width": 2, "height": 2, "rgb_base64": "AAAAAAAAAAAAAAAA"}]
                }
            }))
            .unwrap(),
        )
        .unwrap();
        assert_eq!(server.handle(prep_mm, &mut sink).unwrap().unwrap()["ok"], true);
        let inv_mm = Command::decode(
            &serde_json::to_vec(&json!({
                "cmd": "invoke",
                "construction": "c-lazy-mmproj",
                "request_id": "req-mm-image",
                "entrypoint": "generate",
                "spool": spool_dir.to_string_lossy(),
                "payload": {}
            }))
            .unwrap(),
        )
        .unwrap();
        let rep_mm = server.handle(inv_mm, &mut sink).unwrap().unwrap();
        assert_eq!(rep_mm["outcome"]["terminal"], "succeeded", "mm reply: {rep_mm}");
        assert!(
            server.constructions["c-lazy-mmproj"]
                .mmproj_path
                .as_ref()
                .is_some_and(|p| p.is_file()),
            "multimodal invoke carrying images must lazily synthesize mmproj GGUF on disk"
        );
        assert!(
            server.constructions["c-lazy-mmproj"]
                .mmproj_attached
                .load(Ordering::Acquire),
            "multimodal invoke carrying images must lazily attach mmproj"
        );
    }

    #[test]
    fn cold_load_skips_upfront_multi_gb_pinned_host_allocation() {
        use crate::loader::{F32ElementTransform, GgufValue, MappedTensor, TensorReadMode};

        let gib = 1024u64 * 1024 * 1024;
        // Roomy 128 GiB host with a huge 90 GiB pinned cache budget (mirroring 64–180 GiB pods
        // after #4803 raised `LLM_PINNED_HOST_BUDGET_NUM` to 70%).
        let mut cache = PinnedGgufHostCache::with_budget((90 * gib) as usize);
        cache.set_admission_override(Some((120 * gib) as i64));

        // 4B (~4.5 GiB), 12B (~13 GiB), and 32B Q8_0 (~34 GiB) cold loads MUST NEVER synchronously
        // allocate multi-GiB `cuMemHostAlloc` + zero-fill buffers upfront before reading byte 0.
        for model_bytes in [4_500_000_000u64, 13 * gib, 34 * gib] {
            assert!(
                !cache.should_eagerly_pin_on_cold_load(model_bytes),
                "cold load of {model_bytes} B model must not eagerly pin multi-GiB host RAM"
            );
        }

        // Even for a small synthetic plan, `try_prepare_cold_load_builder` returns `None` and
        // leaves the pinned host cache empty with zero upfront `cuMemHostAlloc`.
        let mut tensor_index = BTreeMap::new();
        tensor_index.insert("blk.0.attn_q.weight".into(), 0);
        let plan = GgufMetadataPlan {
            version: 3,
            kv: vec![(
                "general.architecture".into(),
                GgufValue::String("qwen3vl".into()),
            )],
            tensors: vec![MappedTensor {
                llama_name: "blk.0.attn_q.weight".into(),
                source_key: None,
                ggml_type_id: crate::ffi_gen::GGML_TYPE_Q8_0,
                ggml_type_name: "q8_0".into(),
                ne: vec![32, 64],
                nbytes: 34 * 64,
                sources: Vec::new(),
                permute_heads: None,
                read_mode: TensorReadMode::Direct,
                f32_transform: F32ElementTransform::None,
                qwen35_v_reorder: None,
            }],
            tensor_index,
            unbakeable_lora_targets: Vec::new(),
        };
        assert!(
            cache.try_prepare_cold_load_builder(&plan, 0).is_none(),
            "try_prepare_cold_load_builder must skip upfront pinned slab allocation on cold loads"
        );
        assert_eq!(cache.used_bytes(), 0);

        // And when `PinnedModelWeightsBuilder` IS explicitly constructed, `write_slot` +
        // `written_slot_slice` populate tensors directly without requiring upfront zero-fill.
        let mut builder = cache
            .try_prepare_builder(&plan, 0)
            .expect("explicit builder for unit check");
        let payload = vec![0xA5u8; 34 * 64];
        assert!(builder.write_slot("blk.0.attn_q.weight", &payload).is_some());
        assert_eq!(
            builder
                .written_slot_slice("blk.0.attn_q.weight", payload.len())
                .unwrap(),
            payload.as_slice()
        );
        builder.mark_written("blk.0.attn_q.weight");
        let weights = builder.finish().expect("finalized weights");
        assert_eq!(
            weights.tensor_slice("blk.0.attn_q.weight").unwrap(),
            payload.as_slice()
        );
    }

    #[test]
    fn hidden_state_request_preserves_max_length_without_pad_multiple() {
        // Ideogram 4.6 sends `max_length: 2048` with `pad_multiple` omitted.
        let req = HiddenStateRequest::from_payload(&json!({
            "mode": "encode_hidden_states",
            "prompt": "<|im_start|>user\na giant brass teapot<|im_end|>\n<|im_start|>assistant\n",
            "layers": [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35],
            "packing": "gemma_interleaved",
            "max_length": 2048
        }))
        .expect("ideogram payload with standalone max_length must parse");
        assert!(req.spec.right_pad.is_none());
        assert_eq!(req.spec.max_length, Some(2048));
        assert_eq!(req.spec.effective_max_length(), Some(2048));

        // When `pad_multiple` is present alongside `max_length`, both fields match.
        let padded = HiddenStateRequest::from_payload(&json!({
            "mode": "encode_hidden_states",
            "prompt": "hello",
            "pad_multiple": 80,
            "max_length": 1024
        }))
        .expect("padded payload with max_length");
        assert_eq!(padded.spec.max_length, Some(1024));
        assert_eq!(padded.spec.right_pad.unwrap().max_length, 1024);

        // `max_length: 0` must be refused even when `pad_multiple` is omitted.
        let err = HiddenStateRequest::from_payload(&json!({
            "mode": "encode_hidden_states",
            "prompt": "hello",
            "max_length": 0
        }))
        .unwrap_err();
        assert!(err.contains("max_length"), "unexpected error: {err}");
    }

    #[test]
    fn finish_hidden_state_reply_single_safetensors_encode_matches_direct_encode() {
        use crate::engine::{HiddenStateData, HiddenStateStats};
        use crate::vision::TOKEN_TAG_TEXT;

        let dir = tempfile::tempdir().unwrap();
        let spool = dir.path().join("spool");
        fs::create_dir_all(&spool).unwrap();

        let bridge = AllocatorBridge::new(Arc::new(AccountingBackend::new()), None);
        let server = ExecutorServer::new(dir.path().to_path_buf(), bridge);
        let invoke: Invoke = serde_json::from_value(json!({
            "request_id": "req-single-encode",
            "construction": "qwen3-vl",
            "entrypoint": "encode_hidden_states",
            "spool": spool,
            "max_output_bytes": 1024 * 1024
        }))
        .expect("deserialize Invoke");
        let spec = HiddenStateSpec {
            targets: vec![HiddenStateTarget::LayerOut(0), HiddenStateTarget::LayerOut(3)],
            dtype: HiddenStateDtype::Bf16,
            format: HiddenStateSpoolFormat::Safetensors,
            ..HiddenStateSpec::default()
        };
        let output = HiddenStateOutput {
            shape: [2, 4],
            dtype: HiddenStateDtype::Bf16,
            token_tags: vec![TOKEN_TAG_TEXT, TOKEN_TAG_TEXT],
            attention_mask: None,
            image_pad_mask: None,
            captured_layers: vec!["l_out-0".into(), "l_out-3".into()],
            data: HiddenStateData::Bytes((1u8..=16).collect()),
            stats: HiddenStateStats::default(),
        };

        let expected_bytes = encode_hidden_states_safetensors(&output).expect("direct encode");
        let expected_digest = format!(
            "sha256:{}",
            tensorfs::sha256::hex_digest(&expected_bytes)
        );

        let reply = server
            .finish_hidden_state_reply(&invoke, 0, &spec, &output)
            .expect("finish_hidden_state_reply");
        assert_eq!(reply["ok"], true, "reply={reply}");

        let doc: Value = serde_json::from_slice(
            &fs::read(spool.join(RESULT_DOCUMENT)).expect("read result document"),
        )
        .expect("parse result document");
        assert_eq!(doc["artifact"]["digest"], expected_digest);
        assert_eq!(doc["artifact"]["length"], expected_bytes.len() as u64);

        let written_path = spool.join(doc["artifact"]["filename"].as_str().unwrap());
        assert_eq!(fs::read(written_path).unwrap(), expected_bytes);
    }

    #[test]
    fn serve_shared_client_ipc_eof_cancels_active_invoke_and_encode_hs_returns_canceled() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = Store::shared(dir.path()).expect("open store");
        let snap = write_minimal_q8_checkpoint(&store, 0x55);

        let endpoint = dir.path().join("shared-cancel-llama.ipc");
        let listener = LocalListener::bind(&endpoint).expect("bind listener");

        let hook_started = Arc::new(AtomicBool::new(false));
        let hook_saw_cancel = Arc::new(AtomicBool::new(false));

        let mut srv = ExecutorServer::with_default_allocator(dir.path().to_path_buf());
        {
            let started = Arc::clone(&hook_started);
            let saw_cancel = Arc::clone(&hook_saw_cancel);
            srv.test_hidden_state_hook = Some(Box::new(move |_hs_req, cancel| {
                started.store(true, Ordering::Release);
                let deadline = Instant::now() + Duration::from_secs(3);
                while !cancel.load(Ordering::Acquire) && Instant::now() < deadline {
                    std::thread::sleep(Duration::from_millis(5));
                }
                if cancel.load(Ordering::Acquire) {
                    saw_cancel.store(true, Ordering::Release);
                    return Err(crate::engine::EngineError::HiddenState(
                        "hidden-state extraction cancelled".into(),
                    ));
                }
                Err(crate::engine::EngineError::HiddenState(
                    "timed out waiting for cancel".into(),
                ))
            }));
        }

        let shared = Arc::new(Mutex::new(srv));
        let stop = Arc::new(AtomicBool::new(false));
        let srv_thread = {
            let shared = Arc::clone(&shared);
            let stop = Arc::clone(&stop);
            std::thread::spawn(move || {
                ExecutorServer::serve_listen_multi(
                    shared,
                    listener,
                    Some(Duration::from_secs(5)),
                    stop,
                )
            })
        };

        let send_recv = |stream: &mut LocalStream, cmd: &Command| -> Value {
            write_frame(&mut *stream, cmd).expect("write frame");
            let raw = read_frame(&mut *stream).expect("read").expect("frame");
            serde_json::from_slice(&raw).expect("json")
        };

        let make_start = || {
            Command::Start(Start {
                devices: String::new(),
                application: "cozy-llm".into(),
                package_interface: PathBuf::new(),
                call_interfaces: vec![],
                constructions: vec![],
                memo: None,
                gpu_memory_limit: None,
                shared: false,
                display_limit: vec![],
                display_pace: None,
                dev: false,
                wasm_module: None,
                wasm_sha256: None,
            })
        };

        // 1. Client 1 starts an `encode_hidden_states` Invoke and then drops its IPC stream (EOF)
        //    without sending `Command::Cancel`. Verify EOF immediately flips `cancel_reg` and
        //    releases `server.lock()` for Client 2.
        {
            let mut c1 = connect_local_stream(&endpoint).expect("connect c1");
            assert_eq!(send_recv(&mut c1, &Command::Hello)["ok"], true);
            assert_eq!(send_recv(&mut c1, &make_start())["ok"], true);
            let load = send_recv(
                &mut c1,
                &Command::Load(Box::new(Load {
                    construction: "c-cancel".into(),
                    tensorfs: None,
                    actor: String::new(),
                    devices: String::new(),
                    models: vec![executor_api::Binding {
                        store: dir.path().to_string_lossy().into_owned(),
                        snapshot: snap.clone(),
                        components: vec!["text_encoder".into()],
                        ..executor_api::Binding::default()
                    }],
                    attention_pin: String::new(),
                    store_leases: Vec::new(),
                })),
            );
            assert_eq!(load["ok"], true);

            let prep = send_recv(
                &mut c1,
                &Command::PrepareRequest(PrepareRequest {
                    request_id: "req-eof-hs".into(),
                    construction: "c-cancel".into(),
                    entrypoint: "encode_hidden_states".into(),
                    payload: executor_api::Json(json!({
                        "prompt": "hello",
                        "layers": [0],
                        "dtype": "bf16"
                    })),
                    attention_kernel: String::new(),
                    bits: 0,
                    input_metadata: BTreeMap::new(),
                    project_scope: None,
                }),
            );
            assert_eq!(prep["ok"], true);

            let spool1 = dir.path().join("spool1");
            fs::create_dir_all(&spool1).unwrap();
            write_frame(
                &mut c1,
                &Command::Invoke(Box::new(Invoke {
                    tensorfs: None,
                    max_output_bytes: 0,
                    request_id: "req-eof-hs".into(),
                    construction: "c-cancel".into(),
                    entrypoint: "encode_hidden_states".into(),
                    spool: spool1,
                    deadline_s: None,
                    attention_kernel: String::new(),
                    attention_capture: String::new(),
                    bits: 0,
                    inputs: BTreeMap::new(),
                    trees: BTreeMap::new(),
                    sources: BTreeMap::new(),
                    unbound: BTreeMap::new(),
                    weights: BTreeMap::new(),
                    destination: String::new(),
                    actor: String::new(),
                    operation: String::new(),
                    family: String::new(),
                    display_limit: vec![],
                    scratch: None,
                    store: None,
                    target_devices: vec![],
                    project_scope: None,
                    job_id: None,
                    attempt_id: None,
                    scope_id: None,
                    worker_incarnation: 0,
                    gpus: Vec::new(),
                    group_generation: 0,
                    vram_budget: None,
                    host_ram_credit_bytes: None,
                    nccl_bootstrap: None,
                    store_leases: Vec::new(),
                    verify_plan: false,
                })),
            )
            .expect("send invoke");

            let deadline = Instant::now() + Duration::from_secs(2);
            while !hook_started.load(Ordering::Acquire) && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(5));
            }
            assert!(hook_started.load(Ordering::Acquire), "hook must start");

            // Abruptly disconnect Client 1 -> reader EOF must cancel `req-eof-hs` immediately.
            let _ = c1.shutdown(std::net::Shutdown::Both);
            drop(c1);

            let cancel_deadline = Instant::now() + Duration::from_secs(2);
            while !hook_saw_cancel.load(Ordering::Acquire) && Instant::now() < cancel_deadline {
                std::thread::sleep(Duration::from_millis(5));
            }
            assert!(
                hook_saw_cancel.load(Ordering::Acquire),
                "EOF on serve_shared_client_ipc must immediately flip active cancel_reg"
            );
        }

        // 2. Client 2 connects immediately (proving `server.lock()` was released), runs
        //    `encode_hidden_states`, sends `Command::Cancel`, and verifies `terminal == "canceled"`.
        {
            hook_started.store(false, Ordering::Release);
            hook_saw_cancel.store(false, Ordering::Release);

            let mut c2 = connect_local_stream(&endpoint).expect("connect c2");
            assert_eq!(send_recv(&mut c2, &Command::Hello)["ok"], true);
            let prep = send_recv(
                &mut c2,
                &Command::PrepareRequest(PrepareRequest {
                    request_id: "req-coop-hs".into(),
                    construction: "c-cancel".into(),
                    entrypoint: "encode_hidden_states".into(),
                    payload: executor_api::Json(json!({
                        "prompt": "hello",
                        "layers": [0],
                        "dtype": "bf16"
                    })),
                    attention_kernel: String::new(),
                    bits: 0,
                    input_metadata: BTreeMap::new(),
                    project_scope: None,
                }),
            );
            assert_eq!(prep["ok"], true);

            let spool2 = dir.path().join("spool2");
            fs::create_dir_all(&spool2).unwrap();
            write_frame(
                &mut c2,
                &Command::Invoke(Box::new(Invoke {
                    tensorfs: None,
                    max_output_bytes: 0,
                    request_id: "req-coop-hs".into(),
                    construction: "c-cancel".into(),
                    entrypoint: "encode_hidden_states".into(),
                    spool: spool2,
                    deadline_s: None,
                    attention_kernel: String::new(),
                    attention_capture: String::new(),
                    bits: 0,
                    inputs: BTreeMap::new(),
                    trees: BTreeMap::new(),
                    sources: BTreeMap::new(),
                    unbound: BTreeMap::new(),
                    weights: BTreeMap::new(),
                    destination: String::new(),
                    actor: String::new(),
                    operation: String::new(),
                    family: String::new(),
                    display_limit: vec![],
                    scratch: None,
                    store: None,
                    target_devices: vec![],
                    project_scope: None,
                    job_id: None,
                    attempt_id: None,
                    scope_id: None,
                    worker_incarnation: 0,
                    gpus: Vec::new(),
                    group_generation: 0,
                    vram_budget: None,
                    host_ram_credit_bytes: None,
                    nccl_bootstrap: None,
                    store_leases: Vec::new(),
                    verify_plan: false,
                })),
            )
            .expect("send invoke 2");

            let deadline = Instant::now() + Duration::from_secs(2);
            while !hook_started.load(Ordering::Acquire) && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(5));
            }
            assert!(hook_started.load(Ordering::Acquire), "hook 2 must start");

            write_frame(
                &mut c2,
                &Command::Cancel(executor_api::Cancel {
                    request_id: "req-coop-hs".into(),
                }),
            )
            .expect("send Cancel");

            let raw = read_frame(&mut c2).expect("read reply").expect("frame");
            let reply: Value = serde_json::from_slice(&raw).expect("json");
            assert_eq!(reply["reply"], "invoke");
            assert_eq!(
                reply["outcome"]["terminal"], "canceled",
                "EncodeHiddenStates cancellation must return terminal=canceled, got: {reply}"
            );
            assert_eq!(
                reply["outcome"]["code"], "canceled",
                "EncodeHiddenStates cancellation must return code=canceled, got: {reply}"
            );
        }

        stop.store(true, Ordering::Release);
        let _ = srv_thread.join();
    }

    #[test]
    fn multi_te_vram_budget_math_computes_85_percent_share() {
        const GIB: u64 = 1024 * 1024 * 1024;
        // 85% of 80 GiB = 68 GiB exact.
        assert_eq!(compute_multi_te_vram_budget(80 * GIB), 68 * GIB);
        // 85% of 40 GiB = 34 GiB exact.
        assert_eq!(compute_multi_te_vram_budget(40 * GIB), 34 * GIB);
        assert_eq!(compute_multi_te_vram_budget(0), 0);
    }

    #[cfg(not(feature = "llama"))]
    #[test]
    fn vram_budgeted_multi_te_lru_80gib_holds_four_tes_with_zero_evictions_and_unloads_all() {
        use executor_api::Binding;
        const GIB: u64 = 1024 * 1024 * 1024;

        let dir = tempfile::tempdir().expect("tempdir");
        let store = Store::shared(dir.path()).expect("open store");
        let snap_qwen32b = write_minimal_q8_checkpoint(&store, 0xA1);
        let snap_h3_pe = write_minimal_q8_checkpoint(&store, 0xA2);
        let snap_qwen_img21 = write_minimal_q8_checkpoint(&store, 0xA3);
        let snap_qwen4b = write_minimal_q8_checkpoint(&store, 0xA4);
        let snap_mistral24b = write_minimal_q8_checkpoint(&store, 0xA5);

        let mut server = ExecutorServer::with_default_allocator(dir.path().to_path_buf());
        // Dedicated 80 GiB H100 TE GPU budget: 85% = 68 GiB, max_loaded = 8.
        let budget_80g = compute_multi_te_vram_budget(80 * GIB);
        assert_eq!(budget_80g, 68 * GIB);
        server.set_max_vram_bytes(Some(budget_80g));
        server.set_max_loaded_constructions(Some(8));

        server.set_test_vram_footprint_override("qwen3-vl-32b", 32 * GIB);
        server.set_test_vram_footprint_override("h3-image-pe", 14 * GIB);
        server.set_test_vram_footprint_override("qwen-image-2.1", 12 * GIB);
        server.set_test_vram_footprint_override("qwen3-vl-4b", 6 * GIB);
        server.set_test_vram_footprint_override("mistral-24b", 24 * GIB);

        let mut sink = Vec::new();
        let make_load = |construction: &str, snap: &str| {
            Command::Load(Box::new(Load {
                construction: construction.into(),
                tensorfs: None,
                actor: String::new(),
                devices: String::new(),
                models: vec![Binding {
                    store: dir.path().to_string_lossy().into_owned(),
                    snapshot: snap.into(),
                    components: vec!["text_encoder".into()],
                    ..Binding::default()
                }],
                attention_pin: String::new(),
                store_leases: Vec::new(),
            }))
        };

        // Load 4 distinct TEs totaling 32 + 14 + 12 + 6 = 64 GiB <= 68 GiB -> ZERO evictions!
        for (name, snap) in [
            ("qwen3-vl-32b", &snap_qwen32b),
            ("h3-image-pe", &snap_h3_pe),
            ("qwen-image-2.1", &snap_qwen_img21),
            ("qwen3-vl-4b", &snap_qwen4b),
        ] {
            let rep = server
                .handle(make_load(name, snap), &mut sink)
                .unwrap()
                .unwrap();
            assert_eq!(rep["ok"], true);
            assert_eq!(rep["reused"], false);
        }
        assert_eq!(server.loaded_construction_count(), 4);
        assert_eq!(server.resident_weight_count(), 4);
        assert_eq!(server.resident_vram_bytes(), 64 * GIB);
        assert_eq!(
            server.loaded_constructions_lru(),
            vec!["qwen3-vl-32b", "h3-image-pe", "qwen-image-2.1", "qwen3-vl-4b"]
        );

        // PE <-> TE ping-pong hits 100% warm cache (`reused: true`, 0s reload!) and refreshes LRU.
        let hit_pe = server
            .handle(make_load("h3-image-pe", &snap_h3_pe), &mut sink)
            .unwrap()
            .unwrap();
        assert_eq!(hit_pe["ok"], true);
        assert_eq!(hit_pe["reused"], true);
        let hit_te = server
            .handle(make_load("qwen3-vl-32b", &snap_qwen32b), &mut sink)
            .unwrap()
            .unwrap();
        assert_eq!(hit_te["ok"], true);
        assert_eq!(hit_te["reused"], true);
        assert_eq!(server.resident_weight_count(), 4);
        assert_eq!(
            server.loaded_constructions_lru(),
            vec!["qwen-image-2.1", "qwen3-vl-4b", "h3-image-pe", "qwen3-vl-32b"]
        );

        // Loading Mistral-24B (24 GiB) needs 64 + 24 = 88 GiB > 68 GiB:
        // Evicts oldest `qwen-image-2.1` (12 GiB -> 52+24=76 > 68), then `qwen3-vl-4b`
        // (6 GiB -> 46+24=70 > 68), then `h3-image-pe` (14 GiB -> 32+24=56 <= 68), keeping
        // the most-recently-used `qwen3-vl-32b` + incoming `mistral-24b` = 56 GiB resident!
        let rep_m = server
            .handle(make_load("mistral-24b", &snap_mistral24b), &mut sink)
            .unwrap()
            .unwrap();
        assert_eq!(rep_m["ok"], true);
        assert_eq!(rep_m["reused"], false);
        assert_eq!(server.resident_vram_bytes(), 56 * GIB);
        assert_eq!(
            server.loaded_constructions_lru(),
            vec!["qwen3-vl-32b", "mistral-24b"]
        );
        assert_eq!(rep_m["memory"]["resident_vram_bytes"], json!(56 * GIB));
        assert_eq!(rep_m["memory"]["max_vram_bytes"], json!(budget_80g));

        // `Map(Level::Ram, "*")` (`unload_all` / `reclaim_gpu`) evicts ALL resident TEs cleanly!
        let unload_rep = server
            .handle(
                Command::Map(Map {
                    construction: "*".into(),
                    level: Level::Ram,
                    ..Map::default()
                }),
                &mut sink,
            )
            .unwrap()
            .unwrap();
        assert_eq!(unload_rep["ok"], true);
        assert_eq!(unload_rep["unloaded"], 2);
        assert_eq!(server.loaded_construction_count(), 0);
        assert_eq!(server.resident_weight_count(), 0);
        assert_eq!(server.resident_vram_bytes(), 0);
        assert_eq!(unload_rep["memory"]["resident_vram_bytes"], json!(0));
    }

    #[cfg(not(feature = "llama"))]
    #[test]
    fn vram_budgeted_multi_te_lru_24gib_evicts_only_oldest_needed_and_preserves_oversized_incoming() {
        use executor_api::Binding;
        const GIB: u64 = 1024 * 1024 * 1024;

        let dir = tempfile::tempdir().expect("tempdir");
        let store = Store::shared(dir.path()).expect("open store");
        let snap_a = write_minimal_q8_checkpoint(&store, 0xB1);
        let snap_b = write_minimal_q8_checkpoint(&store, 0xB2);
        let snap_c = write_minimal_q8_checkpoint(&store, 0xB3);
        let snap_d = write_minimal_q8_checkpoint(&store, 0xB4);
        let snap_huge = write_minimal_q8_checkpoint(&store, 0xB5);

        let mut server = ExecutorServer::with_default_allocator(dir.path().to_path_buf());
        server.set_max_vram_bytes(Some(24 * GIB));

        server.set_test_vram_footprint_override("te-a", 8 * GIB);
        server.set_test_vram_footprint_override("te-b", 8 * GIB);
        server.set_test_vram_footprint_override("te-c", 6 * GIB);
        server.set_test_vram_footprint_override("te-d", 10 * GIB);
        server.set_test_vram_footprint_override("te-huge-32b", 32 * GIB);

        let mut sink = Vec::new();
        let make_load = |construction: &str, snap: &str| {
            Command::Load(Box::new(Load {
                construction: construction.into(),
                tensorfs: None,
                actor: String::new(),
                devices: String::new(),
                models: vec![Binding {
                    store: dir.path().to_string_lossy().into_owned(),
                    snapshot: snap.into(),
                    components: vec!["text_encoder".into()],
                    ..Binding::default()
                }],
                attention_pin: String::new(),
                store_leases: Vec::new(),
            }))
        };

        // Load A (8 GiB), B (8 GiB), C (6 GiB) -> total 22 GiB <= 24 GiB (all 3 co-resident!).
        for (name, snap) in [("te-a", &snap_a), ("te-b", &snap_b), ("te-c", &snap_c)] {
            let rep = server
                .handle(make_load(name, snap), &mut sink)
                .unwrap()
                .unwrap();
            assert_eq!(rep["ok"], true);
        }
        assert_eq!(server.resident_vram_bytes(), 22 * GIB);
        assert_eq!(server.loaded_constructions_lru(), vec!["te-a", "te-b", "te-c"]);

        // Touch A so B becomes the oldest LRU entry: LRU order becomes [B, C, A].
        let touch_a = server
            .handle(make_load("te-a", &snap_a), &mut sink)
            .unwrap()
            .unwrap();
        assert_eq!(touch_a["reused"], true);
        assert_eq!(server.loaded_constructions_lru(), vec!["te-b", "te-c", "te-a"]);

        // Load D (10 GiB): 22 + 10 = 32 > 24 GiB.
        // Evicting ONLY oldest `te-b` (8 GiB) yields 14 + 10 = 24 GiB <= 24 GiB!
        // Both `te-c` and `te-a` MUST stay resident!
        let rep_d = server
            .handle(make_load("te-d", &snap_d), &mut sink)
            .unwrap()
            .unwrap();
        assert_eq!(rep_d["ok"], true);
        assert_eq!(rep_d["reused"], false);
        assert_eq!(server.resident_vram_bytes(), 24 * GIB);
        assert_eq!(server.loaded_constructions_lru(), vec!["te-c", "te-a", "te-d"]);

        // Load oversized `te-huge-32b` (32 GiB > 24 GiB budget): evicts all prior models cleanly
        // and still preserves the incoming model itself!
        let rep_huge = server
            .handle(make_load("te-huge-32b", &snap_huge), &mut sink)
            .unwrap()
            .unwrap();
        assert_eq!(rep_huge["ok"], true);
        assert_eq!(server.loaded_constructions_lru(), vec!["te-huge-32b"]);
        assert_eq!(server.resident_weight_count(), 1);
        assert_eq!(server.resident_vram_bytes(), 32 * GIB);
    }

    #[cfg(not(feature = "llama"))]
    #[test]
    fn explicit_max_loaded_1_enforces_strict_single_model_cap_even_with_large_vram_budget() {
        use executor_api::Binding;
        const GIB: u64 = 1024 * 1024 * 1024;

        let dir = tempfile::tempdir().expect("tempdir");
        let store = Store::shared(dir.path()).expect("open store");
        let snap_a = write_minimal_q8_checkpoint(&store, 0xC1);
        let snap_b = write_minimal_q8_checkpoint(&store, 0xC2);

        let mut server = ExecutorServer::with_default_allocator(dir.path().to_path_buf());
        server.set_max_vram_bytes(Some(80 * GIB));
        server.set_max_loaded_constructions(Some(1));
        server.set_test_vram_footprint_override("small-a", 4 * GIB);
        server.set_test_vram_footprint_override("small-b", 4 * GIB);

        let mut sink = Vec::new();
        let make_load = |construction: &str, snap: &str| {
            Command::Load(Box::new(Load {
                construction: construction.into(),
                tensorfs: None,
                actor: String::new(),
                devices: String::new(),
                models: vec![Binding {
                    store: dir.path().to_string_lossy().into_owned(),
                    snapshot: snap.into(),
                    components: vec!["text_encoder".into()],
                    ..Binding::default()
                }],
                attention_pin: String::new(),
                store_leases: Vec::new(),
            }))
        };

        let rep_a = server
            .handle(make_load("small-a", &snap_a), &mut sink)
            .unwrap()
            .unwrap();
        assert_eq!(rep_a["ok"], true);
        assert_eq!(server.resident_weight_count(), 1);

        // Even though 4 + 4 = 8 GiB << 80 GiB, explicit `--max-loaded 1` MUST evict `small-a`.
        let rep_b = server
            .handle(make_load("small-b", &snap_b), &mut sink)
            .unwrap()
            .unwrap();
        assert_eq!(rep_b["ok"], true);
        assert_eq!(server.resident_weight_count(), 1);
        assert_eq!(server.loaded_constructions_lru(), vec!["small-b"]);
        assert_eq!(server.resident_vram_bytes(), 4 * GIB);
    }

    #[cfg(not(feature = "llama"))]
    #[test]
    fn incoming_gpu_vram_estimate_live_free_eviction_and_lazy_mmproj_accounting() {
        use executor_api::Binding;
        const GIB: u64 = 1024 * 1024 * 1024;
        const MIB: u64 = 1024 * 1024;

        let dir = tempfile::tempdir().expect("tempdir");
        let store = Store::shared(dir.path()).expect("open store");
        let snap_a = write_minimal_q8_checkpoint(&store, 0xD1);
        let snap_b = write_minimal_q8_checkpoint(&store, 0xD2);

        // 1. `estimate_incoming_gpu_vram_bytes` includes KV cache + compute scratch reserve.
        let ck_a = open_checkpoint_by_id(&store, &snap_a).expect("open ck");
        let plan_a = GgufMetadataPlan::from_checkpoint(&ck_a, Some("text_encoder")).expect("plan");
        let est = estimate_incoming_gpu_vram_bytes(&plan_a, 4096);
        assert!(
            est >= plan_a.total_weight_bytes()
                + crate::engine::DEFAULT_COMPUTE_SCRATCH_RESERVE_BYTES,
            "incoming GPU VRAM estimate must include KV cache and compute scratch reserve"
        );

        // 2. Live free VRAM eviction: allocator has a 24 MiB hard cap with 16 MiB already in use
        //    (`avail == 8 MiB`). Even when `max_vram_bytes` is 64 MiB (well above sum=16 MiB),
        //    loading incoming B (10 MiB > 8 MiB live free) evicts idle warm A so `plan_n_gpu_layers`
        //    doesn't silently spill layers to CPU!
        let bridge = AllocatorBridge::new(Arc::new(AccountingBackend::new()), Some(24 * MIB));
        let held_ptr = bridge
            .alloc(0, (16 * MIB) as usize)
            .expect("simulate 16 MiB live VRAM");
        let mut server = ExecutorServer::new(dir.path().to_path_buf(), Arc::clone(&bridge));
        server.set_max_vram_bytes(Some(64 * MIB));
        server.set_test_vram_footprint_override("live-a", 6 * MIB);
        server.set_test_vram_footprint_override("live-b", 10 * MIB);

        let mut sink = Vec::new();
        let make_load = |construction: &str, snap: &str| {
            Command::Load(Box::new(Load {
                construction: construction.into(),
                tensorfs: None,
                actor: String::new(),
                devices: String::new(),
                models: vec![Binding {
                    store: dir.path().to_string_lossy().into_owned(),
                    snapshot: snap.into(),
                    components: vec!["text_encoder".into()],
                    ..Binding::default()
                }],
                attention_pin: String::new(),
                store_leases: Vec::new(),
            }))
        };

        assert_eq!(
            server
                .handle(make_load("live-a", &snap_a), &mut sink)
                .unwrap()
                .unwrap()["ok"],
            true
        );
        assert_eq!(server.resident_weight_count(), 1);

        assert_eq!(
            server
                .handle(make_load("live-b", &snap_b), &mut sink)
                .unwrap()
                .unwrap()["ok"],
            true
        );
        assert_eq!(
            server.loaded_constructions_lru(),
            vec!["live-b"],
            "idle warm model live-a must be evicted when live free VRAM (8 MiB) < incoming (10 MiB)"
        );
        assert!(bridge.free(0, held_ptr, (16 * MIB) as usize));

        // 3. Lazy `mmproj` attachment updates resident slot `vram_bytes` by projector size.
        let mmproj_file = dir.path().join("fake-mmproj.gguf");
        fs::write(&mmproj_file, vec![0xABu8; 4096]).expect("write fake mmproj");
        server
            .constructions
            .get_mut("live-b")
            .expect("live-b loaded")
            .mmproj_path = Some(mmproj_file);
        let before_vram = server.resident_vram_bytes();
        server
            .ensure_construction_mmproj_attached("live-b")
            .expect("lazy mmproj attach");
        assert_eq!(
            server.resident_vram_bytes(),
            before_vram + 4096,
            "lazy mmproj attachment must add projector size to resident slot vram_bytes"
        );
        // Second call is an idempotent no-op (must not double-count!).
        server
            .ensure_construction_mmproj_attached("live-b")
            .expect("idempotent mmproj attach");
        assert_eq!(server.resident_vram_bytes(), before_vram + 4096);
        let _ = GIB;
    }

    #[cfg(not(feature = "llama"))]
    #[test]
    fn resident_models_snapshot_tracks_gpu_pinned_host_ram_and_eviction() {
        use executor_api::{Binding, Frame};

        let dir = tempfile::tempdir().expect("tempdir");
        let store = Store::shared(dir.path()).expect("open store");
        let snap_a = write_minimal_q8_checkpoint(&store, 0xD1);

        let mut server = ExecutorServer::with_default_allocator(dir.path().to_path_buf());
        server.engine_config.main_gpu = 0;
        server.engine_config.n_gpu_layers = 99;
        let mut sink = Vec::new();

        let load_a = Command::Load(Box::new(Load {
            construction: "vlm-qwen4".into(),
            tensorfs: None,
            actor: String::new(),
            devices: String::new(),
            models: vec![Binding {
                store: dir.path().to_string_lossy().into_owned(),
                snapshot: snap_a.clone(),
                components: vec!["text_encoder".into()],
                ..Binding::default()
            }],
            attention_pin: String::new(),
            store_leases: Vec::new(),
        }));
        let load_val = server
            .handle(load_a, &mut sink)
            .expect("handle load")
            .expect("load reply");
        let load_frame: Frame = serde_json::from_value(load_val).expect("decode load Frame");
        assert!(load_frame.ok);
        assert_eq!(
            load_frame.resident_models,
            Some(vec![ResidentModel {
                construction: "vlm-qwen4".into(),
                gpu: 0,
                tier: ResidencyTier::Gpu,
                checkpoints: vec![],
                needs_load: false,
            }])
        );

        let fp = server
            .constructions
            .get("vlm-qwen4")
            .expect("vlm-qwen4 loaded")
            .weights_fingerprint
            .clone();
        let roomy = 32i64 * 1024 * 1024 * 1024;
        server
            .pinned_host_cache_mut()
            .set_admission_override(Some(roomy));
        let mut buf = PinnedHostBuf::try_alloc_for_test(64, roomy).expect("test pinned buf");
        buf.as_mut_slice()[..34].fill(0x22);
        let mut tensors = HashMap::new();
        tensors.insert("blk.0.attn_q.weight".into(), (0, 34));
        assert!(
            server
                .pinned_host_cache_mut()
                .insert(fp, Arc::new(PinnedModelWeights::from_parts(buf, tensors)))
        );

        // `Map(Level::Ram)` unloads GPU weights while keeping `pinned_host_cache`:
        // reply carries `ResidencyTier::Ram` with `needs_load = true`!
        let map_val = server
            .handle(
                Command::Map(Map {
                    construction: "vlm-qwen4".into(),
                    level: Level::Ram,
                    ..Map::default()
                }),
                &mut sink,
            )
            .expect("handle map")
            .expect("map reply");
        let map_frame: Frame = serde_json::from_value(map_val).expect("decode map Frame");
        assert!(map_frame.ok);
        assert_eq!(
            map_frame.resident_models,
            Some(vec![ResidentModel {
                construction: "vlm-qwen4".into(),
                gpu: 0,
                tier: ResidencyTier::Ram,
                checkpoints: vec![],
                needs_load: true,
            }])
        );

        // After `Release`, both GPU and pinned host-RAM cache clear -> empty snapshot.
        let _ = server
            .handle(
                Command::Release(Release {
                    constructions: vec!["vlm-qwen4".into()],
                }),
                &mut sink,
            )
            .expect("handle release");
        assert!(server.resident_models_snapshot().is_empty());
    }

    #[test]
    fn structured_json_schema_prepare_and_reply_validation() {
        let judge_schema = json!({
            "type": "object",
            "properties": {
                "extra_fingers": { "type": "boolean" },
                "broken_text": { "type": "boolean" },
                "ok": { "type": "boolean" },
                "reason": { "type": "string" }
            },
            "required": ["extra_fingers", "broken_text", "ok", "reason"],
            "additionalProperties": false
        });

        // 1. `GenerationRequest::from_payload` compiles `schema` to GBNF and rejects conflicts.
        let gen_req = GenerationRequest::from_payload(&json!({
            "prompt": "Judge image",
            "schema": judge_schema,
        }))
        .expect("GenerationRequest with valid schema");
        assert_eq!(gen_req.schema.as_ref(), Some(&judge_schema));
        assert!(
            gen_req
                .grammar
                .as_deref()
                .is_some_and(|g| g.starts_with("root ::="))
        );
        assert!(GenerationRequest::from_payload(&json!({
            "prompt": "Judge image",
            "schema": judge_schema,
            "grammar": "root ::= \"ok\"",
        }))
        .is_err());
        assert!(GenerationRequest::from_payload(&json!({
            "prompt": "Judge image",
            "schema": {"type": "not_a_real_type"},
        }))
        .is_err());

        // 2. `finish_qwen_vlm_reply` validates JSON, preserves `texts`, and attaches `json`/`jsons`.
        let dir = tempfile::tempdir().expect("tempdir");
        let spool_ok = dir.path().join("spool_ok");
        fs::create_dir_all(&spool_ok).expect("create spool_ok");
        let server = ExecutorServer::with_default_allocator(dir.path().to_path_buf());
        let vlm_req = QwenVlmRequest::from_payload(
            "qwen4:app",
            "ask",
            &json!({
                "prompt": "Judge this image.",
                "schema": judge_schema,
            }),
        )
        .expect("qwen4/ask with schema");

        let make_invoke = |request_id: &str, spool: PathBuf| Invoke {
            tensorfs: None,
            max_output_bytes: 0,
            request_id: request_id.into(),
            construction: "c-qwen4".into(),
            entrypoint: "ask".into(),
            spool,
            deadline_s: None,
            attention_kernel: String::new(),
            attention_capture: String::new(),
            bits: 0,
            inputs: BTreeMap::new(),
            trees: BTreeMap::new(),
            sources: BTreeMap::new(),
            unbound: BTreeMap::new(),
            weights: BTreeMap::new(),
            destination: String::new(),
            actor: String::new(),
            operation: String::new(),
            family: String::new(),
            display_limit: vec![],
            scratch: None,
            store: None,
            target_devices: vec![],
            project_scope: None,
            job_id: None,
            attempt_id: None,
            scope_id: None,
            worker_incarnation: 0,
            gpus: Vec::new(),
            group_generation: 0,
            vram_budget: None,
            host_ram_credit_bytes: None,
            nccl_bootstrap: None,
            store_leases: Vec::new(),
            verify_plan: false,
        };
        let make_output = |text: &str| GenerationOutput {
            text: text.to_owned(),
            tokens: vec![1, 2],
            stats: crate::engine::GenerationStats {
                prompt_tokens: 8,
                generated_tokens: 12,
                decode_steps: 12,
                ttft_ms: 1.0,
                prefill_ms: 1.0,
                decode_ms: 2.0,
                total_ms: 3.0,
                prompt_tok_per_s: 8000.0,
                decode_tok_per_s: 6000.0,
                finish_reason: "stop".into(),
                memory_breakdown: None,
            },
        };

        let valid_json_text = r#"{"extra_fingers":false,"broken_text":false,"ok":true,"reason":"clean portrait"}"#;
        let ok_reply = server
            .finish_qwen_vlm_reply(
                &make_invoke("req-ok", spool_ok.clone()),
                0,
                &vlm_req,
                &[make_output(valid_json_text)],
            )
            .expect("finish_qwen_vlm_reply ok");
        assert_eq!(ok_reply["ok"], true);
        assert_eq!(ok_reply["outcome"]["terminal"], "succeeded");
        let doc_bytes = fs::read(spool_ok.join(RESULT_DOCUMENT)).expect("read result doc");
        let doc: Value = serde_json::from_slice(&doc_bytes).expect("parse result doc");
        assert_eq!(doc["texts"], json!([valid_json_text]));
        assert_eq!(doc["json"]["ok"], json!(true));
        assert_eq!(doc["json"]["extra_fingers"], json!(false));
        assert_eq!(doc["json"]["reason"], json!("clean portrait"));
        assert_eq!(doc["jsons"], json!([doc["json"]]));

        // 3. Truncated / schema-violating output fails cleanly with `schema_validation_failed`.
        let spool_bad = dir.path().join("spool_bad");
        fs::create_dir_all(&spool_bad).expect("create spool_bad");
        let bad_reply = server
            .finish_qwen_vlm_reply(
                &make_invoke("req-bad", spool_bad.clone()),
                0,
                &vlm_req,
                &[make_output(r#"{"extra_fingers":false,"ok":true}"#)],
            )
            .expect("finish_qwen_vlm_reply bad");
        assert_eq!(bad_reply["ok"], false);
        assert_eq!(bad_reply["outcome"]["terminal"], "failed");
        assert_eq!(bad_reply["outcome"]["code"], "schema_validation_failed");

        // 4. `finish_invoke_reply` also validates and attaches `json` alongside `text`, and
        //    reports `outcome.code == "schema_validation_failed"` on malformed/incomplete output.
        let spool_gen = dir.path().join("spool_gen");
        fs::create_dir_all(&spool_gen).expect("create spool_gen");
        let gen_reply = server
            .finish_invoke_reply(
                &make_invoke("req-gen", spool_gen.clone()),
                0,
                &make_output(valid_json_text),
                gen_req.schema.as_ref(),
            )
            .expect("finish_invoke_reply ok");
        assert_eq!(gen_reply["ok"], true);
        let gen_doc: Value =
            serde_json::from_slice(&fs::read(spool_gen.join(RESULT_DOCUMENT)).unwrap()).unwrap();
        assert_eq!(gen_doc["text"], json!(valid_json_text));
        assert_eq!(gen_doc["json"]["ok"], json!(true));

        let spool_gen_bad = dir.path().join("spool_gen_bad");
        fs::create_dir_all(&spool_gen_bad).expect("create spool_gen_bad");
        let gen_bad_reply = server
            .finish_invoke_reply(
                &make_invoke("req-gen-bad", spool_gen_bad),
                0,
                &make_output(r#"{"extra_fingers":false"#),
                gen_req.schema.as_ref(),
            )
            .expect("finish_invoke_reply bad");
        assert_eq!(gen_bad_reply["ok"], false);
        assert_eq!(gen_bad_reply["outcome"]["terminal"], "failed");
        assert_eq!(gen_bad_reply["outcome"]["code"], "schema_validation_failed");
    }

    #[test]
    fn consecutive_start_caps_raise_and_lower_cleanly_in_both_directions() {
        use std::sync::Mutex as StdMutex;
        use crate::allocator::DeviceBackend;

        struct RecordingCapBackend {
            device_capacity: u64,
            cap_history: StdMutex<Vec<(i32, Option<u64>)>>,
        }
        impl DeviceBackend for RecordingCapBackend {
            fn alloc_raw(&self, _device: i32, _size: usize) -> Result<(usize, u64), AllocError> {
                Ok((0x1000, 1))
            }
            fn free_raw(&self, _device: i32, _addr: usize, _token: u64, _size: usize) {}
            fn device_vram_room(&self, _device: i32) -> Option<(u64, u64)> {
                Some((self.device_capacity, self.device_capacity))
            }
            fn set_vram_cap(&self, device: i32, cap_bytes: Option<u64>) {
                self.cap_history.lock().unwrap().push((device, cap_bytes));
            }
        }

        let gib = 1024_u64 * 1024 * 1024;
        let six_gib = 6 * gib;
        let twenty_four_gib = 24 * gib;
        let make_start = |limit: Option<u64>| Start {
            devices: "cuda:0".into(),
            application: "cozy-llm".into(),
            package_interface: PathBuf::new(),
            call_interfaces: vec![],
            constructions: vec![],
            memo: None,
            gpu_memory_limit: limit,
            shared: false,
            display_limit: vec![],
            display_pace: None,
            dev: false,
            wasm_module: None,
            wasm_sha256: None,
        };

        // 1. Multi-client daemon with NO sticky CLI `--budget-mb`:
        //    6 GiB -> 24 GiB -> uncapped -> 6 GiB (with 14 GiB resident eviction) on SAME server.
        let backend = Arc::new(RecordingCapBackend {
            device_capacity: 32 * gib,
            cap_history: StdMutex::new(Vec::new()),
        });
        let bridge = AllocatorBridge::new(backend.clone(), None);
        let mut server = ExecutorServer::new_with_config(
            PathBuf::from("/tmp/cozy-llama-bidirectional-cap-test"),
            bridge,
            EngineConfig::default(),
        );

        // Session 1: 6 GiB
        assert_eq!(server.on_start_for_session(Some(1), make_start(Some(six_gib)))["ok"], true);
        assert_eq!(server.allocator().snapshot().budget_bytes, Some(six_gib));
        assert_eq!(server.allocator().device_vram_room(0), Some((six_gib, six_gib)));

        // Same session raises 6 GiB -> 24 GiB immediately (no sticky 6 GiB lock!)
        assert_eq!(
            server.on_start_for_session(Some(1), make_start(Some(twenty_four_gib)))["ok"],
            true
        );
        assert_eq!(server.allocator().snapshot().budget_bytes, Some(twenty_four_gib));
        assert_eq!(
            server.allocator().device_vram_room(0),
            Some((twenty_four_gib, twenty_four_gib))
        );

        // Disconnect session 1, connect session 2 with 6 GiB, disconnect, connect session 3 with 24 GiB.
        server.end_session(1, &HashSet::new());
        assert_eq!(server.allocator().snapshot().budget_bytes, None);
        assert_eq!(server.on_start_for_session(Some(2), make_start(Some(six_gib)))["ok"], true);
        assert_eq!(server.allocator().snapshot().budget_bytes, Some(six_gib));
        server.end_session(2, &HashSet::new());
        assert_eq!(
            server.on_start_for_session(Some(3), make_start(Some(twenty_four_gib)))["ok"],
            true
        );
        assert_eq!(server.allocator().snapshot().budget_bytes, Some(twenty_four_gib));

        // Seed a 14 GiB resident weight slot under 24 GiB, then lower 24 GiB -> 6 GiB:
        // must evict the oversized 14 GiB weight slot and clamp allocator/varena cap to 6 GiB!
        #[cfg(not(feature = "llama"))]
        {
            server.resident_weights.insert(
                "fp-14gib".into(),
                ResidentWeightSlot {
                    weight_bytes: 14 * gib,
                    vram_bytes: 14 * gib,
                    last_used_seq: 1,
                    last_used_at: Instant::now(),
                    mmproj_source: MmprojSource::None,
                    mmproj_path: None,
                    mmproj_attached: Arc::new(AtomicBool::new(false)),
                },
            );
            server.weight_lru_order.push_back("fp-14gib".into());
            assert_eq!(server.resident_vram_bytes(), 14 * gib);
        }

        assert_eq!(server.on_start_for_session(Some(3), make_start(Some(six_gib)))["ok"], true);
        assert_eq!(server.allocator().snapshot().budget_bytes, Some(six_gib));
        assert_eq!(
            server.resident_vram_bytes(),
            0,
            "lowering 24 GiB -> 6 GiB must evict oversized 14 GiB resident weights"
        );
        assert!(server.resident_weights.is_empty());

        // Raise back 6 GiB -> None (uncapped) -> full 32 GiB device room restored!
        assert_eq!(server.on_start_for_session(Some(3), make_start(None))["ok"], true);
        assert_eq!(server.allocator().snapshot().budget_bytes, None);
        assert_eq!(server.allocator().device_vram_room(0), Some((32 * gib, 32 * gib)));
        assert_eq!(backend.cap_history.lock().unwrap().last().copied(), Some((0, None)));

        // 2. Single-client mode (`session_id == None`): 6 GiB -> 24 GiB -> None -> 6 GiB.
        let mut single = ExecutorServer::new_with_config(
            PathBuf::from("/tmp/cozy-llama-single-cap-test"),
            AllocatorBridge::new(backend.clone(), None),
            EngineConfig::default(),
        );
        assert_eq!(single.on_start_for_session(None, make_start(Some(six_gib)))["ok"], true);
        assert_eq!(single.allocator().snapshot().budget_bytes, Some(six_gib));
        assert_eq!(single.on_start_for_session(None, make_start(Some(twenty_four_gib)))["ok"], true);
        assert_eq!(single.allocator().snapshot().budget_bytes, Some(twenty_four_gib));
        assert_eq!(single.on_start_for_session(None, make_start(None))["ok"], true);
        assert_eq!(single.allocator().snapshot().budget_bytes, None);
        assert_eq!(single.on_start_for_session(None, make_start(Some(six_gib)))["ok"], true);
        assert_eq!(single.allocator().snapshot().budget_bytes, Some(six_gib));

        // 3. Explicit CLI `--budget-mb` (`set_base_budget`) still enforces a hard process ceiling.
        let mut cli_capped = ExecutorServer::with_live_runtime(
            PathBuf::from("/tmp/cozy-llama-cli-cap-test"),
            EngineConfig::default(),
        );
        cli_capped.set_base_budget(Some(six_gib));
        assert_eq!(cli_capped.on_start_for_session(Some(1), make_start(None))["ok"], true);
        assert_eq!(cli_capped.allocator().snapshot().budget_bytes, Some(six_gib));
        assert_eq!(
            cli_capped.on_start_for_session(Some(1), make_start(Some(twenty_four_gib)))["ok"],
            true
        );
        assert_eq!(cli_capped.allocator().snapshot().budget_bytes, Some(six_gib));
    }

    #[test]
    fn split_partial_offload_slot_vram_excludes_cpu_weights_and_retains_under_cap() {
        let gib: u64 = 1024 * 1024 * 1024;

        // Partial offload: 30 GiB total model weights with 12 GiB live on GPU and 18 GiB on CPU.
        let split_breakdown = MemoryBreakdown {
            buffers: Vec::new(),
            device_model_bytes: 11 * gib,
            device_context_bytes: 512 * 1024 * 1024,
            device_compute_bytes: 512 * 1024 * 1024,
            host_total_bytes: 18 * gib,
        };
        // 1. Positive GPU allocator delta (CUDA/varena) must NOT be floored up to 30 GiB total weights.
        assert_eq!(
            compute_loaded_slot_vram_bytes(12 * gib, None, false, 30 * gib),
            12 * gib
        );
        assert_eq!(
            compute_loaded_slot_vram_bytes(12 * gib, Some(&split_breakdown), false, 30 * gib),
            12 * gib
        );
        // 2. Non-varena / Metal build (`alloc_delta == 0`) with breakdown uses GPU-only total (12 GiB).
        assert_eq!(
            compute_loaded_slot_vram_bytes(0, Some(&split_breakdown), false, 30 * gib),
            12 * gib
        );
        // 3. 100% CPU offload (`device_total == 0` or `cpu_only == true`) reports 0 GPU bytes.
        let cpu_only_breakdown = MemoryBreakdown {
            host_total_bytes: 30 * gib,
            ..MemoryBreakdown::default()
        };
        assert_eq!(
            compute_loaded_slot_vram_bytes(0, Some(&cpu_only_breakdown), false, 30 * gib),
            0
        );
        assert_eq!(
            compute_loaded_slot_vram_bytes(0, None, true, 30 * gib),
            0
        );
        // 4. Fallback to estimated incoming VRAM ONLY when telemetry is genuinely unavailable.
        assert_eq!(
            compute_loaded_slot_vram_bytes(0, None, false, 30 * gib),
            30 * gib
        );

        // 5. Retain vs evict split model using GPU-only slot floor (12 GiB), never 30 GiB total.
        #[cfg(not(feature = "llama"))]
        {
            let mut server = ExecutorServer::with_default_allocator(PathBuf::from(
                "/tmp/cozy-llama-split-slot-retention-test",
            ));
            let split_slot_vram =
                compute_loaded_slot_vram_bytes(12 * gib, Some(&split_breakdown), false, 30 * gib);
            server.resident_weights.insert(
                "fp-split-30g".into(),
                ResidentWeightSlot {
                    weight_bytes: 30 * gib,
                    vram_bytes: split_slot_vram,
                    last_used_seq: 1,
                    last_used_at: Instant::now(),
                    mmproj_source: MmprojSource::None,
                    mmproj_path: None,
                    mmproj_attached: Arc::new(AtomicBool::new(false)),
                },
            );
            server.weight_lru_order.push_back("fp-split-30g".into());
            assert_eq!(server.resident_vram_bytes(), 12 * gib);
            let mem = server.memory_snapshot(Some(&split_breakdown));
            assert_eq!(mem["resident_weight_bytes"], json!(30 * gib));
            assert_eq!(mem["resident_vram_bytes"], json!(12 * gib));

            // Tighter 16 GiB cap retains the 12 GiB-GPU / 30 GiB-total split model.
            let make_start = |limit: Option<u64>| Start {
                devices: "cuda:0".into(),
                application: "llm".into(),
                gpu_memory_limit: limit,
                ..Start::default()
            };
            assert_eq!(
                server.on_start_for_session(Some(1), make_start(Some(16 * gib)))["ok"],
                true
            );
            assert_eq!(
                server.resident_weight_count(),
                1,
                "16 GiB cap must retain a split model using only 12 GiB on GPU"
            );
            assert_eq!(server.resident_vram_bytes(), 12 * gib);

            // Under a 20 GiB multi-TE VRAM budget, a 6 GiB incoming model fits alongside 12 GiB.
            server.set_max_vram_bytes(Some(20 * gib));
            assert_eq!(
                server.on_start_for_session(Some(1), make_start(Some(20 * gib)))["ok"],
                true
            );
            assert!(
                server.evict_lru_for_incoming(6 * gib).is_empty(),
                "12 GiB GPU split model + 6 GiB incoming fits within 20 GiB budget"
            );
            assert_eq!(server.resident_weight_count(), 1);

            // Lowering cap to 8 GiB (< 12 GiB GPU resident) DOES evict the split model.
            assert_eq!(
                server.on_start_for_session(Some(1), make_start(Some(8 * gib)))["ok"],
                true
            );
            assert_eq!(server.resident_weight_count(), 0);
            assert_eq!(server.resident_vram_bytes(), 0);
        }
    }

    #[test]
    fn encode_only_gemma4_unified_refuses_text_generation_but_allows_hidden_states() {
        use tensorfs::format::{ClassRef, Component, Config, Header};

        let dir = tempfile::tempdir().expect("tempdir");
        let store = Store::shared(dir.path()).expect("open store");

        let make_ck = |comp_name: &str, cfg: Config| -> Checkpoint {
            let header = Header::new(
                Vec::new(),
                None,
                vec![Component {
                    name: comp_name.into(),
                    class: ClassRef::new("transformers", "5", "Gemma4ForConditionalGeneration"),
                    config: cfg,
                    tensors: Vec::new(),
                    assets: BTreeMap::new(),
                    config_file: None,
                }],
                BTreeMap::new(),
            )
            .expect("header");
            let href = store
                .put_bytes(&header.to_cbor().expect("cbor"))
                .expect("put header");
            store.checkpoint(&href).expect("checkpoint")
        };

        let mut unified_cfg = Config::new();
        unified_cfg.insert("model_type".into(), json!("gemma4_unified"));
        unified_cfg.insert("gemma_version".into(), json!("gemma4-12b-ltx-v1"));
        unified_cfg.insert(
            "text_config".into(),
            json!({ "model_type": "gemma4_unified_text" }),
        );
        let unified_ck = make_ck("text_encoder", unified_cfg);
        assert!(is_encode_only_gemma4_unified(&unified_ck));

        let mut e2b_cfg = Config::new();
        e2b_cfg.insert("model_type".into(), json!("gemma4"));
        e2b_cfg.insert("text_config".into(), json!({ "model_type": "gemma4_text" }));
        let e2b_ck = make_ck("model", e2b_cfg);
        assert!(!is_encode_only_gemma4_unified(&e2b_ck));

        #[cfg(not(feature = "llama"))]
        {
            let mut server = ExecutorServer::with_default_allocator(dir.path().to_path_buf());
            server.constructions.insert(
                "c-ltx-te".into(),
                LoadedConstruction {
                    snapshot: "snap-unified".into(),
                    lora_snapshots: Vec::new(),
                    weights_fingerprint: "fp-unified".into(),
                    application: "qwen3_5:app".into(),
                    store_root: dir.path().to_path_buf(),
                    checkpoint: unified_ck,
                    component: None,
                    lora_overlay: None,
                    plan: GgufMetadataPlan {
                        version: 3,
                        kv: Vec::new(),
                        tensors: Vec::new(),
                        tensor_index: BTreeMap::new(),
                        unbakeable_lora_targets: Vec::new(),
                    },
                    weight_bytes: 0,
                    mmproj_source: MmprojSource::None,
                    mmproj_path: None,
                    mmproj_attached: Arc::new(AtomicBool::new(false)),
                },
            );

            let ask_reply = server.on_prepare(PrepareRequest {
                request_id: "req-ask".into(),
                construction: "c-ltx-te".into(),
                entrypoint: "ask".into(),
                payload: ExecJson(json!({ "prompt": "Sunlit ocean waves" })),
                attention_kernel: String::new(),
                bits: 0,
                input_metadata: BTreeMap::new(),
                project_scope: None,
            });
            assert_eq!(ask_reply["ok"], false);
            assert_eq!(ask_reply["code"], "encode_only_checkpoint");

            let hs_reply = server.on_prepare(PrepareRequest {
                request_id: "req-hs".into(),
                construction: "c-ltx-te".into(),
                entrypoint: "encode_hidden_states".into(),
                payload: ExecJson(json!({
                    "prompt": "Sunlit ocean waves",
                    "gemma4_all_layers": 48,
                    "dtype": "bf16"
                })),
                attention_kernel: String::new(),
                bits: 0,
                input_metadata: BTreeMap::new(),
                project_scope: None,
            });
            assert_eq!(hs_reply["ok"], true);
        }
    }

    #[test]
    fn open_binding_checkpoint_accepts_q4_0_and_mxfp4_while_strict_readonly_refuses() {
        use crate::loader::{resolve_tensor_ggml, test_q4_0_mxfp4_fixture, ResolvedSource};
        use tensorfs::store::StoreWriter;

        let dir = tempfile::tempdir().expect("tempdir");
        let mut writer = StoreWriter::open_exclusive(dir.path()).expect("open writer");
        writer
            .complete_reconciliation(&std::collections::BTreeSet::new(), &std::collections::BTreeSet::new())
            .expect("reconcile");
        let (header_ref, header_bytes, tree_ref) = test_q4_0_mxfp4_fixture(&writer);

        let ro = ReadOnlyStore::open(dir.path()).expect("open readonly");
        // Strassen's strict ExecLayout::validate_header invariant MUST remain intact.
        for err in [
            ro.checkpoint_by_digest(&header_ref.sha256),
            ro.at_checkpoint(&tree_ref),
            ro.view(&header_bytes, &[]),
        ] {
            assert!(
                err.unwrap_err().to_string().contains("ggml.q4_0"),
                "strict ReadOnlyStore open must keep refusing ggml.q4_0"
            );
        }

        // cozy-llm's open_binding_checkpoint MUST accept header digest, commit tree digest, and
        // inline view for Q4_0 + MXFP4 checkpoints.
        for binding in [
            executor_api::Binding { snapshot: header_ref.id(), ..executor_api::Binding::default() },
            executor_api::Binding { snapshot: tree_ref.id(), ..executor_api::Binding::default() },
            executor_api::Binding {
                view: Some(executor_api::View {
                    header: base64::engine::general_purpose::STANDARD.encode(&header_bytes),
                    own: Vec::new(),
                }),
                ..executor_api::Binding::default()
            },
        ] {
            let ck = open_binding_checkpoint(&ro, &binding)
                .expect("cozy-llm must open Q4_0 + MXFP4 checkpoint cleanly");
            assert_eq!(resolve_tensor_ggml(ck.tensor("model", "blk.0.attn_q.weight").unwrap()).unwrap().ggml_type.name, "q4_0");
            let resolved_mx = resolve_tensor_ggml(ck.tensor("model", "blk.0.attn_k.weight").unwrap()).unwrap();
            assert_eq!(resolved_mx.ggml_type.name, "q8_0");
            assert!(matches!(resolved_mx.source, ResolvedSource::TranscodeEncodedToQ8_0 { .. }));
            assert_eq!(ck.read("model", "blk.0.attn_k.weight").unwrap().len(), 2 * 32 * 4);
        }
    }
}
