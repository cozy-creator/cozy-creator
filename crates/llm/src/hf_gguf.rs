//! Zero-Python HuggingFace TensorFS config + tokenizer asset → GGUF metadata synthesizer.
//!
//! Synthesizes `llama.cpp` `b12466`-compatible architecture and tokenizer GGUF KV tables directly
//! from HuggingFace-imported TensorFS `cozytensors/1` components (without pre-baked
//! `component.config["gguf"]` metadata or external Python conversion scripts).
//!
//! Supported HuggingFace architectures:
//! - **Qwen2.5-VL (`qwen2`)**: `Qwen2_5_VLForConditionalGeneration` / `Qwen2_5_VLTextModel` /
//!   `model_type ∈ {"qwen2_5_vl", "qwen2_5_vl_text"}`, mapped onto `llama.cpp`'s native `"qwen2"`
//!   text architecture (preserving QKV biases, `rope_theta = 1_000_000.0`, `rms_norm_eps = 1e-6`,
//!   and `mrope_section`), supporting both Kandinsky 6.0 (`hidden_states[-1]` / `FinalNorm`) and
//!   Hy-Nomas (`hidden_states[-3]` / `l_out-25`).
//! - **Qwen3-VL (`qwen3vl`)**: `Qwen3VLForConditionalGeneration` / `model_type == "qwen3_vl"`,
//!   including MiniMax-H3 pruned pre-norm checkpoints (`cozy_h3.retained_decoder_layers`,
//!   `output == "pre_norm"`, `language_model_head == false`), M-RoPE `dimension_sections`, and
//!   DeepStack layer counts (`qwen3vl.n_deepstack_layers`).
//! - **Qwen3 (`qwen3`)**: `Qwen3ForCausalLM` / `model_type == "qwen3"`.
//! - **Qwen3.5 (`qwen35`)**: `Qwen3_5ForConditionalGeneration` / `Qwen3_5ForCausalLM` /
//!   `model_type == "qwen3_5"`, including Gated DeltaNet SSM hyperparameters and recurrent layer
//!   masks.
//! - **Qwen3.5 MoE / Qwen3.6 (`qwen35moe`)**: `Qwen3_5MoeForConditionalGeneration` /
//!   `Qwen3_5MoeForCausalLM` / `model_type == "qwen3_5_moe"`, combining Gated DeltaNet SSM
//!   hyperparameters with routed + shared MoE expert dimensions.
//! - **Mistral3 (`mistral3`)**: `Mistral3ForConditionalGeneration` / `Ministral3ForCausalLM` /
//!   `model_type == "mistral3"`.
//! - **Gemma4 (`gemma4`)**: `Gemma4ForConditionalGeneration` / `model_type == "gemma4"`,
//!   including SWA sliding-window masks, dual head dims, and shared KV layers.

#![forbid(unsafe_code)]

use std::collections::{HashMap, HashSet};

use serde_json::Value as Json;
use tensorfs::format::Component;
use tensorfs::store::Checkpoint;

use crate::loader::{
    is_vision_only_tensor_key, resolve_tensor_ggml, GgufScalarType, GgufValue, LoadError, Result,
};

/// `LLAMA_FTYPE_ALL_F32` (`include/llama.h`, `llama.cpp` `b12466`).
const LLAMA_FTYPE_ALL_F32: u32 = 0;
/// `LLAMA_FTYPE_MOSTLY_F16` (`include/llama.h`, `llama.cpp` `b12466`).
const LLAMA_FTYPE_MOSTLY_F16: u32 = 1;
/// `LLAMA_FTYPE_MOSTLY_Q8_0` (`include/llama.h`, `llama.cpp` `b12466`).
const LLAMA_FTYPE_MOSTLY_Q8_0: u32 = 7;
/// `LLAMA_FTYPE_MOSTLY_BF16` (`include/llama.h`, `llama.cpp` `b12466`).
const LLAMA_FTYPE_MOSTLY_BF16: u32 = 32;

/// `LLAMA_TOKEN_TYPE_NORMAL` (`include/llama.h`).
const LLAMA_TOKEN_TYPE_NORMAL: i32 = 1;
/// `LLAMA_TOKEN_TYPE_CONTROL` (`include/llama.h`).
const LLAMA_TOKEN_TYPE_CONTROL: i32 = 3;
/// `LLAMA_TOKEN_TYPE_USER_DEFINED` (`include/llama.h`).
const LLAMA_TOKEN_TYPE_USER_DEFINED: i32 = 4;
/// `LLAMA_TOKEN_TYPE_UNUSED` (`include/llama.h`).
const LLAMA_TOKEN_TYPE_UNUSED: i32 = 5;
/// `LLAMA_TOKEN_TYPE_BYTE` (`include/llama.h`).
const LLAMA_TOKEN_TYPE_BYTE: i32 = 6;

/// Returns `true` when `token` is a SentencePiece / Gemma-4 byte-fallback token (`<0x00>`..`<0xFF>`),
/// matching `llama.cpp`'s `LlamaHfVocab::get_token_type` (`^<0x[0-9A-Fa-f]{2}>$`).
fn is_byte_fallback_token(token: &str) -> bool {
    let b = token.as_bytes();
    b.len() == 6
        && b[0] == b'<'
        && b[1] == b'0'
        && b[2] == b'x'
        && b[3].is_ascii_hexdigit()
        && b[4].is_ascii_hexdigit()
        && b[5] == b'>'
}

/// Default Qwen2.5-VL M-RoPE section widths padded to 4 axes (`[T, H, W, 0]`).
const QWEN25VL_DEFAULT_MROPE_SECTIONS: [i32; 4] = [16, 24, 24, 0];
/// Default Qwen3-VL M-RoPE section widths padded to 4 axes (`[T, H, W, 0]`).
const QWEN3VL_DEFAULT_MROPE_SECTIONS: [i32; 4] = [24, 20, 20, 0];
/// Default Qwen3.5 M-RoPE section widths padded to 4 axes (`conversion/qwen.py`).
const QWEN35_DEFAULT_MROPE_SECTIONS: [i32; 4] = [11, 11, 10, 0];

/// Upper bound on synthesized dense vocabulary size (4 Mi tokens) to prevent OOM on malformed or
/// untrusted HuggingFace metadata.
pub const MAX_SYNTH_VOCAB_SIZE: usize = 4_194_304;

/// Maximum transformer block count supported by `llama.cpp` `b12466` (`LLAMA_MAX_LAYERS`).
pub const LLAMA_MAX_LAYERS: usize = 512;

/// HuggingFace LLM architectures supported by the zero-Python GGUF KV synthesizer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HfArch {
    Qwen25Vl,
    Qwen3Vl,
    Qwen35,
    Qwen35Moe,
    Qwen3,
    Mistral3,
    Gemma4,
}

impl HfArch {
    /// Canonical `general.architecture` string expected by `llama.cpp` `b12466`.
    pub const fn gguf_arch(self) -> &'static str {
        match self {
            Self::Qwen25Vl => "qwen2",
            Self::Qwen3Vl => "qwen3vl",
            Self::Qwen35 => "qwen35",
            Self::Qwen35Moe => "qwen35moe",
            Self::Qwen3 => "qwen3",
            Self::Mistral3 => "mistral3",
            Self::Gemma4 => "gemma4",
        }
    }

    /// Default `tokenizer.ggml.model` string expected by `llama.cpp` `b12466`.
    pub const fn default_tokenizer_model(self) -> &'static str {
        match self {
            Self::Qwen25Vl
            | Self::Qwen3Vl
            | Self::Qwen35
            | Self::Qwen35Moe
            | Self::Qwen3
            | Self::Mistral3 => "gpt2",
            Self::Gemma4 => "gemma4",
        }
    }

    /// Default `tokenizer.ggml.pre` pre-tokenizer identifier expected by `llama.cpp` `b12466`.
    pub const fn default_tokenizer_pre(self) -> &'static str {
        match self {
            Self::Qwen25Vl | Self::Qwen3Vl | Self::Qwen35 | Self::Qwen35Moe | Self::Qwen3 => {
                "qwen2"
            }
            Self::Mistral3 => "tekken",
            Self::Gemma4 => "gemma4",
        }
    }

    /// Default `tokenizer.ggml.add_bos_token` when omitted from `tokenizer_config.json`.
    pub const fn default_add_bos_token(self) -> bool {
        match self {
            Self::Qwen25Vl | Self::Qwen3Vl | Self::Qwen35 | Self::Qwen35Moe | Self::Qwen3 => false,
            Self::Mistral3 | Self::Gemma4 => true,
        }
    }
}

/// Output of [`synthesize_hf_gguf_metadata`].
#[derive(Clone, Debug)]
pub struct SynthesizedHfMetadata {
    pub arch: HfArch,
    pub block_count: usize,
    pub embedding_length: u64,
    pub kv: Vec<(String, GgufValue)>,
    /// Optional synthesized `rope_freqs.weight` (`F32`, `[head_dim_full / 2]`) required by
    /// `llama.cpp` `b12466` for Gemma 4 full-attention proportional RoPE layers.
    pub rope_freqs_f32: Option<Vec<f32>>,
}

fn match_arch_tag(tag: &str) -> Option<HfArch> {
    match tag {
        "Qwen2_5_VLForConditionalGeneration"
        | "Qwen2_5_VLModel"
        | "Qwen2_5_VLTextModel"
        | "qwen2_5_vl"
        | "qwen2_5_vl_text"
        | "qwen25vl" => Some(HfArch::Qwen25Vl),
        "Qwen3VLForConditionalGeneration"
        | "Qwen3VLModel"
        | "Qwen3VLTextModel"
        | "qwen3_vl"
        | "qwen3_vl_text"
        | "qwen3vl" => Some(HfArch::Qwen3Vl),
        "Qwen3_5ForConditionalGeneration"
        | "Qwen3_5ForCausalLM"
        | "Qwen3_5Model"
        | "Qwen3_5TextModel"
        | "OpenJevModel"
        | "qwen3_5"
        | "qwen3_5_text"
        | "qwen35" => Some(HfArch::Qwen35),
        "Qwen3_5MoeForConditionalGeneration"
        | "Qwen3_5MoeForCausalLM"
        | "Qwen3_5MoeModel"
        | "Qwen3_5MoeTextModel"
        | "qwen3_5_moe"
        | "qwen3_5_moe_text"
        | "qwen35moe" => Some(HfArch::Qwen35Moe),
        "Qwen3ForCausalLM" | "Qwen3Model" | "qwen3" => Some(HfArch::Qwen3),
        "Mistral3ForConditionalGeneration"
        | "Mistral3Model"
        | "Ministral3ForCausalLM"
        | "Ministral3Model"
        | "mistral3"
        | "ministral3" => Some(HfArch::Mistral3),
        "Gemma4ForConditionalGeneration"
        | "Gemma4UnifiedForConditionalGeneration"
        | "Gemma4ForCausalLM"
        | "Gemma4TextModel"
        | "Gemma4Model"
        | "gemma4"
        | "gemma4_text"
        | "gemma4_unified"
        | "gemma4_unified_text" => Some(HfArch::Gemma4),
        _ => None,
    }
}

/// Detect a supported HuggingFace architecture from `component.config` (`architectures`,
/// `model_type`, `text_config.model_type`) or `component.class.name`.
pub fn detect_hf_arch(component: &Component) -> Option<HfArch> {
    if let Some(arches) = component.config.get("architectures").and_then(Json::as_array) {
        for entry in arches {
            if let Some(arch) = entry.as_str().and_then(match_arch_tag) {
                return Some(arch);
            }
        }
    }
    if let Some(arch) = component
        .config
        .get("model_type")
        .and_then(Json::as_str)
        .and_then(match_arch_tag)
    {
        return Some(arch);
    }
    if let Some(arch) = component
        .config
        .get("text_config")
        .and_then(|v| v.get("model_type"))
        .and_then(Json::as_str)
        .and_then(match_arch_tag)
    {
        return Some(arch);
    }
    match_arch_tag(&component.class.name)
}

/// Returns `true` when `component.config` carries HuggingFace model config fields
/// (`architectures`, `model_type`, or `text_config`) even if the architecture is unsupported.
pub fn has_hf_config_markers(component: &Component) -> bool {
    component.config.contains_key("architectures")
        || component.config.contains_key("model_type")
        || component.config.contains_key("text_config")
}

// --------------------------------------------------------------------------- Config helpers

struct TextConfigView<'a> {
    primary: Option<&'a serde_json::Map<String, Json>>,
    fallback: &'a serde_json::Map<String, Json>,
}

impl<'a> TextConfigView<'a> {
    fn new(component: &'a Component) -> Self {
        let primary = component
            .config
            .get("text_config")
            .and_then(Json::as_object);
        Self {
            primary,
            fallback: &component.config,
        }
    }

    fn get(&self, key: &str) -> Option<&'a Json> {
        self.primary
            .and_then(|m| m.get(key))
            .filter(|v| !v.is_null())
            .or_else(|| self.fallback.get(key).filter(|v| !v.is_null()))
    }

    fn get_any(&self, keys: &[&str]) -> Option<&'a Json> {
        keys.iter().find_map(|k| self.get(k))
    }

    fn get_u64_any(&self, keys: &[&str]) -> Option<u64> {
        self.get_any(keys).and_then(Json::as_u64)
    }

    fn get_u32_any(&self, keys: &[&str]) -> Result<Option<u32>> {
        match self.get_u64_any(keys) {
            Some(v) => u32::try_from(v).map(Some).map_err(|_| {
                LoadError::Metadata(format!("HF config value `{}`={v} exceeds u32", keys[0]))
            }),
            None => Ok(None),
        }
    }

    fn req_u32_any(&self, keys: &[&str], label: &str) -> Result<u32> {
        self.get_u32_any(keys)?.ok_or_else(|| {
            LoadError::Metadata(format!(
                "missing required HuggingFace config field `{label}` (tried {keys:?})"
            ))
        })
    }

    fn get_f32_any(&self, keys: &[&str]) -> Option<f32> {
        self.get_any(keys).and_then(Json::as_f64).map(|v| v as f32)
    }

    fn get_bool(&self, key: &str) -> Option<bool> {
        self.get(key).and_then(Json::as_bool)
    }

    fn rope_params(&self) -> Option<&'a serde_json::Map<String, Json>> {
        self.get("rope_parameters")
            .and_then(Json::as_object)
            .or_else(|| self.get("rope_scaling").and_then(Json::as_object))
    }

    fn full_attn_rope_params(&self) -> Option<&'a serde_json::Map<String, Json>> {
        let rp = self.rope_params()?;
        rp.get("full_attention")
            .and_then(Json::as_object)
            .or(Some(rp))
    }

    fn swa_rope_params(&self) -> Option<&'a serde_json::Map<String, Json>> {
        self.rope_params()?
            .get("sliding_attention")
            .and_then(Json::as_object)
    }
}

/// Extract the 0-based text transformer layer index from either a GGUF key (`blk.<N>.*`) or
/// an HF key (`*.layers.<N>.*` / `layers.<N>.*`), returning `None` for vision-only keys.
fn extract_text_layer_index(key: &str) -> Option<usize> {
    if is_vision_only_tensor_key(key)
        || key.starts_with("mtp.")
        || key.starts_with("model.mtp.")
    {
        return None;
    }
    if let Some(rest) = key.strip_prefix("blk.") {
        let (digits, _) = rest.split_once('.')?;
        if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) {
            return digits.parse::<usize>().ok();
        }
    }
    let mut parts = key.split('.');
    while let Some(seg) = parts.next() {
        if seg == "layers" {
            let num = parts.next()?;
            if !num.is_empty() && num.bytes().all(|b| b.is_ascii_digit()) {
                return num.parse::<usize>().ok();
            }
        }
    }
    None
}

/// Return `max(layer_idx + 1)` across all present non-vision text transformer block tensors.
fn max_present_text_layer_count(component: &Component) -> Result<Option<usize>> {
    let Some(max_idx) = component
        .tensors
        .iter()
        .filter_map(|t| extract_text_layer_index(&t.key))
        .max()
    else {
        return Ok(None);
    };
    let count = max_idx.checked_add(1).ok_or_else(|| {
        LoadError::Metadata(format!("present text layer index {max_idx} overflows usize"))
    })?;
    Ok(Some(count))
}

/// Resolve the actual retained transformer layer count (`<arch>.block_count`).
///
/// Priority:
/// 1. `component.config["cozy_h3"]["retained_decoder_layers"]` when present (e.g. `50` on
///    `minimaxai/minimax-h3@1.0.0-rc.8` even though `text_config.num_hidden_layers == 64`).
/// 2. `max(layer_idx + 1)` across actual present non-vision `layers.{i}` / `blk.{i}` tensors in
///    `component.tensors`.
/// 3. `text_config.num_hidden_layers` (or top-level `num_hidden_layers`).
///
/// Always capped by `num_hidden_layers` when present so pruned checkpoints never ask `llama.cpp`
/// for missing layers.
fn resolve_block_count(component: &Component, text_cfg: &TextConfigView<'_>) -> Result<usize> {
    let config_layers = text_cfg
        .get_u64_any(&["num_hidden_layers", "n_layer", "num_layers"])
        .map(|n| {
            usize::try_from(n).map_err(|_| {
                LoadError::Metadata(format!("num_hidden_layers={n} overflows usize"))
            })
        })
        .transpose()?;

    let retained = if let Some(h3) = component.config.get("cozy_h3").and_then(Json::as_object)
        && let Some(val) = h3.get("retained_decoder_layers")
    {
        let n = val.as_u64().ok_or_else(|| {
            LoadError::Metadata(format!(
                "cozy_h3.retained_decoder_layers must be a positive integer, got {val}"
            ))
        })?;
        let n_usize = usize::try_from(n).map_err(|_| {
            LoadError::Metadata(format!(
                "cozy_h3.retained_decoder_layers={n} overflows usize"
            ))
        })?;
        if n_usize == 0 {
            return Err(LoadError::Metadata(
                "cozy_h3.retained_decoder_layers must be >= 1".into(),
            ));
        }
        Some(n_usize)
    } else {
        None
    };

    let present = max_present_text_layer_count(component)?;

    let raw = retained
        .or(present)
        .or(config_layers)
        .ok_or_else(|| {
            LoadError::Metadata(
                "cannot determine block_count: missing cozy_h3.retained_decoder_layers, layer tensors, and num_hidden_layers".into(),
            )
        })?;

    let effective = match config_layers {
        Some(max_cfg) if max_cfg > 0 => raw.min(max_cfg),
        _ => raw,
    };
    if effective == 0 {
        return Err(LoadError::Metadata("resolved block_count must be >= 1".into()));
    }
    if effective > LLAMA_MAX_LAYERS {
        return Err(LoadError::Metadata(format!(
            "resolved block_count={effective} exceeds LLAMA_MAX_LAYERS ({LLAMA_MAX_LAYERS})"
        )));
    }
    Ok(effective)
}

/// Infer `general.file_type` (`enum llama_ftype`) from the resolved `ggml` types of non-vision
/// 2D+ weight tensors in `component.tensors`.
fn infer_file_type(component: &Component) -> u32 {
    let has_composed_adapters = component
        .assets
        .contains_key(crate::lora::COMPOSED_ADAPTER_GRAPH_ASSET);
    let mut saw_q8_0 = false;
    let mut saw_bf16 = false;
    let mut saw_f16 = false;
    for tensor in &component.tensors {
        if has_composed_adapters && crate::lora::is_composed_adapter_factor_key(&tensor.key) {
            continue;
        }
        let logical_owned = if has_composed_adapters {
            crate::lora::strip_base_layer_alias_key(&tensor.key)
        } else {
            None
        };
        let logical_key = logical_owned.as_deref().unwrap_or(tensor.key.as_str());
        if is_vision_only_tensor_key(logical_key) || tensor.shape.len() < 2 {
            continue;
        }
        if let Ok(resolved) = resolve_tensor_ggml(tensor) {
            match resolved.ggml_type.name {
                "q8_0" => saw_q8_0 = true,
                "bf16" => saw_bf16 = true,
                "f16" => saw_f16 = true,
                _ => {}
            }
        }
    }
    if saw_q8_0 {
        LLAMA_FTYPE_MOSTLY_Q8_0
    } else if saw_bf16 {
        LLAMA_FTYPE_MOSTLY_BF16
    } else if saw_f16 {
        LLAMA_FTYPE_MOSTLY_F16
    } else {
        LLAMA_FTYPE_ALL_F32
    }
}

fn find_embed_tokens_rows(component: &Component) -> Option<usize> {
    const CANDIDATES: &[&str] = &[
        "model.language_model.embed_tokens.weight",
        "language_model.model.embed_tokens.weight",
        "language_model.embed_tokens.weight",
        "model.embed_tokens.weight",
        "embed_tokens.weight",
        "token_embd.weight",
    ];
    let has_composed_adapters = component
        .assets
        .contains_key(crate::lora::COMPOSED_ADAPTER_GRAPH_ASSET);
    component
        .tensors
        .iter()
        .find(|t| {
            let logical_owned = if has_composed_adapters {
                crate::lora::strip_base_layer_alias_key(&t.key)
            } else {
                None
            };
            let logical_key = logical_owned.as_deref().unwrap_or(t.key.as_str());
            CANDIDATES.contains(&logical_key)
        })
        .and_then(|t| t.shape.first().copied())
        .and_then(|rows| usize::try_from(rows).ok())
}

fn parse_mrope_sections(text_cfg: &TextConfigView<'_>) -> Result<Option<[i32; 4]>> {
    let raw = text_cfg
        .rope_params()
        .and_then(|rp| rp.get("mrope_section"))
        .filter(|v| !v.is_null())
        .or_else(|| {
            text_cfg
                .full_attn_rope_params()
                .and_then(|rp| rp.get("mrope_section"))
                .filter(|v| !v.is_null())
        });
    let Some(val) = raw else {
        return Ok(None);
    };
    let arr = val.as_array().ok_or_else(|| {
        LoadError::Metadata(format!("mrope_section must be a JSON array, got {val}"))
    })?;
    let mut out = [0i32; 4];
    for (slot, item) in out.iter_mut().zip(arr.iter().take(4)) {
        let n = item.as_i64().ok_or_else(|| {
            LoadError::Metadata(format!("mrope_section entry must be an integer, got {item}"))
        })?;
        *slot = i32::try_from(n).map_err(|_| {
            LoadError::Metadata(format!("mrope_section entry {n} overflows i32"))
        })?;
    }
    Ok(Some(out))
}

fn extract_rope_theta(text_cfg: &TextConfigView<'_>, default: f32) -> f32 {
    text_cfg
        .full_attn_rope_params()
        .and_then(|rp| rp.get("rope_theta"))
        .and_then(Json::as_f64)
        .or_else(|| {
            text_cfg
                .rope_params()
                .and_then(|rp| rp.get("rope_theta"))
                .and_then(Json::as_f64)
        })
        .or_else(|| {
            text_cfg
                .get("rope_scaling")
                .and_then(Json::as_object)
                .and_then(|rp| rp.get("rope_theta"))
                .and_then(Json::as_f64)
        })
        .or_else(|| text_cfg.get("rope_theta").and_then(Json::as_f64))
        .map_or(default, |v| v as f32)
}

fn push_kv(kv: &mut Vec<(String, GgufValue)>, key: impl Into<String>, value: GgufValue) {
    kv.push((key.into(), value));
}

fn push_rope_scaling_kvs(
    kv: &mut Vec<(String, GgufValue)>,
    arch: &str,
    text_cfg: &TextConfigView<'_>,
) -> Result<()> {
    let Some(rp) = text_cfg.full_attn_rope_params() else {
        return Ok(());
    };
    let Some(rope_type) = rp
        .get("rope_type")
        .or_else(|| rp.get("type"))
        .and_then(Json::as_str)
    else {
        return Ok(());
    };
    let factor = rp.get("factor").and_then(Json::as_f64).map(|v| v as f32);

    match rope_type {
        "linear" => {
            if let Some(f) = factor {
                push_kv(
                    kv,
                    format!("{arch}.rope.scaling.type"),
                    GgufValue::String("linear".into()),
                );
                push_kv(
                    kv,
                    format!("{arch}.rope.scaling.factor"),
                    GgufValue::Float32(f),
                );
            }
        }
        "yarn" => {
            if let Some(f) = factor {
                push_kv(
                    kv,
                    format!("{arch}.rope.scaling.type"),
                    GgufValue::String("yarn".into()),
                );
                push_kv(
                    kv,
                    format!("{arch}.rope.scaling.factor"),
                    GgufValue::Float32(f),
                );
                if let Some(orig) = rp
                    .get("original_max_position_embeddings")
                    .and_then(Json::as_u64)
                {
                    let orig_u32 = u32::try_from(orig).map_err(|_| {
                        LoadError::Metadata(format!(
                            "original_max_position_embeddings={orig} overflows u32"
                        ))
                    })?;
                    push_kv(
                        kv,
                        format!("{arch}.rope.scaling.original_context_length"),
                        GgufValue::Uint32(orig_u32),
                    );
                }
                if let Some(v) = rp.get("extrapolation_factor").and_then(Json::as_f64) {
                    push_kv(
                        kv,
                        format!("{arch}.rope.scaling.yarn_ext_factor"),
                        GgufValue::Float32(v as f32),
                    );
                }
                if let Some(v) = rp
                    .get("attention_factor")
                    .or_else(|| rp.get("attn_factor"))
                    .and_then(Json::as_f64)
                {
                    push_kv(
                        kv,
                        format!("{arch}.rope.scaling.yarn_attn_factor"),
                        GgufValue::Float32(v as f32),
                    );
                }
                if let Some(v) = rp.get("beta_fast").and_then(Json::as_f64) {
                    push_kv(
                        kv,
                        format!("{arch}.rope.scaling.yarn_beta_fast"),
                        GgufValue::Float32(v as f32),
                    );
                }
                if let Some(v) = rp.get("beta_slow").and_then(Json::as_f64) {
                    push_kv(
                        kv,
                        format!("{arch}.rope.scaling.yarn_beta_slow"),
                        GgufValue::Float32(v as f32),
                    );
                }
                if let Some(v) = rp.get("mscale_all_dim").and_then(Json::as_f64) {
                    push_kv(
                        kv,
                        format!("{arch}.rope.scaling.yarn_log_multiplier"),
                        GgufValue::Float32(v as f32),
                    );
                }
            }
        }
        "su" | "longrope" => {
            push_kv(
                kv,
                format!("{arch}.rope.scaling.type"),
                GgufValue::String("longrope".into()),
            );
        }
        // "default", "mrope", "proportional", "dynamic", "llama3" need no generic rope.scaling.type.
        _ => {}
    }
    Ok(())
}

// --------------------------------------------------------------------------- Tokenizer synthesis

struct AssetLookup<'a> {
    ck: &'a Checkpoint,
    component: &'a Component,
    fallback_components: Vec<&'a Component>,
}

impl<'a> AssetLookup<'a> {
    fn new(ck: &'a Checkpoint, component: &'a Component) -> Self {
        let mut fallback_components = Vec::new();
        // Prefer component-scoped companion processor/tokenizer components first (e.g.
        // `prompt_upsampler_processor` for `prunaai/p-h3-image`'s Qwen3.5 `prompt_upsampler`,
        // which coexists with `text_encoder`'s Qwen3-VL `tokenizer` in the same checkpoint).
        let scoped_processor = format!("{}_processor", component.name);
        let scoped_tokenizer = format!("{}_tokenizer", component.name);
        for scoped in [scoped_processor.as_str(), scoped_tokenizer.as_str()] {
            if let Ok(sibling) = ck.component(scoped) {
                fallback_components.push(sibling);
            }
        }
        const FALLBACK_COMPONENTS: &[&str] = &["tokenizer", "processor", "tokenizer_config"];
        for &name in FALLBACK_COMPONENTS {
            if component.name != name
                && !fallback_components.iter().any(|c| c.name == name)
                && let Ok(sibling) = ck.component(name)
            {
                fallback_components.push(sibling);
            }
        }
        Self {
            ck,
            component,
            fallback_components,
        }
    }

    /// Read the first available candidate asset across `self.component` and sibling fallback
    /// components.
    ///
    /// When a manifest entry's blob is absent from the local TensorFS store
    /// (`tensorfs::store::Error::Absent`, e.g. on partial component downloads), records the absent
    /// blob detail and continues searching remaining candidates rather than failing immediately.
    /// Genuine I/O or integrity errors are always propagated.
    fn read_first_lenient(&self, candidates: &[&str]) -> Result<(Option<Vec<u8>>, Option<String>)> {
        let mut first_absent: Option<String> = None;
        let components = std::iter::once(self.component).chain(self.fallback_components.iter().copied());
        for comp in components {
            for name in candidates {
                if !comp.assets.contains_key(*name) {
                    continue;
                }
                match self.ck.asset(&comp.name, name) {
                    Ok(bytes) => return Ok((Some(bytes), None)),
                    Err(tensorfs::store::Error::Absent(digest)) => {
                        let ck_id = &self.ck.id().sha256;
                        let ck_short = &ck_id[..ck_id.len().min(12)];
                        first_absent.get_or_insert_with(|| {
                            format!(
                                "{}/{name} in checkpoint {ck_short} (TensorFS object {digest} is not downloaded locally)",
                                comp.name
                            )
                        });
                    }
                    Err(other) => return Err(other.into()),
                }
            }
        }
        Ok((None, first_absent))
    }

    fn read_first_optional(&self, candidates: &[&str]) -> Result<Option<Vec<u8>>> {
        Ok(self.read_first_lenient(candidates)?.0)
    }

    /// Fallback to a sibling tokenizer/processor component's parsed `config` object when
    /// `tfs import` promoted `tokenizer_config.json` into `component.config` instead of storing it
    /// as a raw asset.
    fn fallback_tokenizer_config(&self) -> Option<&'a serde_json::Map<String, Json>> {
        for fb in &self.fallback_components {
            if fb.config_file.as_deref() == Some("tokenizer_config.json")
                || fb.config.contains_key("added_tokens_decoder")
                || fb.config.contains_key("tokenizer_class")
                || fb.config.contains_key("chat_template")
            {
                return Some(&fb.config);
            }
        }
        None
    }
}

struct ParsedTokenizer {
    id_to_token: HashMap<usize, String>,
    added_tokens: HashMap<usize, bool>,
    merges: Vec<String>,
    detected_qwen35_pre: bool,
}

fn parse_merges_txt(raw: &[u8]) -> Result<Vec<String>> {
    let text = std::str::from_utf8(raw)
        .map_err(|e| LoadError::Metadata(format!("merges.txt is not valid UTF-8: {e}")))?;
    let mut merges = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        if idx == 0 && line.starts_with("#version") {
            continue;
        }
        if line.is_empty() {
            continue;
        }
        merges.push(line.to_owned());
    }
    Ok(merges)
}

fn validate_token_id(id: u64, context: &str) -> Result<usize> {
    let id_usize = usize::try_from(id).map_err(|_| {
        LoadError::Metadata(format!("{context}: token id {id} overflows usize"))
    })?;
    if id_usize >= MAX_SYNTH_VOCAB_SIZE {
        return Err(LoadError::Metadata(format!(
            "{context}: token id {id_usize} >= MAX_SYNTH_VOCAB_SIZE ({MAX_SYNTH_VOCAB_SIZE})"
        )));
    }
    Ok(id_usize)
}

fn parse_vocab_json(raw: &[u8]) -> Result<HashMap<usize, String>> {
    let vocab_map: HashMap<String, u64> = serde_json::from_slice(raw)
        .map_err(|e| LoadError::Metadata(format!("failed to parse vocab.json: {e}")))?;
    if vocab_map.len() > MAX_SYNTH_VOCAB_SIZE {
        return Err(LoadError::Metadata(format!(
            "vocab.json entry count {} exceeds MAX_SYNTH_VOCAB_SIZE ({MAX_SYNTH_VOCAB_SIZE})",
            vocab_map.len()
        )));
    }
    let mut id_to_token = HashMap::with_capacity(vocab_map.len());
    for (token, raw_id) in vocab_map {
        let id = validate_token_id(raw_id, "vocab.json")?;
        id_to_token.insert(id, token);
    }
    Ok(id_to_token)
}

fn parse_tokenizer_json(raw: &[u8]) -> Result<ParsedTokenizer> {
    let doc: Json = serde_json::from_slice(raw)
        .map_err(|e| LoadError::Metadata(format!("failed to parse tokenizer.json: {e}")))?;

    let mut id_to_token = HashMap::new();
    let model = doc
        .get("model")
        .and_then(Json::as_object)
        .ok_or_else(|| LoadError::Metadata("tokenizer.json missing `model` object".into()))?;

    let vocab_val = model
        .get("vocab")
        .ok_or_else(|| LoadError::Metadata("tokenizer.json missing `model.vocab`".into()))?;

    if let Some(obj) = vocab_val.as_object() {
        if obj.len() > MAX_SYNTH_VOCAB_SIZE {
            return Err(LoadError::Metadata(format!(
                "tokenizer.json model.vocab entry count {} exceeds MAX_SYNTH_VOCAB_SIZE ({MAX_SYNTH_VOCAB_SIZE})",
                obj.len()
            )));
        }
        id_to_token.reserve(obj.len());
        for (tok, id_val) in obj {
            let raw_id = id_val.as_u64().ok_or_else(|| {
                LoadError::Metadata(format!(
                    "tokenizer.json model.vocab entry `{tok}` has invalid id {id_val}"
                ))
            })?;
            let id = validate_token_id(raw_id, "tokenizer.json model.vocab")?;
            id_to_token.insert(id, tok.clone());
        }
    } else if let Some(arr) = vocab_val.as_array() {
        if arr.len() > MAX_SYNTH_VOCAB_SIZE {
            return Err(LoadError::Metadata(format!(
                "tokenizer.json model.vocab array len {} exceeds MAX_SYNTH_VOCAB_SIZE ({MAX_SYNTH_VOCAB_SIZE})",
                arr.len()
            )));
        }
        id_to_token.reserve(arr.len());
        for (id, entry) in arr.iter().enumerate() {
            let tok = entry
                .as_array()
                .and_then(|pair| pair.first())
                .and_then(Json::as_str)
                .ok_or_else(|| {
                    LoadError::Metadata(format!(
                        "tokenizer.json model.vocab array entry {id} must be [token, score]"
                    ))
                })?;
            id_to_token.insert(id, tok.to_owned());
        }
    } else {
        return Err(LoadError::Metadata(
            "tokenizer.json `model.vocab` must be an object or array".into(),
        ));
    }

    let mut merges = Vec::new();
    if let Some(merge_arr) = model.get("merges").and_then(Json::as_array) {
        merges.reserve(merge_arr.len());
        for entry in merge_arr {
            if let Some(s) = entry.as_str() {
                if !s.is_empty() {
                    merges.push(s.to_owned());
                }
            } else if let Some(pair) = entry.as_array()
                && pair.len() == 2
                && let (Some(a), Some(b)) = (pair[0].as_str(), pair[1].as_str())
            {
                merges.push(format!("{a} {b}"));
            } else {
                return Err(LoadError::Metadata(format!(
                    "unsupported merge entry in tokenizer.json: {entry}"
                )));
            }
        }
    }

    let mut added_tokens = HashMap::new();
    if let Some(added_arr) = doc.get("added_tokens").and_then(Json::as_array) {
        for entry in added_arr {
            let Some(obj) = entry.as_object() else {
                continue;
            };
            let Some(id_val) = obj.get("id") else {
                continue;
            };
            let raw_id = id_val.as_u64().ok_or_else(|| {
                LoadError::Metadata(format!(
                    "tokenizer.json added_tokens entry has invalid id {id_val}"
                ))
            })?;
            let id = validate_token_id(raw_id, "tokenizer.json added_tokens")?;
            let Some(content) = obj.get("content").and_then(Json::as_str) else {
                continue;
            };
            let special = obj.get("special").and_then(Json::as_bool).unwrap_or(false);
            id_to_token.insert(id, content.to_owned());
            added_tokens.insert(id, special);
        }
    }

    // Detect Qwen3.5's `\p{M}` pre-tokenizer regex refinement if present in `pre_tokenizer`.
    let detected_qwen35_pre = doc
        .get("pre_tokenizer")
        .is_some_and(|pt| pt.to_string().contains(r"\p{M}"));

    Ok(ParsedTokenizer {
        id_to_token,
        added_tokens,
        merges,
        detected_qwen35_pre,
    })
}

fn overlay_added_tokens_decoder(
    tok_cfg: &serde_json::Map<String, Json>,
    parsed: &mut ParsedTokenizer,
) -> Result<()> {
    let Some(decoder) = tok_cfg.get("added_tokens_decoder").and_then(Json::as_object) else {
        return Ok(());
    };
    for (id_str, entry) in decoder {
        let raw_id = id_str.parse::<u64>().map_err(|e| {
            LoadError::Metadata(format!(
                "invalid token id `{id_str}` in tokenizer_config.json added_tokens_decoder: {e}"
            ))
        })?;
        let id = validate_token_id(raw_id, "tokenizer_config.json added_tokens_decoder")?;
        let Some(obj) = entry.as_object() else {
            continue;
        };
        let Some(content) = obj.get("content").and_then(Json::as_str) else {
            continue;
        };
        let special = obj.get("special").and_then(Json::as_bool).unwrap_or(false);
        parsed.id_to_token.insert(id, content.to_owned());
        parsed.added_tokens.insert(id, special);
    }
    Ok(())
}

fn extract_token_string_field<'a>(
    obj: &'a serde_json::Map<String, Json>,
    key: &str,
) -> Option<&'a str> {
    let val = obj.get(key)?;
    if let Some(s) = val.as_str() {
        return Some(s);
    }
    val.as_object()
        .and_then(|inner| inner.get("content"))
        .and_then(Json::as_str)
}

fn extract_config_token_id(text_cfg: &TextConfigView<'_>, key: &str) -> Option<usize> {
    let val = text_cfg.get(key)?;
    if let Some(id) = val.as_u64() {
        return usize::try_from(id).ok();
    }
    val.as_array()
        .and_then(|arr| arr.first())
        .and_then(Json::as_u64)
        .and_then(|id| usize::try_from(id).ok())
}

fn collect_json_token_ids(val: &Json, vocab_size: usize, out: &mut Vec<u32>) {
    let mut push_if_valid = |raw: u64| {
        if let Ok(id_usize) = usize::try_from(raw)
            && id_usize < vocab_size
            && let Ok(id_u32) = u32::try_from(id_usize)
            && !out.contains(&id_u32)
        {
            out.push(id_u32);
        }
    };
    if let Some(id) = val.as_u64() {
        push_if_valid(id);
    } else if let Some(arr) = val.as_array() {
        for item in arr {
            if let Some(id) = item.as_u64() {
                push_if_valid(id);
            }
        }
    }
}

fn resolve_special_token_id(
    token_to_id: &HashMap<String, usize>,
    tok_cfg: Option<&serde_json::Map<String, Json>>,
    special_map: Option<&serde_json::Map<String, Json>>,
    text_cfg: &TextConfigView<'_>,
    tok_field: &str,
    cfg_id_field: &str,
    vocab_size: usize,
) -> Option<u32> {
    let by_name = tok_cfg
        .and_then(|m| extract_token_string_field(m, tok_field))
        .or_else(|| special_map.and_then(|m| extract_token_string_field(m, tok_field)))
        .and_then(|tok_str| token_to_id.get(tok_str).copied());

    let resolved = by_name.or_else(|| extract_config_token_id(text_cfg, cfg_id_field))?;
    if resolved < vocab_size {
        u32::try_from(resolved).ok()
    } else {
        None
    }
}

fn extract_chat_template(
    tok_cfg: Option<&serde_json::Map<String, Json>>,
    assets: &AssetLookup<'_>,
) -> Result<Option<String>> {
    if let Some(val) = tok_cfg.and_then(|m| m.get("chat_template")) {
        if let Some(s) = val.as_str() {
            if !s.is_empty() {
                return Ok(Some(s.to_owned()));
            }
        } else if let Some(arr) = val.as_array() {
            let preferred = arr
                .iter()
                .find(|entry| {
                    entry.get("name").and_then(Json::as_str) == Some("default")
                        && entry.get("template").and_then(Json::as_str).is_some()
                })
                .or_else(|| {
                    arr.iter()
                        .find(|entry| entry.get("template").and_then(Json::as_str).is_some())
                });
            if let Some(tpl) = preferred
                .and_then(|e| e.get("template"))
                .and_then(Json::as_str)
                && !tpl.is_empty()
            {
                return Ok(Some(tpl.to_owned()));
            }
        }
    }

    if let Some(raw) = assets.read_first_optional(&[
        "processor/chat_template.jinja",
        "chat_template.jinja",
        "tokenizer/chat_template.jinja",
    ])? {
        let s = String::from_utf8(raw).map_err(|e| {
            LoadError::Metadata(format!("chat_template.jinja is not valid UTF-8: {e}"))
        })?;
        if !s.is_empty() {
            return Ok(Some(s));
        }
    }
    Ok(None)
}

fn synthesize_tokenizer_kvs(
    ck: &Checkpoint,
    component: &Component,
    arch: HfArch,
    text_cfg: &TextConfigView<'_>,
    kv: &mut Vec<(String, GgufValue)>,
) -> Result<u32> {
    let assets = AssetLookup::new(ck, component);

    let tok_cfg_raw = assets.read_first_optional(&[
        "processor/tokenizer_config.json",
        "tokenizer_config.json",
        "tokenizer/tokenizer_config.json",
    ])?;
    let tok_cfg_json: Option<Json> = tok_cfg_raw
        .as_deref()
        .map(serde_json::from_slice)
        .transpose()
        .map_err(|e| LoadError::Metadata(format!("failed to parse tokenizer_config.json: {e}")))?;
    let tok_cfg = tok_cfg_json
        .as_ref()
        .and_then(Json::as_object)
        .or_else(|| assets.fallback_tokenizer_config());

    let special_map_raw = assets.read_first_optional(&[
        "processor/special_tokens_map.json",
        "special_tokens_map.json",
        "tokenizer/special_tokens_map.json",
    ])?;
    let special_map_json: Option<Json> = special_map_raw
        .as_deref()
        .map(serde_json::from_slice)
        .transpose()
        .map_err(|e| LoadError::Metadata(format!("failed to parse special_tokens_map.json: {e}")))?;
    let special_map = special_map_json.as_ref().and_then(Json::as_object);

    let gen_cfg_raw = assets.read_first_optional(&[
        "generation_config.json",
        "processor/generation_config.json",
        "tokenizer/generation_config.json",
    ])?;
    let gen_cfg_json: Option<Json> = gen_cfg_raw
        .as_deref()
        .map(serde_json::from_slice)
        .transpose()
        .map_err(|e| LoadError::Metadata(format!("failed to parse generation_config.json: {e}")))?;
    let gen_cfg = gen_cfg_json.as_ref().and_then(Json::as_object);

    // Prefer `vocab.json` + `merges.txt` when present (exact `minimaxai/minimax-h3` layout),
    // falling back to `tokenizer.json` when `vocab.json` is absent (e.g., Mistral3 / Gemma4 /
    // fast-tokenizer-only HF repos).
    let (vocab_raw, vocab_absent) = assets.read_first_lenient(&[
        "processor/vocab.json",
        "vocab.json",
        "tokenizer/vocab.json",
    ])?;
    let (merges_raw, merges_absent) = assets.read_first_lenient(&[
        "processor/merges.txt",
        "merges.txt",
        "tokenizer/merges.txt",
    ])?;
    let (tokenizer_json_raw, tok_json_absent) = assets.read_first_lenient(&[
        "processor/tokenizer.json",
        "tokenizer.json",
        "tokenizer/tokenizer.json",
    ])?;

    let mut parsed = if let Some(v_bytes) = vocab_raw {
        let mut id_to_token = parse_vocab_json(&v_bytes)?;
        let mut added_tokens = HashMap::new();
        let (merges, detected_qwen35_pre) = if let Some(m_bytes) = merges_raw {
            let mut q35_pre = false;
            if let Some(tj_bytes) = tokenizer_json_raw.as_deref()
                && let Ok(from_tj) = parse_tokenizer_json(tj_bytes)
            {
                q35_pre = from_tj.detected_qwen35_pre;
                for (id, special) in from_tj.added_tokens {
                    if let Some(tok) = from_tj.id_to_token.get(&id) {
                        id_to_token.insert(id, tok.clone());
                    }
                    added_tokens.insert(id, special);
                }
            }
            (parse_merges_txt(&m_bytes)?, q35_pre)
        } else if let Some(tj_bytes) = tokenizer_json_raw.as_deref() {
            let from_tj = parse_tokenizer_json(tj_bytes)?;
            for (id, special) in from_tj.added_tokens {
                if let Some(tok) = from_tj.id_to_token.get(&id) {
                    id_to_token.insert(id, tok.clone());
                }
                added_tokens.insert(id, special);
            }
            (from_tj.merges, from_tj.detected_qwen35_pre)
        } else {
            let absent_note = merges_absent
                .or(tok_json_absent)
                .map(|d| format!(" (absent blob: {d})"))
                .unwrap_or_default();
            return Err(LoadError::Metadata(format!(
                "component `{}` has vocab.json but is missing merges.txt (or tokenizer.json){absent_note}",
                component.name
            )));
        };
        ParsedTokenizer {
            id_to_token,
            added_tokens,
            merges,
            detected_qwen35_pre,
        }
    } else if let Some(tj_bytes) = tokenizer_json_raw {
        let mut p = parse_tokenizer_json(&tj_bytes)?;
        if p.merges.is_empty()
            && let Some(m_bytes) = merges_raw
        {
            p.merges = parse_merges_txt(&m_bytes)?;
        }
        p
    } else {
        let absent_note = vocab_absent
            .or(tok_json_absent)
            .map(|d| format!(" (absent blob: {d})"))
            .unwrap_or_default();
        return Err(LoadError::Metadata(format!(
            "component `{}` is missing HuggingFace tokenizer assets \
             (expected processor/vocab.json + processor/merges.txt or tokenizer.json){absent_note}",
            component.name
        )));
    };

    if let Some(cfg_obj) = tok_cfg {
        overlay_added_tokens_decoder(cfg_obj, &mut parsed)?;
    }

    let max_tok_id = parsed.id_to_token.keys().copied().max();
    let min_vocab_from_tokens = match max_tok_id {
        Some(id) => id.checked_add(1).ok_or_else(|| {
            LoadError::Metadata(format!("tokenizer token id {id} overflows vocab_size"))
        })?,
        None => 0,
    };
    if min_vocab_from_tokens > MAX_SYNTH_VOCAB_SIZE {
        return Err(LoadError::Metadata(format!(
            "tokenizer max token id {} exceeds MAX_SYNTH_VOCAB_SIZE ({MAX_SYNTH_VOCAB_SIZE})",
            min_vocab_from_tokens - 1
        )));
    }
    let embed_rows = find_embed_tokens_rows(component);
    let config_vocab = text_cfg
        .get_u64_any(&["vocab_size"])
        .map(|n| {
            usize::try_from(n)
                .map_err(|_| LoadError::Metadata(format!("vocab_size={n} overflows usize")))
        })
        .transpose()?;

    let vocab_size = config_vocab
        .or(embed_rows)
        .unwrap_or(min_vocab_from_tokens);
    if vocab_size == 0 {
        return Err(LoadError::Metadata(
            "synthesized tokenizer vocab_size must be >= 1".into(),
        ));
    }
    if vocab_size > MAX_SYNTH_VOCAB_SIZE {
        return Err(LoadError::Metadata(format!(
            "synthesized tokenizer vocab_size={vocab_size} exceeds MAX_SYNTH_VOCAB_SIZE ({MAX_SYNTH_VOCAB_SIZE})"
        )));
    }
    if min_vocab_from_tokens > vocab_size {
        return Err(LoadError::Metadata(format!(
            "tokenizer contains token id {} >= vocab_size {}",
            min_vocab_from_tokens - 1,
            vocab_size
        )));
    }
    let vocab_size_u32 = u32::try_from(vocab_size).map_err(|_| {
        LoadError::Metadata(format!("vocab_size={vocab_size} exceeds u32::MAX"))
    })?;

    // Build dense 0..vocab_size token & token_type arrays matching llama.cpp `b12466` invariants
    // (unique non-empty token strings so `id_to_token.size() == token_to_id.size()` always holds).
    let mut tokens: Vec<GgufValue> = Vec::with_capacity(vocab_size);
    let mut token_types: Vec<GgufValue> = Vec::with_capacity(vocab_size);
    let mut token_to_id: HashMap<String, usize> = HashMap::with_capacity(vocab_size);
    let mut seen: HashSet<String> = HashSet::with_capacity(vocab_size);

    const GEMMA4_VISIBLE_TOKENS: &[&str] = &[
        "<|channel>",
        "<channel|>",
        "<|tool_call>",
        "<tool_call|>",
        "<|tool_response>",
        "<tool_response|>",
        "<|\"|>",
    ];
    // Reasoning delimiters (`<think>` / `</think>`) must always be rendered by
    // `llama_token_to_piece(..., special = false)` so downstream thought-stripping parsers
    // (`split_thinking`, `parse_h3_image_pe_answer`) always observe `</think>`, even if a
    // checkpoint's tokenizer metadata flags them as `special: true`.
    const VISIBLE_REASONING_TOKENS: &[&str] = &["<think>", "</think>"];

    for i in 0..vocab_size {
        if let Some(raw_tok) = parsed.id_to_token.get(&i) {
            let tok_type = if (arch == HfArch::Gemma4
                && GEMMA4_VISIBLE_TOKENS.contains(&raw_tok.as_str()))
                || VISIBLE_REASONING_TOKENS.contains(&raw_tok.as_str())
            {
                LLAMA_TOKEN_TYPE_USER_DEFINED
            } else if arch == HfArch::Gemma4 && is_byte_fallback_token(raw_tok) {
                LLAMA_TOKEN_TYPE_BYTE
            } else if let Some(&is_special) = parsed.added_tokens.get(&i) {
                if is_special {
                    LLAMA_TOKEN_TYPE_CONTROL
                } else {
                    LLAMA_TOKEN_TYPE_USER_DEFINED
                }
            } else {
                LLAMA_TOKEN_TYPE_NORMAL
            };

            let mut candidate = if raw_tok.is_empty() {
                format!("[EMPTY_{i}]")
            } else {
                raw_tok.clone()
            };
            if !seen.insert(candidate.clone()) {
                candidate = format!("[DUP_{i}]");
                while !seen.insert(candidate.clone()) {
                    candidate.push('_');
                }
            }
            token_to_id.entry(candidate.clone()).or_insert(i);
            tokens.push(GgufValue::String(candidate));
            token_types.push(GgufValue::Int32(tok_type));
        } else {
            let mut pad = format!("[PAD{i}]");
            while !seen.insert(pad.clone()) {
                pad.push('_');
            }
            token_to_id.entry(pad.clone()).or_insert(i);
            tokens.push(GgufValue::String(pad));
            token_types.push(GgufValue::Int32(LLAMA_TOKEN_TYPE_UNUSED));
        }
    }

    let tok_model = arch.default_tokenizer_model();
    let tok_pre = match arch {
        HfArch::Qwen35 | HfArch::Qwen35Moe if parsed.detected_qwen35_pre => "qwen35",
        _ => arch.default_tokenizer_pre(),
    };

    push_kv(
        kv,
        "tokenizer.ggml.model",
        GgufValue::String(tok_model.to_owned()),
    );
    push_kv(
        kv,
        "tokenizer.ggml.pre",
        GgufValue::String(tok_pre.to_owned()),
    );
    push_kv(
        kv,
        "tokenizer.ggml.tokens",
        GgufValue::Array {
            elem_type: GgufScalarType::String,
            values: tokens,
        },
    );
    push_kv(
        kv,
        "tokenizer.ggml.token_type",
        GgufValue::Array {
            elem_type: GgufScalarType::Int32,
            values: token_types,
        },
    );
    push_kv(
        kv,
        "tokenizer.ggml.merges",
        GgufValue::Array {
            elem_type: GgufScalarType::String,
            values: parsed.merges.into_iter().map(GgufValue::String).collect(),
        },
    );

    if let Some(bos_id) = resolve_special_token_id(
        &token_to_id,
        tok_cfg,
        special_map,
        text_cfg,
        "bos_token",
        "bos_token_id",
        vocab_size,
    ) {
        push_kv(kv, "tokenizer.ggml.bos_token_id", GgufValue::Uint32(bos_id));
    }
    // Collect all EOS/EOT IDs from tokenizer_config/special_tokens_map, config.json,
    // generation_config.json, and known architecture turn-end tokens (LE-11) so llama.cpp's
    // `llama_vocab_is_eog` stops reliably on every turn-end token without dead string stops.
    let mut eos_ids: Vec<u32> = Vec::new();
    if let Some(eos_id) = resolve_special_token_id(
        &token_to_id,
        tok_cfg,
        special_map,
        text_cfg,
        "eos_token",
        "eos_token_id",
        vocab_size,
    ) {
        eos_ids.push(eos_id);
    }
    if let Some(val) = text_cfg.get("eos_token_id") {
        collect_json_token_ids(val, vocab_size, &mut eos_ids);
    }
    if let Some(val) = gen_cfg.and_then(|m| m.get("eos_token_id")) {
        collect_json_token_ids(val, vocab_size, &mut eos_ids);
    }
    let arch_eot_tokens: &[&str] = match arch {
        HfArch::Gemma4 => &["<turn|>", "<end_of_turn>"],
        HfArch::Mistral3 => &["</s>"],
        _ => &["<|im_end|>", "<|endoftext|>"],
    };
    for &tok in arch_eot_tokens {
        if let Some(&id_usize) = token_to_id.get(tok)
            && id_usize < vocab_size
            && let Ok(id_u32) = u32::try_from(id_usize)
            && !eos_ids.contains(&id_u32)
        {
            eos_ids.push(id_u32);
        }
    }
    if let Some(&eos_id) = eos_ids.first() {
        push_kv(kv, "tokenizer.ggml.eos_token_id", GgufValue::Uint32(eos_id));
    }
    if let Some(&eot_id) = eos_ids.get(1) {
        push_kv(kv, "tokenizer.ggml.eot_token_id", GgufValue::Uint32(eot_id));
    }
    if let Some(&eom_id) = eos_ids.get(2) {
        push_kv(kv, "tokenizer.ggml.eom_token_id", GgufValue::Uint32(eom_id));
    }
    if let Some(pad_id) = resolve_special_token_id(
        &token_to_id,
        tok_cfg,
        special_map,
        text_cfg,
        "pad_token",
        "pad_token_id",
        vocab_size,
    ) {
        push_kv(
            kv,
            "tokenizer.ggml.padding_token_id",
            GgufValue::Uint32(pad_id),
        );
    }
    if let Some(unk_id) = resolve_special_token_id(
        &token_to_id,
        tok_cfg,
        special_map,
        text_cfg,
        "unk_token",
        "unk_token_id",
        vocab_size,
    ) {
        push_kv(
            kv,
            "tokenizer.ggml.unknown_token_id",
            GgufValue::Uint32(unk_id),
        );
    }

    let add_bos = tok_cfg
        .and_then(|m| m.get("add_bos_token"))
        .and_then(Json::as_bool)
        .unwrap_or_else(|| arch.default_add_bos_token());
    push_kv(kv, "tokenizer.ggml.add_bos_token", GgufValue::Bool(add_bos));

    if arch == HfArch::Gemma4 {
        push_kv(kv, "tokenizer.ggml.add_space_prefix", GgufValue::Bool(false));
    }

    if let Some(add_eos) = tok_cfg
        .and_then(|m| m.get("add_eos_token"))
        .and_then(Json::as_bool)
    {
        push_kv(kv, "tokenizer.ggml.add_eos_token", GgufValue::Bool(add_eos));
    }

    if let Some(template) = extract_chat_template(tok_cfg, &assets)? {
        push_kv(kv, "tokenizer.chat_template", GgufValue::String(template));
    }

    Ok(vocab_size_u32)
}

// --------------------------------------------------------------------------- Main entry point

/// Synthesize a complete `llama.cpp` `b12466`-compatible GGUF metadata table (architecture +
/// tokenizer KVs) directly from a HuggingFace-imported TensorFS `component`.
pub fn synthesize_hf_gguf_metadata(
    ck: &Checkpoint,
    component: &Component,
) -> Result<SynthesizedHfMetadata> {
    let hf_arch = detect_hf_arch(component).ok_or_else(|| {
        let model_type = component
            .config
            .get("model_type")
            .and_then(Json::as_str)
            .unwrap_or("<none>");
        let architectures = component
            .config
            .get("architectures")
            .map(ToString::to_string)
            .unwrap_or_else(|| "<none>".into());
        LoadError::Metadata(format!(
            "unsupported HuggingFace architecture for component `{}` \
             (model_type={model_type}, architectures={architectures}, class={})",
            component.name, component.class.name
        ))
    })?;

    let arch = hf_arch.gguf_arch();
    let text_cfg = TextConfigView::new(component);
    let block_count = resolve_block_count(component, &text_cfg)?;
    let block_count_u32 = u32::try_from(block_count).map_err(|_| {
        LoadError::Metadata(format!("block_count={block_count} exceeds u32::MAX"))
    })?;

    let embedding_length = text_cfg.req_u32_any(&["hidden_size", "n_embd", "dim"], "hidden_size")?;
    if embedding_length == 0 {
        return Err(LoadError::Metadata("hidden_size must be >= 1".into()));
    }
    let context_length = match text_cfg.get_u32_any(&[
        "max_position_embeddings",
        "n_ctx",
        "n_positions",
        "max_length",
        "max_sequence_length",
        "model_max_length",
    ])? {
        Some(v) => v,
        None if hf_arch == HfArch::Gemma4 => 131_072,
        None => {
            return Err(LoadError::Metadata(
                "missing required HuggingFace config field `max_position_embeddings`".into(),
            ));
        }
    };
    if context_length == 0 {
        return Err(LoadError::Metadata(
            "max_position_embeddings must be >= 1".into(),
        ));
    }
    let head_count = text_cfg.req_u32_any(
        &["num_attention_heads", "n_head", "n_heads"],
        "num_attention_heads",
    )?;
    if head_count == 0 {
        return Err(LoadError::Metadata(
            "num_attention_heads must be >= 1".into(),
        ));
    }
    let head_count_kv = text_cfg
        .get_u32_any(&["num_key_value_heads", "n_kv_heads"])?
        .unwrap_or(head_count);
    let feed_forward_length = match text_cfg.get_u32_any(&[
        "intermediate_size",
        "dense_intermediate_size",
        "n_inner",
        "hidden_dim",
    ])? {
        Some(0) => {
            return Err(LoadError::Metadata("intermediate_size must be >= 1".into()));
        }
        Some(v) => Some(v),
        None if hf_arch == HfArch::Qwen35Moe => None,
        None => {
            return Err(LoadError::Metadata(
                "missing required HuggingFace config field `intermediate_size` (tried [\"intermediate_size\", \"dense_intermediate_size\", \"n_inner\", \"hidden_dim\"])".into(),
            ));
        }
    };
    let rms_norm_eps = text_cfg
        .get_f32_any(&["rms_norm_eps", "layer_norm_eps"])
        .unwrap_or(1e-6);

    let default_head_dim = embedding_length / head_count;
    let head_dim = text_cfg
        .get_u32_any(&["head_dim"])?
        .unwrap_or(default_head_dim);
    if head_dim == 0 {
        return Err(LoadError::Metadata("resolved head_dim must be >= 1".into()));
    }

    let file_type = infer_file_type(component);

    let mut kv = Vec::with_capacity(48);
    let mut rope_freqs_f32: Option<Vec<f32>> = None;
    push_kv(&mut kv, "general.architecture", GgufValue::String(arch.to_owned()));
    push_kv(&mut kv, "general.name", GgufValue::String(component.name.clone()));
    push_kv(&mut kv, "general.file_type", GgufValue::Uint32(file_type));

    push_kv(
        &mut kv,
        format!("{arch}.context_length"),
        GgufValue::Uint32(context_length),
    );
    push_kv(
        &mut kv,
        format!("{arch}.embedding_length"),
        GgufValue::Uint32(embedding_length),
    );
    push_kv(
        &mut kv,
        format!("{arch}.block_count"),
        GgufValue::Uint32(block_count_u32),
    );
    push_kv(
        &mut kv,
        format!("{arch}.attention.head_count"),
        GgufValue::Uint32(head_count),
    );
    push_kv(
        &mut kv,
        format!("{arch}.attention.layer_norm_rms_epsilon"),
        GgufValue::Float32(rms_norm_eps),
    );

    if text_cfg.get_bool("is_causal") == Some(false)
        || text_cfg.get_bool("use_bidirectional_attention") == Some(true)
    {
        push_kv(
            &mut kv,
            format!("{arch}.attention.causal"),
            GgufValue::Bool(false),
        );
    }

    match hf_arch {
        HfArch::Qwen25Vl => {
            let feed_forward_length = feed_forward_length.expect("validated for non-MoE arch");
            push_kv(
                &mut kv,
                format!("{arch}.feed_forward_length"),
                GgufValue::Uint32(feed_forward_length),
            );
            push_kv(
                &mut kv,
                format!("{arch}.attention.head_count_kv"),
                GgufValue::Uint32(head_count_kv),
            );
            push_kv(
                &mut kv,
                format!("{arch}.attention.key_length"),
                GgufValue::Uint32(head_dim),
            );
            push_kv(
                &mut kv,
                format!("{arch}.attention.value_length"),
                GgufValue::Uint32(head_dim),
            );
            let rope_theta = extract_rope_theta(&text_cfg, 1_000_000.0);
            push_kv(
                &mut kv,
                format!("{arch}.rope.freq_base"),
                GgufValue::Float32(rope_theta),
            );
            push_kv(
                &mut kv,
                format!("{arch}.rope.dimension_count"),
                GgufValue::Uint32(head_dim),
            );
            let sections =
                parse_mrope_sections(&text_cfg)?.unwrap_or(QWEN25VL_DEFAULT_MROPE_SECTIONS);
            push_kv(
                &mut kv,
                format!("{arch}.rope.dimension_sections"),
                GgufValue::Array {
                    elem_type: GgufScalarType::Int32,
                    values: sections.into_iter().map(GgufValue::Int32).collect(),
                },
            );
            if text_cfg.get_bool("use_sliding_window") == Some(true)
                && let Some(sw) = text_cfg.get_u32_any(&["sliding_window"])?
            {
                push_kv(
                    &mut kv,
                    format!("{arch}.attention.sliding_window"),
                    GgufValue::Uint32(sw),
                );
            }
            push_rope_scaling_kvs(&mut kv, arch, &text_cfg)?;
        }
        HfArch::Qwen3Vl => {
            let feed_forward_length = feed_forward_length.expect("validated for non-MoE arch");
            push_kv(
                &mut kv,
                format!("{arch}.feed_forward_length"),
                GgufValue::Uint32(feed_forward_length),
            );
            push_kv(
                &mut kv,
                format!("{arch}.attention.head_count_kv"),
                GgufValue::Uint32(head_count_kv),
            );
            push_kv(
                &mut kv,
                format!("{arch}.attention.key_length"),
                GgufValue::Uint32(head_dim),
            );
            push_kv(
                &mut kv,
                format!("{arch}.attention.value_length"),
                GgufValue::Uint32(head_dim),
            );
            let rope_theta = extract_rope_theta(&text_cfg, 5_000_000.0);
            push_kv(
                &mut kv,
                format!("{arch}.rope.freq_base"),
                GgufValue::Float32(rope_theta),
            );
            push_kv(
                &mut kv,
                format!("{arch}.rope.dimension_count"),
                GgufValue::Uint32(head_dim),
            );
            let sections = parse_mrope_sections(&text_cfg)?.unwrap_or(QWEN3VL_DEFAULT_MROPE_SECTIONS);
            push_kv(
                &mut kv,
                format!("{arch}.rope.dimension_sections"),
                GgufValue::Array {
                    elem_type: GgufScalarType::Int32,
                    values: sections.into_iter().map(GgufValue::Int32).collect(),
                },
            );
            push_rope_scaling_kvs(&mut kv, arch, &text_cfg)?;

            if let Some(ds_len) = component
                .config
                .get("vision_config")
                .and_then(|v| v.get("deepstack_visual_indexes"))
                .and_then(Json::as_array)
                .map(Vec::len)
            {
                let ds_u32 = u32::try_from(ds_len).map_err(|_| {
                    LoadError::Metadata(format!("deepstack_visual_indexes len {ds_len} exceeds u32"))
                })?;
                push_kv(
                    &mut kv,
                    format!("{arch}.n_deepstack_layers"),
                    GgufValue::Uint32(ds_u32),
                );
            }
        }
        HfArch::Qwen3 => {
            let feed_forward_length = feed_forward_length.expect("validated for non-MoE arch");
            push_kv(
                &mut kv,
                format!("{arch}.feed_forward_length"),
                GgufValue::Uint32(feed_forward_length),
            );
            push_kv(
                &mut kv,
                format!("{arch}.attention.head_count_kv"),
                GgufValue::Uint32(head_count_kv),
            );
            push_kv(
                &mut kv,
                format!("{arch}.attention.key_length"),
                GgufValue::Uint32(head_dim),
            );
            push_kv(
                &mut kv,
                format!("{arch}.attention.value_length"),
                GgufValue::Uint32(head_dim),
            );
            let rope_theta = extract_rope_theta(&text_cfg, 10_000.0);
            push_kv(
                &mut kv,
                format!("{arch}.rope.freq_base"),
                GgufValue::Float32(rope_theta),
            );
            push_kv(
                &mut kv,
                format!("{arch}.rope.dimension_count"),
                GgufValue::Uint32(head_dim),
            );
            push_rope_scaling_kvs(&mut kv, arch, &text_cfg)?;
        }
        HfArch::Qwen35 | HfArch::Qwen35Moe => {
            if let Some(ff) = feed_forward_length {
                push_kv(
                    &mut kv,
                    format!("{arch}.feed_forward_length"),
                    GgufValue::Uint32(ff),
                );
            }
            push_kv(
                &mut kv,
                format!("{arch}.attention.head_count_kv"),
                GgufValue::Uint32(head_count_kv),
            );
            push_kv(
                &mut kv,
                format!("{arch}.attention.key_length"),
                GgufValue::Uint32(head_dim),
            );
            push_kv(
                &mut kv,
                format!("{arch}.attention.value_length"),
                GgufValue::Uint32(head_dim),
            );
            let rope_theta = extract_rope_theta(&text_cfg, 10_000.0);
            push_kv(
                &mut kv,
                format!("{arch}.rope.freq_base"),
                GgufValue::Float32(rope_theta),
            );
            let partial_rotary = text_cfg
                .full_attn_rope_params()
                .and_then(|rp| rp.get("partial_rotary_factor"))
                .and_then(Json::as_f64)
                .or_else(|| text_cfg.get("partial_rotary_factor").and_then(Json::as_f64))
                .unwrap_or(0.25);
            let rope_dim = ((head_dim as f64) * partial_rotary).round().max(1.0) as u32;
            push_kv(
                &mut kv,
                format!("{arch}.rope.dimension_count"),
                GgufValue::Uint32(rope_dim),
            );
            let sections = parse_mrope_sections(&text_cfg)?.unwrap_or(QWEN35_DEFAULT_MROPE_SECTIONS);
            push_kv(
                &mut kv,
                format!("{arch}.rope.dimension_sections"),
                GgufValue::Array {
                    elem_type: GgufScalarType::Int32,
                    values: sections.into_iter().map(GgufValue::Int32).collect(),
                },
            );
            push_rope_scaling_kvs(&mut kv, arch, &text_cfg)?;

            // Gated DeltaNet SSM hyperparameters required by `llama_model_qwen35{,moe}::load_arch_hparams`.
            let conv_kernel =
                text_cfg.req_u32_any(&["linear_conv_kernel_dim"], "linear_conv_kernel_dim")?;
            let key_head_dim =
                text_cfg.req_u32_any(&["linear_key_head_dim"], "linear_key_head_dim")?;
            let num_key_heads =
                text_cfg.req_u32_any(&["linear_num_key_heads"], "linear_num_key_heads")?;
            let num_value_heads =
                text_cfg.req_u32_any(&["linear_num_value_heads"], "linear_num_value_heads")?;
            let value_head_dim =
                text_cfg.req_u32_any(&["linear_value_head_dim"], "linear_value_head_dim")?;
            let inner_size = value_head_dim.checked_mul(num_value_heads).ok_or_else(|| {
                LoadError::Metadata(format!("{arch} ssm.inner_size overflows u32"))
            })?;

            push_kv(
                &mut kv,
                format!("{arch}.ssm.conv_kernel"),
                GgufValue::Uint32(conv_kernel),
            );
            push_kv(
                &mut kv,
                format!("{arch}.ssm.state_size"),
                GgufValue::Uint32(key_head_dim),
            );
            push_kv(
                &mut kv,
                format!("{arch}.ssm.group_count"),
                GgufValue::Uint32(num_key_heads),
            );
            push_kv(
                &mut kv,
                format!("{arch}.ssm.time_step_rank"),
                GgufValue::Uint32(num_value_heads),
            );
            push_kv(
                &mut kv,
                format!("{arch}.ssm.inner_size"),
                GgufValue::Uint32(inner_size),
            );

            let full_interval = text_cfg
                .get_u32_any(&["full_attention_interval"])?
                .unwrap_or(4);
            push_kv(
                &mut kv,
                format!("{arch}.full_attention_interval"),
                GgufValue::Uint32(full_interval),
            );
            if let Some(layer_types) = text_cfg.get("layer_types").and_then(Json::as_array) {
                let mut recurrent = Vec::with_capacity(block_count);
                for i in 0..block_count {
                    let is_recr = layer_types
                        .get(i)
                        .and_then(Json::as_str)
                        .is_some_and(|t| t == "linear_attention");
                    recurrent.push(GgufValue::Bool(is_recr));
                }
                push_kv(
                    &mut kv,
                    format!("{arch}.attention.recurrent_layers"),
                    GgufValue::Array {
                        elem_type: GgufScalarType::Bool,
                        values: recurrent,
                    },
                );
            }

            if hf_arch == HfArch::Qwen35Moe {
                let expert_count = text_cfg
                    .req_u32_any(&["num_experts", "num_local_experts"], "num_experts")?;
                if expert_count == 0 {
                    return Err(LoadError::Metadata("num_experts must be >= 1".into()));
                }
                let expert_used_count =
                    text_cfg.req_u32_any(&["num_experts_per_tok"], "num_experts_per_tok")?;
                if expert_used_count == 0 || expert_used_count > expert_count {
                    return Err(LoadError::Metadata(format!(
                        "num_experts_per_tok={expert_used_count} must be in 1..={expert_count}"
                    )));
                }
                let expert_ff =
                    text_cfg.req_u32_any(&["moe_intermediate_size"], "moe_intermediate_size")?;
                if expert_ff == 0 {
                    return Err(LoadError::Metadata(
                        "moe_intermediate_size must be >= 1".into(),
                    ));
                }
                push_kv(
                    &mut kv,
                    format!("{arch}.expert_count"),
                    GgufValue::Uint32(expert_count),
                );
                push_kv(
                    &mut kv,
                    format!("{arch}.expert_used_count"),
                    GgufValue::Uint32(expert_used_count),
                );
                push_kv(
                    &mut kv,
                    format!("{arch}.expert_feed_forward_length"),
                    GgufValue::Uint32(expert_ff),
                );
                if let Some(shared_ff) =
                    text_cfg.get_u32_any(&["shared_expert_intermediate_size"])?
                    && shared_ff > 0
                {
                    push_kv(
                        &mut kv,
                        format!("{arch}.expert_shared_feed_forward_length"),
                        GgufValue::Uint32(shared_ff),
                    );
                }
            }
        }
        HfArch::Mistral3 => {
            let feed_forward_length = feed_forward_length.expect("validated for non-MoE arch");
            push_kv(
                &mut kv,
                format!("{arch}.feed_forward_length"),
                GgufValue::Uint32(feed_forward_length),
            );
            push_kv(
                &mut kv,
                format!("{arch}.attention.head_count_kv"),
                GgufValue::Uint32(head_count_kv),
            );
            push_kv(
                &mut kv,
                format!("{arch}.attention.key_length"),
                GgufValue::Uint32(head_dim),
            );
            push_kv(
                &mut kv,
                format!("{arch}.attention.value_length"),
                GgufValue::Uint32(head_dim),
            );
            let rope_theta = extract_rope_theta(&text_cfg, 1_000_000.0);
            push_kv(
                &mut kv,
                format!("{arch}.rope.freq_base"),
                GgufValue::Float32(rope_theta),
            );
            push_kv(
                &mut kv,
                format!("{arch}.rope.dimension_count"),
                GgufValue::Uint32(head_dim),
            );
            push_rope_scaling_kvs(&mut kv, arch, &text_cfg)?;
            if let Some(beta) = text_cfg
                .full_attn_rope_params()
                .and_then(|rp| rp.get("llama_4_scaling_beta"))
                .and_then(Json::as_f64)
            {
                push_kv(
                    &mut kv,
                    format!("{arch}.attention.temperature_scale"),
                    GgufValue::Float32(beta as f32),
                );
            }
            if let Some(sw) = text_cfg.get_u32_any(&["sliding_window"])? {
                push_kv(
                    &mut kv,
                    format!("{arch}.attention.sliding_window"),
                    GgufValue::Uint32(sw),
                );
            }
        }
        HfArch::Gemma4 => {
            let feed_forward_length = feed_forward_length.expect("validated for non-MoE arch");
            let layer_types = text_cfg
                .get("layer_types")
                .and_then(Json::as_array)
                .ok_or_else(|| {
                    LoadError::Metadata(
                        "gemma4 requires `layer_types` array for attention.sliding_window_pattern"
                            .into(),
                    )
                })?;
            let swa_layers: Vec<bool> = (0..block_count)
                .map(|i| {
                    layer_types
                        .get(i)
                        .and_then(Json::as_str)
                        .is_some_and(|t| t == "sliding_attention")
                })
                .collect();

            let sliding_window =
                text_cfg.req_u32_any(&["sliding_window"], "sliding_window")?;
            let shared_kv_layers = text_cfg
                .get_u32_any(&["num_kv_shared_layers"])?
                .unwrap_or(0)
                .min(block_count_u32.saturating_sub(2));
            let embd_per_layer = text_cfg
                .get_u32_any(&["hidden_size_per_layer_input"])?
                .unwrap_or(0);

            let head_dim_full = text_cfg
                .get_u32_any(&["global_head_dim"])?
                .or_else(|| {
                    let per_layer = text_cfg.get("per_layer_config").and_then(Json::as_object)?;
                    for (i, is_swa) in swa_layers.iter().enumerate() {
                        if !*is_swa
                            && let Some(hd) = per_layer
                                .get(&i.to_string())
                                .and_then(|v| v.get("head_dim"))
                                .and_then(Json::as_u64)
                                .and_then(|v| u32::try_from(v).ok())
                        {
                            return Some(hd);
                        }
                    }
                    None
                })
                .unwrap_or(head_dim);
            let head_dim_swa = head_dim;

            // `llama.cpp` `b12466` `llama_model_gemma4::load_arch_tensors` requires
            // `rope_freqs.weight` (`F32`, `[head_dim_full / 2]`) whenever any layer uses
            // full_attention (synthesized by `conversion/gemma.py::generate_extra_tensors` as
            // `[1.0; n_rot_full] + [1e30; head_dim_full / 2 - n_rot_full]`).
            if swa_layers.iter().any(|&is_swa| !is_swa) && head_dim_full >= 2 {
                let half_dim = (head_dim_full / 2) as usize;
                let rp_full = text_cfg.full_attn_rope_params();
                let rope_type = rp_full
                    .and_then(|rp| rp.get("rope_type").or_else(|| rp.get("type")))
                    .and_then(Json::as_str);
                let partial_rotary_full = rp_full
                    .and_then(|rp| rp.get("partial_rotary_factor"))
                    .and_then(Json::as_f64)
                    .unwrap_or_else(|| if rope_type == Some("proportional") { 0.25 } else { 1.0 });
                let n_rot_full = (((head_dim_full as f64) * partial_rotary_full / 2.0)
                    .floor()
                    .max(0.0) as usize)
                    .min(half_dim);
                let mut freqs = vec![1.0f32; n_rot_full];
                freqs.resize(half_dim, 1e30f32);
                rope_freqs_f32 = Some(freqs);
            }

            let use_double_wide_mlp = text_cfg.get_bool("use_double_wide_mlp").unwrap_or(false);
            if use_double_wide_mlp && shared_kv_layers > 0 {
                let first_shared = block_count.saturating_sub(shared_kv_layers as usize);
                let ff_arr = (0..block_count)
                    .map(|il| {
                        GgufValue::Uint32(if il < first_shared {
                            feed_forward_length
                        } else {
                            feed_forward_length.saturating_mul(2)
                        })
                    })
                    .collect();
                push_kv(
                    &mut kv,
                    format!("{arch}.feed_forward_length"),
                    GgufValue::Array {
                        elem_type: GgufScalarType::Uint32,
                        values: ff_arr,
                    },
                );
            } else {
                push_kv(
                    &mut kv,
                    format!("{arch}.feed_forward_length"),
                    GgufValue::Uint32(feed_forward_length),
                );
            }

            if let Some(num_kv_full) = text_cfg.get_u32_any(&["num_global_key_value_heads"])? {
                let kv_arr = swa_layers
                    .iter()
                    .map(|&is_swa| GgufValue::Uint32(if is_swa { head_count_kv } else { num_kv_full }))
                    .collect();
                push_kv(
                    &mut kv,
                    format!("{arch}.attention.head_count_kv"),
                    GgufValue::Array {
                        elem_type: GgufScalarType::Uint32,
                        values: kv_arr,
                    },
                );
            } else {
                push_kv(
                    &mut kv,
                    format!("{arch}.attention.head_count_kv"),
                    GgufValue::Uint32(head_count_kv),
                );
            }

            push_kv(
                &mut kv,
                format!("{arch}.attention.key_length"),
                GgufValue::Uint32(head_dim_full),
            );
            push_kv(
                &mut kv,
                format!("{arch}.attention.value_length"),
                GgufValue::Uint32(head_dim_full),
            );
            push_kv(
                &mut kv,
                format!("{arch}.attention.key_length_swa"),
                GgufValue::Uint32(head_dim_swa),
            );
            push_kv(
                &mut kv,
                format!("{arch}.attention.value_length_swa"),
                GgufValue::Uint32(head_dim_swa),
            );
            push_kv(
                &mut kv,
                format!("{arch}.attention.sliding_window"),
                GgufValue::Uint32(sliding_window),
            );
            push_kv(
                &mut kv,
                format!("{arch}.attention.sliding_window_pattern"),
                GgufValue::Array {
                    elem_type: GgufScalarType::Bool,
                    values: swa_layers.into_iter().map(GgufValue::Bool).collect(),
                },
            );
            push_kv(
                &mut kv,
                format!("{arch}.attention.shared_kv_layers"),
                GgufValue::Uint32(shared_kv_layers),
            );
            push_kv(
                &mut kv,
                format!("{arch}.embedding_length_per_layer_input"),
                GgufValue::Uint32(embd_per_layer),
            );

            let rope_theta = extract_rope_theta(&text_cfg, 1_000_000.0);
            push_kv(
                &mut kv,
                format!("{arch}.rope.freq_base"),
                GgufValue::Float32(rope_theta),
            );
            if let Some(swa_theta) = text_cfg
                .swa_rope_params()
                .and_then(|rp| rp.get("rope_theta"))
                .and_then(Json::as_f64)
            {
                push_kv(
                    &mut kv,
                    format!("{arch}.rope.freq_base_swa"),
                    GgufValue::Float32(swa_theta as f32),
                );
            }
            let partial_rotary_swa = text_cfg
                .swa_rope_params()
                .and_then(|rp| rp.get("partial_rotary_factor"))
                .and_then(Json::as_f64)
                .unwrap_or(1.0);
            let rope_dim_swa = ((head_dim_swa as f64) * partial_rotary_swa).round().max(1.0) as u32;
            push_kv(
                &mut kv,
                format!("{arch}.rope.dimension_count"),
                GgufValue::Uint32(head_dim_full),
            );
            push_kv(
                &mut kv,
                format!("{arch}.rope.dimension_count_swa"),
                GgufValue::Uint32(rope_dim_swa),
            );
            if let Some(softcap) = text_cfg.get_f32_any(&["final_logit_softcapping"])
                && softcap > 0.0
            {
                push_kv(
                    &mut kv,
                    format!("{arch}.final_logit_softcapping"),
                    GgufValue::Float32(softcap),
                );
            }
            if let Some(exp_ff) =
                text_cfg.get_u32_any(&["expert_intermediate_size", "moe_intermediate_size"])?
            {
                push_kv(
                    &mut kv,
                    format!("{arch}.expert_feed_forward_length"),
                    GgufValue::Uint32(exp_ff),
                );
            }
        }
    }

    let vocab_size = synthesize_tokenizer_kvs(ck, component, hf_arch, &text_cfg, &mut kv)?;
    push_kv(
        &mut kv,
        format!("{arch}.vocab_size"),
        GgufValue::Uint32(vocab_size),
    );

    Ok(SynthesizedHfMetadata {
        arch: hf_arch,
        block_count,
        embedding_length: u64::from(embedding_length),
        kv,
        rope_freqs_f32,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::collections::BTreeMap;
    use tensorfs_tools::format::decode::PartBytes;
    use tensorfs_tools::format::encode::{quantize_measured, Input, FP8_ROWWISE_STRATEGY};
    use tensorfs::format::{
        Body, ClassRef, Component, Config, Dtype, Encoding, Header, Location, Part, Tensor,
    };
    use tensorfs::store::Store;

    use crate::loader::{GgufMetadataPlan, LoadPlanOptions, TensorReadMode};

    fn append_aligned(chunk: &mut Vec<u8>, bytes: &[u8]) -> Location {
        let aligned = chunk.len().next_multiple_of(4096);
        chunk.resize(aligned, 0);
        let offset = chunk.len() as u64;
        chunk.extend_from_slice(bytes);
        Location {
            chunk: 0,
            offset,
            length: bytes.len() as u64,
        }
    }

    fn push_plain_bf16(
        chunk: &mut Vec<u8>,
        tensors: &mut Vec<Tensor>,
        key: &str,
        shape: Vec<u64>,
        val: f32,
    ) {
        let numel = shape.iter().product::<u64>() as usize;
        let bits = (val.to_bits() >> 16) as u16;
        let mut raw = Vec::with_capacity(numel * 2);
        for _ in 0..numel {
            raw.extend_from_slice(&bits.to_le_bytes());
        }
        let loc = append_aligned(chunk, &raw);
        tensors.push(Tensor {
            key: key.to_owned(),
            dtype: Dtype::BF16,
            shape,
            body: Body::Data(loc),
        });
    }

    fn push_plain_f32(
        chunk: &mut Vec<u8>,
        tensors: &mut Vec<Tensor>,
        key: &str,
        shape: Vec<u64>,
        val: f32,
    ) {
        let numel = shape.iter().product::<u64>() as usize;
        let mut raw = Vec::with_capacity(numel * 4);
        for _ in 0..numel {
            raw.extend_from_slice(&val.to_le_bytes());
        }
        let loc = append_aligned(chunk, &raw);
        tensors.push(Tensor {
            key: key.to_owned(),
            dtype: Dtype::F32,
            shape,
            body: Body::Data(loc),
        });
    }

    fn push_fp8_rowwise_bf16(
        chunk: &mut Vec<u8>,
        tensors: &mut Vec<Tensor>,
        key: &str,
        shape: Vec<u64>,
    ) {
        let numel = shape.iter().product::<u64>() as usize;
        let mut raw = Vec::with_capacity(numel * 4);
        for i in 0..numel {
            let v = (((i % 7) as f32) - 3.0) * 0.1;
            raw.extend_from_slice(&v.to_le_bytes());
        }
        let encoding = Encoding::fp8_rowwise();
        let arrays = BTreeMap::from([(
            "values",
            PartBytes {
                dtype: &Dtype::F32,
                shape: &shape,
                bytes: &raw,
            },
        )]);
        let encoded = quantize_measured(
            &Input {
                dtype: &Dtype::BF16,
                shape: &shape,
                encoding: &encoding,
                arrays: &arrays,
            },
            FP8_ROWWISE_STRATEGY,
        )
        .expect("fp8.rowwise encode");

        let parts = encoded
            .parts
            .into_iter()
            .map(|p| {
                let loc = append_aligned(chunk, &p.bytes);
                Part {
                    role: p.role,
                    dtype: p.dtype,
                    shape: p.shape,
                    chunk: loc.chunk,
                    offset: loc.offset,
                    length: loc.length,
                }
            })
            .collect();

        tensors.push(Tensor {
            key: key.to_owned(),
            dtype: Dtype::BF16,
            shape,
            body: Body::Encoded { encoding, parts },
        });
    }

    fn kv_get<'a>(plan: &'a GgufMetadataPlan, key: &str) -> &'a GgufValue {
        plan.kv
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v)
            .unwrap_or_else(|| panic!("missing expected GGUF KV `{key}`"))
    }

    #[test]
    fn synthesizes_minimax_h3_qwen3vl_pruned_prenorm_plan_and_preserves_mmproj() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = Store::shared(dir.path()).expect("open store");
        let mut chunk = Vec::new();
        let mut tensors = Vec::new();

        // Text backbone: 2 retained layers (0..2 of 64), fp8.rowwise 2D weights, BF16 norms/embd,
        // NO `model.language_model.norm.weight` (`cozy_h3.output == "pre_norm"`),
        // NO `lm_head.weight` (`cozy_h3.language_model_head == false`).
        push_plain_bf16(
            &mut chunk,
            &mut tensors,
            "model.language_model.embed_tokens.weight",
            vec![16, 64],
            0.25,
        );
        for i in 0..2 {
            let p = format!("model.language_model.layers.{i}");
            push_plain_bf16(&mut chunk, &mut tensors, &format!("{p}.input_layernorm.weight"), vec![64], 1.0);
            push_fp8_rowwise_bf16(&mut chunk, &mut tensors, &format!("{p}.self_attn.q_proj.weight"), vec![64, 64]);
            push_plain_bf16(&mut chunk, &mut tensors, &format!("{p}.self_attn.q_norm.weight"), vec![16], 1.0);
            push_fp8_rowwise_bf16(&mut chunk, &mut tensors, &format!("{p}.self_attn.k_proj.weight"), vec![32, 64]);
            push_plain_bf16(&mut chunk, &mut tensors, &format!("{p}.self_attn.k_norm.weight"), vec![16], 1.0);
            push_fp8_rowwise_bf16(&mut chunk, &mut tensors, &format!("{p}.self_attn.v_proj.weight"), vec![32, 64]);
            push_fp8_rowwise_bf16(&mut chunk, &mut tensors, &format!("{p}.self_attn.o_proj.weight"), vec![64, 64]);
            push_plain_bf16(&mut chunk, &mut tensors, &format!("{p}.post_attention_layernorm.weight"), vec![64], 1.0);
            push_fp8_rowwise_bf16(&mut chunk, &mut tensors, &format!("{p}.mlp.gate_proj.weight"), vec![128, 64]);
            push_fp8_rowwise_bf16(&mut chunk, &mut tensors, &format!("{p}.mlp.up_proj.weight"), vec![128, 64]);
            push_fp8_rowwise_bf16(&mut chunk, &mut tensors, &format!("{p}.mlp.down_proj.weight"), vec![64, 128]);
        }

        // Vision encoder tensors (must be excluded from text GgufMetadataPlan while mmproj.rs
        // continues to extract them cleanly from the same component!).
        push_plain_f32(&mut chunk, &mut tensors, "model.visual.patch_embed.proj.weight", vec![4, 3, 2, 2, 2], 0.5);
        push_plain_f32(&mut chunk, &mut tensors, "model.visual.patch_embed.proj.bias", vec![4], 0.0);
        push_plain_f32(&mut chunk, &mut tensors, "model.visual.pos_embed.weight", vec![16, 4], 0.25);
        push_plain_f32(&mut chunk, &mut tensors, "model.visual.blocks.0.norm1.weight", vec![4], 1.0);
        push_plain_f32(&mut chunk, &mut tensors, "model.visual.blocks.0.norm1.bias", vec![4], 0.0);
        push_plain_f32(&mut chunk, &mut tensors, "model.visual.blocks.0.attn.qkv.weight", vec![12, 4], 0.1);
        push_plain_f32(&mut chunk, &mut tensors, "model.visual.blocks.0.attn.qkv.bias", vec![12], 0.0);
        push_plain_f32(&mut chunk, &mut tensors, "model.visual.blocks.0.attn.proj.weight", vec![4, 4], 0.1);
        push_plain_f32(&mut chunk, &mut tensors, "model.visual.blocks.0.attn.proj.bias", vec![4], 0.0);
        push_plain_f32(&mut chunk, &mut tensors, "model.visual.blocks.0.norm2.weight", vec![4], 1.0);
        push_plain_f32(&mut chunk, &mut tensors, "model.visual.blocks.0.norm2.bias", vec![4], 0.0);
        push_plain_f32(&mut chunk, &mut tensors, "model.visual.blocks.0.mlp.linear_fc1.weight", vec![8, 4], 0.1);
        push_plain_f32(&mut chunk, &mut tensors, "model.visual.blocks.0.mlp.linear_fc1.bias", vec![8], 0.0);
        push_plain_f32(&mut chunk, &mut tensors, "model.visual.blocks.0.mlp.linear_fc2.weight", vec![4, 8], 0.1);
        push_plain_f32(&mut chunk, &mut tensors, "model.visual.blocks.0.mlp.linear_fc2.bias", vec![4], 0.0);
        push_plain_f32(&mut chunk, &mut tensors, "model.visual.merger.norm.weight", vec![4], 1.0);
        push_plain_f32(&mut chunk, &mut tensors, "model.visual.merger.norm.bias", vec![4], 0.0);
        push_plain_f32(&mut chunk, &mut tensors, "model.visual.merger.linear_fc1.weight", vec![16, 16], 0.1);
        push_plain_f32(&mut chunk, &mut tensors, "model.visual.merger.linear_fc1.bias", vec![16], 0.0);
        push_plain_f32(&mut chunk, &mut tensors, "model.visual.merger.linear_fc2.weight", vec![64, 16], 0.1);
        push_plain_f32(&mut chunk, &mut tensors, "model.visual.merger.linear_fc2.bias", vec![64], 0.0);
        push_plain_f32(&mut chunk, &mut tensors, "model.visual.deepstack_merger_list.0.norm.weight", vec![16], 1.0);
        push_plain_f32(&mut chunk, &mut tensors, "model.visual.deepstack_merger_list.0.norm.bias", vec![16], 0.0);
        push_plain_f32(&mut chunk, &mut tensors, "model.visual.deepstack_merger_list.0.linear_fc1.weight", vec![16, 16], 0.1);
        push_plain_f32(&mut chunk, &mut tensors, "model.visual.deepstack_merger_list.0.linear_fc1.bias", vec![16], 0.0);
        push_plain_f32(&mut chunk, &mut tensors, "model.visual.deepstack_merger_list.0.linear_fc2.weight", vec![64, 16], 0.1);
        push_plain_f32(&mut chunk, &mut tensors, "model.visual.deepstack_merger_list.0.linear_fc2.bias", vec![64], 0.0);

        let chunk_ref = store.put_bytes(&chunk).expect("put chunk");

        // Processor tokenizer assets matching `minimaxai/minimax-h3@1.0.0-rc.8`.
        let vocab_bytes = serde_json::to_vec(&json!({
            "!": 0, "a": 1, "b": 2, "c": 3, "ab": 4,
            "Ġhello": 5, "Ġworld": 6, "Ċ": 7, "x": 8, "y": 9
        }))
        .unwrap();
        let merges_bytes = "#version: 0.2\na b\n\nĠ hello\nĠ world\n".as_bytes().to_vec();
        let tok_cfg_bytes = serde_json::to_vec(&json!({
            "add_bos_token": false,
            "bos_token": null,
            "eos_token": "<|im_end|>",
            "pad_token": "<|endoftext|>",
            "chat_template": "{% for m in messages %}{{ m.content }}{% endfor %}",
            "added_tokens_decoder": {
                "10": {"content": "<|endoftext|>", "special": true},
                "11": {"content": "<|im_end|>", "special": true},
                "12": {"content": "<|vision_start|>", "special": true},
                "13": {"content": "<tool_call>", "special": false}
            }
        }))
        .unwrap();

        let mut assets = BTreeMap::new();
        assets.insert("processor/vocab.json".into(), store.put_bytes(&vocab_bytes).unwrap());
        assets.insert("processor/merges.txt".into(), store.put_bytes(&merges_bytes).unwrap());
        assets.insert("processor/tokenizer_config.json".into(), store.put_bytes(&tok_cfg_bytes).unwrap());

        let mut config = Config::new();
        config.insert("architectures".into(), json!(["Qwen3VLForConditionalGeneration"]));
        config.insert("model_type".into(), json!("qwen3_vl"));
        config.insert(
            "text_config".into(),
            json!({
                "model_type": "qwen3_vl_text",
                "hidden_size": 64,
                "intermediate_size": 128,
                "max_position_embeddings": 262144,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 16,
                "num_hidden_layers": 64,
                "rms_norm_eps": 1e-6,
                "rope_theta": 5000000.0,
                "rope_scaling": {
                    "mrope_section": [24, 20, 20],
                    "rope_type": "default"
                },
                "vocab_size": 16,
                "bos_token_id": 10,
                "eos_token_id": 11
            }),
        );
        config.insert(
            "vision_config".into(),
            json!({
                "depth": 1,
                "hidden_size": 4,
                "intermediate_size": 8,
                "num_heads": 2,
                "out_hidden_size": 64,
                "patch_size": 2,
                "spatial_merge_size": 2,
                "num_position_embeddings": 16,
                "deepstack_visual_indexes": [0]
            }),
        );
        config.insert(
            "cozy_h3".into(),
            json!({
                "retained_decoder_layers": 2,
                "output": "pre_norm",
                "language_model_head": false
            }),
        );

        let header = Header::new(
            vec![chunk_ref],
            None,
            vec![Component {
                name: "text_encoder".into(),
                class: ClassRef::new("transformers", "4", "Qwen3VLForConditionalGeneration"),
                config,
                tensors,
                assets,
                config_file: None,
            }],
            BTreeMap::new(),
        )
        .expect("valid header");
        let header_ref = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
        let ck = store.checkpoint(&header_ref).expect("open checkpoint");

        let plan = GgufMetadataPlan::from_checkpoint_with_options(
            &ck,
            Some("text_encoder"),
            &LoadPlanOptions::default(),
        )
        .expect("build HF-synthesized qwen3vl plan");

        // 1. Architecture & geometry KVs.
        assert_eq!(plan.architecture(), Some("qwen3vl"));
        assert_eq!(plan.block_count(), Some(2));
        assert_eq!(kv_get(&plan, "general.name"), &GgufValue::String("text_encoder".into()));
        assert_eq!(kv_get(&plan, "general.file_type"), &GgufValue::Uint32(LLAMA_FTYPE_MOSTLY_Q8_0));
        assert_eq!(kv_get(&plan, "qwen3vl.context_length"), &GgufValue::Uint32(262_144));
        assert_eq!(kv_get(&plan, "qwen3vl.embedding_length"), &GgufValue::Uint32(64));
        assert_eq!(kv_get(&plan, "qwen3vl.block_count"), &GgufValue::Uint32(2));
        assert_eq!(kv_get(&plan, "qwen3vl.feed_forward_length"), &GgufValue::Uint32(128));
        assert_eq!(kv_get(&plan, "qwen3vl.attention.head_count"), &GgufValue::Uint32(4));
        assert_eq!(kv_get(&plan, "qwen3vl.attention.head_count_kv"), &GgufValue::Uint32(2));
        assert_eq!(kv_get(&plan, "qwen3vl.attention.key_length"), &GgufValue::Uint32(16));
        assert_eq!(kv_get(&plan, "qwen3vl.attention.value_length"), &GgufValue::Uint32(16));
        assert_eq!(kv_get(&plan, "qwen3vl.attention.layer_norm_rms_epsilon"), &GgufValue::Float32(1e-6));
        assert_eq!(kv_get(&plan, "qwen3vl.rope.freq_base"), &GgufValue::Float32(5_000_000.0));
        assert_eq!(kv_get(&plan, "qwen3vl.rope.dimension_count"), &GgufValue::Uint32(16));
        assert_eq!(kv_get(&plan, "qwen3vl.n_deepstack_layers"), &GgufValue::Uint32(1));
        assert_eq!(kv_get(&plan, "qwen3vl.vocab_size"), &GgufValue::Uint32(16));
        assert_eq!(
            kv_get(&plan, "qwen3vl.rope.dimension_sections"),
            &GgufValue::Array {
                elem_type: GgufScalarType::Int32,
                values: vec![
                    GgufValue::Int32(24),
                    GgufValue::Int32(20),
                    GgufValue::Int32(20),
                    GgufValue::Int32(0),
                ],
            }
        );

        // 2. Tokenizer KVs.
        assert_eq!(kv_get(&plan, "tokenizer.ggml.model"), &GgufValue::String("gpt2".into()));
        assert_eq!(kv_get(&plan, "tokenizer.ggml.pre"), &GgufValue::String("qwen2".into()));
        assert_eq!(kv_get(&plan, "tokenizer.ggml.bos_token_id"), &GgufValue::Uint32(10));
        assert_eq!(kv_get(&plan, "tokenizer.ggml.eos_token_id"), &GgufValue::Uint32(11));
        assert_eq!(kv_get(&plan, "tokenizer.ggml.padding_token_id"), &GgufValue::Uint32(10));
        assert_eq!(kv_get(&plan, "tokenizer.ggml.add_bos_token"), &GgufValue::Bool(false));
        assert_eq!(
            kv_get(&plan, "tokenizer.chat_template"),
            &GgufValue::String("{% for m in messages %}{{ m.content }}{% endfor %}".into())
        );

        match kv_get(&plan, "tokenizer.ggml.tokens") {
            GgufValue::Array { elem_type: GgufScalarType::String, values } => {
                assert_eq!(values.len(), 16);
                assert_eq!(values[5], GgufValue::String("Ġhello".into()));
                assert_eq!(values[10], GgufValue::String("<|endoftext|>".into()));
                assert_eq!(values[11], GgufValue::String("<|im_end|>".into()));
                assert_eq!(values[13], GgufValue::String("<tool_call>".into()));
                assert_eq!(values[14], GgufValue::String("[PAD14]".into()));
                assert_eq!(values[15], GgufValue::String("[PAD15]".into()));
            }
            other => panic!("unexpected tokens KV: {other:?}"),
        }
        match kv_get(&plan, "tokenizer.ggml.token_type") {
            GgufValue::Array { elem_type: GgufScalarType::Int32, values } => {
                assert_eq!(values.len(), 16);
                assert_eq!(values[0], GgufValue::Int32(LLAMA_TOKEN_TYPE_NORMAL));
                assert_eq!(values[9], GgufValue::Int32(LLAMA_TOKEN_TYPE_NORMAL));
                assert_eq!(values[10], GgufValue::Int32(LLAMA_TOKEN_TYPE_CONTROL));
                assert_eq!(values[11], GgufValue::Int32(LLAMA_TOKEN_TYPE_CONTROL));
                assert_eq!(values[12], GgufValue::Int32(LLAMA_TOKEN_TYPE_CONTROL));
                assert_eq!(values[13], GgufValue::Int32(LLAMA_TOKEN_TYPE_USER_DEFINED));
                assert_eq!(values[14], GgufValue::Int32(LLAMA_TOKEN_TYPE_UNUSED));
                assert_eq!(values[15], GgufValue::Int32(LLAMA_TOKEN_TYPE_UNUSED));
            }
            other => panic!("unexpected token_type KV: {other:?}"),
        }
        match kv_get(&plan, "tokenizer.ggml.merges") {
            GgufValue::Array { elem_type: GgufScalarType::String, values } => {
                assert_eq!(
                    values,
                    &vec![
                        GgufValue::String("a b".into()),
                        GgufValue::String("Ġ hello".into()),
                        GgufValue::String("Ġ world".into()),
                    ]
                );
            }
            other => panic!("unexpected merges KV: {other:?}"),
        }

        // 3. Synthetic `output_norm.weight` (F32 all 1.0) & absent `output.weight`.
        assert!(plan.tensor("output.weight").is_none());
        let out_norm = plan.tensor("output_norm.weight").expect("synthesized output_norm");
        assert_eq!(out_norm.ggml_type_name, "f32");
        assert_eq!(out_norm.ne, vec![64]);
        assert_eq!(out_norm.nbytes, 64 * 4);
        assert_eq!(out_norm.read_mode, TensorReadMode::SyntheticOnesF32);
        let mut norm_buf = vec![0u8; 64 * 4];
        plan.read_tensor_bytes(&ck, "output_norm.weight", &mut norm_buf)
            .expect("read synthetic output_norm.weight");
        for chunk4 in norm_buf.as_chunks::<4>().0 {
            assert_eq!(f32::from_le_bytes(*chunk4), 1.0f32);
        }

        // 4. All vision tensors excluded from text plan, while mmproj.rs still extracts them!
        for t in &plan.tensors {
            assert!(
                !is_vision_only_tensor_key(&t.llama_name),
                "vision tensor `{}` must not appear in text GgufMetadataPlan",
                t.llama_name
            );
        }
        assert!(plan.tensor("token_embd.weight").is_some());
        assert_eq!(plan.tensor("token_embd.weight").unwrap().ggml_type_name, "bf16");
        assert_eq!(plan.tensor("blk.0.attn_norm.weight").unwrap().ggml_type_name, "f32");
        assert_eq!(plan.tensor("blk.0.attn_q_norm.weight").unwrap().ggml_type_name, "f32");
        assert_eq!(plan.tensor("blk.0.attn_k_norm.weight").unwrap().ggml_type_name, "f32");
        assert_eq!(plan.tensor("blk.0.ffn_norm.weight").unwrap().ggml_type_name, "f32");
        assert_eq!(plan.tensor("blk.0.attn_q.weight").unwrap().ggml_type_name, "q8_0");
        assert_eq!(plan.tensor("blk.1.ffn_down.weight").unwrap().ggml_type_name, "q8_0");

        let mmproj_plan = crate::mmproj::build_mmproj_plan(&ck, Some("text_encoder"))
            .expect("mmproj.rs must still build vision plan from same component");
        assert!(mmproj_plan.tensors.iter().any(|t| t.gguf_name == "v.patch_embd.weight"));
        assert!(mmproj_plan.tensors.iter().any(|t| t.gguf_name == "v.deepstack.0.fc1.weight"));

        // 5. Encodes cleanly to a valid GGUF v3 header.
        let hdr = plan.encode_gguf_header().expect("encode gguf v3 header");
        assert_eq!(&hdr[0..4], b"GGUF");
    }

    #[test]
    fn qwen3_infers_present_layer_count_reads_tokenizer_json_and_keeps_real_output_norm() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = Store::shared(dir.path()).expect("open store");
        let mut chunk = Vec::new();
        let mut tensors = Vec::new();

        push_plain_bf16(&mut chunk, &mut tensors, "model.embed_tokens.weight", vec![8, 32], 0.5);
        for i in 0..3 {
            push_plain_bf16(
                &mut chunk,
                &mut tensors,
                &format!("model.layers.{i}.input_layernorm.weight"),
                vec![32],
                1.0,
            );
            push_plain_bf16(
                &mut chunk,
                &mut tensors,
                &format!("model.layers.{i}.self_attn.q_proj.weight"),
                vec![32, 32],
                0.25,
            );
        }
        // Real `model.norm.weight` filled with 2.0 (must NOT be replaced by synthetic 1.0).
        push_plain_f32(&mut chunk, &mut tensors, "model.norm.weight", vec![32], 2.0);
        let chunk_ref = store.put_bytes(&chunk).unwrap();

        let tok_json = serde_json::to_vec(&json!({
            "model": {
                "vocab": {"a": 0, "b": 1, "ab": 2, "c": 3},
                "merges": [["a", "b"], "ab c"]
            },
            "added_tokens": [
                {"id": 4, "content": "<|endoftext|>", "special": true}
            ]
        }))
        .unwrap();
        let mut assets = BTreeMap::new();
        assets.insert("tokenizer.json".into(), store.put_bytes(&tok_json).unwrap());

        let mut config = Config::new();
        config.insert("architectures".into(), json!(["Qwen3ForCausalLM"]));
        config.insert("model_type".into(), json!("qwen3"));
        config.insert("hidden_size".into(), json!(32));
        config.insert("intermediate_size".into(), json!(64));
        config.insert("max_position_embeddings".into(), json!(32768));
        config.insert("num_attention_heads".into(), json!(4));
        config.insert("num_key_value_heads".into(), json!(2));
        config.insert("head_dim".into(), json!(8));
        config.insert("num_hidden_layers".into(), json!(36));
        config.insert("rms_norm_eps".into(), json!(1e-6));
        config.insert("rope_theta".into(), json!(1000000.0));
        config.insert("vocab_size".into(), json!(8));
        config.insert("eos_token_id".into(), json!([4, 0]));

        let header = Header::new(
            vec![chunk_ref],
            None,
            vec![Component {
                name: "text_encoder".into(),
                class: ClassRef::new("transformers", "4", "Qwen3ForCausalLM"),
                config,
                tensors,
                assets,
                config_file: None,
            }],
            BTreeMap::new(),
        )
        .unwrap();
        let header_ref = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
        let ck = store.checkpoint(&header_ref).unwrap();

        let plan = GgufMetadataPlan::from_checkpoint(&ck, Some("text_encoder"))
            .expect("build qwen3 HF plan");

        assert_eq!(plan.architecture(), Some("qwen3"));
        // Only layers 0..3 exist even though config says num_hidden_layers=36.
        assert_eq!(plan.block_count(), Some(3));
        assert_eq!(kv_get(&plan, "general.file_type"), &GgufValue::Uint32(LLAMA_FTYPE_MOSTLY_BF16));
        assert_eq!(kv_get(&plan, "tokenizer.ggml.eos_token_id"), &GgufValue::Uint32(4));
        assert_eq!(
            kv_get(&plan, "tokenizer.ggml.merges"),
            &GgufValue::Array {
                elem_type: GgufScalarType::String,
                values: vec![
                    GgufValue::String("a b".into()),
                    GgufValue::String("ab c".into()),
                ],
            }
        );

        let norm = plan.tensor("output_norm.weight").expect("real output_norm");
        assert_eq!(norm.read_mode, TensorReadMode::Direct);
        let mut buf = vec![0u8; 32 * 4];
        plan.read_tensor_bytes(&ck, "output_norm.weight", &mut buf).unwrap();
        assert_eq!(f32::from_le_bytes(buf[0..4].try_into().unwrap()), 2.0f32);
    }

    #[test]
    fn synthesizes_qwen35_mistral3_and_gemma4_arch_specific_kvs() {
        // 1. Qwen3.5 with Gated DeltaNet SSM params and `\p{M}` pre-tokenizer detection.
        {
            let dir = tempfile::tempdir().unwrap();
            let store = Store::shared(dir.path()).unwrap();
            let mut chunk = Vec::new();
            let mut tensors = Vec::new();
            push_plain_bf16(&mut chunk, &mut tensors, "model.language_model.embed_tokens.weight", vec![8, 32], 0.5);
            push_plain_f32(&mut chunk, &mut tensors, "model.language_model.layers.0.linear_attn.A_log", vec![4], 1.0);
            push_plain_f32(&mut chunk, &mut tensors, "model.language_model.layers.1.self_attn.q_proj.weight", vec![32, 32], 0.25);
            push_plain_f32(&mut chunk, &mut tensors, "model.visual.blocks.0.attn.qkv.weight", vec![12, 4], 0.1);
            let chunk_ref = store.put_bytes(&chunk).unwrap();

            let tok_json = serde_json::to_vec(&json!({
                "model": { "vocab": {"a": 0, "b": 1}, "merges": ["a b"] },
                "pre_tokenizer": { "type": "Split", "pattern": { "Regex": "[\\p{L}\\p{M}]+" } }
            }))
            .unwrap();
            let mut assets = BTreeMap::new();
            assets.insert("processor/tokenizer.json".into(), store.put_bytes(&tok_json).unwrap());

            let mut config = Config::new();
            config.insert("architectures".into(), json!(["Qwen3_5ForConditionalGeneration"]));
            config.insert("model_type".into(), json!("qwen3_5"));
            config.insert(
                "text_config".into(),
                json!({
                    "hidden_size": 32,
                    "intermediate_size": 64,
                    "max_position_embeddings": 65536,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 8,
                    "num_hidden_layers": 4,
                    "rms_norm_eps": 1e-6,
                    "vocab_size": 8,
                    "linear_conv_kernel_dim": 4,
                    "linear_key_head_dim": 16,
                    "linear_num_key_heads": 2,
                    "linear_num_value_heads": 4,
                    "linear_value_head_dim": 16,
                    "full_attention_interval": 4,
                    "layer_types": ["linear_attention", "full_attention", "linear_attention", "full_attention"]
                }),
            );
            let header = Header::new(
                vec![chunk_ref],
                None,
                vec![Component {
                    name: "model".into(),
                    class: ClassRef::new("transformers", "4", "Qwen3_5ForConditionalGeneration"),
                    config,
                    tensors,
                    assets,
                    config_file: None,
                }],
                BTreeMap::new(),
            )
            .unwrap();
            let ck = store.checkpoint(&store.put_bytes(&header.to_cbor().unwrap()).unwrap()).unwrap();
            let plan = GgufMetadataPlan::from_checkpoint(&ck, Some("model")).expect("qwen35 plan");
            assert_eq!(plan.architecture(), Some("qwen35"));
            assert_eq!(plan.block_count(), Some(2));
            assert_eq!(kv_get(&plan, "qwen35.ssm.conv_kernel"), &GgufValue::Uint32(4));
            assert_eq!(kv_get(&plan, "qwen35.ssm.state_size"), &GgufValue::Uint32(16));
            assert_eq!(kv_get(&plan, "qwen35.ssm.group_count"), &GgufValue::Uint32(2));
            assert_eq!(kv_get(&plan, "qwen35.ssm.time_step_rank"), &GgufValue::Uint32(4));
            assert_eq!(kv_get(&plan, "qwen35.ssm.inner_size"), &GgufValue::Uint32(64));
            assert_eq!(kv_get(&plan, "qwen35.rope.dimension_count"), &GgufValue::Uint32(2));
            assert_eq!(kv_get(&plan, "tokenizer.ggml.pre"), &GgufValue::String("qwen35".into()));
            assert_eq!(
                kv_get(&plan, "qwen35.attention.recurrent_layers"),
                &GgufValue::Array {
                    elem_type: GgufScalarType::Bool,
                    values: vec![GgufValue::Bool(true), GgufValue::Bool(false)],
                }
            );
            assert!(plan.tensor("blk.0.ssm_a").is_some());
            assert!(plan.tensor("v.blk.0.attn_qkv.weight").is_none());
        }

        // 2. Mistral3 with Q/K row permutation resolved from synthesized head counts.
        {
            let dir = tempfile::tempdir().unwrap();
            let store = Store::shared(dir.path()).unwrap();
            let mut chunk = Vec::new();
            let mut tensors = Vec::new();
            push_plain_bf16(&mut chunk, &mut tensors, "language_model.model.embed_tokens.weight", vec![8, 32], 0.5);
            push_plain_bf16(&mut chunk, &mut tensors, "language_model.model.layers.0.self_attn.q_proj.weight", vec![32, 32], 0.25);
            push_plain_bf16(&mut chunk, &mut tensors, "language_model.model.layers.0.self_attn.k_proj.weight", vec![16, 32], 0.25);
            push_plain_bf16(&mut chunk, &mut tensors, "vision_tower.patch_conv.weight", vec![4, 4], 0.1);
            push_plain_bf16(&mut chunk, &mut tensors, "multi_modal_projector.linear_1.weight", vec![4, 4], 0.1);
            let chunk_ref = store.put_bytes(&chunk).unwrap();

            let tok_json = serde_json::to_vec(&json!({
                "model": { "vocab": {"<s>": 0, "</s>": 1, "a": 2}, "merges": [] }
            }))
            .unwrap();
            let mut assets = BTreeMap::new();
            assets.insert("tokenizer.json".into(), store.put_bytes(&tok_json).unwrap());

            let mut config = Config::new();
            config.insert("architectures".into(), json!(["Mistral3ForConditionalGeneration"]));
            config.insert("model_type".into(), json!("mistral3"));
            config.insert(
                "text_config".into(),
                json!({
                    "hidden_size": 32,
                    "intermediate_size": 64,
                    "max_position_embeddings": 131072,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 8,
                    "num_hidden_layers": 40,
                    "rms_norm_eps": 1e-5,
                    "vocab_size": 8,
                    "rope_parameters": {
                        "rope_type": "yarn",
                        "factor": 16.0,
                        "original_max_position_embeddings": 16384,
                        "mscale_all_dim": 1.0,
                        "llama_4_scaling_beta": 0.1
                    }
                }),
            );
            let header = Header::new(
                vec![chunk_ref],
                None,
                vec![Component {
                    name: "text_encoder".into(),
                    class: ClassRef::new("transformers", "4", "Mistral3ForConditionalGeneration"),
                    config,
                    tensors,
                    assets,
                    config_file: None,
                }],
                BTreeMap::new(),
            )
            .unwrap();
            let ck = store.checkpoint(&store.put_bytes(&header.to_cbor().unwrap()).unwrap()).unwrap();
            let plan = GgufMetadataPlan::from_checkpoint(&ck, Some("text_encoder")).expect("mistral3 plan");
            assert_eq!(plan.architecture(), Some("mistral3"));
            assert_eq!(plan.block_count(), Some(1));
            assert_eq!(kv_get(&plan, "tokenizer.ggml.pre"), &GgufValue::String("tekken".into()));
            assert_eq!(kv_get(&plan, "tokenizer.ggml.add_bos_token"), &GgufValue::Bool(true));
            assert_eq!(kv_get(&plan, "mistral3.rope.scaling.type"), &GgufValue::String("yarn".into()));
            assert_eq!(kv_get(&plan, "mistral3.attention.temperature_scale"), &GgufValue::Float32(0.1));
            assert_eq!(plan.tensor("blk.0.attn_q.weight").unwrap().permute_heads, Some(4));
            assert_eq!(plan.tensor("blk.0.attn_k.weight").unwrap().permute_heads, Some(2));
            assert!(plan.tensor("v.patch_embd.weight").is_none());
            assert!(plan.tensor("mm.1.weight").is_none());
        }

        // 3. Gemma4 with SWA mask, dual head dims, and gemma4 tokenizer model.
        {
            let dir = tempfile::tempdir().unwrap();
            let store = Store::shared(dir.path()).unwrap();
            let mut chunk = Vec::new();
            let mut tensors = Vec::new();
            push_plain_bf16(&mut chunk, &mut tensors, "model.language_model.embed_tokens.weight", vec![8, 32], 0.5);
            push_plain_bf16(&mut chunk, &mut tensors, "model.language_model.layers.0.input_layernorm.weight", vec![32], 1.0);
            push_plain_bf16(&mut chunk, &mut tensors, "model.language_model.layers.1.input_layernorm.weight", vec![32], 1.0);
            push_plain_bf16(&mut chunk, &mut tensors, "model.vision_tower.patch.weight", vec![4, 4], 0.1);
            let chunk_ref = store.put_bytes(&chunk).unwrap();

            let tok_json = serde_json::to_vec(&json!({
                "model": { "vocab": {"<bos>": 0, "<eos>": 1, "hi": 2}, "merges": ["h i"] }
            }))
            .unwrap();
            let mut assets = BTreeMap::new();
            assets.insert("tokenizer.json".into(), store.put_bytes(&tok_json).unwrap());

            let mut config = Config::new();
            config.insert("architectures".into(), json!(["Gemma4ForConditionalGeneration"]));
            config.insert("model_type".into(), json!("gemma4"));
            config.insert(
                "text_config".into(),
                json!({
                    "hidden_size": 32,
                    "intermediate_size": 64,
                    "max_position_embeddings": 131072,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "num_global_key_value_heads": 1,
                    "head_dim": 8,
                    "global_head_dim": 16,
                    "num_hidden_layers": 4,
                    "sliding_window": 1024,
                    "num_kv_shared_layers": 0,
                    "hidden_size_per_layer_input": 0,
                    "final_logit_softcapping": 30.0,
                    "rms_norm_eps": 1e-6,
                    "vocab_size": 8,
                    "layer_types": ["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
                    "rope_parameters": {
                        "full_attention": {"rope_theta": 1000000.0},
                        "sliding_attention": {"rope_theta": 10000.0, "partial_rotary_factor": 0.5}
                    }
                }),
            );
            let header = Header::new(
                vec![chunk_ref],
                None,
                vec![Component {
                    name: "text_encoder".into(),
                    class: ClassRef::new("transformers", "4", "Gemma4ForConditionalGeneration"),
                    config,
                    tensors,
                    assets,
                    config_file: None,
                }],
                BTreeMap::new(),
            )
            .unwrap();
            let ck = store.checkpoint(&store.put_bytes(&header.to_cbor().unwrap()).unwrap()).unwrap();
            let plan = GgufMetadataPlan::from_checkpoint(&ck, Some("text_encoder")).expect("gemma4 plan");
            assert_eq!(plan.architecture(), Some("gemma4"));
            assert_eq!(plan.block_count(), Some(2));
            assert_eq!(kv_get(&plan, "tokenizer.ggml.model"), &GgufValue::String("gemma4".into()));
            assert_eq!(kv_get(&plan, "tokenizer.ggml.pre"), &GgufValue::String("gemma4".into()));
            assert_eq!(kv_get(&plan, "gemma4.attention.key_length"), &GgufValue::Uint32(16));
            assert_eq!(kv_get(&plan, "gemma4.attention.key_length_swa"), &GgufValue::Uint32(8));
            assert_eq!(kv_get(&plan, "gemma4.rope.dimension_count"), &GgufValue::Uint32(16));
            assert_eq!(kv_get(&plan, "gemma4.rope.dimension_count_swa"), &GgufValue::Uint32(4));
            assert_eq!(kv_get(&plan, "gemma4.rope.freq_base_swa"), &GgufValue::Float32(10_000.0));
            assert_eq!(kv_get(&plan, "gemma4.final_logit_softcapping"), &GgufValue::Float32(30.0));
            assert_eq!(
                kv_get(&plan, "gemma4.attention.sliding_window_pattern"),
                &GgufValue::Array {
                    elem_type: GgufScalarType::Bool,
                    values: vec![GgufValue::Bool(true), GgufValue::Bool(false)],
                }
            );
            assert_eq!(
                kv_get(&plan, "gemma4.attention.head_count_kv"),
                &GgufValue::Array {
                    elem_type: GgufScalarType::Uint32,
                    values: vec![GgufValue::Uint32(2), GgufValue::Uint32(1)],
                }
            );
            assert!(plan.tensor("model.vision_tower.patch.weight").is_none());
        }
    }

    #[test]
    fn refuses_unsupported_hf_arch_missing_tokenizer_and_zero_retained_layers() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();
        let chunk_ref = store.put_bytes(&[0u8; 4096]).unwrap();

        // 1. Unsupported HF architecture without `config["gguf"]`.
        let mut bad_arch_cfg = Config::new();
        bad_arch_cfg.insert("model_type".into(), json!("unknown_hf_arch"));
        let h1 = Header::new(
            vec![chunk_ref.clone()],
            None,
            vec![Component {
                name: "model".into(),
                class: ClassRef::new("transformers", "4", "UnknownForCausalLM"),
                config: bad_arch_cfg,
                tensors: Vec::new(),
                assets: BTreeMap::new(),
                config_file: None,
            }],
            BTreeMap::new(),
        )
        .unwrap();
        let ck1 = store.checkpoint(&store.put_bytes(&h1.to_cbor().unwrap()).unwrap()).unwrap();
        let err1 = GgufMetadataPlan::from_checkpoint(&ck1, Some("model"))
            .expect_err("must reject unsupported HF architecture");
        assert!(err1.to_string().contains("unsupported HuggingFace architecture"), "{err1}");

        // 2. Supported HF arch but missing tokenizer assets.
        let mut no_tok_cfg = Config::new();
        no_tok_cfg.insert("model_type".into(), json!("qwen3"));
        no_tok_cfg.insert("hidden_size".into(), json!(32));
        no_tok_cfg.insert("intermediate_size".into(), json!(64));
        no_tok_cfg.insert("max_position_embeddings".into(), json!(4096));
        no_tok_cfg.insert("num_attention_heads".into(), json!(4));
        no_tok_cfg.insert("num_hidden_layers".into(), json!(2));
        let h2 = Header::new(
            vec![chunk_ref.clone()],
            None,
            vec![Component {
                name: "model".into(),
                class: ClassRef::new("transformers", "4", "Qwen3ForCausalLM"),
                config: no_tok_cfg,
                tensors: Vec::new(),
                assets: BTreeMap::new(),
                config_file: None,
            }],
            BTreeMap::new(),
        )
        .unwrap();
        let ck2 = store.checkpoint(&store.put_bytes(&h2.to_cbor().unwrap()).unwrap()).unwrap();
        let err2 = GgufMetadataPlan::from_checkpoint(&ck2, Some("model"))
            .expect_err("must reject missing tokenizer assets");
        assert!(err2.to_string().contains("missing HuggingFace tokenizer assets"), "{err2}");

        // 3. `cozy_h3.retained_decoder_layers == 0`.
        let mut zero_layers_cfg = Config::new();
        zero_layers_cfg.insert("model_type".into(), json!("qwen3_vl"));
        zero_layers_cfg.insert("cozy_h3".into(), json!({"retained_decoder_layers": 0}));
        let h3 = Header::new(
            vec![chunk_ref],
            None,
            vec![Component {
                name: "model".into(),
                class: ClassRef::new("transformers", "4", "Qwen3VLForConditionalGeneration"),
                config: zero_layers_cfg,
                tensors: Vec::new(),
                assets: BTreeMap::new(),
                config_file: None,
            }],
            BTreeMap::new(),
        )
        .unwrap();
        let ck3 = store.checkpoint(&store.put_bytes(&h3.to_cbor().unwrap()).unwrap()).unwrap();
        let err3 = GgufMetadataPlan::from_checkpoint(&ck3, Some("model"))
            .expect_err("must reject retained_decoder_layers == 0");
        assert!(err3.to_string().contains("retained_decoder_layers must be >= 1"), "{err3}");
    }

    #[test]
    fn promotes_1d_bf16_and_f16_norms_to_f32_while_leaving_2d_bf16_untouched() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();
        let mut chunk = Vec::new();
        let mut tensors = Vec::new();

        // 2D BF16 embedding MUST remain BF16 (Direct).
        push_plain_bf16(
            &mut chunk,
            &mut tensors,
            "model.language_model.embed_tokens.weight",
            vec![8, 4],
            0.5,
        );

        // 1D BF16 norm with distinct exact BF16-representable values.
        let bf16_vals = [0.5f32, -1.25, 2.0, 0.0];
        let bf16_bytes: Vec<u8> = bf16_vals
            .iter()
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        let bf16_loc = append_aligned(&mut chunk, &bf16_bytes);
        tensors.push(Tensor {
            key: "model.language_model.layers.0.input_layernorm.weight".into(),
            dtype: Dtype::BF16,
            shape: vec![4],
            body: Body::Data(bf16_loc),
        });

        // 1D F16 norm with distinct exact F16-representable values.
        let f16_vals = [1.0f32, -0.5, 3.5, 0.25];
        let f16_bytes: Vec<u8> = f16_vals
            .iter()
            .flat_map(|v| crate::mmproj::f32_to_f16(*v).to_le_bytes())
            .collect();
        let f16_loc = append_aligned(&mut chunk, &f16_bytes);
        tensors.push(Tensor {
            key: "model.language_model.layers.0.self_attn.q_norm.weight".into(),
            dtype: Dtype::F16,
            shape: vec![4],
            body: Body::Data(f16_loc),
        });

        let chunk_ref = store.put_bytes(&chunk).unwrap();
        let tok_json = serde_json::to_vec(&json!({
            "model": { "vocab": {"a": 0, "b": 1}, "merges": ["a b"] }
        }))
        .unwrap();
        let mut assets = BTreeMap::new();
        assets.insert("tokenizer.json".into(), store.put_bytes(&tok_json).unwrap());

        let mut config = Config::new();
        config.insert("architectures".into(), json!(["Qwen3VLForConditionalGeneration"]));
        config.insert("model_type".into(), json!("qwen3_vl"));
        config.insert(
            "text_config".into(),
            json!({
                "hidden_size": 4,
                "intermediate_size": 8,
                "max_position_embeddings": 4096,
                "num_attention_heads": 1,
                "num_key_value_heads": 1,
                "head_dim": 4,
                "num_hidden_layers": 1,
                "rms_norm_eps": 1e-6,
                "rope_scaling": { "mrope_section": null },
                "vocab_size": 8
            }),
        );

        let header = Header::new(
            vec![chunk_ref],
            None,
            vec![Component {
                name: "text_encoder".into(),
                class: ClassRef::new("transformers", "4", "Qwen3VLForConditionalGeneration"),
                config,
                tensors,
                assets,
                config_file: None,
            }],
            BTreeMap::new(),
        )
        .unwrap();
        let ck = store
            .checkpoint(&store.put_bytes(&header.to_cbor().unwrap()).unwrap())
            .unwrap();

        let plan = GgufMetadataPlan::from_checkpoint(&ck, Some("text_encoder"))
            .expect("build plan with 1D BF16/F16 norm promotion");

        // Explicit `"mrope_section": null` must fall back to default `[24, 20, 20, 0]`.
        assert_eq!(
            kv_get(&plan, "qwen3vl.rope.dimension_sections"),
            &GgufValue::Array {
                elem_type: GgufScalarType::Int32,
                values: vec![
                    GgufValue::Int32(24),
                    GgufValue::Int32(20),
                    GgufValue::Int32(20),
                    GgufValue::Int32(0),
                ],
            }
        );

        // 2D BF16 embedding stays BF16.
        let embd = plan.tensor("token_embd.weight").expect("token_embd");
        assert_eq!(embd.ggml_type_name, "bf16");
        assert_eq!(embd.nbytes, 8 * 4 * 2);
        assert_eq!(embd.read_mode, TensorReadMode::Direct);

        // 1D BF16 norm promoted to F32 with exact decoded values.
        let norm_bf16 = plan.tensor("blk.0.attn_norm.weight").expect("attn_norm");
        assert_eq!(norm_bf16.ggml_type_name, "f32");
        assert_eq!(norm_bf16.ne, vec![4]);
        assert_eq!(norm_bf16.nbytes, 16);
        assert_eq!(
            norm_bf16.read_mode,
            TensorReadMode::PromoteDirectToF32 {
                source_dtype: Dtype::BF16
            }
        );
        let mut dst_bf16 = vec![0u8; 16];
        plan.read_tensor_bytes(&ck, "blk.0.attn_norm.weight", &mut dst_bf16)
            .expect("read promoted BF16->F32 norm");
        let got_bf16: Vec<f32> = dst_bf16
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        assert_eq!(got_bf16, bf16_vals);

        // 1D F16 norm promoted to F32 with exact decoded values.
        let norm_f16 = plan.tensor("blk.0.attn_q_norm.weight").expect("attn_q_norm");
        assert_eq!(norm_f16.ggml_type_name, "f32");
        assert_eq!(norm_f16.ne, vec![4]);
        assert_eq!(norm_f16.nbytes, 16);
        assert_eq!(
            norm_f16.read_mode,
            TensorReadMode::PromoteDirectToF32 {
                source_dtype: Dtype::F16
            }
        );
        let mut dst_f16 = vec![0u8; 16];
        plan.read_tensor_bytes(&ck, "blk.0.attn_q_norm.weight", &mut dst_f16)
            .expect("read promoted F16->F32 norm");
        let got_f16: Vec<f32> = dst_f16
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        assert_eq!(got_f16, f16_vals);
    }

    #[test]
    fn refuses_overflowing_token_ids_huge_vocab_excess_layers_zero_dims_and_malformed_json() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();
        let chunk_ref = store.put_bytes(&[0u8; 4096]).unwrap();

        let make_qwen3_ck = |cfg_overrides: Vec<(&str, Json)>, assets: BTreeMap<String, tensorfs::format::ObjectRef>| {
            let mut cfg = Config::new();
            cfg.insert("architectures".into(), json!(["Qwen3ForCausalLM"]));
            cfg.insert("model_type".into(), json!("qwen3"));
            cfg.insert("hidden_size".into(), json!(32));
            cfg.insert("intermediate_size".into(), json!(64));
            cfg.insert("max_position_embeddings".into(), json!(4096));
            cfg.insert("num_attention_heads".into(), json!(4));
            cfg.insert("num_hidden_layers".into(), json!(2));
            cfg.insert("vocab_size".into(), json!(8));
            for (k, v) in cfg_overrides {
                cfg.insert(k.to_owned(), v);
            }
            let h = Header::new(
                vec![chunk_ref.clone()],
                None,
                vec![Component {
                    name: "model".into(),
                    class: ClassRef::new("transformers", "4", "Qwen3ForCausalLM"),
                    config: cfg,
                    tensors: Vec::new(),
                    assets,
                    config_file: None,
                }],
                BTreeMap::new(),
            )
            .unwrap();
            store
                .checkpoint(&store.put_bytes(&h.to_cbor().unwrap()).unwrap())
                .unwrap()
        };

        let good_tok_asset = || {
            let tok = serde_json::to_vec(&json!({
                "model": { "vocab": {"a": 0, "b": 1}, "merges": ["a b"] }
            }))
            .unwrap();
            BTreeMap::from([("tokenizer.json".to_owned(), store.put_bytes(&tok).unwrap())])
        };

        // 1. Malformed tokenizer.json fails cleanly.
        let ck_bad_json = make_qwen3_ck(
            vec![],
            BTreeMap::from([(
                "tokenizer.json".to_owned(),
                store.put_bytes(b"{not valid json").unwrap(),
            )]),
        );
        let err = GgufMetadataPlan::from_checkpoint(&ck_bad_json, Some("model"))
            .expect_err("must reject malformed tokenizer.json");
        assert!(err.to_string().contains("failed to parse tokenizer.json"), "{err}");

        // 2. Token ID == u64::MAX in vocab.json must not overflow or panic.
        let vocab_u64_max = format!("{{\"boom\": {}}}", u64::MAX).into_bytes();
        let ck_u64_max = make_qwen3_ck(
            vec![],
            BTreeMap::from([
                ("vocab.json".to_owned(), store.put_bytes(&vocab_u64_max).unwrap()),
                ("merges.txt".to_owned(), store.put_bytes(b"#version: 0.2\n").unwrap()),
            ]),
        );
        let err = GgufMetadataPlan::from_checkpoint(&ck_u64_max, Some("model"))
            .expect_err("must reject u64::MAX token id");
        assert!(err.to_string().contains("MAX_SYNTH_VOCAB_SIZE") || err.to_string().contains("overflows"), "{err}");

        // 3. Token ID == u64::MAX in tokenizer.json added_tokens must be rejected.
        let tok_u64_max = format!(
            "{{\"model\":{{\"vocab\":{{\"a\":0}},\"merges\":[]}},\"added_tokens\":[{{\"id\":{},\"content\":\"<x>\",\"special\":true}}]}}",
            u64::MAX
        )
        .into_bytes();
        let ck_added_max = make_qwen3_ck(
            vec![],
            BTreeMap::from([("tokenizer.json".to_owned(), store.put_bytes(&tok_u64_max).unwrap())]),
        );
        let err = GgufMetadataPlan::from_checkpoint(&ck_added_max, Some("model"))
            .expect_err("must reject u64::MAX added_tokens id");
        assert!(err.to_string().contains("MAX_SYNTH_VOCAB_SIZE") || err.to_string().contains("overflows"), "{err}");

        // 4. Token ID >= vocab_size (id=9 with vocab_size=8) must be rejected.
        let tok_oob = serde_json::to_vec(&json!({
            "model": { "vocab": {"a": 0, "oob": 9}, "merges": [] }
        }))
        .unwrap();
        let ck_oob = make_qwen3_ck(
            vec![("vocab_size", json!(8))],
            BTreeMap::from([("tokenizer.json".to_owned(), store.put_bytes(&tok_oob).unwrap())]),
        );
        let err = GgufMetadataPlan::from_checkpoint(&ck_oob, Some("model"))
            .expect_err("must reject token id >= vocab_size");
        assert!(err.to_string().contains(">= vocab_size"), "{err}");

        // 5. Huge vocab_size > MAX_SYNTH_VOCAB_SIZE must be rejected BEFORE allocation.
        let ck_huge_vocab = make_qwen3_ck(
            vec![("vocab_size", json!((MAX_SYNTH_VOCAB_SIZE as u64) + 1))],
            good_tok_asset(),
        );
        let err = GgufMetadataPlan::from_checkpoint(&ck_huge_vocab, Some("model"))
            .expect_err("must reject vocab_size > MAX_SYNTH_VOCAB_SIZE");
        assert!(err.to_string().contains("MAX_SYNTH_VOCAB_SIZE"), "{err}");

        // 6. Layer count > LLAMA_MAX_LAYERS (513) must be rejected.
        let ck_huge_layers = make_qwen3_ck(
            vec![("num_hidden_layers", json!((LLAMA_MAX_LAYERS as u64) + 1))],
            good_tok_asset(),
        );
        let err = GgufMetadataPlan::from_checkpoint(&ck_huge_layers, Some("model"))
            .expect_err("must reject block_count > LLAMA_MAX_LAYERS");
        assert!(err.to_string().contains("LLAMA_MAX_LAYERS"), "{err}");

        // 7. Zero hidden_size, max_position_embeddings, and intermediate_size must be rejected.
        for (field, expected_msg) in [
            ("hidden_size", "hidden_size must be >= 1"),
            ("max_position_embeddings", "max_position_embeddings must be >= 1"),
            ("intermediate_size", "intermediate_size must be >= 1"),
        ] {
            let ck_zero = make_qwen3_ck(vec![(field, json!(0))], good_tok_asset());
            let err = GgufMetadataPlan::from_checkpoint(&ck_zero, Some("model"))
                .expect_err("must reject zero geometry field");
            assert!(err.to_string().contains(expected_msg), "field {field}: {err}");
        }

        // 8. Duplicate token colliding with `[DUP_2]` still produces 100% unique token strings.
        let tok_dup = serde_json::to_vec(&json!({
            "model": { "vocab": {"dup": 0, "[DUP_1]": 2}, "merges": [] },
            "added_tokens": [{"id": 1, "content": "dup", "special": false}]
        }))
        .unwrap();
        let ck_dup = make_qwen3_ck(
            vec![("vocab_size", json!(4))],
            BTreeMap::from([("tokenizer.json".to_owned(), store.put_bytes(&tok_dup).unwrap())]),
        );
        let plan_dup = GgufMetadataPlan::from_checkpoint(&ck_dup, Some("model"))
            .expect("duplicate token strings must deduplicate cleanly");
        if let GgufValue::Array { values, .. } = kv_get(&plan_dup, "tokenizer.ggml.tokens") {
            let unique: HashSet<&str> = values
                .iter()
                .map(|v| match v {
                    GgufValue::String(s) => s.as_str(),
                    other => panic!("expected string token, got {other:?}"),
                })
                .collect();
            assert_eq!(unique.len(), values.len(), "all synthesized tokens must be unique");
        } else {
            panic!("missing tokenizer.ggml.tokens array");
        }
    }

    #[test]
    fn discovers_tokenizer_assets_from_sibling_processor_and_tokenizer_config_components() {
        for sibling_name in ["processor", "tokenizer_config"] {
            let dir = tempfile::tempdir().unwrap();
            let store = Store::shared(dir.path()).unwrap();
            let mut chunk = Vec::new();
            let mut tensors = Vec::new();
            push_plain_bf16(&mut chunk, &mut tensors, "model.embed_tokens.weight", vec![8, 16], 0.5);
            push_plain_bf16(&mut chunk, &mut tensors, "model.layers.0.input_layernorm.weight", vec![16], 1.0);
            push_plain_bf16(&mut chunk, &mut tensors, "model.norm.weight", vec![16], 1.0);
            let chunk_ref = store.put_bytes(&chunk).unwrap();

            let mut text_cfg = Config::new();
            text_cfg.insert("architectures".into(), json!(["Qwen3ForCausalLM"]));
            text_cfg.insert("model_type".into(), json!("qwen3"));
            text_cfg.insert("hidden_size".into(), json!(16));
            text_cfg.insert("intermediate_size".into(), json!(32));
            text_cfg.insert("max_position_embeddings".into(), json!(2048));
            text_cfg.insert("num_attention_heads".into(), json!(2));
            text_cfg.insert("num_key_value_heads".into(), json!(2));
            text_cfg.insert("num_hidden_layers".into(), json!(1));
            text_cfg.insert("vocab_size".into(), json!(8));

            let vocab_bytes = serde_json::to_vec(&json!({
                "hello": 0, "world": 1, "<|im_start|>": 2, "<|im_end|>": 3
            }))
            .unwrap();
            let merges_bytes = b"#version: 0.2\nh e\n".to_vec();
            let chat_tpl = b"{% for m in messages %}{{ m.content }}{% endfor %}".to_vec();
            let mut sib_assets = BTreeMap::new();
            sib_assets.insert("vocab.json".into(), store.put_bytes(&vocab_bytes).unwrap());
            sib_assets.insert("merges.txt".into(), store.put_bytes(&merges_bytes).unwrap());
            sib_assets.insert("chat_template.jinja".into(), store.put_bytes(&chat_tpl).unwrap());

            let mut sib_cfg = Config::new();
            sib_cfg.insert("eos_token".into(), json!("<|im_end|>"));
            sib_cfg.insert("add_bos_token".into(), json!(false));

            let header = Header::new(
                vec![chunk_ref],
                None,
                vec![
                    Component {
                        name: "text_encoder".into(),
                        class: ClassRef::new("transformers", "4", "Qwen3ForCausalLM"),
                        config: text_cfg,
                        tensors,
                        assets: BTreeMap::new(),
                        config_file: None,
                    },
                    Component {
                        name: sibling_name.into(),
                        class: ClassRef::new("transformers", "4", "Qwen2VLProcessor"),
                        config: sib_cfg,
                        tensors: Vec::new(),
                        assets: sib_assets,
                        config_file: Some("tokenizer_config.json".into()),
                    },
                ],
                BTreeMap::new(),
            )
            .unwrap();
            let ck = store.checkpoint(&store.put_bytes(&header.to_cbor().unwrap()).unwrap()).unwrap();
            let plan = GgufMetadataPlan::from_checkpoint(&ck, Some("text_encoder"))
                .expect("text_encoder must discover tokenizer assets from sibling component");
            assert_eq!(kv_get(&plan, "tokenizer.ggml.eos_token_id"), &GgufValue::Uint32(3));
            assert_eq!(
                kv_get(&plan, "tokenizer.chat_template"),
                &GgufValue::String("{% for m in messages %}{{ m.content }}{% endfor %}".into())
            );
        }
    }

    #[test]
    fn gemma4_synthesizes_proportional_rope_freqs_matching_llama_cpp() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();
        let mut chunk = Vec::new();
        let mut tensors = Vec::new();
        push_plain_bf16(&mut chunk, &mut tensors, "model.language_model.embed_tokens.weight", vec![8, 32], 0.5);
        push_plain_bf16(&mut chunk, &mut tensors, "model.language_model.layers.0.input_layernorm.weight", vec![32], 1.0);
        push_plain_bf16(&mut chunk, &mut tensors, "model.language_model.layers.1.input_layernorm.weight", vec![32], 1.0);
        push_plain_bf16(&mut chunk, &mut tensors, "model.language_model.norm.weight", vec![32], 1.0);
        push_plain_bf16(&mut chunk, &mut tensors, "model.embed_audio.embedding_projection.weight", vec![32, 16], 0.5);
        let chunk_ref = store.put_bytes(&chunk).unwrap();

        let tok_json = serde_json::to_vec(&json!({
            "model": { "vocab": {"<bos>": 0, "<eos>": 1, "hi": 2}, "merges": [] }
        }))
        .unwrap();
        let mut assets = BTreeMap::new();
        assets.insert("tokenizer.json".into(), store.put_bytes(&tok_json).unwrap());

        let mut config = Config::new();
        config.insert("architectures".into(), json!(["Gemma4UnifiedForConditionalGeneration"]));
        config.insert("model_type".into(), json!("gemma4"));
        config.insert(
            "text_config".into(),
            json!({
                "hidden_size": 32,
                "intermediate_size": 64,
                "max_position_embeddings": 131072,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "num_global_key_value_heads": 1,
                "head_dim": 8,
                "global_head_dim": 16,
                "num_hidden_layers": 2,
                "sliding_window": 1024,
                "num_kv_shared_layers": 0,
                "hidden_size_per_layer_input": 0,
                "rms_norm_eps": 1e-6,
                "vocab_size": 8,
                "layer_types": ["sliding_attention", "full_attention"],
                "rope_parameters": {
                    "full_attention": {
                        "rope_type": "proportional",
                        "partial_rotary_factor": 0.25,
                        "rope_theta": 1000000.0
                    },
                    "sliding_attention": {
                        "rope_theta": 10000.0,
                        "partial_rotary_factor": 1.0
                    }
                }
            }),
        );
        let header = Header::new(
            vec![chunk_ref],
            None,
            vec![Component {
                name: "text_encoder".into(),
                class: ClassRef::new("transformers", "4", "Gemma4UnifiedForConditionalGeneration"),
                config,
                tensors,
                assets,
                config_file: None,
            }],
            BTreeMap::new(),
        )
        .unwrap();
        let ck = store.checkpoint(&store.put_bytes(&header.to_cbor().unwrap()).unwrap()).unwrap();
        let plan = GgufMetadataPlan::from_checkpoint(&ck, Some("text_encoder"))
            .expect("gemma4 plan with synthesized rope_freqs");

        // Audio embedder tensor must be excluded just like vision tensors.
        assert!(plan.tensor("model.embed_audio.embedding_projection.weight").is_none());

        // `rope_freqs.weight` must be synthesized as F32 [global_head_dim / 2] = [8]:
        // n_rot = 16 * 0.25 / 2 = 2 values of 1.0, followed by 6 values of 1e30.
        let rf = plan
            .tensor("rope_freqs.weight")
            .expect("gemma4 must synthesize rope_freqs.weight");
        assert_eq!(rf.ggml_type_name, "f32");
        assert_eq!(rf.ne, vec![8]);
        assert_eq!(rf.nbytes, 32);
        let mut raw = vec![0u8; 32];
        plan.read_tensor_bytes(&ck, "rope_freqs.weight", &mut raw)
            .expect("read synthesized rope_freqs.weight");
        let vals: Vec<f32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        assert_eq!(vals, vec![1.0, 1.0, 1e30, 1e30, 1e30, 1e30, 1e30, 1e30]);
    }

    #[test]
    fn absent_optional_tokenizer_sidecars_succeed_while_absent_required_vocab_fails_loudly() {
        use tensorfs::format::ObjectRef;

        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();

        let mut chunk = Vec::new();
        let mut tensors = Vec::new();
        push_plain_bf16(&mut chunk, &mut tensors, "model.language_model.embed_tokens.weight", vec![8, 32], 0.5);
        push_plain_bf16(&mut chunk, &mut tensors, "model.language_model.layers.0.input_layernorm.weight", vec![32], 1.0);
        push_plain_bf16(&mut chunk, &mut tensors, "model.language_model.layers.0.self_attn.q_proj.weight", vec![32, 32], 0.25);
        push_plain_bf16(&mut chunk, &mut tensors, "model.language_model.norm.weight", vec![32], 1.0);
        let chunk_ref = store.put_bytes(&chunk).unwrap();

        let mut text_config = Config::new();
        text_config.insert("architectures".into(), json!(["Qwen3VLForConditionalGeneration"]));
        text_config.insert("model_type".into(), json!("qwen3_vl"));
        text_config.insert(
            "text_config".into(),
            json!({
                "hidden_size": 32,
                "intermediate_size": 64,
                "max_position_embeddings": 1024,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "num_hidden_layers": 1,
                "rms_norm_eps": 1e-6,
                "vocab_size": 8,
                "eos_token_id": 1
            }),
        );

        let absent_tok_cfg = ObjectRef { sha256: "81".repeat(32), length: 512 };
        let absent_special = ObjectRef { sha256: "82".repeat(32), length: 128 };
        let absent_chat_tpl = ObjectRef { sha256: "83".repeat(32), length: 256 };
        let absent_vocab = ObjectRef { sha256: "84".repeat(32), length: 256 };
        let tok_json = serde_json::to_vec(&json!({
            "model": { "vocab": {"<bos>": 0, "<eos>": 1, "hi": 2}, "merges": [] }
        }))
        .unwrap();
        let present_tok_json = store.put_bytes(&tok_json).unwrap();

        // Case 1: Optional sidecars (tokenizer_config.json, special_tokens_map.json, chat_template.jinja)
        // AND sibling vocab.json are absent from TensorFS, while tokenizer.json is present -> MUST SUCCEED.
        let mut proc_assets = BTreeMap::new();
        proc_assets.insert("tokenizer_config.json".into(), absent_tok_cfg.clone());
        proc_assets.insert("special_tokens_map.json".into(), absent_special.clone());
        proc_assets.insert("chat_template.jinja".into(), absent_chat_tpl.clone());
        proc_assets.insert("vocab.json".into(), absent_vocab.clone());
        proc_assets.insert("tokenizer.json".into(), present_tok_json);

        let header = Header::new(
            vec![chunk_ref.clone()],
            None,
            vec![
                Component {
                    name: "text_encoder".into(),
                    class: ClassRef::new("transformers", "5", "Qwen3VLForConditionalGeneration"),
                    config: text_config.clone(),
                    tensors: tensors.clone(),
                    assets: BTreeMap::new(),
                    config_file: None,
                },
                Component {
                    name: "processor".into(),
                    class: ClassRef::new("transformers", "5", "Qwen3VLProcessor"),
                    config: Config::new(),
                    tensors: vec![],
                    assets: proc_assets,
                    config_file: Some("processor_config.json".into()),
                },
            ],
            BTreeMap::new(),
        )
        .unwrap();
        let ck = store.checkpoint(&store.put_bytes(&header.to_cbor().unwrap()).unwrap()).unwrap();
        let plan = GgufMetadataPlan::from_checkpoint(&ck, Some("text_encoder"))
            .expect("absent optional tokenizer_config.json/special_tokens_map/chat_template must not fail plan");
        assert!(plan.tensor("token_embd.weight").is_some());

        // Case 2: BOTH vocab.json and tokenizer.json blobs are absent -> MUST fail loudly with metadata error.
        let mut missing_vocab_assets = BTreeMap::new();
        missing_vocab_assets.insert("tokenizer_config.json".into(), absent_tok_cfg);
        missing_vocab_assets.insert("vocab.json".into(), absent_vocab);
        missing_vocab_assets.insert("tokenizer.json".into(), ObjectRef { sha256: "85".repeat(32), length: 256 });

        let broken_header = Header::new(
            vec![chunk_ref],
            None,
            vec![
                Component {
                    name: "text_encoder".into(),
                    class: ClassRef::new("transformers", "5", "Qwen3VLForConditionalGeneration"),
                    config: text_config,
                    tensors,
                    assets: BTreeMap::new(),
                    config_file: None,
                },
                Component {
                    name: "processor".into(),
                    class: ClassRef::new("transformers", "5", "Qwen3VLProcessor"),
                    config: Config::new(),
                    tensors: vec![],
                    assets: missing_vocab_assets,
                    config_file: Some("processor_config.json".into()),
                },
            ],
            BTreeMap::new(),
        )
        .unwrap();
        let broken_ck = store
            .checkpoint(&store.put_bytes(&broken_header.to_cbor().unwrap()).unwrap())
            .unwrap();
        let err = GgufMetadataPlan::from_checkpoint(&broken_ck, Some("text_encoder"))
            .expect_err("absent vocab.json + tokenizer.json must fail loudly")
            .to_string();
        assert!(
            err.contains("missing HuggingFace tokenizer assets") && err.contains("absent blob"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn synthesizes_qwen25vl_kandinsky6_and_hynomas_text_plans_with_qkv_bias_and_hidden_targets() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = Store::shared(dir.path()).expect("open store");

        // 1. Kandinsky 6.0 layout: `Qwen2_5_VLForConditionalGeneration` (`model_type = "qwen2_5_vl"`),
        //    `model.embed_tokens.weight`, `model.layers.{i}.self_attn.{q,k,v}_proj.{weight,bias}`,
        //    `model.norm.weight`, `lm_head.weight`, plus `visual.*` tensors to exclude.
        let mut chunk = Vec::new();
        let mut tensors = Vec::new();
        push_plain_bf16(&mut chunk, &mut tensors, "model.embed_tokens.weight", vec![16, 64], 0.25);
        for i in 0..4 {
            let p = format!("model.layers.{i}");
            push_plain_bf16(&mut chunk, &mut tensors, &format!("{p}.input_layernorm.weight"), vec![64], 1.0);
            push_plain_bf16(&mut chunk, &mut tensors, &format!("{p}.self_attn.q_proj.weight"), vec![64, 64], 0.1);
            push_plain_bf16(&mut chunk, &mut tensors, &format!("{p}.self_attn.q_proj.bias"), vec![64], 0.01);
            push_plain_bf16(&mut chunk, &mut tensors, &format!("{p}.self_attn.k_proj.weight"), vec![16, 64], 0.1);
            push_plain_bf16(&mut chunk, &mut tensors, &format!("{p}.self_attn.k_proj.bias"), vec![16], 0.02);
            push_plain_bf16(&mut chunk, &mut tensors, &format!("{p}.self_attn.v_proj.weight"), vec![16, 64], 0.1);
            push_plain_bf16(&mut chunk, &mut tensors, &format!("{p}.self_attn.v_proj.bias"), vec![16], 0.03);
            push_plain_bf16(&mut chunk, &mut tensors, &format!("{p}.self_attn.o_proj.weight"), vec![64, 64], 0.1);
            push_plain_bf16(&mut chunk, &mut tensors, &format!("{p}.post_attention_layernorm.weight"), vec![64], 1.0);
            push_plain_bf16(&mut chunk, &mut tensors, &format!("{p}.mlp.gate_proj.weight"), vec![128, 64], 0.1);
            push_plain_bf16(&mut chunk, &mut tensors, &format!("{p}.mlp.up_proj.weight"), vec![128, 64], 0.1);
            push_plain_bf16(&mut chunk, &mut tensors, &format!("{p}.mlp.down_proj.weight"), vec![64, 128], 0.1);
        }
        push_plain_bf16(&mut chunk, &mut tensors, "model.norm.weight", vec![64], 1.0);
        push_plain_bf16(&mut chunk, &mut tensors, "lm_head.weight", vec![16, 64], 0.1);
        // Vision tensors that must be excluded from text-only GGUF plan.
        push_plain_bf16(&mut chunk, &mut tensors, "visual.patch_embed.proj.weight", vec![8, 3, 2, 2, 2], 0.1);
        push_plain_bf16(&mut chunk, &mut tensors, "visual.merger.ln_q.weight", vec![8], 1.0);

        let chunk_ref = store.put_bytes(&chunk).unwrap();
        let vocab_bytes = serde_json::to_vec(&json!({
            "!": 0, "a": 1, "b": 2, "ab": 3, "Ġhello": 4
        }))
        .unwrap();
        let merges_bytes = "#version: 0.2\na b\n".as_bytes().to_vec();
        let tok_cfg_bytes = serde_json::to_vec(&json!({
            "add_bos_token": false,
            "eos_token": "<|im_end|>",
            "pad_token": "<|endoftext|>",
            "added_tokens_decoder": {
                "5": {"content": "<|endoftext|>", "special": true},
                "6": {"content": "<|im_start|>", "special": true},
                "7": {"content": "<|im_end|>", "special": true}
            }
        }))
        .unwrap();

        let mut tok_assets = BTreeMap::new();
        tok_assets.insert("vocab.json".into(), store.put_bytes(&vocab_bytes).unwrap());
        tok_assets.insert("merges.txt".into(), store.put_bytes(&merges_bytes).unwrap());
        tok_assets.insert("tokenizer_config.json".into(), store.put_bytes(&tok_cfg_bytes).unwrap());

        let mut k6_config = Config::new();
        k6_config.insert("architectures".into(), json!(["Qwen2_5_VLForConditionalGeneration"]));
        k6_config.insert("model_type".into(), json!("qwen2_5_vl"));
        k6_config.insert("hidden_size".into(), json!(64));
        k6_config.insert("intermediate_size".into(), json!(128));
        k6_config.insert("max_position_embeddings".into(), json!(128000));
        k6_config.insert("num_attention_heads".into(), json!(4));
        k6_config.insert("num_key_value_heads".into(), json!(1));
        k6_config.insert("num_hidden_layers".into(), json!(4));
        k6_config.insert("rms_norm_eps".into(), json!(1e-6));
        k6_config.insert("rope_theta".into(), json!(1000000.0));
        k6_config.insert("sliding_window".into(), json!(32768));
        k6_config.insert("use_sliding_window".into(), json!(false));
        k6_config.insert("vocab_size".into(), json!(16));
        k6_config.insert("bos_token_id".into(), json!(5));
        k6_config.insert("eos_token_id".into(), json!(7));
        k6_config.insert(
            "rope_scaling".into(),
            json!({"type": "mrope", "mrope_section": [16, 24, 24]}),
        );

        let k6_header = Header::new(
            vec![chunk_ref.clone()],
            None,
            vec![
                Component {
                    name: "text_encoder".into(),
                    class: ClassRef::new("transformers", "4", "Qwen2_5_VLForConditionalGeneration"),
                    config: k6_config.clone(),
                    tensors,
                    assets: BTreeMap::new(),
                    config_file: None,
                },
                Component {
                    name: "tokenizer".into(),
                    class: ClassRef::new("transformers", "4", "Qwen2_5_VLProcessor"),
                    config: Config::new(),
                    tensors: vec![],
                    assets: tok_assets.clone(),
                    config_file: None,
                },
            ],
            BTreeMap::new(),
        )
        .unwrap();
        let k6_ck = store
            .checkpoint(&store.put_bytes(&k6_header.to_cbor().unwrap()).unwrap())
            .unwrap();

        let k6_plan = GgufMetadataPlan::from_checkpoint_with_options(
            &k6_ck,
            Some("text_encoder"),
            &LoadPlanOptions {
                max_layer: None,
                skip_lm_head: true,
            },
        )
        .expect("build qwen2_5_vl plan for Kandinsky 6.0");

        assert_eq!(k6_plan.architecture(), Some("qwen2"));
        assert_eq!(k6_plan.block_count(), Some(4));
        assert_eq!(kv_get(&k6_plan, "qwen2.context_length"), &GgufValue::Uint32(128_000));
        assert_eq!(kv_get(&k6_plan, "qwen2.embedding_length"), &GgufValue::Uint32(64));
        assert_eq!(kv_get(&k6_plan, "qwen2.feed_forward_length"), &GgufValue::Uint32(128));
        assert_eq!(kv_get(&k6_plan, "qwen2.attention.head_count"), &GgufValue::Uint32(4));
        assert_eq!(kv_get(&k6_plan, "qwen2.attention.head_count_kv"), &GgufValue::Uint32(1));
        assert_eq!(kv_get(&k6_plan, "qwen2.attention.key_length"), &GgufValue::Uint32(16));
        assert_eq!(kv_get(&k6_plan, "qwen2.attention.value_length"), &GgufValue::Uint32(16));
        assert_eq!(kv_get(&k6_plan, "qwen2.attention.layer_norm_rms_epsilon"), &GgufValue::Float32(1e-6));
        assert_eq!(kv_get(&k6_plan, "qwen2.rope.freq_base"), &GgufValue::Float32(1_000_000.0));
        assert_eq!(kv_get(&k6_plan, "qwen2.rope.dimension_count"), &GgufValue::Uint32(16));
        assert_eq!(
            kv_get(&k6_plan, "qwen2.rope.dimension_sections"),
            &GgufValue::Array {
                elem_type: GgufScalarType::Int32,
                values: vec![
                    GgufValue::Int32(16),
                    GgufValue::Int32(24),
                    GgufValue::Int32(24),
                    GgufValue::Int32(0),
                ],
            }
        );
        // `use_sliding_window: false` must NOT emit sliding_window KV.
        assert!(k6_plan.kv.iter().all(|(k, _)| k != "qwen2.attention.sliding_window"));

        // QKV biases and norms promoted to F32; lm_head skipped; vision excluded.
        assert!(k6_plan.tensor("output.weight").is_none());
        assert_eq!(k6_plan.tensor("output_norm.weight").unwrap().ggml_type_name, "f32");
        assert_eq!(k6_plan.tensor("token_embd.weight").unwrap().ggml_type_name, "bf16");
        assert_eq!(k6_plan.tensor("blk.0.attn_q.bias").unwrap().ggml_type_name, "f32");
        assert_eq!(k6_plan.tensor("blk.0.attn_k.bias").unwrap().ggml_type_name, "f32");
        assert_eq!(k6_plan.tensor("blk.0.attn_v.bias").unwrap().ggml_type_name, "f32");
        assert_eq!(k6_plan.tensor("blk.0.attn_output.weight").unwrap().ggml_type_name, "bf16");
        assert!(k6_plan.tensors.iter().all(|t| !is_vision_only_tensor_key(&t.llama_name)));

        // Verify hidden-state extraction targets for Kandinsky 6.0 (`hidden_states[-1]` -> FinalNorm)
        // and Hy-Nomas (`hidden_states[-3]` on 28-layer model = index 26 -> `l_out-25`).
        assert_eq!(crate::engine::HiddenStateTarget::FinalNorm.tensor_name(), "result_norm");
        assert_eq!(
            crate::engine::HiddenStateTarget::from_hf_hidden_state(26),
            crate::engine::HiddenStateTarget::LayerOut(25)
        );

        // 2. Hy-Nomas layout: `Qwen2_5_VLTextModel` (`model_type = "qwen2_5_vl_text"`) with bare
        //    `embed_tokens.weight`, `layers.{i}.*`, `norm.weight`, plus early-exit `max_layer = 2`.
        let mut bare_chunk = Vec::new();
        let mut bare_tensors = Vec::new();
        push_plain_bf16(&mut bare_chunk, &mut bare_tensors, "embed_tokens.weight", vec![16, 64], 0.25);
        for i in 0..4 {
            let p = format!("layers.{i}");
            push_plain_bf16(&mut bare_chunk, &mut bare_tensors, &format!("{p}.input_layernorm.weight"), vec![64], 1.0);
            push_plain_bf16(&mut bare_chunk, &mut bare_tensors, &format!("{p}.self_attn.q_proj.weight"), vec![64, 64], 0.1);
            push_plain_bf16(&mut bare_chunk, &mut bare_tensors, &format!("{p}.self_attn.q_proj.bias"), vec![64], 0.01);
            push_plain_bf16(&mut bare_chunk, &mut bare_tensors, &format!("{p}.self_attn.k_proj.weight"), vec![16, 64], 0.1);
            push_plain_bf16(&mut bare_chunk, &mut bare_tensors, &format!("{p}.self_attn.k_proj.bias"), vec![16], 0.02);
            push_plain_bf16(&mut bare_chunk, &mut bare_tensors, &format!("{p}.self_attn.v_proj.weight"), vec![16, 64], 0.1);
            push_plain_bf16(&mut bare_chunk, &mut bare_tensors, &format!("{p}.self_attn.v_proj.bias"), vec![16], 0.03);
            push_plain_bf16(&mut bare_chunk, &mut bare_tensors, &format!("{p}.self_attn.o_proj.weight"), vec![64, 64], 0.1);
            push_plain_bf16(&mut bare_chunk, &mut bare_tensors, &format!("{p}.post_attention_layernorm.weight"), vec![64], 1.0);
            push_plain_bf16(&mut bare_chunk, &mut bare_tensors, &format!("{p}.mlp.gate_proj.weight"), vec![128, 64], 0.1);
            push_plain_bf16(&mut bare_chunk, &mut bare_tensors, &format!("{p}.mlp.up_proj.weight"), vec![128, 64], 0.1);
            push_plain_bf16(&mut bare_chunk, &mut bare_tensors, &format!("{p}.mlp.down_proj.weight"), vec![64, 128], 0.1);
        }
        push_plain_bf16(&mut bare_chunk, &mut bare_tensors, "norm.weight", vec![64], 1.0);
        let bare_ref = store.put_bytes(&bare_chunk).unwrap();

        let mut bare_cfg = k6_config.clone();
        bare_cfg.insert("architectures".into(), json!(["Qwen2_5_VLTextModel"]));
        bare_cfg.insert("model_type".into(), json!("qwen2_5_vl_text"));

        let bare_header = Header::new(
            vec![bare_ref],
            None,
            vec![
                Component {
                    name: "text_encoder".into(),
                    class: ClassRef::new("transformers", "4", "Qwen2_5_VLTextModel"),
                    config: bare_cfg,
                    tensors: bare_tensors,
                    assets: tok_assets.clone(),
                    config_file: None,
                },
            ],
            BTreeMap::new(),
        )
        .unwrap();
        let bare_ck = store
            .checkpoint(&store.put_bytes(&bare_header.to_cbor().unwrap()).unwrap())
            .unwrap();
        let bare_plan = GgufMetadataPlan::from_checkpoint_with_options(
            &bare_ck,
            Some("text_encoder"),
            &LoadPlanOptions {
                max_layer: Some(2),
                skip_lm_head: true,
            },
        )
        .expect("build qwen2_5_vl_text plan for Hy-Nomas");
        assert_eq!(bare_plan.architecture(), Some("qwen2"));
        assert_eq!(bare_plan.block_count(), Some(2));
        assert!(bare_plan.tensor("token_embd.weight").is_some());
        assert!(bare_plan.tensor("blk.0.attn_q.bias").is_some());
        assert!(bare_plan.tensor("blk.1.ffn_down.weight").is_some());
        assert!(bare_plan.tensor("blk.2.attn_q.weight").is_none());
        assert!(bare_plan.tensor("output_norm.weight").is_some());

        // 3. `model.language_model.*` prefix layout also maps cleanly onto `"qwen2"`.
        let lm_mapped = crate::loader::map_hf_tensor_to_gguf(
            "qwen2",
            "model.language_model.layers.3.self_attn.q_proj.bias",
        )
        .expect("map model.language_model prefix for qwen2");
        assert_eq!(lm_mapped.gguf_name, "blk.3.attn_q.bias");
        let lm_emb = crate::loader::map_hf_tensor_to_gguf(
            "qwen2",
            "model.language_model.embed_tokens.weight",
        )
        .expect("map model.language_model.embed_tokens.weight for qwen2");
        assert_eq!(lm_emb.gguf_name, "token_embd.weight");
    }

    #[test]
    fn think_and_close_think_stay_user_defined_even_when_marked_special() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();

        let mut chunk = Vec::new();
        let mut tensors = Vec::new();
        push_plain_bf16(
            &mut chunk,
            &mut tensors,
            "model.language_model.embed_tokens.weight",
            vec![8, 32],
            0.5,
        );
        push_plain_f32(
            &mut chunk,
            &mut tensors,
            "model.language_model.layers.0.linear_attn.A_log",
            vec![4],
            1.0,
        );
        let chunk_ref = store.put_bytes(&chunk).unwrap();

        // Mark `<think>` and `</think>` with `"special": true` alongside `<|im_end|>`:
        // `<think>` and `</think>` must still be classified `LLAMA_TOKEN_TYPE_USER_DEFINED` so
        // `llama_token_to_piece(..., special = false)` never drops them, while `<|im_end|>`
        // remains `LLAMA_TOKEN_TYPE_CONTROL`.
        let tok_json = serde_json::to_vec(&json!({
            "model": { "vocab": {"a": 0, "b": 1}, "merges": ["a b"] },
            "added_tokens": [
                { "id": 2, "content": "<|im_end|>", "special": true },
                { "id": 3, "content": "<think>", "special": true },
                { "id": 4, "content": "</think>", "special": true }
            ]
        }))
        .unwrap();
        let mut assets = BTreeMap::new();
        assets.insert(
            "processor/tokenizer.json".into(),
            store.put_bytes(&tok_json).unwrap(),
        );

        let mut config = Config::new();
        config.insert(
            "architectures".into(),
            json!(["Qwen3_5ForConditionalGeneration"]),
        );
        config.insert("model_type".into(), json!("qwen3_5"));
        config.insert(
            "text_config".into(),
            json!({
                "hidden_size": 32,
                "intermediate_size": 64,
                "max_position_embeddings": 65536,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "num_hidden_layers": 2,
                "rms_norm_eps": 1e-6,
                "vocab_size": 8,
                "linear_conv_kernel_dim": 4,
                "linear_key_head_dim": 16,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 4,
                "linear_value_head_dim": 16,
                "full_attention_interval": 2,
                "layer_types": ["linear_attention", "full_attention"]
            }),
        );
        let header = Header::new(
            vec![chunk_ref],
            None,
            vec![Component {
                name: "model".into(),
                class: ClassRef::new("transformers", "4", "Qwen3_5ForConditionalGeneration"),
                config,
                tensors,
                assets,
                config_file: None,
            }],
            BTreeMap::new(),
        )
        .unwrap();
        let ck = store
            .checkpoint(&store.put_bytes(&header.to_cbor().unwrap()).unwrap())
            .unwrap();
        let plan = GgufMetadataPlan::from_checkpoint(&ck, Some("model")).expect("qwen35 plan");
        match kv_get(&plan, "tokenizer.ggml.token_type") {
            GgufValue::Array {
                elem_type: GgufScalarType::Int32,
                values,
            } => {
                assert_eq!(values[0], GgufValue::Int32(LLAMA_TOKEN_TYPE_NORMAL));
                assert_eq!(values[2], GgufValue::Int32(LLAMA_TOKEN_TYPE_CONTROL));
                assert_eq!(values[3], GgufValue::Int32(LLAMA_TOKEN_TYPE_USER_DEFINED));
                assert_eq!(values[4], GgufValue::Int32(LLAMA_TOKEN_TYPE_USER_DEFINED));
            }
            other => panic!("unexpected token_type KV: {other:?}"),
        }
    }

    #[test]
    fn synthesizes_qwen35moe_metadata_without_intermediate_size_and_emits_moe_and_ssm_kvs() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();
        let mut chunk = Vec::new();
        let mut tensors = Vec::new();

        // Layer 0 (linear_attention) + Layer 1 (full_attention) + vision + MTP draft tensors.
        push_plain_bf16(&mut chunk, &mut tensors, "model.language_model.embed_tokens.weight", vec![8, 32], 0.5);
        push_plain_bf16(&mut chunk, &mut tensors, "model.language_model.norm.weight", vec![32], 0.0);
        push_plain_f32(&mut chunk, &mut tensors, "model.language_model.layers.0.linear_attn.A_log", vec![4], 1.0);
        push_plain_bf16(&mut chunk, &mut tensors, "model.language_model.layers.0.mlp.gate.weight", vec![8, 32], 0.1);
        push_plain_bf16(&mut chunk, &mut tensors, "model.language_model.layers.0.mlp.experts.gate_up_proj", vec![8, 32, 32], 0.1);
        push_plain_bf16(&mut chunk, &mut tensors, "model.language_model.layers.0.mlp.experts.down_proj", vec![8, 32, 16], 0.1);
        push_plain_bf16(&mut chunk, &mut tensors, "model.language_model.layers.0.mlp.shared_expert_gate.weight", vec![1, 32], 0.25);
        push_plain_bf16(&mut chunk, &mut tensors, "model.language_model.layers.1.self_attn.q_proj.weight", vec![64, 32], 0.25);
        push_plain_bf16(&mut chunk, &mut tensors, "model.visual.blocks.0.attn.qkv.weight", vec![12, 4], 0.1);
        // MTP draft-head tensors must NOT inflate block_count and must be skipped when nextn_predict_layers is absent.
        push_plain_bf16(&mut chunk, &mut tensors, "mtp.layers.5.self_attn.q_proj.weight", vec![64, 32], 0.1);
        push_plain_bf16(&mut chunk, &mut tensors, "model.mtp.fc.weight", vec![32, 64], 0.1);
        let chunk_ref = store.put_bytes(&chunk).unwrap();

        let tok_json = serde_json::to_vec(&json!({
            "model": { "vocab": {"a": 0, "b": 1}, "merges": ["a b"] },
            "pre_tokenizer": { "type": "Split", "pattern": { "Regex": "[\\p{L}\\p{M}]+" } }
        }))
        .unwrap();
        let mut assets = BTreeMap::new();
        assets.insert("processor/tokenizer.json".into(), store.put_bytes(&tok_json).unwrap());

        let mut config = Config::new();
        config.insert(
            "architectures".into(),
            json!(["Qwen3_5MoeForConditionalGeneration"]),
        );
        config.insert("model_type".into(), json!("qwen3_5_moe"));
        // Intentionally omit `intermediate_size` — Qwen3.5-MoE / Qwen3.6 only defines MoE sizes.
        config.insert(
            "text_config".into(),
            json!({
                "model_type": "qwen3_5_moe_text",
                "hidden_size": 32,
                "max_position_embeddings": 262144,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "num_hidden_layers": 4,
                "rms_norm_eps": 1e-6,
                "vocab_size": 8,
                "linear_conv_kernel_dim": 4,
                "linear_key_head_dim": 16,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 4,
                "linear_value_head_dim": 16,
                "full_attention_interval": 4,
                "layer_types": ["linear_attention", "full_attention", "linear_attention", "full_attention"],
                "num_experts": 8,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": 16,
                "shared_expert_intermediate_size": 32
            }),
        );

        let header = Header::new(
            vec![chunk_ref],
            None,
            vec![Component {
                name: "model".into(),
                class: ClassRef::new("transformers", "4", "Qwen3_5MoeForConditionalGeneration"),
                config,
                tensors,
                assets,
                config_file: None,
            }],
            BTreeMap::new(),
        )
        .unwrap();
        let ck = store
            .checkpoint(&store.put_bytes(&header.to_cbor().unwrap()).unwrap())
            .unwrap();

        let plan = GgufMetadataPlan::from_checkpoint(&ck, Some("model")).expect("qwen35moe plan");
        assert_eq!(plan.architecture(), Some("qwen35moe"));
        assert_eq!(plan.block_count(), Some(2));
        // `feed_forward_length` omitted when `intermediate_size` is absent.
        assert!(
            !plan.kv.iter().any(|(k, _)| k == "qwen35moe.feed_forward_length"),
            "qwen35moe should omit feed_forward_length when intermediate_size is absent"
        );
        assert_eq!(kv_get(&plan, "qwen35moe.expert_count"), &GgufValue::Uint32(8));
        assert_eq!(kv_get(&plan, "qwen35moe.expert_used_count"), &GgufValue::Uint32(2));
        assert_eq!(
            kv_get(&plan, "qwen35moe.expert_feed_forward_length"),
            &GgufValue::Uint32(16)
        );
        assert_eq!(
            kv_get(&plan, "qwen35moe.expert_shared_feed_forward_length"),
            &GgufValue::Uint32(32)
        );
        assert_eq!(kv_get(&plan, "qwen35moe.ssm.conv_kernel"), &GgufValue::Uint32(4));
        assert_eq!(kv_get(&plan, "qwen35moe.ssm.state_size"), &GgufValue::Uint32(16));
        assert_eq!(kv_get(&plan, "qwen35moe.ssm.group_count"), &GgufValue::Uint32(2));
        assert_eq!(kv_get(&plan, "qwen35moe.ssm.time_step_rank"), &GgufValue::Uint32(4));
        assert_eq!(kv_get(&plan, "qwen35moe.ssm.inner_size"), &GgufValue::Uint32(64));
        assert_eq!(kv_get(&plan, "qwen35moe.full_attention_interval"), &GgufValue::Uint32(4));
        assert_eq!(kv_get(&plan, "qwen35moe.rope.dimension_count"), &GgufValue::Uint32(2));
        assert_eq!(kv_get(&plan, "tokenizer.ggml.model"), &GgufValue::String("gpt2".into()));
        assert_eq!(kv_get(&plan, "tokenizer.ggml.pre"), &GgufValue::String("qwen35".into()));
        assert_eq!(kv_get(&plan, "tokenizer.ggml.add_bos_token"), &GgufValue::Bool(false));
        assert_eq!(
            kv_get(&plan, "qwen35moe.attention.recurrent_layers"),
            &GgufValue::Array {
                elem_type: GgufScalarType::Bool,
                values: vec![GgufValue::Bool(true), GgufValue::Bool(false)],
            }
        );

        // Verify MoE tensors mapped + F32 router/shared-gate + MTP skipped.
        assert_eq!(
            plan.tensor("blk.0.ffn_gate_up_exps.weight").expect("gate_up_exps").ne,
            vec![32, 32, 8]
        );
        assert_eq!(
            plan.tensor("blk.0.ffn_down_exps.weight").expect("down_exps").ne,
            vec![16, 32, 8]
        );
        let gate_inp = plan.tensor("blk.0.ffn_gate_inp.weight").expect("gate_inp");
        assert_eq!(gate_inp.ggml_type_name, "f32");
        assert_eq!(gate_inp.ne, vec![32, 8]);
        let shexp_gate = plan
            .tensor("blk.0.ffn_gate_inp_shexp.weight")
            .expect("shexp_gate");
        assert_eq!(shexp_gate.ggml_type_name, "f32");
        assert_eq!(shexp_gate.ne, vec![32]);
        assert!(plan.tensor("mtp.layers.5.self_attn.q_proj.weight").is_none());
        assert!(plan.tensor("model.mtp.fc.weight").is_none());
        assert!(plan.tensor("v.blk.0.attn_qkv.weight").is_none());
    }

    #[test]
    fn synthesizes_gemma4_e2b_ple_double_wide_mlp_audio_skip_and_byte_tokens() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();
        let mut chunk = Vec::new();
        let mut tensors = Vec::new();

        // Gemma-4-E2B-it layout: 3 layers (layer 0 SWA, layer 1 full, layer 2 SWA shared-KV with
        // double-wide MLP), Per-Layer Embeddings (`hidden_size_per_layer_input = 8`), plus 0D
        // audio/vision clamp tensors that must be excluded without failing shape validation.
        push_plain_bf16(&mut chunk, &mut tensors, "model.language_model.embed_tokens.weight", vec![10, 32], 0.25);
        push_plain_bf16(&mut chunk, &mut tensors, "model.language_model.embed_tokens_per_layer.weight", vec![10, 24], 0.125);
        push_plain_bf16(&mut chunk, &mut tensors, "model.language_model.per_layer_model_projection.weight", vec![24, 32], 0.125);
        push_plain_bf16(&mut chunk, &mut tensors, "model.language_model.per_layer_projection_norm.weight", vec![8], 1.0);
        push_plain_bf16(&mut chunk, &mut tensors, "model.language_model.norm.weight", vec![32], 1.0);
        for (i, ff) in [(0usize, 64u64), (1usize, 64u64), (2usize, 128u64)] {
            let p = format!("model.language_model.layers.{i}");
            push_plain_bf16(&mut chunk, &mut tensors, &format!("{p}.input_layernorm.weight"), vec![32], 1.0);
            push_plain_bf16(&mut chunk, &mut tensors, &format!("{p}.mlp.gate_proj.weight"), vec![ff, 32], 0.1);
            push_plain_bf16(&mut chunk, &mut tensors, &format!("{p}.per_layer_input_gate.weight"), vec![8, 32], 0.1);
            push_plain_bf16(&mut chunk, &mut tensors, &format!("{p}.per_layer_projection.weight"), vec![32, 8], 0.1);
            push_plain_bf16(&mut chunk, &mut tensors, &format!("{p}.post_per_layer_input_norm.weight"), vec![32], 1.0);
            push_plain_bf16(&mut chunk, &mut tensors, &format!("{p}.layer_scalar"), vec![1], 1.0);
        }
        // Multimodal audio/vision tower tensors including 0D scalar clamp tensors (present in E2B).
        push_plain_bf16(&mut chunk, &mut tensors, "model.audio_tower.layers.11.feed_forward1.ffw_layer_1.input_max", vec![], 1.0);
        push_plain_bf16(&mut chunk, &mut tensors, "model.audio_tower.layers.0.self_attn.q_proj.weight", vec![16, 16], 0.5);
        push_plain_bf16(&mut chunk, &mut tensors, "model.vision_tower.encoder.layers.0.mlp.down_proj.input_min", vec![], -1.0);
        push_plain_bf16(&mut chunk, &mut tensors, "model.embed_audio.embedding_projection.weight", vec![32, 16], 0.5);
        push_plain_bf16(&mut chunk, &mut tensors, "model.embed_vision.embedding_projection.weight", vec![32, 16], 0.5);
        let chunk_ref = store.put_bytes(&chunk).unwrap();

        let tok_json = serde_json::to_vec(&json!({
            "model": {
                "type": "BPE",
                "byte_fallback": true,
                "vocab": {
                    "<pad>": 0,
                    "<eos>": 1,
                    "<bos>": 2,
                    "<0x0A>": 3,
                    "<0xFF>": 4,
                    "<|channel>": 5,
                    "<channel|>": 6,
                    "<turn|>": 7,
                    "▁hello": 8
                },
                "merges": []
            },
            "added_tokens": [
                { "id": 0, "content": "<pad>", "special": true },
                { "id": 1, "content": "<eos>", "special": true },
                { "id": 2, "content": "<bos>", "special": true },
                { "id": 5, "content": "<|channel>", "special": true },
                { "id": 6, "content": "<channel|>", "special": true },
                { "id": 7, "content": "<turn|>", "special": true }
            ]
        }))
        .unwrap();
        let mut assets = BTreeMap::new();
        assets.insert("tokenizer.json".into(), store.put_bytes(&tok_json).unwrap());

        let mut config = Config::new();
        config.insert("architectures".into(), json!(["Gemma4ForConditionalGeneration"]));
        config.insert("model_type".into(), json!("gemma4"));
        config.insert(
            "text_config".into(),
            json!({
                "model_type": "gemma4_text",
                "hidden_size": 32,
                "hidden_size_per_layer_input": 8,
                "intermediate_size": 64,
                "max_position_embeddings": 131072,
                "num_attention_heads": 4,
                "num_key_value_heads": 1,
                "num_global_key_value_heads": null,
                "head_dim": 8,
                "global_head_dim": 16,
                "num_hidden_layers": 3,
                "num_kv_shared_layers": 1,
                "use_double_wide_mlp": true,
                "sliding_window": 512,
                "final_logit_softcapping": 30.0,
                "rms_norm_eps": 1e-6,
                "vocab_size": 10,
                "layer_types": ["sliding_attention", "full_attention", "sliding_attention"],
                "rope_parameters": {
                    "full_attention": {
                        "rope_type": "proportional",
                        "partial_rotary_factor": 0.25,
                        "rope_theta": 1000000.0
                    },
                    "sliding_attention": {
                        "rope_theta": 10000.0,
                        "rope_type": "default"
                    }
                }
            }),
        );
        let header = Header::new(
            vec![chunk_ref],
            None,
            vec![Component {
                name: "model".into(),
                class: ClassRef::new("transformers", "5.5.0.dev0", "Gemma4ForConditionalGeneration"),
                config,
                tensors,
                assets,
                config_file: None,
            }],
            BTreeMap::new(),
        )
        .unwrap();
        let ck = store
            .checkpoint(&store.put_bytes(&header.to_cbor().unwrap()).unwrap())
            .unwrap();
        let plan = GgufMetadataPlan::from_checkpoint(&ck, Some("model"))
            .expect("gemma4-e2b-it plan with PLE + audio_tower skip");

        // Audio and vision tower tensors (including 0D scalars) must be excluded cleanly.
        assert!(plan.tensor("model.audio_tower.layers.11.feed_forward1.ffw_layer_1.input_max").is_none());
        assert!(plan.tensor("model.audio_tower.layers.0.self_attn.q_proj.weight").is_none());
        assert!(plan.tensor("model.vision_tower.encoder.layers.0.mlp.down_proj.input_min").is_none());

        // All 6 Gemma-4 PLE tensors must map to their exact `llama.cpp` `gemma4.cpp` names & shapes.
        assert_eq!(plan.tensor("per_layer_token_embd.weight").expect("ple tok").ne, vec![24, 10]);
        assert_eq!(plan.tensor("per_layer_model_proj.weight").expect("ple proj").ne, vec![32, 24]);
        let ple_norm = plan.tensor("per_layer_proj_norm.weight").expect("ple proj norm");
        assert_eq!(ple_norm.ne, vec![8]);
        assert_eq!(ple_norm.ggml_type_name, "f32");
        assert_eq!(plan.tensor("blk.0.inp_gate.weight").expect("inp_gate").ne, vec![32, 8]);
        assert_eq!(plan.tensor("blk.0.proj.weight").expect("proj").ne, vec![8, 32]);
        let post_norm = plan.tensor("blk.0.post_norm.weight").expect("post_norm");
        assert_eq!(post_norm.ne, vec![32]);
        assert_eq!(post_norm.ggml_type_name, "f32");

        // Double-wide MLP on shared-KV layer + scalar head_count_kv + PLE hparam KVs.
        assert_eq!(
            kv_get(&plan, "gemma4.feed_forward_length"),
            &GgufValue::Array {
                elem_type: GgufScalarType::Uint32,
                values: vec![
                    GgufValue::Uint32(64),
                    GgufValue::Uint32(64),
                    GgufValue::Uint32(128),
                ],
            }
        );
        assert_eq!(kv_get(&plan, "gemma4.attention.head_count_kv"), &GgufValue::Uint32(1));
        assert_eq!(kv_get(&plan, "gemma4.attention.shared_kv_layers"), &GgufValue::Uint32(1));
        assert_eq!(kv_get(&plan, "gemma4.embedding_length_per_layer_input"), &GgufValue::Uint32(8));

        // Byte-fallback tokens `<0xXX>` must be `LLAMA_TOKEN_TYPE_BYTE` (6), visible channel tags
        // `USER_DEFINED` (4), turn delimiter `CONTROL` (3), normal word `NORMAL` (1).
        match kv_get(&plan, "tokenizer.ggml.token_type") {
            GgufValue::Array {
                elem_type: GgufScalarType::Int32,
                values,
            } => {
                assert_eq!(values[3], GgufValue::Int32(LLAMA_TOKEN_TYPE_BYTE));
                assert_eq!(values[4], GgufValue::Int32(LLAMA_TOKEN_TYPE_BYTE));
                assert_eq!(values[5], GgufValue::Int32(LLAMA_TOKEN_TYPE_USER_DEFINED));
                assert_eq!(values[6], GgufValue::Int32(LLAMA_TOKEN_TYPE_USER_DEFINED));
                assert_eq!(values[7], GgufValue::Int32(LLAMA_TOKEN_TYPE_CONTROL));
                assert_eq!(values[8], GgufValue::Int32(LLAMA_TOKEN_TYPE_NORMAL));
                assert_eq!(values[9], GgufValue::Int32(LLAMA_TOKEN_TYPE_UNUSED));
            }
            other => panic!("unexpected token_type KV: {other:?}"),
        }
    }
}

