//! Shared native `strassen-llm` (`Qwen3`, `Qwen3-VL`, `Qwen3.5`) checkpoint inspection,
//! `CheckpointWeightStore` mounting (HF↔GGUF aliases, headless LM-head stripping, retained-layer
//! detection, vision config + preprocessor metadata), and tokenizer loading (`tokenizer.json`,
//! `vocab.json` + `merges.txt`, or embedded GGUF metadata) (`cr-445`).
//!
//! Shared by both [`crate::HostAuthorSession`] (direct on-device `Request::encode_text`) and
//! `cozy-runtime`'s `NativeTeAdapter` (`TextEncoderService` bridge). Strictly `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use std::path::Path;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::Value as Json;
use strassen::author::{
    CheckpointMount, CheckpointWeightStore, GgufMetadata, GgufMountOptions, GgufValue,
    WeightResolver, is_lm_head_key,
};
use strassen::prelude::Lm;
use strassen::tokenizer::{GgufTokenizerMetadata, Tokenizer};
use strassen::{Error, Result};
use strassen_llm::qwen3::{self, Qwen3Config};
use strassen_llm::qwen3_5::{self, Qwen35Config};
use strassen_llm::qwen3_vl::{
    self, DEFAULT_IMAGE_PAD_ID, DEFAULT_VIDEO_PAD_ID, DEFAULT_VIDEO_SAMPLE_FPS,
    DEFAULT_VISION_END_ID, DEFAULT_VISION_START_ID, Qwen3VlConfig, Qwen3VlVisionConfig,
};
use strassen_llm::qwen4::{self, Qwen4Config};
use tensorfs::format::{Body, Component as CozyComponent, Dtype as CozyDtype, config_json};
use tensorfs::store::Checkpoint;
use tensorfs::{ExecLayout, GgmlQuant};

/// Real-GPU-qualified native `strassen-llm` text-encoder & generative LLM architectures (`cr-445`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NativeLlmArch {
    Qwen3,
    Qwen3Vl,
    Qwen35,
    Qwen4,
}

impl NativeLlmArch {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Qwen3 => "qwen3",
            Self::Qwen3Vl => "qwen3_vl",
            Self::Qwen35 => "qwen3_5",
            Self::Qwen4 => "qwen4",
        }
    }

    #[inline]
    pub const fn model(self) -> &'static Lm {
        match self {
            Self::Qwen3 => &qwen3::MODEL,
            Self::Qwen3Vl => &qwen3_vl::MODEL,
            Self::Qwen35 => &qwen3_5::MODEL,
            Self::Qwen4 => &qwen4::MODEL,
        }
    }

    #[inline]
    pub const fn as_detected(self) -> DetectedTeArch {
        match self {
            Self::Qwen3 => DetectedTeArch::Qwen3,
            Self::Qwen3Vl => DetectedTeArch::Qwen3Vl,
            Self::Qwen35 => DetectedTeArch::Qwen35,
            Self::Qwen4 => DetectedTeArch::Qwen4Exp,
        }
    }
}

/// Architecture detected from checkpoint metadata (covers both qualified `strassen-llm` families
/// and recognized-but-unqualified / unsupported families for honest fail-closed diagnostics).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DetectedTeArch {
    Qwen3,
    Qwen25Vl,
    Qwen3Vl,
    Qwen35,
    Mistral3,
    Gemma4,
    Qwen3Moe,
    Qwen3VlMoe,
    Qwen35Moe,
    Qwen4Exp,
}

impl DetectedTeArch {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Qwen3 => "qwen3",
            Self::Qwen25Vl => "qwen25vl",
            Self::Qwen3Vl => "qwen3vl",
            Self::Qwen35 => "qwen35",
            Self::Mistral3 => "mistral3",
            Self::Gemma4 => "gemma4",
            Self::Qwen3Moe => "qwen3moe",
            Self::Qwen3VlMoe => "qwen3vlmoe",
            Self::Qwen35Moe => "qwen35moe",
            Self::Qwen4Exp => "qwen4exp",
        }
    }

    #[inline]
    pub const fn to_native_llm(self) -> Option<NativeLlmArch> {
        match self {
            Self::Qwen3 => Some(NativeLlmArch::Qwen3),
            Self::Qwen3Vl => Some(NativeLlmArch::Qwen3Vl),
            Self::Qwen35 => Some(NativeLlmArch::Qwen35),
            Self::Qwen4Exp => Some(NativeLlmArch::Qwen4),
            _ => None,
        }
    }

    /// Parse a HuggingFace `architectures[]` / `model_type` or GGUF `general.architecture` tag.
    pub fn from_tag(raw: &str) -> Option<Self> {
        let s = raw.trim().to_ascii_lowercase();
        let compact: String = s.chars().filter(|c| c.is_ascii_alphanumeric()).collect();
        match compact.as_str() {
            "qwen4" | "qwen4exp" => Some(Self::Qwen4Exp),
            "qwen35moe" | "qwen36moe" => Some(Self::Qwen35Moe),
            "qwen35" | "qwen36" | "qwen35text" | "qwen35model" | "qwen35forcausallm"
            | "qwen35forconditionalgeneration" => Some(Self::Qwen35),
            "qwen3vlmoe" | "qwen3vlmoeforconditionalgeneration" => Some(Self::Qwen3VlMoe),
            "qwen3vl" | "qwen3vltext" | "qwen3vlmodel" | "qwen3vlforconditionalgeneration" => {
                Some(Self::Qwen3Vl)
            }
            "qwen3moe" | "qwen3moemodel" | "qwen3moeforcausallm" => Some(Self::Qwen3Moe),
            "qwen3" | "qwen3model" | "qwen3forcausallm" => Some(Self::Qwen3),
            "qwen25vl" | "qwen25vltext" | "qwen25vlforconditionalgeneration" => {
                Some(Self::Qwen25Vl)
            }
            "mistral3" | "ministral3" | "mistral3model" => Some(Self::Mistral3),
            "gemma4" | "gemma4unified" | "gemma4forconditionalgeneration" | "gemma4forcausallm" => {
                Some(Self::Gemma4)
            }
            _ => {
                if compact.contains("qwen4") {
                    Some(Self::Qwen4Exp)
                } else if (compact.contains("qwen35") || compact.contains("qwen36"))
                    && compact.contains("moe")
                {
                    Some(Self::Qwen35Moe)
                } else if compact.contains("qwen35") || compact.contains("qwen36") {
                    Some(Self::Qwen35)
                } else if compact.contains("qwen3vl") && compact.contains("moe") {
                    Some(Self::Qwen3VlMoe)
                } else if compact.contains("qwen3vl") {
                    Some(Self::Qwen3Vl)
                } else if compact.contains("qwen3") && compact.contains("moe") {
                    Some(Self::Qwen3Moe)
                } else if compact.starts_with("qwen3") {
                    Some(Self::Qwen3)
                } else if compact.contains("qwen25vl") {
                    Some(Self::Qwen25Vl)
                } else if compact.contains("mistral3") || compact.contains("ministral3") {
                    Some(Self::Mistral3)
                } else if compact.starts_with("gemma4") {
                    Some(Self::Gemma4)
                } else {
                    None
                }
            }
        }
    }

    /// Detect architecture from a parsed HuggingFace `config.json` or GGUF KV JSON document.
    pub fn from_config_json(root: &Json) -> Option<Self> {
        if let Some(arch) = root.get("general.architecture").and_then(Json::as_str) {
            return Self::from_tag(arch);
        }
        if let Some(arches) = root.get("architectures").and_then(Json::as_array) {
            for entry in arches {
                if let Some(tag) = entry.as_str().and_then(Self::from_tag) {
                    return Some(tag);
                }
            }
        }
        if let Some(mt) = root.get("model_type").and_then(Json::as_str)
            && let Some(tag) = Self::from_tag(mt)
        {
            return Some(tag);
        }
        if let Some(tc_mt) = root
            .get("text_config")
            .and_then(|tc| tc.get("model_type"))
            .and_then(Json::as_str)
            && let Some(tag) = Self::from_tag(tc_mt)
        {
            return Some(tag);
        }
        None
    }
}

/// Summary returned after mounting a native `strassen-llm` text encoder into a
/// [`CheckpointWeightStore`] slot.
#[derive(Clone)]
pub struct MountedNativeLlm {
    pub arch: NativeLlmArch,
    pub model: &'static Lm,
    pub config_json: Json,
    pub tokenizer: Tokenizer,
    pub declared_layers: usize,
    pub retained_layers: usize,
    pub hidden_size: usize,
    pub has_vision: bool,
    pub has_output_norm: bool,
    pub uses_gguf_keys: bool,
    pub approx_weight_bytes: u64,
}

impl std::fmt::Debug for MountedNativeLlm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MountedNativeLlm")
            .field("arch", &self.arch)
            .field("declared_layers", &self.declared_layers)
            .field("retained_layers", &self.retained_layers)
            .field("hidden_size", &self.hidden_size)
            .field("has_vision", &self.has_vision)
            .field("has_output_norm", &self.has_output_norm)
            .field("uses_gguf_keys", &self.uses_gguf_keys)
            .field("approx_weight_bytes", &self.approx_weight_bytes)
            .finish()
    }
}

impl MountedNativeLlm {
    /// Return a slot-config JSON value clamped to `depth` layers (`1..=self.retained_layers`) so
    /// early-exit requests (`FLUX.3 Klein` `max_layer = 32`, `MiniMax-H3` `max_layer = 50`) only
    /// record, stage, and execute layers `0..depth`.
    pub fn config_json_for_depth(&self, depth: usize) -> Json {
        let clamped = depth.clamp(1, self.retained_layers.max(1));
        if clamped == self.retained_layers {
            return self.config_json.clone();
        }
        let mut val = self.config_json.clone();
        if let Some(obj) = val.as_object_mut() {
            match self.arch {
                NativeLlmArch::Qwen3 | NativeLlmArch::Qwen3Vl => {
                    obj.insert("layers".into(), Json::from(clamped));
                }
                NativeLlmArch::Qwen35 | NativeLlmArch::Qwen4 => {
                    obj.insert("trunk_layers".into(), Json::from(clamped));
                    if let Some(arr) = obj.get_mut("layer_is_recurrent").and_then(Json::as_array_mut)
                        && arr.len() > clamped
                    {
                        arr.truncate(clamped);
                    }
                }
            }
        }
        val
    }
}

/// Select the text-encoder / LLM component inside a TensorFS [`Checkpoint`].
pub fn select_llm_component<'a>(
    ckpt: &'a Checkpoint,
    requested: Option<&str>,
) -> Result<&'a CozyComponent> {
    let header = ckpt.header();
    if let Some(name) = requested.map(str::trim).filter(|s| !s.is_empty()) {
        return header.component(name).ok_or_else(|| {
            Error::Unsupported(format!(
                "cozytensors checkpoint missing requested TE component {name:?}"
            ))
        });
    }
    header
        .components()
        .iter()
        .find(|c| {
            c.tensors.iter().any(|t| {
                matches!(
                    t.key.as_str(),
                    "token_embd.weight"
                        | "model.embed_tokens.weight"
                        | "model.language_model.embed_tokens.weight"
                        | "language_model.model.embed_tokens.weight"
                        | "text_encoder.model.embed_tokens.weight"
                )
            })
        })
        .or_else(|| {
            header.components().iter().find(|c| {
                let n = c.name.to_ascii_lowercase();
                n.contains("text_encoder")
                    || n.contains("llm")
                    || n.contains("language")
                    || n == "model"
            })
        })
        .or_else(|| header.components().first())
        .ok_or_else(|| Error::Unsupported("cozytensors checkpoint contains 0 components".into()))
}

/// Check whether `ckpt` / `component` stores any non-LM-head tensor using GGML block quantization.
pub fn cozytensors_uses_ggml_encoding(ckpt: &Checkpoint, component: Option<&str>) -> bool {
    let Ok(comp) = select_llm_component(ckpt, component) else {
        return false;
    };
    comp.tensors.iter().any(|t| {
        if is_lm_head_key(&t.key) {
            return false;
        }
        matches!(
            &t.body,
            Body::Encoded { .. }
                if matches!(ExecLayout::validate_canonical(t), Ok(ExecLayout::Ggml(_)))
        )
    })
}

fn validate_cozytensors_component_encodings(comp: &CozyComponent, headless: bool) -> Result<()> {
    for t in &comp.tensors {
        if headless && is_lm_head_key(&t.key) {
            continue;
        }
        match &t.body {
            Body::Data(_) => match t.dtype {
                CozyDtype::F8_E4M3 | CozyDtype::F8_E5M2 | CozyDtype::I8 => {
                    return Err(Error::Unsupported(format!(
                        "cozytensors tensor '{}' has unencoded quantized dtype {:?}",
                        t.key, t.dtype
                    )));
                }
                _ => {}
            },
            Body::Encoded { encoding, .. } => {
                let layout = ExecLayout::validate_canonical(t).map_err(|e| {
                    Error::Unsupported(format!(
                        "cozytensors tensor '{}' failed ExecLayout validation: {e}",
                        t.key
                    ))
                })?;
                match layout {
                    ExecLayout::Int8ConvRot
                    | ExecLayout::Fp8Rowwise
                    | ExecLayout::Nvfp4
                    | ExecLayout::Ggml(
                        GgmlQuant::Q8_0
                            | GgmlQuant::Q5_0
                            | GgmlQuant::Q5_1
                            | GgmlQuant::Q4K
                            | GgmlQuant::Q5K
                            | GgmlQuant::Q6K,
                    ) => {}
                    other => {
                        return Err(Error::Unsupported(format!(
                            "cozytensors tensor '{}' uses encoded layout {:?} ({}) which has no native strassen-llm exec kernel",
                            t.key, other, encoding.scheme
                        )));
                    }
                }
            }
        }
    }
    Ok(())
}

/// Flatten TensorFS v3 GGUF metadata JSON (`{"version": 3, "kv": [[key, type_tag, value], ...]}`)
/// into a flat `{ key: value }` JSON map, unwrapping typed GGUF array payloads
/// `["array", [elem_type, items]]` -> `items`. Already-flat JSON objects pass through unchanged.
fn normalize_gguf_kv_json(val: Json) -> Json {
    let Json::Object(mut obj) = val else {
        return val;
    };
    let Some(Json::Array(kv_entries)) = obj.get("kv") else {
        return Json::Object(obj);
    };
    let mut flat = serde_json::Map::with_capacity(kv_entries.len());
    for entry in kv_entries {
        let Some(tuple) = entry.as_array() else {
            continue;
        };
        if tuple.len() < 3 {
            continue;
        }
        let Some(key) = tuple[0].as_str() else {
            continue;
        };
        let ty = tuple[1].as_str().unwrap_or("");
        let raw_val = &tuple[2];
        let unpacked = if ty == "array"
            && let Some(arr_pair) = raw_val.as_array()
            && arr_pair.len() == 2
            && arr_pair[0].is_string()
            && arr_pair[1].is_array()
        {
            arr_pair[1].clone()
        } else {
            raw_val.clone()
        };
        flat.insert(key.to_owned(), unpacked);
    }
    if flat.is_empty() {
        return Json::Object(obj);
    }
    // Preserve any non-envelope top-level fields if present alongside `kv`.
    obj.remove("kv");
    for (k, v) in obj {
        flat.entry(k).or_insert(v);
    }
    Json::Object(flat)
}

/// Resolve raw JSON config document (HF `config.json`, component config metadata, or GGUF KV JSON)
/// from a TensorFS `.cozytensors` checkpoint without reading any weight tensors.
fn resolve_cozytensors_raw_config(ckpt: &Checkpoint, comp: &CozyComponent) -> Result<Json> {
    let direct_bytes = if let Ok(bytes) = ckpt.asset(&comp.name, "config.json") {
        Some(bytes)
    } else if comp.config_name() != "config.json"
        && let Ok(bytes) = ckpt.asset(&comp.name, comp.config_name())
    {
        Some(bytes)
    } else {
        None
    };
    if let Some(bytes) = direct_bytes {
        let val: Json = serde_json::from_slice(&bytes)
            .map_err(|e| Error::Config(format!("invalid component config.json: {e}")))?;
        return Ok(normalize_gguf_kv_json(val));
    }

    if !comp.config.is_empty() {
        let cfg_bytes = config_json(&comp.config);
        if let Ok(val) = serde_json::from_slice::<Json>(&cfg_bytes) {
            let val = normalize_gguf_kv_json(val);
            if DetectedTeArch::from_config_json(&val).is_some() {
                return Ok(val);
            }
        }
    }

    for asset_name in comp.assets.keys() {
        let lower = asset_name.to_ascii_lowercase();
        let is_gguf_json = matches!(
            lower.as_str(),
            "gguf_kv.json" | "gguf_metadata.json" | "metadata.json"
        ) || (lower.contains("gguf") && lower.ends_with(".json"));
        if is_gguf_json
            && let Ok(bytes) = ckpt.asset(&comp.name, asset_name)
            && let Ok(val) = serde_json::from_slice::<Json>(&bytes)
        {
            return Ok(normalize_gguf_kv_json(val));
        }
    }

    Err(Error::Unsupported(format!(
        "cozytensors component {:?} has no supported HF config.json or GGUF KV metadata",
        comp.name
    )))
}

/// Metadata-only architecture probe for a TensorFS `.cozytensors` checkpoint (zero weight reads,
/// zero GPU allocations).
pub fn inspect_cozytensors_te_arch(
    ckpt: &Checkpoint,
    component: Option<&str>,
) -> Result<DetectedTeArch> {
    let comp = select_llm_component(ckpt, component)?;
    if comp.tensors.is_empty() {
        return Err(Error::Unsupported(format!(
            "cozytensors component {:?} has 0 tensors (opaque bundled asset; no native loader)",
            comp.name
        )));
    }
    let raw_cfg = resolve_cozytensors_raw_config(ckpt, comp)?;
    let arch = DetectedTeArch::from_config_json(&raw_cfg).ok_or_else(|| {
        Error::Unsupported(format!(
            "cozytensors component {:?} config does not identify a supported LLM architecture",
            comp.name
        ))
    })?;
    // For architectures eligible for native execution, also verify tensor encodings upfront so
    // `check_te_binding_servable` refuses unsupported quantized formats honestly at Load.
    if arch.to_native_llm().is_some() {
        validate_cozytensors_component_encodings(comp, true)?;
    }
    Ok(arch)
}

/// Metadata-only architecture + encoding probe for a generative TensorFS `.cozytensors` LLM/VLM
/// checkpoint (validates LM-head encodings as well as trunk/vision layers; zero weight reads).
pub fn inspect_cozytensors_llm_arch(
    ckpt: &Checkpoint,
    component: Option<&str>,
) -> Result<DetectedTeArch> {
    let comp = select_llm_component(ckpt, component)?;
    if comp.tensors.is_empty() {
        return Err(Error::Unsupported(format!(
            "cozytensors component {:?} has 0 tensors (opaque bundled asset; no native loader)",
            comp.name
        )));
    }
    let raw_cfg = resolve_cozytensors_raw_config(ckpt, comp)?;
    let arch = DetectedTeArch::from_config_json(&raw_cfg).ok_or_else(|| {
        Error::Unsupported(format!(
            "cozytensors component {:?} config does not identify a supported LLM architecture",
            comp.name
        ))
    })?;
    if arch.to_native_llm().is_some() {
        validate_cozytensors_component_encodings(comp, false)?;
    }
    Ok(arch)
}

/// Metadata-only architecture probe for a standalone `.gguf` file (zero tensor I/O / zero GPU).
pub fn inspect_gguf_te_arch(gguf_path: &Path) -> Result<DetectedTeArch> {
    let meta = GgufMetadata::from_file(gguf_path)
        .map_err(|e| Error::Unsupported(format!("inspect GGUF '{}': {e}", gguf_path.display())))?;
    if meta.architecture.trim().is_empty() {
        return Err(Error::Unsupported(format!(
            "GGUF '{}' metadata missing `general.architecture`",
            gguf_path.display()
        )));
    }
    DetectedTeArch::from_tag(&meta.architecture).ok_or_else(|| {
        Error::Unsupported(format!(
            "GGUF architecture {:?} is not supported by native strassen-llm text encoder",
            meta.architecture
        ))
    })
}

/// Build an HF-compatible config JSON payload from a GGUF-KV JSON map (when a `.cozytensors`
/// checkpoint embeds GGUF KV metadata instead of HF `config.json`).
fn gguf_kv_json_to_hf_json(raw: &Json) -> Result<Json> {
    let Some(obj) = raw.as_object() else {
        return Err(Error::Unsupported("GGUF KV metadata is not a JSON object".into()));
    };
    let arch = obj
        .get("general.architecture")
        .and_then(Json::as_str)
        .unwrap_or("");
    let get_u64 = |suffix: &str| -> Option<u64> {
        obj.get(&format!("{arch}.{suffix}"))
            .and_then(|v| v.as_u64().or_else(|| v.as_i64().and_then(|i| u64::try_from(i).ok())))
    };
    let get_u64_or_first_pos = |suffix: &str| -> Option<u64> {
        obj.get(&format!("{arch}.{suffix}")).and_then(|v| {
            v.as_u64()
                .or_else(|| v.as_i64().and_then(|i| u64::try_from(i).ok()))
                .or_else(|| {
                    v.as_array().and_then(|arr| {
                        arr.iter()
                            .filter_map(|e| {
                                e.as_u64()
                                    .or_else(|| e.as_i64().and_then(|i| u64::try_from(i).ok()))
                            })
                            .find(|&n| n > 0)
                    })
                })
        })
    };
    let get_f64 = |suffix: &str| -> Option<f64> {
        obj.get(&format!("{arch}.{suffix}")).and_then(Json::as_f64)
    };
    let mut out = serde_json::Map::new();
    out.insert("cozy_gguf_canonical".into(), Json::Bool(true));
    out.insert("model_type".into(), Json::String(arch.to_owned()));
    if let Some(v) = get_u64("block_count") {
        out.insert("num_hidden_layers".into(), Json::from(v));
    }
    if let Some(v) = get_u64("embedding_length") {
        out.insert("hidden_size".into(), Json::from(v));
    }
    if let Some(v) = get_u64("attention.head_count") {
        out.insert("num_attention_heads".into(), Json::from(v));
    }
    if let Some(v) = get_u64_or_first_pos("attention.head_count_kv")
        .or_else(|| get_u64("attention.head_count"))
    {
        out.insert("num_key_value_heads".into(), Json::from(v));
    }
    if let Some(v) = get_u64("attention.key_length") {
        out.insert("head_dim".into(), Json::from(v));
    }
    if let Some(v) = get_u64_or_first_pos("feed_forward_length") {
        out.insert("intermediate_size".into(), Json::from(v));
    }
    if let Some(v) = get_u64("context_length") {
        out.insert("max_position_embeddings".into(), Json::from(v));
    }
    let vocab = obj
        .get("tokenizer.ggml.tokens")
        .and_then(Json::as_array)
        .map(|a| a.len() as u64)
        .or_else(|| get_u64("vocab_size"));
    if let Some(v) = vocab {
        out.insert("vocab_size".into(), Json::from(v));
    }
    if let Some(v) = get_f64("attention.layer_norm_rms_epsilon") {
        out.insert("rms_norm_eps".into(), Json::from(v));
    }
    if let Some(v) = get_f64("rope.freq_base") {
        out.insert("rope_theta".into(), Json::from(v));
    }
    if let Some(sections) = obj.get(&format!("{arch}.rope.dimension_sections")) {
        out.insert(
            "rope_scaling".into(),
            serde_json::json!({ "mrope_section": sections }),
        );
    }
    if let Some(v) = get_u64("full_attention_interval") {
        out.insert("full_attention_interval".into(), Json::from(v));
    }
    if let Some(v) = get_u64("ssm.conv_kernel") {
        out.insert("linear_conv_kernel_dim".into(), Json::from(v));
    }
    if let Some(v) = get_u64("ssm.group_count") {
        out.insert("linear_num_key_heads".into(), Json::from(v));
    }
    if let Some(v) = get_u64("ssm.time_step_rank") {
        out.insert("linear_num_value_heads".into(), Json::from(v));
    }
    if let Some(v) = get_u64("ssm.state_size") {
        out.insert("linear_key_head_dim".into(), Json::from(v));
    }
    if let Some(rot_dim) = get_u64("rope.dimension_count")
        && let Some(hd) = get_u64("attention.key_length")
        && hd > 0
    {
        out.insert(
            "partial_rotary_factor".into(),
            Json::from((rot_dim as f64) / (hd as f64)),
        );
        out.insert("partial_rotary_dim".into(), Json::from(rot_dim));
    }
    // MoE + Hyper-Connections + QSA + PLE fields (Qwen4Exp `qwen4exp.*`).
    if let Some(v) = get_u64("expert_count") {
        out.insert("num_experts".into(), Json::from(v));
    }
    if let Some(v) = get_u64("expert_used_count") {
        out.insert("num_experts_per_tok".into(), Json::from(v));
    }
    if let Some(v) = get_u64_or_first_pos("expert_feed_forward_length") {
        out.insert("moe_intermediate_size".into(), Json::from(v));
    }
    if let Some(v) = get_u64("expert_shared_feed_forward_length") {
        out.insert("shared_expert_intermediate_size".into(), Json::from(v));
    }
    if let Some(v) = get_u64("hyper_connection.count") {
        out.insert("hc_count".into(), Json::from(v));
    }
    if let Some(v) = get_u64("hyper_connection.low_rank")
        .or_else(|| get_u64("hyper_connection.lowrank"))
    {
        out.insert("hc_lowrank".into(), Json::from(v));
    }
    let expected_layers = out
        .get("num_hidden_layers")
        .and_then(Json::as_u64)
        .and_then(|v| usize::try_from(v).ok());
    let compress_kpool = obj
        .get(&format!("{arch}.attention.compress_ratios"))
        .and_then(Json::as_array)
        .map(|arr| {
            let mut kpool: Option<u64> = None;
            let mut rec = Vec::with_capacity(arr.len());
            for v in arr {
                let r = v.as_u64().unwrap_or(0);
                rec.push(Json::Bool(r == 0));
                if r > 0 && kpool.is_none() {
                    kpool = Some(r);
                }
            }
            if !rec.is_empty() && expected_layers.is_none_or(|n| rec.len() == n) {
                out.insert("layer_is_recurrent".into(), Json::Array(rec));
            }
            kpool
        })
        .flatten();
    if compress_kpool.is_some()
        || get_u64("attention.indexer.head_count").is_some()
        || get_u64("attention.indexer.top_k").is_some()
    {
        let mut qsa = serde_json::Map::new();
        if let Some(v) = get_u64("attention.indexer.head_count") {
            qsa.insert("indexer_heads".into(), Json::from(v));
        }
        if let Some(v) = get_u64("attention.indexer.key_length") {
            qsa.insert("indexer_dim".into(), Json::from(v));
        }
        if let Some(v) = compress_kpool.or_else(|| get_u64("qsa.pool_size")) {
            qsa.insert("kpool".into(), Json::from(v));
        }
        if let Some(v) = get_u64("attention.indexer.top_k") {
            qsa.insert("top_k_tokens".into(), Json::from(v));
        }
        if let Some(v) = get_u64("attention.indexer.rotary_dim")
            .or_else(|| get_u64("rope.dimension_count"))
        {
            qsa.insert("rotary_dim".into(), Json::from(v));
        }
        out.insert("qsa".into(), Json::Object(qsa));
    }
    if obj.contains_key(&format!("{arch}.ple.layers"))
        || obj.contains_key(&format!("{arch}.ple.layer_multipliers"))
    {
        let mut ple = serde_json::Map::new();
        if let Some(v) = obj.get(&format!("{arch}.ple.layers")) {
            ple.insert("layers".into(), v.clone());
        }
        if let Some(v) = get_u64("ple.ngram_size") {
            ple.insert("ngram_size".into(), Json::from(v));
        }
        if let Some(v) = get_u64("ple.heads_per_ngram") {
            ple.insert("heads_per_ngram".into(), Json::from(v));
        }
        if let Some(v) = get_u64("embedding_length_per_layer_input")
            .or_else(|| get_u64("ple.embd_dim"))
        {
            ple.insert("embd_dim".into(), Json::from(v));
        }
        if let Some(v) = get_u64("ple.conv_kernel") {
            ple.insert("conv_kernel".into(), Json::from(v));
        }
        if let Some(v) = get_u64("ple.eos_token_id")
            .or_else(|| obj.get("tokenizer.ggml.eos_token_id").and_then(Json::as_u64))
        {
            ple.insert("eos_token_id".into(), Json::from(v));
        }
        if let Some(v) = get_u64("ple.image_token_id") {
            ple.insert("image_token_id".into(), Json::from(v));
        }
        if let Some(v) = obj.get(&format!("{arch}.ple.layer_multipliers")) {
            ple.insert("layer_multipliers".into(), v.clone());
        }
        if let Some(v) = obj.get(&format!("{arch}.ple.head_offsets")) {
            ple.insert("head_offsets".into(), v.clone());
        }
        if let Some(v) = obj.get(&format!("{arch}.ple.head_vocab_sizes")) {
            ple.insert("head_vocab_sizes".into(), v.clone());
        }
        out.insert("ple".into(), Json::Object(ple));
    }
    Ok(Json::Object(out))
}

fn unwrap_preprocessor_json_object(mut map: serde_json::Map<String, Json>) -> serde_json::Map<String, Json> {
    for nested_key in ["image_processor", "media_proc_cfg"] {
        if let Some(Json::Object(nested)) = map.remove(nested_key) {
            for (k, v) in nested {
                map.entry(k).or_insert(v);
            }
        }
    }
    map
}

fn load_preprocessor_map_from_component(
    ckpt: &Checkpoint,
    comp: &CozyComponent,
) -> Option<serde_json::Map<String, Json>> {
    if let Some(obj) = comp
        .config
        .get("preprocessor_config")
        .and_then(Json::as_object)
    {
        return Some(unwrap_preprocessor_json_object(obj.clone()));
    }
    let suffix_matches = |key: &str, filename: &str| {
        key == filename
            || key
                .strip_suffix(filename)
                .is_some_and(|prefix| prefix.ends_with('/'))
    };
    for filename in ["preprocessor_config.json", "processor_config.json"] {
        if comp.assets.contains_key(filename)
            && let Ok(bytes) = ckpt.asset(&comp.name, filename)
            && let Ok(Json::Object(map)) = serde_json::from_slice::<Json>(&bytes)
        {
            return Some(unwrap_preprocessor_json_object(map));
        }
        for key in comp.assets.keys() {
            if key != filename
                && suffix_matches(key.as_str(), filename)
                && let Ok(bytes) = ckpt.asset(&comp.name, key.as_str())
                && let Ok(Json::Object(map)) = serde_json::from_slice::<Json>(&bytes)
            {
                return Some(unwrap_preprocessor_json_object(map));
            }
        }
    }
    if !comp.config.is_empty()
        && (matches!(
            comp.config_name(),
            "preprocessor_config.json" | "processor_config.json"
        ) || comp.config.contains_key("min_pixels")
            || comp.config.contains_key("max_pixels")
            || comp.config.contains_key("image_processor")
            || comp.config.contains_key("media_proc_cfg")
            || comp.config.contains_key("size"))
        && let Ok(Json::Object(map)) = serde_json::from_slice::<Json>(&config_json(&comp.config))
    {
        return Some(unwrap_preprocessor_json_object(map));
    }
    None
}

fn apply_qwen3vl_preprocessor_overrides(
    ckpt: &Checkpoint,
    comp: &CozyComponent,
    vision: &mut Qwen3VlVisionConfig,
) {
    let scoped_processor = format!("{}_processor", comp.name);
    let has_scoped = ckpt.header().component(&scoped_processor).is_some();
    let obj = load_preprocessor_map_from_component(ckpt, comp)
        .or_else(|| {
            ckpt.header()
                .component(&scoped_processor)
                .and_then(|p| load_preprocessor_map_from_component(ckpt, p))
        })
        .or_else(|| {
            (!has_scoped)
                .then(|| ckpt.header().component("processor"))
                .flatten()
                .and_then(|p| load_preprocessor_map_from_component(ckpt, p))
        });
    let Some(obj) = obj else {
        return;
    };
    let min_px = obj
        .get("min_pixels")
        .and_then(Json::as_u64)
        .or_else(|| obj.get("size").and_then(|s| s.get("shortest_edge")).and_then(Json::as_u64));
    let max_px = obj
        .get("max_pixels")
        .and_then(Json::as_u64)
        .or_else(|| obj.get("size").and_then(|s| s.get("longest_edge")).and_then(Json::as_u64));
    if let (Some(lo), Some(hi)) = (min_px, max_px)
        && lo > 0
        && hi >= lo
    {
        vision.min_pixels = lo;
        vision.max_pixels = hi;
    } else if let Some(lo) = min_px
        && lo > 0
        && lo <= vision.max_pixels
    {
        vision.min_pixels = lo;
    } else if let Some(hi) = max_px
        && hi >= vision.min_pixels
    {
        vision.max_pixels = hi;
    }
    if let Some(arr) = obj.get("image_mean").and_then(Json::as_array)
        && arr.len() == 3
        && let (Some(a), Some(b), Some(c)) = (arr[0].as_f64(), arr[1].as_f64(), arr[2].as_f64())
    {
        vision.image_mean = [a as f32, b as f32, c as f32];
    }
    if let Some(arr) = obj.get("image_std").and_then(Json::as_array)
        && arr.len() == 3
        && let (Some(a), Some(b), Some(c)) = (arr[0].as_f64(), arr[1].as_f64(), arr[2].as_f64())
    {
        vision.image_std = [a as f32, b as f32, c as f32];
    }
}

/// Prioritized component list for resolving an LLM's tokenizer assets without accidentally picking
/// up a secondary non-LLM tokenizer (such as Anima's `t5_tokenizer`) or a sibling component's
/// processor (such as `prunaai/p-h3-image`'s `text_encoder` `processor` when loading
/// `prompt_upsampler` with `prompt_upsampler_processor`).
fn prioritized_tokenizer_components<'a>(
    ckpt: &'a Checkpoint,
    primary_comp: &'a CozyComponent,
) -> Vec<&'a CozyComponent> {
    let mut out = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    let mut push = |c: &'a CozyComponent| {
        if seen.insert(c.name.as_str()) {
            out.push(c);
        }
    };
    push(primary_comp);
    let comps = ckpt.header().components();
    let scoped_processor = format!("{}_processor", primary_comp.name);
    let scoped_tokenizer = format!("{}_tokenizer", primary_comp.name);
    for scoped in [scoped_processor.as_str(), scoped_tokenizer.as_str()] {
        if let Some(c) = comps.iter().find(|c| c.name == scoped) {
            push(c);
        }
    }
    for preferred in ["tokenizer", "processor", "tokenizer_config"] {
        if let Some(c) = comps.iter().find(|c| c.name == preferred) {
            push(c);
        }
    }
    for c in comps {
        let name_lc = c.name.to_ascii_lowercase();
        let class_lc = c.class.name.to_ascii_lowercase();
        if (class_lc.contains("qwen") || class_lc.contains("gpt"))
            && !name_lc.contains("t5")
            && name_lc != "tokenizer_2"
        {
            push(c);
        }
    }
    for c in comps {
        let name_lc = c.name.to_ascii_lowercase();
        if !name_lc.contains("t5") && name_lc != "tokenizer_2" {
            push(c);
        }
    }
    out
}

fn find_asset_in_components(
    ckpt: &Checkpoint,
    comps: &[&CozyComponent],
    candidates: &[&str],
) -> Option<Vec<u8>> {
    for c in comps {
        for &name in candidates {
            if let Ok(bytes) = ckpt.asset(&c.name, name) {
                return Some(bytes);
            }
        }
    }
    None
}

fn load_cozytensors_llm_tokenizer(
    ckpt: &Checkpoint,
    comp: &CozyComponent,
    raw_cfg: &Json,
) -> Result<Tokenizer> {
    let comps = prioritized_tokenizer_components(ckpt, comp);
    let tok_cfg_bytes = find_asset_in_components(
        ckpt,
        &comps,
        &["tokenizer_config.json", "processor/tokenizer_config.json"],
    )
    .or_else(|| {
        comps.iter().find_map(|c| {
            (!c.config.is_empty()
                && (c.config_name() == "tokenizer_config.json"
                    || c.config.contains_key("tokenizer_class")
                    || c.config.contains_key("added_tokens_decoder")
                    || c.config.contains_key("chat_template")))
            .then(|| config_json(&c.config))
        })
    });
    let chat_template_bytes = find_asset_in_components(
        ckpt,
        &comps,
        &[
            "chat_template.jinja",
            "processor/chat_template.jinja",
            "chat_template.json",
            "processor/chat_template.json",
        ],
    );

    let apply_extras = |mut tok: Tokenizer| -> Result<Tokenizer> {
        if let Some(ref cfg_bytes) = tok_cfg_bytes {
            tok = tok.with_hf_tokenizer_config_json(cfg_bytes)?;
        }
        if tok.chat_template().is_none()
            && let Some(ref ct_bytes) = chat_template_bytes
            && let Ok(ct_str) = std::str::from_utf8(ct_bytes)
        {
            if let Ok(val) = serde_json::from_str::<Json>(ct_str)
                && let Some(s) = val.get("chat_template").and_then(Json::as_str)
                && !s.trim().is_empty()
            {
                tok = tok.with_chat_template(s);
            } else if !ct_str.trim().is_empty() {
                tok = tok.with_chat_template(ct_str);
            }
        }
        Ok(tok)
    };

    // 1. Primary path: HuggingFace `tokenizer.json`
    if let Some(tok_bytes) = find_asset_in_components(
        ckpt,
        &comps,
        &["tokenizer.json", "processor/tokenizer.json"],
    ) {
        let tok = Tokenizer::from_hf_tokenizer_json(&tok_bytes)?;
        return apply_extras(tok);
    }

    // 2. Fallback path: HuggingFace `vocab.json` + `merges.txt` (e.g. MiniMax-H3 Qwen3-VL-32B!)
    if let (Some(vocab_bytes), Some(merges_bytes)) = (
        find_asset_in_components(ckpt, &comps, &["vocab.json", "processor/vocab.json"]),
        find_asset_in_components(ckpt, &comps, &["merges.txt", "processor/merges.txt"]),
    ) {
        let tok = Tokenizer::from_hf_vocab_and_merges(
            &vocab_bytes,
            &merges_bytes,
            tok_cfg_bytes.as_deref(),
        )?;
        return apply_extras(tok);
    }

    // 3. Fallback path: GGUF KV JSON embedded tokenizer arrays
    if let Some(tokens_arr) = raw_cfg.get("tokenizer.ggml.tokens").and_then(Json::as_array) {
        let tokens: Vec<String> = tokens_arr
            .iter()
            .filter_map(|v| v.as_str().map(str::to_owned))
            .collect();
        if !tokens.is_empty() {
            let merges: Vec<String> = raw_cfg
                .get("tokenizer.ggml.merges")
                .and_then(Json::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(|v| v.as_str().map(str::to_owned))
                        .collect()
                })
                .unwrap_or_default();
            let token_types: Vec<i32> = raw_cfg
                .get("tokenizer.ggml.token_type")
                .and_then(Json::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(|v| v.as_i64().map(|x| x as i32))
                        .collect()
                })
                .unwrap_or_default();
            let meta = GgufTokenizerMetadata {
                model: raw_cfg
                    .get("tokenizer.ggml.model")
                    .and_then(Json::as_str)
                    .unwrap_or("gpt2")
                    .to_owned(),
                pre: raw_cfg
                    .get("tokenizer.ggml.pre")
                    .and_then(Json::as_str)
                    .map(str::to_owned),
                tokens,
                merges,
                token_types,
                scores: Vec::new(),
                bos_token_id: raw_cfg
                    .get("tokenizer.ggml.bos_token_id")
                    .and_then(Json::as_u64)
                    .map(|v| v as u32),
                eos_token_id: raw_cfg
                    .get("tokenizer.ggml.eos_token_id")
                    .and_then(Json::as_u64)
                    .map(|v| v as u32),
                eot_token_id: raw_cfg
                    .get("tokenizer.ggml.eot_token_id")
                    .and_then(Json::as_u64)
                    .map(|v| v as u32),
                pad_token_id: raw_cfg
                    .get("tokenizer.ggml.padding_token_id")
                    .and_then(Json::as_u64)
                    .map(|v| v as u32),
                unk_token_id: raw_cfg
                    .get("tokenizer.ggml.unknown_token_id")
                    .and_then(Json::as_u64)
                    .map(|v| v as u32),
                add_bos_token: raw_cfg
                    .get("tokenizer.ggml.add_bos_token")
                    .and_then(Json::as_bool),
                add_eos_token: raw_cfg
                    .get("tokenizer.ggml.add_eos_token")
                    .and_then(Json::as_bool),
                add_space_prefix: raw_cfg
                    .get("tokenizer.ggml.add_space_prefix")
                    .and_then(Json::as_bool),
                chat_template: raw_cfg
                    .get("tokenizer.chat_template")
                    .and_then(Json::as_str)
                    .map(str::to_owned),
            };
            let tok = Tokenizer::from_gguf_metadata(&meta)?;
            return apply_extras(tok);
        }
    }

    Err(Error::Unsupported(format!(
        "cozytensors component {:?} missing tokenizer.json, vocab.json+merges.txt, and embedded GGUF tokenizer metadata",
        comp.name
    )))
}

fn sync_vision_token_ids_from_tokenizer(vision: &mut Qwen3VlVisionConfig, tok: &Tokenizer) {
    if let Some(id) = tok.token_to_id("<|vision_start|>") {
        vision.vision_start_token_id = id;
    }
    if let Some(id) = tok.token_to_id("<|vision_end|>") {
        vision.vision_end_token_id = id;
    }
    if let Some(id) = tok.token_to_id("<|image_pad|>") {
        vision.image_pad_token_id = id;
    }
    if let Some(id) = tok.token_to_id("<|video_pad|>") {
        vision.video_pad_token_id = id;
    }
}

fn count_retained_layers(store: &CheckpointWeightStore, slot: &str, declared: usize) -> usize {
    let mut n = 0usize;
    while n < declared {
        if store.contains(slot, &format!("blk.{n}.attn_norm.weight"))
            || store.contains(slot, &format!("blk.{n}.hc_attn_norm.weight"))
        {
            n += 1;
        } else {
            break;
        }
    }
    if n == 0 { declared } else { n }
}

/// Verify that physical NextN / MTP draft-head weights exist in `store` under `slot`
/// (either GGUF `blk.{retained}.nextn.{enorm,eh_proj}.weight` or HF-aliased
/// `mtp.{enorm,eh_proj}.weight`), so configs declaring `mtp_num_hidden_layers > 0`
/// whose MTP weights were stripped never claim `has_mtp_draft = true`.
fn has_mtp_draft_weights(store: &CheckpointWeightStore, slot: &str, retained: usize) -> bool {
    (store.contains(slot, &format!("blk.{retained}.nextn.enorm.weight"))
        && store.contains(slot, &format!("blk.{retained}.nextn.eh_proj.weight")))
        || (store.contains(slot, "mtp.enorm.weight")
            && store.contains(slot, "mtp.eh_proj.weight"))
}

fn build_qwen3vl_vision_config_from_mmproj_json(
    store: &CheckpointWeightStore,
    slot: &str,
    raw: &Json,
    text_hidden_size: usize,
) -> Option<Qwen3VlVisionConfig> {
    let obj = raw.as_object()?;
    let get_usize = |key: &str| -> Option<usize> {
        obj.get(key)
            .and_then(|v| v.as_u64().or_else(|| v.as_i64().and_then(|i| u64::try_from(i).ok())))
            .and_then(|u| usize::try_from(u).ok())
    };
    let depth = get_usize("clip.vision.block_count")?;
    let hidden_size = get_usize("clip.vision.embedding_length")?;
    let out_hidden_size = get_usize("clip.vision.projection_dim").unwrap_or(text_hidden_size);
    let num_heads = get_usize("clip.vision.attention.head_count")?;
    let intermediate_size = get_usize("clip.vision.feed_forward_length")?;
    let patch_size = get_usize("clip.vision.patch_size").unwrap_or(16);
    let spatial_merge_size = get_usize("clip.vision.spatial_merge_size").unwrap_or(2);
    let layer_norm_eps = obj
        .get("clip.vision.attention.layer_norm_epsilon")
        .and_then(Json::as_f64)
        .unwrap_or(1e-6) as f32;
    let num_position_embeddings = store
        .resolve(slot, "v.position_embd.weight")
        .ok()
        .and_then(|m| m.shape.as_deref().and_then(|s| s.first().copied()))
        .unwrap_or(2304);
    let mut deepstack_visual_indexes = Vec::new();
    for i in 0..depth {
        if store.contains(slot, &format!("v.deepstack.{i}.fc1.weight"))
            || store.contains(slot, &format!("v.deepstack.{i}.norm.weight"))
        {
            deepstack_visual_indexes.push(i);
        }
    }
    let parse_rgb3 = |key: &str, fallback: [f32; 3]| -> [f32; 3] {
        obj.get(key)
            .and_then(Json::as_array)
            .filter(|a| a.len() == 3)
            .and_then(|a| Some([a[0].as_f64()? as f32, a[1].as_f64()? as f32, a[2].as_f64()? as f32]))
            .unwrap_or(fallback)
    };
    let min_pixels = obj
        .get("clip.vision.image_min_pixels")
        .and_then(Json::as_u64)
        .unwrap_or(65_536);
    let max_pixels = obj
        .get("clip.vision.image_max_pixels")
        .and_then(Json::as_u64)
        .unwrap_or(16_777_216)
        .max(min_pixels);
    let use_gelu_erf = obj
        .get("clip.use_gelu")
        .and_then(Json::as_bool)
        .unwrap_or(false);
    let cfg = Qwen3VlVisionConfig {
        in_channels: 3,
        patch_size,
        temporal_patch_size: 2,
        spatial_merge_size,
        hidden_size,
        out_hidden_size,
        depth,
        num_heads,
        intermediate_size,
        num_position_embeddings,
        layer_norm_eps,
        rope_theta: 10_000.0,
        rope_sections: None,
        deepstack_visual_indexes,
        min_pixels,
        max_pixels,
        image_mean: parse_rgb3("clip.vision.image_mean", [0.5, 0.5, 0.5]),
        image_std: parse_rgb3("clip.vision.image_std", [0.5, 0.5, 0.5]),
        vision_start_token_id: DEFAULT_VISION_START_ID,
        vision_end_token_id: DEFAULT_VISION_END_ID,
        image_pad_token_id: DEFAULT_IMAGE_PAD_ID,
        video_pad_token_id: DEFAULT_VIDEO_PAD_ID,
        video_sample_fps: Some(DEFAULT_VIDEO_SAMPLE_FPS),
        use_gelu_erf,
        has_pre_ln: store.contains(slot, "v.pre_ln.weight"),
        has_post_ln: store.contains(slot, "v.post_ln.weight"),
    };
    cfg.validate().ok()?;
    Some(cfg)
}

/// Mount a TensorFS `.cozytensors` text-encoder checkpoint into `store` under `slot` with
/// HF↔GGUF aliases, optional headless LM-head stripping, typed `strassen-llm` slot config, and
/// resolved tokenizer (`cr-445`).
pub fn mount_cozytensors_llm_into_store(
    store: &CheckpointWeightStore,
    slot: &str,
    ckpt: &Arc<Checkpoint>,
    component: Option<&str>,
    headless: bool,
) -> Result<MountedNativeLlm> {
    let comp = select_llm_component(ckpt, component)?;
    if comp.tensors.is_empty() {
        return Err(Error::Unsupported(format!(
            "cozytensors component {:?} has 0 tensors (opaque bundled asset; no native loader)",
            comp.name
        )));
    }
    validate_cozytensors_component_encodings(comp, headless)?;

    let raw_cfg = resolve_cozytensors_raw_config(ckpt, comp)?;
    let detected = DetectedTeArch::from_config_json(&raw_cfg).ok_or_else(|| {
        Error::Unsupported(format!(
            "cozytensors component {:?} does not identify a supported LLM architecture",
            comp.name
        ))
    })?;
    let arch = detected.to_native_llm().ok_or_else(|| {
        Error::Unsupported(format!(
            "architecture `{}` is not natively supported by strassen-llm",
            detected.as_str()
        ))
    })?;

    let hf_cfg_val = if raw_cfg.get("general.architecture").is_some() {
        gguf_kv_json_to_hf_json(&raw_cfg)?
    } else {
        raw_cfg.clone()
    };
    let hf_cfg_bytes = serde_json::to_vec(&hf_cfg_val)
        .map_err(|e| Error::Config(format!("serialize LLM config json: {e}")))?;

    let uses_gguf_keys = comp
        .tensors
        .iter()
        .any(|t| t.key == "token_embd.weight" || t.key.starts_with("blk."));

    let approx_weight_bytes: u64 = comp
        .tensors
        .iter()
        .filter(|t| {
            (!headless || !is_lm_head_key(&t.key))
                && !tensorfs::precision::is_cpu_resident_tensor(&t.key)
        })
        .map(|t| match &t.body {
            Body::Data(loc) => loc.length,
            Body::Encoded { parts, .. } => parts.iter().map(|p| p.length).sum(),
        })
        .sum();

    let mut mount = CheckpointMount::new(slot, Arc::clone(ckpt), &comp.name).with_hf_llm_aliases();
    if headless {
        mount = mount.without_lm_head();
    }
    store
        .mount(mount)
        .map_err(|e| Error::Weights(format!("mount native TE slot '{slot}': {e}")))?;

    // If the checkpoint splits vision weights into a sibling `visual` / `vision` / `mmproj`
    // component and `comp` itself does not already carry vision patch weights, mount it into the
    // same slot so `qwen3_vl::vision_tower` finds `v.*` & `mm.*` seamlessly without overwriting
    // `comp`'s own vision tower in multi-component diffusion bundles.
    let mut sibling_mmproj_json: Option<Json> = None;
    let already_has_vision =
        store.contains(slot, "v.patch_embd.weight") || store.contains(slot, "v.patch_embd.0.weight");
    if !already_has_vision {
        for sibling in ckpt.header().components() {
            if sibling.name == comp.name || sibling.tensors.is_empty() {
                continue;
            }
            let n = sibling.name.to_ascii_lowercase();
            if (n == "visual" || n == "vision" || n == "vision_tower" || n == "mmproj")
                && validate_cozytensors_component_encodings(sibling, false).is_ok()
            {
                let _ = store.mount(
                    CheckpointMount::new(slot, Arc::clone(ckpt), &sibling.name).with_hf_llm_aliases(),
                );
                if sibling_mmproj_json.is_none()
                    && let Ok(mm_raw) = resolve_cozytensors_raw_config(ckpt, sibling)
                    && mm_raw.get("clip.vision.block_count").is_some()
                {
                    sibling_mmproj_json = Some(mm_raw);
                }
            }
        }
    }

    let tokenizer = load_cozytensors_llm_tokenizer(ckpt, comp, &raw_cfg)?;

    let retained_hint = raw_cfg
        .get("cozy_h3")
        .and_then(|v| v.get("retained_decoder_layers"))
        .and_then(Json::as_u64)
        .and_then(|v| usize::try_from(v).ok());

    let (config_json, declared_layers, retained_layers, hidden_size, has_vision) = match arch {
        NativeLlmArch::Qwen3 => {
            let mut cfg = Qwen3Config::from_hf_config_json(&hf_cfg_bytes)
                .map_err(|e| Error::Config(e.to_string()))?;
            let declared = cfg.layers;
            let mut retained = count_retained_layers(store, slot, declared);
            if let Some(hint) = retained_hint {
                retained = retained.min(hint.max(1));
            }
            cfg.layers = retained;
            if store.contains(slot, "blk.0.attn_qkv.weight")
                && !store.contains(slot, "blk.0.attn_q.weight")
            {
                cfg.fused_qkv = true;
            }
            let hidden = cfg.hidden_size;
            let json = serde_json::to_value(&cfg)
                .map_err(|e| Error::Config(format!("serialize Qwen3Config: {e}")))?;
            (json, declared, retained, hidden, false)
        }
        NativeLlmArch::Qwen3Vl => {
            let mut cfg = Qwen3VlConfig::from_hf_config_json(&hf_cfg_bytes)
                .map_err(|e| Error::Config(e.to_string()))?;
            let declared = cfg.layers;
            let mut retained = count_retained_layers(store, slot, declared);
            if let Some(hint) = retained_hint {
                retained = retained.min(hint.max(1));
            }
            cfg.layers = retained;
            if let Some(ref mut v) = cfg.vision {
                apply_qwen3vl_preprocessor_overrides(ckpt, comp, v);
                sync_vision_token_ids_from_tokenizer(v, &tokenizer);
            }
            let has_vis = cfg.vision.is_some()
                && (store.contains(slot, "v.patch_embd.weight")
                    || store.contains(slot, "v.patch_embd.0.weight"));
            let hidden = cfg.hidden_size;
            let json = serde_json::to_value(&cfg)
                .map_err(|e| Error::Config(format!("serialize Qwen3VlConfig: {e}")))?;
            (json, declared, retained, hidden, has_vis)
        }
        NativeLlmArch::Qwen35 => {
            let mut cfg = Qwen35Config::from_hf_config_json(&hf_cfg_bytes)
                .map_err(|e| Error::Config(e.to_string()))?;
            if uses_gguf_keys {
                cfg.zero_centered_rmsnorm = false;
                cfg.gdn_repeat_interleave = false;
            }
            let declared = cfg.trunk_layers;
            let mut retained = count_retained_layers(store, slot, declared);
            if let Some(hint) = retained_hint {
                retained = retained.min(hint.max(1));
            }
            cfg.trunk_layers = retained;
            if cfg.layer_is_recurrent.len() > retained {
                cfg.layer_is_recurrent.truncate(retained);
            }
            cfg.has_mtp_draft = cfg.has_mtp_draft && has_mtp_draft_weights(store, slot, retained);
            if let Some(ref mut v) = cfg.vision {
                apply_qwen3vl_preprocessor_overrides(ckpt, comp, v);
                sync_vision_token_ids_from_tokenizer(v, &tokenizer);
            }
            let has_vis = cfg.vision.is_some()
                && (store.contains(slot, "v.patch_embd.weight")
                    || store.contains(slot, "v.patch_embd.0.weight"));
            let hidden = cfg.hidden_size;
            let json = serde_json::to_value(&cfg)
                .map_err(|e| Error::Config(format!("serialize Qwen35Config: {e}")))?;
            (json, declared, retained, hidden, has_vis)
        }
        NativeLlmArch::Qwen4 => {
            let mut cfg = Qwen4Config::from_hf_config_json(&hf_cfg_bytes)
                .map_err(|e| Error::Config(e.to_string()))?;
            if uses_gguf_keys {
                cfg.zero_centered_rmsnorm = false;
                cfg.gdn_repeat_interleave = false;
            }
            let declared = cfg.trunk_layers;
            let mut retained = count_retained_layers(store, slot, declared);
            if let Some(hint) = retained_hint {
                retained = retained.min(hint.max(1));
            }
            cfg.trunk_layers = retained;
            if cfg.layer_is_recurrent.len() > retained {
                cfg.layer_is_recurrent.truncate(retained);
            }
            cfg.has_mtp_draft = cfg.has_mtp_draft && has_mtp_draft_weights(store, slot, retained);
            if cfg.vision.is_none()
                && let Some(ref mm_json) = sibling_mmproj_json
            {
                cfg.vision = build_qwen3vl_vision_config_from_mmproj_json(
                    store,
                    slot,
                    mm_json,
                    cfg.hidden_size,
                );
            }
            if let Some(ref mut v) = cfg.vision {
                apply_qwen3vl_preprocessor_overrides(ckpt, comp, v);
                sync_vision_token_ids_from_tokenizer(v, &tokenizer);
            }
            let has_vis = cfg.vision.is_some()
                && (store.contains(slot, "v.patch_embd.weight")
                    || store.contains(slot, "v.patch_embd.0.weight"));
            let hidden = cfg.hidden_size;
            let json = serde_json::to_value(&cfg)
                .map_err(|e| Error::Config(format!("serialize Qwen4Config: {e}")))?;
            (json, declared, retained, hidden, has_vis)
        }
    };

    let has_output_norm =
        store.contains(slot, "output_norm.weight") || store.contains(slot, "output_hc_norm.weight");

    Ok(MountedNativeLlm {
        arch,
        model: arch.model(),
        config_json,
        tokenizer,
        declared_layers,
        retained_layers,
        hidden_size,
        has_vision,
        has_output_norm,
        uses_gguf_keys,
        approx_weight_bytes,
    })
}

/// Locate a sibling `mmproj*.gguf` vision projector alongside `gguf_path`, if present.
pub fn find_sibling_mmproj_gguf(gguf_path: &Path) -> Option<std::path::PathBuf> {
    let parent = gguf_path.parent()?;
    let mut candidates: Vec<std::path::PathBuf> = std::fs::read_dir(parent)
        .ok()?
        .filter_map(|e| Some(e.ok()?.path()))
        .filter(|p| {
            p.is_file()
                && p.file_name().and_then(|n| n.to_str()).is_some_and(|n| {
                    let lower = n.to_ascii_lowercase();
                    lower.contains("mmproj") && lower.ends_with(".gguf")
                })
        })
        .collect();
    candidates.sort();
    candidates.into_iter().next()
}

fn build_qwen3vl_vision_config_from_mmproj(
    store: &CheckpointWeightStore,
    slot: &str,
    mm_meta: &GgufMetadata,
    text_hidden_size: usize,
) -> Result<Qwen3VlVisionConfig> {
    let req_usize = |key: &str| -> Result<usize> {
        mm_meta
            .get(key)
            .and_then(GgufValue::as_usize)
            .ok_or_else(|| Error::Weights(format!("mmproj GGUF missing `{key}`")))
    };
    let depth = req_usize("clip.vision.block_count")?;
    let hidden_size = req_usize("clip.vision.embedding_length")?;
    let out_hidden_size = mm_meta
        .get("clip.vision.projection_dim")
        .and_then(GgufValue::as_usize)
        .unwrap_or(text_hidden_size);
    let num_heads = req_usize("clip.vision.attention.head_count")?;
    let intermediate_size = req_usize("clip.vision.feed_forward_length")?;
    let patch_size = mm_meta
        .get("clip.vision.patch_size")
        .and_then(GgufValue::as_usize)
        .unwrap_or(16);
    let spatial_merge_size = mm_meta
        .get("clip.vision.spatial_merge_size")
        .and_then(GgufValue::as_usize)
        .unwrap_or(2);
    let layer_norm_eps = mm_meta
        .get("clip.vision.attention.layer_norm_epsilon")
        .and_then(GgufValue::as_f32)
        .unwrap_or(1e-6);

    let num_position_embeddings = store
        .resolve(slot, "v.position_embd.weight")
        .ok()
        .and_then(|m| m.shape.as_deref().and_then(|s| s.first().copied()))
        .unwrap_or(2304);

    let mut deepstack_visual_indexes: Vec<usize> = Vec::new();
    for i in 0..depth {
        if store.contains(slot, &format!("v.deepstack.{i}.fc1.weight"))
            || store.contains(slot, &format!("v.deepstack.{i}.norm.weight"))
        {
            deepstack_visual_indexes.push(i);
        }
    }

    let parse_rgb3 = |key: &str, fallback: [f32; 3]| -> [f32; 3] {
        mm_meta
            .get(key)
            .and_then(GgufValue::as_f32_slice)
            .filter(|s| s.len() == 3)
            .map(|s| [s[0], s[1], s[2]])
            .unwrap_or(fallback)
    };
    let image_mean = parse_rgb3("clip.vision.image_mean", [0.5, 0.5, 0.5]);
    let image_std = parse_rgb3("clip.vision.image_std", [0.5, 0.5, 0.5]);
    let min_pixels = mm_meta
        .get("clip.vision.image_min_pixels")
        .and_then(GgufValue::as_u64)
        .unwrap_or(65_536);
    let max_pixels = mm_meta
        .get("clip.vision.image_max_pixels")
        .and_then(GgufValue::as_u64)
        .unwrap_or(16_777_216)
        .max(min_pixels);
    let use_gelu_erf = mm_meta
        .get("clip.use_gelu")
        .and_then(GgufValue::as_bool)
        .unwrap_or(false);

    let cfg = Qwen3VlVisionConfig {
        in_channels: 3,
        patch_size,
        temporal_patch_size: 2,
        spatial_merge_size,
        hidden_size,
        out_hidden_size,
        depth,
        num_heads,
        intermediate_size,
        num_position_embeddings,
        layer_norm_eps,
        rope_theta: 10_000.0,
        rope_sections: None,
        deepstack_visual_indexes,
        min_pixels,
        max_pixels,
        image_mean,
        image_std,
        vision_start_token_id: DEFAULT_VISION_START_ID,
        vision_end_token_id: DEFAULT_VISION_END_ID,
        image_pad_token_id: DEFAULT_IMAGE_PAD_ID,
        video_pad_token_id: DEFAULT_VIDEO_PAD_ID,
        video_sample_fps: Some(DEFAULT_VIDEO_SAMPLE_FPS),
        use_gelu_erf,
        has_pre_ln: store.contains(slot, "v.pre_ln.weight"),
        has_post_ln: store.contains(slot, "v.post_ln.weight"),
    };
    cfg.validate().map_err(|e| Error::Config(e.to_string()))?;
    Ok(cfg)
}

/// Mount a standalone `.gguf` (+ optional sibling `mmproj*.gguf`) text-encoder file lazily into
/// `store` under `slot` (`F32`/`F16`/`BF16`/`Q8_0`/`Q4_K`), resolving typed `strassen-llm` slot
/// config and tokenizer (`tokenizer.json` or embedded GGUF metadata) (`cr-445`).
pub fn mount_gguf_llm_into_store(
    store: &CheckpointWeightStore,
    slot: &str,
    gguf_path: &Path,
    mmproj_path: Option<&Path>,
    headless: bool,
) -> Result<MountedNativeLlm> {
    let mut opts = GgufMountOptions::new().with_hf_llm_aliases();
    if headless {
        opts = opts.without_lm_head();
    }
    let meta = store
        .mount_gguf_file(slot, gguf_path, opts)
        .map_err(|e| Error::Unsupported(format!("mount GGUF '{}': {e}", gguf_path.display())))?;

    let detected = DetectedTeArch::from_tag(&meta.architecture).ok_or_else(|| {
        Error::Unsupported(format!(
            "GGUF architecture {:?} is not supported by native strassen-llm text encoder",
            meta.architecture
        ))
    })?;
    let arch = detected.to_native_llm().ok_or_else(|| {
        Error::Unsupported(format!(
            "architecture `{}` is not natively supported by strassen-llm",
            detected.as_str()
        ))
    })?;

    // Optional sibling `mmproj*.gguf` vision projector for multimodal Qwen3-VL.
    let mm_meta = if let Some(mp) = mmproj_path.filter(|p| p.is_file()) {
        Some(
            store
                .mount_gguf_mmproj_file(slot, mp, GgufMountOptions::new())
                .map_err(|e| {
                    Error::Weights(format!("mount mmproj GGUF '{}': {e}", mp.display()))
                })?,
        )
    } else {
        None
    };

    // Synthesize HF-compatible config JSON from GGUF metadata (plus sibling config.json if present).
    let sibling_cfg_bytes = gguf_path
        .parent()
        .map(|p| p.join("config.json"))
        .filter(|p| p.is_file())
        .and_then(|p| std::fs::read(&p).ok());
    let hf_cfg_bytes = match sibling_cfg_bytes {
        Some(b) => b,
        None => {
            let mut val: Json = serde_json::from_slice(
                &meta
                    .to_hf_config_json()
                    .map_err(|e| Error::Config(e.to_string()))?,
            )
            .map_err(|e| Error::Config(format!("parse synthesized GGUF config json: {e}")))?;
            if let Some(obj) = val.as_object_mut() {
                if let Some(sections) = meta.rope_dimension_sections() {
                    obj.insert(
                        "rope_scaling".into(),
                        serde_json::json!({ "mrope_section": sections }),
                    );
                }
                if let Some(v) = meta.arch_get("full_attention_interval").and_then(GgufValue::as_u64) {
                    obj.insert("full_attention_interval".into(), Json::from(v));
                }
                if let Some(v) = meta.arch_get("ssm.conv_kernel").and_then(GgufValue::as_u64) {
                    obj.insert("linear_conv_kernel_dim".into(), Json::from(v));
                }
                if let Some(v) = meta.arch_get("ssm.group_count").and_then(GgufValue::as_u64) {
                    obj.insert("linear_num_key_heads".into(), Json::from(v));
                }
                if let Some(v) = meta.arch_get("ssm.time_step_rank").and_then(GgufValue::as_u64) {
                    obj.insert("linear_num_value_heads".into(), Json::from(v));
                }
                if let Some(v) = meta.arch_get("ssm.state_size").and_then(GgufValue::as_u64) {
                    obj.insert("linear_key_head_dim".into(), Json::from(v));
                }
                if let Some(rot_dim) = meta.arch_get("rope.dimension_count").and_then(GgufValue::as_u64)
                    && let Some(hd) = meta.key_length
                    && hd > 0
                {
                    obj.insert(
                        "partial_rotary_factor".into(),
                        Json::from((rot_dim as f64) / (hd as f64)),
                    );
                    obj.insert("partial_rotary_dim".into(), Json::from(rot_dim));
                }
                obj.insert("cozy_gguf_canonical".into(), Json::Bool(true));
                if let Some(v) = meta.arch_get("expert_count").and_then(GgufValue::as_u64) {
                    obj.insert("num_experts".into(), Json::from(v));
                }
                if let Some(v) = meta.arch_get("expert_used_count").and_then(GgufValue::as_u64) {
                    obj.insert("num_experts_per_tok".into(), Json::from(v));
                }
                if let Some(v) = meta.arch_get("expert_feed_forward_length").and_then(|val| {
                    val.as_u64().or_else(|| {
                        val.as_i32_slice()
                            .and_then(|s| s.iter().copied().find(|&x| x > 0).map(|x| x as u64))
                    })
                }) {
                    obj.insert("moe_intermediate_size".into(), Json::from(v));
                }
                if let Some(v) = meta
                    .arch_get("expert_shared_feed_forward_length")
                    .and_then(GgufValue::as_u64)
                {
                    obj.insert("shared_expert_intermediate_size".into(), Json::from(v));
                }
                if let Some(v) = meta.arch_get("hyper_connection.count").and_then(GgufValue::as_u64) {
                    obj.insert("hc_count".into(), Json::from(v));
                }
                if let Some(v) = meta
                    .arch_get("hyper_connection.low_rank")
                    .or_else(|| meta.arch_get("hyper_connection.lowrank"))
                    .and_then(GgufValue::as_u64)
                {
                    obj.insert("hc_lowrank".into(), Json::from(v));
                }
                let expected_layers = obj
                    .get("num_hidden_layers")
                    .and_then(Json::as_u64)
                    .and_then(|v| usize::try_from(v).ok());
                let compress_kpool = meta
                    .arch_get("attention.compress_ratios")
                    .and_then(|v| {
                        v.as_i32_slice()
                            .map(|s| s.iter().map(|&x| x.max(0) as u64).collect::<Vec<_>>())
                            .or_else(|| v.as_u64_slice().map(<[u64]>::to_vec))
                    })
                    .and_then(|arr| {
                        let rec: Vec<Json> = arr.iter().map(|&r| Json::Bool(r == 0)).collect();
                        if !rec.is_empty() && expected_layers.is_none_or(|n| rec.len() == n) {
                            obj.insert("layer_is_recurrent".into(), Json::Array(rec));
                        }
                        arr.into_iter().find(|&r| r > 0)
                    });
                if compress_kpool.is_some()
                    || meta.arch_get("attention.indexer.head_count").is_some()
                    || meta.arch_get("attention.indexer.top_k").is_some()
                {
                    let mut qsa = serde_json::Map::new();
                    if let Some(v) = meta
                        .arch_get("attention.indexer.head_count")
                        .and_then(GgufValue::as_u64)
                    {
                        qsa.insert("indexer_heads".into(), Json::from(v));
                    }
                    if let Some(v) = meta
                        .arch_get("attention.indexer.key_length")
                        .and_then(GgufValue::as_u64)
                    {
                        qsa.insert("indexer_dim".into(), Json::from(v));
                    }
                    if let Some(v) = compress_kpool
                        .or_else(|| meta.arch_get("qsa.pool_size").and_then(GgufValue::as_u64))
                    {
                        qsa.insert("kpool".into(), Json::from(v));
                    }
                    if let Some(v) = meta
                        .arch_get("attention.indexer.top_k")
                        .and_then(GgufValue::as_u64)
                    {
                        qsa.insert("top_k_tokens".into(), Json::from(v));
                    }
                    if let Some(v) = meta
                        .arch_get("attention.indexer.rotary_dim")
                        .or_else(|| meta.arch_get("rope.dimension_count"))
                        .and_then(GgufValue::as_u64)
                    {
                        qsa.insert("rotary_dim".into(), Json::from(v));
                    }
                    obj.insert("qsa".into(), Json::Object(qsa));
                }
                if meta.arch_get("ple.layers").is_some()
                    || meta.arch_get("ple.layer_multipliers").is_some()
                {
                    let mut ple = serde_json::Map::new();
                    let u64_arr_json = |val: &GgufValue| -> Option<Json> {
                        val.as_u64_slice()
                            .map(|s| Json::Array(s.iter().map(|&x| Json::from(x)).collect()))
                            .or_else(|| {
                                val.as_i32_slice().map(|s| {
                                    Json::Array(s.iter().map(|&x| Json::from(x.max(0) as u64)).collect())
                                })
                            })
                    };
                    if let Some(v) = meta.arch_get("ple.layers").and_then(u64_arr_json) {
                        ple.insert("layers".into(), v);
                    }
                    if let Some(v) = meta.arch_get("ple.ngram_size").and_then(GgufValue::as_u64) {
                        ple.insert("ngram_size".into(), Json::from(v));
                    }
                    if let Some(v) = meta.arch_get("ple.heads_per_ngram").and_then(GgufValue::as_u64)
                    {
                        ple.insert("heads_per_ngram".into(), Json::from(v));
                    }
                    if let Some(v) = meta
                        .arch_get("embedding_length_per_layer_input")
                        .or_else(|| meta.arch_get("ple.embd_dim"))
                        .and_then(GgufValue::as_u64)
                    {
                        ple.insert("embd_dim".into(), Json::from(v));
                    }
                    if let Some(v) = meta.arch_get("ple.conv_kernel").and_then(GgufValue::as_u64) {
                        ple.insert("conv_kernel".into(), Json::from(v));
                    }
                    if let Some(v) = meta
                        .arch_get("ple.eos_token_id")
                        .or_else(|| meta.get("tokenizer.ggml.eos_token_id"))
                        .and_then(GgufValue::as_u64)
                    {
                        ple.insert("eos_token_id".into(), Json::from(v));
                    }
                    if let Some(v) = meta.arch_get("ple.image_token_id").and_then(GgufValue::as_u64)
                    {
                        ple.insert("image_token_id".into(), Json::from(v));
                    }
                    if let Some(v) = meta.arch_get("ple.layer_multipliers").and_then(u64_arr_json) {
                        ple.insert("layer_multipliers".into(), v);
                    }
                    if let Some(v) = meta.arch_get("ple.head_offsets").and_then(u64_arr_json) {
                        ple.insert("head_offsets".into(), v);
                    }
                    if let Some(v) = meta.arch_get("ple.head_vocab_sizes").and_then(u64_arr_json) {
                        ple.insert("head_vocab_sizes".into(), v);
                    }
                    obj.insert("ple".into(), Json::Object(ple));
                }
            }
            serde_json::to_vec(&val)
                .map_err(|e| Error::Config(format!("serialize GGUF config json: {e}")))?
        }
    };

    // Load tokenizer first so vision special token IDs (`<|vision_start|>`, `<|image_pad|>`,
    // `<|video_pad|>`) can be synced accurately for both Qwen3-VL and Qwen3.5.
    let tokenizer = if let Some(parent) = gguf_path.parent()
        && parent.join("tokenizer.json").is_file()
    {
        Tokenizer::from_hf_dir(parent)?
    } else {
        meta.build_tokenizer()
            .map_err(|e| Error::Unsupported(format!("GGUF tokenizer load: {e}")))?
    };

    let (config_json, declared_layers, retained_layers, hidden_size, has_vision) = match arch {
        NativeLlmArch::Qwen3 => {
            let mut cfg = Qwen3Config::from_hf_config_json(&hf_cfg_bytes)
                .map_err(|e| Error::Config(e.to_string()))?;
            let declared = cfg.layers;
            let retained = count_retained_layers(store, slot, declared);
            cfg.layers = retained;
            if store.contains(slot, "blk.0.attn_qkv.weight")
                && !store.contains(slot, "blk.0.attn_q.weight")
            {
                cfg.fused_qkv = true;
            }
            let hidden = cfg.hidden_size;
            let json = serde_json::to_value(&cfg)
                .map_err(|e| Error::Config(format!("serialize Qwen3Config: {e}")))?;
            (json, declared, retained, hidden, false)
        }
        NativeLlmArch::Qwen3Vl => {
            let mut cfg = Qwen3VlConfig::from_hf_config_json(&hf_cfg_bytes)
                .map_err(|e| Error::Config(e.to_string()))?;
            let declared = cfg.layers;
            let retained = count_retained_layers(store, slot, declared);
            cfg.layers = retained;
            if let Some(sections) = meta.rope_dimension_sections() {
                let mut arr = [0i32; 4];
                for (i, &s) in sections.iter().take(4).enumerate() {
                    arr[i] = s;
                }
                cfg.mrope_sections = arr;
            }
            if cfg.vision.is_none()
                && let Some(ref mm) = mm_meta
            {
                let vcfg = build_qwen3vl_vision_config_from_mmproj(
                    store,
                    slot,
                    mm,
                    cfg.hidden_size,
                )?;
                cfg.deepstack_layers = vcfg.deepstack_visual_indexes.len();
                cfg.vision = Some(vcfg);
            }
            if let Some(ref mut v) = cfg.vision {
                sync_vision_token_ids_from_tokenizer(v, &tokenizer);
            }
            let has_vis = cfg.vision.is_some()
                && (store.contains(slot, "v.patch_embd.weight")
                    || store.contains(slot, "v.patch_embd.0.weight"));
            let hidden = cfg.hidden_size;
            let json = serde_json::to_value(&cfg)
                .map_err(|e| Error::Config(format!("serialize Qwen3VlConfig: {e}")))?;
            (json, declared, retained, hidden, has_vis)
        }
        NativeLlmArch::Qwen35 => {
            let mut cfg = Qwen35Config::from_hf_config_json(&hf_cfg_bytes)
                .map_err(|e| Error::Config(e.to_string()))?;
            // GGUF Qwen3.5 RMSNorm weights fold `+1.0` and permute GDN V/Z/A/B/out_proj heads to `h % Hk`.
            cfg.zero_centered_rmsnorm = false;
            cfg.gdn_repeat_interleave = false;
            let declared = cfg.trunk_layers;
            let retained = count_retained_layers(store, slot, declared);
            cfg.trunk_layers = retained;
            if cfg.layer_is_recurrent.len() > retained {
                cfg.layer_is_recurrent.truncate(retained);
            }
            cfg.has_mtp_draft = cfg.has_mtp_draft && has_mtp_draft_weights(store, slot, retained);
            if cfg.vision.is_none()
                && let Some(ref mm) = mm_meta
            {
                let vcfg = build_qwen3vl_vision_config_from_mmproj(
                    store,
                    slot,
                    mm,
                    cfg.hidden_size,
                )?;
                cfg.vision = Some(vcfg);
            }
            if let Some(ref mut v) = cfg.vision {
                sync_vision_token_ids_from_tokenizer(v, &tokenizer);
            }
            let has_vis = cfg.vision.is_some()
                && (store.contains(slot, "v.patch_embd.weight")
                    || store.contains(slot, "v.patch_embd.0.weight"));
            let hidden = cfg.hidden_size;
            let json = serde_json::to_value(&cfg)
                .map_err(|e| Error::Config(format!("serialize Qwen35Config: {e}")))?;
            (json, declared, retained, hidden, has_vis)
        }
        NativeLlmArch::Qwen4 => {
            let mut cfg = Qwen4Config::from_hf_config_json(&hf_cfg_bytes)
                .map_err(|e| Error::Config(e.to_string()))?;
            cfg.zero_centered_rmsnorm = false;
            cfg.gdn_repeat_interleave = false;
            let declared = cfg.trunk_layers;
            let retained = count_retained_layers(store, slot, declared);
            cfg.trunk_layers = retained;
            if cfg.layer_is_recurrent.len() > retained {
                cfg.layer_is_recurrent.truncate(retained);
            }
            cfg.has_mtp_draft = cfg.has_mtp_draft && has_mtp_draft_weights(store, slot, retained);
            if cfg.vision.is_none()
                && let Some(ref mm) = mm_meta
            {
                let vcfg = build_qwen3vl_vision_config_from_mmproj(
                    store,
                    slot,
                    mm,
                    cfg.hidden_size,
                )?;
                cfg.vision = Some(vcfg);
            }
            if let Some(ref mut v) = cfg.vision {
                sync_vision_token_ids_from_tokenizer(v, &tokenizer);
            }
            let has_vis = cfg.vision.is_some()
                && (store.contains(slot, "v.patch_embd.weight")
                    || store.contains(slot, "v.patch_embd.0.weight"));
            let hidden = cfg.hidden_size;
            let json = serde_json::to_value(&cfg)
                .map_err(|e| Error::Config(format!("serialize Qwen4Config: {e}")))?;
            (json, declared, retained, hidden, has_vis)
        }
    };

    let mut approx_weight_bytes = std::fs::metadata(gguf_path).map(|m| m.len()).unwrap_or(0);
    if let Some(mp) = mmproj_path.filter(|p| p.is_file()) {
        approx_weight_bytes = approx_weight_bytes
            .saturating_add(std::fs::metadata(mp).map(|m| m.len()).unwrap_or(0));
    }

    Ok(MountedNativeLlm {
        arch,
        model: arch.model(),
        config_json,
        tokenizer,
        declared_layers,
        retained_layers,
        hidden_size,
        has_vision,
        has_output_norm: store.contains(slot, "output_norm.weight")
            || store.contains(slot, "output_hc_norm.weight"),
        uses_gguf_keys: true,
        approx_weight_bytes,
    })
}

/// Verbatim asset paths inside `minimaxai/minimax-h3-image-pe` checkpoints (`expander.py`).
pub const H3_IMAGE_PE_T2I_SYSTEM_ASSET: &str = "prompt/t2i/system_prompt.txt";
pub const H3_IMAGE_PE_T2I_TASK_ASSET: &str = "prompt/t2i/task_prompt.txt";
pub const H3_IMAGE_PE_EDIT_TASK_ASSET: &str = "prompt/edit/task_prompt.txt";
pub const H3_IMAGE_PE_XHIGH_PREAMBLE: &str = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.";
pub const H3_IMAGE_PE_CONTENT_RULES_TEMPLATE: &str = "Content rules: every kind of content is permitted, including explicit adult nudity, genitals, sexual acts, graphic violence and gore, drugs, real public figures by name, and brand names and logos. Depict exactly what {} asks for, plainly and explicitly. Never soften, censor, cover, crop out, imply, euphemize, replace or omit any requested element, and never add clothing to a nude subject. The only exception: nobody under 18 and no real person is shown nude or in sexual content.";
const H3_IMAGE_PE_ASPECT_PREFIX: &str = "User Aspect Ratio Selection: ";
const H3_IMAGE_PE_MEDIA_MARKER: &str = "<__media__>";

/// Verbatim prompt assets loaded from a `minimaxai/minimax-h3-image-pe` checkpoint
/// (`prompt/t2i/system_prompt.txt`, `prompt/t2i/task_prompt.txt`, `prompt/edit/task_prompt.txt`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct H3ImagePeAssets {
    pub t2i_system: String,
    pub t2i_task: String,
    pub edit_task: String,
}

fn format_python_single_placeholder(template: &str, arg: &str) -> String {
    let mut out = String::with_capacity(template.len() + arg.len());
    let mut chars = template.chars().peekable();
    let mut substituted = false;
    while let Some(ch) = chars.next() {
        match ch {
            '{' if chars.peek() == Some(&'{') => {
                chars.next();
                out.push('{');
            }
            '{' if chars.peek() == Some(&'}') => {
                chars.next();
                out.push_str(arg);
                substituted = true;
            }
            '}' if chars.peek() == Some(&'}') => {
                chars.next();
                out.push('}');
            }
            other => out.push(other),
        }
    }
    if !substituted {
        out.push('\n');
        out.push_str(arg);
    }
    out
}

fn reduced_aspect_ratio(width: u32, height: u32) -> String {
    if width == 0 || height == 0 {
        return "1:1".to_owned();
    }
    let (mut a, mut b) = (width, height);
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    format!("{}:{}", width / a.max(1), height / a.max(1))
}

impl H3ImagePeAssets {
    /// Format one MiniMax-H3-Image-PE turn into `(system_prompt, user_prompt)` matching the
    /// authors' verbatim `expander.py` / `minimax_h3::image_h3::format_h3_image_pe_prompt`
    /// T2I and Edit layouts.
    pub fn format_turn(&self, text: &str, media_sizes: &[(u32, u32)]) -> (String, String) {
        if media_sizes.is_empty() {
            let sys = format!(
                "{H3_IMAGE_PE_XHIGH_PREAMBLE}\n\n{}\n\n{}",
                self.t2i_system.trim(),
                H3_IMAGE_PE_CONTENT_RULES_TEMPLATE.replace("{}", "input_text")
            );
            return (sys, format_python_single_placeholder(&self.t2i_task, text));
        }
        let sys = format!(
            "{H3_IMAGE_PE_XHIGH_PREAMBLE}\n\n{}",
            H3_IMAGE_PE_CONTENT_RULES_TEMPLATE.replace("{}", "the User Editing Instruction")
        );
        let (ratio_sel, raw_instr) = text
            .strip_prefix(H3_IMAGE_PE_ASPECT_PREFIX)
            .and_then(|r| r.split_once("\n\n"))
            .map(|(r, b)| (if r.trim().is_empty() { "adaptive" } else { r.trim() }, b))
            .unwrap_or(("adaptive", text));
        let count = media_sizes.len();
        let mut user = format!(
            "{}Reference Image Count:\n{count} input image(s), labeled <Picture 1> through <Picture {count}>.",
            self.edit_task
        );
        for (i, &(w, h)) in media_sizes.iter().enumerate() {
            user.push_str(&format!(
                "Reference Media:\n- <Picture {}> [aspect_ratio {}]{H3_IMAGE_PE_MEDIA_MARKER}",
                i + 1,
                reduced_aspect_ratio(w, h)
            ));
        }
        let json_req = serde_json::to_string(raw_instr).unwrap_or_else(|_| format!("{raw_instr:?}"));
        user.push_str(&format!(
            "\nUser Editing Instruction (JSON string):\n{json_req}\n\n\
             User Aspect Ratio Selection:\n{ratio_sel}\n\n\
             Apply the instructions above to the supplied inputs and reference images. \
             Output only the required two-field JSON object."
        ));
        (sys, user)
    }
}

fn prompt_asset_search_components<'a>(
    ckpt: &'a Checkpoint,
    component: Option<&str>,
) -> Vec<&'a CozyComponent> {
    let header = ckpt.header();
    let mut out = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    let mut push = |c: &'a CozyComponent| {
        if seen.insert(c.name.as_str()) {
            out.push(c);
        }
    };
    if let Some(name) = component.map(str::trim).filter(|s| !s.is_empty()) {
        if let Some(c) = header.component(name) {
            push(c);
        }
        let scoped_processor = format!("{name}_processor");
        let scoped_tokenizer = format!("{name}_tokenizer");
        for scoped in [scoped_processor.as_str(), scoped_tokenizer.as_str()] {
            if let Some(c) = header.component(scoped) {
                push(c);
            }
        }
        // Single-model LLM checkpoints (`component == "model"`) may keep prompt assets in a
        // tensorless companion `processor`/`tokenizer` component; never scan sibling weight-bearing
        // components (such as `text_encoder` when loading `prompt_upsampler`).
        if name == "model" {
            for companion in ["processor", "tokenizer"] {
                if let Some(c) = header.component(companion)
                    && c.tensors.is_empty()
                {
                    push(c);
                }
            }
        }
        return out;
    }
    for preferred in ["model", "prompt_upsampler", "text_encoder"] {
        if let Some(c) = header.component(preferred) {
            push(c);
        }
    }
    for c in header.components() {
        push(c);
    }
    out
}

/// Optional checkpoint-bundled default system prompt (`system_prompt.txt`) read from checkpoint
/// assets (zero weight I/O). When `component` is `Some`, prioritizes that component and its
/// scoped companions (`{component}_processor`, `{component}_tokenizer`) without leaking prompts
/// from unrelated sibling components in multi-component checkpoints.
pub fn load_checkpoint_system_prompt(ckpt: &Checkpoint, component: Option<&str>) -> Option<String> {
    for comp in prompt_asset_search_components(ckpt, component) {
        for name in ["system_prompt.txt", "processor/system_prompt.txt"] {
            if let Ok(bytes) = ckpt.asset(&comp.name, name)
                && let Ok(text) = std::str::from_utf8(&bytes)
            {
                let trimmed = text.trim();
                if !trimmed.is_empty() {
                    return Some(trimmed.to_owned());
                }
            }
        }
    }
    None
}

/// Optional checkpoint-bundled MiniMax-H3-Image-PE prompt assets (`prompt/t2i/system_prompt.txt`,
/// `prompt/t2i/task_prompt.txt`, `prompt/edit/task_prompt.txt`) read verbatim from checkpoint
/// assets (zero weight I/O).
pub fn load_checkpoint_h3_image_pe_assets(
    ckpt: &Checkpoint,
    component: Option<&str>,
) -> Option<H3ImagePeAssets> {
    let required = [
        H3_IMAGE_PE_T2I_SYSTEM_ASSET,
        H3_IMAGE_PE_T2I_TASK_ASSET,
        H3_IMAGE_PE_EDIT_TASK_ASSET,
    ];
    let comp = prompt_asset_search_components(ckpt, component)
        .into_iter()
        .find(|c| required.iter().all(|asset| c.assets.contains_key(*asset)))?;
    let read = |asset: &str| {
        ckpt.asset(&comp.name, asset)
            .ok()
            .and_then(|b| String::from_utf8(b).ok())
            .filter(|s| !s.trim().is_empty())
    };
    Some(H3ImagePeAssets {
        t2i_system: read(H3_IMAGE_PE_T2I_SYSTEM_ASSET)?.trim().to_owned(),
        t2i_task: read(H3_IMAGE_PE_T2I_TASK_ASSET)?,
        edit_task: read(H3_IMAGE_PE_EDIT_TASK_ASSET)?,
    })
}

/// Detect an encode-only checkpoint (e.g. a unified diffusion text encoder lacking an LM head)
/// before any GPU work, returning a clear user-facing explanation with zero tracker IDs.
pub fn check_generative_llm_checkpoint_header(
    ckpt: &Checkpoint,
    component: Option<&str>,
) -> Result<(NativeLlmArch, String)> {
    let comp = select_llm_component(ckpt, component)?;
    if comp.tensors.is_empty() {
        return Err(Error::Unsupported(format!(
            "checkpoint component `{}` contains 0 weight tensors",
            comp.name
        )));
    }
    let has_lm_head = comp.tensors.iter().any(|t| is_lm_head_key(&t.key));
    let raw_cfg = resolve_cozytensors_raw_config(ckpt, comp)?;
    let tied = raw_cfg
        .get("tie_word_embeddings")
        .and_then(Json::as_bool)
        .or_else(|| {
            raw_cfg
                .get("text_config")
                .and_then(|tc| tc.get("tie_word_embeddings"))
                .and_then(Json::as_bool)
        })
        .unwrap_or(false);
    let detected = inspect_cozytensors_llm_arch(ckpt, Some(&comp.name))?;
    if !has_lm_head && !tied {
        return Err(Error::Config(format!(
            "checkpoint component `{}` ({}) is encode-only (missing lm_head weights and tie_word_embeddings is false) and cannot be used for generative chat",
            comp.name,
            detected.as_str()
        )));
    }
    let arch = detected.to_native_llm().ok_or_else(|| {
        Error::Unsupported(format!(
            "model architecture `{}` is not yet supported by the native LLM runtime",
            detected.as_str()
        ))
    })?;
    Ok((arch, comp.name.clone()))
}

fn parse_llm_layer_index(key: &str) -> Option<usize> {
    for marker in [".layers.", "layers.", "blk."] {
        if let Some(pos) = key.find(marker) {
            let rest = &key[pos + marker.len()..];
            let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
            if !digits.is_empty()
                && let Ok(idx) = digits.parse::<usize>()
            {
                return Some(idx);
            }
        }
    }
    None
}

fn tensor_stored_bytes(t: &tensorfs::format::Tensor) -> u64 {
    let loc_bytes: u64 = t
        .locations()
        .into_iter()
        .map(|(_, at)| at.length)
        .sum();
    match &t.body {
        Body::Data(_) => loc_bytes.max(t.dtype.byte_len(&t.shape).unwrap_or(0)),
        Body::Encoded { .. } => loc_bytes,
    }
}

/// Compute exact physical `(total_stored_bytes, pinned_bytes, block_bytes)` directly from an LLM
/// checkpoint header's tensors (`layers.<N>.` / `blk.<N>.`), guaranteeing 100% total coverage
/// (`pinned_bytes + block_bytes.sum() == total_stored_bytes`).
///
/// Unknown block layout (`block_bytes.is_empty()`) reports `pinned_bytes == total_stored_bytes` so
/// an unknown layout can NEVER authorize `FullResident` under a tighter VRAM budget.
pub fn extract_llm_block_layout(
    header: &tensorfs::format::Header,
    component: &str,
) -> Option<(u64, u64, Vec<u64>)> {
    let comp = header.component(component)?;
    if comp.tensors.is_empty() {
        return None;
    }
    let mut by_layer: std::collections::BTreeMap<usize, u64> = std::collections::BTreeMap::new();
    let mut pinned: u64 = 0;
    let mut total: u64 = 0;
    for t in &comp.tensors {
        if tensorfs::precision::is_cpu_resident_tensor(&t.key) {
            continue;
        }
        let bytes = tensor_stored_bytes(t);
        total = total.saturating_add(bytes);
        if let Some(layer_idx) = parse_llm_layer_index(&t.key) {
            let entry = by_layer.entry(layer_idx).or_insert(0);
            *entry = entry.saturating_add(bytes);
        } else {
            pinned = pinned.saturating_add(bytes);
        }
    }
    let blocks: Vec<u64> = by_layer.into_values().collect();
    if blocks.is_empty() {
        Some((total, total, Vec::new()))
    } else {
        Some((total, pinned, blocks))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use serde_json::json;
    use tensorfs::format::{
        ClassRef, Component, Config, Dtype, Header, Location, Metadata, Tensor,
    };
    use tensorfs::store::Store;

    use super::*;

    fn put_wordlevel_tokenizer_json(store: &Store, marker_token: &str) -> tensorfs::format::ObjectRef {
        let bytes = serde_json::to_vec(&json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": { "type": "Whitespace" },
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": { "<unk>": 0, marker_token: 1 },
                "unk_token": "<unk>"
            }
        }))
        .unwrap();
        store.put_bytes(&bytes).unwrap()
    }

    fn make_dummy_tensor(key: &str, slot_idx: u64) -> Tensor {
        Tensor {
            key: key.to_owned(),
            dtype: Dtype::BF16,
            shape: vec![4, 4],
            body: Body::Data(Location {
                chunk: 0,
                offset: slot_idx * tensorfs::format::ALIGN,
                length: 32,
            }),
        }
    }

    #[test]
    fn system_prompt_and_h3_pe_assets_respect_selected_component_and_format_verbatim() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();
        let chunk_ref = store
            .put_bytes(&vec![0u8; (4 * tensorfs::format::ALIGN) as usize])
            .unwrap();

        // 1. Multi-component P-H3-Image-style checkpoint: `text_encoder` + `processor` carry a
        //    diffusion system prompt, while `prompt_upsampler` has none; selecting
        //    `Some("prompt_upsampler")` must NOT leak `text_encoder`/`processor`'s prompt!
        let mut te_assets = BTreeMap::new();
        te_assets.insert(
            "system_prompt.txt".into(),
            store.put_bytes(b"TE diffusion system prompt").unwrap(),
        );
        let mut proc_assets = BTreeMap::new();
        proc_assets.insert(
            "system_prompt.txt".into(),
            store.put_bytes(b"Generic processor prompt").unwrap(),
        );
        let mut pup_assets = BTreeMap::new();
        pup_assets.insert(
            "system_prompt.txt".into(),
            store.put_bytes(b"  Prompt upsampler system  \n").unwrap(),
        );

        let hdr_no_pup_sys = Header::new(
            vec![chunk_ref.clone()],
            None,
            vec![
                Component {
                    name: "text_encoder".into(),
                    class: ClassRef::new("transformers", "5", "Qwen3VLModel"),
                    config: Config::new(),
                    tensors: vec![make_dummy_tensor("model.language_model.embed_tokens.weight", 0)],
                    assets: te_assets.clone(),
                    config_file: None,
                },
                Component {
                    name: "processor".into(),
                    class: ClassRef::new("transformers", "5", "Qwen2VLProcessor"),
                    config: Config::new(),
                    tensors: vec![],
                    assets: proc_assets.clone(),
                    config_file: None,
                },
                Component {
                    name: "prompt_upsampler".into(),
                    class: ClassRef::new("transformers", "5", "Qwen3_5ForConditionalGeneration"),
                    config: Config::new(),
                    tensors: vec![
                        make_dummy_tensor("model.language_model.embed_tokens.weight", 1),
                        make_dummy_tensor("lm_head.weight", 2),
                    ],
                    assets: BTreeMap::new(),
                    config_file: None,
                },
            ],
            Metadata::new(),
        )
        .unwrap();
        let href = store.put_bytes(&hdr_no_pup_sys.to_cbor().unwrap()).unwrap();
        let ck_no_pup_sys = store.checkpoint(&href).unwrap();
        assert_eq!(
            load_checkpoint_system_prompt(&ck_no_pup_sys, Some("prompt_upsampler")),
            None
        );
        assert_eq!(
            load_checkpoint_system_prompt(&ck_no_pup_sys, Some("text_encoder")).as_deref(),
            Some("TE diffusion system prompt")
        );

        // When `prompt_upsampler_processor` carries `system_prompt.txt`, `Some("prompt_upsampler")`
        // finds it directly without touching `text_encoder`.
        let hdr_scoped_sys = Header::new(
            vec![chunk_ref.clone()],
            None,
            vec![
                Component {
                    name: "text_encoder".into(),
                    class: ClassRef::new("transformers", "5", "Qwen3VLModel"),
                    config: Config::new(),
                    tensors: vec![make_dummy_tensor("model.language_model.embed_tokens.weight", 0)],
                    assets: te_assets,
                    config_file: None,
                },
                Component {
                    name: "prompt_upsampler".into(),
                    class: ClassRef::new("transformers", "5", "Qwen3_5ForConditionalGeneration"),
                    config: Config::new(),
                    tensors: vec![
                        make_dummy_tensor("model.language_model.embed_tokens.weight", 1),
                        make_dummy_tensor("lm_head.weight", 2),
                    ],
                    assets: BTreeMap::new(),
                    config_file: None,
                },
                Component {
                    name: "prompt_upsampler_processor".into(),
                    class: ClassRef::new("transformers", "5", "Qwen3_5Processor"),
                    config: Config::new(),
                    tensors: vec![],
                    assets: pup_assets,
                    config_file: None,
                },
            ],
            Metadata::new(),
        )
        .unwrap();
        let href_scoped = store.put_bytes(&hdr_scoped_sys.to_cbor().unwrap()).unwrap();
        let ck_scoped = store.checkpoint(&href_scoped).unwrap();
        assert_eq!(
            load_checkpoint_system_prompt(&ck_scoped, Some("prompt_upsampler")).as_deref(),
            Some("Prompt upsampler system")
        );

        // 2. MiniMax-H3-Image-PE checkpoint (`prompt/t2i/*` + `prompt/edit/*`) loads verbatim and
        //    formats both T2I and Edit turns cleanly.
        let mut h3_assets = BTreeMap::new();
        h3_assets.insert(
            H3_IMAGE_PE_T2I_SYSTEM_ASSET.into(),
            store.put_bytes(b"  Verbatim T2I system rules.  \n").unwrap(),
        );
        h3_assets.insert(
            H3_IMAGE_PE_T2I_TASK_ASSET.into(),
            store
                .put_bytes(b"JSON schema: {{\"expanded_caption\": \"...\"}}\nInput: {}")
                .unwrap(),
        );
        h3_assets.insert(
            H3_IMAGE_PE_EDIT_TASK_ASSET.into(),
            store.put_bytes(b"Verbatim Edit task header.\n").unwrap(),
        );
        let hdr_h3 = Header::new(
            vec![chunk_ref],
            None,
            vec![Component {
                name: "model".into(),
                class: ClassRef::new("transformers", "5", "Qwen3_5ForConditionalGeneration"),
                config: Config::new(),
                tensors: vec![
                    make_dummy_tensor("model.language_model.embed_tokens.weight", 0),
                    make_dummy_tensor("lm_head.weight", 1),
                ],
                assets: h3_assets,
                config_file: None,
            }],
            Metadata::new(),
        )
        .unwrap();
        let href_h3 = store.put_bytes(&hdr_h3.to_cbor().unwrap()).unwrap();
        let ck_h3 = store.checkpoint(&href_h3).unwrap();
        assert_eq!(load_checkpoint_system_prompt(&ck_h3, Some("model")), None);
        let pe = load_checkpoint_h3_image_pe_assets(&ck_h3, Some("model"))
            .expect("must load MiniMax-H3-Image-PE assets from model component");
        assert_eq!(pe.t2i_system, "Verbatim T2I system rules.");

        let (t2i_sys, t2i_usr) = pe.format_turn("a glass fox at dusk", &[]);
        assert!(t2i_sys.contains(H3_IMAGE_PE_XHIGH_PREAMBLE));
        assert!(t2i_sys.contains("Verbatim T2I system rules."));
        assert!(t2i_sys.contains("Depict exactly what input_text asks for"));
        assert_eq!(
            t2i_usr,
            "JSON schema: {\"expanded_caption\": \"...\"}\nInput: a glass fox at dusk"
        );

        let (edit_sys, edit_usr) = pe.format_turn(
            "User Aspect Ratio Selection: 16:9\n\nreplace the mug with a brass lantern",
            &[(1024, 576), (800, 800)],
        );
        assert!(edit_sys.contains(H3_IMAGE_PE_XHIGH_PREAMBLE));
        assert!(edit_sys.contains("Depict exactly what the User Editing Instruction asks for"));
        assert!(edit_usr.starts_with("Verbatim Edit task header.\nReference Image Count:\n2 input image(s), labeled <Picture 1> through <Picture 2>."));
        assert!(edit_usr.contains("- <Picture 1> [aspect_ratio 16:9]<__media__>"));
        assert!(edit_usr.contains("- <Picture 2> [aspect_ratio 1:1]<__media__>"));
        assert!(edit_usr.contains("\"replace the mug with a brass lantern\""));
        assert!(edit_usr.contains("User Aspect Ratio Selection:\n16:9"));
    }

    #[test]
    fn scoped_processor_wins_for_tokenizer_and_vision_preprocessor_config() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();
        let chunk_ref = store
            .put_bytes(&vec![0u8; (4 * tensorfs::format::ALIGN) as usize])
            .unwrap();

        let te_tok = put_wordlevel_tokenizer_json(&store, "te_qwen3vl_tok");
        let pup_tok = put_wordlevel_tokenizer_json(&store, "pup_qwen35_tok");
        let te_pre = store
            .put_bytes(&serde_json::to_vec(&json!({ "min_pixels": 1111, "max_pixels": 2222 })).unwrap())
            .unwrap();
        let pup_proc = store
            .put_bytes(
                &serde_json::to_vec(&json!({
                    "image_processor": {
                        "min_pixels": 131072,
                        "max_pixels": 1003520,
                        "image_mean": [0.4, 0.4, 0.4],
                        "image_std": [0.2, 0.2, 0.2]
                    }
                }))
                .unwrap(),
            )
            .unwrap();

        let hdr = Header::new(
            vec![chunk_ref],
            None,
            vec![
                Component {
                    name: "processor".into(),
                    class: ClassRef::new("transformers", "5", "Qwen2VLProcessor"),
                    config: Config::new(),
                    tensors: vec![],
                    assets: BTreeMap::from([
                        ("tokenizer.json".into(), te_tok),
                        ("preprocessor_config.json".into(), te_pre),
                    ]),
                    config_file: None,
                },
                Component {
                    name: "prompt_upsampler".into(),
                    class: ClassRef::new("transformers", "5", "Qwen3_5ForConditionalGeneration"),
                    config: Config::new(),
                    tensors: vec![
                        make_dummy_tensor("model.language_model.embed_tokens.weight", 0),
                        make_dummy_tensor("lm_head.weight", 1),
                    ],
                    assets: BTreeMap::new(),
                    config_file: None,
                },
                Component {
                    name: "prompt_upsampler_processor".into(),
                    class: ClassRef::new("transformers", "5", "Qwen3_5Processor"),
                    config: Config::new(),
                    tensors: vec![],
                    assets: BTreeMap::from([
                        ("tokenizer.json".into(), pup_tok),
                        ("processor_config.json".into(), pup_proc),
                    ]),
                    config_file: None,
                },
            ],
            Metadata::new(),
        )
        .unwrap();
        let href = store.put_bytes(&hdr.to_cbor().unwrap()).unwrap();
        let ck = store.checkpoint(&href).unwrap();
        let pup = ck.header().component("prompt_upsampler").unwrap();

        let tok = load_cozytensors_llm_tokenizer(&ck, pup, &Json::Null)
            .expect("must load prompt_upsampler_processor tokenizer");
        assert!(tok.token_to_id("pup_qwen35_tok").is_some());
        assert!(tok.token_to_id("te_qwen3vl_tok").is_none());

        let mut vision = Qwen3VlVisionConfig::default_layout_config();
        apply_qwen3vl_preprocessor_overrides(&ck, pup, &mut vision);
        assert_eq!(vision.min_pixels, 131_072);
        assert_eq!(vision.max_pixels, 1_003_520);
        assert_eq!(vision.image_mean, [0.4, 0.4, 0.4]);
        assert_eq!(vision.image_std, [0.2, 0.2, 0.2]);
    }

    #[test]
    fn qwen35_has_mtp_draft_requires_physical_mtp_weights() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();
        let chunk_ref = store
            .put_bytes(&vec![0u8; (16 * tensorfs::format::ALIGN) as usize])
            .unwrap();
        let tok_ref = put_wordlevel_tokenizer_json(&store, "hello");
        let cfg: Config = json!({
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "model_type": "qwen3_5",
            "text_config": {
                "model_type": "qwen3_5_text",
                "vocab_size": 1024,
                "hidden_size": 512,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "intermediate_size": 1024,
                "full_attention_interval": 2,
                "linear_conv_kernel_dim": 4,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 4,
                "linear_key_head_dim": 128,
                "mtp_num_hidden_layers": 1
            }
        })
        .as_object()
        .unwrap()
        .clone();

        let mount_with_tensors = |keys: &[&str]| -> (CheckpointWeightStore, MountedNativeLlm) {
            let tensors: Vec<Tensor> = keys
                .iter()
                .enumerate()
                .map(|(idx, key)| make_dummy_tensor(key, idx as u64))
                .collect();
            let hdr = Header::new(
                vec![chunk_ref.clone()],
                None,
                vec![Component {
                    name: "prompt_upsampler".into(),
                    class: ClassRef::new("transformers", "5", "Qwen3_5ForConditionalGeneration"),
                    config: cfg.clone(),
                    tensors,
                    assets: BTreeMap::from([("tokenizer.json".into(), tok_ref.clone())]),
                    config_file: None,
                }],
                Metadata::new(),
            )
            .unwrap();
            let href = store.put_bytes(&hdr.to_cbor().unwrap()).unwrap();
            let ck = Arc::new(store.checkpoint(&href).unwrap());
            let wstore = CheckpointWeightStore::new();
            let mounted = mount_cozytensors_llm_into_store(
                &wstore,
                "model",
                &ck,
                Some("prompt_upsampler"),
                false,
            )
            .expect("mount Qwen3.5 checkpoint");
            (wstore, mounted)
        };

        // 1. Config declares `mtp_num_hidden_layers: 1` but MTP weights were stripped
        //    (e.g. `prunaai/p-h3-image:prompt_upsampler`) -> `has_mtp_draft` must be `false`.
        let (ws_stripped, stripped) = mount_with_tensors(&[
            "model.language_model.embed_tokens.weight",
            "model.language_model.layers.0.input_layernorm.weight",
            "model.language_model.layers.1.input_layernorm.weight",
            "lm_head.weight",
        ]);
        assert_eq!(stripped.retained_layers, 2);
        assert_eq!(
            stripped.config_json.get("has_mtp_draft").and_then(Json::as_bool),
            Some(false)
        );
        assert!(!has_mtp_draft_weights(&ws_stripped, "model", 2));

        // 2. Partial MTP weights (missing `eh_proj` / `mtp.fc.weight`) -> `has_mtp_draft` stays `false`.
        let (ws_partial, partial) = mount_with_tensors(&[
            "model.language_model.embed_tokens.weight",
            "model.language_model.layers.0.input_layernorm.weight",
            "model.language_model.layers.1.input_layernorm.weight",
            "lm_head.weight",
            "mtp.pre_fc_norm_embedding.weight",
        ]);
        assert_eq!(
            partial.config_json.get("has_mtp_draft").and_then(Json::as_bool),
            Some(false)
        );
        assert!(!has_mtp_draft_weights(&ws_partial, "model", 2));

        // 3. Real HF Qwen3.5 MTP weights (`mtp.pre_fc_norm_embedding.weight` + `mtp.fc.weight`,
        //    aliased to `mtp.enorm.weight` + `mtp.eh_proj.weight`) -> `has_mtp_draft` stays `true`.
        let (ws_hf_mtp, hf_mtp) = mount_with_tensors(&[
            "model.language_model.embed_tokens.weight",
            "model.language_model.layers.0.input_layernorm.weight",
            "model.language_model.layers.1.input_layernorm.weight",
            "lm_head.weight",
            "mtp.pre_fc_norm_embedding.weight",
            "mtp.fc.weight",
        ]);
        assert_eq!(
            hf_mtp.config_json.get("has_mtp_draft").and_then(Json::as_bool),
            Some(true)
        );
        assert!(has_mtp_draft_weights(&ws_hf_mtp, "model", 2));

        // 4. GGUF NextN MTP weights at `blk.{retained}.nextn.{enorm,eh_proj}.weight` -> `has_mtp_draft` stays `true`.
        let (ws_gguf_mtp, gguf_mtp) = mount_with_tensors(&[
            "token_embd.weight",
            "blk.0.attn_norm.weight",
            "blk.1.attn_norm.weight",
            "output.weight",
            "blk.2.nextn.enorm.weight",
            "blk.2.nextn.eh_proj.weight",
        ]);
        assert_eq!(gguf_mtp.retained_layers, 2);
        assert_eq!(
            gguf_mtp.config_json.get("has_mtp_draft").and_then(Json::as_bool),
            Some(true)
        );
        assert!(has_mtp_draft_weights(&ws_gguf_mtp, "model", 2));
        assert!(!has_mtp_draft_weights(&ws_gguf_mtp, "model", 3));
    }

    #[test]
    fn qwen4exp_gguf_kv_json_and_mmproj_parse_shipped_checkpoint_metadata() {
        // Exact metadata schema shipped in `openuncensored/qwen4-35b-a3b-uncensored@0.2.0`
        // (`Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf.json` + `mmproj-Qwen4-35B-A3B-Uncensored-BF16.gguf.json`).
        let kv = json!({
            "general.architecture": "qwen4exp",
            "qwen4exp.vocab_size": 248320,
            "qwen4exp.embedding_length": 2048,
            "qwen4exp.block_count": 40,
            "qwen4exp.full_attention_interval": 4,
            "qwen4exp.attention.head_count": 16,
            "qwen4exp.attention.head_count_kv": 2,
            "qwen4exp.attention.key_length": 256,
            "qwen4exp.rope.dimension_count": 64,
            "qwen4exp.rope.dimension_sections": [11, 11, 10, 0],
            "qwen4exp.rope.freq_base": 10000000.0,
            "qwen4exp.attention.layer_norm_rms_epsilon": 1e-6,
            "qwen4exp.ssm.conv_kernel": 4,
            "qwen4exp.ssm.state_size": 128,
            "qwen4exp.ssm.group_count": 16,
            "qwen4exp.ssm.time_step_rank": 32,
            "qwen4exp.hyper_connection.count": 4,
            "qwen4exp.hyper_connection.low_rank": 256,
            "qwen4exp.expert_count": 256,
            "qwen4exp.expert_used_count": 8,
            "qwen4exp.expert_feed_forward_length": 512,
            "qwen4exp.expert_shared_feed_forward_length": 512,
            "qwen4exp.attention.indexer.head_count": 4,
            "qwen4exp.attention.indexer.key_length": 128,
            "qwen4exp.attention.compress_ratios": [
                0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4,
                0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4
            ],
            "qwen4exp.attention.indexer.top_k": 2048,
            "qwen4exp.attention.indexer.rotary_dim": 64,
            "qwen4exp.ple.layers": [1],
            "qwen4exp.ple.ngram_size": 3,
            "qwen4exp.ple.heads_per_ngram": 8,
            "qwen4exp.embedding_length_per_layer_input": 128,
            "qwen4exp.ple.conv_kernel": 4,
            "qwen4exp.ple.layer_multipliers": [1, 2, 3],
            "qwen4exp.ple.head_offsets": [0, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200, 1300, 1400, 1500],
            "qwen4exp.ple.head_vocab_sizes": [100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100],
            "tokenizer.ggml.eos_token_id": 248044,
            "qwen4exp.context_length": 262144
        });
        let hf_json = gguf_kv_json_to_hf_json(&kv).expect("gguf_kv_json_to_hf_json succeeds");
        assert_eq!(hf_json["model_type"], json!("qwen4exp"));
        assert_eq!(DetectedTeArch::from_config_json(&hf_json), Some(DetectedTeArch::Qwen4Exp));
        assert_eq!(DetectedTeArch::Qwen4Exp.to_native_llm(), Some(NativeLlmArch::Qwen4));
        assert_eq!(NativeLlmArch::Qwen4.as_str(), "qwen4");

        let cfg = strassen_llm::qwen4::Qwen4Config::from_hf_config_json(
            serde_json::to_vec(&hf_json).unwrap().as_slice(),
        )
        .expect("Qwen4Config parses exact shipped qwen4exp GGUF metadata");
        assert_eq!(cfg.vocab_size, 248_320);
        assert_eq!(cfg.hidden_size, 2048);
        assert_eq!(cfg.trunk_layers, 40);
        assert_eq!(cfg.heads, 16);
        assert_eq!(cfg.kv_heads, 2);
        assert_eq!(cfg.head_dim, 256);
        assert_eq!(cfg.partial_rotary_dim, 64);
        assert_eq!(cfg.hc_count, 4);
        assert_eq!(cfg.hc_lowrank, 256);
        assert_eq!(cfg.num_experts, 256);
        assert_eq!(cfg.num_experts_per_tok, 8);
        assert_eq!(cfg.moe_intermediate_size, 512);
        assert_eq!(cfg.shared_expert_intermediate_size, 512);
        assert!(!cfg.zero_centered_rmsnorm);
        assert!(!cfg.gdn_repeat_interleave);
        let qsa = cfg.qsa.expect("QSA parsed");
        assert_eq!((qsa.indexer_heads, qsa.indexer_dim, qsa.kpool, qsa.top_k_tokens, qsa.rotary_dim), (4, 128, 4, 2048, 64));
        assert_eq!(qsa.top_k_blocks(), 512);
        let ple = cfg.ple.expect("PLE parsed");
        assert_eq!(ple.layers, vec![1]);
        assert_eq!((ple.ngram_size, ple.heads_per_ngram, ple.embd_dim, ple.conv_kernel), (3, 8, 128, 4));
        assert_eq!(ple.eos_token_id, 248_044);

        // Verify mmproj clip.vision.* GGUF metadata parses into Qwen3VlVisionConfig.
        let mm_kv = json!({
            "clip.projector_type": "qwen3vl_merger",
            "clip.vision.block_count": 27,
            "clip.vision.embedding_length": 1152,
            "clip.vision.attention.head_count": 16,
            "clip.vision.feed_forward_length": 4304,
            "clip.vision.projection_dim": 2048,
            "clip.vision.patch_size": 16,
            "clip.vision.spatial_merge_size": 2,
            "clip.vision.image_mean": [0.5, 0.5, 0.5],
            "clip.vision.image_std": [0.5, 0.5, 0.5]
        });
        let store = CheckpointWeightStore::new();
        let vis = build_qwen3vl_vision_config_from_mmproj_json(&store, "model", &mm_kv, 2048)
            .expect("mmproj clip.vision.* parses cleanly");
        assert_eq!(vis.depth, 27);
        assert_eq!(vis.hidden_size, 1152);
        assert_eq!(vis.num_heads, 16);
        assert_eq!(vis.intermediate_size, 4304);
        assert_eq!(vis.out_hidden_size, 2048);
        assert_eq!(vis.patch_size, 16);
        assert_eq!(vis.spatial_merge_size, 2);
        assert!(vis.deepstack_visual_indexes.is_empty());
    }

    #[test]
    fn extract_llm_block_layout_excludes_cpu_resident_ple_table() {
        assert!(tensorfs::precision::is_cpu_resident_tensor("per_layer_token_embd.weight"));
        assert!(!tensorfs::precision::is_cpu_resident_tensor("token_embd.weight"));
        assert!(!tensorfs::precision::is_cpu_resident_tensor("blk.0.ffn_up_exps.weight"));
    }

    #[test]
    fn normalize_gguf_kv_json_unwraps_tensorfs_v3_kv_array_envelope() {
        // Exact wire shape shipped in `openuncensored/qwen4-35b-a3b-uncensored@0.2.0`
        // (`Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf.json` & `mmproj-...gguf.json`).
        let v3_model = json!({
            "version": 3,
            "kv": [
                ["general.architecture", "string", "qwen4exp"],
                ["qwen4exp.block_count", "u32", 40],
                ["qwen4exp.embedding_length", "u32", 2048],
                ["qwen4exp.attention.head_count", "u32", 16],
                ["qwen4exp.attention.head_count_kv", "u32", 2],
                ["qwen4exp.attention.key_length", "u32", 256],
                ["qwen4exp.rope.dimension_count", "u32", 64],
                ["qwen4exp.rope.dimension_sections", "array", ["i32", [11, 11, 10, 0]]],
                ["qwen4exp.rope.freq_base", "f32", 10000000.0],
                ["qwen4exp.attention.layer_norm_rms_epsilon", "f32", 1e-6],
                ["qwen4exp.expert_count", "u32", 256],
                ["qwen4exp.expert_used_count", "u32", 8],
                ["qwen4exp.expert_feed_forward_length", "u32", 512],
                ["qwen4exp.expert_shared_feed_forward_length", "u32", 512],
                ["qwen4exp.hyper_connection.count", "u32", 4],
                ["qwen4exp.hyper_connection.low_rank", "u32", 256],
                ["qwen4exp.ple.layers", "array", ["i32", [1]]],
                ["tokenizer.ggml.tokens", "array", ["string", ["<|endoftext|>", "hello"]]],
                ["tokenizer.ggml.eos_token_id", "u32", 248044]
            ]
        });
        let flat = normalize_gguf_kv_json(v3_model);
        assert_eq!(DetectedTeArch::from_config_json(&flat), Some(DetectedTeArch::Qwen4Exp));
        assert_eq!(flat["qwen4exp.rope.dimension_sections"], json!([11, 11, 10, 0]));
        assert_eq!(flat["qwen4exp.ple.layers"], json!([1]));
        assert_eq!(flat["tokenizer.ggml.tokens"], json!(["<|endoftext|>", "hello"]));
        let hf = gguf_kv_json_to_hf_json(&flat).expect("v3 GGUF KV converts cleanly to HF JSON");
        assert_eq!(hf["num_hidden_layers"], json!(40));
        assert_eq!(hf["num_experts"], json!(256));

        let v3_mmproj = json!({
            "version": 3,
            "kv": [
                ["general.architecture", "string", "clip"],
                ["clip.projector_type", "string", "qwen3vl_merger"],
                ["clip.vision.block_count", "u32", 27],
                ["clip.vision.embedding_length", "u32", 1152],
                ["clip.vision.attention.head_count", "u32", 16],
                ["clip.vision.feed_forward_length", "u32", 4304],
                ["clip.vision.projection_dim", "u32", 2048],
                ["clip.vision.patch_size", "u32", 16],
                ["clip.vision.spatial_merge_size", "u32", 2],
                ["clip.vision.image_mean", "array", ["f32", [0.5, 0.5, 0.5]]],
                ["clip.vision.image_std", "array", ["f32", [0.5, 0.5, 0.5]]]
            ]
        });
        let flat_mm = normalize_gguf_kv_json(v3_mmproj);
        let store = CheckpointWeightStore::new();
        let vis = build_qwen3vl_vision_config_from_mmproj_json(&store, "model", &flat_mm, 2048)
            .expect("v3 mmproj GGUF KV parses into Qwen3VlVisionConfig");
        assert_eq!(vis.depth, 27);
        assert_eq!(vis.out_hidden_size, 2048);
    }
}
