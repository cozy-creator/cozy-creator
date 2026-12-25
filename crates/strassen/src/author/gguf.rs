//! Lazy GGUF v2/v3 header parser, metadata/tokenizer extractor, and mount options
//! (`strassen::author::gguf`). Strictly `#![forbid(unsafe_code)]`.
//!
//! Reads ONLY GGUF metadata KVs and tensor directory headers at mount time, producing lazy
//! `FileSlice` byte descriptors for `F32`, `F16`, `BF16`, `Q8_0`, and `Q4_K` tensors without
//! loading tensor payloads into host RAM.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::Arc;

use crate::author::net::{AuthorError, AuthorResult};
use crate::author::weights::{
    WeightKeyFilterFn, WeightKeyMapFn, hf_llm_to_gguf_key, is_lm_head_key,
};
use crate::exec::graph::WeightEncoding;
use crate::tokenizer::{GgufTokenizerMetadata, Tokenizer};

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const GGUF_DEFAULT_ALIGNMENT: u64 = 32;
const GGUF_MAX_DIMS: usize = 4;
const GGUF_MAX_NESTING_DEPTH: u32 = 8;
const GGUF_MAX_STRING_BYTES: usize = 64 * 1024 * 1024;
const GGUF_MAX_ARRAY_LEN: u64 = 4 << 20;
const GGUF_MAX_TOTAL_ARRAY_ELEMENTS: u64 = 16 << 20;

/// Parsed GGUF v2/v3 metadata value retaining all scalars, strings, and model/tokenizer arrays.
#[derive(Debug, Clone, PartialEq)]
pub enum GgufValue {
    Bool(bool),
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    Str(String),
    StrArray(Vec<String>),
    I32Array(Vec<i32>),
    U64Array(Vec<u64>),
    F32Array(Vec<f32>),
    BoolArray(Vec<bool>),
    Other,
}

impl GgufValue {
    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_u32(&self) -> Option<u32> {
        match *self {
            Self::U32(v) => Some(v),
            Self::I32(v) if v >= 0 => Some(v as u32),
            Self::U64(v) => u32::try_from(v).ok(),
            Self::I64(v) if v >= 0 => u32::try_from(v as u64).ok(),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U64(v) => Some(v),
            Self::U32(v) => Some(u64::from(v)),
            Self::I32(v) if v >= 0 => Some(v as u64),
            Self::I64(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }

    pub fn as_usize(&self) -> Option<usize> {
        self.as_u64().and_then(|v| usize::try_from(v).ok())
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            Self::F64(v) => Some(v as f32),
            Self::U32(v) => Some(v as f32),
            Self::I32(v) => Some(v as f32),
            Self::U64(v) => Some(v as f32),
            Self::I64(v) => Some(v as f32),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Self::F64(v) => Some(v),
            Self::F32(v) => Some(f64::from(v)),
            Self::U32(v) => Some(f64::from(v)),
            Self::I32(v) => Some(f64::from(v)),
            Self::U64(v) => Some(v as f64),
            Self::I64(v) => Some(v as f64),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_str_slice(&self) -> Option<&[String]> {
        match self {
            Self::StrArray(a) => Some(a.as_slice()),
            _ => None,
        }
    }

    pub fn as_i32_slice(&self) -> Option<&[i32]> {
        match self {
            Self::I32Array(a) => Some(a.as_slice()),
            _ => None,
        }
    }

    pub fn as_u64_slice(&self) -> Option<&[u64]> {
        match self {
            Self::U64Array(a) => Some(a.as_slice()),
            _ => None,
        }
    }

    pub fn as_f32_slice(&self) -> Option<&[f32]> {
        match self {
            Self::F32Array(a) => Some(a.as_slice()),
            _ => None,
        }
    }

    pub fn as_bool_slice(&self) -> Option<&[bool]> {
        match self {
            Self::BoolArray(a) => Some(a.as_slice()),
            _ => None,
        }
    }

    fn first_positive_usize(&self) -> Option<usize> {
        match self {
            Self::I32Array(a) => a.iter().copied().find(|&v| v > 0).map(|v| v as usize),
            Self::U64Array(a) => a
                .iter()
                .copied()
                .find(|&v| v > 0)
                .and_then(|v| usize::try_from(v).ok()),
            _ => self.as_usize().filter(|&v| v > 0),
        }
    }
}

/// Extracted architecture, geometry, and tokenizer metadata from a standalone GGUF v2/v3 file.
#[derive(Debug, Clone)]
pub struct GgufMetadata {
    pub version: u32,
    pub architecture: String,
    pub kv: BTreeMap<String, GgufValue>,
    /// The model's own layers: the file's `block_count` also counts its MTP head's.
    pub block_count: Option<usize>,
    /// Layers of its MTP head (`nextn_predict_layers`), which follow the model's own; 0 without a head.
    pub mtp_layers: usize,
    pub embedding_length: Option<usize>,
    pub head_count: Option<usize>,
    pub head_count_kv: Option<usize>,
    pub key_length: Option<usize>,
    pub value_length: Option<usize>,
    pub feed_forward_length: Option<usize>,
    pub rms_norm_eps: Option<f32>,
    pub rope_freq_base: Option<f32>,
    pub context_length: Option<usize>,
    pub vocab_size: Option<usize>,
    pub tie_word_embeddings: bool,
    pub has_qkv_bias: bool,
    pub tensor_count: usize,
}

impl GgufMetadata {
    /// Parse metadata and tensor directory headers from a GGUF file on disk (zero weight reads).
    pub fn from_file(path: impl AsRef<Path>) -> AuthorResult<Self> {
        let (meta, _) = parse_gguf_file(path.as_ref())?;
        Ok(meta)
    }

    /// Look up any raw GGUF metadata KV key.
    #[inline]
    pub fn get(&self, key: &str) -> Option<&GgufValue> {
        self.kv.get(key)
    }

    /// Look up an architecture-prefixed key (`"{architecture}.{suffix}"`).
    #[inline]
    pub fn arch_get(&self, suffix: &str) -> Option<&GgufValue> {
        if self.architecture.is_empty() {
            return None;
        }
        self.kv.get(&format!("{}.{suffix}", self.architecture))
    }

    /// Return `{arch}.rope.dimension_sections` (for Qwen3-VL / Qwen3.5 M-RoPE), if present.
    pub fn rope_dimension_sections(&self) -> Option<&[i32]> {
        self.arch_get("rope.dimension_sections")
            .and_then(GgufValue::as_i32_slice)
    }

    /// Return `tokenizer.chat_template`, if embedded in the GGUF file.
    pub fn chat_template(&self) -> Option<&str> {
        self.kv
            .get("tokenizer.chat_template")
            .and_then(GgufValue::as_str)
            .filter(|s| !s.trim().is_empty())
    }

    /// Extract [`GgufTokenizerMetadata`] from `tokenizer.ggml.*` and `tokenizer.chat_template`.
    pub fn tokenizer_metadata(&self) -> AuthorResult<GgufTokenizerMetadata> {
        let tokens = self
            .kv
            .get("tokenizer.ggml.tokens")
            .and_then(GgufValue::as_str_slice)
            .map(<[String]>::to_vec)
            .ok_or_else(|| AuthorError::InvalidOp {
                op: "GgufMetadata::tokenizer_metadata".into(),
                detail: "GGUF metadata missing `tokenizer.ggml.tokens`".into(),
            })?;
        if tokens.is_empty() {
            return Err(AuthorError::InvalidOp {
                op: "GgufMetadata::tokenizer_metadata".into(),
                detail: "GGUF metadata `tokenizer.ggml.tokens` is empty".into(),
            });
        }
        let model = self
            .kv
            .get("tokenizer.ggml.model")
            .and_then(GgufValue::as_str)
            .unwrap_or("gpt2")
            .to_owned();
        let pre = self
            .kv
            .get("tokenizer.ggml.pre")
            .and_then(GgufValue::as_str)
            .map(str::to_owned);
        let merges = self
            .kv
            .get("tokenizer.ggml.merges")
            .and_then(GgufValue::as_str_slice)
            .map(<[String]>::to_vec)
            .unwrap_or_default();
        let token_types = self
            .kv
            .get("tokenizer.ggml.token_type")
            .and_then(GgufValue::as_i32_slice)
            .map(<[i32]>::to_vec)
            .unwrap_or_default();
        let scores = self
            .kv
            .get("tokenizer.ggml.scores")
            .and_then(GgufValue::as_f32_slice)
            .map(<[f32]>::to_vec)
            .unwrap_or_default();

        Ok(GgufTokenizerMetadata {
            model,
            pre,
            tokens,
            merges,
            token_types,
            scores,
            bos_token_id: self
                .kv
                .get("tokenizer.ggml.bos_token_id")
                .and_then(GgufValue::as_u32),
            eos_token_id: self
                .kv
                .get("tokenizer.ggml.eos_token_id")
                .and_then(GgufValue::as_u32),
            eot_token_id: self
                .kv
                .get("tokenizer.ggml.eot_token_id")
                .and_then(GgufValue::as_u32),
            pad_token_id: self
                .kv
                .get("tokenizer.ggml.padding_token_id")
                .and_then(GgufValue::as_u32),
            unk_token_id: self
                .kv
                .get("tokenizer.ggml.unknown_token_id")
                .and_then(GgufValue::as_u32),
            add_bos_token: self
                .kv
                .get("tokenizer.ggml.add_bos_token")
                .and_then(GgufValue::as_bool),
            add_eos_token: self
                .kv
                .get("tokenizer.ggml.add_eos_token")
                .and_then(GgufValue::as_bool),
            add_space_prefix: self
                .kv
                .get("tokenizer.ggml.add_space_prefix")
                .and_then(GgufValue::as_bool),
            chat_template: self.chat_template().map(str::to_owned),
        })
    }

    /// Construct a pure-Rust [`Tokenizer`] directly from this GGUF file's embedded metadata.
    pub fn build_tokenizer(&self) -> AuthorResult<Tokenizer> {
        let meta = self.tokenizer_metadata()?;
        Tokenizer::from_gguf_metadata(&meta).map_err(AuthorError::Strassen)
    }

    /// Synthesize a standard HuggingFace-compatible `config.json` byte payload from this GGUF
    /// file's architecture metadata so standalone `.gguf` checkpoints initialize model configs
    /// (such as `Qwen3Config::from_hf_config_json`) without requiring a separate `config.json`.
    pub fn to_hf_config_json(&self) -> AuthorResult<Vec<u8>> {
        let mut obj = serde_json::Map::new();
        if !self.architecture.is_empty() {
            obj.insert(
                "model_type".into(),
                serde_json::Value::String(self.architecture.clone()),
            );
        }
        if let Some(v) = self.block_count {
            obj.insert("num_hidden_layers".into(), serde_json::json!(v));
        }
        if self.mtp_layers > 0 {
            obj.insert("mtp_num_hidden_layers".into(), serde_json::json!(self.mtp_layers));
        }
        if let Some(v) = self.embedding_length {
            obj.insert("hidden_size".into(), serde_json::json!(v));
        }
        if let Some(v) = self.head_count {
            obj.insert("num_attention_heads".into(), serde_json::json!(v));
        }
        if let Some(v) = self.head_count_kv.or(self.head_count) {
            obj.insert("num_key_value_heads".into(), serde_json::json!(v));
        }
        if let Some(v) = self.key_length {
            obj.insert("head_dim".into(), serde_json::json!(v));
        }
        if let Some(v) = self.feed_forward_length {
            obj.insert("intermediate_size".into(), serde_json::json!(v));
        }
        if let Some(v) = self.vocab_size {
            obj.insert("vocab_size".into(), serde_json::json!(v));
        }
        if let Some(v) = self.rms_norm_eps {
            obj.insert("rms_norm_eps".into(), serde_json::json!(v));
        }
        if let Some(v) = self.rope_freq_base {
            obj.insert("rope_theta".into(), serde_json::json!(v));
        }
        if let Some(v) = self.context_length {
            obj.insert("max_position_embeddings".into(), serde_json::json!(v));
        }
        obj.insert(
            "tie_word_embeddings".into(),
            serde_json::Value::Bool(self.tie_word_embeddings),
        );
        obj.insert(
            "attention_bias".into(),
            serde_json::Value::Bool(self.has_qkv_bias),
        );
        serde_json::to_vec(&serde_json::Value::Object(obj)).map_err(|e| AuthorError::InvalidOp {
            op: "GgufMetadata::to_hf_config_json".into(),
            detail: format!("serialize GGUF config json: {e}"),
        })
    }
}

/// Mount options for local `.gguf` model and `mmproj*.gguf` vision projector files.
#[derive(Clone, Default)]
pub struct GgufMountOptions {
    pub(crate) key_prefix: Option<String>,
    pub(crate) key_map: Option<WeightKeyMapFn>,
    pub(crate) key_filter: Option<WeightKeyFilterFn>,
}

impl GgufMountOptions {
    pub fn new() -> Self {
        Self::default()
    }

    /// Prepend `prefix` to mounted tensor keys (e.g., `"vision."` when mounting a separate
    /// `mmproj*.gguf` vision projector alongside an LLM slot).
    pub fn with_key_prefix(mut self, prefix: impl Into<String>) -> Self {
        let p = prefix.into();
        self.key_prefix = (!p.is_empty()).then_some(p);
        self
    }

    /// Attach a read-only logical key alias mapper.
    pub fn with_key_map<F>(mut self, f: F) -> Self
    where
        F: Fn(&str) -> Option<String> + Send + Sync + 'static,
    {
        self.key_map = Some(match self.key_map.take() {
            Some(prev) => Arc::new(move |k| prev(k).or_else(|| f(k))),
            None => Arc::new(f),
        });
        self
    }

    /// Alias HuggingFace LLM tensor keys onto canonical GGUF logical names when present.
    pub fn with_hf_llm_aliases(self) -> Self {
        self.with_key_map(hf_llm_to_gguf_key)
    }

    /// Attach a key filter predicate; tensors failing the predicate on either raw or mapped key
    /// are omitted from the mounted slot.
    pub fn with_key_filter<F>(mut self, f: F) -> Self
    where
        F: Fn(&str) -> bool + Send + Sync + 'static,
    {
        self.key_filter = Some(match self.key_filter.take() {
            Some(prev) => Arc::new(move |k| prev(k) && f(k)),
            None => Arc::new(f),
        });
        self
    }

    /// Exclude all LM head weights (`output.*`, `lm_head.*`) from this mount to guarantee headless
    /// text-encoder execution cannot touch LM head weights.
    pub fn without_lm_head(self) -> Self {
        self.with_key_filter(|k| !is_lm_head_key(k))
    }
}

/// One parsed tensor entry from a GGUF file header.
#[derive(Debug, Clone)]
pub(crate) struct ParsedGgufTensor {
    pub name: String,
    /// Logical row-major shape (`dims_ggml` reversed: `[out_features, in_features]` / `[vocab, hidden]`).
    pub shape: Vec<usize>,
    pub ggml_type: u32,
    pub ggml_type_name: &'static str,
    pub encoding: Option<WeightEncoding>,
    pub file_offset: u64,
    pub byte_len: usize,
}

/// Exact GGML type traits `(name, block_size, type_bytes, supported_strassen_encoding)` locked to
/// `llama.cpp` `b13235` (`ggml.h` / `ggml.c`).
fn ggml_type_traits(id: u32) -> Option<(&'static str, u64, u64, Option<WeightEncoding>)> {
    Some(match id {
        0 => ("F32", 1, 4, Some(WeightEncoding::F32)),
        1 => ("F16", 1, 2, Some(WeightEncoding::F16)),
        2 => ("Q4_0", 32, 18, Some(WeightEncoding::GgmlQ4_0)),
        3 => ("Q4_1", 32, 20, Some(WeightEncoding::GgmlQ4_1)),
        6 => ("Q5_0", 32, 22, Some(WeightEncoding::GgmlQ5_0)),
        7 => ("Q5_1", 32, 24, Some(WeightEncoding::GgmlQ5_1)),
        8 => ("Q8_0", 32, 34, Some(WeightEncoding::GgmlQ8_0)),
        9 => ("Q8_1", 32, 36, None),
        10 => ("Q2_K", 256, 84, None),
        11 => ("Q3_K", 256, 110, None),
        12 => ("Q4_K", 256, 144, Some(WeightEncoding::GgmlQ4K)),
        13 => ("Q5_K", 256, 176, Some(WeightEncoding::GgmlQ5K)),
        14 => ("Q6_K", 256, 210, Some(WeightEncoding::GgmlQ6K)),
        15 => ("Q8_K", 256, 292, None),
        16 => ("IQ2_XXS", 256, 66, None),
        17 => ("IQ2_XS", 256, 74, None),
        18 => ("IQ3_XXS", 256, 98, None),
        19 => ("IQ1_S", 256, 50, None),
        20 => ("IQ4_NL", 32, 18, None),
        21 => ("IQ3_S", 256, 110, None),
        22 => ("IQ2_S", 256, 82, None),
        23 => ("IQ4_XS", 256, 136, None),
        24 => ("I8", 1, 1, None),
        25 => ("I16", 1, 2, None),
        26 => ("I32", 1, 4, None),
        27 => ("I64", 1, 8, None),
        28 => ("F64", 1, 8, None),
        29 => ("IQ1_M", 256, 56, None),
        30 => ("BF16", 1, 2, Some(WeightEncoding::Bf16)),
        34 => ("TQ1_0", 256, 54, None),
        35 => ("TQ2_0", 256, 66, None),
        39 => ("MXFP4", 32, 17, None),
        40 => ("NVFP4", 64, 36, None),
        41 => ("Q1_0", 128, 18, None),
        42 => ("Q2_0", 64, 18, None),
        43 => ("F8_E4M3", 1, 1, None),
        _ => return None,
    })
}

fn read_u8<R: Read>(r: &mut R) -> io::Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}

fn read_u16<R: Read>(r: &mut R) -> io::Result<u16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
}

fn read_u32<R: Read>(r: &mut R) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_gguf_str<R: Read>(r: &mut R) -> io::Result<String> {
    let raw_len = read_u64(r)?;
    let len = usize::try_from(raw_len).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("GGUF string length {raw_len} overflows usize"),
        )
    })?;
    if len > GGUF_MAX_STRING_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("GGUF string length {len} exceeds cap {GGUF_MAX_STRING_BYTES}"),
        ));
    }
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn should_keep_array_key(key: &str) -> bool {
    matches!(
        key,
        "tokenizer.ggml.tokens"
            | "tokenizer.ggml.merges"
            | "tokenizer.ggml.token_type"
            | "tokenizer.ggml.scores"
    ) || key.ends_with(".rope.dimension_sections")
        || key.ends_with(".attention.head_count_kv")
        || key.ends_with(".attention.head_count")
        || key.ends_with(".attention.sliding_window_pattern")
        || key.ends_with(".attention.recurrent_layers")
        || key.ends_with(".attention.compress_ratios")
        || key.ends_with(".feed_forward_length")
        || key.ends_with(".expert_feed_forward_length")
        || key.ends_with(".ple.layers")
        || key.ends_with(".ple.layer_multipliers")
        || key.ends_with(".ple.head_offsets")
        || key.ends_with(".ple.head_vocab_sizes")
        || key.starts_with("clip.vision.")
        || key.starts_with("comfy.gguf.orig_shape.")
}

fn skip_gguf_value<R: Read>(
    r: &mut R,
    vtype: u32,
    depth: u32,
    total_array_elems: &mut u64,
) -> io::Result<()> {
    match vtype {
        0 | 1 | 7 => {
            let _ = read_u8(r)?;
        }
        2 | 3 => {
            let _ = read_u16(r)?;
        }
        4..=6 => {
            let _ = read_u32(r)?;
        }
        10..=12 => {
            let _ = read_u64(r)?;
        }
        8 => {
            let _ = read_gguf_str(r)?;
        }
        9 => {
            if depth >= GGUF_MAX_NESTING_DEPTH {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "GGUF array nesting exceeds max depth",
                ));
            }
            let elem_type = read_u32(r)?;
            let count = read_u64(r)?;
            if count > GGUF_MAX_ARRAY_LEN {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("GGUF array length {count} exceeds cap {GGUF_MAX_ARRAY_LEN}"),
                ));
            }
            *total_array_elems = total_array_elems
                .checked_add(count)
                .filter(|&t| t <= GGUF_MAX_TOTAL_ARRAY_ELEMENTS)
                .ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        "GGUF cumulative array element count exceeds cap",
                    )
                })?;
            for _ in 0..count {
                skip_gguf_value(r, elem_type, depth + 1, total_array_elems)?;
            }
        }
        other => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unknown GGUF value type {other}"),
            ));
        }
    }
    Ok(())
}

fn read_gguf_value<R: Read>(
    r: &mut R,
    vtype: u32,
    keep_array: bool,
    total_array_elems: &mut u64,
) -> io::Result<GgufValue> {
    match vtype {
        0 => Ok(GgufValue::U32(u32::from(read_u8(r)?))),
        1 => Ok(GgufValue::I32(i32::from(read_u8(r)? as i8))),
        2 => Ok(GgufValue::U32(u32::from(read_u16(r)?))),
        3 => Ok(GgufValue::I32(i32::from(read_u16(r)? as i16))),
        4 => Ok(GgufValue::U32(read_u32(r)?)),
        5 => Ok(GgufValue::I32(read_u32(r)? as i32)),
        6 => Ok(GgufValue::F32(f32::from_bits(read_u32(r)?))),
        7 => match read_u8(r)? {
            0 => Ok(GgufValue::Bool(false)),
            1 => Ok(GgufValue::Bool(true)),
            other => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid GGUF bool byte {other}"),
            )),
        },
        8 => Ok(GgufValue::Str(read_gguf_str(r)?)),
        10 => Ok(GgufValue::U64(read_u64(r)?)),
        11 => Ok(GgufValue::I64(read_u64(r)? as i64)),
        12 => Ok(GgufValue::F64(f64::from_bits(read_u64(r)?))),
        9 => {
            let elem_type = read_u32(r)?;
            let count = read_u64(r)?;
            if count > GGUF_MAX_ARRAY_LEN {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("GGUF array length {count} exceeds cap {GGUF_MAX_ARRAY_LEN}"),
                ));
            }
            *total_array_elems = total_array_elems
                .checked_add(count)
                .filter(|&t| t <= GGUF_MAX_TOTAL_ARRAY_ELEMENTS)
                .ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        "GGUF cumulative array element count exceeds cap",
                    )
                })?;
            let count_usize = usize::try_from(count).map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidData, "GGUF array length overflow")
            })?;
            if keep_array && elem_type == 8 {
                let mut arr = Vec::with_capacity(count_usize);
                for _ in 0..count_usize {
                    arr.push(read_gguf_str(r)?);
                }
                Ok(GgufValue::StrArray(arr))
            } else if keep_array && matches!(elem_type, 10 | 11) {
                let mut arr = Vec::with_capacity(count_usize);
                for _ in 0..count_usize {
                    arr.push(read_u64(r)?);
                }
                Ok(GgufValue::U64Array(arr))
            } else if keep_array && matches!(elem_type, 0..=5) {
                let mut arr = Vec::with_capacity(count_usize);
                for _ in 0..count_usize {
                    let v = match elem_type {
                        0 => i32::from(read_u8(r)?),
                        1 => i32::from(read_u8(r)? as i8),
                        2 => i32::from(read_u16(r)?),
                        3 => i32::from(read_u16(r)? as i16),
                        4 | 5 => read_u32(r)? as i32,
                        _ => unreachable!(),
                    };
                    arr.push(v);
                }
                Ok(GgufValue::I32Array(arr))
            } else if keep_array && elem_type == 6 {
                let mut arr = Vec::with_capacity(count_usize);
                for _ in 0..count_usize {
                    arr.push(f32::from_bits(read_u32(r)?));
                }
                Ok(GgufValue::F32Array(arr))
            } else if keep_array && elem_type == 7 {
                let mut arr = Vec::with_capacity(count_usize);
                for _ in 0..count_usize {
                    arr.push(read_u8(r)? != 0);
                }
                Ok(GgufValue::BoolArray(arr))
            } else {
                for _ in 0..count {
                    skip_gguf_value(r, elem_type, 1, total_array_elems)?;
                }
                Ok(GgufValue::Other)
            }
        }
        other => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unknown GGUF value type {other}"),
        )),
    }
}

/// Parse a GGUF v2/v3 header and tensor directory lazily from disk, validating magic, version,
/// alignment, tensor shapes, block divisibility, file bounds, and non-overlapping payload spans.
pub(crate) fn parse_gguf_file(
    path: &Path,
) -> AuthorResult<(GgufMetadata, Vec<ParsedGgufTensor>)> {
    let op = || format!("CheckpointWeightStore::mount_gguf_file('{}')", path.display());
    let file = File::open(path).map_err(|e| AuthorError::InvalidOp {
        op: op(),
        detail: format!("open GGUF file: {e}"),
    })?;
    let file_len = file
        .metadata()
        .map_err(|e| AuthorError::InvalidOp {
            op: op(),
            detail: format!("stat GGUF file: {e}"),
        })?
        .len();
    if file_len < 24 {
        return Err(AuthorError::InvalidOp {
            op: op(),
            detail: format!("truncated GGUF file ({file_len} bytes)"),
        });
    }

    let mut r = BufReader::with_capacity(256 * 1024, file);
    r.seek(SeekFrom::Start(0))
        .map_err(|e| AuthorError::InvalidOp {
            op: op(),
            detail: format!("seek GGUF start: {e}"),
        })?;

    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)
        .map_err(|e| AuthorError::InvalidOp {
            op: op(),
            detail: format!("read GGUF magic: {e}"),
        })?;
    if &magic != GGUF_MAGIC {
        return Err(AuthorError::InvalidOp {
            op: op(),
            detail: format!("not a GGUF file (bad magic {:?})", magic),
        });
    }

    let version = read_u32(&mut r).map_err(|e| AuthorError::InvalidOp {
        op: op(),
        detail: format!("read GGUF version: {e}"),
    })?;
    if version != 2 && version != 3 {
        let hint = if matches!(version.swap_bytes(), 1..=3) {
            " (big-endian GGUF is unsupported)"
        } else {
            ""
        };
        return Err(AuthorError::InvalidOp {
            op: op(),
            detail: format!("unsupported GGUF version {version}{hint}; expected v2 or v3"),
        });
    }

    let tensor_count_u64 = read_u64(&mut r).map_err(|e| AuthorError::InvalidOp {
        op: op(),
        detail: format!("read GGUF tensor count: {e}"),
    })?;
    let kv_count_u64 = read_u64(&mut r).map_err(|e| AuthorError::InvalidOp {
        op: op(),
        detail: format!("read GGUF KV count: {e}"),
    })?;
    if tensor_count_u64 > file_len || kv_count_u64 > file_len {
        return Err(AuthorError::InvalidOp {
            op: op(),
            detail: format!(
                "GGUF header claims {tensor_count_u64} tensors and {kv_count_u64} KVs in {file_len}-byte file"
            ),
        });
    }
    let tensor_count = usize::try_from(tensor_count_u64).map_err(|_| AuthorError::InvalidOp {
        op: op(),
        detail: "GGUF tensor count overflows usize".into(),
    })?;
    let kv_count = usize::try_from(kv_count_u64).map_err(|_| AuthorError::InvalidOp {
        op: op(),
        detail: "GGUF KV count overflows usize".into(),
    })?;

    let mut kv = BTreeMap::new();
    let mut total_array_elems = 0u64;
    for _ in 0..kv_count {
        let key = read_gguf_str(&mut r).map_err(|e| AuthorError::InvalidOp {
            op: op(),
            detail: format!("read GGUF KV key: {e}"),
        })?;
        let vtype = read_u32(&mut r).map_err(|e| AuthorError::InvalidOp {
            op: op(),
            detail: format!("read GGUF KV '{key}' value type: {e}"),
        })?;
        let keep = should_keep_array_key(&key);
        let val = read_gguf_value(&mut r, vtype, keep, &mut total_array_elems).map_err(|e| {
            AuthorError::InvalidOp {
                op: op(),
                detail: format!("read GGUF KV '{key}': {e}"),
            }
        })?;
        if kv.insert(key.clone(), val).is_some() {
            return Err(AuthorError::InvalidOp {
                op: op(),
                detail: format!("duplicate GGUF metadata key '{key}'"),
            });
        }
    }

    if let Some(split_count) = kv.get("split.count").and_then(GgufValue::as_u64)
        && split_count > 1
    {
        return Err(AuthorError::InvalidOp {
            op: op(),
            detail: format!(
                "split GGUF ({split_count} shards) is unsupported; merge shards into one .gguf file first"
            ),
        });
    }

    let alignment = match kv.get("general.alignment") {
        None => GGUF_DEFAULT_ALIGNMENT,
        Some(v) => {
            let a = v.as_u64().ok_or_else(|| AuthorError::InvalidOp {
                op: op(),
                detail: format!("invalid general.alignment value {v:?}"),
            })?;
            if a == 0 || !a.is_power_of_two() {
                return Err(AuthorError::InvalidOp {
                    op: op(),
                    detail: format!("general.alignment must be a power of two, got {a}"),
                });
            }
            a
        }
    };

    struct RawTensorHeader {
        name: String,
        ne: Vec<u64>,
        ggml_type: u32,
        rel_offset: u64,
    }

    let mut raw_tensors = Vec::with_capacity(tensor_count);
    let mut seen_names = BTreeSet::new();
    for _ in 0..tensor_count {
        let name = read_gguf_str(&mut r).map_err(|e| AuthorError::InvalidOp {
            op: op(),
            detail: format!("read GGUF tensor name: {e}"),
        })?;
        if !seen_names.insert(name.clone()) {
            return Err(AuthorError::InvalidOp {
                op: op(),
                detail: format!("duplicate GGUF tensor '{name}'"),
            });
        }
        let n_dims = read_u32(&mut r).map_err(|e| AuthorError::InvalidOp {
            op: op(),
            detail: format!("tensor '{name}': read n_dims: {e}"),
        })? as usize;
        if n_dims == 0 || n_dims > GGUF_MAX_DIMS {
            return Err(AuthorError::InvalidOp {
                op: op(),
                detail: format!(
                    "tensor '{name}': invalid GGUF rank {n_dims} (expected 1..={GGUF_MAX_DIMS})"
                ),
            });
        }
        let mut ne = Vec::with_capacity(n_dims);
        for _ in 0..n_dims {
            ne.push(read_u64(&mut r).map_err(|e| AuthorError::InvalidOp {
                op: op(),
                detail: format!("tensor '{name}': read dim: {e}"),
            })?);
        }
        let ggml_type = read_u32(&mut r).map_err(|e| AuthorError::InvalidOp {
            op: op(),
            detail: format!("tensor '{name}': read ggml_type: {e}"),
        })?;
        let rel_offset = read_u64(&mut r).map_err(|e| AuthorError::InvalidOp {
            op: op(),
            detail: format!("tensor '{name}': read offset: {e}"),
        })?;
        raw_tensors.push(RawTensorHeader {
            name,
            ne,
            ggml_type,
            rel_offset,
        });
    }

    let dir_end = r.stream_position().map_err(|e| AuthorError::InvalidOp {
        op: op(),
        detail: format!("query GGUF header position: {e}"),
    })?;
    let data_base = dir_end
        .checked_next_multiple_of(alignment)
        .ok_or_else(|| AuthorError::InvalidOp {
            op: op(),
            detail: "GGUF aligned data_base overflow".into(),
        })?;
    if data_base > file_len {
        return Err(AuthorError::InvalidOp {
            op: op(),
            detail: format!("GGUF header ({data_base} B) exceeds file size ({file_len} B)"),
        });
    }

    let mut parsed = Vec::with_capacity(raw_tensors.len());
    let mut spans: Vec<(u64, u64, String)> = Vec::with_capacity(raw_tensors.len());
    let mut has_token_embd = false;
    let mut has_output_weight = false;
    let mut has_qkv_bias = false;
    let mut token_embd_vocab: Option<usize> = None;
    let mut output_vocab: Option<usize> = None;

    for raw in raw_tensors {
        let Some((type_name, block_size, type_bytes, encoding)) = ggml_type_traits(raw.ggml_type)
        else {
            return Err(AuthorError::InvalidOp {
                op: op(),
                detail: format!(
                    "tensor '{}': unknown GGML type id {}",
                    raw.name, raw.ggml_type
                ),
            });
        };

        let ne0 = raw.ne[0];
        if ne0 == 0 || !ne0.is_multiple_of(block_size) {
            return Err(AuthorError::InvalidOp {
                op: op(),
                detail: format!(
                    "tensor '{}': GGML inner dim ne[0]={ne0} must be a positive multiple of {type_name} block_size={block_size}",
                    raw.name
                ),
            });
        }
        let numel = raw
            .ne
            .iter()
            .try_fold(1u64, |acc, &d| {
                if d == 0 {
                    None
                } else {
                    acc.checked_mul(d)
                }
            })
            .ok_or_else(|| AuthorError::InvalidOp {
                op: op(),
                detail: format!(
                    "tensor '{}': invalid or overflowing dims {:?}",
                    raw.name, raw.ne
                ),
            })?;
        let nbytes_u64 = (numel / block_size)
            .checked_mul(type_bytes)
            .ok_or_else(|| AuthorError::InvalidOp {
                op: op(),
                detail: format!("tensor '{}': byte length overflow", raw.name),
            })?;
        let byte_len = usize::try_from(nbytes_u64).map_err(|_| AuthorError::InvalidOp {
            op: op(),
            detail: format!("tensor '{}': byte length {nbytes_u64} exceeds usize", raw.name),
        })?;
        let abs_start = data_base
            .checked_add(raw.rel_offset)
            .ok_or_else(|| AuthorError::InvalidOp {
                op: op(),
                detail: format!("tensor '{}': file offset overflow", raw.name),
            })?;
        let abs_end = abs_start
            .checked_add(nbytes_u64)
            .ok_or_else(|| AuthorError::InvalidOp {
                op: op(),
                detail: format!("tensor '{}': file end offset overflow", raw.name),
            })?;
        if abs_end > file_len {
            return Err(AuthorError::InvalidOp {
                op: op(),
                detail: format!(
                    "tensor '{}': byte range [{abs_start}..{abs_end}) exceeds file size ({file_len} B)",
                    raw.name
                ),
            });
        }
        spans.push((abs_start, abs_end, raw.name.clone()));

        // Reverse GGML's column-major `ne[0..rank]` into canonical row-major `[out, in]`.
        let mut shape = Vec::with_capacity(raw.ne.len());
        for &d in raw.ne.iter().rev() {
            let dim = usize::try_from(d).map_err(|_| AuthorError::InvalidOp {
                op: op(),
                detail: format!("tensor '{}': dimension {d} overflows usize", raw.name),
            })?;
            shape.push(dim);
        }

        if raw.name == "token_embd.weight" {
            has_token_embd = true;
            if shape.len() == 2 {
                token_embd_vocab = Some(shape[0]);
            }
        } else if raw.name == "output.weight" {
            has_output_weight = true;
            if shape.len() == 2 {
                output_vocab = Some(shape[0]);
            }
        } else if raw.name == "blk.0.attn_q.bias" || raw.name == "blk.0.attn_qkv.bias" {
            has_qkv_bias = true;
        }

        parsed.push(ParsedGgufTensor {
            name: raw.name,
            shape,
            ggml_type: raw.ggml_type,
            ggml_type_name: type_name,
            encoding,
            file_offset: abs_start,
            byte_len,
        });
    }

    spans.sort_unstable_by_key(|s| (s.0, s.1));
    if let Some(pair) = spans.windows(2).find(|w| w[0].1 > w[1].0) {
        return Err(AuthorError::InvalidOp {
            op: op(),
            detail: format!(
                "overlapping GGUF tensor payloads: '{}' [{}..{}] overlaps '{}' [{}..{}]",
                pair[0].2, pair[0].0, pair[0].1, pair[1].2, pair[1].0, pair[1].1
            ),
        });
    }

    let architecture = kv
        .get("general.architecture")
        .and_then(GgufValue::as_str)
        .unwrap_or("")
        .to_owned();
    let arch_get = |suffix: &str| -> Option<&GgufValue> {
        if architecture.is_empty() {
            None
        } else {
            kv.get(&format!("{architecture}.{suffix}"))
        }
    };

    let mtp_layers = arch_get("nextn_predict_layers").and_then(GgufValue::as_usize).unwrap_or(0);
    let block_count = arch_get("block_count")
        .and_then(GgufValue::as_usize)
        .map(|all| all.saturating_sub(mtp_layers));
    let embedding_length = arch_get("embedding_length").and_then(GgufValue::as_usize);
    let head_count = arch_get("attention.head_count").and_then(GgufValue::first_positive_usize);
    let head_count_kv = arch_get("attention.head_count_kv")
        .and_then(GgufValue::first_positive_usize)
        .or(head_count);
    let key_length = arch_get("attention.key_length")
        .and_then(GgufValue::as_usize)
        .or_else(|| {
            let (e, h) = (embedding_length?, head_count?);
            (h > 0 && e.is_multiple_of(h)).then_some(e / h)
        });
    let value_length = arch_get("attention.value_length")
        .and_then(GgufValue::as_usize)
        .or(key_length);
    let feed_forward_length =
        arch_get("feed_forward_length").and_then(GgufValue::first_positive_usize);
    let rms_norm_eps = arch_get("attention.layer_norm_rms_epsilon").and_then(GgufValue::as_f32);
    let rope_freq_base = arch_get("rope.freq_base").and_then(GgufValue::as_f32);
    let context_length = arch_get("context_length").and_then(GgufValue::as_usize);
    let vocab_size = output_vocab
        .or(token_embd_vocab)
        .or_else(|| arch_get("vocab_size").and_then(GgufValue::as_usize))
        .or_else(|| {
            kv.get("tokenizer.ggml.tokens")
                .and_then(GgufValue::as_str_slice)
                .map(<[String]>::len)
                .filter(|&n| n > 0)
        });
    let tie_word_embeddings = arch_get("tie_word_embeddings")
        .and_then(GgufValue::as_bool)
        .unwrap_or(has_token_embd && !has_output_weight);

    let metadata = GgufMetadata {
        version,
        architecture,
        kv,
        block_count,
        mtp_layers,
        embedding_length,
        head_count,
        head_count_kv,
        key_length,
        value_length,
        feed_forward_length,
        rms_norm_eps,
        rope_freq_base,
        context_length,
        vocab_size,
        tie_word_embeddings,
        has_qkv_bias,
        tensor_count: parsed.len(),
    };

    Ok((metadata, parsed))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::author::net::WeightResolver;
    use crate::author::weights::CheckpointWeightStore;
    use crate::exec::cuda_backend::WeightByteSource;

    fn write_gguf_string(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    enum TestKv<'a> {
        Str(&'a str, &'a str),
        U32(&'a str, u32),
        F32(&'a str, f32),
        StrArr(&'a str, &'a [&'a str]),
        I32Arr(&'a str, &'a [i32]),
    }

    struct TestTensor<'a> {
        name: &'a str,
        /// GGML order `ne[0..rank]` (innermost first!).
        ne: &'a [u64],
        ggml_type: u32,
        bytes: Vec<u8>,
    }

    fn build_test_gguf(version: u32, kvs: &[TestKv<'_>], tensors: &[TestTensor<'_>]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&version.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
        for kv in kvs {
            match *kv {
                TestKv::Str(k, v) => {
                    write_gguf_string(&mut out, k);
                    out.extend_from_slice(&8u32.to_le_bytes());
                    write_gguf_string(&mut out, v);
                }
                TestKv::U32(k, v) => {
                    write_gguf_string(&mut out, k);
                    out.extend_from_slice(&4u32.to_le_bytes());
                    out.extend_from_slice(&v.to_le_bytes());
                }
                TestKv::F32(k, v) => {
                    write_gguf_string(&mut out, k);
                    out.extend_from_slice(&6u32.to_le_bytes());
                    out.extend_from_slice(&v.to_le_bytes());
                }
                TestKv::StrArr(k, items) => {
                    write_gguf_string(&mut out, k);
                    out.extend_from_slice(&9u32.to_le_bytes());
                    out.extend_from_slice(&8u32.to_le_bytes());
                    out.extend_from_slice(&(items.len() as u64).to_le_bytes());
                    for s in items {
                        write_gguf_string(&mut out, s);
                    }
                }
                TestKv::I32Arr(k, items) => {
                    write_gguf_string(&mut out, k);
                    out.extend_from_slice(&9u32.to_le_bytes());
                    out.extend_from_slice(&5u32.to_le_bytes());
                    out.extend_from_slice(&(items.len() as u64).to_le_bytes());
                    for &v in items {
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                }
            }
        }
        let align = 32u64;
        let mut offset = 0u64;
        let mut offsets = Vec::with_capacity(tensors.len());
        for t in tensors {
            write_gguf_string(&mut out, t.name);
            out.extend_from_slice(&(t.ne.len() as u32).to_le_bytes());
            for &d in t.ne {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&t.ggml_type.to_le_bytes());
            out.extend_from_slice(&offset.to_le_bytes());
            offsets.push(offset);
            offset = (offset + t.bytes.len() as u64).next_multiple_of(align);
        }
        let data_base = (out.len() as u64).next_multiple_of(align) as usize;
        out.resize(data_base, 0);
        for (t, rel_off) in tensors.iter().zip(offsets) {
            let start = data_base + rel_off as usize;
            if out.len() < start {
                out.resize(start, 0);
            }
            out.extend_from_slice(&t.bytes);
        }
        out
    }

    #[test]
    fn mounts_gguf_v3_lazily_extracts_metadata_tokenizer_and_strips_lm_head() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("qwen3-mini.gguf");

        // Q8_0 [vocab=4, hidden=32] => ne=[32, 4], 4 * 34 = 136 bytes.
        let mut emb_bytes = vec![0u8; 4 * 34];
        for (i, b) in emb_bytes.iter_mut().enumerate() {
            *b = (i % 251) as u8;
        }
        // Q4_K [out=2, in=256] => ne=[256, 2], 2 * 144 = 288 bytes.
        let mut q4k_bytes = vec![0u8; 2 * 144];
        for (i, b) in q4k_bytes.iter_mut().enumerate() {
            *b = ((i * 7 + 3) % 251) as u8;
        }
        // F32 norm [32] => 128 bytes.
        let norm_bytes: Vec<u8> = (0..32u32).flat_map(|i| (i as f32).to_le_bytes()).collect();
        // Q6_K [out=2, in=256] => ne=[256, 2], 2 * 210 = 420 bytes (supported natively for Qwen4/Qwen3.5).
        let q6k_bytes = vec![0x5Au8; 2 * 210];
        // Q3_K output.weight [vocab=4, hidden=256] => ne=[256, 4], 4 * 110 = 440 bytes (unsupported if not filtered!).
        let q3k_lm_head = vec![0x3Cu8; 4 * 110];

        let blob = build_test_gguf(
            3,
            &[
                TestKv::Str("general.architecture", "qwen3"),
                TestKv::U32("qwen3.block_count", 3),
                TestKv::U32("qwen3.nextn_predict_layers", 1),
                TestKv::U32("qwen3.embedding_length", 32),
                TestKv::U32("qwen3.attention.head_count", 4),
                TestKv::U32("qwen3.attention.head_count_kv", 2),
                TestKv::U32("qwen3.attention.key_length", 8),
                TestKv::U32("qwen3.feed_forward_length", 64),
                TestKv::F32("qwen3.attention.layer_norm_rms_epsilon", 1e-6),
                TestKv::F32("qwen3.rope.freq_base", 1_000_000.0),
                TestKv::Str("tokenizer.ggml.model", "gpt2"),
                TestKv::Str("tokenizer.ggml.pre", "qwen2"),
                TestKv::StrArr(
                    "tokenizer.ggml.tokens",
                    &["<|endoftext|>", "<|im_start|>", "<|im_end|>", "hello"],
                ),
                TestKv::I32Arr("tokenizer.ggml.token_type", &[3, 3, 3, 1]),
                TestKv::U32("tokenizer.ggml.eos_token_id", 2),
                TestKv::Str("tokenizer.chat_template", "{{ prompt }}"),
            ],
            &[
                TestTensor {
                    name: "token_embd.weight",
                    ne: &[32, 4],
                    ggml_type: 8, // Q8_0
                    bytes: emb_bytes.clone(),
                },
                TestTensor {
                    name: "blk.0.attn_norm.weight",
                    ne: &[32],
                    ggml_type: 0, // F32
                    bytes: norm_bytes.clone(),
                },
                TestTensor {
                    name: "blk.0.ffn_gate.weight",
                    ne: &[256, 2],
                    ggml_type: 12, // Q4_K
                    bytes: q4k_bytes.clone(),
                },
                TestTensor {
                    name: "blk.0.ffn_down.weight",
                    ne: &[256, 2],
                    ggml_type: 14, // Q6_K (natively supported!)
                    bytes: q6k_bytes.clone(),
                },
                TestTensor {
                    name: "output.weight",
                    ne: &[256, 4],
                    ggml_type: 11, // Q3_K (unsupported if not filtered!)
                    bytes: q3k_lm_head,
                },
            ],
        );
        std::fs::write(&path, &blob).unwrap();

        // Full mount MUST fail loudly on unsupported Q3_K output.weight.
        let store_full = CheckpointWeightStore::new();
        let err = store_full
            .mount_gguf_file("llm", &path, GgufMountOptions::new())
            .unwrap_err();
        assert!(
            err.to_string().contains("Q3_K"),
            "expected loud Q3_K refusal, got: {err}"
        );

        // Headless mount with `without_lm_head()` filters output.weight cleanly and mounts Q8_0/Q4_K/F32 lazily!
        let store_te = CheckpointWeightStore::new();
        let meta = store_te
            .mount_gguf_file("te", &path, GgufMountOptions::new().without_lm_head())
            .unwrap();
        assert_eq!(meta.version, 3);
        assert_eq!(meta.architecture, "qwen3");
        assert_eq!((meta.block_count, meta.mtp_layers), (Some(2), 1));
        let hf: serde_json::Value = serde_json::from_slice(&meta.to_hf_config_json().unwrap()).unwrap();
        assert_eq!((&hf["num_hidden_layers"], &hf["mtp_num_hidden_layers"]), (&2.into(), &1.into()));
        assert_eq!(meta.embedding_length, Some(32));
        assert_eq!(meta.head_count, Some(4));
        assert_eq!(meta.head_count_kv, Some(2));
        assert_eq!(meta.key_length, Some(8));
        assert_eq!(meta.feed_forward_length, Some(64));
        assert_eq!(meta.vocab_size, Some(4));
        assert!(!meta.tie_word_embeddings);
        assert_eq!(meta.chat_template(), Some("{{ prompt }}"));

        let tok = meta.build_tokenizer().unwrap();
        assert_eq!(tok.vocab_size(), 4);
        assert_eq!(tok.chat_template(), Some("{{ prompt }}"));

        assert!(!store_te.contains("te", "output.weight"));
        let emb_meta = store_te.resolve("te", "token_embd.weight").unwrap();
        assert_eq!(emb_meta.encoding, WeightEncoding::GgmlQ8_0);
        assert_eq!(emb_meta.shape.as_deref(), Some(&[4, 32][..]));
        assert_eq!(emb_meta.bytes, 4 * 34);
        assert_eq!(
            store_te.load_weight_bytes("te", "token_embd.weight").unwrap(),
            emb_bytes
        );

        let q4k_meta = store_te.resolve("te", "blk.0.ffn_gate.weight").unwrap();
        assert_eq!(q4k_meta.encoding, WeightEncoding::GgmlQ4K);
        assert_eq!(q4k_meta.shape.as_deref(), Some(&[2, 256][..]));
        assert_eq!(
            store_te
                .load_weight_bytes("te", "blk.0.ffn_gate.weight")
                .unwrap(),
            q4k_bytes
        );

        let q6k_meta = store_te.resolve("te", "blk.0.ffn_down.weight").unwrap();
        assert_eq!(q6k_meta.encoding, WeightEncoding::GgmlQ6K);
        assert_eq!(q6k_meta.shape.as_deref(), Some(&[2, 256][..]));
        assert_eq!(
            store_te
                .load_weight_bytes("te", "blk.0.ffn_down.weight")
                .unwrap(),
            q6k_bytes
        );

        let norm_meta = store_te.resolve("te", "blk.0.attn_norm.weight").unwrap();
        assert_eq!(norm_meta.encoding, WeightEncoding::F32);
        assert_eq!(norm_meta.shape.as_deref(), Some(&[32][..]));
        assert_eq!(
            store_te
                .load_weight_bytes("te", "blk.0.attn_norm.weight")
                .unwrap(),
            norm_bytes
        );

        // Also test GGUF v2 + separate mmproj mounting with prefix.
        let mmproj_path = dir.path().join("mmproj-bf16.gguf");
        let mm_bytes: Vec<u8> = vec![0x3F, 0x80].repeat(16); // BF16 [4, 4]
        let mm_blob = build_test_gguf(
            2,
            &[
                TestKv::Str("general.architecture", "clip"),
                TestKv::U32("clip.vision.embedding_length", 1152),
            ],
            &[TestTensor {
                name: "v.patch_embd.weight",
                ne: &[4, 4],
                ggml_type: 30, // BF16
                bytes: mm_bytes.clone(),
            }],
        );
        std::fs::write(&mmproj_path, &mm_blob).unwrap();
        let mm_meta = store_te
            .mount_gguf_mmproj_file(
                "vision",
                &mmproj_path,
                GgufMountOptions::new().with_key_prefix("mmproj."),
            )
            .unwrap();
        assert_eq!(mm_meta.version, 2);
        assert_eq!(mm_meta.architecture, "clip");
        assert_eq!(
            mm_meta
                .get("clip.vision.embedding_length")
                .and_then(GgufValue::as_usize),
            Some(1152)
        );
        let mm_w = store_te
            .resolve("vision", "mmproj.v.patch_embd.weight")
            .unwrap();
        assert_eq!(mm_w.encoding, WeightEncoding::Bf16);
        assert_eq!(mm_w.shape.as_deref(), Some(&[4, 4][..]));
        assert_eq!(
            store_te
                .load_weight_bytes("vision", "mmproj.v.patch_embd.weight")
                .unwrap(),
            mm_bytes
        );
    }
}
