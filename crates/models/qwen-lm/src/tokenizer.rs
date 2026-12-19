//! Pure-Rust standalone GGUF v2/v3 embedded BPE tokenizer & GGUF metadata/tensor mapper
//! for `qwen-lm` (`cr-401` M2D, `cr-418`).
//!
//! Strictly `#![forbid(unsafe_code)]`, zero Python, zero external `tokenizer.json` required:
//! - Parses embedded `tokenizer.ggml.{model,pre,tokens,merges,token_type,scores,bos_token_id,
//!   eos_token_id,eot_token_id,padding_token_id,unknown_token_id,add_bos_token,add_eos_token,
//!   add_space_prefix}` and `tokenizer.chat_template` directly from any standalone `.gguf` file.
//! - Maps `tokenizer.ggml.pre` (`"qwen2"`, `"qwen35"`, `"llama-bpe"`, `"deepseek-llm"`, `"tekken"`,
//!   `"gemma"`, etc.) directly onto Strassen's HF-parity `cr-418` `Split`-regex pre-tokenizer.
//! - Provides canonical GGUF -> `qwen-lm` tensor name mapping covering dense Qwen3, hybrid GDN
//!   Qwen3.5, MoE Qwen3.5-MoE / Qwen4 / Qwen4Exp (including QSA & PLE), Mistral3, and Gemma4.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use strassen::internal::tokenizer::{
    EncodeOptions, GgufTokenizerMetadata, Tokenizer, gguf_pre_tokenizer_regex,
};
use strassen::{Error, Result};

use crate::te_service::{PromptTokenizer, TokenizedPrompt};

// ============================================================================
// 1. Pure-Rust GGUF v2/v3 Header & Metadata Reader
// ============================================================================

/// Parsed GGUF metadata value (retaining all fields needed for architecture & embedded tokenizer).
#[derive(Debug, Clone, PartialEq)]
pub enum GgufValue {
    Bool(bool),
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    Str(String),
    StrArray(Vec<String>),
    I32Array(Vec<i32>),
    F32Array(Vec<f32>),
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

    pub fn as_usize(&self) -> Option<usize> {
        match *self {
            Self::U32(v) => Some(v as usize),
            Self::I32(v) if v >= 0 => Some(v as usize),
            Self::U64(v) => usize::try_from(v).ok(),
            Self::I64(v) if v >= 0 => usize::try_from(v as u64).ok(),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match *self {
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

    pub fn as_f32_slice(&self) -> Option<&[f32]> {
        match self {
            Self::F32Array(a) => Some(a.as_slice()),
            _ => None,
        }
    }
}

/// One tensor entry parsed from a GGUF v2/v3 tensor directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufTensorMeta {
    pub name: String,
    pub dims_ggml: Vec<usize>,
    pub ggml_type: i32,
    pub offset: u64,
}

/// Complete parsed GGUF v2/v3 header: KV metadata, tensor directory, and aligned data base offset.
#[derive(Debug, Clone)]
pub struct GgufFileHeader {
    pub version: u32,
    pub kv: BTreeMap<String, GgufValue>,
    pub tensors: Vec<GgufTensorMeta>,
    pub data_base: u64,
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
    let len = usize::try_from(read_u64(r)?)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "GGUF string length overflow"))?;
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn skip_gguf_scalar<R: Read>(r: &mut R, vtype: u32) -> io::Result<()> {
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
            let elem_type = read_u32(r)?;
            let count = read_u64(r)?;
            for _ in 0..count {
                skip_gguf_scalar(r, elem_type)?;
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
}

fn read_gguf_value<R: Read>(r: &mut R, vtype: u32, keep_array: bool) -> io::Result<GgufValue> {
    match vtype {
        0 => Ok(GgufValue::U32(u32::from(read_u8(r)?))),
        1 => Ok(GgufValue::I32(i32::from(read_u8(r)? as i8))),
        2 => Ok(GgufValue::U32(u32::from(read_u16(r)?))),
        3 => Ok(GgufValue::I32(i32::from(read_u16(r)? as i16))),
        4 => Ok(GgufValue::U32(read_u32(r)?)),
        5 => Ok(GgufValue::I32(read_u32(r)? as i32)),
        6 => Ok(GgufValue::F32(f32::from_bits(read_u32(r)?))),
        7 => Ok(GgufValue::Bool(read_u8(r)? != 0)),
        8 => Ok(GgufValue::Str(read_gguf_str(r)?)),
        10 => Ok(GgufValue::U64(read_u64(r)?)),
        11 => Ok(GgufValue::I64(read_u64(r)? as i64)),
        12 => Ok(GgufValue::F32(f64::from_bits(read_u64(r)?) as f32)),
        9 => {
            let elem_type = read_u32(r)?;
            let count = read_u64(r)?;
            let count_usize = usize::try_from(count).map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidData, "GGUF array length overflow")
            })?;
            if keep_array && elem_type == 8 {
                let mut arr = Vec::with_capacity(count_usize);
                for _ in 0..count_usize {
                    arr.push(read_gguf_str(r)?);
                }
                Ok(GgufValue::StrArray(arr))
            } else if keep_array && matches!(elem_type, 0..=5 | 10 | 11) {
                let mut arr = Vec::with_capacity(count_usize);
                for _ in 0..count_usize {
                    let v = match elem_type {
                        0 => i32::from(read_u8(r)?),
                        1 => i32::from(read_u8(r)? as i8),
                        2 => i32::from(read_u16(r)?),
                        3 => i32::from(read_u16(r)? as i16),
                        4 | 5 => read_u32(r)? as i32,
                        10 | 11 => read_u64(r)? as i32,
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
            } else {
                for _ in 0..count {
                    skip_gguf_scalar(r, elem_type)?;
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

/// Parse a GGUF v2/v3 header from any seekable reader (leaving the stream positioned at the end
/// of the tensor directory before `data_base`).
pub fn parse_gguf_header<R: Read + Seek>(r: &mut R) -> Result<GgufFileHeader> {
    r.seek(SeekFrom::Start(0)).map_err(Error::Io)?;
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic).map_err(Error::Io)?;
    if &magic != b"GGUF" {
        return Err(Error::Weights("input is not a GGUF file (bad magic)".into()));
    }
    let version = read_u32(r).map_err(Error::Io)?;
    if version != 2 && version != 3 {
        return Err(Error::Weights(format!("unsupported GGUF version {version}")));
    }
    let tensor_count = read_u64(r).map_err(Error::Io)? as usize;
    let kv_count = read_u64(r).map_err(Error::Io)? as usize;

    let mut kv = BTreeMap::new();
    for _ in 0..kv_count {
        let key = read_gguf_str(r).map_err(Error::Io)?;
        let vtype = read_u32(r).map_err(Error::Io)?;
        let keep_arr = should_keep_array_key(&key);
        let val = read_gguf_value(r, vtype, keep_arr).map_err(Error::Io)?;
        kv.insert(key, val);
    }

    let alignment = kv
        .get("general.alignment")
        .and_then(GgufValue::as_usize)
        .unwrap_or(32) as u64;

    let mut tensors = Vec::with_capacity(tensor_count);
    for _ in 0..tensor_count {
        let name = read_gguf_str(r).map_err(Error::Io)?;
        let n_dims = read_u32(r).map_err(Error::Io)? as usize;
        let mut dims = Vec::with_capacity(n_dims);
        for _ in 0..n_dims {
            dims.push(read_u64(r).map_err(Error::Io)? as usize);
        }
        let ggml_type = read_u32(r).map_err(Error::Io)? as i32;
        let offset = read_u64(r).map_err(Error::Io)?;
        tensors.push(GgufTensorMeta {
            name,
            dims_ggml: dims,
            ggml_type,
            offset,
        });
    }

    let pos = r.stream_position().map_err(Error::Io)?;
    let data_base = pos.div_ceil(alignment.max(1)) * alignment.max(1);
    Ok(GgufFileHeader {
        version,
        kv,
        tensors,
        data_base,
    })
}

/// Extract [`GgufTokenizerMetadata`] from a parsed GGUF KV map.
pub fn extract_gguf_tokenizer_metadata(
    kv: &BTreeMap<String, GgufValue>,
) -> Result<GgufTokenizerMetadata> {
    let tokens = kv
        .get("tokenizer.ggml.tokens")
        .and_then(GgufValue::as_str_slice)
        .map(<[String]>::to_vec)
        .ok_or_else(|| Error::Config("GGUF metadata missing `tokenizer.ggml.tokens`".into()))?;
    if tokens.is_empty() {
        return Err(Error::Config(
            "GGUF metadata `tokenizer.ggml.tokens` is empty".into(),
        ));
    }

    let model = kv
        .get("tokenizer.ggml.model")
        .and_then(GgufValue::as_str)
        .unwrap_or("gpt2")
        .to_owned();
    let pre = kv
        .get("tokenizer.ggml.pre")
        .and_then(GgufValue::as_str)
        .map(str::to_owned);
    let merges = kv
        .get("tokenizer.ggml.merges")
        .and_then(GgufValue::as_str_slice)
        .map(<[String]>::to_vec)
        .unwrap_or_default();
    let token_types = kv
        .get("tokenizer.ggml.token_type")
        .and_then(GgufValue::as_i32_slice)
        .map(<[i32]>::to_vec)
        .unwrap_or_default();
    let scores = kv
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
        bos_token_id: kv.get("tokenizer.ggml.bos_token_id").and_then(GgufValue::as_u32),
        eos_token_id: kv.get("tokenizer.ggml.eos_token_id").and_then(GgufValue::as_u32),
        eot_token_id: kv.get("tokenizer.ggml.eot_token_id").and_then(GgufValue::as_u32),
        pad_token_id: kv
            .get("tokenizer.ggml.padding_token_id")
            .and_then(GgufValue::as_u32),
        unk_token_id: kv
            .get("tokenizer.ggml.unknown_token_id")
            .and_then(GgufValue::as_u32),
        add_bos_token: kv
            .get("tokenizer.ggml.add_bos_token")
            .and_then(GgufValue::as_bool),
        add_eos_token: kv
            .get("tokenizer.ggml.add_eos_token")
            .and_then(GgufValue::as_bool),
        add_space_prefix: kv
            .get("tokenizer.ggml.add_space_prefix")
            .and_then(GgufValue::as_bool),
        chat_template: kv
            .get("tokenizer.chat_template")
            .and_then(GgufValue::as_str)
            .map(str::to_owned),
    })
}

// ============================================================================
// 2. Canonical GGUF -> `qwen-lm` Tensor Name Mapping
// ============================================================================

/// Map a standard `llama.cpp` GGUF tensor name (`blk.{i}.*`, `token_embd.weight`,
/// `output_norm.weight`, `output.weight`, `per_layer_token_embd.weight`, etc.) into
/// `qwen-lm`'s canonical HuggingFace-style weight key.
pub fn map_gguf_tensor_name(name: &str) -> String {
    map_gguf_tensor_name_with_options(name, false)
}

/// Map a GGUF tensor name into `qwen-lm`'s canonical key, distinguishing Gemma4 4-norm blocks
/// (`post_block_norms == true`, where `ffn_norm.weight` is `pre_feedforward_layernorm.weight`).
pub fn map_gguf_tensor_name_with_options(name: &str, post_block_norms: bool) -> String {
    match name {
        "token_embd.weight" => return "model.embed_tokens.weight".to_owned(),
        "output_norm.weight" => return "model.norm.weight".to_owned(),
        "output.weight" => return "lm_head.weight".to_owned(),
        "per_layer_token_embd.weight" | "engram_embd.weight" => {
            return "model.ple_embed.weight".to_owned();
        }
        _ => {}
    }
    if let Some(rest) = name.strip_prefix("blk.")
        && let Some((idx, tail)) = rest.split_once('.')
    {
        let mapped = match tail {
            "attn_norm.weight" => "input_layernorm.weight",
            "ffn_norm.weight" if post_block_norms => "pre_feedforward_layernorm.weight",
            "ffn_norm.weight" => "post_attention_layernorm.weight",
            "post_attention_norm.weight" => "post_attention_layernorm.weight",
            "pre_ffw_norm.weight" => "pre_feedforward_layernorm.weight",
            "post_ffw_norm.weight" => "post_feedforward_layernorm.weight",
            "attn_q.weight" => "self_attn.q_proj.weight",
            "attn_q.bias" => "self_attn.q_proj.bias",
            "attn_k.weight" => "self_attn.k_proj.weight",
            "attn_k.bias" => "self_attn.k_proj.bias",
            "attn_v.weight" => "self_attn.v_proj.weight",
            "attn_v.bias" => "self_attn.v_proj.bias",
            "attn_output.weight" => "self_attn.o_proj.weight",
            "attn_output.bias" => "self_attn.o_proj.bias",
            "attn_q_norm.weight" => "self_attn.q_norm.weight",
            "attn_k_norm.weight" => "self_attn.k_norm.weight",
            "attn_indexer_q.weight" | "qsa_indexer_q.weight" => "self_attn.indexer_q_proj.weight",
            "attn_indexer_k.weight" | "qsa_indexer_k.weight" => "self_attn.indexer_k_proj.weight",
            "ffn_gate.weight" => "mlp.gate_proj.weight",
            "ffn_up.weight" => "mlp.up_proj.weight",
            "ffn_down.weight" => "mlp.down_proj.weight",
            "ffn_gate_inp.weight" => "mlp.gate.weight",
            "ffn_gate_exps.weight" => "mlp.experts.gate_proj.weight",
            "ffn_up_exps.weight" => "mlp.experts.up_proj.weight",
            "ffn_down_exps.weight" => "mlp.experts.down_proj.weight",
            "ffn_gate_up_exps.weight" => "mlp.experts.gate_up_proj.weight",
            "ffn_gate_shexp.weight" => "mlp.shared_expert.gate_proj.weight",
            "ffn_up_shexp.weight" => "mlp.shared_expert.up_proj.weight",
            "ffn_down_shexp.weight" => "mlp.shared_expert.down_proj.weight",
            "ffn_gate_inp_shexp.weight" => "mlp.shared_expert_gate.weight",
            // Hybrid Gated DeltaNet / SSM linear-attention projections (Qwen3.5 / Qwen4).
            "attn_qkv.weight" | "ssm_in.weight" => "linear_attn.in_proj_qkv.weight",
            "attn_gate.weight" | "ssm_z.weight" => "linear_attn.in_proj_z.weight",
            "ssm_alpha.weight" => "linear_attn.in_proj_a.weight",
            "ssm_beta.weight" => "linear_attn.in_proj_b.weight",
            "ssm_ba.weight" => "linear_attn.in_proj_ba.weight",
            "ssm_a" | "ssm_a.weight" => "linear_attn.A_log",
            "ssm_dt.bias" => "linear_attn.dt_bias",
            "ssm_conv1d.weight" => "linear_attn.conv1d.weight",
            "ssm_norm.weight" => "linear_attn.norm.weight",
            "ssm_out.weight" => "linear_attn.out_proj.weight",
            // Qwen4Exp PLE per-layer conv + projection weights.
            "ple_conv.weight" | "engram_conv.weight" => "ple.conv.weight",
            "ple_gate.weight" | "engram_gate.weight" => "ple.gate_proj.weight",
            "ple_out.weight" | "engram_out.weight" => "ple.out_proj.weight",
            other => other,
        };
        return format!("model.layers.{idx}.{mapped}");
    }
    name.to_owned()
}

// ============================================================================
// 3. `QwenTokenizer`: Unified HF `tokenizer.json` + Standalone GGUF Embedded BPE
// ============================================================================

/// Pure-Rust tokenizer for `qwen-lm` backed by Strassen's `cr-418` HF-parity BPE + `Split`-regex
/// engine, loadable directly from either HuggingFace `tokenizer.json` OR standalone `.gguf` files.
#[derive(Debug, Clone)]
pub struct QwenTokenizer {
    inner: Tokenizer,
    options: EncodeOptions,
    chat_template: Option<String>,
    gguf_pre: Option<String>,
    eos_token_ids: Vec<u32>,
}

impl QwenTokenizer {
    /// Construct a [`QwenTokenizer`] directly from embedded GGUF v2/v3 metadata
    /// (`tokenizer.ggml.*` & `tokenizer.chat_template`), requiring ZERO external `tokenizer.json`!
    pub fn from_gguf_metadata(meta: &GgufTokenizerMetadata) -> Result<Self> {
        let mut resolved = meta.clone();
        // If `tokenizer.ggml.pre` was omitted on a GPT-2-style Qwen GGUF containing `<|im_start|>`,
        // default to `"qwen2"` so our `cr-418` Qwen Split regex activates automatically.
        if resolved.pre.is_none()
            && resolved.model.eq_ignore_ascii_case("gpt2")
            && resolved.tokens.iter().any(|t| t == "<|im_start|>")
        {
            resolved.pre = Some("qwen2".to_owned());
        }
        let inner = Tokenizer::from_gguf_metadata(&resolved)?;
        let options = EncodeOptions {
            add_bos: resolved.add_bos_token.unwrap_or(false),
            add_eos: resolved.add_eos_token.unwrap_or(false),
            ..EncodeOptions::default()
        };

        let mut eos_token_ids = Vec::new();
        for id_opt in [
            resolved.eos_token_id,
            resolved.eot_token_id,
            inner.special_tokens().eos.as_ref().map(|(_, id)| *id),
        ] {
            if let Some(id) = id_opt
                && !eos_token_ids.contains(&id)
            {
                eos_token_ids.push(id);
            }
        }
        for tok in ["<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<turn|>"] {
            if let Some(id) = inner.token_to_id(tok)
                && !eos_token_ids.contains(&id)
            {
                eos_token_ids.push(id);
            }
        }

        Ok(Self {
            inner,
            options,
            chat_template: resolved.chat_template,
            gguf_pre: resolved.pre,
            eos_token_ids,
        })
    }

    /// Construct a [`QwenTokenizer`] directly from a parsed GGUF KV metadata map.
    pub fn from_gguf_kv(kv: &BTreeMap<String, GgufValue>) -> Result<Self> {
        let meta = extract_gguf_tokenizer_metadata(kv)?;
        Self::from_gguf_metadata(&meta)
    }

    /// Load a [`QwenTokenizer`] directly from the embedded header metadata of a standalone `.gguf`
    /// file (reads only the GGUF header, zero tensor I/O).
    pub fn from_gguf_file(path: &Path) -> Result<Self> {
        let file = File::open(path).map_err(Error::Io)?;
        let mut reader = BufReader::new(file);
        let header = parse_gguf_header(&mut reader)?;
        Self::from_gguf_kv(&header.kv)
    }

    /// Wrap an existing HuggingFace `tokenizer.json` [`Tokenizer`].
    pub fn from_hf_tokenizer(tokenizer: Tokenizer, options: EncodeOptions) -> Self {
        let mut eos_token_ids = Vec::new();
        if let Some((_, id)) = tokenizer.special_tokens().eos {
            eos_token_ids.push(id);
        }
        for tok in ["<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<turn|>"] {
            if let Some(id) = tokenizer.token_to_id(tok)
                && !eos_token_ids.contains(&id)
            {
                eos_token_ids.push(id);
            }
        }
        Self {
            inner: tokenizer,
            options,
            chat_template: None,
            gguf_pre: None,
            eos_token_ids,
        }
    }

    /// Load a [`QwenTokenizer`] from a HuggingFace `tokenizer.json` file.
    pub fn from_hf_file(path: &Path) -> Result<Self> {
        let inner = Tokenizer::from_file(path)?;
        Ok(Self::from_hf_tokenizer(inner, EncodeOptions::default()))
    }

    /// Override encoding options (BOS/EOS, truncation, padding).
    pub const fn with_encode_options(mut self, options: EncodeOptions) -> Self {
        self.options = options;
        self
    }

    /// Resolve the canonical `cr-418` pre-tokenizer regex for a GGUF `tokenizer.ggml.pre` string.
    #[inline]
    pub fn pre_tokenizer_regex(pre: &str) -> Option<&'static str> {
        gguf_pre_tokenizer_regex(pre)
    }

    #[inline]
    pub fn inner(&self) -> &Tokenizer {
        &self.inner
    }

    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }

    #[inline]
    pub fn bos_token_id(&self) -> Option<u32> {
        self.inner.special_tokens().bos.as_ref().map(|(_, id)| *id)
    }

    #[inline]
    pub fn eos_token_id(&self) -> Option<u32> {
        self.eos_token_ids.first().copied()
    }

    #[inline]
    pub fn eos_token_ids(&self) -> &[u32] {
        &self.eos_token_ids
    }

    #[inline]
    pub fn chat_template(&self) -> Option<&str> {
        self.chat_template.as_deref()
    }

    #[inline]
    pub fn gguf_pre(&self) -> Option<&str> {
        self.gguf_pre.as_deref()
    }

    #[inline]
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.inner.token_to_id(token)
    }

    #[inline]
    pub fn id_to_token(&self, id: u32) -> Option<&str> {
        self.inner.id_to_token(id)
    }

    /// Encode text into raw token IDs (parsing special/control tokens atomically).
    #[inline]
    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.inner.encode(text)
    }

    /// Decode token IDs back into a UTF-8 string.
    #[inline]
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> String {
        self.inner.decode(ids, skip_special_tokens)
    }
}

impl PromptTokenizer for QwenTokenizer {
    fn tokenize(&self, text: &str, max_tokens: usize) -> Result<TokenizedPrompt> {
        let mut opts = self.options;
        if max_tokens > 0 {
            opts.max_length = Some(match opts.max_length {
                Some(existing) => existing.min(max_tokens),
                None => max_tokens,
            });
            opts.truncate = true;
        }
        let encoded = self.inner.encode_with_options(text, opts);
        if encoded.input_ids.is_empty() {
            return Err(Error::TextEncoder(
                "QwenTokenizer produced empty token sequence".into(),
            ));
        }
        Ok(TokenizedPrompt {
            input_ids: encoded.input_ids,
            attention_mask: encoded.attention_mask,
        })
    }
}
