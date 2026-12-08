//! TensorFS `cozytensors` → in-memory `libllama` (`llama_model_init_from_user`) bridge.
//!
//! Translates a `tensorfs::store::Checkpoint` directly into an in-memory GGUF metadata plan
//! (typed KV entries + tensor descriptors + TensorFS chunk `Location`s) without writing any
//! GGUF file to disk.
//!
//! Supports both:
//! 1. Native `tfs import` GGUF checkpoints (`ggml.<type>` encoded tensors + plain tensors +
//!    optional `<file>.gguf.json` asset with canonical KV and tensor-to-part mapping, including
//!    llama.cpp's Q/K row permutation).
//! 2. Raw `ggml` lane checkpoints (`component.config["gguf"]` KV map + `ggml.<type>` or plain
//!    tensors directly in construction order).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value as Json;
use tensorfs::format::decode::ggml::Type as GgmlType;
use tensorfs::format::{Body, Component, Dtype, Location, Part, Tensor};
use tensorfs::gguf_names;
use tensorfs::store::Checkpoint;

use crate::ffi::{gguf_type, GgufTypeId};

pub use tensorfs::gguf_names::UpstreamToGguf;

/// Maximum tensor rank supported by ggml (`GGML_MAX_DIMS`).
pub const GGML_MAX_DIMS: usize = 4;

/// Default GGUF data alignment (`GGUF_DEFAULT_ALIGNMENT`).
pub const GGUF_DEFAULT_ALIGNMENT: u64 = 32;

/// Open a TensorFS checkpoint from `store` by its header digest (`sha256:<hex>` or `<hex>`).
pub fn open_checkpoint_by_id(
    store: &tensorfs::store::Store,
    header_id: &str,
) -> std::result::Result<Checkpoint, String> {
    let hex = header_id.strip_prefix("sha256:").unwrap_or(header_id);
    if !tensorfs::format::is_digest(hex) {
        return Err(format!(
            "checkpoint id `{header_id}` is not a 64-hex sha256 digest"
        ));
    }
    let blob_path = store
        .root()
        .join("blobs")
        .join(&hex[..2])
        .join(&hex[2..4])
        .join(hex);
    let len = std::fs::metadata(&blob_path)
        .map_err(|e| format!("stat snapshot `{header_id}` at {}: {e}", blob_path.display()))?
        .len();
    let obj = tensorfs::format::ObjectRef {
        sha256: hex.to_owned(),
        length: len,
    };
    store
        .checkpoint(&obj)
        .map_err(|e| format!("open checkpoint `{header_id}`: {e}"))
}

/// Errors raised while building or reading a `cozytensors` → `libllama` load plan.
#[derive(Debug, thiserror::Error)]
pub enum LoadError {
    #[error("tensorfs error: {0}")]
    TensorFs(#[from] tensorfs::store::Error),
    #[error("invalid checkpoint metadata: {0}")]
    Metadata(String),
    #[error("unsupported tensor encoding for `{tensor}`: {detail}")]
    UnsupportedEncoding { tensor: String, detail: String },
    #[error("tensor `{tensor}` shape {shape:?} is invalid for ggml type `{ggml_type}`: {detail}")]
    InvalidShape {
        tensor: String,
        shape: Vec<u64>,
        ggml_type: String,
        detail: String,
    },
    #[error("tensor `{tensor}` byte length mismatch: expected {expected}, found {found}")]
    ByteLengthMismatch {
        tensor: String,
        expected: u64,
        found: u64,
    },
    #[error("tensor `{0}` not found in load plan")]
    MissingTensor(String),
}

pub type Result<T> = std::result::Result<T, LoadError>;

/// Map a plain `tensorfs::format::Dtype` to its unblocked `ggml` type.
pub fn ggml_type_for_plain_dtype(dtype: &Dtype) -> Option<GgmlType> {
    let name = match dtype {
        Dtype::F32 => "f32",
        Dtype::F16 => "f16",
        Dtype::BF16 => "bf16",
        Dtype::F64 => "f64",
        Dtype::I8 => "i8",
        Dtype::I16 => "i16",
        Dtype::I32 => "i32",
        Dtype::I64 => "i64",
        _ => return None,
    };
    GgmlType::by_name(name)
}

/// Map a `cozytensors` scheme name (`ggml.<type>`) to its `ggml` type.
pub fn ggml_type_for_scheme(scheme: &str) -> Option<GgmlType> {
    let suffix = scheme.strip_prefix("ggml.")?;
    GgmlType::by_name(suffix)
}

/// Resolved ggml representation of one `cozytensors` tensor.
#[derive(Clone, Debug)]
pub struct ResolvedTensor<'a> {
    pub ggml_type: GgmlType,
    pub primary: Location,
    pub companions: Vec<&'a Part>,
}

/// Resolve the `ggml` type and primary data [`Location`] of a `cozytensors` [`Tensor`].
///
/// For `ggml.nvfp4`, also returns optional companion `.scale` and `.input_scale` parts.
pub fn resolve_tensor_ggml(tensor: &Tensor) -> Result<ResolvedTensor<'_>> {
    match &tensor.body {
        Body::Data(loc) => {
            let ty = ggml_type_for_plain_dtype(&tensor.dtype).ok_or_else(|| {
                LoadError::UnsupportedEncoding {
                    tensor: tensor.key.clone(),
                    detail: format!("plain dtype {} has no direct ggml_type", tensor.dtype),
                }
            })?;
            Ok(ResolvedTensor {
                ggml_type: ty,
                primary: *loc,
                companions: Vec::new(),
            })
        }
        Body::Encoded { encoding, parts } => {
            let ty = ggml_type_for_scheme(&encoding.scheme).ok_or_else(|| {
                LoadError::UnsupportedEncoding {
                    tensor: tensor.key.clone(),
                    detail: format!("scheme `{}` is not a ggml.* block format", encoding.scheme),
                }
            })?;
            let blocks = parts
                .iter()
                .find(|p| p.role == "blocks")
                .ok_or_else(|| LoadError::UnsupportedEncoding {
                    tensor: tensor.key.clone(),
                    detail: format!("scheme `{}` is missing required `blocks` part", encoding.scheme),
                })?;
            let companions = parts.iter().filter(|p| p.role != "blocks").collect();
            Ok(ResolvedTensor {
                ggml_type: ty,
                primary: blocks.at(),
                companions,
            })
        }
    }
}

/// Convert a row-major `cozytensors` shape `[d_{n-1}, ..., d_0]` into `ggml`'s column-major
/// `ne = [d_0, ..., d_{n-1}]` dimensions.
pub fn cozy_shape_to_ggml_ne(tensor: &str, ty: GgmlType, shape: &[u64]) -> Result<Vec<u64>> {
    if shape.is_empty() || shape.len() > GGML_MAX_DIMS {
        return Err(LoadError::InvalidShape {
            tensor: tensor.to_owned(),
            shape: shape.to_vec(),
            ggml_type: ty.name.to_owned(),
            detail: format!("rank {} must be in 1..={GGML_MAX_DIMS}", shape.len()),
        });
    }
    let ne: Vec<u64> = shape.iter().rev().copied().collect();
    let numel = ne
        .iter()
        .try_fold(1u64, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| LoadError::InvalidShape {
            tensor: tensor.to_owned(),
            shape: shape.to_vec(),
            ggml_type: ty.name.to_owned(),
            detail: "element count overflows u64".into(),
        })?;
    if ty.bytes(numel).is_none() {
        return Err(LoadError::InvalidShape {
            tensor: tensor.to_owned(),
            shape: shape.to_vec(),
            ggml_type: ty.name.to_owned(),
            detail: format!("{numel} elements are not whole blocks of {}", ty.block),
        });
    }
    Ok(ne)
}

// --------------------------------------------------------------------------- GGUF KV values

/// Strongly typed GGUF metadata value (matches `enum gguf_type`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum GgufValue {
    Uint8(u8),
    Int8(i8),
    Uint16(u16),
    Int16(i16),
    Uint32(u32),
    Int32(i32),
    Float32(f32),
    Bool(bool),
    String(String),
    Uint64(u64),
    Int64(i64),
    Float64(f64),
    Array {
        elem_type: GgufScalarType,
        values: Vec<GgufValue>,
    },
}

/// Element type tag for scalar and `ARRAY` GGUF metadata values.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum GgufScalarType {
    Uint8,
    Int8,
    Uint16,
    Int16,
    Uint32,
    Int32,
    Float32,
    Bool,
    String,
    Uint64,
    Int64,
    Float64,
}

impl GgufScalarType {
    /// Parse either `tfs import` lowercase (`u32`, `f32`, `string`, ...) or `gguf-py` uppercase
    /// (`UINT32`, `FLOAT32`, `STRING`, ...).
    pub fn parse(name: &str) -> Result<Self> {
        match name.to_ascii_lowercase().as_str() {
            "u8" | "uint8" => Ok(Self::Uint8),
            "i8" | "int8" => Ok(Self::Int8),
            "u16" | "uint16" => Ok(Self::Uint16),
            "i16" | "int16" => Ok(Self::Int16),
            "u32" | "uint32" => Ok(Self::Uint32),
            "i32" | "int32" => Ok(Self::Int32),
            "f32" | "float32" => Ok(Self::Float32),
            "bool" => Ok(Self::Bool),
            "string" => Ok(Self::String),
            "u64" | "uint64" => Ok(Self::Uint64),
            "i64" | "int64" => Ok(Self::Int64),
            "f64" | "float64" => Ok(Self::Float64),
            other => Err(LoadError::Metadata(format!(
                "unknown GGUF scalar type `{other}`"
            ))),
        }
    }

    pub fn wire_tag(self) -> GgufTypeId {
        match self {
            Self::Uint8 => gguf_type::UINT8,
            Self::Int8 => gguf_type::INT8,
            Self::Uint16 => gguf_type::UINT16,
            Self::Int16 => gguf_type::INT16,
            Self::Uint32 => gguf_type::UINT32,
            Self::Int32 => gguf_type::INT32,
            Self::Float32 => gguf_type::FLOAT32,
            Self::Bool => gguf_type::BOOL,
            Self::String => gguf_type::STRING,
            Self::Uint64 => gguf_type::UINT64,
            Self::Int64 => gguf_type::INT64,
            Self::Float64 => gguf_type::FLOAT64,
        }
    }
}

impl GgufValue {
    pub fn wire_tag(&self) -> GgufTypeId {
        match self {
            Self::Uint8(_) => gguf_type::UINT8,
            Self::Int8(_) => gguf_type::INT8,
            Self::Uint16(_) => gguf_type::UINT16,
            Self::Int16(_) => gguf_type::INT16,
            Self::Uint32(_) => gguf_type::UINT32,
            Self::Int32(_) => gguf_type::INT32,
            Self::Float32(_) => gguf_type::FLOAT32,
            Self::Bool(_) => gguf_type::BOOL,
            Self::String(_) => gguf_type::STRING,
            Self::Uint64(_) => gguf_type::UINT64,
            Self::Int64(_) => gguf_type::INT64,
            Self::Float64(_) => gguf_type::FLOAT64,
            Self::Array { .. } => gguf_type::ARRAY,
        }
    }

    /// Parse a scalar or array GGUF value from `(kind, value)` JSON (`tfs import` format).
    pub fn from_json_kind(kind: &str, value: &Json) -> Result<Self> {
        if kind.eq_ignore_ascii_case("array") {
            let items = value.as_array().ok_or_else(|| {
                LoadError::Metadata("GGUF array value must be [sub_type, [items]]".into())
            })?;
            if items.len() != 2 {
                return Err(LoadError::Metadata(
                    "GGUF array value must have 2 elements: [sub_type, items]".into(),
                ));
            }
            let sub_name = items[0]
                .as_str()
                .ok_or_else(|| LoadError::Metadata("GGUF array element type must be a string".into()))?;
            let elems = items[1]
                .as_array()
                .ok_or_else(|| LoadError::Metadata("GGUF array items must be a JSON array".into()))?;
            return Self::from_typed_array(sub_name, elems);
        }
        let scalar = GgufScalarType::parse(kind)?;
        Self::from_scalar_json(scalar, value)
    }

    /// Parse an entry in `xs-212` `ingest.py` `config["gguf"]` shape:
    /// `{ "type": "UINT32", "value": 4096 }` or `{ "type": "array", "sub": "STRING", "value": [...] }`.
    pub fn from_config_entry(entry: &Json) -> Result<Self> {
        let obj = entry
            .as_object()
            .ok_or_else(|| LoadError::Metadata("gguf KV entry must be a JSON object".into()))?;
        let kind = obj
            .get("type")
            .and_then(Json::as_str)
            .ok_or_else(|| LoadError::Metadata("gguf KV entry missing string `type`".into()))?;
        let val = obj
            .get("value")
            .ok_or_else(|| LoadError::Metadata("gguf KV entry missing `value`".into()))?;
        if kind.eq_ignore_ascii_case("array") {
            let sub = obj
                .get("sub")
                .and_then(Json::as_str)
                .ok_or_else(|| LoadError::Metadata("gguf array entry missing `sub`".into()))?;
            let elems = val
                .as_array()
                .ok_or_else(|| LoadError::Metadata("gguf array entry `value` must be an array".into()))?;
            return Self::from_typed_array(sub, elems);
        }
        let scalar = GgufScalarType::parse(kind)?;
        Self::from_scalar_json(scalar, val)
    }

    fn from_typed_array(sub_name: &str, elems: &[Json]) -> Result<Self> {
        let elem_type = GgufScalarType::parse(sub_name)?;
        let mut values = Vec::with_capacity(elems.len());
        for item in elems {
            values.push(Self::from_scalar_json(elem_type, item)?);
        }
        Ok(Self::Array { elem_type, values })
    }

    fn from_scalar_json(scalar: GgufScalarType, value: &Json) -> Result<Self> {
        let hex_bits = value
            .as_str()
            .and_then(|s| u64::from_str_radix(s.strip_prefix("0x")?, 16).ok());
        let bad = |what: &str| LoadError::Metadata(format!("invalid GGUF {what} value: {value}"));
        Ok(match scalar {
            GgufScalarType::Uint8 => {
                Self::Uint8(value.as_u64().and_then(|v| u8::try_from(v).ok()).ok_or_else(|| bad("u8"))?)
            }
            GgufScalarType::Int8 => {
                Self::Int8(value.as_i64().and_then(|v| i8::try_from(v).ok()).ok_or_else(|| bad("i8"))?)
            }
            GgufScalarType::Uint16 => {
                Self::Uint16(value.as_u64().and_then(|v| u16::try_from(v).ok()).ok_or_else(|| bad("u16"))?)
            }
            GgufScalarType::Int16 => {
                Self::Int16(value.as_i64().and_then(|v| i16::try_from(v).ok()).ok_or_else(|| bad("i16"))?)
            }
            GgufScalarType::Uint32 => {
                Self::Uint32(value.as_u64().and_then(|v| u32::try_from(v).ok()).ok_or_else(|| bad("u32"))?)
            }
            GgufScalarType::Int32 => {
                Self::Int32(value.as_i64().and_then(|v| i32::try_from(v).ok()).ok_or_else(|| bad("i32"))?)
            }
            GgufScalarType::Uint64 => Self::Uint64(value.as_u64().ok_or_else(|| bad("u64"))?),
            GgufScalarType::Int64 => Self::Int64(value.as_i64().ok_or_else(|| bad("i64"))?),
            GgufScalarType::Float32 => match (value.as_f64(), hex_bits) {
                (Some(f), _) => Self::Float32(f as f32),
                (_, Some(bits)) if bits <= u32::MAX as u64 => Self::Float32(f32::from_bits(bits as u32)),
                _ => return Err(bad("f32")),
            },
            GgufScalarType::Float64 => match (value.as_f64(), hex_bits) {
                (Some(f), _) => Self::Float64(f),
                (_, Some(bits)) => Self::Float64(f64::from_bits(bits)),
                _ => return Err(bad("f64")),
            },
            GgufScalarType::Bool => Self::Bool(value.as_bool().ok_or_else(|| bad("bool"))?),
            GgufScalarType::String => Self::String(
                value
                    .as_str()
                    .ok_or_else(|| bad("string"))?
                    .to_owned(),
            ),
        })
    }

    /// Encode this value's GGUF v3 binary payload (without its outer type tag).
    pub fn write_gguf_payload(&self, out: &mut Vec<u8>) {
        match self {
            Self::Uint8(v) => out.push(*v),
            Self::Int8(v) => out.push(*v as u8),
            Self::Uint16(v) => out.extend_from_slice(&v.to_le_bytes()),
            Self::Int16(v) => out.extend_from_slice(&v.to_le_bytes()),
            Self::Uint32(v) => out.extend_from_slice(&v.to_le_bytes()),
            Self::Int32(v) => out.extend_from_slice(&v.to_le_bytes()),
            Self::Float32(v) => out.extend_from_slice(&v.to_le_bytes()),
            Self::Bool(v) => out.push(u8::from(*v)),
            Self::String(s) => write_gguf_string(s, out),
            Self::Uint64(v) => out.extend_from_slice(&v.to_le_bytes()),
            Self::Int64(v) => out.extend_from_slice(&v.to_le_bytes()),
            Self::Float64(v) => out.extend_from_slice(&v.to_le_bytes()),
            Self::Array { elem_type, values } => {
                out.extend_from_slice(&elem_type.wire_tag().to_le_bytes());
                out.extend_from_slice(&(values.len() as u64).to_le_bytes());
                for v in values {
                    v.write_gguf_payload(out);
                }
            }
        }
    }
}

pub(crate) fn write_gguf_string(s: &str, out: &mut Vec<u8>) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

/// Returns `true` when `key` belongs strictly to a multimodal vision encoder / projector
/// (handled by [`crate::mmproj`] / `libmtmd`, never required by `llama_model`'s text graph).
fn is_vision_only_tensor_key(key: &str) -> bool {
    key.starts_with("model.visual.")
        || key.starts_with("visual.")
        || key.starts_with("vision_tower.")
        || key.starts_with("vision_model.")
        || key.starts_with("multi_modal_projector.")
        || key.starts_with("v.")
        || key.starts_with("mm.")
}

// --------------------------------------------------------------------------- Tensor descriptor & plan

/// One tensor mapped from a `cozytensors` checkpoint into `libllama`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MappedTensor {
    /// Target llama.cpp tensor name (e.g. `blk.0.attn_q.weight`).
    pub llama_name: String,
    /// `ggml` type ID (`enum ggml_type`).
    pub ggml_type_id: u32,
    /// Canonical lowercase `ggml` type name (e.g. `q8_0`, `q4_k`, `f16`).
    pub ggml_type_name: String,
    /// Column-major ggml dimensions `ne[0..n_dims]`.
    pub ne: Vec<u64>,
    /// Expected byte length (`ggml_nbytes`).
    pub nbytes: u64,
    /// Ordered TensorFS storage locations concatenated to form this tensor's raw bytes.
    pub sources: Vec<Location>,
    /// Optional llama.cpp Q/K head count for row re-permutation when imported from a
    /// Transformers-keyed GGUF record.
    pub permute_heads: Option<u64>,
}

/// Options controlling in-memory [`GgufMetadataPlan`] construction and early-exit pruning.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoadPlanOptions {
    /// Optional 1-based transformer layer cap (`max_layer`): retains layers `0..max_layer`,
    /// drops `blk.{i}.*` tensors with `i >= max_layer`, and trims `<arch>.block_count` (plus
    /// per-layer KV arrays) so trailing layers are never loaded or allocated.
    ///
    /// Examples: FLUX.2 Mistral3 `Some(30)` (of 40), Klein Qwen3 `Some(27)` (of 36),
    /// MiniMax-H3 Qwen3-VL `Some(50)` (of 64).
    #[serde(default)]
    pub max_layer: Option<usize>,
    /// Omit `output.weight` / `output.bias` (`lm_head`) from the load plan when loading strictly
    /// for hidden-state extraction (retains `output_norm.*`).
    #[serde(default)]
    pub skip_lm_head: bool,
}

/// Summary of tensors and bytes pruned by [`GgufMetadataPlan::apply_options`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TruncationSummary {
    pub original_layers: Option<usize>,
    pub kept_layers: Option<usize>,
    pub dropped_tensors: usize,
    pub dropped_bytes: u64,
    pub skipped_lm_head: bool,
}

/// Map a HuggingFace Transformers tensor key to its canonical `llama.cpp` GGUF tensor name
/// (and optional Q/K row-permutation KV suffix) for `arch` using `tensorfs::gguf_names`.
pub fn map_hf_tensor_to_gguf(arch: &str, hf_key: &str) -> Option<UpstreamToGguf> {
    gguf_names::map_upstream_to_gguf(arch, hf_key)
}

/// Extract the 0-based language-model transformer block index from a GGUF tensor name
/// (`blk.<N>.<rest>` → `Some(N)`). Vision blocks (`v.blk.*`) return `None`.
pub fn parse_gguf_block_index(llama_name: &str) -> Option<usize> {
    let rest = llama_name.strip_prefix("blk.")?;
    let (digits, _) = rest.split_once('.')?;
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    digits.parse::<usize>().ok()
}

fn kv_u64(kv: &[(String, GgufValue)], key: &str) -> Option<u64> {
    kv.iter().find(|(k, _)| k == key).and_then(|(_, v)| match v {
        GgufValue::Uint8(n) => Some(u64::from(*n)),
        GgufValue::Uint16(n) => Some(u64::from(*n)),
        GgufValue::Uint32(n) => Some(u64::from(*n)),
        GgufValue::Uint64(n) => Some(*n),
        GgufValue::Int32(n) if *n >= 0 => Some(*n as u64),
        GgufValue::Int64(n) if *n >= 0 => Some(*n as u64),
        _ => None,
    })
}

fn resolve_permute_heads(
    kv: &[(String, GgufValue)],
    arch: &str,
    kv_suffix: &str,
) -> Result<u64> {
    let full = format!("{arch}.{kv_suffix}");
    let found = kv_u64(kv, &full).or_else(|| {
        if kv_suffix == "attention.head_count_kv" {
            kv_u64(kv, &format!("{arch}.attention.head_count"))
        } else {
            None
        }
    });
    match found {
        Some(n) if n > 0 => Ok(n),
        _ => Err(LoadError::Metadata(format!(
            "missing positive `{full}` KV entry required to permute Q/K rows for `{arch}`"
        ))),
    }
}

/// Complete in-memory GGUF metadata + tensor byte map derived from a TensorFS checkpoint.
#[derive(Clone, Debug, Default)]
pub struct GgufMetadataPlan {
    pub version: u32,
    pub kv: Vec<(String, GgufValue)>,
    pub tensors: Vec<MappedTensor>,
    tensor_index: BTreeMap<String, usize>,
}

/// Wire layout of `tfs import`'s `<file>.gguf.json` asset (mirrors `tensorfs::import::gguf::Meta`).
#[derive(Debug, Deserialize)]
struct GgufImportMeta {
    version: u32,
    kv: Vec<(String, String, Json)>,
    tensors: Vec<GgufImportRow>,
}

#[derive(Debug, Deserialize)]
struct GgufImportRow {
    name: String,
    #[serde(rename = "type")]
    ty: String,
    ne: Vec<u64>,
    from: Vec<(String, String, String)>,
    #[serde(default)]
    permute: Option<u64>,
}

impl GgufMetadataPlan {
    /// Build an in-memory GGUF load plan directly from a TensorFS [`Checkpoint`].
    ///
    /// Never writes any GGUF file to disk.
    pub fn from_checkpoint(ck: &Checkpoint, component_name: Option<&str>) -> Result<Self> {
        Self::from_checkpoint_with_options(ck, component_name, &LoadPlanOptions::default())
    }

    /// Build an in-memory GGUF load plan from a TensorFS [`Checkpoint`] with optional early-exit
    /// layer truncation (`max_layer`) and `lm_head` omission (`skip_lm_head`).
    pub fn from_checkpoint_with_options(
        ck: &Checkpoint,
        component_name: Option<&str>,
        opts: &LoadPlanOptions,
    ) -> Result<Self> {
        let component = match component_name {
            Some(name) => ck.component(name)?,
            None => ck
                .components()
                .first()
                .ok_or_else(|| LoadError::Metadata("checkpoint contains no components".into()))?,
        };

        // Path A: native `tfs import` GGUF record (`*.gguf.json` asset).
        let mut plan = if let Some((asset_name, _)) = component
            .assets
            .iter()
            .find(|(name, _)| name.to_ascii_lowercase().ends_with(".gguf.json"))
        {
            let raw = ck.asset(&component.name, asset_name)?;
            let meta: GgufImportMeta = serde_json::from_slice(&raw).map_err(|e| {
                LoadError::Metadata(format!("failed to parse {asset_name}: {e}"))
            })?;
            Self::from_import_meta(ck, meta)?
        } else {
            // Path B: direct `cozytensors` `ggml.*` / plain component with `config["gguf"]` KV map.
            Self::from_direct_component(component)?
        };

        if opts.max_layer.is_some() || opts.skip_lm_head {
            plan.apply_options(opts)?;
        }
        Ok(plan)
    }

    fn from_import_meta(ck: &Checkpoint, meta: GgufImportMeta) -> Result<Self> {
        let mut kv = Vec::with_capacity(meta.kv.len());
        for (key, kind, value) in &meta.kv {
            kv.push((key.clone(), GgufValue::from_json_kind(kind, value)?));
        }

        let mut tensors = Vec::with_capacity(meta.tensors.len());
        let mut tensor_index = BTreeMap::new();
        for row in meta.tensors {
            let ty = GgmlType::by_name(&row.ty).ok_or_else(|| LoadError::UnsupportedEncoding {
                tensor: row.name.clone(),
                detail: format!("unknown ggml type `{}`", row.ty),
            })?;
            if row.ne.is_empty() || row.ne.len() > GGML_MAX_DIMS {
                return Err(LoadError::InvalidShape {
                    tensor: row.name.clone(),
                    shape: row.ne.clone(),
                    ggml_type: row.ty,
                    detail: format!("rank must be in 1..={GGML_MAX_DIMS}"),
                });
            }
            let numel: u64 = row
                .ne
                .iter()
                .try_fold(1u64, |acc, &d| acc.checked_mul(d))
                .ok_or_else(|| LoadError::InvalidShape {
                    tensor: row.name.clone(),
                    shape: row.ne.clone(),
                    ggml_type: ty.name.to_owned(),
                    detail: "element count overflows u64".into(),
                })?;
            let nbytes = ty.bytes(numel).ok_or_else(|| LoadError::InvalidShape {
                tensor: row.name.clone(),
                shape: row.ne.clone(),
                ggml_type: ty.name.to_owned(),
                detail: format!("{numel} elements are not whole blocks of {}", ty.block),
            })?;

            let mut sources = Vec::with_capacity(row.from.len());
            let mut found_bytes = 0u64;
            for (comp, key, role) in &row.from {
                let tensor = ck.tensor(comp, key)?;
                let loc = match (&tensor.body, role.as_str()) {
                    (Body::Data(at), "") => *at,
                    (Body::Encoded { parts, .. }, wanted) => parts
                        .iter()
                        .find(|p| p.role == wanted)
                        .map(tensorfs::format::Part::at)
                        .ok_or_else(|| LoadError::UnsupportedEncoding {
                            tensor: row.name.clone(),
                            detail: format!("{comp}/{key} missing part `{wanted}`"),
                        })?,
                    _ => {
                        return Err(LoadError::UnsupportedEncoding {
                            tensor: row.name.clone(),
                            detail: format!("{comp}/{key} body does not match role `{role}`"),
                        });
                    }
                };
                found_bytes = found_bytes.saturating_add(loc.length);
                sources.push(loc);
            }
            if found_bytes != nbytes {
                return Err(LoadError::ByteLengthMismatch {
                    tensor: row.name,
                    expected: nbytes,
                    found: found_bytes,
                });
            }
            let idx = tensors.len();
            tensor_index.insert(row.name.clone(), idx);
            tensors.push(MappedTensor {
                llama_name: row.name,
                ggml_type_id: ty.id,
                ggml_type_name: ty.name.to_owned(),
                ne: row.ne,
                nbytes,
                sources,
                permute_heads: row.permute,
            });
        }

        Ok(Self {
            version: meta.version,
            kv,
            tensors,
            tensor_index,
        })
    }

    fn from_direct_component(component: &Component) -> Result<Self> {
        let mut kv = Vec::new();
        if let Some(gguf_obj) = component.config.get("gguf").and_then(Json::as_object) {
            for (key, entry) in gguf_obj {
                kv.push((key.clone(), GgufValue::from_config_entry(entry)?));
            }
        }

        let arch_name: Option<String> = kv
            .iter()
            .find(|(k, _)| k == "general.architecture")
            .and_then(|(_, v)| match v {
                GgufValue::String(s) => Some(s.clone()),
                _ => None,
            });

        let mut tensors = Vec::with_capacity(component.tensors.len());
        let mut tensor_index = BTreeMap::new();
        for tensor in &component.tensors {
            // Vision-only tensors such as Qwen3-VL's 5D `model.visual.patch_embed.proj.weight`
            // or FP8-quantized ViT weights cannot be represented directly in llama.cpp's text
            // `gguf_context`; they are synthesized separately into `mmproj` by `crate::mmproj`.
            let resolved = match resolve_tensor_ggml(tensor) {
                Ok(r) => r,
                Err(_) if is_vision_only_tensor_key(&tensor.key) => continue,
                Err(err) => return Err(err),
            };
            let ty = resolved.ggml_type;
            let loc = resolved.primary;
            let extras = resolved.companions;
            if tensor.shape.len() > GGML_MAX_DIMS && is_vision_only_tensor_key(&tensor.key) {
                continue;
            }
            let ne = cozy_shape_to_ggml_ne(&tensor.key, ty, &tensor.shape)?;
            let numel: u64 = ne.iter().product();
            let nbytes = ty.bytes(numel).expect("validated by cozy_shape_to_ggml_ne");
            if loc.length != nbytes {
                return Err(LoadError::ByteLengthMismatch {
                    tensor: tensor.key.clone(),
                    expected: nbytes,
                    found: loc.length,
                });
            }

            let (llama_name, permute_heads) = if let Some(arch) = arch_name.as_deref()
                && let Some(mapped) = map_hf_tensor_to_gguf(arch, &tensor.key)
            {
                let heads = match mapped.permute_kv.as_deref() {
                    Some(kv_suffix) => Some(resolve_permute_heads(&kv, arch, kv_suffix)?),
                    None => None,
                };
                (mapped.gguf_name, heads)
            } else {
                (tensor.key.clone(), None)
            };

            if tensor_index.contains_key(&llama_name) {
                return Err(LoadError::Metadata(format!(
                    "duplicate GGUF tensor name `{llama_name}` (from `{}`)",
                    tensor.key
                )));
            }
            let idx = tensors.len();
            tensor_index.insert(llama_name.clone(), idx);
            tensors.push(MappedTensor {
                llama_name: llama_name.clone(),
                ggml_type_id: ty.id,
                ggml_type_name: ty.name.to_owned(),
                ne,
                nbytes,
                sources: vec![loc],
                permute_heads,
            });

            // Companion parts (e.g. `ggml.nvfp4` `.scale` / `.input_scale`).
            for part in extras {
                let extra_name = format!("{llama_name}.{}", part.role);
                let extra_ty = ggml_type_for_plain_dtype(&part.dtype).ok_or_else(|| {
                    LoadError::UnsupportedEncoding {
                        tensor: extra_name.clone(),
                        detail: format!(
                            "companion part `{}` dtype {} has no direct ggml_type",
                            part.role, part.dtype
                        ),
                    }
                })?;
                let extra_loc = part.at();
                let extra_ne = if part.shape.is_empty() {
                    // TensorFS allows 0-D scalars (`shape = []`); ggml tensors require rank >= 1.
                    let elem_bytes = extra_ty.bytes(1).ok_or_else(|| LoadError::InvalidShape {
                        tensor: extra_name.clone(),
                        shape: part.shape.clone(),
                        ggml_type: extra_ty.name.to_owned(),
                        detail: "companion part dtype is not an unblocked scalar type".into(),
                    })?;
                    if extra_loc.length == 0 || !extra_loc.length.is_multiple_of(elem_bytes) {
                        return Err(LoadError::ByteLengthMismatch {
                            tensor: extra_name,
                            expected: elem_bytes,
                            found: extra_loc.length,
                        });
                    }
                    vec![extra_loc.length / elem_bytes]
                } else {
                    cozy_shape_to_ggml_ne(&extra_name, extra_ty, &part.shape)?
                };
                let extra_numel: u64 = extra_ne.iter().product();
                let extra_nbytes = extra_ty
                    .bytes(extra_numel)
                    .expect("validated by companion shape/dtype");
                if extra_loc.length != extra_nbytes {
                    return Err(LoadError::ByteLengthMismatch {
                        tensor: extra_name,
                        expected: extra_nbytes,
                        found: extra_loc.length,
                    });
                }
                let extra_idx = tensors.len();
                tensor_index.insert(extra_name.clone(), extra_idx);
                tensors.push(MappedTensor {
                    llama_name: extra_name,
                    ggml_type_id: extra_ty.id,
                    ggml_type_name: extra_ty.name.to_owned(),
                    ne: extra_ne,
                    nbytes: extra_nbytes,
                    sources: vec![extra_loc],
                    permute_heads: None,
                });
            }
        }

        Ok(Self {
            version: 3,
            kv,
            tensors,
            tensor_index,
        })
    }

    /// Return `general.architecture` from the plan's GGUF KV table if present.
    pub fn architecture(&self) -> Option<&str> {
        self.kv.iter().find_map(|(k, v)| match (k.as_str(), v) {
            ("general.architecture", GgufValue::String(s)) => Some(s.as_str()),
            _ => None,
        })
    }

    /// Return `<arch>.block_count` from the plan's GGUF KV table if present.
    pub fn block_count(&self) -> Option<usize> {
        let arch = self.architecture()?;
        let key = format!("{arch}.block_count");
        kv_u64(&self.kv, &key).and_then(|n| usize::try_from(n).ok())
    }

    /// Apply early-exit layer truncation and optional `lm_head` (`output.*`) removal in place.
    pub fn apply_options(&mut self, opts: &LoadPlanOptions) -> Result<TruncationSummary> {
        self.truncate_layers(opts.max_layer, opts.skip_lm_head)
    }

    /// Prune trailing transformer blocks (`blk.{i}.*` with `i >= max_layer`) and/or `output.*`
    /// (`lm_head`) from this load plan in place, updating `<arch>.block_count` and any matching
    /// per-layer KV arrays so `libllama` never allocates or evaluates dropped layers.
    pub fn truncate_layers(
        &mut self,
        max_layer: Option<usize>,
        skip_lm_head: bool,
    ) -> Result<TruncationSummary> {
        if let Some(0) = max_layer {
            return Err(LoadError::Metadata(
                "max_layer must be >= 1 when truncating transformer layers".into(),
            ));
        }

        let arch = self.architecture().map(str::to_owned);
        let original_layers = self.block_count();
        let mut kept_layers = original_layers;

        if let Some(cap) = max_layer {
            if let Some(arch_name) = arch.as_deref() {
                let block_key = format!("{arch_name}.block_count");
                let arch_prefix = format!("{arch_name}.");
                let mut trimmed_from: Option<usize> = None;

                for (k, v) in &mut self.kv {
                    if *k == block_key {
                        let cur = match *v {
                            GgufValue::Uint32(n) => Some(n as usize),
                            GgufValue::Uint64(n) => usize::try_from(n).ok(),
                            GgufValue::Int32(n) if n >= 0 => Some(n as usize),
                            GgufValue::Int64(n) if n >= 0 => usize::try_from(n).ok(),
                            _ => None,
                        };
                        if let Some(orig) = cur {
                            if cap < orig {
                                trimmed_from = Some(orig);
                                kept_layers = Some(cap);
                                *v = match *v {
                                    GgufValue::Uint32(_) => GgufValue::Uint32(
                                        u32::try_from(cap).map_err(|_| {
                                            LoadError::Metadata("max_layer exceeds u32".into())
                                        })?,
                                    ),
                                    GgufValue::Uint64(_) => GgufValue::Uint64(cap as u64),
                                    GgufValue::Int32(_) => GgufValue::Int32(
                                        i32::try_from(cap).map_err(|_| {
                                            LoadError::Metadata("max_layer exceeds i32".into())
                                        })?,
                                    ),
                                    GgufValue::Int64(_) => GgufValue::Int64(cap as i64),
                                    _ => unreachable!(),
                                };
                            } else {
                                kept_layers = Some(orig);
                            }
                        }
                    }
                }

                // Trim per-layer KV arrays (e.g. per-layer head counts, FFN dims, SWA masks)
                // whose length matches the original `block_count`, skipping known non-per-layer
                // architecture arrays such as `<arch>.rope.dimension_sections` (e.g. M-RoPE 3/4-axis
                // section widths, which can happen to equal `block_count` in tiny test fixtures).
                if let Some(orig) = trimmed_from {
                    for (k, v) in &mut self.kv {
                        let Some(suffix) = k.strip_prefix(&arch_prefix) else {
                            continue;
                        };
                        if matches!(
                            suffix,
                            "rope.dimension_sections" | "rope.scaling.factors"
                        ) {
                            continue;
                        }
                        if let GgufValue::Array { values, .. } = v
                            && values.len() == orig
                        {
                            values.truncate(cap);
                        }
                    }
                }
            } else {
                kept_layers = Some(cap);
            }
        }

        let mut dropped_tensors = 0usize;
        let mut dropped_bytes = 0u64;
        let mut skipped_lm_head = false;
        let mut kept = Vec::with_capacity(self.tensors.len());
        let mut index = BTreeMap::new();

        for tensor in self.tensors.drain(..) {
            let drop_for_layer = max_layer.is_some_and(|cap| {
                parse_gguf_block_index(&tensor.llama_name).is_some_and(|bid| bid >= cap)
            });
            let is_lm_head =
                tensor.llama_name == "output.weight" || tensor.llama_name == "output.bias";
            let drop_for_head = skip_lm_head && is_lm_head;

            if drop_for_layer || drop_for_head {
                dropped_tensors += 1;
                dropped_bytes = dropped_bytes.saturating_add(tensor.nbytes);
                if drop_for_head {
                    skipped_lm_head = true;
                }
            } else {
                let idx = kept.len();
                index.insert(tensor.llama_name.clone(), idx);
                kept.push(tensor);
            }
        }

        self.tensors = kept;
        self.tensor_index = index;

        Ok(TruncationSummary {
            original_layers,
            kept_layers,
            dropped_tensors,
            dropped_bytes,
            skipped_lm_head,
        })
    }

    /// Look up a mapped tensor by its llama.cpp name.
    pub fn tensor(&self, llama_name: &str) -> Option<&MappedTensor> {
        self.tensor_index.get(llama_name).map(|&i| &self.tensors[i])
    }

    /// Total weight bytes across every tensor in the plan.
    pub fn total_weight_bytes(&self) -> u64 {
        self.tensors.iter().map(|t| t.nbytes).sum()
    }

    /// Effective GGUF alignment (`general.alignment` KV entry if present, else 32).
    pub fn alignment(&self) -> Result<u64> {
        for (k, v) in &self.kv {
            if k == "general.alignment" {
                let a = match v {
                    GgufValue::Uint32(n) => u64::from(*n),
                    GgufValue::Uint64(n) => *n,
                    _ => {
                        return Err(LoadError::Metadata(
                            "general.alignment must be u32 or u64".into(),
                        ));
                    }
                };
                if a == 0 || !a.is_power_of_two() {
                    return Err(LoadError::Metadata(format!(
                        "general.alignment {a} must be a positive power of two"
                    )));
                }
                return Ok(a);
            }
        }
        Ok(GGUF_DEFAULT_ALIGNMENT)
    }

    /// Read a tensor's raw ggml bytes from `ck` into `dst` (applying llama's Q/K row
    /// re-permutation if the tensor was imported with `permute_heads`).
    pub fn read_tensor_bytes(
        &self,
        ck: &Checkpoint,
        llama_name: &str,
        dst: &mut [u8],
    ) -> Result<()> {
        let info = self
            .tensor(llama_name)
            .ok_or_else(|| LoadError::MissingTensor(llama_name.to_owned()))?;
        if dst.len() as u64 != info.nbytes {
            return Err(LoadError::ByteLengthMismatch {
                tensor: llama_name.to_owned(),
                expected: info.nbytes,
                found: dst.len() as u64,
            });
        }
        let mut cursor = 0usize;
        for loc in &info.sources {
            let len = loc.length as usize;
            ck.bytes_into(loc, &mut dst[cursor..cursor + len])?;
            cursor += len;
        }
        if let Some(heads) = info.permute_heads {
            let rows = info.ne.get(1).copied().unwrap_or(info.ne[0]);
            let permuted = permute_qk_rows(dst, rows, heads)?;
            dst.copy_from_slice(&permuted);
        }
        Ok(())
    }

    /// Serialize the in-memory GGUF v3 header (magic, version, KV table, tensor info table,
    /// alignment padding) for verification or tooling — never written to disk by `cozy-llm`.
    pub fn encode_gguf_header(&self) -> Result<Vec<u8>> {
        let align = self.alignment()?;
        let mut out = Vec::with_capacity(4096);
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&self.version.to_le_bytes());
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(self.kv.len() as u64).to_le_bytes());

        for (key, val) in &self.kv {
            write_gguf_string(key, &mut out);
            out.extend_from_slice(&val.wire_tag().to_le_bytes());
            val.write_gguf_payload(&mut out);
        }

        let mut data_offset = 0u64;
        for t in &self.tensors {
            write_gguf_string(&t.llama_name, &mut out);
            out.extend_from_slice(&(t.ne.len() as u32).to_le_bytes());
            for &d in &t.ne {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&t.ggml_type_id.to_le_bytes());
            out.extend_from_slice(&data_offset.to_le_bytes());
            let end = data_offset
                .checked_add(t.nbytes)
                .ok_or_else(|| LoadError::Metadata("tensor offset overflow".into()))?;
            data_offset = end.next_multiple_of(align);
        }

        let padded = (out.len() as u64).next_multiple_of(align) as usize;
        out.resize(padded, 0);
        Ok(out)
    }
}

/// Re-apply llama.cpp's interleaved rotary Q/K row permutation (`upstream row u -> gguf row g`).
///
/// Refuses invalid geometry (`rows == 0`, `heads == 0`, `rows % heads != 0`, odd `head_dim`,
/// or `upstream.len()` not divisible by `rows`) instead of silently truncating or returning
/// unpermuted bytes.
pub fn permute_qk_rows(upstream: &[u8], rows: u64, heads: u64) -> Result<Vec<u8>> {
    if rows == 0 || heads == 0 || !rows.is_multiple_of(heads) {
        return Err(LoadError::Metadata(format!(
            "invalid Q/K permutation geometry: rows={rows}, heads={heads}"
        )));
    }
    let head_dim = rows / heads;
    if !head_dim.is_multiple_of(2) {
        return Err(LoadError::Metadata(format!(
            "invalid Q/K permutation head_dim={head_dim} (must be even)"
        )));
    }
    let rows_usize = usize::try_from(rows)
        .map_err(|_| LoadError::Metadata(format!("Q/K permutation rows={rows} overflows usize")))?;
    if !upstream.len().is_multiple_of(rows_usize) {
        return Err(LoadError::Metadata(format!(
            "Q/K permutation byte length {} is not divisible by rows={rows}",
            upstream.len()
        )));
    }
    let row_bytes = upstream.len() / rows_usize;
    let mut out = vec![0u8; upstream.len()];
    let half = head_dim / 2;
    for u in 0..rows {
        let h = u / head_dim;
        let i = u % head_dim;
        let g = h * head_dim + if i < half { 2 * i } else { 2 * (i - half) + 1 };
        let src = (u as usize) * row_bytes;
        let dst = (g as usize) * row_bytes;
        out[dst..dst + row_bytes].copy_from_slice(&upstream[src..src + row_bytes]);
    }
    Ok(out)
}

// --------------------------------------------------------------------------- live libllama bridge

#[cfg(feature = "llama")]
#[allow(unsafe_code)]
pub mod live {
    //! Live `gguf_context` construction and `llama_model_init_from_user` fill callback.

    use std::ffi::{c_void, CStr, CString};
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::sync::Mutex;

    use tensorfs::store::Checkpoint;

    use super::{GgufMetadataPlan, GgufScalarType, GgufValue, LoadError, Result};
    use crate::ffi;

    /// Owned in-memory `gguf_context` + backing `ggml_context` for tensor descriptors.
    pub struct InMemoryGguf {
        pub gguf: *mut ffi::GgufContext,
        tensors_ctx: *mut ffi::GgmlContext,
    }

    impl Drop for InMemoryGguf {
        fn drop(&mut self) {
            // SAFETY: Both pointers were initialized by `gguf_init_empty` / `ggml_init` and
            // are freed at most once here.
            unsafe {
                if !self.gguf.is_null() {
                    ffi::gguf_free(self.gguf);
                }
                if !self.tensors_ctx.is_null() {
                    ffi::ggml_free(self.tensors_ctx);
                }
            }
        }
    }

    /// Construct a `gguf_context` entirely in memory from `plan` (zero GGUF file on disk).
    pub fn build_gguf_context(plan: &GgufMetadataPlan) -> Result<InMemoryGguf> {
        // SAFETY: `gguf_init_empty` takes no preconditions and returns an owned context.
        let gguf = unsafe { ffi::gguf_init_empty() };
        if gguf.is_null() {
            return Err(LoadError::Metadata("gguf_init_empty returned null".into()));
        }
        // RAII guard ensures every early `?` return frees `gguf` (and `tensors_ctx` once set).
        let mut owned = InMemoryGguf {
            gguf,
            tensors_ctx: std::ptr::null_mut(),
        };

        for (key, value) in &plan.kv {
            let ckey = CString::new(key.as_str())
                .map_err(|_| LoadError::Metadata(format!("KV key contains NUL: {key:?}")))?;
            set_kv(owned.gguf, &ckey, value)?;
        }

        // SAFETY: `ggml_tensor_overhead` is pure and reads only a compile-time struct size.
        let overhead = unsafe { ffi::ggml_tensor_overhead() };
        let mem_size = overhead
            .checked_mul(plan.tensors.len().saturating_add(1))
            .ok_or_else(|| LoadError::Metadata("ggml tensor metadata size overflow".into()))?;
        // SAFETY: `ggml_init` with `no_alloc = true` and `mem_buffer = NULL` allocates only
        // descriptor metadata for `plan.tensors.len() + 1` tensor structs.
        let tensors_ctx = unsafe {
            ffi::ggml_init(ffi::GgmlInitParams {
                mem_size,
                mem_buffer: std::ptr::null_mut(),
                no_alloc: true,
            })
        };
        if tensors_ctx.is_null() {
            return Err(LoadError::Metadata("ggml_init returned null".into()));
        }
        owned.tensors_ctx = tensors_ctx;

        for t in &plan.tensors {
            let ne_i64: Vec<i64> = t
                .ne
                .iter()
                .map(|&d| {
                    i64::try_from(d).map_err(|_| LoadError::InvalidShape {
                        tensor: t.llama_name.clone(),
                        shape: t.ne.clone(),
                        ggml_type: t.ggml_type_name.clone(),
                        detail: format!("dimension {d} exceeds i64::MAX"),
                    })
                })
                .collect::<Result<_>>()?;
            let cname = CString::new(t.llama_name.as_str()).map_err(|_| {
                LoadError::Metadata(format!("tensor name contains NUL: {:?}", t.llama_name))
            })?;
            // SAFETY: `owned.tensors_ctx` has capacity for all tensors; `ne_i64` has length 1..=4.
            let tensor = unsafe {
                ffi::ggml_new_tensor(
                    owned.tensors_ctx,
                    t.ggml_type_id,
                    ne_i64.len() as std::ffi::c_int,
                    ne_i64.as_ptr(),
                )
            };
            if tensor.is_null() {
                return Err(LoadError::Metadata(format!(
                    "ggml_new_tensor returned null for `{}`",
                    t.llama_name
                )));
            }
            // SAFETY: `tensor` is non-null, `cname` is NUL-terminated, and `owned.gguf` is valid.
            unsafe {
                ffi::ggml_set_name(tensor, cname.as_ptr());
                ffi::gguf_add_tensor(owned.gguf, tensor);
            }
        }

        Ok(owned)
    }

    fn collect_typed<T>(
        values: &[GgufValue],
        kind: &str,
        extract: impl Fn(&GgufValue) -> Option<T>,
    ) -> Result<Vec<T>> {
        values
            .iter()
            .map(|v| {
                extract(v).ok_or_else(|| {
                    LoadError::Metadata(format!("mismatched {kind} array element: {v:?}"))
                })
            })
            .collect()
    }

    fn set_kv(gguf: *mut ffi::GgufContext, key: &CString, value: &GgufValue) -> Result<()> {
        let k = key.as_ptr();
        // SAFETY: `gguf` is valid and `k` is a NUL-terminated string.
        unsafe {
            match value {
                GgufValue::Uint8(v) => ffi::gguf_set_val_u8(gguf, k, *v),
                GgufValue::Int8(v) => ffi::gguf_set_val_i8(gguf, k, *v),
                GgufValue::Uint16(v) => ffi::gguf_set_val_u16(gguf, k, *v),
                GgufValue::Int16(v) => ffi::gguf_set_val_i16(gguf, k, *v),
                GgufValue::Uint32(v) => ffi::gguf_set_val_u32(gguf, k, *v),
                GgufValue::Int32(v) => ffi::gguf_set_val_i32(gguf, k, *v),
                GgufValue::Float32(v) => ffi::gguf_set_val_f32(gguf, k, *v),
                GgufValue::Bool(v) => ffi::gguf_set_val_bool(gguf, k, *v),
                GgufValue::Uint64(v) => ffi::gguf_set_val_u64(gguf, k, *v),
                GgufValue::Int64(v) => ffi::gguf_set_val_i64(gguf, k, *v),
                GgufValue::Float64(v) => ffi::gguf_set_val_f64(gguf, k, *v),
                GgufValue::String(s) => {
                    let cs = CString::new(s.as_str()).map_err(|_| {
                        LoadError::Metadata(format!("string KV contains NUL for {key:?}"))
                    })?;
                    ffi::gguf_set_val_str(gguf, k, cs.as_ptr());
                }
                GgufValue::Array { elem_type, values } => match elem_type {
                    GgufScalarType::String => {
                        let cstrings: Vec<CString> = values
                            .iter()
                            .map(|v| match v {
                                GgufValue::String(s) => CString::new(s.as_str()).map_err(|_| {
                                    LoadError::Metadata("array string contains NUL".into())
                                }),
                                _ => Err(LoadError::Metadata("mismatched string array elem".into())),
                            })
                            .collect::<Result<_>>()?;
                        let mut ptrs: Vec<*const std::ffi::c_char> =
                            cstrings.iter().map(|s| s.as_ptr()).collect();
                        ffi::gguf_set_arr_str(gguf, k, ptrs.as_mut_ptr(), ptrs.len());
                    }
                    GgufScalarType::Uint8 => {
                        let data = collect_typed(values, "u8", |v| match v {
                            GgufValue::Uint8(x) => Some(*x),
                            _ => None,
                        })?;
                        ffi::gguf_set_arr_data(gguf, k, elem_type.wire_tag(), data.as_ptr().cast(), data.len());
                    }
                    GgufScalarType::Int8 => {
                        let data = collect_typed(values, "i8", |v| match v {
                            GgufValue::Int8(x) => Some(*x),
                            _ => None,
                        })?;
                        ffi::gguf_set_arr_data(gguf, k, elem_type.wire_tag(), data.as_ptr().cast(), data.len());
                    }
                    GgufScalarType::Uint16 => {
                        let data = collect_typed(values, "u16", |v| match v {
                            GgufValue::Uint16(x) => Some(*x),
                            _ => None,
                        })?;
                        ffi::gguf_set_arr_data(gguf, k, elem_type.wire_tag(), data.as_ptr().cast(), data.len());
                    }
                    GgufScalarType::Int16 => {
                        let data = collect_typed(values, "i16", |v| match v {
                            GgufValue::Int16(x) => Some(*x),
                            _ => None,
                        })?;
                        ffi::gguf_set_arr_data(gguf, k, elem_type.wire_tag(), data.as_ptr().cast(), data.len());
                    }
                    GgufScalarType::Uint32 => {
                        let data = collect_typed(values, "u32", |v| match v {
                            GgufValue::Uint32(x) => Some(*x),
                            _ => None,
                        })?;
                        ffi::gguf_set_arr_data(gguf, k, elem_type.wire_tag(), data.as_ptr().cast(), data.len());
                    }
                    GgufScalarType::Int32 => {
                        let data = collect_typed(values, "i32", |v| match v {
                            GgufValue::Int32(x) => Some(*x),
                            _ => None,
                        })?;
                        ffi::gguf_set_arr_data(gguf, k, elem_type.wire_tag(), data.as_ptr().cast(), data.len());
                    }
                    GgufScalarType::Float32 => {
                        let data = collect_typed(values, "f32", |v| match v {
                            GgufValue::Float32(x) => Some(*x),
                            _ => None,
                        })?;
                        ffi::gguf_set_arr_data(gguf, k, elem_type.wire_tag(), data.as_ptr().cast(), data.len());
                    }
                    GgufScalarType::Bool => {
                        let data = collect_typed(values, "bool", |v| match v {
                            GgufValue::Bool(b) => Some(i8::from(*b)),
                            _ => None,
                        })?;
                        ffi::gguf_set_arr_data(gguf, k, elem_type.wire_tag(), data.as_ptr().cast(), data.len());
                    }
                    GgufScalarType::Uint64 => {
                        let data = collect_typed(values, "u64", |v| match v {
                            GgufValue::Uint64(x) => Some(*x),
                            _ => None,
                        })?;
                        ffi::gguf_set_arr_data(gguf, k, elem_type.wire_tag(), data.as_ptr().cast(), data.len());
                    }
                    GgufScalarType::Int64 => {
                        let data = collect_typed(values, "i64", |v| match v {
                            GgufValue::Int64(x) => Some(*x),
                            _ => None,
                        })?;
                        ffi::gguf_set_arr_data(gguf, k, elem_type.wire_tag(), data.as_ptr().cast(), data.len());
                    }
                    GgufScalarType::Float64 => {
                        let data = collect_typed(values, "f64", |v| match v {
                            GgufValue::Float64(x) => Some(*x),
                            _ => None,
                        })?;
                        ffi::gguf_set_arr_data(gguf, k, elem_type.wire_tag(), data.as_ptr().cast(), data.len());
                    }
                },
            }
        }
        Ok(())
    }

    #[derive(Default)]
    struct FillState {
        staging: Vec<u8>,
        filled_bytes: u64,
        disk_to_host_ns: u64,
        host_to_device_ns: u64,
        error: Option<String>,
    }

    /// Context passed as `set_tensor_data_ud` to `llama_model_init_from_user`.
    ///
    /// Synchronized internally with a [`Mutex`] so [`fill_tensor_data`] only ever borrows a shared
    /// `&FillContext` and remains data-race-free even if `libllama` invokes `set_tensor_data`
    /// concurrently from multiple worker threads.
    pub struct FillContext<'a> {
        pub checkpoint: &'a Checkpoint,
        pub plan: &'a GgufMetadataPlan,
        state: Mutex<FillState>,
    }

    impl<'a> FillContext<'a> {
        pub fn new(checkpoint: &'a Checkpoint, plan: &'a GgufMetadataPlan) -> Self {
            Self {
                checkpoint,
                plan,
                state: Mutex::new(FillState::default()),
            }
        }

        pub fn filled_bytes(&self) -> u64 {
            match self.state.lock() {
                Ok(st) => st.filled_bytes,
                Err(poisoned) => poisoned.into_inner().filled_bytes,
            }
        }

        pub fn disk_to_host_ms(&self) -> f64 {
            let ns = match self.state.lock() {
                Ok(st) => st.disk_to_host_ns,
                Err(poisoned) => poisoned.into_inner().disk_to_host_ns,
            };
            (ns as f64) / 1_000_000.0
        }

        pub fn host_to_device_ms(&self) -> f64 {
            let ns = match self.state.lock() {
                Ok(st) => st.host_to_device_ns,
                Err(poisoned) => poisoned.into_inner().host_to_device_ns,
            };
            (ns as f64) / 1_000_000.0
        }

        pub fn error(&self) -> Option<String> {
            match self.state.lock() {
                Ok(st) => st.error.clone(),
                Err(poisoned) => poisoned
                    .into_inner()
                    .error
                    .clone()
                    .or_else(|| Some("fill_tensor_data mutex poisoned".into())),
            }
        }
    }

    /// `set_tensor_data` callback for `llama_model_init_from_user` that streams each tensor's
    /// bytes straight from TensorFS into `ggml_backend_tensor_set`.
    ///
    /// Never unwinds across the C ABI boundary and checks `ggml_get_name` for NULL.
    ///
    /// # Safety
    /// `tensor` must be null or a valid `ggml_tensor*`, and `user_data` must be null or point to
    /// a live `FillContext` outliving the `llama_model_init_from_user` call.
    pub unsafe extern "C" fn fill_tensor_data(tensor: *mut ffi::GgmlTensor, user_data: *mut c_void) {
        if tensor.is_null() || user_data.is_null() {
            return;
        }
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            // SAFETY: Caller guarantees `user_data` points to a live `FillContext`. Borrowing
            // immutably (`&FillContext`) with internal mutex synchronization avoids `&mut`
            // aliasing UB if `libllama` invokes callbacks from multiple threads.
            let ctx = unsafe { &*(user_data as *const FillContext<'_>) };
            let mut st = match ctx.state.lock() {
                Ok(guard) => guard,
                Err(_) => return,
            };
            if st.error.is_some() {
                return;
            }
            // SAFETY: `tensor` is non-null and valid per `llama_model_init_from_user`.
            let name_ptr = unsafe { ffi::ggml_get_name(tensor) };
            if name_ptr.is_null() {
                st.error = Some("ggml_get_name returned null".into());
                return;
            }
            // SAFETY: `name_ptr` is non-null and NUL-terminated per `ggml_get_name`.
            let name = unsafe { CStr::from_ptr(name_ptr) }
                .to_string_lossy()
                .into_owned();
            // SAFETY: `tensor` is non-null and valid per `llama_model_init_from_user`.
            let nbytes = unsafe { ffi::ggml_nbytes(tensor) };
            if st.staging.len() < nbytes {
                st.staging.resize(nbytes, 0);
            }
            let t_read = std::time::Instant::now();
            if let Err(err) = ctx
                .plan
                .read_tensor_bytes(ctx.checkpoint, &name, &mut st.staging[..nbytes])
            {
                st.error = Some(format!("{name}: {err}"));
                return;
            }
            let read_ns = u64::try_from(t_read.elapsed().as_nanos()).unwrap_or(u64::MAX);
            st.disk_to_host_ns = st.disk_to_host_ns.saturating_add(read_ns);

            let t_h2d = std::time::Instant::now();
            // SAFETY: `st.staging[..nbytes]` holds the exact tensor bytes for `tensor`.
            unsafe {
                ffi::ggml_backend_tensor_set(tensor, st.staging.as_ptr().cast(), 0, nbytes);
            }
            let h2d_ns = u64::try_from(t_h2d.elapsed().as_nanos()).unwrap_or(u64::MAX);
            st.host_to_device_ns = st.host_to_device_ns.saturating_add(h2d_ns);
            st.filled_bytes = st.filled_bytes.saturating_add(nbytes as u64);
        }));
        if outcome.is_err() {
            let _ = catch_unwind(AssertUnwindSafe(|| {
                // SAFETY: `user_data` was verified non-null above and points to `FillContext`.
                let ctx = unsafe { &*(user_data as *const FillContext<'_>) };
                match ctx.state.lock() {
                    Ok(mut st) => {
                        if st.error.is_none() {
                            st.error = Some("panic inside fill_tensor_data".into());
                        }
                    }
                    Err(mut poisoned) => {
                        let st = poisoned.get_mut();
                        if st.error.is_none() {
                            st.error = Some("panic inside fill_tensor_data".into());
                        }
                    }
                }
            }));
        }
    }

    /// No-op callback for `no_alloc = true` footprint simulation passes.
    ///
    /// # Safety
    /// Never dereferences either pointer; safe to pass as `set_tensor_data` to
    /// `llama_model_init_from_user`.
    pub unsafe extern "C" fn noop_tensor_data(_tensor: *mut ffi::GgmlTensor, _user_data: *mut c_void) {}
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use tensorfs::format::{ClassRef, Component, Config, Encoding, Header, ObjectRef, Part, Tensor};
    use tensorfs::store::Store;

    fn make_ggml_fixture_checkpoint() -> (tempfile::TempDir, Checkpoint) {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = Store::open(dir.path()).expect("open store");

        // Chunk layout (4 KiB aligned offsets per cozytensors/1):
        // - offset 0:    `blk.0.attn_q.weight` (ggml.q8_0, logical shape [2, 32] -> 2 blocks * 34 B = 68 B)
        // - offset 4096: `blk.0.attn_norm.weight` (plain F32, shape [32] -> 128 B)
        let mut chunk = vec![0u8; 8192];
        for (i, b) in chunk[0..68].iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(3).wrapping_add(1);
        }
        for i in 0..32usize {
            let bytes = ((i as f32) * 0.25).to_le_bytes();
            chunk[4096 + i * 4..4096 + (i + 1) * 4].copy_from_slice(&bytes);
        }
        let chunk_ref = store.put_bytes(&chunk).expect("put chunk");

        let mut gguf_kv = serde_json::Map::new();
        gguf_kv.insert(
            "general.architecture".into(),
            serde_json::json!({"type": "STRING", "value": "qwen35"}),
        );
        gguf_kv.insert(
            "qwen35.block_count".into(),
            serde_json::json!({"type": "UINT32", "value": 1}),
        );
        gguf_kv.insert(
            "tokenizer.ggml.tokens".into(),
            serde_json::json!({"type": "array", "sub": "STRING", "value": ["<bos>", "hello", "world"]}),
        );
        let mut config = Config::new();
        config.insert("gguf".into(), Json::Object(gguf_kv));

        let q8_0 = GgmlType::by_name("q8_0").expect("q8_0");
        let t_quant = Tensor {
            key: "blk.0.attn_q.weight".into(),
            dtype: Dtype::F32,
            shape: vec![2, 32],
            body: Body::Encoded {
                encoding: Encoding {
                    scheme: "ggml.q8_0".into(),
                    params: BTreeMap::from([("block_size".into(), q8_0.block.into())]),
                },
                parts: vec![Part {
                    role: "blocks".into(),
                    dtype: Dtype::U8,
                    shape: vec![2, 1, 34],
                    chunk: 0,
                    offset: 0,
                    length: 68,
                }],
            },
        };
        let t_norm = Tensor {
            key: "blk.0.attn_norm.weight".into(),
            dtype: Dtype::F32,
            shape: vec![32],
            body: Body::Data(Location {
                chunk: 0,
                offset: 4096,
                length: 128,
            }),
        };

        let header = Header::new(
            vec![chunk_ref],
            None,
            vec![Component {
                name: "model".into(),
                class: ClassRef::new("cozy", "0", "ggml"),
                config,
                tensors: vec![t_quant, t_norm],
                assets: BTreeMap::new(),
                config_file: None,
            }],
            BTreeMap::new(),
        )
        .expect("valid header");
        let header_ref: ObjectRef = store
            .put_bytes(&header.to_cbor().expect("cbor"))
            .expect("put header");
        let ck = store.checkpoint(&header_ref).expect("open checkpoint");
        (dir, ck)
    }

    #[test]
    fn maps_cozytensors_ggml_and_plain_dtypes() {
        assert_eq!(ggml_type_for_plain_dtype(&Dtype::F32).map(|t| t.id), Some(0));
        assert_eq!(ggml_type_for_plain_dtype(&Dtype::F16).map(|t| t.id), Some(1));
        assert_eq!(ggml_type_for_plain_dtype(&Dtype::BF16).map(|t| t.id), Some(30));
        assert_eq!(ggml_type_for_plain_dtype(&Dtype::U8), None);

        assert_eq!(ggml_type_for_scheme("ggml.q4_0").map(|t| t.id), Some(2));
        assert_eq!(ggml_type_for_scheme("ggml.q8_0").map(|t| t.id), Some(8));
        assert_eq!(ggml_type_for_scheme("ggml.q4_k").map(|t| t.id), Some(12));
        assert_eq!(ggml_type_for_scheme("ggml.q6_k").map(|t| t.id), Some(14));
        assert_eq!(ggml_type_for_scheme("ggml.mxfp4").map(|t| t.id), Some(39));
        assert_eq!(ggml_type_for_scheme("ggml.nvfp4").map(|t| t.id), Some(40));
        assert_eq!(ggml_type_for_scheme("fp8.tensorwise"), None);
    }

    #[test]
    fn builds_in_memory_gguf_plan_and_reads_tensor_bytes_from_tensorfs() {
        let (_dir, ck) = make_ggml_fixture_checkpoint();
        let plan = GgufMetadataPlan::from_checkpoint(&ck, Some("model")).expect("build plan");

        assert_eq!(plan.version, 3);
        assert_eq!(plan.kv.len(), 3);
        assert_eq!(plan.tensors.len(), 2);
        assert_eq!(plan.total_weight_bytes(), 68 + 128);

        let q = plan.tensor("blk.0.attn_q.weight").expect("attn_q");
        assert_eq!(q.ggml_type_id, 8);
        assert_eq!(q.ggml_type_name, "q8_0");
        // Logical shape [2, 32] reverses to ggml ne [32, 2].
        assert_eq!(q.ne, vec![32, 2]);
        assert_eq!(q.nbytes, 68);

        let mut buf = vec![0u8; 68];
        plan.read_tensor_bytes(&ck, "blk.0.attn_q.weight", &mut buf)
            .expect("read q8_0 bytes");
        assert_eq!(buf[0], 1);
        assert_eq!(buf[1], 4);
        assert_eq!(buf[67], (67u8).wrapping_mul(3).wrapping_add(1));

        // Deterministic GGUF v3 header verification (in-memory only).
        let hdr = plan.encode_gguf_header().expect("encode header");
        assert_eq!(&hdr[0..4], b"GGUF");
        assert_eq!(u32::from_le_bytes(hdr[4..8].try_into().unwrap()), 3);
        assert_eq!(u64::from_le_bytes(hdr[8..16].try_into().unwrap()), 2);
        assert_eq!(u64::from_le_bytes(hdr[16..24].try_into().unwrap()), 3);
        assert_eq!(hdr.len() % (GGUF_DEFAULT_ALIGNMENT as usize), 0);
    }

    #[test]
    fn permutes_qk_rows_in_llama_interleaved_order() {
        // 1 head, head_dim = 4, 2 bytes per row: upstream [0, 1, 2, 3] -> gguf [0, 2, 1, 3].
        let upstream = vec![0u8, 0, 1, 1, 2, 2, 3, 3];
        let permuted = permute_qk_rows(&upstream, 4, 1).expect("valid geometry");
        assert_eq!(permuted, vec![0, 0, 2, 2, 1, 1, 3, 3]);
    }

    #[test]
    fn permute_qk_rows_refuses_bad_divisor_and_invalid_geometry() {
        // Byte length 7 is not divisible by 4 rows.
        let err = permute_qk_rows(&[0u8; 7], 4, 1).expect_err("must reject bad byte divisor");
        assert!(err.to_string().contains("not divisible"), "unexpected: {err}");

        // rows == 0 or heads == 0.
        assert!(permute_qk_rows(&[0u8; 8], 0, 1).is_err());
        assert!(permute_qk_rows(&[0u8; 8], 4, 0).is_err());

        // rows not divisible by heads.
        assert!(permute_qk_rows(&[0u8; 12], 6, 4).is_err());

        // Odd head_dim (6 / 2 = 3).
        assert!(permute_qk_rows(&[0u8; 12], 6, 2).is_err());
    }

    #[test]
    fn companion_part_uses_actual_dtype_and_shape_including_non_4_byte_lengths() {
        let nvfp4 = GgmlType::by_name("nvfp4").expect("nvfp4");
        let component = Component {
            name: "model".into(),
            class: ClassRef::new("cozy", "0", "ggml"),
            config: Config::new(),
            tensors: vec![Tensor {
                key: "blk.0.attn_q.weight".into(),
                dtype: Dtype::F32,
                shape: vec![1, 64],
                body: Body::Encoded {
                    encoding: Encoding {
                        scheme: "ggml.nvfp4".into(),
                        params: BTreeMap::from([("block_size".into(), nvfp4.block.into())]),
                    },
                    parts: vec![
                        Part {
                            role: "blocks".into(),
                            dtype: Dtype::U8,
                            shape: vec![1, 1, 36],
                            chunk: 0,
                            offset: 0,
                            length: 36,
                        },
                        // Non-4-byte F16 scalar companion (2 bytes).
                        Part {
                            role: "scale".into(),
                            dtype: Dtype::F16,
                            shape: vec![1],
                            chunk: 0,
                            offset: 64,
                            length: 2,
                        },
                        // Multi-element F32 companion (12 bytes -> ne = [3]).
                        Part {
                            role: "input_scale".into(),
                            dtype: Dtype::F32,
                            shape: vec![3],
                            chunk: 0,
                            offset: 128,
                            length: 12,
                        },
                        // 0-D F64 scalar companion (8 bytes -> ne = [1]).
                        Part {
                            role: "global_scale".into(),
                            dtype: Dtype::F64,
                            shape: vec![],
                            chunk: 0,
                            offset: 192,
                            length: 8,
                        },
                    ],
                },
            }],
            assets: BTreeMap::new(),
            config_file: None,
        };

        let plan = GgufMetadataPlan::from_direct_component(&component).expect("build plan");
        let scale = plan
            .tensor("blk.0.attn_q.weight.scale")
            .expect("scale tensor");
        assert_eq!(scale.ggml_type_name, "f16");
        assert_eq!(scale.ne, vec![1]);
        assert_eq!(scale.nbytes, 2);

        let input_scale = plan
            .tensor("blk.0.attn_q.weight.input_scale")
            .expect("input_scale tensor");
        assert_eq!(input_scale.ggml_type_name, "f32");
        assert_eq!(input_scale.ne, vec![3]);
        assert_eq!(input_scale.nbytes, 12);

        let global_scale = plan
            .tensor("blk.0.attn_q.weight.global_scale")
            .expect("global_scale tensor");
        assert_eq!(global_scale.ggml_type_name, "f64");
        assert_eq!(global_scale.ne, vec![1]);
        assert_eq!(global_scale.nbytes, 8);

        // Non-multiple companion length (6 bytes for F32 scalar) must fail with ByteLengthMismatch.
        let bad_component = Component {
            name: "model".into(),
            class: ClassRef::new("cozy", "0", "ggml"),
            config: Config::new(),
            tensors: vec![Tensor {
                key: "blk.0.attn_q.weight".into(),
                dtype: Dtype::F32,
                shape: vec![1, 64],
                body: Body::Encoded {
                    encoding: Encoding {
                        scheme: "ggml.nvfp4".into(),
                        params: BTreeMap::from([("block_size".into(), nvfp4.block.into())]),
                    },
                    parts: vec![
                        Part {
                            role: "blocks".into(),
                            dtype: Dtype::U8,
                            shape: vec![1, 1, 36],
                            chunk: 0,
                            offset: 0,
                            length: 36,
                        },
                        Part {
                            role: "scale".into(),
                            dtype: Dtype::F32,
                            shape: vec![],
                            chunk: 0,
                            offset: 64,
                            length: 6,
                        },
                    ],
                },
            }],
            assets: BTreeMap::new(),
            config_file: None,
        };
        let err = GgufMetadataPlan::from_direct_component(&bad_component)
            .expect_err("must reject bad companion byte length");
        assert!(
            matches!(err, LoadError::ByteLengthMismatch { found: 6, .. }),
            "unexpected error: {err}"
        );
    }

    fn plain_f32_tensor(key: &str, shape: Vec<u64>) -> Tensor {
        let numel: u64 = shape.iter().product();
        Tensor {
            key: key.to_owned(),
            dtype: Dtype::F32,
            shape,
            body: Body::Data(Location {
                chunk: 0,
                offset: 0,
                length: numel * 4,
            }),
        }
    }

    #[test]
    fn direct_component_maps_hf_names_for_mistral3_qwen3vl_qwen35_and_gemma4() {
        // 1. mistral3 with Q/K row permutation resolved from KV.
        let mut kv = serde_json::Map::new();
        kv.insert("general.architecture".into(), serde_json::json!({"type": "STRING", "value": "mistral3"}));
        kv.insert("mistral3.attention.head_count".into(), serde_json::json!({"type": "UINT32", "value": 4}));
        kv.insert("mistral3.attention.head_count_kv".into(), serde_json::json!({"type": "UINT32", "value": 2}));
        let mut config = Config::new();
        config.insert("gguf".into(), Json::Object(kv));
        let comp = Component {
            name: "text_encoder".into(),
            class: ClassRef::new("cozy", "0", "ggml"),
            config,
            tensors: vec![
                plain_f32_tensor("language_model.model.embed_tokens.weight", vec![8, 4]),
                plain_f32_tensor("language_model.model.layers.0.self_attn.q_proj.weight", vec![8, 4]),
                plain_f32_tensor("language_model.model.layers.0.self_attn.k_proj.weight", vec![4, 4]),
                plain_f32_tensor("language_model.lm_head.weight", vec![8, 4]),
                plain_f32_tensor("vision_tower.patch_conv.weight", vec![4, 4]),
                plain_f32_tensor("multi_modal_projector.linear_1.weight", vec![4, 4]),
            ],
            assets: BTreeMap::new(),
            config_file: None,
        };
        let plan = GgufMetadataPlan::from_direct_component(&comp).expect("mistral3 plan");
        assert_eq!(plan.architecture(), Some("mistral3"));
        assert_eq!(plan.tensor("token_embd.weight").unwrap().ne, vec![4, 8]);
        assert_eq!(plan.tensor("blk.0.attn_q.weight").unwrap().permute_heads, Some(4));
        assert_eq!(plan.tensor("blk.0.attn_k.weight").unwrap().permute_heads, Some(2));
        assert!(plan.tensor("output.weight").is_some());
        assert!(plan.tensor("v.patch_embd.weight").is_some());
        assert!(plan.tensor("mm.1.weight").is_some());

        // 2. qwen35 hybrid Gated DeltaNet bare `A_log` + `dt_bias` + full-attn.
        let mut kv35 = serde_json::Map::new();
        kv35.insert("general.architecture".into(), serde_json::json!({"type": "STRING", "value": "qwen35"}));
        let mut cfg35 = Config::new();
        cfg35.insert("gguf".into(), Json::Object(kv35));
        let comp35 = Component {
            name: "model".into(),
            class: ClassRef::new("cozy", "0", "ggml"),
            config: cfg35,
            tensors: vec![
                plain_f32_tensor("model.language_model.layers.0.linear_attn.A_log", vec![4]),
                plain_f32_tensor("model.language_model.layers.0.linear_attn.dt_bias", vec![4]),
                plain_f32_tensor("model.language_model.layers.0.linear_attn.in_proj_qkv.weight", vec![12, 4]),
                plain_f32_tensor("model.language_model.layers.0.linear_attn.in_proj_z.weight", vec![4, 4]),
            ],
            assets: BTreeMap::new(),
            config_file: None,
        };
        let plan35 = GgufMetadataPlan::from_direct_component(&comp35).expect("qwen35 plan");
        assert!(plan35.tensor("blk.0.ssm_a").is_some());
        assert!(plan35.tensor("blk.0.ssm_dt.bias").is_some());
        assert!(plan35.tensor("blk.0.attn_qkv.weight").is_some());
        assert!(plan35.tensor("blk.0.attn_gate.weight").is_some());

        // 3. gemma4 `layer_scalar` maps to `blk.{bid}.layer_output_scale.weight`.
        let mut kvg4 = serde_json::Map::new();
        kvg4.insert("general.architecture".into(), serde_json::json!({"type": "STRING", "value": "gemma4"}));
        let mut cfgg4 = Config::new();
        cfgg4.insert("gguf".into(), Json::Object(kvg4));
        let compg4 = Component {
            name: "text_encoder".into(),
            class: ClassRef::new("cozy", "0", "ggml"),
            config: cfgg4,
            tensors: vec![
                plain_f32_tensor("model.language_model.embed_tokens.weight", vec![8, 4]),
                plain_f32_tensor("model.language_model.layers.47.layer_scalar", vec![1]),
                plain_f32_tensor("model.language_model.layers.47.pre_feedforward_layernorm.weight", vec![4]),
                plain_f32_tensor("model.language_model.layers.47.post_feedforward_layernorm.weight", vec![4]),
            ],
            assets: BTreeMap::new(),
            config_file: None,
        };
        let plang4 = GgufMetadataPlan::from_direct_component(&compg4).expect("gemma4 plan");
        assert!(plang4.tensor("token_embd.weight").is_some());
        assert!(plang4.tensor("blk.47.layer_output_scale.weight").is_some());
        assert!(plang4.tensor("blk.47.ffn_norm.weight").is_some());
        assert!(plang4.tensor("blk.47.post_ffw_norm.weight").is_some());
    }

    #[test]
    fn truncate_layers_drops_trailing_blocks_lm_head_and_trims_per_layer_kv() {
        let mut kv = serde_json::Map::new();
        kv.insert("general.architecture".into(), serde_json::json!({"type": "STRING", "value": "mistral3"}));
        kv.insert("mistral3.block_count".into(), serde_json::json!({"type": "UINT32", "value": 40}));
        kv.insert(
            "mistral3.attention.head_count".into(),
            serde_json::json!({"type": "array", "sub": "UINT32", "value": vec![32u32; 40]}),
        );
        let mut config = Config::new();
        config.insert("gguf".into(), Json::Object(kv));

        let mut tensors = vec![
            plain_f32_tensor("token_embd.weight", vec![8, 4]),
            plain_f32_tensor("output_norm.weight", vec![4]),
            plain_f32_tensor("output.weight", vec![8, 4]),
            plain_f32_tensor("v.blk.35.attn_q.weight", vec![4, 4]), // vision block must survive
        ];
        for i in 0..40usize {
            tensors.push(plain_f32_tensor(&format!("blk.{i}.attn_norm.weight"), vec![4]));
        }

        let comp = Component {
            name: "model".into(),
            class: ClassRef::new("cozy", "0", "ggml"),
            config,
            tensors,
            assets: BTreeMap::new(),
            config_file: None,
        };

        let mut plan = GgufMetadataPlan::from_direct_component(&comp).expect("plan");
        assert_eq!(plan.block_count(), Some(40));
        assert!(plan.truncate_layers(Some(0), false).is_err());

        // FLUX.2 Mistral3 early exit at layer 30 of 40 + skip lm_head.
        let summary = plan
            .apply_options(&LoadPlanOptions {
                max_layer: Some(30),
                skip_lm_head: true,
            })
            .expect("truncate");
        assert_eq!(summary.original_layers, Some(40));
        assert_eq!(summary.kept_layers, Some(30));
        assert_eq!(summary.dropped_tensors, 11); // blk.30..39 (10) + output.weight (1)
        assert!(summary.skipped_lm_head);
        assert_eq!(plan.block_count(), Some(30));
        assert!(plan.tensor("blk.29.attn_norm.weight").is_some());
        assert!(plan.tensor("blk.30.attn_norm.weight").is_none());
        assert!(plan.tensor("output.weight").is_none());
        assert!(plan.tensor("output_norm.weight").is_some(), "output_norm must stay");
        assert!(plan.tensor("v.blk.35.attn_q.weight").is_some(), "vision blocks must stay");

        // Per-layer KV array trimmed from 40 to 30.
        let (_, head_arr) = plan
            .kv
            .iter()
            .find(|(k, _)| k == "mistral3.attention.head_count")
            .unwrap();
        match head_arr {
            GgufValue::Array { values, .. } => assert_eq!(values.len(), 30),
            other => panic!("expected array, got {other:?}"),
        }

        // Non-per-layer `<arch>.rope.dimension_sections` must NEVER be trimmed even if its length
        // happens to equal `block_count` (e.g., 3-layer test fixture with 3 M-RoPE sections).
        let mut kv_mrope = serde_json::Map::new();
        kv_mrope.insert("general.architecture".into(), serde_json::json!({"type": "STRING", "value": "qwen3vl"}));
        kv_mrope.insert("qwen3vl.block_count".into(), serde_json::json!({"type": "UINT32", "value": 3}));
        kv_mrope.insert(
            "qwen3vl.rope.dimension_sections".into(),
            serde_json::json!({"type": "array", "sub": "INT32", "value": [24, 20, 20]}),
        );
        let mut cfg_mrope = Config::new();
        cfg_mrope.insert("gguf".into(), Json::Object(kv_mrope));
        let comp_mrope = Component {
            name: "model".into(),
            class: ClassRef::new("cozy", "0", "ggml"),
            config: cfg_mrope,
            tensors: vec![
                plain_f32_tensor("blk.0.attn_norm.weight", vec![4]),
                plain_f32_tensor("blk.1.attn_norm.weight", vec![4]),
                plain_f32_tensor("blk.2.attn_norm.weight", vec![4]),
            ],
            assets: BTreeMap::new(),
            config_file: None,
        };
        let mut plan_mrope = GgufMetadataPlan::from_direct_component(&comp_mrope).unwrap();
        plan_mrope.truncate_layers(Some(2), false).unwrap();
        assert_eq!(plan_mrope.block_count(), Some(2));
        let (_, rope_secs) = plan_mrope
            .kv
            .iter()
            .find(|(k, _)| k == "qwen3vl.rope.dimension_sections")
            .unwrap();
        match rope_secs {
            GgufValue::Array { values, .. } => assert_eq!(
                values,
                &vec![GgufValue::Int32(24), GgufValue::Int32(20), GgufValue::Int32(20)]
            ),
            other => panic!("expected rope.dimension_sections array preserved, got {other:?}"),
        }
    }

    #[test]
    fn direct_component_skips_5d_and_fp8_vision_only_tensors_for_text_llm_plan() {
        let mut kv = serde_json::Map::new();
        kv.insert(
            "general.architecture".into(),
            serde_json::json!({"type": "STRING", "value": "qwen3vl"}),
        );
        let mut config = Config::new();
        config.insert("gguf".into(), Json::Object(kv));

        let comp = Component {
            name: "text_encoder".into(),
            class: ClassRef::new("cozy", "0", "ggml"),
            config,
            tensors: vec![
                plain_f32_tensor("model.language_model.embed_tokens.weight", vec![8, 4]),
                // 5D Conv3D patch embedding (handled by `crate::mmproj`).
                Tensor {
                    key: "model.visual.patch_embed.proj.weight".into(),
                    dtype: Dtype::BF16,
                    shape: vec![4, 3, 2, 2, 2],
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: 0,
                        length: 4 * 3 * 2 * 2 * 2 * 2,
                    }),
                },
                // Plain FP8 ViT weight (handled by `crate::mmproj`).
                Tensor {
                    key: "model.visual.blocks.0.attn.qkv.weight".into(),
                    dtype: Dtype::F8_E4M3,
                    shape: vec![12, 4],
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: 0,
                        length: 48,
                    }),
                },
            ],
            assets: BTreeMap::new(),
            config_file: None,
        };

        let plan = GgufMetadataPlan::from_direct_component(&comp)
            .expect("5D and FP8 vision-only tensors must not break text-LLM load plan");
        assert!(plan.tensor("token_embd.weight").is_some());
        assert_eq!(plan.tensors.len(), 1);
    }
}
