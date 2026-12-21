//! TensorFS `cozytensors` → in-memory `libllama` (`llama_model_init_from_user`) bridge.
//!
//! Translates a `tensorfs::store::Checkpoint` directly into an in-memory GGUF metadata plan
//! (typed KV entries + tensor descriptors + TensorFS chunk `Location`s) without writing any
//! GGUF file to disk.
//!
//! Supports three component layouts:
//! 1. Native `tfs import` GGUF checkpoints (`ggml.<type>` encoded tensors + plain tensors +
//!    optional `<file>.gguf.json` asset with canonical KV and tensor-to-part mapping, including
//!    llama.cpp's Q/K row permutation).
//! 2. Raw `ggml` lane checkpoints (`component.config["gguf"]` KV map + `ggml.<type>` or plain
//!    tensors directly in construction order).
//! 3. HuggingFace-imported TensorFS checkpoints without pre-baked `config["gguf"]` metadata
//!    (synthesized in-memory via [`crate::hf_gguf`], excluding vision-only tensors and
//!    synthesizing `output_norm.weight` for pre-norm checkpoints).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value as Json;
use tensorfs_tools::format::decode::ggml::Type as GgmlType;
use tensorfs_tools::format::decode::{self, PartMetadata};
use tensorfs::format::{Body, Component, Dtype, Location, Part, Tensor};
use tensorfs_tools::gguf_names;
use tensorfs::store::Checkpoint;

use crate::ffi::{gguf_type, GgufTypeId};

pub use tensorfs_tools::gguf_names::UpstreamToGguf;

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
    store.checkpoint_by_digest(hex).map_err(|e| match e {
        tensorfs::store::Error::Absent(sha) => format!(
            "checkpoint `{header_id}` is not downloaded locally \
             (TensorFS object {sha} is absent — check that this model was fetched)"
        ),
        other => format!("open checkpoint `{header_id}`: {other}"),
    })
}

/// Open a TensorFS checkpoint from a read-only `store` by its header or commit tree digest
/// (`sha256:<hex>` or `<hex>`), bypassing Strassen's closed `ExecLayout` allowlist so `cozy-llm`
/// can load all `ggml.*` types (`Q4_0`, `Q3_K_M`, `IQ4_XS`, etc.) and decodable schemes (`mxfp4`,
/// `mxfp8`, `gptq.*`, `awq.*`, `bnb.*`).
pub fn open_checkpoint_by_id_read_only(
    store: &tensorfs::store::ReadOnlyStore,
    header_id: &str,
) -> std::result::Result<Checkpoint, String> {
    let hex = header_id.strip_prefix("sha256:").unwrap_or(header_id);
    if !tensorfs::format::is_digest(hex) {
        return Err(format!(
            "checkpoint id `{header_id}` is not a 64-hex sha256 digest"
        ));
    }
    store.checkpoint_by_digest_unvalidated(hex).map_err(|e| match e {
        tensorfs::store::Error::Absent(sha) => format!(
            "checkpoint `{header_id}` is not downloaded locally \
             (TensorFS object {sha} is absent — check that this model was fetched)"
        ),
        other => format!("open checkpoint `{header_id}`: {other}"),
    })
}

/// Build a spec-valid `ggml.q4_0` + OCP `mxfp4` test checkpoint (`(header_ref, header_bytes, tree_ref)`).
#[cfg(test)]
pub(crate) fn test_q4_0_mxfp4_fixture(
    writer: &tensorfs::store::StoreWriter,
) -> (tensorfs::format::ObjectRef, Vec<u8>, tensorfs::format::ObjectRef) {
    use tensorfs::format::{ClassRef, Config, Encoding, Header, Tree, Value as FmtValue};

    let handle = writer.handle();
    let mut chunk = vec![0u8; 12288];
    (chunk[8192], chunk[8193]) = (127, 127); // F8_E8M0 exponent 127 = 2^0 = 1.0
    let chunk_ref = handle.put_bytes(&chunk).expect("put chunk");
    let header = Header::new(
        vec![chunk_ref],
        None,
        vec![Component {
            name: "model".into(),
            class: ClassRef::new("transformers", "4", "LlamaForCausalLM"),
            config: Config::new(),
            tensors: vec![
                Tensor {
                    key: "blk.0.attn_q.weight".into(),
                    dtype: Dtype::F32,
                    shape: vec![2, 32],
                    body: Body::Encoded {
                        encoding: Encoding {
                            scheme: "ggml.q4_0".into(),
                            params: BTreeMap::from([("block_size".into(), FmtValue::Int(32))]),
                        },
                        parts: vec![Part {
                            role: "blocks".into(), dtype: Dtype::U8, shape: vec![2, 1, 18],
                            chunk: 0, offset: 0, length: 36,
                        }],
                    },
                },
                Tensor {
                    key: "blk.0.attn_k.weight".into(),
                    dtype: Dtype::F32,
                    shape: vec![2, 32],
                    body: Body::Encoded {
                        encoding: Encoding {
                            scheme: "mxfp4".into(),
                            params: BTreeMap::from([
                                ("block_size".into(), FmtValue::Int(32)),
                                ("transposed".into(), FmtValue::Bool(false)),
                            ]),
                        },
                        parts: vec![
                            Part {
                                role: "weight".into(), dtype: Dtype::F4, shape: vec![2, 32],
                                chunk: 0, offset: 4096, length: 32,
                            },
                            Part {
                                role: "scale".into(), dtype: Dtype::F8_E8M0, shape: vec![2, 1],
                                chunk: 0, offset: 8192, length: 2,
                            },
                        ],
                    },
                },
            ],
            assets: BTreeMap::new(),
            config_file: None,
        }],
        BTreeMap::new(),
    )
    .expect("header");
    let header_bytes = header.to_cbor().expect("cbor");
    let header_ref = handle.put_bytes(&header_bytes).expect("put header");
    let tree = Tree::of("q4_0", header_ref.clone(), &BTreeMap::new()).expect("tree");
    let tree_ref = handle.put_bytes(&tree.to_json().expect("tree json")).expect("put tree");
    (header_ref, header_bytes, tree_ref)
}

/// Errors raised while building or reading a `cozytensors` → `libllama` load plan.
#[derive(Debug, thiserror::Error)]
pub enum LoadError {
    #[error("tensorfs error: {0}")]
    TensorFs(#[from] tensorfs::store::Error),
    #[error("{0}")]
    MissingObject(String),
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
    #[error("prefetch worker panicked reading tensor `{tensor}`: {message}")]
    PrefetchWorkerPanicked { tensor: String, message: String },
}

pub type Result<T> = std::result::Result<T, LoadError>;

pub(crate) fn wrap_checkpoint_tensor_err(
    ck: &Checkpoint,
    component: Option<&str>,
    tensor_name: &str,
    err: tensorfs::store::Error,
) -> LoadError {
    let ck_id = &ck.id().sha256;
    let ck_short = &ck_id[..ck_id.len().min(12)];
    let where_str = match component {
        Some(comp) => format!("component {comp:?}, tensor {tensor_name:?}"),
        None => format!("tensor {tensor_name:?}"),
    };
    match err {
        tensorfs::store::Error::Absent(sha) => LoadError::MissingObject(format!(
            "missing weight chunk for {where_str} in checkpoint {ck_short} \
             (TensorFS object {sha} is not downloaded locally — check that this model slot/component was fetched)"
        )),
        other => LoadError::Metadata(format!(
            "failed to read weight data for {where_str} in checkpoint {ck_short}: {other}"
        )),
    }
}

pub(crate) fn wrap_checkpoint_asset_err(
    ck: &Checkpoint,
    component: &str,
    asset_name: &str,
    err: tensorfs::store::Error,
) -> LoadError {
    let ck_id = &ck.id().sha256;
    let ck_short = &ck_id[..ck_id.len().min(12)];
    match err {
        tensorfs::store::Error::Absent(sha) => LoadError::MissingObject(format!(
            "missing companion asset {asset_name:?} in component {component:?} of checkpoint {ck_short} \
             (TensorFS object {sha} is not downloaded locally — check that this model slot/component was fetched)"
        )),
        other => LoadError::Metadata(format!(
            "failed to read companion asset {asset_name:?} in component {component:?} of checkpoint {ck_short}: {other}"
        )),
    }
}

/// Read multiple contiguous `Location`s into `dst` via one batched `Checkpoint::read_targets_host`
/// call using disjoint `split_at_mut` slices.
fn read_locations_into(
    ck: &Checkpoint,
    sources: &[Location],
    dst: &mut [u8],
    llama_name: &str,
) -> Result<()> {
    let expected = dst.len() as u64;
    let mut rest: &mut [u8] = dst;
    let mut targets: Vec<(&Location, &mut [u8])> = Vec::with_capacity(sources.len());
    let mut total = 0u64;
    for loc in sources {
        let len = usize::try_from(loc.length).map_err(|_| {
            LoadError::Metadata(format!(
                "source chunk length {} overflows usize for `{llama_name}`",
                loc.length
            ))
        })?;
        total = total.checked_add(loc.length).ok_or_else(|| {
            LoadError::Metadata(format!("source byte length overflow for `{llama_name}`"))
        })?;
        if len > rest.len() {
            return Err(LoadError::ByteLengthMismatch {
                tensor: llama_name.to_owned(),
                expected,
                found: total,
            });
        }
        let (slot, tail) = rest.split_at_mut(len);
        targets.push((loc, slot));
        rest = tail;
    }
    if !rest.is_empty() {
        return Err(LoadError::ByteLengthMismatch {
            tensor: llama_name.to_owned(),
            expected,
            found: total,
        });
    }
    ck.read_targets_host(&mut targets)
        .map_err(|e| wrap_checkpoint_tensor_err(ck, None, llama_name, e))?;
    Ok(())
}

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
        Dtype::F8_E4M3 => "f8_e4m3",
        _ => return None,
    };
    GgmlType::by_name(name)
}

/// Map a `cozytensors` scheme name (`ggml.<type>`) to its `ggml` type.
pub fn ggml_type_for_scheme(scheme: &str) -> Option<GgmlType> {
    let suffix = scheme.strip_prefix("ggml.")?;
    GgmlType::by_name(suffix)
}

/// Returns `true` when `scheme` is a non-`ggml.*` TensorFS encoding that
/// [`Checkpoint::read`] can decode to logical floating-point bytes (`fp8.*`, `int8.*`,
/// `nvfp4`, `mxfp4`, `mxfp8`, `gptq.*`, `awq.*`, `bnb.*`, etc.).
pub fn is_decodable_tensorfs_scheme(scheme: &str) -> bool {
    !scheme.starts_with("ggml.") && decode::SCHEMES.iter().any(|s| s.name == scheme)
}

fn logical_dtype_byte_width(dtype: &Dtype) -> Option<usize> {
    match dtype {
        Dtype::F32 => Some(4),
        Dtype::F16 | Dtype::BF16 => Some(2),
        _ => None,
    }
}

/// How a resolved `cozytensors` tensor's bytes are materialized for `libllama`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ResolvedSource {
    /// Direct byte copy from a single TensorFS chunk [`Location`].
    Direct(Location),
    /// Decode a non-`ggml.*` `Body::Encoded` tensor via [`Checkpoint::read`] into
    /// `logical_dtype` and pack contiguous 32-element blocks into `GGML_TYPE_Q8_0`.
    TranscodeEncodedToQ8_0 { logical_dtype: Dtype },
    /// Decode a non-`ggml.*` `Body::Encoded` tensor via [`Checkpoint::read`] directly into
    /// its plain logical `ggml` dtype (`F32` / `F16` / `BF16`).
    DecodeEncodedLogical { logical_dtype: Dtype },
}

/// Resolved ggml representation of one `cozytensors` tensor.
#[derive(Clone, Debug)]
pub struct ResolvedTensor<'a> {
    pub ggml_type: GgmlType,
    pub source: ResolvedSource,
    pub companions: Vec<&'a Part>,
}

/// Resolve the `ggml` type and byte-reading strategy of a `cozytensors` [`Tensor`].
///
/// Supports:
/// - Plain `Body::Data` tensors mapped directly to unblocked `ggml` types.
/// - Native `ggml.*` `Body::Encoded` tensors (including optional companion parts such as
///   `ggml.nvfp4` `.scale` / `.input_scale`).
/// - Non-`ggml.*` decodable TensorFS encodings (`fp8.rowwise`, `fp8.tensorwise`,
///   `fp8.blockwise`, `int8.rowwise`, `int8.tensorwise`, `nvfp4`, etc.), transcoded
///   on-the-fly into `GGML_TYPE_Q8_0` for rank >= 2 weight matrices whose innermost dimension
///   `ne[0]` is a positive multiple of 32, or decoded directly to their logical `BF16`/`F16`/`F32`
///   representation otherwise.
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
                source: ResolvedSource::Direct(*loc),
                companions: Vec::new(),
            })
        }
        Body::Encoded { encoding, parts } => {
            if let Some(ty) = ggml_type_for_scheme(&encoding.scheme) {
                let blocks = parts
                    .iter()
                    .find(|p| p.role == "blocks")
                    .ok_or_else(|| LoadError::UnsupportedEncoding {
                        tensor: tensor.key.clone(),
                        detail: format!(
                            "scheme `{}` is missing required `blocks` part",
                            encoding.scheme
                        ),
                    })?;
                let companions = parts.iter().filter(|p| p.role != "blocks").collect();
                return Ok(ResolvedTensor {
                    ggml_type: ty,
                    source: ResolvedSource::Direct(blocks.at()),
                    companions,
                });
            }

            if !is_decodable_tensorfs_scheme(&encoding.scheme) {
                return Err(LoadError::UnsupportedEncoding {
                    tensor: tensor.key.clone(),
                    detail: format!(
                        "scheme `{}` is neither a ggml.* block format nor a decodable TensorFS encoding",
                        encoding.scheme
                    ),
                });
            }

            let part_meta: Vec<PartMetadata<'_>> = parts
                .iter()
                .map(|p| {
                    let len = usize::try_from(p.length).map_err(|_| {
                        LoadError::UnsupportedEncoding {
                            tensor: tensor.key.clone(),
                            detail: format!(
                                "scheme `{}` part `{}` byte length {} overflows usize",
                                encoding.scheme, p.role, p.length
                            ),
                        }
                    })?;
                    Ok(PartMetadata {
                        role: p.role.as_str(),
                        dtype: &p.dtype,
                        shape: &p.shape,
                        len,
                    })
                })
                .collect::<Result<_>>()?;
            decode::check_metadata(&tensor.dtype, &tensor.shape, encoding, &part_meta).map_err(
                |err| LoadError::UnsupportedEncoding {
                    tensor: tensor.key.clone(),
                    detail: format!(
                        "scheme `{}` failed metadata validation: {err}",
                        encoding.scheme
                    ),
                },
            )?;

            let innermost = tensor.shape.last().copied().unwrap_or(0);
            if tensor.shape.len() >= 2 && innermost > 0 && innermost.is_multiple_of(32) {
                let q8_0 = GgmlType::by_name("q8_0").expect("q8_0 is a built-in ggml type");
                Ok(ResolvedTensor {
                    ggml_type: q8_0,
                    source: ResolvedSource::TranscodeEncodedToQ8_0 {
                        logical_dtype: tensor.dtype.clone(),
                    },
                    companions: Vec::new(),
                })
            } else {
                let ty = ggml_type_for_plain_dtype(&tensor.dtype).ok_or_else(|| {
                    LoadError::UnsupportedEncoding {
                        tensor: tensor.key.clone(),
                        detail: format!(
                            "logical dtype {} for scheme `{}` has no direct ggml_type",
                            tensor.dtype, encoding.scheme
                        ),
                    }
                })?;
                Ok(ResolvedTensor {
                    ggml_type: ty,
                    source: ResolvedSource::DecodeEncodedLogical {
                        logical_dtype: tensor.dtype.clone(),
                    },
                    companions: Vec::new(),
                })
            }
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

fn hash_gguf_value(h: &mut tensorfs::sha256::Sha256, val: &GgufValue) {
    match val {
        GgufValue::Uint8(v) => h.update(&[0u8, *v]),
        GgufValue::Int8(v) => h.update(&[1u8, *v as u8]),
        GgufValue::Uint16(v) => {
            h.update(&[2u8]);
            h.update(&v.to_le_bytes());
        }
        GgufValue::Int16(v) => {
            h.update(&[3u8]);
            h.update(&v.to_le_bytes());
        }
        GgufValue::Uint32(v) => {
            h.update(&[4u8]);
            h.update(&v.to_le_bytes());
        }
        GgufValue::Int32(v) => {
            h.update(&[5u8]);
            h.update(&v.to_le_bytes());
        }
        GgufValue::Float32(v) => {
            h.update(&[6u8]);
            h.update(&v.to_bits().to_le_bytes());
        }
        GgufValue::Bool(v) => h.update(&[7u8, u8::from(*v)]),
        GgufValue::String(s) => {
            h.update(&[8u8]);
            h.update(&(s.len() as u64).to_le_bytes());
            h.update(s.as_bytes());
        }
        GgufValue::Uint64(v) => {
            h.update(&[9u8]);
            h.update(&v.to_le_bytes());
        }
        GgufValue::Int64(v) => {
            h.update(&[10u8]);
            h.update(&v.to_le_bytes());
        }
        GgufValue::Float64(v) => {
            h.update(&[11u8]);
            h.update(&v.to_bits().to_le_bytes());
        }
        GgufValue::Array { elem_type, values } => {
            h.update(&[12u8]);
            h.update(&elem_type.wire_tag().to_le_bytes());
            h.update(&(values.len() as u64).to_le_bytes());
            for elem in values {
                hash_gguf_value(h, elem);
            }
        }
    }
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

/// Returns `true` when `key` belongs strictly to a multimodal vision/audio encoder or projector
/// (handled by [`crate::mmproj`] / `libmtmd`, never required by `llama_model`'s text graph).
pub(crate) fn is_vision_only_tensor_key(key: &str) -> bool {
    key.starts_with("model.visual.")
        || key.starts_with("visual.")
        || key.starts_with("model.vision_tower.")
        || key.starts_with("vision_tower.")
        || key.starts_with("model.vision_model.")
        || key.starts_with("vision_model.")
        || key.starts_with("model.audio_tower.")
        || key.starts_with("audio_tower.")
        || key.starts_with("model.audio_model.")
        || key.starts_with("audio_model.")
        || key.starts_with("model.multi_modal_projector.")
        || key.starts_with("multi_modal_projector.")
        || key.starts_with("model.embed_vision.")
        || key.starts_with("embed_vision.")
        || key.starts_with("model.embed_audio.")
        || key.starts_with("embed_audio.")
        || key.starts_with("v.")
        || key.starts_with("mm.")
}

// --------------------------------------------------------------------------- Tensor descriptor & plan

/// How [`GgufMetadataPlan::read_tensor_bytes`] populates a [`MappedTensor`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TensorReadMode {
    /// Copy raw bytes directly from [`MappedTensor::sources`] (plain `Body::Data` or native
    /// `ggml.*` `Body::Encoded` blocks).
    Direct,
    /// Decode a non-`ggml.*` TensorFS `Body::Encoded` tensor via [`Checkpoint::read`] into
    /// `logical_dtype` and pack contiguous 32-element blocks on-the-fly into `GGML_TYPE_Q8_0`.
    TranscodeEncodedToQ8_0 {
        component: String,
        cozy_key: String,
        logical_dtype: Dtype,
    },
    /// Decode a non-`ggml.*` TensorFS `Body::Encoded` tensor via [`Checkpoint::read`] directly
    /// into its logical plain `ggml` dtype (`BF16` / `F16` / `F32`).
    DecodeEncodedLogical {
        component: String,
        cozy_key: String,
        logical_dtype: Dtype,
    },
    /// Read a 1D `BF16` or `F16` `Body::Data` tensor from [`MappedTensor::sources`] and promote
    /// elements on-the-fly to `GGML_TYPE_F32` (required by `llama.cpp` CUDA/CPU kernels for 1D
    /// RMSNorm weights and biases).
    PromoteDirectToF32 { source_dtype: Dtype },
    /// Decode a 1D `BF16` or `F16` `Body::Encoded` tensor via [`Checkpoint::read`] and promote
    /// elements on-the-fly to `GGML_TYPE_F32`.
    PromoteEncodedToF32 {
        component: String,
        cozy_key: String,
        logical_dtype: Dtype,
    },
    /// Decode and concatenate multiple per-expert non-`ggml.*` TensorFS `Body::Encoded` tensors
    /// (`cozy_keys[0..E]`, each 2D `[rows, cols]`) into a single stacked 3D `GGML_TYPE_Q8_0`
    /// tensor (`ne = [cols, rows, E]`).
    TranscodeStackedEncodedToQ8_0 {
        component: String,
        cozy_keys: Vec<String>,
        logical_dtype: Dtype,
    },
    /// Decode and concatenate multiple per-expert non-`ggml.*` TensorFS `Body::Encoded` tensors
    /// (`cozy_keys[0..E]`, each 2D `[rows, cols]`) into a single stacked 3D logical-dtype tensor
    /// (`ne = [cols, rows, E]`, used when `cols` is not a multiple of 32).
    DecodeStackedEncodedLogical {
        component: String,
        cozy_keys: Vec<String>,
        logical_dtype: Dtype,
    },
    /// Synthesize a 1D `F32` tensor filled with `1.0_f32` (used when an early-exit pre-norm
    /// HuggingFace checkpoint such as `cozy_h3.output == "pre_norm"` omits `output_norm.weight`).
    SyntheticOnesF32,
    /// Synthesize a 1D `F32` tensor from exact IEEE-754 little-endian bit patterns (used e.g. for
    /// Gemma 4 full-attention proportional `rope_freqs.weight` required by `llama.cpp` `b12466`).
    SyntheticF32Bits(Vec<u32>),
}

/// Post-read elementwise transform applied to `GGML_TYPE_F32` tensors during HF-to-GGUF
/// synthesis (e.g. Qwen3.5 `ssm_a = -exp(A_log)` and zero-centered RMSNorm `w + 1.0`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum F32ElementTransform {
    #[default]
    None,
    /// Transform each F32 element via `-x.exp()` (`qwen35` `blk.{i}.ssm_a` from HF `A_log`).
    NegExp,
    /// Transform each F32 element via `x + 1.0` (`qwen35` zero-centered `Qwen3_5RMSNorm`).
    AddOne,
}

/// Qwen3.5 Gated DeltaNet V-head reordering (`_LinearAttentionVReorderBase` in `llama.cpp`).
///
/// HuggingFace groups linear-attention V heads per K head (`[num_k_heads, num_v_per_k, head_dim]`,
/// matching PyTorch `repeat_interleave`), whereas `llama.cpp` tiles K/Q with `ggml_repeat`
/// (`[num_v_per_k, num_k_heads, head_dim]`). Reorders the V axis via `transpose(1, 0, 2)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Qwen35VReorder {
    /// Reorder rows `row_offset .. row_offset + num_k_heads * num_v_per_k * head_dim`
    /// along the outermost axis (`ne[1]` for 2D tensors, or `ne[0]` for 1D tensors).
    Rows {
        row_offset: u64,
        num_k_heads: u64,
        num_v_per_k: u64,
        head_dim: u64,
    },
    /// Reorder the innermost axis (`ne[0]`, columns) of a 2D tensor (`blk.{i}.ssm_out.weight`).
    Cols {
        num_k_heads: u64,
        num_v_per_k: u64,
        head_dim: u64,
    },
}

/// One tensor mapped from a `cozytensors` checkpoint into `libllama`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MappedTensor {
    /// Target llama.cpp tensor name (e.g. `blk.0.attn_q.weight`).
    pub llama_name: String,
    /// Original TensorFS / HuggingFace tensor key (e.g. `model.language_model.layers.0.self_attn.q_proj.weight`)
    /// when mapped from a TensorFS component, used to match PEFT LoRA overlays.
    pub source_key: Option<String>,
    /// `ggml` type ID (`enum ggml_type`).
    pub ggml_type_id: u32,
    /// Canonical lowercase `ggml` type name (e.g. `q8_0`, `q4_k`, `f16`).
    pub ggml_type_name: String,
    /// Column-major ggml dimensions `ne[0..n_dims]`.
    pub ne: Vec<u64>,
    /// Expected byte length (`ggml_nbytes`).
    pub nbytes: u64,
    /// Ordered TensorFS storage locations concatenated to form this tensor's raw bytes
    /// (empty when [`MappedTensor::read_mode`] decodes via [`Checkpoint::read`]).
    pub sources: Vec<Location>,
    /// Optional llama.cpp Q/K head count for row re-permutation when imported from a
    /// Transformers-keyed GGUF record.
    pub permute_heads: Option<u64>,
    /// Strategy used by [`GgufMetadataPlan::read_tensor_bytes`] to populate this tensor.
    pub read_mode: TensorReadMode,
    /// Optional post-read elementwise F32 transform (e.g. Qwen3.5 `ssm_a` / zero-centered norms).
    pub f32_transform: F32ElementTransform,
    /// Optional Qwen3.5 linear-attention V-head reorder (`[num_k_heads, num_v_per_k, head_dim] -> transpose(1, 0, 2)`).
    pub qwen35_v_reorder: Option<Qwen35VReorder>,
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
/// (and optional Q/K row-permutation KV suffix) for `arch` using `tensorfs_tools::gguf_names`.
pub fn map_hf_tensor_to_gguf(arch: &str, hf_key: &str) -> Option<UpstreamToGguf> {
    if let Some(mapped) = gguf_names::map_upstream_to_gguf(arch, hf_key) {
        return Some(mapped);
    }
    if arch == "mistral3" && !hf_key.starts_with("language_model.") {
        let prefixed = format!("language_model.{hf_key}");
        if let Some(mapped) = gguf_names::map_upstream_to_gguf(arch, &prefixed) {
            return Some(mapped);
        }
    }
    if matches!(arch, "qwen3vl" | "qwen35" | "qwen35moe" | "gemma4")
        && let Some(rest) = hf_key.strip_prefix("model.")
        && !rest.starts_with("language_model.")
    {
        let prefixed = format!("model.language_model.{rest}");
        if let Some(mapped) = gguf_names::map_upstream_to_gguf(arch, &prefixed) {
            return Some(mapped);
        }
    }
    if arch == "qwen2" {
        if let Some(rest) = hf_key
            .strip_prefix("model.language_model.")
            .or_else(|| hf_key.strip_prefix("language_model.model."))
            .or_else(|| hf_key.strip_prefix("language_model."))
        {
            let prefixed = format!("model.{rest}");
            if let Some(mapped) = gguf_names::map_upstream_to_gguf(arch, &prefixed) {
                return Some(mapped);
            }
        }
    }
    None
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

fn is_qwen35_ssm_conv1d_weight(llama_name: &str) -> bool {
    parse_gguf_block_index(llama_name).is_some() && llama_name.ends_with(".ssm_conv1d.weight")
}

fn is_qwen35_ssm_a_tensor(llama_name: &str) -> bool {
    parse_gguf_block_index(llama_name).is_some() && llama_name.ends_with(".ssm_a")
}

/// True for Qwen3.5 zero-centered `Qwen3_5RMSNorm` weights (`1.0 + weight` in HF, plain `weight`
/// in llama.cpp). Explicitly excludes `blk.{i}.ssm_norm.weight` (`Qwen3_5RMSNormGated`).
fn is_qwen35_zero_centered_norm(llama_name: &str) -> bool {
    if llama_name == "output_norm.weight" {
        return true;
    }
    if parse_gguf_block_index(llama_name).is_none() {
        return false;
    }
    llama_name.ends_with(".attn_norm.weight")
        || llama_name.ends_with(".post_attention_norm.weight")
        || llama_name.ends_with(".attn_q_norm.weight")
        || llama_name.ends_with(".attn_k_norm.weight")
}

/// Returns `true` for Multi-Token Prediction (`mtp.*` / `model.mtp.*`) draft-head tensors, which
/// must be skipped when loading a text/VLM checkpoint without `nextn_predict_layers`.
fn is_mtp_draft_tensor_key(key: &str) -> bool {
    key.starts_with("mtp.") || key.starts_with("model.mtp.")
}

fn is_moe_gate_inp_shexp_weight(llama_name: &str) -> bool {
    parse_gguf_block_index(llama_name).is_some()
        && llama_name.ends_with(".ffn_gate_inp_shexp.weight")
}

fn is_moe_gate_weight_requiring_f32(llama_name: &str) -> bool {
    parse_gguf_block_index(llama_name).is_some()
        && (llama_name.ends_with(".ffn_gate_inp.weight")
            || llama_name.ends_with(".ffn_gate_inp_shexp.weight"))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ShapeRewrite {
    Identity,
    /// `[d_inner, 1, d_conv] -> [d_inner, d_conv]` (Qwen3.5 depthwise `linear_attn.conv1d.weight`).
    SqueezeAxis1Of3,
    /// `[1, n_embd] -> [n_embd]` (MoE `mlp.shared_expert_gate.weight`).
    SqueezeAxis0Of2,
}

impl ShapeRewrite {
    fn apply(self, shape: &[u64]) -> Vec<u64> {
        match self {
            Self::Identity => shape.to_vec(),
            Self::SqueezeAxis1Of3 if shape.len() == 3 && shape[1] == 1 => {
                vec![shape[0], shape[2]]
            }
            Self::SqueezeAxis0Of2 if shape.len() == 2 && shape[0] == 1 => vec![shape[1]],
            _ => shape.to_vec(),
        }
    }
}

/// Declarative per-tensor HF → `llama.cpp` shape/dtype/element rewrite rule.
struct TensorTransformRule {
    /// Empty slice matches any HuggingFace architecture.
    arches: &'static [&'static str],
    key_matcher: fn(&str) -> bool,
    shape_rewrite: ShapeRewrite,
    force_f32: bool,
    /// When true, also overrides encoded Q8_0/logical plans (e.g. MoE router/shared-expert gates).
    force_encoded_f32: bool,
    element_transform: F32ElementTransform,
}

const TENSOR_TRANSFORM_RULES: &[TensorTransformRule] = &[
    TensorTransformRule {
        arches: &["qwen35", "qwen35moe"],
        key_matcher: is_qwen35_ssm_conv1d_weight,
        shape_rewrite: ShapeRewrite::SqueezeAxis1Of3,
        force_f32: true,
        force_encoded_f32: false,
        element_transform: F32ElementTransform::None,
    },
    TensorTransformRule {
        arches: &["qwen35", "qwen35moe"],
        key_matcher: is_qwen35_ssm_a_tensor,
        shape_rewrite: ShapeRewrite::Identity,
        force_f32: true,
        force_encoded_f32: false,
        element_transform: F32ElementTransform::NegExp,
    },
    TensorTransformRule {
        arches: &["qwen35", "qwen35moe"],
        key_matcher: is_qwen35_zero_centered_norm,
        shape_rewrite: ShapeRewrite::Identity,
        force_f32: true,
        force_encoded_f32: false,
        element_transform: F32ElementTransform::AddOne,
    },
    TensorTransformRule {
        arches: &[],
        key_matcher: is_moe_gate_inp_shexp_weight,
        shape_rewrite: ShapeRewrite::SqueezeAxis0Of2,
        force_f32: true,
        force_encoded_f32: true,
        element_transform: F32ElementTransform::None,
    },
    TensorTransformRule {
        arches: &[],
        key_matcher: is_moe_gate_weight_requiring_f32,
        shape_rewrite: ShapeRewrite::Identity,
        force_f32: true,
        force_encoded_f32: true,
        element_transform: F32ElementTransform::None,
    },
];

fn match_tensor_transform_rule(
    arch_name: Option<&str>,
    llama_name: &str,
) -> Option<&'static TensorTransformRule> {
    TENSOR_TRANSFORM_RULES.iter().find(|rule| {
        (rule.arches.is_empty() || arch_name.is_some_and(|arch| rule.arches.contains(&arch)))
            && (rule.key_matcher)(llama_name)
    })
}

struct TensorReadPlan {
    ty: GgmlType,
    nbytes: u64,
    sources: Vec<Location>,
    read_mode: TensorReadMode,
    clear_companions: bool,
}

fn promote_to_f32(
    tensor_key: &str,
    effective_shape: &[u64],
    numel: u64,
) -> Result<(GgmlType, u64)> {
    let f32_ty = GgmlType::by_name("f32").expect("f32 is a built-in ggml type");
    let nbytes = f32_ty.bytes(numel).ok_or_else(|| LoadError::InvalidShape {
        tensor: tensor_key.to_owned(),
        shape: effective_shape.to_vec(),
        ggml_type: f32_ty.name.to_owned(),
        detail: "promoted f32 byte length overflows u64".into(),
    })?;
    Ok((f32_ty, nbytes))
}

fn promote_encoded_to_f32(
    component: &str,
    tensor_key: &str,
    llama_name: &str,
    effective_shape: &[u64],
    numel: u64,
    logical_dtype: Dtype,
    clear_companions: bool,
) -> Result<TensorReadPlan> {
    let (ty, nbytes) = promote_to_f32(tensor_key, effective_shape, numel)?;
    let read_mode = match logical_dtype {
        Dtype::BF16 | Dtype::F16 => TensorReadMode::PromoteEncodedToF32 {
            component: component.to_owned(),
            cozy_key: tensor_key.to_owned(),
            logical_dtype,
        },
        Dtype::F32 => TensorReadMode::DecodeEncodedLogical {
            component: component.to_owned(),
            cozy_key: tensor_key.to_owned(),
            logical_dtype,
        },
        other => {
            return Err(LoadError::UnsupportedEncoding {
                tensor: tensor_key.to_owned(),
                detail: format!(
                    "cannot force encoded logical dtype {other} to f32 for `{llama_name}`"
                ),
            });
        }
    };
    Ok(TensorReadPlan {
        ty,
        nbytes,
        sources: Vec::new(),
        read_mode,
        clear_companions,
    })
}

/// Single promotion resolver collapsing all `ResolvedSource` × dtype promotion cases.
#[allow(clippy::too_many_arguments)]
fn resolve_tensor_read_plan(
    resolved: ResolvedSource,
    tensor: &Tensor,
    component: &str,
    llama_name: &str,
    effective_shape: &[u64],
    numel: u64,
    src_ty: GgmlType,
    src_nbytes: u64,
    force_f32: bool,
    force_encoded_f32: bool,
) -> Result<TensorReadPlan> {
    let should_promote = force_f32 && matches!(tensor.dtype, Dtype::BF16 | Dtype::F16);
    match resolved {
        ResolvedSource::Direct(loc) => {
            if loc.length != src_nbytes {
                return Err(LoadError::ByteLengthMismatch {
                    tensor: tensor.key.clone(),
                    expected: src_nbytes,
                    found: loc.length,
                });
            }
            if should_promote && matches!(tensor.body, Body::Data(_)) {
                let (ty, nbytes) = promote_to_f32(&tensor.key, effective_shape, numel)?;
                Ok(TensorReadPlan {
                    ty,
                    nbytes,
                    sources: vec![loc],
                    read_mode: TensorReadMode::PromoteDirectToF32 {
                        source_dtype: tensor.dtype.clone(),
                    },
                    clear_companions: false,
                })
            } else if force_f32 && !matches!(tensor.body, Body::Data(_)) {
                promote_encoded_to_f32(
                    component,
                    &tensor.key,
                    llama_name,
                    effective_shape,
                    numel,
                    tensor.dtype.clone(),
                    true,
                )
            } else {
                Ok(TensorReadPlan {
                    ty: src_ty,
                    nbytes: src_nbytes,
                    sources: vec![loc],
                    read_mode: TensorReadMode::Direct,
                    clear_companions: false,
                })
            }
        }
        ResolvedSource::TranscodeEncodedToQ8_0 { logical_dtype } => {
            if force_encoded_f32 || should_promote {
                promote_encoded_to_f32(
                    component,
                    &tensor.key,
                    llama_name,
                    effective_shape,
                    numel,
                    logical_dtype,
                    false,
                )
            } else {
                Ok(TensorReadPlan {
                    ty: src_ty,
                    nbytes: src_nbytes,
                    sources: Vec::new(),
                    read_mode: TensorReadMode::TranscodeEncodedToQ8_0 {
                        component: component.to_owned(),
                        cozy_key: tensor.key.clone(),
                        logical_dtype,
                    },
                    clear_companions: false,
                })
            }
        }
        ResolvedSource::DecodeEncodedLogical { logical_dtype } => {
            if (should_promote || force_encoded_f32)
                && matches!(logical_dtype, Dtype::BF16 | Dtype::F16)
            {
                promote_encoded_to_f32(
                    component,
                    &tensor.key,
                    llama_name,
                    effective_shape,
                    numel,
                    logical_dtype,
                    false,
                )
            } else {
                Ok(TensorReadPlan {
                    ty: src_ty,
                    nbytes: src_nbytes,
                    sources: Vec::new(),
                    read_mode: TensorReadMode::DecodeEncodedLogical {
                        component: component.to_owned(),
                        cozy_key: tensor.key.clone(),
                        logical_dtype,
                    },
                    clear_companions: false,
                })
            }
        }
    }
}

/// Parse a TensorFS / HuggingFace split per-expert MoE weight key into
/// `(block_index, expert_index, target_gguf_name)` for architectures whose `llama.cpp`
/// graph expects stacked 3D expert tensors (`blk.{bid}.ffn_*_exps.weight`).
///
/// Supports optional `model.` and/or `language_model.` prefixes:
/// - `qwen35moe`:
///   - `layers.{bid}.mlp.experts.{eid}.gate_and_up_proj.weight` (or `gate_up_proj.weight`) -> `blk.{bid}.ffn_gate_up_exps.weight`
///   - `layers.{bid}.mlp.experts.{eid}.down_proj.weight` -> `blk.{bid}.ffn_down_exps.weight`
///   - `layers.{bid}.mlp.experts.{eid}.gate_proj.weight` -> `blk.{bid}.ffn_gate_exps.weight`
///   - `layers.{bid}.mlp.experts.{eid}.up_proj.weight` -> `blk.{bid}.ffn_up_exps.weight`
/// - `qwen3moe`:
///   - `layers.{bid}.mlp.experts.{eid}.gate_proj.weight` -> `blk.{bid}.ffn_gate_exps.weight`
///   - `layers.{bid}.mlp.experts.{eid}.up_proj.weight` -> `blk.{bid}.ffn_up_exps.weight`
///   - `layers.{bid}.mlp.experts.{eid}.down_proj.weight` -> `blk.{bid}.ffn_down_exps.weight`
fn parse_split_moe_expert_key(arch: &str, hf_key: &str) -> Option<(usize, usize, String)> {
    if !matches!(arch, "qwen35moe" | "qwen3moe") {
        return None;
    }
    let rest = hf_key
        .strip_prefix("model.language_model.")
        .or_else(|| hf_key.strip_prefix("language_model.model."))
        .or_else(|| hf_key.strip_prefix("model."))
        .or_else(|| hf_key.strip_prefix("language_model."))
        .unwrap_or(hf_key);
    let rest = rest.strip_prefix("layers.")?;
    let (bid_str, rest) = rest.split_once(".mlp.experts.")?;
    if bid_str.is_empty() || !bid_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let bid = bid_str.parse::<usize>().ok()?;
    let (eid_str, suffix) = rest.split_once('.')?;
    if eid_str.is_empty() || !eid_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let eid = eid_str.parse::<usize>().ok()?;
    let gguf_suffix = match (arch, suffix) {
        ("qwen35moe", "gate_and_up_proj.weight" | "gate_up_proj.weight") => {
            "ffn_gate_up_exps.weight"
        }
        ("qwen35moe" | "qwen3moe", "down_proj.weight") => "ffn_down_exps.weight",
        ("qwen35moe" | "qwen3moe", "gate_proj.weight") => "ffn_gate_exps.weight",
        ("qwen35moe" | "qwen3moe", "up_proj.weight") => "ffn_up_exps.weight",
        _ => return None,
    };
    Some((bid, eid, format!("blk.{bid}.{gguf_suffix}")))
}

/// Resolve Qwen3.5 / Qwen3.5-MoE `_LinearAttentionVReorderBase` V-head reordering for the 8 Gated
/// DeltaNet linear-attention tensors (`attn_qkv` V-slice rows, `attn_gate` rows, `ssm_alpha` rows,
/// `ssm_beta` rows, `ssm_a` dim0, `ssm_dt.bias` dim0, `ssm_conv1d` V-slice rows, `ssm_out` cols;
/// explicitly NOT `ssm_norm`) when `num_k_heads != num_v_heads`.
fn resolve_qwen35_v_reorder(
    arch: &str,
    llama_name: &str,
    ne: &[u64],
    kv: &[(String, GgufValue)],
) -> Result<Option<Qwen35VReorder>> {
    if parse_gguf_block_index(llama_name).is_none() {
        return Ok(None);
    }
    let Some((_, suffix)) = llama_name.strip_prefix("blk.").and_then(|r| r.split_once('.')) else {
        return Ok(None);
    };

    #[derive(Clone, Copy)]
    enum TargetKind {
        QkvSliceRows,
        FullVRows,
        HeadRows,
        HeadDim0,
        FullVCols,
    }

    let kind = match suffix {
        "attn_qkv.weight" | "ssm_conv1d.weight" => TargetKind::QkvSliceRows,
        "attn_gate.weight" => TargetKind::FullVRows,
        "ssm_alpha.weight" | "ssm_beta.weight" => TargetKind::HeadRows,
        "ssm_a" | "ssm_dt.bias" => TargetKind::HeadDim0,
        "ssm_out.weight" => TargetKind::FullVCols,
        _ => return Ok(None),
    };

    let group_key = format!("{arch}.ssm.group_count");
    let num_k_heads = kv_u64(kv, &group_key).ok_or_else(|| {
        LoadError::Metadata(format!(
            "missing `{group_key}` KV entry required for V-head reorder on `{llama_name}`"
        ))
    })?;
    let rank_key = format!("{arch}.ssm.time_step_rank");
    let num_v_heads = kv_u64(kv, &rank_key).ok_or_else(|| {
        LoadError::Metadata(format!(
            "missing `{rank_key}` KV entry required for V-head reorder on `{llama_name}`"
        ))
    })?;
    if num_k_heads == num_v_heads {
        return Ok(None);
    }
    if num_k_heads == 0 || num_v_heads == 0 || !num_v_heads.is_multiple_of(num_k_heads) {
        return Err(LoadError::Metadata(format!(
            "invalid {arch} linear-attention head counts for `{llama_name}`: num_k_heads={num_k_heads}, num_v_heads={num_v_heads}"
        )));
    }
    let state_key = format!("{arch}.ssm.state_size");
    let head_k_dim = kv_u64(kv, &state_key).ok_or_else(|| {
        LoadError::Metadata(format!(
            "missing `{state_key}` KV entry required for V-head reorder on `{llama_name}`"
        ))
    })?;
    let inner_key = format!("{arch}.ssm.inner_size");
    let inner_size = kv_u64(kv, &inner_key).ok_or_else(|| {
        LoadError::Metadata(format!(
            "missing `{inner_key}` KV entry required for V-head reorder on `{llama_name}`"
        ))
    })?;
    if inner_size == 0 || !inner_size.is_multiple_of(num_v_heads) {
        return Err(LoadError::Metadata(format!(
            "invalid qwen35 ssm.inner_size={inner_size} for num_v_heads={num_v_heads} on `{llama_name}`"
        )));
    }

    let num_v_per_k = num_v_heads / num_k_heads;
    let head_v_dim = inner_size / num_v_heads;

    let reorder = match kind {
        TargetKind::QkvSliceRows => {
            let key_dim = num_k_heads.checked_mul(head_k_dim).ok_or_else(|| {
                LoadError::Metadata(format!("qwen35 key_dim overflow for `{llama_name}`"))
            })?;
            let qkv_v_offset = key_dim.checked_mul(2).ok_or_else(|| {
                LoadError::Metadata(format!("qwen35 qkv_v_offset overflow for `{llama_name}`"))
            })?;
            let expected_rows = qkv_v_offset.checked_add(inner_size).ok_or_else(|| {
                LoadError::Metadata(format!("qwen35 qkv rows overflow for `{llama_name}`"))
            })?;
            if ne.len() != 2 || ne[1] != expected_rows {
                return Err(LoadError::InvalidShape {
                    tensor: llama_name.to_owned(),
                    shape: ne.to_vec(),
                    ggml_type: "qwen35_v_reorder".into(),
                    detail: format!(
                        "expected 2D ne[1] == {expected_rows} (2*{key_dim} + {inner_size})"
                    ),
                });
            }
            Qwen35VReorder::Rows {
                row_offset: qkv_v_offset,
                num_k_heads,
                num_v_per_k,
                head_dim: head_v_dim,
            }
        }
        TargetKind::FullVRows => {
            if ne.len() != 2 || ne[1] != inner_size {
                return Err(LoadError::InvalidShape {
                    tensor: llama_name.to_owned(),
                    shape: ne.to_vec(),
                    ggml_type: "qwen35_v_reorder".into(),
                    detail: format!("expected 2D ne[1] == {inner_size}"),
                });
            }
            Qwen35VReorder::Rows {
                row_offset: 0,
                num_k_heads,
                num_v_per_k,
                head_dim: head_v_dim,
            }
        }
        TargetKind::HeadRows => {
            if ne.len() != 2 || ne[1] != num_v_heads {
                return Err(LoadError::InvalidShape {
                    tensor: llama_name.to_owned(),
                    shape: ne.to_vec(),
                    ggml_type: "qwen35_v_reorder".into(),
                    detail: format!("expected 2D ne[1] == {num_v_heads}"),
                });
            }
            Qwen35VReorder::Rows {
                row_offset: 0,
                num_k_heads,
                num_v_per_k,
                head_dim: 1,
            }
        }
        TargetKind::HeadDim0 => {
            if ne.len() != 1 || ne[0] != num_v_heads {
                return Err(LoadError::InvalidShape {
                    tensor: llama_name.to_owned(),
                    shape: ne.to_vec(),
                    ggml_type: "qwen35_v_reorder".into(),
                    detail: format!("expected 1D ne[0] == {num_v_heads}"),
                });
            }
            Qwen35VReorder::Rows {
                row_offset: 0,
                num_k_heads,
                num_v_per_k,
                head_dim: 1,
            }
        }
        TargetKind::FullVCols => {
            if ne.len() != 2 || ne[0] != inner_size {
                return Err(LoadError::InvalidShape {
                    tensor: llama_name.to_owned(),
                    shape: ne.to_vec(),
                    ggml_type: "qwen35_v_reorder".into(),
                    detail: format!("expected 2D ne[0] == {inner_size}"),
                });
            }
            Qwen35VReorder::Cols {
                num_k_heads,
                num_v_per_k,
                head_dim: head_v_dim,
            }
        }
    };
    Ok(Some(reorder))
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
    pub(crate) tensor_index: BTreeMap<String, usize>,
    /// `(llama_name, source_key)` pairs for stacked or multi-source tensors that cannot be
    /// LoRA-baked individually, tracked so `validate_lora_overlay` / `read_tensor_bytes_with_lora`
    /// refuse cleanly instead of silently ignoring a targeting adapter module (LE-5).
    pub unbakeable_lora_targets: Vec<(String, String)>,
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
            let raw = ck
                .asset(&component.name, asset_name)
                .map_err(|e| wrap_checkpoint_asset_err(ck, &component.name, asset_name, e))?;
            let meta: GgufImportMeta = serde_json::from_slice(&raw).map_err(|e| {
                LoadError::Metadata(format!("failed to parse {asset_name}: {e}"))
            })?;
            Self::from_import_meta(ck, &component.name, meta)?
        } else if component.config.get("gguf").and_then(Json::as_object).is_some() {
            // Path B1: direct `cozytensors` `ggml.*` / plain component with explicit `config["gguf"]`.
            Self::from_direct_component(component)?
        } else if crate::hf_gguf::detect_hf_arch(component).is_some()
            || crate::hf_gguf::has_hf_config_markers(component)
        {
            // Path B2: HuggingFace-imported TensorFS component without pre-baked `config["gguf"]`;
            // synthesize architecture + tokenizer GGUF KVs in memory via `crate::hf_gguf`.
            Self::from_hf_component(ck, component)?
        } else {
            // Path B3: bare `cozytensors` `ggml.*` / plain component with no `gguf` or HF config.
            Self::from_direct_component(component)?
        };

        if opts.max_layer.is_some() || opts.skip_lm_head {
            plan.apply_options(opts)?;
        }
        Ok(plan)
    }

    fn from_import_meta(
        ck: &Checkpoint,
        component_name: &str,
        meta: GgufImportMeta,
    ) -> Result<Self> {
        let mut kv = Vec::with_capacity(meta.kv.len());
        for (key, kind, value) in &meta.kv {
            kv.push((key.clone(), GgufValue::from_json_kind(kind, value)?));
        }

        let mut tensors = Vec::with_capacity(meta.tensors.len());
        let mut tensor_index = BTreeMap::new();
        let mut unbakeable_lora_targets: Vec<(String, String)> = Vec::new();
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
                // When a single-file GGUF component is composed under a new component name
                // (`cozy model upload <mmproj.gguf> ... --base <ckpt>:mmproj`), its `.gguf.json`
                // `from` tuples still record the import-time component name (`"model"`). Prefer
                // `component_name` when `comp` differs, falling back to `comp`.
                let tensor = if comp == component_name {
                    ck.tensor(comp, key)?
                } else {
                    ck.tensor(component_name, key)
                        .or_else(|_| ck.tensor(comp, key))?
                };
                // Single source of truth (`tfs-315` Q4): cross-check `.gguf.json`'s declared
                // `row.ty` against the header tensor's own encoding / dtype so a stale `.gguf.json`
                // can never silently mis-type same-block-size formats (e.g. `q4_0` vs `iq4_nl`).
                let loc = match (&tensor.body, role.as_str()) {
                    (Body::Data(at), "") => {
                        let expected_plain = match ty.name {
                            "f32" => tensor.dtype == tensorfs::format::Dtype::F32,
                            "f16" => tensor.dtype == tensorfs::format::Dtype::F16,
                            "bf16" => tensor.dtype == tensorfs::format::Dtype::BF16,
                            "f64" => tensor.dtype == tensorfs::format::Dtype::F64,
                            "i8" => tensor.dtype == tensorfs::format::Dtype::I8,
                            "i16" => tensor.dtype == tensorfs::format::Dtype::I16,
                            "i32" => tensor.dtype == tensorfs::format::Dtype::I32,
                            "i64" => tensor.dtype == tensorfs::format::Dtype::I64,
                            "f8_e4m3" => tensor.dtype == tensorfs::format::Dtype::F8_E4M3,
                            _ => false,
                        };
                        if !expected_plain {
                            return Err(LoadError::UnsupportedEncoding {
                                tensor: row.name.clone(),
                                detail: format!(
                                    "{comp}/{key} plain dtype {} disagrees with .gguf.json type `{}`",
                                    tensor.dtype, ty.name
                                ),
                            });
                        }
                        *at
                    }
                    (Body::Encoded { encoding, parts }, wanted) => {
                        let expected_scheme = format!("ggml.{}", ty.name);
                        if encoding.scheme != expected_scheme {
                            return Err(LoadError::UnsupportedEncoding {
                                tensor: row.name.clone(),
                                detail: format!(
                                    "{comp}/{key} header encoding `{}` disagrees with .gguf.json type `{}`",
                                    encoding.scheme, ty.name
                                ),
                            });
                        }
                        parts
                            .iter()
                            .find(|p| p.role == wanted)
                            .map(tensorfs::format::Part::at)
                            .ok_or_else(|| LoadError::UnsupportedEncoding {
                                tensor: row.name.clone(),
                                detail: format!("{comp}/{key} missing part `{wanted}`"),
                            })?
                    }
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
            for (_, key, _) in &row.from {
                unbakeable_lora_targets.push((row.name.clone(), key.clone()));
            }
            let idx = tensors.len();
            tensor_index.insert(row.name.clone(), idx);
            tensors.push(MappedTensor {
                llama_name: row.name,
                source_key: None,
                ggml_type_id: ty.id,
                ggml_type_name: ty.name.to_owned(),
                ne: row.ne,
                nbytes,
                sources,
                permute_heads: row.permute,
                read_mode: TensorReadMode::Direct,
                f32_transform: F32ElementTransform::None,
                qwen35_v_reorder: None,
            });
        }

        Ok(Self {
            version: meta.version,
            kv,
            tensors,
            tensor_index,
            unbakeable_lora_targets,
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

        let (tensors, tensor_index, unbakeable_lora_targets) =
            Self::populate_component_tensors(component, &kv, arch_name.as_deref(), false, None)?;

        Ok(Self {
            version: 3,
            kv,
            tensors,
            tensor_index,
            unbakeable_lora_targets,
        })
    }

    fn from_hf_component(ck: &Checkpoint, component: &Component) -> Result<Self> {
        let synth = crate::hf_gguf::synthesize_hf_gguf_metadata(ck, component)?;
        let arch_name = synth.arch.gguf_arch();

        let (mut tensors, mut tensor_index, unbakeable_lora_targets) =
            Self::populate_component_tensors(
                component,
                &synth.kv,
                Some(arch_name),
                true,
                Some(synth.block_count),
            )?;

        // Pre-norm early-exit checkpoints (e.g. `cozy_h3.output == "pre_norm"`) omit
        // `output_norm.weight`, which `llama.cpp` `b12466` requires during `load_arch_tensors`.
        // Synthesize an identity all-1.0 F32 `[embedding_length]` norm tensor so the model loads
        // cleanly while leaving pre-norm hidden states (`l_out-{layer}`) untouched.
        if !tensor_index.contains_key("output_norm.weight") {
            let f32_ty = GgmlType::by_name("f32").expect("f32 is a built-in ggml type");
            let nbytes = f32_ty
                .bytes(synth.embedding_length)
                .ok_or_else(|| LoadError::Metadata("output_norm.weight byte length overflow".into()))?;
            let idx = tensors.len();
            tensor_index.insert("output_norm.weight".to_owned(), idx);
            tensors.push(MappedTensor {
                llama_name: "output_norm.weight".to_owned(),
                source_key: None,
                ggml_type_id: f32_ty.id,
                ggml_type_name: f32_ty.name.to_owned(),
                ne: vec![synth.embedding_length],
                nbytes,
                sources: Vec::new(),
                permute_heads: None,
                read_mode: TensorReadMode::SyntheticOnesF32,
                f32_transform: F32ElementTransform::None,
                qwen35_v_reorder: None,
            });
        }

        // Gemma 4 checkpoints in HuggingFace safetensors layout do not store `rope_freqs.weight`,
        // yet `llama.cpp` `b12466` `llama_model_gemma4::load_arch_tensors` requires it for every
        // full-attention proportional RoPE layer (`[1.0; n_rot] + [1e30; n_unrot]`).
        if let Some(freqs) = synth.rope_freqs_f32
            && !tensor_index.contains_key("rope_freqs.weight")
        {
            let f32_ty = GgmlType::by_name("f32").expect("f32 is a built-in ggml type");
            let count = freqs.len() as u64;
            let nbytes = f32_ty
                .bytes(count)
                .ok_or_else(|| LoadError::Metadata("rope_freqs.weight byte length overflow".into()))?;
            let idx = tensors.len();
            tensor_index.insert("rope_freqs.weight".to_owned(), idx);
            tensors.push(MappedTensor {
                llama_name: "rope_freqs.weight".to_owned(),
                source_key: None,
                ggml_type_id: f32_ty.id,
                ggml_type_name: f32_ty.name.to_owned(),
                ne: vec![count],
                nbytes,
                sources: Vec::new(),
                permute_heads: None,
                read_mode: TensorReadMode::SyntheticF32Bits(
                    freqs.into_iter().map(f32::to_bits).collect(),
                ),
                f32_transform: F32ElementTransform::None,
                qwen35_v_reorder: None,
            });
        }

        Ok(Self {
            version: 3,
            kv: synth.kv,
            tensors,
            tensor_index,
            unbakeable_lora_targets,
        })
    }

    fn populate_component_tensors(
        component: &Component,
        kv: &[(String, GgufValue)],
        arch_name: Option<&str>,
        skip_all_vision: bool,
        block_cap: Option<usize>,
    ) -> Result<(Vec<MappedTensor>, BTreeMap<String, usize>, Vec<(String, String)>)> {
        let mut tensors = Vec::with_capacity(component.tensors.len());
        let mut tensor_index = BTreeMap::new();
        let mut unbakeable_lora_targets: Vec<(String, String)> = Vec::new();
        let mut split_experts: BTreeMap<String, Vec<(usize, &Tensor)>> = BTreeMap::new();
        let has_nextn_predict_layers = arch_name
            .and_then(|arch| kv_u64(kv, &format!("{arch}.nextn_predict_layers")))
            .is_some_and(|n| n > 0);
        let has_composed_adapters = component
            .assets
            .contains_key(crate::lora::COMPOSED_ADAPTER_GRAPH_ASSET);
        for tensor in &component.tensors {
            // Skip grafted PEFT/LoKr adapter factors inside Cozy composed adapter views
            // (`model_adapters.json`): they are baked into the base weights via `LoraOverlay`,
            // never emitted as raw GGUF tensors.
            if has_composed_adapters && crate::lora::is_composed_adapter_factor_key(&tensor.key) {
                continue;
            }
            let logical_key_owned = if has_composed_adapters {
                crate::lora::strip_base_layer_alias_key(&tensor.key)
            } else {
                None
            };
            let logical_key = logical_key_owned.as_deref().unwrap_or(tensor.key.as_str());
            // In HF-synthesized text loading, exclude ALL vision-only tensors (`model.visual.*`,
            // `visual.*`, `vision_tower.*`, `multi_modal_projector.*`, `v.*`, `mm.*`) cleanly —
            // they belong strictly in `crate::mmproj`, never in the text LLM `gguf_context`.
            if skip_all_vision && is_vision_only_tensor_key(logical_key) {
                continue;
            }
            // Skip Multi-Token Prediction (`mtp.*` / `model.mtp.*`) draft-head tensors when the
            // model metadata does not declare `nextn_predict_layers`.
            if !has_nextn_predict_layers && is_mtp_draft_tensor_key(logical_key) {
                continue;
            }
            // TensorFS splits fused MoE banks into per-expert 2D tensors (`...experts.{eid}.*`);
            // collect them here and coalesce each layer's `0..E` experts into one stacked 3D
            // GGUF tensor (`blk.{bid}.ffn_*_exps.weight`) after the main loop.
            if let Some(arch) = arch_name
                && let Some((bid, eid, llama_name)) = parse_split_moe_expert_key(arch, logical_key)
            {
                if block_cap.is_some_and(|cap| bid >= cap) {
                    continue;
                }
                split_experts
                    .entry(llama_name)
                    .or_default()
                    .push((eid, tensor));
                continue;
            }

            let (llama_name, permute_heads) = if let Some(arch) = arch_name
                && let Some(mapped) = map_hf_tensor_to_gguf(arch, logical_key)
            {
                let heads = match mapped.permute_kv.as_deref() {
                    Some(kv_suffix) => Some(resolve_permute_heads(kv, arch, kv_suffix)?),
                    None => None,
                };
                (mapped.gguf_name, heads)
            } else {
                (logical_key.to_owned(), None)
            };

            if skip_all_vision && is_vision_only_tensor_key(&llama_name) {
                continue;
            }
            if let Some(cap) = block_cap
                && parse_gguf_block_index(&llama_name).is_some_and(|bid| bid >= cap)
            {
                continue;
            }

            // Vision-only tensors such as Qwen3-VL's 5D `model.visual.patch_embed.proj.weight`
            // or FP8-quantized ViT weights cannot be represented directly in llama.cpp's text
            // `gguf_context`; they are synthesized separately into `mmproj` by `crate::mmproj`.
            let resolved = match resolve_tensor_ggml(tensor) {
                Ok(r) => r,
                Err(_) if is_vision_only_tensor_key(logical_key) => continue,
                Err(err) => return Err(err),
            };
            let src_ty = resolved.ggml_type;
            let mut extras = resolved.companions;
            if (tensor.shape.len() > GGML_MAX_DIMS
                || matches!(tensor.dtype, Dtype::F8_E4M3 | Dtype::F8_E5M2))
                && is_vision_only_tensor_key(logical_key)
            {
                continue;
            }
            let rule = skip_all_vision
                .then(|| match_tensor_transform_rule(arch_name, &llama_name))
                .flatten();
            let effective_shape = rule.map_or_else(
                || tensor.shape.clone(),
                |r| r.shape_rewrite.apply(&tensor.shape),
            );
            let ne = cozy_shape_to_ggml_ne(&tensor.key, src_ty, &effective_shape)?;
            let numel: u64 = ne.iter().product();
            let src_nbytes = src_ty.bytes(numel).expect("validated by cozy_shape_to_ggml_ne");
            // In `llama.cpp`, 1D norm & bias tensors (plus Qwen3.5 `ssm_conv1d.weight`, `ssm_a`,
            // zero-centered RMSNorm weights, and MoE router/shared-expert gate weights
            // `ffn_gate_inp.weight` & `ffn_gate_inp_shexp.weight`) must be `GGML_TYPE_F32` (never
            // quantized/BF16/F16); keeping them as `BF16` or quantized triggers `GGML_ABORT` or
            // degraded routing accuracy.
            let force_f32 =
                skip_all_vision && (tensor.shape.len() == 1 || rule.is_some_and(|r| r.force_f32));
            let force_encoded_f32 = rule.is_some_and(|r| r.force_encoded_f32);
            let f32_transform = rule.map_or(F32ElementTransform::None, |r| r.element_transform);
            let plan = resolve_tensor_read_plan(
                resolved.source,
                tensor,
                &component.name,
                &llama_name,
                &effective_shape,
                numel,
                src_ty,
                src_nbytes,
                force_f32,
                force_encoded_f32,
            )?;
            if plan.clear_companions {
                extras.clear();
            }
            let ty = plan.ty;
            let nbytes = plan.nbytes;
            let sources = plan.sources;
            let read_mode = plan.read_mode;

            let qwen35_v_reorder = if skip_all_vision
                && matches!(arch_name, Some("qwen35" | "qwen35moe"))
            {
                resolve_qwen35_v_reorder(arch_name.unwrap_or("qwen35"), &llama_name, &ne, kv)?
            } else {
                None
            };

            if f32_transform != F32ElementTransform::None && ty.name != "f32" {
                return Err(LoadError::UnsupportedEncoding {
                    tensor: tensor.key.clone(),
                    detail: format!(
                        "qwen35 transform {f32_transform:?} requires F32 output, got `{}`",
                        ty.name
                    ),
                });
            }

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
                source_key: Some(tensor.key.clone()),
                ggml_type_id: ty.id,
                ggml_type_name: ty.name.to_owned(),
                ne,
                nbytes,
                sources,
                permute_heads,
                read_mode,
                f32_transform,
                qwen35_v_reorder,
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
                    source_key: None,
                    ggml_type_id: extra_ty.id,
                    ggml_type_name: extra_ty.name.to_owned(),
                    ne: extra_ne,
                    nbytes: extra_nbytes,
                    sources: vec![extra_loc],
                    permute_heads: None,
                    read_mode: TensorReadMode::Direct,
                    f32_transform: F32ElementTransform::None,
                    qwen35_v_reorder: None,
                });
            }
        }

        // Coalesce collected split per-expert MoE tensors (`0..E`) into stacked 3D GGUF tensors
        // (`ne = [cols, rows, E]`) preserving exact ggml row-major `[E, rows, cols]` layout.
        #[derive(Clone, Debug, PartialEq, Eq)]
        enum StackedSourceKind {
            Direct,
            TranscodeToQ8_0(Dtype),
            DecodeLogical(Dtype),
        }

        let expected_expert_count = arch_name
            .and_then(|arch| kv_u64(kv, &format!("{arch}.expert_count")));
        for (llama_name, mut experts) in split_experts {
            if tensor_index.contains_key(&llama_name) {
                return Err(LoadError::Metadata(format!(
                    "duplicate GGUF tensor name `{llama_name}` (both fused and split expert tensors present)"
                )));
            }
            experts.sort_by_key(|(eid, _)| *eid);
            for (expected_eid, (eid, tensor)) in experts.iter().enumerate() {
                if *eid != expected_eid {
                    if expected_eid > 0 && *eid == experts[expected_eid - 1].0 {
                        return Err(LoadError::Metadata(format!(
                            "duplicate expert index {eid} for `{llama_name}` (tensor `{}`)",
                            tensor.key
                        )));
                    }
                    return Err(LoadError::Metadata(format!(
                        "non-contiguous expert indices for `{llama_name}`: expected expert {expected_eid}, found {eid} (tensor `{}`)",
                        tensor.key
                    )));
                }
            }
            let expert_count = experts.len() as u64;
            if let Some(expected_count) = expected_expert_count
                && expert_count != expected_count
            {
                return Err(LoadError::Metadata(format!(
                    "split expert count mismatch for `{llama_name}`: found {expert_count} experts, metadata expects {expected_count}"
                )));
            }

            let mut expected_shape: Option<[u64; 2]> = None;
            let mut expected_ty: Option<GgmlType> = None;
            let mut expected_kind: Option<StackedSourceKind> = None;
            let mut expert_nbytes = 0u64;
            let mut direct_sources: Vec<Location> = Vec::new();
            let mut encoded_keys: Vec<String> = Vec::new();

            for (_, tensor) in &experts {
                let resolved = resolve_tensor_ggml(tensor)?;
                if !resolved.companions.is_empty() {
                    return Err(LoadError::UnsupportedEncoding {
                        tensor: llama_name.clone(),
                        detail: format!(
                            "split expert `{}` has companion parts which are unsupported for stacked expert coalescing",
                            tensor.key
                        ),
                    });
                }
                if tensor.shape.len() != 2 || tensor.shape[0] == 0 || tensor.shape[1] == 0 {
                    return Err(LoadError::InvalidShape {
                        tensor: tensor.key.clone(),
                        shape: tensor.shape.clone(),
                        ggml_type: resolved.ggml_type.name.to_owned(),
                        detail: format!(
                            "split expert for `{llama_name}` must have non-empty 2D shape [rows, cols]"
                        ),
                    });
                }
                let shape_2d = [tensor.shape[0], tensor.shape[1]];
                let ty = resolved.ggml_type;
                let (kind, direct_loc) = match resolved.source {
                    ResolvedSource::Direct(loc) => (StackedSourceKind::Direct, Some(loc)),
                    ResolvedSource::TranscodeEncodedToQ8_0 { logical_dtype } => {
                        (StackedSourceKind::TranscodeToQ8_0(logical_dtype), None)
                    }
                    ResolvedSource::DecodeEncodedLogical { logical_dtype } => {
                        (StackedSourceKind::DecodeLogical(logical_dtype), None)
                    }
                };

                if let Some(exp_shape) = expected_shape {
                    if shape_2d != exp_shape {
                        return Err(LoadError::InvalidShape {
                            tensor: tensor.key.clone(),
                            shape: tensor.shape.clone(),
                            ggml_type: ty.name.to_owned(),
                            detail: format!(
                                "split expert shape mismatch for `{llama_name}`: expected {exp_shape:?}, found {shape_2d:?}"
                            ),
                        });
                    }
                    let exp_ty = expected_ty.expect("set alongside expected_shape");
                    if ty.id != exp_ty.id {
                        return Err(LoadError::UnsupportedEncoding {
                            tensor: tensor.key.clone(),
                            detail: format!(
                                "split expert ggml type mismatch for `{llama_name}`: expected `{}`, found `{}`",
                                exp_ty.name, ty.name
                            ),
                        });
                    }
                    let exp_kind = expected_kind.as_ref().expect("set alongside expected_shape");
                    if &kind != exp_kind {
                        return Err(LoadError::UnsupportedEncoding {
                            tensor: tensor.key.clone(),
                            detail: format!(
                                "split expert encoding mode mismatch for `{llama_name}`: expected {exp_kind:?}, found {kind:?}"
                            ),
                        });
                    }
                } else {
                    if ty.block > 1 && !shape_2d[1].is_multiple_of(ty.block) {
                        return Err(LoadError::InvalidShape {
                            tensor: tensor.key.clone(),
                            shape: tensor.shape.clone(),
                            ggml_type: ty.name.to_owned(),
                            detail: format!(
                                "split expert innermost dim {} is not a multiple of block size {}",
                                shape_2d[1], ty.block
                            ),
                        });
                    }
                    let expert_ne = cozy_shape_to_ggml_ne(&tensor.key, ty, &shape_2d)?;
                    let expert_numel: u64 = expert_ne.iter().product();
                    expert_nbytes = ty
                        .bytes(expert_numel)
                        .expect("validated by cozy_shape_to_ggml_ne");
                    expected_shape = Some(shape_2d);
                    expected_ty = Some(ty);
                    expected_kind = Some(kind);
                    if direct_loc.is_some() {
                        direct_sources.reserve(experts.len());
                    } else {
                        encoded_keys.reserve(experts.len());
                    }
                }

                unbakeable_lora_targets.push((llama_name.clone(), tensor.key.clone()));
                if let Some(loc) = direct_loc {
                    if loc.length != expert_nbytes {
                        return Err(LoadError::ByteLengthMismatch {
                            tensor: tensor.key.clone(),
                            expected: expert_nbytes,
                            found: loc.length,
                        });
                    }
                    direct_sources.push(loc);
                } else {
                    encoded_keys.push(tensor.key.clone());
                }
            }

            let [rows, cols] = expected_shape.expect("non-empty split_experts group");
            let ty = expected_ty.expect("non-empty split_experts group");
            let kind = expected_kind.expect("non-empty split_experts group");
            let ne = cozy_shape_to_ggml_ne(&llama_name, ty, &[expert_count, rows, cols])?;
            let nbytes = expert_count.checked_mul(expert_nbytes).ok_or_else(|| {
                LoadError::InvalidShape {
                    tensor: llama_name.clone(),
                    shape: vec![expert_count, rows, cols],
                    ggml_type: ty.name.to_owned(),
                    detail: "stacked expert byte length overflows u64".into(),
                }
            })?;
            let (sources, read_mode) = match kind {
                StackedSourceKind::Direct => (direct_sources, TensorReadMode::Direct),
                StackedSourceKind::TranscodeToQ8_0(logical_dtype) => (
                    Vec::new(),
                    TensorReadMode::TranscodeStackedEncodedToQ8_0 {
                        component: component.name.clone(),
                        cozy_keys: encoded_keys,
                        logical_dtype,
                    },
                ),
                StackedSourceKind::DecodeLogical(logical_dtype) => (
                    Vec::new(),
                    TensorReadMode::DecodeStackedEncodedLogical {
                        component: component.name.clone(),
                        cozy_keys: encoded_keys,
                        logical_dtype,
                    },
                ),
            };
            let idx = tensors.len();
            tensor_index.insert(llama_name.clone(), idx);
            tensors.push(MappedTensor {
                llama_name,
                source_key: None,
                ggml_type_id: ty.id,
                ggml_type_name: ty.name.to_owned(),
                ne,
                nbytes,
                sources,
                permute_heads: None,
                read_mode,
                f32_transform: F32ElementTransform::None,
                qwen35_v_reorder: None,
            });
        }

        Ok((tensors, tensor_index, unbakeable_lora_targets))
    }

    /// Deterministic vocab-only tokenizer fingerprint hashing every `tokenizer.*` GGUF KV entry
    /// EXCEPT `tokenizer.chat_template` (which is host-side prompt formatting, not baked into
    /// `llama_vocab`).
    ///
    /// Returns `None` when the plan carries no vocab `tokenizer.*` KVs, or `Some(sha256_hex)`
    /// otherwise. Used by `ExecutorServer` (Owner decision 2026-12-17, amending #4297) so
    /// checkpoints with identical weights and `chat_template`-only diffs reuse resident GPU
    /// weights with 0s reload, while checkpoints with differing vocabs, special tokens, or
    /// `add_bos_token` reload cleanly instead of silently aliasing.
    pub fn vocab_tokenizer_fingerprint(&self) -> Option<String> {
        let mut entries: Vec<(&str, &GgufValue)> = self
            .kv
            .iter()
            .filter(|(k, _)| k.starts_with("tokenizer.") && k != "tokenizer.chat_template")
            .map(|(k, v)| (k.as_str(), v))
            .collect();
        if entries.is_empty() {
            return None;
        }
        entries.sort_by_key(|(k, _)| *k);
        let mut h = tensorfs::sha256::Sha256::new();
        h.update(b"cozy-llm-vocab-fp-v1\0");
        h.update(&(entries.len() as u64).to_le_bytes());
        for (k, v) in entries {
            h.update(&(k.len() as u64).to_le_bytes());
            h.update(k.as_bytes());
            hash_gguf_value(&mut h, v);
        }
        Some(tensorfs::sha256::hex(&h.finish()))
    }

    /// Validate that every PEFT LoRA module in `lora` matches a bakeable 2D base tensor in `self`
    /// (or an optional additional vision/mmproj `source_key` in `extra_bakeable_source_keys`) and
    /// that NO adapter module lands on an unbakeable tensor (stacked 3D MoE experts, multi-source
    /// manifest rows, synthetic tensors, or non-2D tensors).
    ///
    /// Returns `(applied_modules, total_modules)` when every adapter module matches cleanly, or
    /// refuses with [`LoadError::Metadata`] naming the first unmatched or unbakeable module(s).
    pub fn validate_lora_overlay(
        &self,
        lora: &crate::lora::LoraOverlay,
        extra_bakeable_source_keys: &[String],
    ) -> Result<(usize, usize)> {
        use std::collections::HashSet;

        // 1. Refuse immediately if any adapter module targets a stacked or multi-source tensor.
        for (llama_name, source_key) in &self.unbakeable_lora_targets {
            if lora.matches_key(source_key) {
                return Err(LoadError::Metadata(format!(
                    "cannot bake LoRA `{source_key}` into unbakeable/stacked tensor `{llama_name}`"
                )));
            }
        }

        let mut matched_keys: HashSet<String> = HashSet::new();
        for info in &self.tensors {
            if let TensorReadMode::TranscodeStackedEncodedToQ8_0 { cozy_keys, .. }
            | TensorReadMode::DecodeStackedEncodedLogical { cozy_keys, .. } = &info.read_mode
                && let Some(matched_key) = cozy_keys.iter().find(|k| lora.matches_key(k))
            {
                return Err(LoadError::Metadata(format!(
                    "cannot bake LoRA `{matched_key}` into stacked 3D expert tensor `{}`",
                    info.llama_name
                )));
            }
            if let Some(source_key) = info.source_key.as_deref()
                && lora.matches_key(source_key)
            {
                if info.ne.len() != 2
                    || matches!(
                        info.read_mode,
                        TensorReadMode::SyntheticOnesF32 | TensorReadMode::SyntheticF32Bits(_)
                    )
                {
                    return Err(LoadError::Metadata(format!(
                        "cannot bake LoRA `{source_key}` into unbakeable tensor `{}` (ne={:?})",
                        info.llama_name, info.ne
                    )));
                }
                matched_keys.insert(crate::lora::normalize_lora_module_key(source_key));
            }
        }

        for extra_key in extra_bakeable_source_keys {
            if lora.matches_key(extra_key) {
                matched_keys.insert(crate::lora::normalize_lora_module_key(extra_key));
            }
        }

        let total = lora.total_modules();
        let applied: usize = matched_keys
            .iter()
            .map(|k| lora.entry_count_for_normalized(k))
            .sum();
        let mut unmatched: Vec<&str> = lora
            .module_keys()
            .filter(|k| !matched_keys.contains(*k))
            .collect();
        if !unmatched.is_empty() {
            unmatched.sort_unstable();
            let unmatched_entries: usize = unmatched
                .iter()
                .map(|k| lora.entry_count_for_normalized(k))
                .sum();
            let sample = unmatched
                .iter()
                .take(5)
                .copied()
                .collect::<Vec<_>>()
                .join(", ");
            return Err(LoadError::Metadata(format!(
                "PEFT LoRA overlay has {unmatched_entries}/{total} module(s) matching zero base tensors \
                 (applied {applied}/{total}; first unmatched: {sample})"
            )));
        }

        Ok((applied, total))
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

    /// Returns `true` when at least one tensor in this plan requires CPU decoding/transcoding
    /// from a non-`ggml.*` TensorFS encoding (`fp8.*`, `int8.*`, `int8.convrot`, etc.) and
    /// therefore benefits from the `<root>/gguf-cache/` disk cache on warm reloads.
    pub fn has_transcoded_tensors(&self) -> bool {
        self.tensors.iter().any(|t| {
            matches!(
                t.read_mode,
                TensorReadMode::TranscodeEncodedToQ8_0 { .. }
                    | TensorReadMode::DecodeEncodedLogical { .. }
                    | TensorReadMode::PromoteEncodedToF32 { .. }
                    | TensorReadMode::TranscodeStackedEncodedToQ8_0 { .. }
                    | TensorReadMode::DecodeStackedEncodedLogical { .. }
            )
        })
    }

    /// Effective GGUF alignment (last `general.alignment` KV entry if present, else 32).
    pub fn alignment(&self) -> Result<u64> {
        for (k, v) in self.kv.iter().rev() {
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
    /// re-permutation if the tensor was imported with `permute_heads`, and decoding/packing
    /// non-`ggml.*` TensorFS encodings on-the-fly when configured).
    pub fn read_tensor_bytes(
        &self,
        ck: &Checkpoint,
        llama_name: &str,
        dst: &mut [u8],
    ) -> Result<()> {
        self.read_tensor_bytes_with_lora(ck, None, llama_name, dst)
    }

    /// Read a tensor's raw ggml bytes from `ck` into `dst`, baking any matching PEFT LoRA
    /// adapter delta from `lora` in FP32 before applying head permutations / target packing.
    pub fn read_tensor_bytes_with_lora(
        &self,
        ck: &Checkpoint,
        lora: Option<&crate::lora::LoraOverlay>,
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
        if let Some(overlay) = lora {
            if let Some(source_key) = info.source_key.as_deref()
                && overlay.matches_key(source_key)
            {
                return self.read_tensor_bytes_baked_lora(ck, overlay, info, source_key, dst);
            }
            if let Some((_, matched_key)) = self
                .unbakeable_lora_targets
                .iter()
                .find(|(ln, k)| ln == llama_name && overlay.matches_key(k))
            {
                return Err(LoadError::Metadata(format!(
                    "cannot bake LoRA `{matched_key}` into unbakeable/stacked tensor `{llama_name}`"
                )));
            }
            if let TensorReadMode::TranscodeStackedEncodedToQ8_0 { cozy_keys, .. }
            | TensorReadMode::DecodeStackedEncodedLogical { cozy_keys, .. } = &info.read_mode
                && let Some(matched_key) = cozy_keys.iter().find(|k| overlay.matches_key(k))
            {
                return Err(LoadError::Metadata(format!(
                    "cannot bake LoRA `{matched_key}` into stacked 3D expert tensor `{llama_name}`"
                )));
            }
        }
        match &info.read_mode {
            TensorReadMode::Direct => {
                read_locations_into(ck, &info.sources, dst, llama_name)?;
                if let Some(heads) = info.permute_heads {
                    let rows = info.ne.get(1).copied().unwrap_or(info.ne[0]);
                    let permuted = permute_qk_rows(dst, rows, heads)?;
                    dst.copy_from_slice(&permuted);
                }
                if let Some(reorder) = info.qwen35_v_reorder {
                    let ty = GgmlType::by_name(&info.ggml_type_name).ok_or_else(|| {
                        LoadError::UnsupportedEncoding {
                            tensor: llama_name.to_owned(),
                            detail: format!("unknown ggml type `{}`", info.ggml_type_name),
                        }
                    })?;
                    let reordered =
                        reorder_qwen35_v_heads_ggml(dst, &info.ne, ty, reorder, llama_name)?;
                    dst.copy_from_slice(&reordered);
                }
            }
            TensorReadMode::DecodeEncodedLogical {
                component,
                cozy_key,
                logical_dtype,
            } => {
                let mut decoded = ck
                    .read(component, cozy_key)
                    .map_err(|e| wrap_checkpoint_tensor_err(ck, Some(component), cozy_key, e))?;
                if decoded.len() as u64 != info.nbytes {
                    return Err(LoadError::ByteLengthMismatch {
                        tensor: llama_name.to_owned(),
                        expected: info.nbytes,
                        found: decoded.len() as u64,
                    });
                }
                if let Some(heads) = info.permute_heads {
                    let rows = info.ne.get(1).copied().unwrap_or(info.ne[0]);
                    decoded = permute_qk_rows(&decoded, rows, heads)?;
                }
                if let Some(reorder) = info.qwen35_v_reorder {
                    let elem_bytes =
                        logical_dtype_byte_width(logical_dtype).ok_or_else(|| {
                            LoadError::UnsupportedEncoding {
                                tensor: llama_name.to_owned(),
                                detail: format!(
                                    "cannot apply qwen35 V-head reorder to logical dtype {logical_dtype}"
                                ),
                            }
                        })?;
                    decoded = reorder_qwen35_v_heads(
                        &decoded,
                        &info.ne,
                        elem_bytes,
                        reorder,
                        llama_name,
                    )?;
                }
                dst.copy_from_slice(&decoded);
            }
            TensorReadMode::TranscodeEncodedToQ8_0 {
                component,
                cozy_key,
                logical_dtype,
            } => {
                let fast_eligible = (info.permute_heads.is_none() || info.ne.len() == 2)
                    && (info.permute_heads.is_none() || info.qwen35_v_reorder.is_none());
                if fast_eligible {
                    let col_reorder = match info.qwen35_v_reorder {
                        Some(Qwen35VReorder::Cols {
                            num_k_heads,
                            num_v_per_k,
                            head_dim,
                        }) => Some((num_k_heads, num_v_per_k, head_dim)),
                        _ => None,
                    };
                    let handled = try_transcode_fp8_to_q8_0(
                        ck,
                        component,
                        cozy_key,
                        logical_dtype,
                        &info.ne,
                        col_reorder,
                        dst,
                    )? || try_transcode_int8_to_q8_0(
                        ck,
                        component,
                        cozy_key,
                        logical_dtype,
                        &info.ne,
                        col_reorder,
                        dst,
                    )?;
                    if handled {
                        if let Some(heads) = info.permute_heads {
                            let rows = info.ne[1];
                            let permuted = permute_qk_rows(dst, rows, heads)?;
                            dst.copy_from_slice(&permuted);
                        }
                        if let Some(reorder @ Qwen35VReorder::Rows { .. }) = info.qwen35_v_reorder {
                            let rows = info.ne[1];
                            let row_dst_bytes = (dst.len() as u64)
                                .checked_div(rows)
                                .and_then(|v| usize::try_from(v).ok())
                                .ok_or_else(|| {
                                    LoadError::Metadata(format!(
                                        "qwen35 row byte width overflow for `{llama_name}`"
                                    ))
                                })?;
                            let reordered = reorder_qwen35_v_heads(
                                dst,
                                &[1, rows],
                                row_dst_bytes,
                                reorder,
                                llama_name,
                            )?;
                            dst.copy_from_slice(&reordered);
                        }
                        return Ok(());
                    }
                }
                let mut decoded = ck
                    .read(component, cozy_key)
                    .map_err(|e| wrap_checkpoint_tensor_err(ck, Some(component), cozy_key, e))?;
                let elem_bytes = logical_dtype_byte_width(logical_dtype).ok_or_else(|| {
                    LoadError::UnsupportedEncoding {
                        tensor: llama_name.to_owned(),
                        detail: format!("cannot pack logical dtype {logical_dtype} to q8_0"),
                    }
                })?;
                let numel = info
                    .ne
                    .iter()
                    .try_fold(1u64, |acc, &d| acc.checked_mul(d))
                    .ok_or_else(|| LoadError::InvalidShape {
                        tensor: llama_name.to_owned(),
                        shape: info.ne.clone(),
                        ggml_type: info.ggml_type_name.clone(),
                        detail: "element count overflows u64".into(),
                    })?;
                let expected_logical =
                    numel.checked_mul(elem_bytes as u64).ok_or_else(|| {
                        LoadError::Metadata(format!(
                            "logical byte length overflow for `{llama_name}`"
                        ))
                    })?;
                if decoded.len() as u64 != expected_logical {
                    return Err(LoadError::ByteLengthMismatch {
                        tensor: llama_name.to_owned(),
                        expected: expected_logical,
                        found: decoded.len() as u64,
                    });
                }
                if let Some(heads) = info.permute_heads {
                    let rows = info.ne.get(1).copied().unwrap_or(info.ne[0]);
                    decoded = permute_qk_rows(&decoded, rows, heads)?;
                }
                if let Some(reorder) = info.qwen35_v_reorder {
                    decoded = reorder_qwen35_v_heads(
                        &decoded,
                        &info.ne,
                        elem_bytes,
                        reorder,
                        llama_name,
                    )?;
                }
                pack_logical_to_q8_0(logical_dtype, &decoded, dst, llama_name)?;
            }
            TensorReadMode::PromoteDirectToF32 { source_dtype } => {
                let mut src_total = 0usize;
                for loc in &info.sources {
                    let len = usize::try_from(loc.length).map_err(|_| {
                        LoadError::Metadata(format!(
                            "source chunk length {} overflows usize for `{llama_name}`",
                            loc.length
                        ))
                    })?;
                    src_total = src_total.checked_add(len).ok_or_else(|| {
                        LoadError::Metadata(format!("source byte length overflow for `{llama_name}`"))
                    })?;
                }
                if src_total.checked_mul(2) != Some(dst.len()) {
                    return Err(LoadError::ByteLengthMismatch {
                        tensor: llama_name.to_owned(),
                        expected: (dst.len() / 2) as u64,
                        found: src_total as u64,
                    });
                }
                let mut raw = vec![0u8; src_total];
                read_locations_into(ck, &info.sources, &mut raw, llama_name)?;
                promote_16bit_to_f32(source_dtype, &raw, dst, llama_name)?;
                if let Some(reorder) = info.qwen35_v_reorder {
                    let reordered =
                        reorder_qwen35_v_heads(dst, &info.ne, 4, reorder, llama_name)?;
                    dst.copy_from_slice(&reordered);
                }
            }
            TensorReadMode::PromoteEncodedToF32 {
                component,
                cozy_key,
                logical_dtype,
            } => {
                let decoded = ck
                    .read(component, cozy_key)
                    .map_err(|e| wrap_checkpoint_tensor_err(ck, Some(component), cozy_key, e))?;
                promote_16bit_to_f32(logical_dtype, &decoded, dst, llama_name)?;
                if let Some(reorder) = info.qwen35_v_reorder {
                    let reordered =
                        reorder_qwen35_v_heads(dst, &info.ne, 4, reorder, llama_name)?;
                    dst.copy_from_slice(&reordered);
                }
            }
            TensorReadMode::TranscodeStackedEncodedToQ8_0 {
                component,
                cozy_keys,
                logical_dtype,
            } => {
                let expert_count = cozy_keys.len();
                if expert_count == 0
                    || info.ne.len() != 3
                    || info.ne[2] != expert_count as u64
                    || !dst.len().is_multiple_of(expert_count)
                {
                    return Err(LoadError::InvalidShape {
                        tensor: llama_name.to_owned(),
                        shape: info.ne.clone(),
                        ggml_type: info.ggml_type_name.clone(),
                        detail: format!(
                            "stacked Q8_0 tensor metadata inconsistent with {expert_count} experts and {} bytes",
                            dst.len()
                        ),
                    });
                }
                let expert_nbytes = dst.len() / expert_count;
                let expert_ne = [info.ne[0], info.ne[1]];
                let elem_bytes = logical_dtype_byte_width(logical_dtype).ok_or_else(|| {
                    LoadError::UnsupportedEncoding {
                        tensor: llama_name.to_owned(),
                        detail: format!("cannot pack logical dtype {logical_dtype} to q8_0"),
                    }
                })?;
                let expert_numel = expert_ne[0].checked_mul(expert_ne[1]).ok_or_else(|| {
                    LoadError::InvalidShape {
                        tensor: llama_name.to_owned(),
                        shape: info.ne.clone(),
                        ggml_type: info.ggml_type_name.clone(),
                        detail: "expert element count overflows u64".into(),
                    }
                })?;
                let expected_expert_logical = expert_numel
                    .checked_mul(elem_bytes as u64)
                    .ok_or_else(|| {
                        LoadError::Metadata(format!(
                            "expert logical byte length overflow for `{llama_name}`"
                        ))
                    })?;

                let transcode_one = |cozy_key: &str,
                                     expert_dst: &mut [u8],
                                     allow_inner_parallel: bool|
                 -> Result<()> {
                    let handled = try_transcode_fp8_to_q8_0_inner(
                        ck,
                        component,
                        cozy_key,
                        logical_dtype,
                        &expert_ne,
                        None,
                        allow_inner_parallel,
                        expert_dst,
                    )? || try_transcode_int8_to_q8_0_inner(
                        ck,
                        component,
                        cozy_key,
                        logical_dtype,
                        &expert_ne,
                        None,
                        allow_inner_parallel,
                        expert_dst,
                    )?;
                    if handled {
                        return Ok(());
                    }
                    let decoded = ck.read(component, cozy_key).map_err(|e| {
                        wrap_checkpoint_tensor_err(ck, Some(component), cozy_key, e)
                    })?;
                    if decoded.len() as u64 != expected_expert_logical {
                        return Err(LoadError::ByteLengthMismatch {
                            tensor: llama_name.to_owned(),
                            expected: expected_expert_logical,
                            found: decoded.len() as u64,
                        });
                    }
                    pack_logical_to_q8_0_inner(
                        logical_dtype,
                        &decoded,
                        expert_dst,
                        llama_name,
                        allow_inner_parallel,
                    )
                };

                if expert_nbytes > 0 {
                    let max_threads = std::thread::available_parallelism()
                        .map(|n| n.get())
                        .unwrap_or(1)
                        .min(32);
                    let threads = max_threads.min(expert_count).max(1);
                    if threads <= 1 {
                        for (key, expert_dst) in
                            cozy_keys.iter().zip(dst.chunks_exact_mut(expert_nbytes))
                        {
                            transcode_one(key, expert_dst, true)?;
                        }
                    } else {
                        let experts_per_thread = expert_count.div_ceil(threads);
                        let dst_chunk_bytes = experts_per_thread * expert_nbytes;
                        let first_err: std::sync::Mutex<Option<LoadError>> =
                            std::sync::Mutex::new(None);
                        let failed = std::sync::atomic::AtomicBool::new(false);
                        std::thread::scope(|scope| {
                            for (key_chunk, dst_chunk) in cozy_keys
                                .chunks(experts_per_thread)
                                .zip(dst.chunks_mut(dst_chunk_bytes))
                            {
                                let first_err = &first_err;
                                let failed = &failed;
                                let transcode_one = &transcode_one;
                                scope.spawn(move || {
                                    for (key, expert_dst) in key_chunk
                                        .iter()
                                        .zip(dst_chunk.chunks_exact_mut(expert_nbytes))
                                    {
                                        if failed.load(std::sync::atomic::Ordering::Relaxed) {
                                            break;
                                        }
                                        if let Err(err) = transcode_one(key, expert_dst, false) {
                                            failed.store(true, std::sync::atomic::Ordering::Relaxed);
                                            let mut guard = first_err
                                                .lock()
                                                .unwrap_or_else(|p| p.into_inner());
                                            if guard.is_none() {
                                                *guard = Some(err);
                                            }
                                            break;
                                        }
                                    }
                                });
                            }
                        });
                        if let Some(err) = first_err
                            .into_inner()
                            .unwrap_or_else(|p| p.into_inner())
                        {
                            return Err(err);
                        }
                    }
                }
            }
            TensorReadMode::DecodeStackedEncodedLogical {
                component,
                cozy_keys,
                ..
            } => {
                let expert_count = cozy_keys.len();
                if expert_count == 0
                    || info.ne.len() != 3
                    || info.ne[2] != expert_count as u64
                    || !dst.len().is_multiple_of(expert_count)
                {
                    return Err(LoadError::InvalidShape {
                        tensor: llama_name.to_owned(),
                        shape: info.ne.clone(),
                        ggml_type: info.ggml_type_name.clone(),
                        detail: format!(
                            "stacked logical tensor metadata inconsistent with {expert_count} experts and {} bytes",
                            dst.len()
                        ),
                    });
                }
                let expert_nbytes = dst.len() / expert_count;
                let decode_one = |cozy_key: &str, expert_dst: &mut [u8]| -> Result<()> {
                    let decoded = ck.read(component, cozy_key).map_err(|e| {
                        wrap_checkpoint_tensor_err(ck, Some(component), cozy_key, e)
                    })?;
                    if decoded.len() != expert_nbytes {
                        return Err(LoadError::ByteLengthMismatch {
                            tensor: llama_name.to_owned(),
                            expected: expert_nbytes as u64,
                            found: decoded.len() as u64,
                        });
                    }
                    expert_dst.copy_from_slice(&decoded);
                    Ok(())
                };

                if expert_nbytes > 0 {
                    let max_threads = std::thread::available_parallelism()
                        .map(|n| n.get())
                        .unwrap_or(1)
                        .min(32);
                    let threads = max_threads.min(expert_count).max(1);
                    if threads <= 1 {
                        for (key, expert_dst) in
                            cozy_keys.iter().zip(dst.chunks_exact_mut(expert_nbytes))
                        {
                            decode_one(key, expert_dst)?;
                        }
                    } else {
                        let experts_per_thread = expert_count.div_ceil(threads);
                        let dst_chunk_bytes = experts_per_thread * expert_nbytes;
                        let first_err: std::sync::Mutex<Option<LoadError>> =
                            std::sync::Mutex::new(None);
                        let failed = std::sync::atomic::AtomicBool::new(false);
                        std::thread::scope(|scope| {
                            for (key_chunk, dst_chunk) in cozy_keys
                                .chunks(experts_per_thread)
                                .zip(dst.chunks_mut(dst_chunk_bytes))
                            {
                                let first_err = &first_err;
                                let failed = &failed;
                                let decode_one = &decode_one;
                                scope.spawn(move || {
                                    for (key, expert_dst) in key_chunk
                                        .iter()
                                        .zip(dst_chunk.chunks_exact_mut(expert_nbytes))
                                    {
                                        if failed.load(std::sync::atomic::Ordering::Relaxed) {
                                            break;
                                        }
                                        if let Err(err) = decode_one(key, expert_dst) {
                                            failed.store(true, std::sync::atomic::Ordering::Relaxed);
                                            let mut guard = first_err
                                                .lock()
                                                .unwrap_or_else(|p| p.into_inner());
                                            if guard.is_none() {
                                                *guard = Some(err);
                                            }
                                            break;
                                        }
                                    }
                                });
                            }
                        });
                        if let Some(err) = first_err
                            .into_inner()
                            .unwrap_or_else(|p| p.into_inner())
                        {
                            return Err(err);
                        }
                    }
                }
            }
            TensorReadMode::SyntheticOnesF32 => {
                if !dst.len().is_multiple_of(4) {
                    return Err(LoadError::ByteLengthMismatch {
                        tensor: llama_name.to_owned(),
                        expected: (dst.len() as u64).next_multiple_of(4),
                        found: dst.len() as u64,
                    });
                }
                let one = 1.0f32.to_le_bytes();
                for chunk in dst.as_chunks_mut::<4>().0 {
                    *chunk = one;
                }
            }
            TensorReadMode::SyntheticF32Bits(bits) => {
                if bits.len().checked_mul(4) != Some(dst.len()) {
                    return Err(LoadError::ByteLengthMismatch {
                        tensor: llama_name.to_owned(),
                        expected: (bits.len() as u64).saturating_mul(4),
                        found: dst.len() as u64,
                    });
                }
                for (word, chunk) in bits.iter().zip(dst.as_chunks_mut::<4>().0) {
                    *chunk = word.to_le_bytes();
                }
            }
        }
        match info.f32_transform {
            F32ElementTransform::None => {}
            F32ElementTransform::NegExp => {
                if !dst.len().is_multiple_of(4) {
                    return Err(LoadError::ByteLengthMismatch {
                        tensor: llama_name.to_owned(),
                        expected: (dst.len() as u64).next_multiple_of(4),
                        found: dst.len() as u64,
                    });
                }
                for chunk in dst.as_chunks_mut::<4>().0 {
                    let v = f32::from_le_bytes(*chunk);
                    *chunk = (-v.exp()).to_le_bytes();
                }
            }
            F32ElementTransform::AddOne => {
                if !dst.len().is_multiple_of(4) {
                    return Err(LoadError::ByteLengthMismatch {
                        tensor: llama_name.to_owned(),
                        expected: (dst.len() as u64).next_multiple_of(4),
                        found: dst.len() as u64,
                    });
                }
                for chunk in dst.as_chunks_mut::<4>().0 {
                    let v = f32::from_le_bytes(*chunk);
                    *chunk = (v + 1.0).to_le_bytes();
                }
            }
        }
        Ok(())
    }

    /// Decode a 2D weight tensor into FP32, bake matching PEFT LoRA delta(s) in HF row order,
    /// apply any llama.cpp head permutations / Qwen3.5 V-head reorders, and pack into `dst`.
    fn read_tensor_bytes_baked_lora(
        &self,
        ck: &Checkpoint,
        lora: &crate::lora::LoraOverlay,
        info: &MappedTensor,
        source_key: &str,
        dst: &mut [u8],
    ) -> Result<()> {
        let llama_name = info.llama_name.as_str();
        if info.ne.len() != 2 {
            return Err(LoadError::Metadata(format!(
                "LoRA baking requires a 2D weight tensor for `{llama_name}` (`{source_key}`), got ne={:?}",
                info.ne
            )));
        }
        let cols = info.ne[0];
        let rows = info.ne[1];
        let rows_usize = usize::try_from(rows).map_err(|_| {
            LoadError::Metadata(format!("LoRA tensor rows overflow for `{llama_name}`"))
        })?;
        let cols_usize = usize::try_from(cols).map_err(|_| {
            LoadError::Metadata(format!("LoRA tensor cols overflow for `{llama_name}`"))
        })?;
        let numel = rows_usize.checked_mul(cols_usize).ok_or_else(|| {
            LoadError::Metadata(format!("LoRA tensor element overflow for `{llama_name}`"))
        })?;

        let factors = lora
            .load_factors_for_tensor(source_key, &[rows, cols])
            .map_err(|e| {
                LoadError::Metadata(format!("bake LoRA `{source_key}` -> `{llama_name}`: {e}"))
            })?;

        // Fused multi-threaded row-strip fast path for `fp8.*` / `int8.*` / `int8.convrot`
        // encoded tensors: decodes each L2-hot strip straight to FP32, applies the blocked LoRA
        // delta inline, and packs straight into `dst` without full-tensor intermediate allocations.
        if let Some(ref loaded_factors) = factors
            && let TensorReadMode::DecodeEncodedLogical {
                component,
                cozy_key,
                logical_dtype,
            }
            | TensorReadMode::TranscodeEncodedToQ8_0 {
                component,
                cozy_key,
                logical_dtype,
            }
            | TensorReadMode::PromoteEncodedToF32 {
                component,
                cozy_key,
                logical_dtype,
            } = &info.read_mode
            && try_read_encoded_baked_lora_fused(
                ck,
                component,
                cozy_key,
                logical_dtype,
                info,
                rows_usize,
                cols_usize,
                loaded_factors,
                dst,
            )?
        {
            return Ok(());
        }

        let mut f32_vals: Vec<f32> = match &info.read_mode {
            TensorReadMode::Direct => {
                let mut raw = vec![0u8; dst.len()];
                read_locations_into(ck, &info.sources, &mut raw, llama_name)?;
                decode_ggml_bytes_to_f32(&info.ggml_type_name, &raw, numel, llama_name)?
            }
            TensorReadMode::DecodeEncodedLogical {
                component,
                cozy_key,
                logical_dtype,
            }
            | TensorReadMode::TranscodeEncodedToQ8_0 {
                component,
                cozy_key,
                logical_dtype,
            }
            | TensorReadMode::PromoteEncodedToF32 {
                component,
                cozy_key,
                logical_dtype,
            } => {
                let decoded = ck
                    .read(component, cozy_key)
                    .map_err(|e| wrap_checkpoint_tensor_err(ck, Some(component), cozy_key, e))?;
                decode_logical_dtype_to_f32(logical_dtype, &decoded, numel, llama_name)?
            }
            TensorReadMode::PromoteDirectToF32 { source_dtype } => {
                let mut src_total = 0usize;
                for loc in &info.sources {
                    src_total = src_total
                        .checked_add(usize::try_from(loc.length).map_err(|_| {
                            LoadError::Metadata(format!(
                                "source chunk length overflow for `{llama_name}`"
                            ))
                        })?)
                        .ok_or_else(|| {
                            LoadError::Metadata(format!(
                                "source byte length overflow for `{llama_name}`"
                            ))
                        })?;
                }
                let mut raw = vec![0u8; src_total];
                read_locations_into(ck, &info.sources, &mut raw, llama_name)?;
                decode_logical_dtype_to_f32(source_dtype, &raw, numel, llama_name)?
            }
            TensorReadMode::TranscodeStackedEncodedToQ8_0 { .. }
            | TensorReadMode::DecodeStackedEncodedLogical { .. } => {
                return Err(LoadError::Metadata(format!(
                    "cannot bake LoRA into stacked 3D expert tensor `{llama_name}`"
                )));
            }
            TensorReadMode::SyntheticOnesF32 | TensorReadMode::SyntheticF32Bits(_) => {
                return Err(LoadError::Metadata(format!(
                    "cannot bake LoRA into synthetic tensor `{llama_name}`"
                )));
            }
        };

        if let Some(ref loaded_factors) = factors {
            loaded_factors.apply_row_range(0, rows_usize, &mut f32_vals, true);
        }

        let row_aligned_target =
            info.ggml_type_name != "q8_0" || cols_usize.is_multiple_of(32);

        if info.permute_heads.is_none() && info.qwen35_v_reorder.is_none() {
            return encode_f32_to_ggml_bytes(&info.ggml_type_name, &f32_vals, dst, llama_name);
        }

        if let Some(heads) = info.permute_heads
            && info.qwen35_v_reorder.is_none()
            && row_aligned_target
        {
            encode_f32_to_ggml_bytes(&info.ggml_type_name, &f32_vals, dst, llama_name)?;
            let permuted = permute_qk_rows(dst, rows, heads)?;
            dst.copy_from_slice(&permuted);
            return Ok(());
        }

        if info.permute_heads.is_none()
            && let Some(reorder) = info.qwen35_v_reorder
            && row_aligned_target
        {
            match reorder {
                Qwen35VReorder::Rows { .. } => {
                    encode_f32_to_ggml_bytes(&info.ggml_type_name, &f32_vals, dst, llama_name)?;
                    let row_dst_bytes = dst.len().checked_div(rows_usize).ok_or_else(|| {
                        LoadError::Metadata(format!(
                            "qwen35 row byte width overflow for `{llama_name}`"
                        ))
                    })?;
                    let reordered = reorder_qwen35_v_heads(
                        dst,
                        &[1, rows],
                        row_dst_bytes,
                        reorder,
                        llama_name,
                    )?;
                    dst.copy_from_slice(&reordered);
                    return Ok(());
                }
                Qwen35VReorder::Cols {
                    num_k_heads,
                    num_v_per_k,
                    head_dim,
                } => {
                    if let Some(Some((k_heads, v_per_k, h_dim))) = validate_qwen35_col_reorder(
                        &info.ne,
                        cols_usize,
                        Some((num_k_heads, num_v_per_k, head_dim)),
                    ) {
                        reorder_qwen35_cols_f32_in_place(
                            &mut f32_vals,
                            cols_usize,
                            k_heads,
                            v_per_k,
                            h_dim,
                        );
                        return encode_f32_to_ggml_bytes(
                            &info.ggml_type_name,
                            &f32_vals,
                            dst,
                            llama_name,
                        );
                    }
                }
            }
        }

        // Generic fallback when both `permute_heads` and `qwen35_v_reorder` are set, or when a
        // geometry check defers to the byte-level error path.
        let mut f32_bytes = Vec::with_capacity(f32_vals.len() * 4);
        for &v in &f32_vals {
            f32_bytes.extend_from_slice(&v.to_le_bytes());
        }
        if let Some(heads) = info.permute_heads {
            f32_bytes = permute_qk_rows(&f32_bytes, rows, heads)?;
        }
        if let Some(reorder) = info.qwen35_v_reorder {
            f32_bytes = reorder_qwen35_v_heads(&f32_bytes, &info.ne, 4, reorder, llama_name)?;
        }
        for (dst_f, chunk) in f32_vals.iter_mut().zip(f32_bytes.as_chunks::<4>().0) {
            *dst_f = f32::from_le_bytes(*chunk);
        }

        encode_f32_to_ggml_bytes(&info.ggml_type_name, &f32_vals, dst, llama_name)
    }

    /// Serialize the complete GGUF v3 header plus exact aligned tensor layout metadata
    /// (deduplicating KV keys using last-write-wins semantics matching `gguf_set_val_*` so
    /// `gguf_init_from_file` accepts the resulting `.gguf` file cleanly).
    pub fn encode_gguf_header_and_layout(&self) -> Result<GgufFileLayout> {
        let align = self.alignment()?;

        // Deduplicate KV entries keeping the last value per key at the key's first-seen slot,
        // matching `gguf_set_val_*` overwrite semantics in `build_gguf_context`.
        let mut key_slot: BTreeMap<&str, usize> = BTreeMap::new();
        let mut dedup_kv: Vec<(&str, &GgufValue)> = Vec::with_capacity(self.kv.len());
        for (key, val) in &self.kv {
            if let Some(&slot) = key_slot.get(key.as_str()) {
                dedup_kv[slot].1 = val;
            } else {
                let slot = dedup_kv.len();
                key_slot.insert(key.as_str(), slot);
                dedup_kv.push((key.as_str(), val));
            }
        }

        let kv_count = dedup_kv.len() as u64;
        let mut out = Vec::with_capacity(4096);
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&self.version.to_le_bytes());
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&kv_count.to_le_bytes());

        for (key, val) in dedup_kv {
            write_gguf_string(key, &mut out);
            out.extend_from_slice(&val.wire_tag().to_le_bytes());
            val.write_gguf_payload(&mut out);
        }

        let mut data_offset = 0u64;
        let mut tensor_offsets = Vec::with_capacity(self.tensors.len());
        for t in &self.tensors {
            tensor_offsets.push(data_offset);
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
            data_offset = end
                .checked_next_multiple_of(align)
                .ok_or_else(|| LoadError::Metadata("tensor offset alignment overflow".into()))?;
        }

        let padded = (out.len() as u64)
            .checked_next_multiple_of(align)
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| LoadError::Metadata("GGUF header alignment overflow".into()))?;
        out.resize(padded, 0);
        let expected_total_len = (out.len() as u64)
            .checked_add(data_offset)
            .ok_or_else(|| LoadError::Metadata("GGUF total file length overflow".into()))?;

        Ok(GgufFileLayout {
            header_bytes: out,
            alignment: align,
            kv_count,
            tensor_offsets,
            total_data_bytes: data_offset,
            expected_total_len,
        })
    }

    /// Serialize the in-memory GGUF v3 header (magic, version, KV table, tensor info table,
    /// alignment padding).
    pub fn encode_gguf_header(&self) -> Result<Vec<u8>> {
        self.encode_gguf_header_and_layout().map(|l| l.header_bytes)
    }
}

/// Complete GGUF v3 binary header and aligned data-section layout derived from a
/// [`GgufMetadataPlan`].
#[derive(Clone, Debug)]
pub struct GgufFileLayout {
    pub header_bytes: Vec<u8>,
    pub alignment: u64,
    pub kv_count: u64,
    pub tensor_offsets: Vec<u64>,
    pub total_data_bytes: u64,
    pub expected_total_len: u64,
}

/// Promote contiguous `BF16` or `F16` bytes into `F32` little-endian bytes (`dst.len() == src.len() * 2`).
fn promote_16bit_to_f32(
    source_dtype: &Dtype,
    src: &[u8],
    dst: &mut [u8],
    tensor_name: &str,
) -> Result<()> {
    if !src.len().is_multiple_of(2) || src.len().checked_mul(2) != Some(dst.len()) {
        return Err(LoadError::ByteLengthMismatch {
            tensor: tensor_name.to_owned(),
            expected: (src.len() as u64).saturating_mul(2),
            found: dst.len() as u64,
        });
    }
    match source_dtype {
        Dtype::BF16 => {
            for (in_pair, out_quad) in src.as_chunks::<2>().0.iter().zip(dst.as_chunks_mut::<4>().0) {
                let f = decode::elem::bf16(u16::from_le_bytes(*in_pair));
                *out_quad = f.to_le_bytes();
            }
        }
        Dtype::F16 => {
            for (in_pair, out_quad) in src.as_chunks::<2>().0.iter().zip(dst.as_chunks_mut::<4>().0) {
                let f = decode::elem::f16(u16::from_le_bytes(*in_pair));
                *out_quad = f.to_le_bytes();
            }
        }
        other => {
            return Err(LoadError::UnsupportedEncoding {
                tensor: tensor_name.to_owned(),
                detail: format!("cannot promote dtype {other} to f32 (expected BF16 or F16)"),
            });
        }
    }
    Ok(())
}

/// Pack a single 32-element `f32` block (already sanitized to finite values) into a 34-byte
/// `GGML_TYPE_Q8_0` block (`f16` scale `d` + 32 signed `i8` quantized elements).
#[inline]
fn pack_q8_0_block_f32(vals: &[f32; 32], dst_block: &mut [u8; 34]) {
    let mut amax = 0.0f32;
    for &v in vals {
        let a = v.abs();
        if a > amax {
            amax = a;
        }
    }
    let d = amax / 127.0;
    let id = if d != 0.0 {
        let inv = 1.0 / d;
        if inv.is_finite() { inv } else { 0.0 }
    } else {
        0.0
    };
    dst_block[0..2].copy_from_slice(&crate::mmproj::f32_to_f16(d).to_le_bytes());
    for (q, &v) in dst_block[2..34].iter_mut().zip(vals) {
        *q = (v * id).round().clamp(-127.0, 127.0) as i8 as u8;
    }
}

/// Decode plain logical TensorFS tensor bytes (`F32`, `BF16`, `F16`) into `Vec<f32>`,
/// parallelized across up to `min(available_parallelism, 32)` threads when `numel >= 65_536`.
fn decode_logical_dtype_to_f32(
    dtype: &Dtype,
    raw: &[u8],
    numel: usize,
    llama_name: &str,
) -> Result<Vec<f32>> {
    let max_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(32);
    let threads = if numel >= 65_536 {
        max_threads.min(numel / 65_536).max(1)
    } else {
        1
    };

    match dtype {
        Dtype::F32 => {
            if raw.len() != numel.saturating_mul(4) {
                return Err(LoadError::ByteLengthMismatch {
                    tensor: llama_name.to_owned(),
                    expected: (numel as u64).saturating_mul(4),
                    found: raw.len() as u64,
                });
            }
            if threads <= 1 {
                return Ok(raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&b| f32::from_le_bytes(b))
                    .collect());
            }
            let mut out = vec![0.0f32; numel];
            let elems_per_thread = numel.div_ceil(threads);
            std::thread::scope(|scope| {
                for (src_chunk, dst_chunk) in raw
                    .chunks(elems_per_thread * 4)
                    .zip(out.chunks_mut(elems_per_thread))
                {
                    scope.spawn(move || {
                        for (dst, &b) in dst_chunk.iter_mut().zip(src_chunk.as_chunks::<4>().0) {
                            *dst = f32::from_le_bytes(b);
                        }
                    });
                }
            });
            Ok(out)
        }
        Dtype::BF16 => {
            if raw.len() != numel.saturating_mul(2) {
                return Err(LoadError::ByteLengthMismatch {
                    tensor: llama_name.to_owned(),
                    expected: (numel as u64).saturating_mul(2),
                    found: raw.len() as u64,
                });
            }
            if threads <= 1 {
                return Ok(raw
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&b| decode::elem::bf16(u16::from_le_bytes(b)))
                    .collect());
            }
            let mut out = vec![0.0f32; numel];
            let elems_per_thread = numel.div_ceil(threads);
            std::thread::scope(|scope| {
                for (src_chunk, dst_chunk) in raw
                    .chunks(elems_per_thread * 2)
                    .zip(out.chunks_mut(elems_per_thread))
                {
                    scope.spawn(move || {
                        for (dst, &b) in dst_chunk.iter_mut().zip(src_chunk.as_chunks::<2>().0) {
                            *dst = decode::elem::bf16(u16::from_le_bytes(b));
                        }
                    });
                }
            });
            Ok(out)
        }
        Dtype::F16 => {
            if raw.len() != numel.saturating_mul(2) {
                return Err(LoadError::ByteLengthMismatch {
                    tensor: llama_name.to_owned(),
                    expected: (numel as u64).saturating_mul(2),
                    found: raw.len() as u64,
                });
            }
            if threads <= 1 {
                return Ok(raw
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&b| decode::elem::f16(u16::from_le_bytes(b)))
                    .collect());
            }
            let mut out = vec![0.0f32; numel];
            let elems_per_thread = numel.div_ceil(threads);
            std::thread::scope(|scope| {
                for (src_chunk, dst_chunk) in raw
                    .chunks(elems_per_thread * 2)
                    .zip(out.chunks_mut(elems_per_thread))
                {
                    scope.spawn(move || {
                        for (dst, &b) in dst_chunk.iter_mut().zip(src_chunk.as_chunks::<2>().0) {
                            *dst = decode::elem::f16(u16::from_le_bytes(b));
                        }
                    });
                }
            });
            Ok(out)
        }
        other => Err(LoadError::UnsupportedEncoding {
            tensor: llama_name.to_owned(),
            detail: format!("LoRA baking does not support logical base dtype {other}"),
        }),
    }
}

/// Decode direct ggml tensor bytes (`f32`, `bf16`, `f16`, `q8_0`) into `Vec<f32>`.
fn decode_ggml_bytes_to_f32(
    ggml_type_name: &str,
    raw: &[u8],
    numel: usize,
    llama_name: &str,
) -> Result<Vec<f32>> {
    match ggml_type_name {
        "f32" => decode_logical_dtype_to_f32(&Dtype::F32, raw, numel, llama_name),
        "bf16" => decode_logical_dtype_to_f32(&Dtype::BF16, raw, numel, llama_name),
        "f16" => decode_logical_dtype_to_f32(&Dtype::F16, raw, numel, llama_name),
        "q8_0" => {
            if !numel.is_multiple_of(32) || raw.len() != (numel / 32) * 34 {
                return Err(LoadError::ByteLengthMismatch {
                    tensor: llama_name.to_owned(),
                    expected: ((numel / 32) * 34) as u64,
                    found: raw.len() as u64,
                });
            }
            let num_blocks = numel / 32;
            let max_threads = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
                .min(32);
            let threads = if num_blocks >= 4096 {
                max_threads.min(num_blocks / 1024).max(1)
            } else {
                1
            };
            let decode_blocks = |src_slice: &[u8], dst_slice: &mut [f32]| {
                for (blk, out_blk) in src_slice
                    .as_chunks::<34>()
                    .0
                    .iter()
                    .zip(dst_slice.as_chunks_mut::<32>().0.iter_mut())
                {
                    let d = decode::elem::f16(u16::from_le_bytes([blk[0], blk[1]]));
                    for (dst_v, &q) in out_blk.iter_mut().zip(&blk[2..34]) {
                        *dst_v = f32::from(q as i8) * d;
                    }
                }
            };
            let mut out = vec![0.0f32; numel];
            if threads <= 1 {
                decode_blocks(raw, &mut out);
            } else {
                let blocks_per_thread = num_blocks.div_ceil(threads);
                std::thread::scope(|scope| {
                    for (src_slice, dst_slice) in raw
                        .chunks(blocks_per_thread * 34)
                        .zip(out.chunks_mut(blocks_per_thread * 32))
                    {
                        scope.spawn(move || decode_blocks(src_slice, dst_slice));
                    }
                });
            }
            Ok(out)
        }
        other => Err(LoadError::UnsupportedEncoding {
            tensor: llama_name.to_owned(),
            detail: format!("LoRA baking does not support direct ggml type `{other}`"),
        }),
    }
}

/// Encode an FP32 weight buffer into `dst` in target ggml format (`f32`, `bf16`, `f16`, `q8_0`),
/// parallelized across up to `min(available_parallelism, 32)` threads via `std::thread::scope`.
fn encode_f32_to_ggml_bytes(
    ggml_type_name: &str,
    vals: &[f32],
    dst: &mut [u8],
    llama_name: &str,
) -> Result<()> {
    let max_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(32);

    match ggml_type_name {
        "f32" => {
            if dst.len() != vals.len().saturating_mul(4) {
                return Err(LoadError::ByteLengthMismatch {
                    tensor: llama_name.to_owned(),
                    expected: (vals.len() as u64).saturating_mul(4),
                    found: dst.len() as u64,
                });
            }
            let threads = if vals.len() >= 65_536 {
                max_threads.min(vals.len() / 65_536).max(1)
            } else {
                1
            };
            if threads <= 1 {
                for (slot, &v) in dst.as_chunks_mut::<4>().0.iter_mut().zip(vals.iter()) {
                    *slot = v.to_le_bytes();
                }
            } else {
                let elems_per_thread = vals.len().div_ceil(threads);
                std::thread::scope(|scope| {
                    for (src_chunk, dst_chunk) in vals
                        .chunks(elems_per_thread)
                        .zip(dst.chunks_mut(elems_per_thread * 4))
                    {
                        scope.spawn(move || {
                            for (slot, &v) in
                                dst_chunk.as_chunks_mut::<4>().0.iter_mut().zip(src_chunk.iter())
                            {
                                *slot = v.to_le_bytes();
                            }
                        });
                    }
                });
            }
            Ok(())
        }
        "bf16" => {
            if dst.len() != vals.len().saturating_mul(2) {
                return Err(LoadError::ByteLengthMismatch {
                    tensor: llama_name.to_owned(),
                    expected: (vals.len() as u64).saturating_mul(2),
                    found: dst.len() as u64,
                });
            }
            let threads = if vals.len() >= 65_536 {
                max_threads.min(vals.len() / 65_536).max(1)
            } else {
                1
            };
            if threads <= 1 {
                for (slot, &v) in dst.as_chunks_mut::<2>().0.iter_mut().zip(vals.iter()) {
                    *slot = decode::bf16(v).to_le_bytes();
                }
            } else {
                let elems_per_thread = vals.len().div_ceil(threads);
                std::thread::scope(|scope| {
                    for (src_chunk, dst_chunk) in vals
                        .chunks(elems_per_thread)
                        .zip(dst.chunks_mut(elems_per_thread * 2))
                    {
                        scope.spawn(move || {
                            for (slot, &v) in
                                dst_chunk.as_chunks_mut::<2>().0.iter_mut().zip(src_chunk.iter())
                            {
                                *slot = decode::bf16(v).to_le_bytes();
                            }
                        });
                    }
                });
            }
            Ok(())
        }
        "f16" => {
            if dst.len() != vals.len().saturating_mul(2) {
                return Err(LoadError::ByteLengthMismatch {
                    tensor: llama_name.to_owned(),
                    expected: (vals.len() as u64).saturating_mul(2),
                    found: dst.len() as u64,
                });
            }
            let threads = if vals.len() >= 65_536 {
                max_threads.min(vals.len() / 65_536).max(1)
            } else {
                1
            };
            if threads <= 1 {
                for (slot, &v) in dst.as_chunks_mut::<2>().0.iter_mut().zip(vals.iter()) {
                    *slot = crate::mmproj::f32_to_f16(v).to_le_bytes();
                }
            } else {
                let elems_per_thread = vals.len().div_ceil(threads);
                std::thread::scope(|scope| {
                    for (src_chunk, dst_chunk) in vals
                        .chunks(elems_per_thread)
                        .zip(dst.chunks_mut(elems_per_thread * 2))
                    {
                        scope.spawn(move || {
                            for (slot, &v) in
                                dst_chunk.as_chunks_mut::<2>().0.iter_mut().zip(src_chunk.iter())
                            {
                                *slot = crate::mmproj::f32_to_f16(v).to_le_bytes();
                            }
                        });
                    }
                });
            }
            Ok(())
        }
        "q8_0" => {
            if !vals.len().is_multiple_of(32) || dst.len() != (vals.len() / 32) * 34 {
                return Err(LoadError::ByteLengthMismatch {
                    tensor: llama_name.to_owned(),
                    expected: ((vals.len() / 32) * 34) as u64,
                    found: dst.len() as u64,
                });
            }
            let num_blocks = vals.len() / 32;
            let threads = if num_blocks >= 4096 {
                max_threads.min(num_blocks / 1024).max(1)
            } else {
                1
            };
            let pack_chunk = |src_slice: &[f32], dst_slice: &mut [u8]| {
                for (src_blk, dst_blk) in src_slice
                    .as_chunks::<32>()
                    .0
                    .iter()
                    .zip(dst_slice.as_chunks_mut::<34>().0.iter_mut())
                {
                    let mut clean = [0.0f32; 32];
                    for (c, &v) in clean.iter_mut().zip(src_blk.iter()) {
                        *c = if v.is_finite() { v } else { 0.0 };
                    }
                    pack_q8_0_block_f32(&clean, dst_blk);
                }
            };
            if threads <= 1 {
                pack_chunk(vals, dst);
            } else {
                let blocks_per_thread = num_blocks.div_ceil(threads);
                std::thread::scope(|scope| {
                    for (src_slice, dst_slice) in vals
                        .chunks(blocks_per_thread * 32)
                        .zip(dst.chunks_mut(blocks_per_thread * 34))
                    {
                        scope.spawn(move || pack_chunk(src_slice, dst_slice));
                    }
                });
            }
            Ok(())
        }
        other => Err(LoadError::UnsupportedEncoding {
            tensor: llama_name.to_owned(),
            detail: format!("LoRA baking cannot re-encode to ggml type `{other}`"),
        }),
    }
}

/// Round an `f32` value through `logical_dtype` matching TensorFS `decode::round`.
#[inline]
fn round_logical_f32(logical_dtype: &Dtype, f: f32) -> f32 {
    match logical_dtype {
        Dtype::F32 => f,
        Dtype::BF16 => decode::elem::bf16(decode::bf16(f)),
        Dtype::F16 => decode::elem::f16(crate::mmproj::f32_to_f16(f)),
        _ => f,
    }
}

/// Round an `f32` value through `logical_dtype` matching TensorFS `decode::round`, zeroing any
/// non-finite result identically to `pack_logical_to_q8_0`.
#[inline]
fn round_logical_finite(logical_dtype: &Dtype, f: f32) -> f32 {
    let rounded = round_logical_f32(logical_dtype, f);
    if rounded.is_finite() { rounded } else { 0.0 }
}

/// In-place row-wise Qwen3.5 V-head column permutation `(k, r) -> (r, k)` on an FP32 matrix
/// `[rows, cols]` without allocating a full-matrix bounce buffer.
fn reorder_qwen35_cols_f32_in_place(
    vals: &mut [f32],
    cols: usize,
    k_heads: usize,
    v_per_k: usize,
    h_dim: usize,
) {
    let rows = vals.len() / cols;
    let max_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(32);
    let threads = if vals.len() >= 65_536 {
        max_threads.min(rows).max(1)
    } else {
        1
    };
    let reorder_chunk = |chunk: &mut [f32]| {
        let mut scratch = vec![0.0f32; cols];
        for row in chunk.chunks_exact_mut(cols) {
            for k in 0..k_heads {
                for r in 0..v_per_k {
                    let src_off = (k * v_per_k + r) * h_dim;
                    let dst_off = (r * k_heads + k) * h_dim;
                    scratch[dst_off..dst_off + h_dim]
                        .copy_from_slice(&row[src_off..src_off + h_dim]);
                }
            }
            row.copy_from_slice(&scratch);
        }
    };
    if threads <= 1 {
        reorder_chunk(vals);
    } else {
        let rows_per_thread = rows.div_ceil(threads);
        std::thread::scope(|scope| {
            for chunk in vals.chunks_mut(rows_per_thread * cols) {
                scope.spawn(move || reorder_chunk(chunk));
            }
        });
    }
}

/// Preloaded encoded 2D weight tensor (`fp8.*`, `int8.*`, `int8.convrot`) supporting zero-copy
/// row-strip decoding straight to FP32 for fused LoRA baking.
enum EncodedFastSpec {
    Fp8 {
        mode: Fp8FastMode,
        lut: [f32; 256],
        weight_bytes: Vec<u8>,
        scales: Vec<f32>,
    },
    Int8 {
        mode: Int8FastMode,
        weight_bytes: Vec<u8>,
        scales: Vec<f32>,
    },
}

impl EncodedFastSpec {
    fn try_load(
        ck: &Checkpoint,
        component: &str,
        cozy_key: &str,
        logical_dtype: &Dtype,
        rows: usize,
        cols: usize,
    ) -> Result<Option<Self>> {
        if !matches!(logical_dtype, Dtype::F32 | Dtype::BF16 | Dtype::F16)
            || rows == 0
            || cols == 0
        {
            return Ok(None);
        }
        let Ok(comp) = ck.component(component) else {
            return Ok(None);
        };
        let Some(tensor) = comp.tensors.iter().find(|t| t.key == cozy_key) else {
            return Ok(None);
        };
        if tensor.shape.len() != 2
            || tensor.shape[0] != rows as u64
            || tensor.shape[1] != cols as u64
        {
            return Ok(None);
        }
        let Body::Encoded { encoding, parts } = &tensor.body else {
            return Ok(None);
        };
        let Some(total_elems) = rows.checked_mul(cols) else {
            return Ok(None);
        };

        let Some(wp) = parts.iter().find(|p| p.role == "weight") else {
            return Ok(None);
        };
        let Some(sp) = parts.iter().find(|p| p.role == "scale") else {
            return Ok(None);
        };
        if wp.shape != tensor.shape || wp.length != total_elems as u64 {
            return Ok(None);
        }

        if let Some((mode, expected_scales)) = match encoding.scheme.as_str() {
            "fp8.rowwise" if encoding.params.is_empty() && parts.len() == 2 => {
                Some((Fp8FastMode::Rowwise, rows))
            }
            "fp8.tensorwise"
                if encoding.params.is_empty()
                    && (parts.len() == 2
                        || (parts.len() == 3
                            && parts.iter().any(|p| p.role == "input_scale"))) =>
            {
                Some((Fp8FastMode::Tensorwise, 1))
            }
            "fp8.columnwise" if encoding.params.is_empty() && parts.len() == 2 => {
                Some((Fp8FastMode::Columnwise, cols))
            }
            "fp8.blockwise" if encoding.params.len() == 1 && parts.len() == 2 => {
                let Some(tensorfs::format::Value::List(bs)) = encoding.params.get("block_size")
                else {
                    return Ok(None);
                };
                if bs.len() != 2 {
                    return Ok(None);
                }
                let (Some(tile_r), Some(tile_c)) = (
                    bs[0].as_u64().and_then(|v| usize::try_from(v).ok()),
                    bs[1].as_u64().and_then(|v| usize::try_from(v).ok()),
                ) else {
                    return Ok(None);
                };
                if tile_r == 0 || tile_c == 0 {
                    return Ok(None);
                }
                let scale_rows = rows.div_ceil(tile_r);
                let scale_cols = cols.div_ceil(tile_c);
                let Some(expected) = scale_rows.checked_mul(scale_cols) else {
                    return Ok(None);
                };
                Some((
                    Fp8FastMode::Blockwise {
                        tile_r,
                        tile_c,
                        scale_cols,
                    },
                    expected,
                ))
            }
            _ => None,
        } {
            let weight_dtype_ok = match mode {
                Fp8FastMode::Blockwise { .. } => wp.dtype == Dtype::F8_E4M3,
                _ => matches!(wp.dtype, Dtype::F8_E4M3 | Dtype::F8_E5M2),
            };
            let scale_elem_bytes = match sp.dtype {
                Dtype::F32 => 4usize,
                Dtype::BF16 | Dtype::F16 => 2usize,
                Dtype::F8_E8M0 if matches!(mode, Fp8FastMode::Blockwise { .. }) => 1usize,
                _ => return Ok(None),
            };
            let Some(expected_scale_bytes) = expected_scales.checked_mul(scale_elem_bytes) else {
                return Ok(None);
            };
            if !weight_dtype_ok || sp.length != expected_scale_bytes as u64 {
                return Ok(None);
            }
            let w_loc = wp.at();
            let s_loc = sp.at();
            let mut weight_bytes = vec![0u8; total_elems];
            let mut scale_bytes = vec![0u8; expected_scale_bytes];
            ck.read_targets_host(&mut [
                (&w_loc, weight_bytes.as_mut_slice()),
                (&s_loc, scale_bytes.as_mut_slice()),
            ])
            .map_err(|e| wrap_checkpoint_tensor_err(ck, Some(component), cozy_key, e))?;
            let Some(scales) = decode_scales_f32(&sp.dtype, &scale_bytes) else {
                return Ok(None);
            };
            if scales.len() != expected_scales {
                return Ok(None);
            }
            let lut: [f32; 256] = match wp.dtype {
                Dtype::F8_E4M3 => std::array::from_fn(|i| decode::elem::e4m3(i as u8)),
                Dtype::F8_E5M2 => std::array::from_fn(|i| decode::elem::e5m2(i as u8)),
                _ => unreachable!(),
            };
            return Ok(Some(Self::Fp8 {
                mode,
                lut,
                weight_bytes,
                scales,
            }));
        }

        if let Some((mode, expected_scales)) = match encoding.scheme.as_str() {
            "int8.rowwise" if encoding.params.is_empty() && parts.len() == 2 => {
                Some((Int8FastMode::Rowwise, rows))
            }
            "int8.tensorwise"
                if encoding.params.is_empty()
                    && (parts.len() == 2
                        || (parts.len() == 3
                            && parts.iter().any(|p| p.role == "input_scale"))) =>
            {
                Some((Int8FastMode::Tensorwise, 1))
            }
            "int8.columnwise" if encoding.params.is_empty() && parts.len() == 2 => {
                Some((Int8FastMode::Columnwise, cols))
            }
            "int8.convrot" if encoding.params.len() == 2 && parts.len() == 2 => {
                let rot_ok = matches!(
                    encoding.params.get("rotation"),
                    Some(tensorfs::format::Value::Str(s)) if s == "kron_regular_h4"
                );
                let block = match encoding.params.get("rotation_size") {
                    Some(tensorfs::format::Value::Int(b))
                        if matches!(*b, 4 | 16 | 64 | 256 | 1024 | 4096 | 16384 | 65536) =>
                    {
                        *b as usize
                    }
                    _ => return Ok(None),
                };
                if !rot_ok || !cols.is_multiple_of(block) {
                    return Ok(None);
                }
                let unit = 2.0f32.powi(-(block.trailing_zeros() as i32 / 2));
                Some((Int8FastMode::ConvRot { block, unit }, rows))
            }
            _ => None,
        } {
            if wp.dtype != Dtype::I8
                || !matches!(sp.dtype, Dtype::F32 | Dtype::BF16 | Dtype::F16)
            {
                return Ok(None);
            }
            let scale_elem_bytes = match sp.dtype {
                Dtype::F32 => 4usize,
                Dtype::BF16 | Dtype::F16 => 2usize,
                _ => return Ok(None),
            };
            let Some(expected_scale_bytes) = expected_scales.checked_mul(scale_elem_bytes) else {
                return Ok(None);
            };
            if sp.length != expected_scale_bytes as u64 {
                return Ok(None);
            }
            let w_loc = wp.at();
            let s_loc = sp.at();
            let mut weight_bytes = vec![0u8; total_elems];
            let mut scale_bytes = vec![0u8; expected_scale_bytes];
            ck.read_targets_host(&mut [
                (&w_loc, weight_bytes.as_mut_slice()),
                (&s_loc, scale_bytes.as_mut_slice()),
            ])
            .map_err(|e| wrap_checkpoint_tensor_err(ck, Some(component), cozy_key, e))?;
            let Some(scales) = decode_scales_f32(&sp.dtype, &scale_bytes) else {
                return Ok(None);
            };
            if scales.len() != expected_scales {
                return Ok(None);
            }
            return Ok(Some(Self::Int8 {
                mode,
                weight_bytes,
                scales,
            }));
        }

        Ok(None)
    }

    fn is_convrot(&self) -> bool {
        matches!(
            self,
            Self::Int8 {
                mode: Int8FastMode::ConvRot { .. },
                ..
            }
        )
    }

    fn decode_rows_into_f32(
        &self,
        logical_dtype: &Dtype,
        row_start: usize,
        strip_rows: usize,
        cols: usize,
        out_f32: &mut [f32],
        convrot_scratch: &mut Vec<i32>,
    ) {
        let w_start = row_start * cols;
        let w_end = (row_start + strip_rows) * cols;
        match self {
            Self::Fp8 {
                mode,
                lut,
                weight_bytes,
                scales,
            } => {
                let w_slice = &weight_bytes[w_start..w_end];
                match *mode {
                    Fp8FastMode::Rowwise => {
                        let s_slice = &scales[row_start..row_start + strip_rows];
                        for ((row_w, &row_scale), out_row) in w_slice
                            .chunks_exact(cols)
                            .zip(s_slice.iter())
                            .zip(out_f32.chunks_exact_mut(cols))
                        {
                            for (dst, &code) in out_row.iter_mut().zip(row_w.iter()) {
                                *dst = round_logical_f32(
                                    logical_dtype,
                                    lut[code as usize] * row_scale,
                                );
                            }
                        }
                    }
                    Fp8FastMode::Tensorwise => {
                        let tensor_scale = scales[0];
                        for (row_w, out_row) in w_slice
                            .chunks_exact(cols)
                            .zip(out_f32.chunks_exact_mut(cols))
                        {
                            for (dst, &code) in out_row.iter_mut().zip(row_w.iter()) {
                                *dst = round_logical_f32(
                                    logical_dtype,
                                    lut[code as usize] * tensor_scale,
                                );
                            }
                        }
                    }
                    Fp8FastMode::Columnwise => {
                        for (row_w, out_row) in w_slice
                            .chunks_exact(cols)
                            .zip(out_f32.chunks_exact_mut(cols))
                        {
                            for ((dst, &code), &cs) in
                                out_row.iter_mut().zip(row_w.iter()).zip(scales.iter())
                            {
                                *dst = round_logical_f32(logical_dtype, lut[code as usize] * cs);
                            }
                        }
                    }
                    Fp8FastMode::Blockwise {
                        tile_r,
                        tile_c,
                        scale_cols,
                    } => {
                        for (local_r, (row_w, out_row)) in w_slice
                            .chunks_exact(cols)
                            .zip(out_f32.chunks_exact_mut(cols))
                            .enumerate()
                        {
                            let scale_row =
                                &scales[((row_start + local_r) / tile_r) * scale_cols..];
                            for (c, (dst, &code)) in
                                out_row.iter_mut().zip(row_w.iter()).enumerate()
                            {
                                let sc = scale_row[c / tile_c];
                                *dst = round_logical_f32(logical_dtype, lut[code as usize] * sc);
                            }
                        }
                    }
                }
            }
            Self::Int8 {
                mode,
                weight_bytes,
                scales,
            } => {
                let w_slice = &weight_bytes[w_start..w_end];
                match *mode {
                    Int8FastMode::Rowwise => {
                        let s_slice = &scales[row_start..row_start + strip_rows];
                        for ((row_w, &row_scale), out_row) in w_slice
                            .chunks_exact(cols)
                            .zip(s_slice.iter())
                            .zip(out_f32.chunks_exact_mut(cols))
                        {
                            for (dst, &code) in out_row.iter_mut().zip(row_w.iter()) {
                                *dst = round_logical_f32(
                                    logical_dtype,
                                    f32::from(code as i8) * row_scale,
                                );
                            }
                        }
                    }
                    Int8FastMode::Tensorwise => {
                        let tensor_scale = scales[0];
                        for (row_w, out_row) in w_slice
                            .chunks_exact(cols)
                            .zip(out_f32.chunks_exact_mut(cols))
                        {
                            for (dst, &code) in out_row.iter_mut().zip(row_w.iter()) {
                                *dst = round_logical_f32(
                                    logical_dtype,
                                    f32::from(code as i8) * tensor_scale,
                                );
                            }
                        }
                    }
                    Int8FastMode::Columnwise => {
                        for (row_w, out_row) in w_slice
                            .chunks_exact(cols)
                            .zip(out_f32.chunks_exact_mut(cols))
                        {
                            for ((dst, &code), &cs) in
                                out_row.iter_mut().zip(row_w.iter()).zip(scales.iter())
                            {
                                *dst =
                                    round_logical_f32(logical_dtype, f32::from(code as i8) * cs);
                            }
                        }
                    }
                    Int8FastMode::ConvRot { block, unit } => {
                        if convrot_scratch.len() != cols {
                            convrot_scratch.resize(cols, 0);
                        }
                        let s_slice = &scales[row_start..row_start + strip_rows];
                        for ((row_w, &row_scale), out_row) in w_slice
                            .chunks_exact(cols)
                            .zip(s_slice.iter())
                            .zip(out_f32.chunks_exact_mut(cols))
                        {
                            for (q, &code) in convrot_scratch.iter_mut().zip(row_w.iter()) {
                                *q = i32::from(code as i8);
                            }
                            for h_blk in convrot_scratch.chunks_exact_mut(block) {
                                kron_regular_h4_in_place(h_blk);
                            }
                            for (dst, &y) in out_row.iter_mut().zip(convrot_scratch.iter()) {
                                *dst = round_logical_f32(
                                    logical_dtype,
                                    ((y as f32) * row_scale) * unit,
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Encode one FP32 row (after optional Qwen3.5 column reorder) into `row_dst` in target ggml
/// format (`q8_0`, `bf16`, `f16`, or `f32`).
#[inline]
fn encode_f32_row_to_ggml(
    ggml_type_name: &str,
    row_vals: &[f32],
    row_reordered: &mut Vec<f32>,
    col_reorder: Option<(usize, usize, usize)>,
    row_dst: &mut [u8],
) {
    let src: &[f32] = if let Some((k_heads, v_per_k, h_dim)) = col_reorder {
        row_reordered.resize(row_vals.len(), 0.0);
        for k in 0..k_heads {
            for r in 0..v_per_k {
                let src_off = (k * v_per_k + r) * h_dim;
                let dst_off = (r * k_heads + k) * h_dim;
                row_reordered[dst_off..dst_off + h_dim]
                    .copy_from_slice(&row_vals[src_off..src_off + h_dim]);
            }
        }
        row_reordered.as_slice()
    } else {
        row_vals
    };

    match ggml_type_name {
        "q8_0" => {
            for (src_blk, dst_blk) in src
                .as_chunks::<32>()
                .0
                .iter()
                .zip(row_dst.as_chunks_mut::<34>().0.iter_mut())
            {
                let mut clean = [0.0f32; 32];
                for (c, &v) in clean.iter_mut().zip(src_blk.iter()) {
                    *c = if v.is_finite() { v } else { 0.0 };
                }
                pack_q8_0_block_f32(&clean, dst_blk);
            }
        }
        "bf16" => {
            for (slot, &v) in row_dst.as_chunks_mut::<2>().0.iter_mut().zip(src.iter()) {
                *slot = decode::bf16(v).to_le_bytes();
            }
        }
        "f16" => {
            for (slot, &v) in row_dst.as_chunks_mut::<2>().0.iter_mut().zip(src.iter()) {
                *slot = crate::mmproj::f32_to_f16(v).to_le_bytes();
            }
        }
        "f32" => {
            for (slot, &v) in row_dst.as_chunks_mut::<4>().0.iter_mut().zip(src.iter()) {
                *slot = v.to_le_bytes();
            }
        }
        _ => unreachable!("checked by caller"),
    }
}

/// Fused multi-threaded row-strip fast path for LoRA baking on `fp8.*`, `int8.*`, and
/// `int8.convrot` encoded tensors: each worker decodes an L2-hot strip straight to FP32, bakes
/// the cache-blocked LoRA delta inline (zero nested threads), and packs straight to `dst`.
#[allow(clippy::too_many_arguments)]
fn try_read_encoded_baked_lora_fused(
    ck: &Checkpoint,
    component: &str,
    cozy_key: &str,
    logical_dtype: &Dtype,
    info: &MappedTensor,
    rows: usize,
    cols: usize,
    factors: &crate::lora::LoadedLoraFactors,
    dst: &mut [u8],
) -> Result<bool> {
    if info.permute_heads.is_some() && info.qwen35_v_reorder.is_some() {
        return Ok(false);
    }
    let target = info.ggml_type_name.as_str();
    let row_dst_bytes = match target {
        "q8_0" => {
            if !cols.is_multiple_of(32) {
                return Ok(false);
            }
            let Some(b) = (cols / 32).checked_mul(34) else {
                return Ok(false);
            };
            b
        }
        "bf16" | "f16" => {
            let Some(b) = cols.checked_mul(2) else {
                return Ok(false);
            };
            b
        }
        "f32" => {
            let Some(b) = cols.checked_mul(4) else {
                return Ok(false);
            };
            b
        }
        _ => return Ok(false),
    };
    if rows.checked_mul(row_dst_bytes) != Some(dst.len()) {
        return Ok(false);
    }

    let col_reorder_u64 = match info.qwen35_v_reorder {
        Some(Qwen35VReorder::Cols {
            num_k_heads,
            num_v_per_k,
            head_dim,
        }) => Some((num_k_heads, num_v_per_k, head_dim)),
        _ => None,
    };
    let Some(col_reorder) = validate_qwen35_col_reorder(&info.ne, cols, col_reorder_u64) else {
        return Ok(false);
    };

    let Some(spec) = EncodedFastSpec::try_load(ck, component, cozy_key, logical_dtype, rows, cols)?
    else {
        return Ok(false);
    };

    let numel = rows.saturating_mul(cols);
    let max_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(32);
    let parallel_threshold = if spec.is_convrot() { 8_192 } else { 16_384 };
    let threads = if numel >= parallel_threshold {
        max_threads.min(rows).max(1)
    } else {
        1
    };

    // Keep each worker's FP32 strip L2-hot (~256 KiB) and a multiple of `MR = 4` rows.
    let strip_rows = (65_536 / cols.max(1)).clamp(4, 64).next_multiple_of(4);

    let process_range = |thread_row_start: usize, thread_rows: usize, thread_dst: &mut [u8]| {
        let alloc_rows = strip_rows.min(thread_rows);
        let mut strip_f32 = vec![0.0f32; alloc_rows * cols];
        let mut convrot_scratch = Vec::new();
        let mut row_reordered = Vec::new();

        for local_r in (0..thread_rows).step_by(strip_rows) {
            let cur_rows = strip_rows.min(thread_rows - local_r);
            let abs_row_start = thread_row_start + local_r;
            let strip_buf = &mut strip_f32[..cur_rows * cols];

            spec.decode_rows_into_f32(
                logical_dtype,
                abs_row_start,
                cur_rows,
                cols,
                strip_buf,
                &mut convrot_scratch,
            );
            factors.apply_row_range(abs_row_start, cur_rows, strip_buf, false);

            let dst_off = local_r * row_dst_bytes;
            let dst_strip = &mut thread_dst[dst_off..dst_off + cur_rows * row_dst_bytes];
            for (row_vals, row_dst) in strip_buf
                .chunks_exact(cols)
                .zip(dst_strip.chunks_exact_mut(row_dst_bytes))
            {
                encode_f32_row_to_ggml(target, row_vals, &mut row_reordered, col_reorder, row_dst);
            }
        }
    };

    if threads <= 1 {
        process_range(0, rows, dst);
    } else {
        let rows_per_thread = rows.div_ceil(threads).next_multiple_of(4);
        let dst_chunk_bytes = rows_per_thread * row_dst_bytes;
        std::thread::scope(|scope| {
            for (chunk_idx, dst_chunk) in dst.chunks_mut(dst_chunk_bytes).enumerate() {
                let row_start = chunk_idx * rows_per_thread;
                let chunk_rows = dst_chunk.len() / row_dst_bytes;
                scope.spawn(move || process_range(row_start, chunk_rows, dst_chunk));
            }
        });
    }

    if let Some(heads) = info.permute_heads {
        let permuted = permute_qk_rows(dst, rows as u64, heads)?;
        dst.copy_from_slice(&permuted);
    }
    if let Some(reorder @ Qwen35VReorder::Rows { .. }) = info.qwen35_v_reorder {
        let reordered = reorder_qwen35_v_heads(
            dst,
            &[1, rows as u64],
            row_dst_bytes,
            reorder,
            &info.llama_name,
        )?;
        dst.copy_from_slice(&reordered);
    }

    Ok(true)
}

/// Validate an optional `Qwen35VReorder::Cols` descriptor `(num_k_heads, num_v_per_k, head_dim)`
/// against a 2D matrix width `cols`, returning `Some((k_heads, v_per_k, h_dim))` in `usize` when
/// column reordering should be applied per row before Q8_0 block packing.
fn validate_qwen35_col_reorder(
    ne: &[u64],
    cols: usize,
    col_reorder: Option<(u64, u64, u64)>,
) -> Option<Option<(usize, usize, usize)>> {
    let Some((num_k_heads, num_v_per_k, head_dim)) = col_reorder else {
        return Some(None);
    };
    if ne.len() != 2 {
        return None;
    }
    let k_heads = usize::try_from(num_k_heads).ok()?;
    let v_per_k = usize::try_from(num_v_per_k).ok()?;
    let h_dim = usize::try_from(head_dim).ok()?;
    let total = k_heads.checked_mul(v_per_k)?.checked_mul(h_dim)?;
    if total != cols {
        return None;
    }
    Some(Some((k_heads, v_per_k, h_dim)))
}

/// Pack one L1-resident decoded `row_vals` slice (`len == cols`, multiple of 32) into `row_dst`,
/// applying optional Qwen3.5 V-head column permutation `(k, r) -> (r, k)` before Q8_0 packing.
#[inline]
fn pack_f32_row_to_q8_0(
    row_vals: &[f32],
    row_reordered: &mut Vec<f32>,
    col_reorder: Option<(usize, usize, usize)>,
    row_dst: &mut [u8],
) {
    let packed_src: &[f32] = if let Some((k_heads, v_per_k, h_dim)) = col_reorder {
        row_reordered.resize(row_vals.len(), 0.0);
        for k in 0..k_heads {
            for r in 0..v_per_k {
                let src_off = (k * v_per_k + r) * h_dim;
                let dst_off = (r * k_heads + k) * h_dim;
                row_reordered[dst_off..dst_off + h_dim]
                    .copy_from_slice(&row_vals[src_off..src_off + h_dim]);
            }
        }
        row_reordered.as_slice()
    } else {
        row_vals
    };
    for (src_blk, dst_blk) in packed_src
        .as_chunks::<32>()
        .0
        .iter()
        .zip(row_dst.as_chunks_mut::<34>().0)
    {
        pack_q8_0_block_f32(src_blk, dst_blk);
    }
}

#[derive(Clone, Copy)]
enum Fp8FastMode {
    Rowwise,
    Tensorwise,
    Columnwise,
    Blockwise {
        tile_r: usize,
        tile_c: usize,
        scale_cols: usize,
    },
}

/// Fused multi-threaded fast path for `fp8.rowwise`, `fp8.tensorwise`, `fp8.columnwise`, and
/// `fp8.blockwise` straight into `GGML_TYPE_Q8_0` blocks (including optional Qwen3.5 V-head
/// column reorder), bypassing single-threaded full-tensor `ck.read` allocations while remaining
/// bit-identical to `ck.read` + `reorder_qwen35_v_heads` + `pack_logical_to_q8_0`.
///
/// Returns `Ok(true)` if the fast path handled the tensor, or `Ok(false)` to fall back to the
/// generic `ck.read` + `pack_logical_to_q8_0` path.
fn try_transcode_fp8_to_q8_0(
    ck: &Checkpoint,
    component: &str,
    cozy_key: &str,
    logical_dtype: &Dtype,
    ne: &[u64],
    col_reorder: Option<(u64, u64, u64)>,
    dst: &mut [u8],
) -> Result<bool> {
    try_transcode_fp8_to_q8_0_inner(ck, component, cozy_key, logical_dtype, ne, col_reorder, true, dst)
}

#[allow(clippy::too_many_arguments)]
fn try_transcode_fp8_to_q8_0_inner(
    ck: &Checkpoint,
    component: &str,
    cozy_key: &str,
    logical_dtype: &Dtype,
    ne: &[u64],
    col_reorder: Option<(u64, u64, u64)>,
    allow_parallel: bool,
    dst: &mut [u8],
) -> Result<bool> {
    if !matches!(logical_dtype, Dtype::F32 | Dtype::BF16 | Dtype::F16) || ne.len() < 2 {
        return Ok(false);
    }
    let Ok(tensor) = ck.tensor(component, cozy_key) else {
        return Ok(false);
    };
    let Body::Encoded { encoding, parts } = &tensor.body else {
        return Ok(false);
    };
    let Ok(cols) = usize::try_from(ne[0]) else {
        return Ok(false);
    };
    if cols == 0 || !cols.is_multiple_of(32) {
        return Ok(false);
    }
    let Some(col_reorder_usize) = validate_qwen35_col_reorder(ne, cols, col_reorder) else {
        return Ok(false);
    };
    let Some(rows) = ne[1..].iter().try_fold(1usize, |acc, &d| {
        usize::try_from(d).ok().and_then(|v| acc.checked_mul(v))
    }) else {
        return Ok(false);
    };
    if rows == 0 {
        return Ok(false);
    }

    let (mode, expected_scales) = match encoding.scheme.as_str() {
        "fp8.rowwise" => {
            if !encoding.params.is_empty() || parts.len() != 2 {
                return Ok(false);
            }
            (Fp8FastMode::Rowwise, rows)
        }
        "fp8.tensorwise" => {
            let valid_parts = parts.len() == 2
                || (parts.len() == 3 && parts.iter().any(|p| p.role == "input_scale"));
            if !encoding.params.is_empty() || !valid_parts {
                return Ok(false);
            }
            (Fp8FastMode::Tensorwise, 1)
        }
        "fp8.columnwise" => {
            if !encoding.params.is_empty() || parts.len() != 2 {
                return Ok(false);
            }
            (Fp8FastMode::Columnwise, cols)
        }
        "fp8.blockwise" => {
            if encoding.params.len() != 1 || parts.len() != 2 || ne.len() != 2 {
                return Ok(false);
            }
            let Some(tensorfs::format::Value::List(bs)) = encoding.params.get("block_size") else {
                return Ok(false);
            };
            if bs.len() != 2 {
                return Ok(false);
            }
            let (Some(tile_r), Some(tile_c)) = (
                bs[0].as_u64().and_then(|v| usize::try_from(v).ok()),
                bs[1].as_u64().and_then(|v| usize::try_from(v).ok()),
            ) else {
                return Ok(false);
            };
            if tile_r == 0 || tile_c == 0 {
                return Ok(false);
            }
            let scale_rows = rows.div_ceil(tile_r);
            let scale_cols = cols.div_ceil(tile_c);
            let Some(expected) = scale_rows.checked_mul(scale_cols) else {
                return Ok(false);
            };
            (
                Fp8FastMode::Blockwise {
                    tile_r,
                    tile_c,
                    scale_cols,
                },
                expected,
            )
        }
        _ => return Ok(false),
    };

    let Some(wp) = parts.iter().find(|p| p.role == "weight") else {
        return Ok(false);
    };
    let Some(sp) = parts.iter().find(|p| p.role == "scale") else {
        return Ok(false);
    };
    let weight_dtype_ok = match mode {
        Fp8FastMode::Blockwise { .. } => wp.dtype == Dtype::F8_E4M3,
        _ => matches!(wp.dtype, Dtype::F8_E4M3 | Dtype::F8_E5M2),
    };
    let scale_elem_bytes = match sp.dtype {
        Dtype::F32 => 4usize,
        Dtype::BF16 | Dtype::F16 => 2usize,
        Dtype::F8_E8M0 if matches!(mode, Fp8FastMode::Blockwise { .. }) => 1usize,
        _ => return Ok(false),
    };
    if wp.shape != tensor.shape || !weight_dtype_ok {
        return Ok(false);
    }

    let Some(total_elems) = rows.checked_mul(cols) else {
        return Ok(false);
    };
    if wp.length != total_elems as u64 {
        return Ok(false);
    }
    let Some(expected_scale_bytes) = expected_scales.checked_mul(scale_elem_bytes) else {
        return Ok(false);
    };
    if sp.length != expected_scale_bytes as u64 {
        return Ok(false);
    }
    let blocks_per_row = cols / 32;
    let Some(row_dst_bytes) = blocks_per_row.checked_mul(34) else {
        return Ok(false);
    };
    let Some(expected_dst_bytes) = rows.checked_mul(row_dst_bytes) else {
        return Ok(false);
    };
    if dst.len() != expected_dst_bytes {
        return Ok(false);
    }

    let w_loc = wp.at();
    let s_loc = sp.at();
    let mut weight_bytes = vec![0u8; total_elems];
    let mut scale_bytes = vec![0u8; expected_scale_bytes];
    ck.read_targets_host(&mut [
        (&w_loc, weight_bytes.as_mut_slice()),
        (&s_loc, scale_bytes.as_mut_slice()),
    ])
    .map_err(|e| wrap_checkpoint_tensor_err(ck, Some(component), cozy_key, e))?;

    let Some(scales) = decode_scales_f32(&sp.dtype, &scale_bytes) else {
        return Ok(false);
    };
    if scales.len() != expected_scales {
        return Ok(false);
    }

    let lut: [f32; 256] = match wp.dtype {
        Dtype::F8_E4M3 => std::array::from_fn(|i| decode::elem::e4m3(i as u8)),
        Dtype::F8_E5M2 => std::array::from_fn(|i| decode::elem::e5m2(i as u8)),
        _ => unreachable!(),
    };

    let pack_rows = |row_start: usize, w_slice: &[u8], s_slice: &[f32], d_slice: &mut [u8]| {
        let mut row_vals = if col_reorder_usize.is_some() {
            vec![0.0f32; cols]
        } else {
            Vec::new()
        };
        let mut row_reordered = Vec::new();
        match mode {
            Fp8FastMode::Rowwise => {
                for ((row_w, &row_scale), row_dst) in w_slice
                    .chunks_exact(cols)
                    .zip(s_slice.iter())
                    .zip(d_slice.chunks_exact_mut(row_dst_bytes))
                {
                    if col_reorder_usize.is_some() {
                        for (v, &code) in row_vals.iter_mut().zip(row_w.iter()) {
                            *v = round_logical_finite(logical_dtype, lut[code as usize] * row_scale);
                        }
                        pack_f32_row_to_q8_0(
                            &row_vals,
                            &mut row_reordered,
                            col_reorder_usize,
                            row_dst,
                        );
                    } else {
                        for (src_blk, dst_blk) in row_w
                            .as_chunks::<32>()
                            .0
                            .iter()
                            .zip(row_dst.as_chunks_mut::<34>().0)
                        {
                            let mut vals = [0.0f32; 32];
                            for (v, &code) in vals.iter_mut().zip(src_blk.iter()) {
                                *v = round_logical_finite(
                                    logical_dtype,
                                    lut[code as usize] * row_scale,
                                );
                            }
                            pack_q8_0_block_f32(&vals, dst_blk);
                        }
                    }
                }
            }
            Fp8FastMode::Tensorwise => {
                let tensor_scale = s_slice[0];
                for (row_w, row_dst) in w_slice
                    .chunks_exact(cols)
                    .zip(d_slice.chunks_exact_mut(row_dst_bytes))
                {
                    if col_reorder_usize.is_some() {
                        for (v, &code) in row_vals.iter_mut().zip(row_w.iter()) {
                            *v = round_logical_finite(
                                logical_dtype,
                                lut[code as usize] * tensor_scale,
                            );
                        }
                        pack_f32_row_to_q8_0(
                            &row_vals,
                            &mut row_reordered,
                            col_reorder_usize,
                            row_dst,
                        );
                    } else {
                        for (src_blk, dst_blk) in row_w
                            .as_chunks::<32>()
                            .0
                            .iter()
                            .zip(row_dst.as_chunks_mut::<34>().0)
                        {
                            let mut vals = [0.0f32; 32];
                            for (v, &code) in vals.iter_mut().zip(src_blk.iter()) {
                                *v = round_logical_finite(
                                    logical_dtype,
                                    lut[code as usize] * tensor_scale,
                                );
                            }
                            pack_q8_0_block_f32(&vals, dst_blk);
                        }
                    }
                }
            }
            Fp8FastMode::Columnwise => {
                for (row_w, row_dst) in w_slice
                    .chunks_exact(cols)
                    .zip(d_slice.chunks_exact_mut(row_dst_bytes))
                {
                    if col_reorder_usize.is_some() {
                        for ((v, &code), &cs) in
                            row_vals.iter_mut().zip(row_w.iter()).zip(s_slice.iter())
                        {
                            *v = round_logical_finite(logical_dtype, lut[code as usize] * cs);
                        }
                        pack_f32_row_to_q8_0(
                            &row_vals,
                            &mut row_reordered,
                            col_reorder_usize,
                            row_dst,
                        );
                    } else {
                        for ((src_blk, col_scales), dst_blk) in row_w
                            .as_chunks::<32>()
                            .0
                            .iter()
                            .zip(s_slice.as_chunks::<32>().0.iter())
                            .zip(row_dst.as_chunks_mut::<34>().0)
                        {
                            let mut vals = [0.0f32; 32];
                            for ((v, &code), &cs) in vals
                                .iter_mut()
                                .zip(src_blk.iter())
                                .zip(col_scales.iter())
                            {
                                *v = round_logical_finite(logical_dtype, lut[code as usize] * cs);
                            }
                            pack_q8_0_block_f32(&vals, dst_blk);
                        }
                    }
                }
            }
            Fp8FastMode::Blockwise {
                tile_r,
                tile_c,
                scale_cols,
            } => {
                for (local_r, (row_w, row_dst)) in w_slice
                    .chunks_exact(cols)
                    .zip(d_slice.chunks_exact_mut(row_dst_bytes))
                    .enumerate()
                {
                    let scale_row = &s_slice[((row_start + local_r) / tile_r) * scale_cols..];
                    if col_reorder_usize.is_some() {
                        for (c, (v, &code)) in row_vals.iter_mut().zip(row_w.iter()).enumerate() {
                            let sc = scale_row[c / tile_c];
                            *v = round_logical_finite(logical_dtype, lut[code as usize] * sc);
                        }
                        pack_f32_row_to_q8_0(
                            &row_vals,
                            &mut row_reordered,
                            col_reorder_usize,
                            row_dst,
                        );
                    } else {
                        for (blk_idx, (src_blk, dst_blk)) in row_w
                            .as_chunks::<32>()
                            .0
                            .iter()
                            .zip(row_dst.as_chunks_mut::<34>().0)
                            .enumerate()
                        {
                            let col_base = blk_idx * 32;
                            let mut vals = [0.0f32; 32];
                            if tile_c >= 32 && (col_base / tile_c) == ((col_base + 31) / tile_c) {
                                let sc = scale_row[col_base / tile_c];
                                for (v, &code) in vals.iter_mut().zip(src_blk.iter()) {
                                    *v = round_logical_finite(
                                        logical_dtype,
                                        lut[code as usize] * sc,
                                    );
                                }
                            } else {
                                for (k, (v, &code)) in vals.iter_mut().zip(src_blk.iter()).enumerate()
                                {
                                    let sc = scale_row[(col_base + k) / tile_c];
                                    *v = round_logical_finite(
                                        logical_dtype,
                                        lut[code as usize] * sc,
                                    );
                                }
                            }
                            pack_q8_0_block_f32(&vals, dst_blk);
                        }
                    }
                }
            }
        }
    };

    let total_blocks = rows.saturating_mul(blocks_per_row);
    let max_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(32);
    let threads = if allow_parallel && total_blocks >= 4096 {
        max_threads.min(rows).max(1)
    } else {
        1
    };

    if threads <= 1 {
        pack_rows(0, &weight_bytes, &scales, dst);
    } else {
        let rows_per_chunk = rows.div_ceil(threads);
        let w_chunk_bytes = rows_per_chunk * cols;
        let d_chunk_bytes = rows_per_chunk * row_dst_bytes;
        let scales_ref = &scales;
        std::thread::scope(|scope| match mode {
            Fp8FastMode::Rowwise => {
                for (chunk_idx, ((w_chunk, s_chunk), d_chunk)) in weight_bytes
                    .chunks(w_chunk_bytes)
                    .zip(scales_ref.chunks(rows_per_chunk))
                    .zip(dst.chunks_mut(d_chunk_bytes))
                    .enumerate()
                {
                    let row_start = chunk_idx * rows_per_chunk;
                    scope.spawn(move || pack_rows(row_start, w_chunk, s_chunk, d_chunk));
                }
            }
            Fp8FastMode::Tensorwise | Fp8FastMode::Columnwise | Fp8FastMode::Blockwise { .. } => {
                for (chunk_idx, (w_chunk, d_chunk)) in weight_bytes
                    .chunks(w_chunk_bytes)
                    .zip(dst.chunks_mut(d_chunk_bytes))
                    .enumerate()
                {
                    let row_start = chunk_idx * rows_per_chunk;
                    scope.spawn(move || pack_rows(row_start, w_chunk, scales_ref, d_chunk));
                }
            }
        });
    }

    Ok(true)
}

#[cfg(test)]
fn try_transcode_fp8_rowwise_to_q8_0(
    ck: &Checkpoint,
    component: &str,
    cozy_key: &str,
    logical_dtype: &Dtype,
    ne: &[u64],
    dst: &mut [u8],
) -> Result<bool> {
    try_transcode_fp8_to_q8_0(ck, component, cozy_key, logical_dtype, ne, None, dst)
}

#[inline]
fn decode_e8m0(b: u8) -> f32 {
    match b {
        255 => f32::NAN,
        0 => f32::from_bits(1 << 22),
        _ => f32::from_bits((b as u32) << 23),
    }
}

#[inline]
fn decode_scales_f32(dtype: &Dtype, scale_bytes: &[u8]) -> Option<Vec<f32>> {
    match dtype {
        Dtype::F32 => Some(
            scale_bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect(),
        ),
        Dtype::BF16 => Some(
            scale_bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| decode::elem::bf16(u16::from_le_bytes(*b)))
                .collect(),
        ),
        Dtype::F16 => Some(
            scale_bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| decode::elem::f16(u16::from_le_bytes(*b)))
                .collect(),
        ),
        Dtype::F8_E8M0 => Some(scale_bytes.iter().copied().map(decode_e8m0).collect()),
        _ => None,
    }
}

/// Exact in-place Kronecker regular `H_4` Hadamard transform (`kron_regular_h4` in
/// `tensorfs_tools::format::decode::plan`), operating on a single `rotation_size`-element `i32` block.
#[inline]
fn kron_regular_h4_in_place(x: &mut [i32]) {
    let mut stride = 1usize;
    while stride < x.len() {
        let step = stride * 4;
        let mut group = 0usize;
        while group < x.len() {
            for offset in 0..stride {
                let base = group + offset;
                let q0 = x[base];
                let q1 = x[base + stride];
                let q2 = x[base + 2 * stride];
                let q3 = x[base + 3 * stride];
                let sum = q0 + q1 + q2 + q3;
                x[base] = sum - 2 * q3;
                x[base + stride] = sum - 2 * q2;
                x[base + 2 * stride] = sum - 2 * q1;
                x[base + 3 * stride] = sum - 2 * q0;
            }
            group += step;
        }
        stride = step;
    }
}

#[derive(Clone, Copy)]
enum Int8FastMode {
    Rowwise,
    Tensorwise,
    Columnwise,
    ConvRot { block: usize, unit: f32 },
}

/// Fused multi-threaded fast path for `int8.rowwise`, `int8.tensorwise`, `int8.columnwise`, and
/// `int8.convrot` (`I8` weights + `F32` / `BF16` / `F16` scales) straight into `GGML_TYPE_Q8_0`
/// blocks (including optional Qwen3.5 V-head column reorder), bypassing single-threaded full-tensor
/// `ck.read` allocations while remaining bit-identical to `ck.read` + `reorder_qwen35_v_heads` +
/// `pack_logical_to_q8_0`.
fn try_transcode_int8_to_q8_0(
    ck: &Checkpoint,
    component: &str,
    cozy_key: &str,
    logical_dtype: &Dtype,
    ne: &[u64],
    col_reorder: Option<(u64, u64, u64)>,
    dst: &mut [u8],
) -> Result<bool> {
    try_transcode_int8_to_q8_0_inner(ck, component, cozy_key, logical_dtype, ne, col_reorder, true, dst)
}

#[allow(clippy::too_many_arguments)]
fn try_transcode_int8_to_q8_0_inner(
    ck: &Checkpoint,
    component: &str,
    cozy_key: &str,
    logical_dtype: &Dtype,
    ne: &[u64],
    col_reorder: Option<(u64, u64, u64)>,
    allow_parallel: bool,
    dst: &mut [u8],
) -> Result<bool> {
    if !matches!(logical_dtype, Dtype::F32 | Dtype::BF16 | Dtype::F16) || ne.len() < 2 {
        return Ok(false);
    }
    let Ok(tensor) = ck.tensor(component, cozy_key) else {
        return Ok(false);
    };
    let Body::Encoded { encoding, parts } = &tensor.body else {
        return Ok(false);
    };

    let Ok(cols) = usize::try_from(ne[0]) else {
        return Ok(false);
    };
    if cols == 0 || !cols.is_multiple_of(32) {
        return Ok(false);
    }
    let Some(col_reorder_usize) = validate_qwen35_col_reorder(ne, cols, col_reorder) else {
        return Ok(false);
    };
    let Some(rows) = ne[1..].iter().try_fold(1usize, |acc, &d| {
        usize::try_from(d).ok().and_then(|v| acc.checked_mul(v))
    }) else {
        return Ok(false);
    };
    if rows == 0 {
        return Ok(false);
    }

    let (mode, expected_scales) = match encoding.scheme.as_str() {
        "int8.rowwise" => {
            if !encoding.params.is_empty() || parts.len() != 2 {
                return Ok(false);
            }
            (Int8FastMode::Rowwise, rows)
        }
        "int8.tensorwise" => {
            let valid_parts = parts.len() == 2
                || (parts.len() == 3 && parts.iter().any(|p| p.role == "input_scale"));
            if !encoding.params.is_empty() || !valid_parts {
                return Ok(false);
            }
            (Int8FastMode::Tensorwise, 1)
        }
        "int8.columnwise" => {
            if !encoding.params.is_empty() || parts.len() != 2 {
                return Ok(false);
            }
            (Int8FastMode::Columnwise, cols)
        }
        "int8.convrot" => {
            if encoding.params.len() != 2 || parts.len() != 2 {
                return Ok(false);
            }
            let rot_ok = matches!(
                encoding.params.get("rotation"),
                Some(tensorfs::format::Value::Str(s)) if s == "kron_regular_h4"
            );
            let block = match encoding.params.get("rotation_size") {
                Some(tensorfs::format::Value::Int(b))
                    if matches!(*b, 4 | 16 | 64 | 256 | 1024 | 4096 | 16384 | 65536) =>
                {
                    *b as usize
                }
                _ => return Ok(false),
            };
            if !rot_ok || !cols.is_multiple_of(block) {
                return Ok(false);
            }
            let unit = 2.0f32.powi(-(block.trailing_zeros() as i32 / 2));
            (Int8FastMode::ConvRot { block, unit }, rows)
        }
        _ => return Ok(false),
    };

    let Some(wp) = parts.iter().find(|p| p.role == "weight") else {
        return Ok(false);
    };
    let Some(sp) = parts.iter().find(|p| p.role == "scale") else {
        return Ok(false);
    };
    if wp.shape != tensor.shape
        || wp.dtype != Dtype::I8
        || !matches!(sp.dtype, Dtype::F32 | Dtype::BF16 | Dtype::F16)
    {
        return Ok(false);
    }

    let Some(total_elems) = rows.checked_mul(cols) else {
        return Ok(false);
    };
    if wp.length != total_elems as u64 {
        return Ok(false);
    }
    let scale_elem_bytes = match sp.dtype {
        Dtype::F32 => 4usize,
        Dtype::BF16 | Dtype::F16 => 2usize,
        _ => return Ok(false),
    };
    let Some(expected_scale_bytes) = expected_scales.checked_mul(scale_elem_bytes) else {
        return Ok(false);
    };
    if sp.length != expected_scale_bytes as u64 {
        return Ok(false);
    }
    let blocks_per_row = cols / 32;
    let Some(row_dst_bytes) = blocks_per_row.checked_mul(34) else {
        return Ok(false);
    };
    let Some(expected_dst_bytes) = rows.checked_mul(row_dst_bytes) else {
        return Ok(false);
    };
    if dst.len() != expected_dst_bytes {
        return Ok(false);
    }

    let w_loc = wp.at();
    let s_loc = sp.at();
    let mut weight_bytes = vec![0u8; total_elems];
    let mut scale_bytes = vec![0u8; expected_scale_bytes];
    ck.read_targets_host(&mut [
        (&w_loc, weight_bytes.as_mut_slice()),
        (&s_loc, scale_bytes.as_mut_slice()),
    ])
    .map_err(|e| wrap_checkpoint_tensor_err(ck, Some(component), cozy_key, e))?;

    let Some(scales) = decode_scales_f32(&sp.dtype, &scale_bytes) else {
        return Ok(false);
    };
    if scales.len() != expected_scales {
        return Ok(false);
    }

    let pack_rows = |w_slice: &[u8], s_slice: &[f32], d_slice: &mut [u8]| {
        let mut row_vals = if col_reorder_usize.is_some() {
            vec![0.0f32; cols]
        } else {
            Vec::new()
        };
        let mut row_reordered = Vec::new();
        match mode {
            Int8FastMode::Rowwise => {
                for ((row_w, &row_scale), row_dst) in w_slice
                    .chunks_exact(cols)
                    .zip(s_slice.iter())
                    .zip(d_slice.chunks_exact_mut(row_dst_bytes))
                {
                    if col_reorder_usize.is_some() {
                        for (v, &code) in row_vals.iter_mut().zip(row_w.iter()) {
                            *v = round_logical_finite(
                                logical_dtype,
                                f32::from(code as i8) * row_scale,
                            );
                        }
                        pack_f32_row_to_q8_0(
                            &row_vals,
                            &mut row_reordered,
                            col_reorder_usize,
                            row_dst,
                        );
                    } else {
                        for (src_blk, dst_blk) in row_w
                            .as_chunks::<32>()
                            .0
                            .iter()
                            .zip(row_dst.as_chunks_mut::<34>().0)
                        {
                            let mut vals = [0.0f32; 32];
                            for (v, &code) in vals.iter_mut().zip(src_blk.iter()) {
                                *v = round_logical_finite(
                                    logical_dtype,
                                    f32::from(code as i8) * row_scale,
                                );
                            }
                            pack_q8_0_block_f32(&vals, dst_blk);
                        }
                    }
                }
            }
            Int8FastMode::Tensorwise => {
                let tensor_scale = s_slice[0];
                for (row_w, row_dst) in w_slice
                    .chunks_exact(cols)
                    .zip(d_slice.chunks_exact_mut(row_dst_bytes))
                {
                    if col_reorder_usize.is_some() {
                        for (v, &code) in row_vals.iter_mut().zip(row_w.iter()) {
                            *v = round_logical_finite(
                                logical_dtype,
                                f32::from(code as i8) * tensor_scale,
                            );
                        }
                        pack_f32_row_to_q8_0(
                            &row_vals,
                            &mut row_reordered,
                            col_reorder_usize,
                            row_dst,
                        );
                    } else {
                        for (src_blk, dst_blk) in row_w
                            .as_chunks::<32>()
                            .0
                            .iter()
                            .zip(row_dst.as_chunks_mut::<34>().0)
                        {
                            let mut vals = [0.0f32; 32];
                            for (v, &code) in vals.iter_mut().zip(src_blk.iter()) {
                                *v = round_logical_finite(
                                    logical_dtype,
                                    f32::from(code as i8) * tensor_scale,
                                );
                            }
                            pack_q8_0_block_f32(&vals, dst_blk);
                        }
                    }
                }
            }
            Int8FastMode::Columnwise => {
                for (row_w, row_dst) in w_slice
                    .chunks_exact(cols)
                    .zip(d_slice.chunks_exact_mut(row_dst_bytes))
                {
                    if col_reorder_usize.is_some() {
                        for ((v, &code), &cs) in
                            row_vals.iter_mut().zip(row_w.iter()).zip(s_slice.iter())
                        {
                            *v = round_logical_finite(logical_dtype, f32::from(code as i8) * cs);
                        }
                        pack_f32_row_to_q8_0(
                            &row_vals,
                            &mut row_reordered,
                            col_reorder_usize,
                            row_dst,
                        );
                    } else {
                        for ((src_blk, col_scales), dst_blk) in row_w
                            .as_chunks::<32>()
                            .0
                            .iter()
                            .zip(s_slice.as_chunks::<32>().0.iter())
                            .zip(row_dst.as_chunks_mut::<34>().0)
                        {
                            let mut vals = [0.0f32; 32];
                            for ((v, &code), &cs) in vals
                                .iter_mut()
                                .zip(src_blk.iter())
                                .zip(col_scales.iter())
                            {
                                *v = round_logical_finite(logical_dtype, f32::from(code as i8) * cs);
                            }
                            pack_q8_0_block_f32(&vals, dst_blk);
                        }
                    }
                }
            }
            Int8FastMode::ConvRot { block, unit } => {
                let mut row_q = vec![0i32; cols];
                for ((row_w, &row_scale), row_dst) in w_slice
                    .chunks_exact(cols)
                    .zip(s_slice.iter())
                    .zip(d_slice.chunks_exact_mut(row_dst_bytes))
                {
                    for (q, &code) in row_q.iter_mut().zip(row_w.iter()) {
                        *q = i32::from(code as i8);
                    }
                    for h_blk in row_q.chunks_exact_mut(block) {
                        kron_regular_h4_in_place(h_blk);
                    }
                    if col_reorder_usize.is_some() {
                        for (v, &y) in row_vals.iter_mut().zip(row_q.iter()) {
                            *v = round_logical_finite(
                                logical_dtype,
                                ((y as f32) * row_scale) * unit,
                            );
                        }
                        pack_f32_row_to_q8_0(
                            &row_vals,
                            &mut row_reordered,
                            col_reorder_usize,
                            row_dst,
                        );
                    } else {
                        for (src_blk, dst_blk) in row_q
                            .as_chunks::<32>()
                            .0
                            .iter()
                            .zip(row_dst.as_chunks_mut::<34>().0)
                        {
                            let mut vals = [0.0f32; 32];
                            for (v, &y) in vals.iter_mut().zip(src_blk.iter()) {
                                *v = round_logical_finite(
                                    logical_dtype,
                                    ((y as f32) * row_scale) * unit,
                                );
                            }
                            pack_q8_0_block_f32(&vals, dst_blk);
                        }
                    }
                }
            }
        }
    };

    let total_blocks = rows.saturating_mul(blocks_per_row);
    let max_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(32);
    let parallel_threshold = match mode {
        Int8FastMode::ConvRot { .. } => 1024,
        _ => 4096,
    };
    let threads = if allow_parallel && total_blocks >= parallel_threshold {
        max_threads.min(rows).max(1)
    } else {
        1
    };

    if threads <= 1 {
        pack_rows(&weight_bytes, &scales, dst);
    } else {
        let rows_per_chunk = rows.div_ceil(threads);
        let w_chunk_bytes = rows_per_chunk * cols;
        let d_chunk_bytes = rows_per_chunk * row_dst_bytes;
        let scales_ref = &scales;
        std::thread::scope(|scope| {
            match mode {
                Int8FastMode::Rowwise | Int8FastMode::ConvRot { .. } => {
                    for ((w_chunk, s_chunk), d_chunk) in weight_bytes
                        .chunks(w_chunk_bytes)
                        .zip(scales_ref.chunks(rows_per_chunk))
                        .zip(dst.chunks_mut(d_chunk_bytes))
                    {
                        scope.spawn(move || pack_rows(w_chunk, s_chunk, d_chunk));
                    }
                }
                Int8FastMode::Tensorwise | Int8FastMode::Columnwise => {
                    for (w_chunk, d_chunk) in weight_bytes
                        .chunks(w_chunk_bytes)
                        .zip(dst.chunks_mut(d_chunk_bytes))
                    {
                        scope.spawn(move || pack_rows(w_chunk, scales_ref, d_chunk));
                    }
                }
            }
        });
    }

    Ok(true)
}

fn pack_logical_chunk_to_q8_0(
    logical_dtype: &Dtype,
    chunk_bytes: usize,
    logical_bytes: &[u8],
    dst: &mut [u8],
) {
    for (src_block, dst_block) in logical_bytes
        .chunks_exact(chunk_bytes)
        .zip(dst.as_chunks_mut::<34>().0)
    {
        let mut vals = [0.0f32; 32];
        match logical_dtype {
            Dtype::F32 => {
                for (v, raw) in vals.iter_mut().zip(src_block.as_chunks::<4>().0) {
                    let f = f32::from_le_bytes(*raw);
                    *v = if f.is_finite() { f } else { 0.0 };
                }
            }
            Dtype::BF16 => {
                for (v, raw) in vals.iter_mut().zip(src_block.as_chunks::<2>().0) {
                    let f = decode::elem::bf16(u16::from_le_bytes(*raw));
                    *v = if f.is_finite() { f } else { 0.0 };
                }
            }
            Dtype::F16 => {
                for (v, raw) in vals.iter_mut().zip(src_block.as_chunks::<2>().0) {
                    let f = decode::elem::f16(u16::from_le_bytes(*raw));
                    *v = if f.is_finite() { f } else { 0.0 };
                }
            }
            _ => unreachable!("checked by logical_dtype_byte_width"),
        }
        pack_q8_0_block_f32(&vals, dst_block);
    }
}

/// Pack contiguous decoded logical tensor bytes (`F32`, `F16`, or `BF16`) into 34-byte
/// `GGML_TYPE_Q8_0` blocks (`f16` scale `d` + 32 signed `i8` quantized elements).
pub fn pack_logical_to_q8_0(
    logical_dtype: &Dtype,
    logical_bytes: &[u8],
    dst: &mut [u8],
    tensor_name: &str,
) -> Result<()> {
    pack_logical_to_q8_0_inner(logical_dtype, logical_bytes, dst, tensor_name, true)
}

fn pack_logical_to_q8_0_inner(
    logical_dtype: &Dtype,
    logical_bytes: &[u8],
    dst: &mut [u8],
    tensor_name: &str,
    allow_parallel: bool,
) -> Result<()> {
    let elem_bytes = logical_dtype_byte_width(logical_dtype).ok_or_else(|| {
        LoadError::UnsupportedEncoding {
            tensor: tensor_name.to_owned(),
            detail: format!("cannot pack logical dtype {logical_dtype} to q8_0"),
        }
    })?;
    let chunk_bytes = 32 * elem_bytes;
    if !logical_bytes.len().is_multiple_of(chunk_bytes) {
        return Err(LoadError::ByteLengthMismatch {
            tensor: tensor_name.to_owned(),
            expected: (logical_bytes.len() as u64).next_multiple_of(chunk_bytes as u64),
            found: logical_bytes.len() as u64,
        });
    }
    let num_blocks = logical_bytes.len() / chunk_bytes;
    let expected_dst = (num_blocks as u64)
        .checked_mul(34)
        .ok_or_else(|| LoadError::Metadata(format!("q8_0 byte length overflow for `{tensor_name}`")))?;
    if dst.len() as u64 != expected_dst {
        return Err(LoadError::ByteLengthMismatch {
            tensor: tensor_name.to_owned(),
            expected: expected_dst,
            found: dst.len() as u64,
        });
    }

    let max_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(32);
    let threads = if allow_parallel && num_blocks >= 4096 {
        max_threads.min(num_blocks / 1024).max(1)
    } else {
        1
    };

    if threads <= 1 {
        pack_logical_chunk_to_q8_0(logical_dtype, chunk_bytes, logical_bytes, dst);
    } else {
        let blocks_per_thread = num_blocks.div_ceil(threads);
        let src_stride = blocks_per_thread * chunk_bytes;
        let dst_stride = blocks_per_thread * 34;
        std::thread::scope(|scope| {
            for (src_slice, dst_slice) in logical_bytes
                .chunks(src_stride)
                .zip(dst.chunks_mut(dst_stride))
            {
                scope.spawn(move || {
                    pack_logical_chunk_to_q8_0(logical_dtype, chunk_bytes, src_slice, dst_slice);
                });
            }
        });
    }
    Ok(())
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

/// Apply Qwen3.5 `_LinearAttentionVReorderBase` V-head reordering
/// (`[num_k_heads, num_v_per_k, head_dim] -> transpose(1, 0, 2)`) on contiguous unblocked tensor
/// bytes (`elem_bytes` bytes per element, ggml `ne = [cols, rows]` or `[len]`).
pub fn reorder_qwen35_v_heads(
    src: &[u8],
    ne: &[u64],
    elem_bytes: usize,
    reorder: Qwen35VReorder,
    tensor_name: &str,
) -> Result<Vec<u8>> {
    if elem_bytes == 0 {
        return Err(LoadError::Metadata(format!(
            "qwen35 V-head reorder elem_bytes must be positive for `{tensor_name}`"
        )));
    }
    match reorder {
        Qwen35VReorder::Rows {
            row_offset,
            num_k_heads,
            num_v_per_k,
            head_dim,
        } => {
            let (rows_u64, row_elems_u64) = match ne {
                [r] => (*r, 1u64),
                [c, r] => (*r, *c),
                _ => {
                    return Err(LoadError::InvalidShape {
                        tensor: tensor_name.to_owned(),
                        shape: ne.to_vec(),
                        ggml_type: "qwen35_v_reorder".into(),
                        detail: "row V-head reorder requires 1D or 2D tensor".into(),
                    });
                }
            };
            let rows = usize::try_from(rows_u64).map_err(|_| {
                LoadError::Metadata(format!("rows overflow usize for `{tensor_name}`"))
            })?;
            let row_elems = usize::try_from(row_elems_u64).map_err(|_| {
                LoadError::Metadata(format!("row_elems overflow usize for `{tensor_name}`"))
            })?;
            let row_bytes = row_elems.checked_mul(elem_bytes).ok_or_else(|| {
                LoadError::Metadata(format!("row_bytes overflow for `{tensor_name}`"))
            })?;
            let expected_bytes = rows.checked_mul(row_bytes).ok_or_else(|| {
                LoadError::Metadata(format!("tensor byte length overflow for `{tensor_name}`"))
            })?;
            if src.len() != expected_bytes {
                return Err(LoadError::ByteLengthMismatch {
                    tensor: tensor_name.to_owned(),
                    expected: expected_bytes as u64,
                    found: src.len() as u64,
                });
            }
            let row_offset = usize::try_from(row_offset).map_err(|_| {
                LoadError::Metadata(format!("row_offset overflow for `{tensor_name}`"))
            })?;
            let k_heads = usize::try_from(num_k_heads).map_err(|_| {
                LoadError::Metadata(format!("num_k_heads overflow for `{tensor_name}`"))
            })?;
            let v_per_k = usize::try_from(num_v_per_k).map_err(|_| {
                LoadError::Metadata(format!("num_v_per_k overflow for `{tensor_name}`"))
            })?;
            let h_dim = usize::try_from(head_dim).map_err(|_| {
                LoadError::Metadata(format!("head_dim overflow for `{tensor_name}`"))
            })?;
            let v_rows = k_heads
                .checked_mul(v_per_k)
                .and_then(|v| v.checked_mul(h_dim))
                .ok_or_else(|| {
                    LoadError::Metadata(format!("v_rows overflow for `{tensor_name}`"))
                })?;
            let slice_end = row_offset.checked_add(v_rows).ok_or_else(|| {
                LoadError::Metadata(format!("row slice end overflow for `{tensor_name}`"))
            })?;
            if slice_end > rows {
                return Err(LoadError::InvalidShape {
                    tensor: tensor_name.to_owned(),
                    shape: ne.to_vec(),
                    ggml_type: "qwen35_v_reorder".into(),
                    detail: format!(
                        "V-head row slice {row_offset}..{slice_end} exceeds rows={rows}"
                    ),
                });
            }
            let head_bytes = h_dim.checked_mul(row_bytes).ok_or_else(|| {
                LoadError::Metadata(format!("head_bytes overflow for `{tensor_name}`"))
            })?;
            let mut out = src.to_vec();
            for k in 0..k_heads {
                for r in 0..v_per_k {
                    let src_row = row_offset + (k * v_per_k + r) * h_dim;
                    let dst_row = row_offset + (r * k_heads + k) * h_dim;
                    let src_off = src_row * row_bytes;
                    let dst_off = dst_row * row_bytes;
                    out[dst_off..dst_off + head_bytes]
                        .copy_from_slice(&src[src_off..src_off + head_bytes]);
                }
            }
            Ok(out)
        }
        Qwen35VReorder::Cols {
            num_k_heads,
            num_v_per_k,
            head_dim,
        } => {
            if ne.len() != 2 {
                return Err(LoadError::InvalidShape {
                    tensor: tensor_name.to_owned(),
                    shape: ne.to_vec(),
                    ggml_type: "qwen35_v_reorder".into(),
                    detail: "column V-head reorder requires a 2D tensor".into(),
                });
            }
            let cols = usize::try_from(ne[0]).map_err(|_| {
                LoadError::Metadata(format!("cols overflow usize for `{tensor_name}`"))
            })?;
            let rows = usize::try_from(ne[1]).map_err(|_| {
                LoadError::Metadata(format!("rows overflow usize for `{tensor_name}`"))
            })?;
            let k_heads = usize::try_from(num_k_heads).map_err(|_| {
                LoadError::Metadata(format!("num_k_heads overflow for `{tensor_name}`"))
            })?;
            let v_per_k = usize::try_from(num_v_per_k).map_err(|_| {
                LoadError::Metadata(format!("num_v_per_k overflow for `{tensor_name}`"))
            })?;
            let h_dim = usize::try_from(head_dim).map_err(|_| {
                LoadError::Metadata(format!("head_dim overflow for `{tensor_name}`"))
            })?;
            let v_cols = k_heads
                .checked_mul(v_per_k)
                .and_then(|v| v.checked_mul(h_dim))
                .ok_or_else(|| {
                    LoadError::Metadata(format!("v_cols overflow for `{tensor_name}`"))
                })?;
            if cols != v_cols {
                return Err(LoadError::InvalidShape {
                    tensor: tensor_name.to_owned(),
                    shape: ne.to_vec(),
                    ggml_type: "qwen35_v_reorder".into(),
                    detail: format!("expected ne[0] == {v_cols}, got {cols}"),
                });
            }
            let row_bytes = cols.checked_mul(elem_bytes).ok_or_else(|| {
                LoadError::Metadata(format!("row_bytes overflow for `{tensor_name}`"))
            })?;
            let expected_bytes = rows.checked_mul(row_bytes).ok_or_else(|| {
                LoadError::Metadata(format!("tensor byte length overflow for `{tensor_name}`"))
            })?;
            if src.len() != expected_bytes {
                return Err(LoadError::ByteLengthMismatch {
                    tensor: tensor_name.to_owned(),
                    expected: expected_bytes as u64,
                    found: src.len() as u64,
                });
            }
            let head_bytes = h_dim.checked_mul(elem_bytes).ok_or_else(|| {
                LoadError::Metadata(format!("head_bytes overflow for `{tensor_name}`"))
            })?;
            let mut out = vec![0u8; src.len()];
            for row in 0..rows {
                let base = row * row_bytes;
                for k in 0..k_heads {
                    for r in 0..v_per_k {
                        let src_off = base + (k * v_per_k + r) * head_bytes;
                        let dst_off = base + (r * k_heads + k) * head_bytes;
                        out[dst_off..dst_off + head_bytes]
                            .copy_from_slice(&src[src_off..src_off + head_bytes]);
                    }
                }
            }
            Ok(out)
        }
    }
}

/// Apply Qwen3.5 `_LinearAttentionVReorderBase` V-head reordering on either an unblocked `ggml`
/// dtype (`ty.block == 1`) or a blocked `ggml.*` format (`ty.block > 1`):
/// - `Qwen35VReorder::Rows`: permutes whole rows of `(cols / ty.block) * ty.size` bytes for any
///   blocked `ggml.*` type (rows never share quantization blocks).
/// - `Qwen35VReorder::Cols`: permutes contiguous `(head_dim / ty.block) * ty.size`-byte head
///   chunks when `head_dim` is a positive multiple of `ty.block` (e.g. `ggml.q8_0` with
///   `ty.block = 32` and `head_dim = 128`, 4 blocks per head).
pub fn reorder_qwen35_v_heads_ggml(
    src: &[u8],
    ne: &[u64],
    ty: GgmlType,
    reorder: Qwen35VReorder,
    tensor_name: &str,
) -> Result<Vec<u8>> {
    if ty.block == 1 {
        let elem_bytes = ty
            .bytes(1)
            .and_then(|b| usize::try_from(b).ok())
            .ok_or_else(|| LoadError::UnsupportedEncoding {
                tensor: tensor_name.to_owned(),
                detail: format!("invalid unblocked ggml element size for `{}`", ty.name),
            })?;
        return reorder_qwen35_v_heads(src, ne, elem_bytes, reorder, tensor_name);
    }
    let [cols, rows] = *ne else {
        return Err(LoadError::InvalidShape {
            tensor: tensor_name.to_owned(),
            shape: ne.to_vec(),
            ggml_type: ty.name.to_owned(),
            detail: format!(
                "blocked ggml type `{}` qwen35 V-head reorder requires a 2D tensor",
                ty.name
            ),
        });
    };
    if cols == 0 || !cols.is_multiple_of(ty.block) {
        return Err(LoadError::InvalidShape {
            tensor: tensor_name.to_owned(),
            shape: ne.to_vec(),
            ggml_type: ty.name.to_owned(),
            detail: format!(
                "blocked ggml type `{}` requires ne[0]={cols} to be a positive multiple of block={}",
                ty.name, ty.block
            ),
        });
    }
    match reorder {
        Qwen35VReorder::Rows { .. } => {
            let row_bytes = (cols / ty.block)
                .checked_mul(ty.size)
                .and_then(|b| usize::try_from(b).ok())
                .ok_or_else(|| {
                    LoadError::Metadata(format!("row_bytes overflow for `{tensor_name}`"))
                })?;
            reorder_qwen35_v_heads(src, &[1, rows], row_bytes, reorder, tensor_name)
        }
        Qwen35VReorder::Cols {
            num_k_heads,
            num_v_per_k,
            head_dim,
        } => {
            if head_dim == 0 || !head_dim.is_multiple_of(ty.block) {
                return Err(LoadError::UnsupportedEncoding {
                    tensor: tensor_name.to_owned(),
                    detail: format!(
                        "qwen35 column V-head reorder for blocked ggml type `{}` requires head_dim={head_dim} to be a multiple of block={}",
                        ty.name, ty.block
                    ),
                });
            }
            let total_heads = num_k_heads.checked_mul(num_v_per_k).ok_or_else(|| {
                LoadError::Metadata(format!("total_heads overflow for `{tensor_name}`"))
            })?;
            let v_cols = total_heads.checked_mul(head_dim).ok_or_else(|| {
                LoadError::Metadata(format!("v_cols overflow for `{tensor_name}`"))
            })?;
            if cols != v_cols {
                return Err(LoadError::InvalidShape {
                    tensor: tensor_name.to_owned(),
                    shape: ne.to_vec(),
                    ggml_type: ty.name.to_owned(),
                    detail: format!("expected ne[0] == {v_cols}, got {cols}"),
                });
            }
            let head_bytes = (head_dim / ty.block)
                .checked_mul(ty.size)
                .and_then(|b| usize::try_from(b).ok())
                .ok_or_else(|| {
                    LoadError::Metadata(format!("head_bytes overflow for `{tensor_name}`"))
                })?;
            reorder_qwen35_v_heads(
                src,
                &[total_heads, rows],
                head_bytes,
                Qwen35VReorder::Cols {
                    num_k_heads,
                    num_v_per_k,
                    head_dim: 1,
                },
                tensor_name,
            )
        }
    }
}

// --------------------------------------------------------------------------- pinned host-RAM weight cache payload

/// Complete GGUF-ready model tensor payload packed into one page-locked
/// [`crate::allocator::PinnedHostBuf`], ready for pipelined async H2D reloads after
/// `Map(Level::Ram)`.
///
/// Optionally carries normal pageable, 64-byte-aligned (`Arc<AlignedHostBuf>`, never
/// `cuMemHostAlloc`-pinned) host-RAM buffers for CPU-resident PLE / Engram embedding tables
/// (`per_layer_token_embd.*`, `engram_embd.*`) when host RAM headroom permits, allowing
/// `llama.cpp`'s CPU backend to borrow the exact same physical pages directly with zero
/// reallocation, zero page faults, and zero RAM-to-RAM `memcpy` on warm reloads.
pub struct PinnedModelWeights {
    buf: crate::allocator::PinnedHostBuf,
    /// Map from GGUF tensor name (`llama_name`) -> `(byte_offset, byte_len)` inside `buf`.
    tensors: std::collections::HashMap<String, (usize, usize)>,
    /// Optional reference-counted aligned pageable host-RAM buffers for CPU-resident PLE / Engram
    /// tensors, shared zero-copy with `llama.cpp` across warm reloads.
    pageable_tensors:
        std::collections::HashMap<String, std::sync::Arc<crate::allocator::AlignedHostBuf>>,
}

impl PinnedModelWeights {
    /// Total pinned host-RAM bytes held by this cached model payload.
    #[inline]
    pub fn byte_len(&self) -> usize {
        self.buf.len()
    }

    /// Total pageable (non-pinned) host-RAM bytes held for CPU-resident PLE / Engram tables.
    #[inline]
    pub fn pageable_byte_len(&self) -> usize {
        self.pageable_tensors.values().map(|b| b.len()).sum()
    }

    /// Total host-RAM bytes held by this entry (pinned GPU-weight buffer + pageable PLE buffers).
    #[inline]
    pub fn total_host_bytes(&self) -> usize {
        self.buf.len().saturating_add(self.pageable_byte_len())
    }

    /// Number of cached pinned tensors stored in this payload.
    #[inline]
    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    /// Number of cached pageable (non-pinned) PLE / Engram tensors stored in this payload.
    #[inline]
    pub fn pageable_tensor_count(&self) -> usize {
        self.pageable_tensors.len()
    }

    /// Returns `true` when at least one pageable CPU-resident PLE / Engram buffer is cached.
    #[inline]
    pub fn has_pageable_tensors(&self) -> bool {
        !self.pageable_tensors.is_empty()
    }

    /// Look up `(byte_offset, byte_len)` inside [`Self::as_ptr`] for GGUF tensor `name`.
    #[inline]
    pub fn tensor_offset_and_len(&self, name: &str) -> Option<(usize, usize)> {
        self.tensors.get(name).copied()
    }

    /// Immutable byte slice for pinned GGUF tensor `name` if cached.
    pub fn tensor_slice(&self, name: &str) -> Option<&[u8]> {
        let (off, len) = self.tensor_offset_and_len(name)?;
        self.buf.slice_written(off, len)
    }

    /// Immutable byte slice for pageable (non-pinned) PLE / Engram tensor `name` if cached.
    #[inline]
    pub fn pageable_tensor_slice(&self, name: &str) -> Option<&[u8]> {
        self.pageable_tensors.get(name).map(|b| b.as_slice())
    }

    /// Shared aligned host buffer handle for zero-copy CPU borrowing of PLE / Engram tensor `name`.
    #[inline]
    pub fn pageable_tensor_buf(
        &self,
        name: &str,
    ) -> Option<std::sync::Arc<crate::allocator::AlignedHostBuf>> {
        self.pageable_tensors.get(name).cloned()
    }

    /// Base pointer to the page-locked host buffer.
    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.buf.as_ptr()
    }

    /// Construct from pre-validated `(buf, tensors)` (drops any out-of-bounds entries defensively).
    pub fn from_parts(
        buf: crate::allocator::PinnedHostBuf,
        tensors: std::collections::HashMap<String, (usize, usize)>,
    ) -> Self {
        Self::from_parts_with_pageable(buf, tensors, std::collections::HashMap::new())
    }

    /// Construct from pre-validated `(buf, tensors)` plus optional pageable CPU-resident PLE
    /// tensors (drops any out-of-bounds pinned entries defensively).
    pub fn from_parts_with_pageable(
        buf: crate::allocator::PinnedHostBuf,
        tensors: std::collections::HashMap<String, (usize, usize)>,
        pageable_tensors: std::collections::HashMap<
            String,
            std::sync::Arc<crate::allocator::AlignedHostBuf>,
        >,
    ) -> Self {
        let total = buf.len();
        let valid = tensors
            .into_iter()
            .filter(|(_, (off, len))| off.checked_add(*len).is_some_and(|end| end <= total))
            .collect();
        Self {
            buf,
            tensors: valid,
            pageable_tensors,
        }
    }

    /// Validate `(plan, layout)` tensor table alignment and build the `llama_name -> (off, len)`
    /// map before allocating or reading a cached `.gguf` file into pinned host RAM.
    pub fn build_cached_gguf_tensor_table(
        plan: &GgufMetadataPlan,
        layout: &GgufFileLayout,
    ) -> std::io::Result<(usize, std::collections::HashMap<String, (usize, usize)>)> {
        if plan.tensors.len() != layout.tensor_offsets.len() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!(
                    "cached GGUF tensor table mismatch: plan has {} tensors, layout has {} offsets",
                    plan.tensors.len(),
                    layout.tensor_offsets.len()
                ),
            ));
        }
        let data_len = usize::try_from(layout.total_data_bytes).map_err(|_| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "cached GGUF data section exceeds usize",
            )
        })?;
        let mut tensors = std::collections::HashMap::with_capacity(plan.tensors.len());
        for (spec, &raw_off) in plan.tensors.iter().zip(layout.tensor_offsets.iter()) {
            let off = usize::try_from(raw_off).map_err(|_| {
                std::io::Error::new(std::io::ErrorKind::InvalidData, "tensor offset overflow")
            })?;
            let len = usize::try_from(spec.nbytes).map_err(|_| {
                std::io::Error::new(std::io::ErrorKind::InvalidData, "tensor length overflow")
            })?;
            let end = off.checked_add(len).ok_or_else(|| {
                std::io::Error::new(std::io::ErrorKind::InvalidData, "tensor range overflow")
            })?;
            if end > data_len {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    format!(
                        "cached GGUF tensor `{}` [{off}..{end}) exceeds data section {data_len}",
                        spec.llama_name
                    ),
                ));
            }
            tensors.insert(spec.llama_name.clone(), (off, len));
        }
        Ok((data_len, tensors))
    }

    /// Populate a [`PinnedModelWeights`] directly from an already-validated on-disk cached `.gguf`
    /// file (`<root>/gguf-cache/*.gguf`) by reading its aligned data section into `buf` using
    /// parallel `pread` on Unix (sequential fallback elsewhere), avoiding repeated transcoding AND
    /// eliminating `mmap` page faults on this and all subsequent warm reloads.
    pub fn from_cached_gguf_file(
        path: &std::path::Path,
        plan: &GgufMetadataPlan,
        layout: &GgufFileLayout,
        mut buf: crate::allocator::PinnedHostBuf,
    ) -> std::io::Result<Self> {
        let (data_len, tensors) = Self::build_cached_gguf_tensor_table(plan, layout)?;
        if buf.len() < data_len {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!(
                    "pinned host buffer ({} B) smaller than cached GGUF data section ({data_len} B)",
                    buf.len()
                ),
            ));
        }
        let header_len = layout.header_bytes.len() as u64;
        let file = std::fs::File::open(path)?;
        let dst = buf.zero_and_slice_mut(0, data_len).ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "pinned host buffer slice out of bounds for cached GGUF data section",
            )
        })?;
        read_file_exact_range(&file, header_len, dst)?;
        Ok(Self {
            buf,
            tensors,
            pageable_tensors: std::collections::HashMap::new(),
        })
    }

    /// Allocate a [`crate::allocator::PinnedHostBuf`] and populate 100% of it directly from
    /// `path`'s GGUF data section via parallel `pread` (skipping redundant multi-GiB zeroing!).
    ///
    /// Returns `Ok(None)` if live host admission declines or CUDA pinned allocation fails.
    pub fn load_cached_gguf_file_direct(
        path: &std::path::Path,
        plan: &GgufMetadataPlan,
        layout: &GgufFileLayout,
        device: i32,
    ) -> std::io::Result<Option<Self>> {
        let (data_len, tensors) = Self::build_cached_gguf_tensor_table(plan, layout)?;
        let header_len = layout.header_bytes.len() as u64;
        let file = std::fs::File::open(path)?;
        let Some(buf) = crate::allocator::PinnedHostBuf::try_alloc_from_file_range_for_device(
            &file, header_len, data_len, device,
        )?
        else {
            return Ok(None);
        };
        Ok(Some(Self {
            buf,
            tensors,
            pageable_tensors: std::collections::HashMap::new(),
        }))
    }
}

fn read_file_exact_range(
    file: &std::fs::File,
    start_offset: u64,
    dst: &mut [u8],
) -> std::io::Result<()> {
    if dst.is_empty() {
        return Ok(());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        const PARALLEL_MIN_BYTES: usize = 8 * 1024 * 1024;
        const MAX_WORKERS: usize = 8;

        let read_at_exact = |mut off: u64, mut buf: &mut [u8]| -> std::io::Result<()> {
            while !buf.is_empty() {
                match file.read_at(buf, off) {
                    Ok(0) => {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::UnexpectedEof,
                            "unexpected EOF reading cached GGUF into pinned host RAM",
                        ));
                    }
                    Ok(n) => {
                        off += n as u64;
                        buf = &mut buf[n..];
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(e) => return Err(e),
                }
            }
            Ok(())
        };

        let workers = if dst.len() >= PARALLEL_MIN_BYTES {
            std::thread::available_parallelism()
                .map_or(1, |n| n.get())
                .min(MAX_WORKERS)
        } else {
            1
        };
        if workers <= 1 {
            return read_at_exact(start_offset, dst);
        }
        let chunk_len = dst.len().div_ceil(workers);
        let first_err: Option<std::io::Error> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(workers);
            let mut rem = dst;
            let mut cur_off = start_offset;
            while !rem.is_empty() {
                let take = rem.len().min(chunk_len);
                let (piece, tail) = rem.split_at_mut(take);
                let piece_off = cur_off;
                cur_off += take as u64;
                rem = tail;
                handles.push(s.spawn(move || read_at_exact(piece_off, piece)));
            }
            let mut err = None;
            for h in handles {
                match h.join() {
                    Ok(Ok(())) => {}
                    Ok(Err(e)) => {
                        if err.is_none() {
                            err = Some(e);
                        }
                    }
                    Err(_) => {
                        if err.is_none() {
                            err = Some(std::io::Error::other(
                                "parallel cached GGUF reader thread panicked",
                            ));
                        }
                    }
                }
            }
            err
        });
        if let Some(err) = first_err {
            return Err(err);
        }
        Ok(())
    }
    #[cfg(not(unix))]
    {
        use std::io::{Read, Seek, SeekFrom};
        let mut f = file.try_clone()?;
        f.seek(SeekFrom::Start(start_offset))?;
        f.read_exact(dst)
    }
}

/// Incremental builder that captures every tensor written during a cold
/// `llama_model_init_from_user` pass directly into one packed page-locked
/// [`crate::allocator::PinnedHostBuf`] (zero `Vec<u8>` staging bounce, zero duplicate
/// transcoding), reusable across `n_gpu_layers` OOM retries.
///
/// Optionally captures CPU-resident PLE / Engram tables (`per_layer_token_embd.*`,
/// `engram_embd.*`) into bounded, 64-byte-aligned pageable `Arc<AlignedHostBuf>` slots when host
/// RAM headroom allows so both cold load and warm reloads share one single copy zero-copy.
pub struct PinnedModelWeightsBuilder {
    buf: crate::allocator::PinnedHostBuf,
    offsets: std::collections::HashMap<String, (usize, usize)>,
    written: std::collections::HashSet<String>,
    pageable_budget_bytes: usize,
    pageable_used_bytes: usize,
    pageable_tensors:
        std::collections::HashMap<String, std::sync::Arc<crate::allocator::AlignedHostBuf>>,
    pageable_written: std::collections::HashSet<String>,
}

/// 4 KiB OS page alignment for each tensor slot inside [`PinnedModelWeightsBuilder`], ensuring
/// adjacent tensors never share a 4 KiB DMA page or cache line when `AsyncH2dUploader` overlaps
/// PCIe H2D transfers with CPU writes into the next tensor's slot.
const PINNED_SLOT_ALIGN: usize = 4096;

impl PinnedModelWeightsBuilder {
    /// Compute the exact 4 KiB-slot-aligned packed byte size required to cache all GPU-resident
    /// tensors in `plan`, excluding CPU-resident PLE / Engram tables (`per_layer_token_embd.*`,
    /// `engram_embd.*`) so huge CPU-only tables are never page-locked in pinned host RAM.
    pub fn packed_byte_len(plan: &GgufMetadataPlan) -> Option<usize> {
        let mut cursor = 0usize;
        for t in &plan.tensors {
            if crate::engine::is_ple_embedding_tensor(&t.llama_name) {
                continue;
            }
            let len = usize::try_from(t.nbytes).ok()?;
            cursor = cursor.checked_next_multiple_of(PINNED_SLOT_ALIGN)?;
            cursor = cursor.checked_add(len)?;
        }
        cursor.checked_next_multiple_of(GGUF_DEFAULT_ALIGNMENT as usize)
    }

    /// Create a builder backed by a pre-allocated [`crate::allocator::PinnedHostBuf`] large enough
    /// to hold [`Self::packed_byte_len`] bytes for `plan` (excluding CPU-resident PLE / Engram
    /// tables).
    pub fn new(plan: &GgufMetadataPlan, buf: crate::allocator::PinnedHostBuf) -> Option<Self> {
        let mut cursor = 0usize;
        let mut offsets = std::collections::HashMap::with_capacity(plan.tensors.len());
        for t in &plan.tensors {
            if crate::engine::is_ple_embedding_tensor(&t.llama_name) {
                continue;
            }
            let len = usize::try_from(t.nbytes).ok()?;
            cursor = cursor.checked_next_multiple_of(PINNED_SLOT_ALIGN)?;
            let end = cursor.checked_add(len)?;
            if end > buf.len() {
                return None;
            }
            offsets.insert(t.llama_name.clone(), (cursor, len));
            cursor = end;
        }
        if offsets.is_empty() {
            return None;
        }
        Some(Self {
            buf,
            offsets,
            written: std::collections::HashSet::with_capacity(plan.tensors.len()),
            pageable_budget_bytes: 0,
            pageable_used_bytes: 0,
            pageable_tensors: std::collections::HashMap::new(),
            pageable_written: std::collections::HashSet::new(),
        })
    }

    /// Enable bounded pageable (non-pinned) host-RAM caching for CPU-resident PLE / Engram
    /// tables up to `budget_bytes`.
    pub fn with_pageable_budget(mut self, budget_bytes: usize) -> Self {
        self.pageable_budget_bytes = budget_bytes;
        self
    }

    /// Configured pageable byte budget for CPU-resident PLE / Engram tables (`0` = disabled).
    #[inline]
    pub fn pageable_budget_bytes(&self) -> usize {
        self.pageable_budget_bytes
    }

    /// Mutable destination slice for pinned tensor `name` with expected `nbytes`, along with
    /// whether this tensor was already populated on an earlier `n_gpu_layers` attempt.
    pub fn slot_mut(&mut self, name: &str, nbytes: usize) -> Option<(bool, &mut [u8])> {
        let &(off, len) = self.offsets.get(name)?;
        if len != nbytes {
            return None;
        }
        let already_written = self.written.contains(name);
        let slice = self.buf.zero_and_slice_mut(off, len)?;
        Some((already_written, slice))
    }

    /// Look up pinned slot status and `(already_written, offset, len)` for `name` without
    /// zero-initializing the underlying uninitialized pinned buffer.
    pub fn slot_meta(&self, name: &str, nbytes: usize) -> Option<(bool, usize, usize)> {
        let &(off, len) = self.offsets.get(name)?;
        if len != nbytes {
            return None;
        }
        Some((self.written.contains(name), off, len))
    }

    /// Copy `src` directly into the pinned slot for `name` at relative `chunk_offset` without
    /// requiring upfront zeroing of the whole pinned allocation.
    pub fn write_slot_chunk(&mut self, name: &str, chunk_offset: usize, src: &[u8]) -> Option<()> {
        let &(off, len) = self.offsets.get(name)?;
        let end = chunk_offset.checked_add(src.len())?;
        if end > len {
            return None;
        }
        self.buf
            .write_from_slice(off.checked_add(chunk_offset)?, src)?;
        Some(())
    }

    /// Copy the full tensor payload `src` into the pinned slot for `name` without upfront zeroing,
    /// returning the initialized pinned byte slice ready for immediate H2D upload.
    pub fn write_slot(&mut self, name: &str, src: &[u8]) -> Option<&[u8]> {
        let &(off, len) = self.offsets.get(name)?;
        if len != src.len() {
            return None;
        }
        self.buf.write_from_slice(off, src)
    }

    /// Return the already-populated pinned byte slice for `name` (used on retry or after
    /// chunked `write_slot_chunk` writes).
    pub fn written_slot_slice(&self, name: &str, nbytes: usize) -> Option<&[u8]> {
        let &(off, len) = self.offsets.get(name)?;
        if len != nbytes {
            return None;
        }
        self.buf.slice_written(off, len)
    }

    /// Allocate or reuse a 64-byte-aligned, reference-counted pageable buffer for a CPU-resident
    /// PLE / Engram tensor (`per_layer_token_embd.*`, `engram_embd.*`) within
    /// [`Self::pageable_budget_bytes`], ready for zero-copy borrowing by `llama.cpp`.
    pub fn prepare_pageable_aligned(
        &mut self,
        name: &str,
        nbytes: usize,
    ) -> Option<std::sync::Arc<crate::allocator::AlignedHostBuf>> {
        if nbytes == 0
            || self.pageable_budget_bytes == 0
            || !crate::engine::is_ple_embedding_tensor(name)
        {
            return None;
        }
        if let Some(existing) = self.pageable_tensors.get(name) {
            if existing.len() != nbytes {
                return None;
            }
            return Some(std::sync::Arc::clone(existing));
        }
        let next_used = self.pageable_used_bytes.checked_add(nbytes)?;
        if next_used > self.pageable_budget_bytes {
            return None;
        }
        let buf = crate::allocator::AlignedHostBuf::try_alloc_zeroed(nbytes)?;
        let arc = std::sync::Arc::new(buf);
        self.pageable_used_bytes = next_used;
        self.pageable_tensors
            .insert(name.to_owned(), std::sync::Arc::clone(&arc));
        Some(arc)
    }

    /// Look up an already-prepared pageable aligned PLE / Engram buffer and whether it has already
    /// been populated with valid GGUF bytes.
    pub fn pageable_aligned_status(
        &self,
        name: &str,
        nbytes: usize,
    ) -> Option<(bool, std::sync::Arc<crate::allocator::AlignedHostBuf>)> {
        let existing = self.pageable_tensors.get(name)?;
        if existing.len() != nbytes {
            return None;
        }
        Some((
            self.pageable_written.contains(name),
            std::sync::Arc::clone(existing),
        ))
    }

    /// Mutable pageable (non-pinned) destination slice for a CPU-resident PLE / Engram tensor
    /// (`per_layer_token_embd.*`, `engram_embd.*`) within [`Self::pageable_budget_bytes`].
    ///
    /// Uses fallible allocation so low-memory conditions degrade seamlessly to disk streaming
    /// instead of aborting. Returns `None` if the slot is currently borrowed zero-copy by a live
    /// `ggml` buffer (`Arc::strong_count > 1`).
    pub fn pageable_slot_mut(&mut self, name: &str, nbytes: usize) -> Option<(bool, &mut [u8])> {
        if nbytes == 0
            || self.pageable_budget_bytes == 0
            || !crate::engine::is_ple_embedding_tensor(name)
        {
            return None;
        }
        if self.pageable_tensors.contains_key(name) {
            let already_written = self.pageable_written.contains(name);
            let arc = self.pageable_tensors.get_mut(name)?;
            if arc.len() != nbytes {
                return None;
            }
            let buf = std::sync::Arc::get_mut(arc)?;
            return Some((already_written, buf.as_mut_slice()));
        }
        let next_used = self.pageable_used_bytes.checked_add(nbytes)?;
        if next_used > self.pageable_budget_bytes {
            return None;
        }
        let buf = crate::allocator::AlignedHostBuf::try_alloc_zeroed(nbytes)?;
        self.pageable_used_bytes = next_used;
        let entry = self
            .pageable_tensors
            .entry(name.to_owned())
            .or_insert_with(|| std::sync::Arc::new(buf));
        let inner = std::sync::Arc::get_mut(entry)?;
        Some((false, inner.as_mut_slice()))
    }

    /// Record that pinned tensor `name` has been populated with valid GGUF bytes.
    pub fn mark_written(&mut self, name: &str) {
        if !self.written.contains(name) {
            self.written.insert(name.to_owned());
        }
    }

    /// Record that pageable PLE / Engram tensor `name` has been populated with valid GGUF bytes.
    pub fn mark_pageable_written(&mut self, name: &str) {
        if !self.pageable_written.contains(name) {
            self.pageable_written.insert(name.to_owned());
        }
    }

    /// Number of distinct pinned tensors populated so far.
    #[inline]
    pub fn written_count(&self) -> usize {
        self.written.len()
    }

    /// Finalize into an immutable [`PinnedModelWeights`] containing every populated pinned tensor
    /// and any populated pageable PLE / Engram tensors.
    pub fn finish(self) -> Option<PinnedModelWeights> {
        if self.written.is_empty() {
            return None;
        }
        let written = self.written;
        let tensors = self
            .offsets
            .into_iter()
            .filter(|(k, _)| written.contains(k))
            .collect();
        let pageable_written = self.pageable_written;
        let pageable_tensors = self
            .pageable_tensors
            .into_iter()
            .filter(|(k, _)| pageable_written.contains(k))
            .collect();
        Some(PinnedModelWeights {
            buf: self.buf,
            tensors,
            pageable_tensors,
        })
    }
}

/// Threshold above which plain `TensorReadMode::Direct` tensors stream in bounded chunks
/// (`DIRECT_STREAM_CHUNK_BYTES`) directly into `ggml_backend_tensor_set` instead of allocating a
/// full-tensor staging `Vec<u8>` (prevents a 20.5 GiB staging RAM spike on Qwen4 PLE).
pub const DIRECT_STREAM_THRESHOLD_BYTES: usize = 64 * 1024 * 1024;

/// Chunk size used when streaming large `TensorReadMode::Direct` tensors into `libllama`.
pub const DIRECT_STREAM_CHUNK_BYTES: usize = 32 * 1024 * 1024;

impl GgufMetadataPlan {
    /// Returns `true` when `llama_name` can be streamed directly from TensorFS chunks into
    /// `ggml_backend_tensor_set` in bounded slices (no row permutation, LoRA overlay, transform,
    /// or V-reorder).
    pub fn can_stream_direct_tensor(
        &self,
        llama_name: &str,
        lora: Option<&crate::lora::LoraOverlay>,
    ) -> bool {
        let Some(info) = self.tensor(llama_name) else {
            return false;
        };
        let has_lora = lora.is_some_and(|overlay| {
            info.source_key
                .as_deref()
                .is_some_and(|key| overlay.matches_key(key))
        });
        matches!(info.read_mode, TensorReadMode::Direct)
            && info.permute_heads.is_none()
            && info.f32_transform == F32ElementTransform::None
            && info.qwen35_v_reorder.is_none()
            && !info.sources.is_empty()
            && !has_lora
    }

    /// Stream a `TensorReadMode::Direct` tensor's bytes from `ck` in chunks bounded by
    /// `chunk_buf.len()`, invoking `on_chunk(tensor_byte_offset, bytes)` for each slice.
    pub fn stream_direct_tensor_chunks<F>(
        &self,
        ck: &Checkpoint,
        llama_name: &str,
        expected_nbytes: u64,
        chunk_buf: &mut [u8],
        mut on_chunk: F,
    ) -> Result<()>
    where
        F: FnMut(u64, &[u8]) -> Result<()>,
    {
        if chunk_buf.is_empty() {
            return Err(LoadError::Metadata(
                "direct tensor streaming chunk buffer must be non-empty".into(),
            ));
        }
        let info = self
            .tensor(llama_name)
            .ok_or_else(|| LoadError::MissingTensor(llama_name.to_owned()))?;
        if info.nbytes != expected_nbytes {
            return Err(LoadError::ByteLengthMismatch {
                tensor: llama_name.to_owned(),
                expected: info.nbytes,
                found: expected_nbytes,
            });
        }
        if !matches!(info.read_mode, TensorReadMode::Direct)
            || info.permute_heads.is_some()
            || info.f32_transform != F32ElementTransform::None
            || info.qwen35_v_reorder.is_some()
        {
            return Err(LoadError::UnsupportedEncoding {
                tensor: llama_name.to_owned(),
                detail: "tensor requires full-buffer decode/transform and cannot stream directly"
                    .into(),
            });
        }

        let header = ck.header();
        let cap = chunk_buf.len();
        let mut tensor_offset = 0u64;
        let mut batch_locs: Vec<Location> = Vec::new();
        let mut batch_bytes = 0usize;

        for loc in &info.sources {
            validate_location_in_header(header, loc, llama_name)?;
            for span in header.spans(loc) {
                if span.length == 0 {
                    continue;
                }
                let span_chunk = u64::try_from(span.chunk).map_err(|_| {
                    LoadError::Metadata(format!("{llama_name}: chunk index overflow"))
                })?;
                let mut span_off = 0u64;
                while span_off < span.length {
                    let room = cap - batch_bytes;
                    let take = (span.length - span_off).min(room as u64) as usize;
                    let sub_offset = span.start.checked_add(span_off).ok_or_else(|| {
                        LoadError::Metadata(format!("{llama_name}: chunk offset overflow"))
                    })?;
                    batch_locs.push(Location {
                        chunk: span_chunk,
                        offset: sub_offset,
                        length: take as u64,
                    });
                    batch_bytes += take;
                    span_off += take as u64;

                    if batch_bytes == cap {
                        flush_direct_stream_batch(
                            ck,
                            llama_name,
                            expected_nbytes,
                            &batch_locs,
                            &mut chunk_buf[..batch_bytes],
                            &mut tensor_offset,
                            &mut on_chunk,
                        )?;
                        batch_locs.clear();
                        batch_bytes = 0;
                    }
                }
            }
        }
        if batch_bytes > 0 {
            flush_direct_stream_batch(
                ck,
                llama_name,
                expected_nbytes,
                &batch_locs,
                &mut chunk_buf[..batch_bytes],
                &mut tensor_offset,
                &mut on_chunk,
            )?;
        }
        if tensor_offset != expected_nbytes {
            return Err(LoadError::ByteLengthMismatch {
                tensor: llama_name.to_owned(),
                expected: expected_nbytes,
                found: tensor_offset,
            });
        }
        Ok(())
    }
}

fn validate_location_in_header(
    header: &tensorfs::format::Header,
    loc: &Location,
    label: &str,
) -> Result<()> {
    let mut chunk = usize::try_from(loc.chunk).map_err(|_| {
        LoadError::Metadata(format!(
            "{label}: chunk index {} overflows usize",
            loc.chunk
        ))
    })?;
    let mut start = loc.offset;
    let mut left = loc.length;
    while left > 0 {
        let Some(c) = header.chunks.get(chunk) else {
            return Err(LoadError::Metadata(format!(
                "{label}: location references missing chunk {chunk} (header has {} chunks)",
                header.chunks.len()
            )));
        };
        if start > c.length {
            return Err(LoadError::Metadata(format!(
                "{label}: offset {start} exceeds chunk {chunk} length {}",
                c.length
            )));
        }
        let avail = c.length - start;
        if avail == 0 {
            chunk += 1;
            start = 0;
            continue;
        }
        let take = left.min(avail);
        left -= take;
        chunk += 1;
        start = 0;
    }
    Ok(())
}

fn flush_direct_stream_batch<F>(
    ck: &Checkpoint,
    llama_name: &str,
    expected_nbytes: u64,
    batch_locs: &[Location],
    buf: &mut [u8],
    tensor_offset: &mut u64,
    on_chunk: &mut F,
) -> Result<()>
where
    F: FnMut(u64, &[u8]) -> Result<()>,
{
    let next_offset = tensor_offset
        .checked_add(buf.len() as u64)
        .ok_or_else(|| {
            LoadError::Metadata(format!("{llama_name}: streamed byte counter overflow"))
        })?;
    if next_offset > expected_nbytes {
        return Err(LoadError::ByteLengthMismatch {
            tensor: llama_name.to_owned(),
            expected: expected_nbytes,
            found: next_offset,
        });
    }
    read_locations_into(ck, batch_locs, buf, llama_name)?;
    on_chunk(*tensor_offset, buf)?;
    *tensor_offset = next_offset;
    Ok(())
}

// --------------------------------------------------------------------------- bounded parallel tensor lookahead prefetcher

/// Maximum single-tensor byte size eligible for background lookahead prefetching (`256 MiB`).
/// Covers all 4B / 12B / 32B transformer weights (including ~133 MiB Qwen3-VL-32B Q8_0 FFN
/// matrices) while leaving multi-hundred-MiB embeddings and 13+ GiB CPU PLE tables to stream
/// directly into their destination buffer.
pub const PREFETCH_MAX_TENSOR_BYTES: usize = 256 * 1024 * 1024;

/// Number of tensors scheduled ahead of the consumer's current cursor in `plan.tensors`.
pub const PREFETCH_LOOKAHEAD_TENSORS: usize = 6;

/// Maximum background lookahead worker threads reading/transcoding into ordinary pageable
/// `Vec<u8>` buffers (strictly honoring `#4682`: NEVER `pread` into `cuMemHostAlloc` memory).
pub const PREFETCH_MAX_WORKERS: usize = 4;

/// Compute the bounded host-RAM budget for background lookahead prefetching from live host
/// admission (`host_ram_budget_and_admission().1`).
pub const fn compute_prefetch_budget_bytes(host_admission_bytes: i64) -> usize {
    const GIB: u64 = 1024 * 1024 * 1024;
    const MIB: usize = 1024 * 1024;
    if host_admission_bytes == i64::MAX {
        return 256 * MIB;
    }
    if host_admission_bytes <= 0 {
        return 0;
    }
    let avail = host_admission_bytes as u64;
    if avail >= 4 * GIB {
        512 * MIB
    } else if avail >= GIB {
        128 * MIB
    } else {
        0
    }
}

struct PrefetchState {
    budget_bytes: usize,
    max_pool_count: usize,
    queue: std::collections::VecDeque<usize>,
    scheduled: std::collections::HashSet<usize>,
    in_progress: std::collections::HashMap<String, usize>,
    ready: std::collections::HashMap<String, (usize, Result<Vec<u8>>)>,
    ready_order: std::collections::VecDeque<String>,
    in_flight_bytes: usize,
    free_bufs: Vec<Vec<u8>>,
    pool_bytes: usize,
    stop: bool,
}

fn acquire_pageable_buf(st: &mut PrefetchState, nbytes: usize) -> Option<Vec<u8>> {
    // Reuse a warm recycled pageable buffer of similar capacity to avoid repeated Linux
    // `mmap`/`munmap` + minor page-fault storms across identical layer tensor shapes.
    let max_reuse_cap = nbytes
        .saturating_mul(2)
        .max(nbytes.saturating_add(1024 * 1024));
    let mut best_idx: Option<(usize, usize)> = None;
    for (i, b) in st.free_bufs.iter().enumerate() {
        let cap = b.capacity();
        if cap >= nbytes
            && cap <= max_reuse_cap
            && best_idx.is_none_or(|(_, best_cap)| cap < best_cap)
        {
            best_idx = Some((i, cap));
        }
    }
    if let Some((idx, _)) = best_idx {
        let mut buf = st.free_bufs.swap_remove(idx);
        st.pool_bytes = st.pool_bytes.saturating_sub(buf.capacity());
        if buf.len() >= nbytes {
            buf.truncate(nbytes);
        } else {
            buf.resize(nbytes, 0);
        }
        return Some(buf);
    }

    while !st.free_bufs.is_empty() && st.pool_bytes.saturating_add(nbytes) > st.budget_bytes {
        if let Some(old) = st.free_bufs.pop() {
            st.pool_bytes = st.pool_bytes.saturating_sub(old.capacity());
        }
    }

    let mut buf = Vec::new();
    if buf.try_reserve_exact(nbytes).is_err() {
        return None;
    }
    buf.resize(nbytes, 0);
    Some(buf)
}

fn schedule_prefetch_ahead(st: &mut PrefetchState, plan: &GgufMetadataPlan, start_idx: usize) {
    let end = start_idx
        .saturating_add(PREFETCH_LOOKAHEAD_TENSORS)
        .min(plan.tensors.len());
    for idx in start_idx..end {
        let t = &plan.tensors[idx];
        let Ok(nbytes) = usize::try_from(t.nbytes) else {
            continue;
        };
        if nbytes == 0
            || nbytes > PREFETCH_MAX_TENSOR_BYTES
            || nbytes > st.budget_bytes
            || crate::engine::is_ple_embedding_tensor(&t.llama_name)
        {
            continue;
        }
        if st.scheduled.insert(idx) {
            st.queue.push_back(idx);
        }
    }
}

/// Bounded, demand-driven parallel tensor prefetcher that reads and transcodes upcoming tensors
/// into ordinary pageable `Vec<u8>` buffers while the caller uploads the current tensor to GPU.
///
/// Runs inside `std::thread::scope` via [`Self::run_scoped`] so workers borrow `&Checkpoint`,
/// `&GgufMetadataPlan`, and `Option<&LoraOverlay>` with zero cloning and guaranteed deterministic
/// join on exit or unwind.
pub struct TensorPrefetcher {
    workers: usize,
    budget_bytes: usize,
    disk_to_host_ns: std::sync::atomic::AtomicU64,
    state: std::sync::Mutex<PrefetchState>,
    work_cv: std::sync::Condvar,
    ready_cv: std::sync::Condvar,
}

impl TensorPrefetcher {
    /// Create a prefetcher with explicit worker count and byte budget.
    pub fn new(workers: usize, budget_bytes: usize) -> Self {
        let clamped_workers = workers.min(PREFETCH_MAX_WORKERS);
        Self {
            workers: clamped_workers,
            budget_bytes,
            disk_to_host_ns: std::sync::atomic::AtomicU64::new(0),
            state: std::sync::Mutex::new(PrefetchState {
                budget_bytes,
                max_pool_count: clamped_workers.saturating_mul(2).max(2),
                queue: std::collections::VecDeque::new(),
                scheduled: std::collections::HashSet::new(),
                in_progress: std::collections::HashMap::new(),
                ready: std::collections::HashMap::new(),
                ready_order: std::collections::VecDeque::new(),
                in_flight_bytes: 0,
                free_bufs: Vec::new(),
                pool_bytes: 0,
                stop: false,
            }),
            work_cv: std::sync::Condvar::new(),
            ready_cv: std::sync::Condvar::new(),
        }
    }

    /// Create a prefetcher sized from live OS/cgroup host-RAM admission and CPU parallelism.
    pub fn from_live_host_budget() -> Option<Self> {
        let (_, admission) = crate::allocator::host_ram_budget_and_admission();
        let budget = compute_prefetch_budget_bytes(admission);
        if budget == 0 {
            return None;
        }
        let workers = std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .min(PREFETCH_MAX_WORKERS);
        if workers <= 1 {
            return None;
        }
        Some(Self::new(workers, budget))
    }

    /// Cumulative wall-clock nanoseconds spent reading/transcoding on prefetch worker threads.
    #[inline]
    pub fn disk_to_host_ns(&self) -> u64 {
        self.disk_to_host_ns
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// Stop all prefetch workers immediately and drop any unconsumed prefetched buffers.
    pub fn stop(&self) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.stop = true;
        st.queue.clear();
        st.ready.clear();
        st.ready_order.clear();
        st.free_bufs.clear();
        st.pool_bytes = 0;
        st.in_flight_bytes = 0;
        self.work_cv.notify_all();
        self.ready_cv.notify_all();
    }

    /// Execute `f` while background worker threads prefetch upcoming tensors in `plan`.
    /// Workers are guaranteed to stop and join before `run_scoped` returns (even on panic).
    pub fn run_scoped<R>(
        &self,
        ck: &Checkpoint,
        plan: &GgufMetadataPlan,
        lora: Option<&crate::lora::LoraOverlay>,
        f: impl FnOnce() -> R,
    ) -> R {
        struct StopGuard<'p>(&'p TensorPrefetcher);
        impl Drop for StopGuard<'_> {
            fn drop(&mut self) {
                self.0.stop();
            }
        }
        if self.workers == 0 || self.budget_bytes == 0 || plan.tensors.len() <= 1 {
            return f();
        }
        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.stop = false;
            schedule_prefetch_ahead(&mut st, plan, 0);
            self.work_cv.notify_all();
        }
        std::thread::scope(|scope| {
            for _ in 0..self.workers {
                scope.spawn(move || self.worker_loop(ck, plan, lora));
            }
            let _guard = StopGuard(self);
            f()
        })
    }

    fn worker_loop(
        &self,
        ck: &Checkpoint,
        plan: &GgufMetadataPlan,
        lora: Option<&crate::lora::LoraOverlay>,
    ) {
        loop {
            let (idx, name, nbytes, mut buf) = {
                let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                loop {
                    if st.stop {
                        return;
                    }
                    if let Some(&front_idx) = st.queue.front() {
                        let t = &plan.tensors[front_idx];
                        let nbytes = usize::try_from(t.nbytes).unwrap_or(usize::MAX);
                        if nbytes == 0
                            || nbytes > PREFETCH_MAX_TENSOR_BYTES
                            || nbytes > st.budget_bytes
                        {
                            st.queue.pop_front();
                            continue;
                        }
                        if st.in_flight_bytes.saturating_add(nbytes) <= st.budget_bytes
                            || st.in_flight_bytes == 0
                        {
                            st.queue.pop_front();
                            let name = t.llama_name.clone();
                            let Some(buf) = acquire_pageable_buf(&mut st, nbytes) else {
                                continue;
                            };
                            st.in_flight_bytes = st.in_flight_bytes.saturating_add(nbytes);
                            st.in_progress.insert(name.clone(), nbytes);
                            break (front_idx, name, nbytes, buf);
                        }
                    }
                    st = self.work_cv.wait(st).unwrap_or_else(|e| e.into_inner());
                }
            };

            let t_read = std::time::Instant::now();
            // A panic here must still clear `in_progress` and wake the consumer, or
            // `take_or_claim` waits forever and `Load` never replies.
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                plan.read_tensor_bytes_with_lora(ck, lora, &name, &mut buf[..nbytes])
            }))
            .unwrap_or_else(|payload| {
                Err(LoadError::PrefetchWorkerPanicked {
                    tensor: name.clone(),
                    message: payload
                        .downcast_ref::<&str>()
                        .map(|s| (*s).to_owned())
                        .or_else(|| payload.downcast_ref::<String>().cloned())
                        .unwrap_or_else(|| "non-string panic payload".to_owned()),
                })
            })
            .map(|()| buf);
            let read_ns = u64::try_from(t_read.elapsed().as_nanos()).unwrap_or(u64::MAX);
            self.disk_to_host_ns
                .fetch_add(read_ns, std::sync::atomic::Ordering::Relaxed);

            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.in_progress.remove(&name);
            if st.stop {
                st.in_flight_bytes = st.in_flight_bytes.saturating_sub(nbytes);
                self.ready_cv.notify_all();
                return;
            }
            match res {
                Ok(filled) => {
                    st.ready.insert(name.clone(), (idx, Ok(filled)));
                    st.ready_order.push_back(name);
                }
                Err(err) => {
                    st.in_flight_bytes = st.in_flight_bytes.saturating_sub(nbytes);
                    st.ready.insert(name.clone(), (idx, Err(err)));
                    st.ready_order.push_back(name);
                }
            }
            self.ready_cv.notify_all();
        }
    }

    /// Take a prefetched pageable buffer for `name` (waiting only if a worker is already actively
    /// reading it), or claim `name` out of the queue and return `None` so the caller reads it
    /// directly without duplicate disk I/O. Advances lookahead past `name` on every call.
    pub fn take_or_claim(&self, plan: &GgufMetadataPlan, name: &str) -> Option<Result<Vec<u8>>> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let plan_idx_opt = plan.tensor_index.get(name).copied();
        if let Some(plan_idx) = plan_idx_opt {
            st.scheduled.insert(plan_idx);
            if let Some(pos) = st.queue.iter().position(|&q| q == plan_idx) {
                st.queue.remove(pos);
            }
            schedule_prefetch_ahead(&mut st, plan, plan_idx.saturating_add(1));

            // Evict stale skipped entries if the consumer jumped past unconsumed tensors.
            let max_ready = PREFETCH_LOOKAHEAD_TENSORS.saturating_mul(2);
            while st.ready.len() > max_ready {
                let Some(old_name) = st.ready_order.pop_front() else {
                    break;
                };
                if old_name == name {
                    st.ready_order.push_back(old_name);
                    break;
                }
                if let Some((_, old_res)) = st.ready.remove(&old_name)
                    && let Ok(old_buf) = old_res
                {
                    st.in_flight_bytes = st.in_flight_bytes.saturating_sub(old_buf.len());
                }
            }
            self.work_cv.notify_all();
        }

        if let Some((_, res)) = st.ready.remove(name) {
            if let Ok(ref buf) = res {
                st.in_flight_bytes = st.in_flight_bytes.saturating_sub(buf.len());
                self.work_cv.notify_all();
            }
            return Some(res);
        }

        while st.in_progress.contains_key(name) && !st.stop {
            st = self.ready_cv.wait(st).unwrap_or_else(|e| e.into_inner());
        }

        if let Some((_, res)) = st.ready.remove(name) {
            if let Ok(ref buf) = res {
                st.in_flight_bytes = st.in_flight_bytes.saturating_sub(buf.len());
                self.work_cv.notify_all();
            }
            return Some(res);
        }

        None
    }

    /// Return a consumed pageable buffer back to the bounded pool for reuse across layers.
    pub fn recycle_buf(&self, buf: Vec<u8>) {
        let cap = buf.capacity();
        if cap == 0 || cap > PREFETCH_MAX_TENSOR_BYTES {
            return;
        }
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.stop {
            return;
        }
        while st.free_bufs.len() >= st.max_pool_count
            || st.pool_bytes.saturating_add(cap) > st.budget_bytes
        {
            if let Some(old) = st.free_bufs.pop() {
                st.pool_bytes = st.pool_bytes.saturating_sub(old.capacity());
            } else {
                break;
            }
        }
        if st.free_bufs.len() < st.max_pool_count
            && st.pool_bytes.saturating_add(cap) <= st.budget_bytes
        {
            st.pool_bytes = st.pool_bytes.saturating_add(cap);
            st.free_bufs.push(buf);
        }
    }
}

// --------------------------------------------------------------------------- live libllama bridge

#[cfg(feature = "llama")]
#[allow(unsafe_code)]
pub mod live {
    //! Live `gguf_context` construction and `llama_model_init_from_user` fill callback.

    use std::ffi::{c_void, CStr, CString};
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::{Arc, Mutex};

    use tensorfs::store::Checkpoint;

    use super::{
        GgufMetadataPlan, GgufScalarType, GgufValue, LoadError, PinnedModelWeights,
        PinnedModelWeightsBuilder, Result, TensorPrefetcher,
    };
    use crate::allocator::{AlignedHostBuf, AsyncH2dUploader};
    use crate::ffi;

    #[inline]
    fn resolve_cuda_buft(device: i32) -> usize {
        #[cfg(feature = "cuda")]
        {
            // SAFETY: `ggml_backend_cuda_buffer_type` returns a static pointer (or null on
            // invalid device ordinal) for the CUDA backend buffer type of `device`.
            unsafe { ffi::ggml_backend_cuda_buffer_type(device) as usize }
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = device;
            0
        }
    }

    /// Return `tensor->data` as a `CUdeviceptr` iff `tensor` resides in `cuda_buft` on the target
    /// CUDA device (never CPU, Metal, or another GPU).
    ///
    /// # Safety
    /// `tensor` must be null or a valid `ggml_tensor*` allocated inside `llama_model_init_from_user`.
    #[inline]
    unsafe fn try_cuda_device_ptr(tensor: *mut ffi::GgmlTensor, cuda_buft: usize) -> Option<u64> {
        #[cfg(feature = "cuda")]
        {
            if cuda_buft == 0 || tensor.is_null() {
                return None;
            }
            // SAFETY: Caller guarantees `tensor` is a valid `ggml_tensor*`.
            let t = unsafe { &*tensor };
            if t.data.is_null() {
                return None;
            }
            let buf = if !t.view_src.is_null() {
                // SAFETY: `t.view_src` points to a valid base tensor in the same model context.
                unsafe { (*t.view_src).buffer }
            } else {
                t.buffer
            };
            if buf.is_null() {
                return None;
            }
            // SAFETY: `buf` is a valid `ggml_backend_buffer_t` backing `tensor`.
            let buft = unsafe { ffi::ggml_backend_buffer_get_type(buf) } as usize;
            if buft == cuda_buft {
                Some(t.data as u64)
            } else {
                None
            }
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (tensor, cuda_buft);
            None
        }
    }

    /// Return `tensor->data` as a writable host pointer iff `tensor` resides directly in the
    /// ordinary pageable `ggml_backend_cpu_buffer_type()` buffer (NEVER `CUDA_Host` pinned memory
    /// per `#4682`, NEVER `CPU_REPACK`, NEVER a view tensor).
    ///
    /// # Safety
    /// `tensor` must be null or a valid `ggml_tensor*` allocated inside `llama_model_init_from_user`.
    #[inline]
    unsafe fn try_plain_cpu_host_ptr(
        tensor: *mut ffi::GgmlTensor,
        cpu_buft: usize,
    ) -> Option<*mut u8> {
        if cpu_buft == 0 || tensor.is_null() {
            return None;
        }
        // SAFETY: Caller guarantees `tensor` is a valid `ggml_tensor*`.
        let t = unsafe { &*tensor };
        if !t.view_src.is_null() || t.data.is_null() || t.buffer.is_null() {
            return None;
        }
        // SAFETY: `t.buffer` is a valid `ggml_backend_buffer_t` backing `tensor`.
        let buft = unsafe { ffi::ggml_backend_buffer_get_type(t.buffer) } as usize;
        if buft == cpu_buft {
            Some(t.data.cast::<u8>())
        } else {
            None
        }
    }

    #[cfg(cozy_llama_shim)]
    struct BorrowedCpuResolver {
        data: *const c_void,
        resolve: unsafe fn(*const c_void, &str, usize) -> Option<Arc<AlignedHostBuf>>,
    }

    #[cfg(cozy_llama_shim)]
    unsafe fn resolve_from_pinned_weights(
        data: *const c_void,
        name: &str,
        nbytes: usize,
    ) -> Option<Arc<AlignedHostBuf>> {
        // SAFETY: `data` points to a live `PinnedModelWeights` for the lifetime of the guard.
        let weights = unsafe { &*data.cast::<PinnedModelWeights>() };
        weights
            .pageable_tensor_buf(name)
            .filter(|buf| buf.len() == nbytes)
    }

    #[cfg(cozy_llama_shim)]
    unsafe fn resolve_from_fill_context(
        data: *const c_void,
        name: &str,
        nbytes: usize,
    ) -> Option<Arc<AlignedHostBuf>> {
        // SAFETY: `data` points to a live `FillContext` for the lifetime of the guard.
        let ctx = unsafe { &*data.cast::<FillContext<'_>>() };
        ctx.prepare_pageable_aligned(name, nbytes)
    }

    #[cfg(cozy_llama_shim)]
    struct SubBuffersGuard {
        buffers: Vec<*mut ffi::GgmlBackendBuffer>,
        armed: bool,
    }

    #[cfg(cozy_llama_shim)]
    impl Drop for SubBuffersGuard {
        fn drop(&mut self) {
            if self.armed {
                for &buf in &self.buffers {
                    if !buf.is_null() {
                        // SAFETY: Each `buf` was created in `place_borrowed_cpu_tensors` and not
                        // yet handed off to `llama.cpp` on early error/unwind.
                        unsafe { ffi::ggml_backend_buffer_free(buf) };
                    }
                }
            }
        }
    }

    /// `alloc_buffer_n` placement callback for `cozy_ggml_borrowed_cpu_buft_new`: binds cached
    /// CPU-resident PLE / Engram tensors directly to their `Arc<AlignedHostBuf>` backing memory
    /// (zero allocation, zero page faults, zero `memcpy`) and allocates normal CPU buffers for
    /// any uncached tensors in the same context.
    #[cfg(cozy_llama_shim)]
    unsafe extern "C" fn place_borrowed_cpu_tensors(
        ctx: *mut c_void,
        tensors: *mut *mut ffi::GgmlTensor,
        n_tensors: std::ffi::c_int,
    ) -> *mut ffi::GgmlBackendBuffer {
        if ctx.is_null() || tensors.is_null() || n_tensors <= 0 {
            return std::ptr::null_mut();
        }
        let outcome = catch_unwind(AssertUnwindSafe(|| -> *mut ffi::GgmlBackendBuffer {
            // SAFETY: `ctx` points to a live `BorrowedCpuResolver` kept alive by
            // `BorrowedCpuBuftGuard` for the full `llama_model_init_from_user` call.
            let resolver = unsafe { &*ctx.cast::<BorrowedCpuResolver>() };
            // SAFETY: Global static CPU buffer type.
            let cpu_buft = unsafe { ffi::ggml_backend_cpu_buffer_type() };
            let count = n_tensors as usize;
            let mut guard = SubBuffersGuard {
                buffers: Vec::with_capacity(count),
                armed: true,
            };

            for idx in 0..count {
                // SAFETY: `idx < n_tensors` within `tensors[0..n_tensors]`.
                let t = unsafe { *tensors.add(idx) };
                if t.is_null() {
                    continue;
                }
                // SAFETY: `t` is a valid `ggml_tensor*` from `ggml_backend_alloc_ctx_tensors_from_buft`.
                let (has_data, has_view_src, has_buffer) = unsafe {
                    (
                        !(*t).data.is_null(),
                        !(*t).view_src.is_null(),
                        !(*t).buffer.is_null(),
                    )
                };
                if has_data {
                    if has_view_src && !has_buffer {
                        // SAFETY: `t` is a view of a pre-allocated tensor in this context.
                        if unsafe { ffi::ggml_backend_view_init(t) } != 0 {
                            return std::ptr::null_mut();
                        }
                    }
                    continue;
                }
                if has_view_src {
                    if !has_buffer {
                        // SAFETY: `t` is a view whose base tensor was allocated earlier in `tensors`.
                        if unsafe { ffi::ggml_backend_view_init(t) } != 0 {
                            return std::ptr::null_mut();
                        }
                    }
                    continue;
                }

                // SAFETY: `t` is a valid non-null `ggml_tensor*`.
                let name_ptr = unsafe { ffi::ggml_get_name(t) };
                // SAFETY: `t` is a valid non-null `ggml_tensor*`.
                let nbytes = unsafe { ffi::ggml_nbytes(t) };
                let borrowed = if !name_ptr.is_null() && nbytes > 0 {
                    // SAFETY: `name_ptr` is NUL-terminated per `ggml_get_name`.
                    let name = unsafe { CStr::from_ptr(name_ptr) }.to_string_lossy();
                    // SAFETY: `resolver.data` outlives this placement callback.
                    unsafe { (resolver.resolve)(resolver.data, name.as_ref(), nbytes) }
                } else {
                    None
                };

                if let Some(arc_buf) = borrowed {
                    let data_ptr = arc_buf.as_ptr().cast_mut().cast::<c_void>();
                    let lease_ctx = crate::allocator::BorrowedHostBufferLease::into_raw(arc_buf);
                    // SAFETY: `data_ptr` is 64-byte aligned, owns `nbytes` bytes via `lease_ctx`,
                    // and `cozy_release_borrowed_host_buffer` drops the `Arc` once when freed.
                    let buf = unsafe {
                        ffi::cozy_ggml_borrowed_cpu_buffer_from_ptr(
                            data_ptr,
                            nbytes,
                            Some(crate::allocator::cozy_release_borrowed_host_buffer),
                            lease_ctx,
                        )
                    };
                    if buf.is_null() {
                        // SAFETY: `cozy_ggml_borrowed_cpu_buffer_from_ptr` did not take ownership.
                        unsafe {
                            crate::allocator::BorrowedHostBufferLease::reclaim_raw(lease_ctx);
                        }
                        return std::ptr::null_mut();
                    }
                    guard.buffers.push(buf);
                    // SAFETY: `buf` owns `[data_ptr, data_ptr + nbytes)` and `t` is unallocated.
                    if unsafe { ffi::ggml_backend_tensor_alloc(buf, t, data_ptr) } != 0 {
                        return std::ptr::null_mut();
                    }
                } else {
                    let alloc_size = nbytes.max(1);
                    // SAFETY: Allocate a standard CPU buffer for any uncached tensor in this ctx.
                    let buf = unsafe { ffi::ggml_backend_buft_alloc_buffer(cpu_buft, alloc_size) };
                    if buf.is_null() {
                        return std::ptr::null_mut();
                    }
                    guard.buffers.push(buf);
                    // SAFETY: `buf` is non-null with `size = alloc_size >= 1`.
                    let base = unsafe { ffi::ggml_backend_buffer_get_base(buf) };
                    if base.is_null() {
                        return std::ptr::null_mut();
                    }
                    // SAFETY: `buf` owns `[base, base + alloc_size)` and `t` is unallocated.
                    if unsafe { ffi::ggml_backend_tensor_alloc(buf, t, base) } != 0 {
                        return std::ptr::null_mut();
                    }
                }
            }

            if guard.buffers.is_empty() {
                return std::ptr::null_mut();
            }
            if guard.buffers.len() == 1 {
                guard.armed = false;
                return guard.buffers[0];
            }
            // SAFETY: Every sub-buffer in `guard.buffers` is a valid CPU buffer carrying the
            // static `ggml_backend_cpu_buffer_type()`.
            let multi = unsafe {
                ffi::cozy_ggml_multi_buffer_alloc(guard.buffers.as_mut_ptr(), guard.buffers.len())
            };
            if multi.is_null() {
                return std::ptr::null_mut();
            }
            guard.armed = false;
            multi
        }));
        outcome.unwrap_or(std::ptr::null_mut())
    }

    /// RAII guard for a temporary `cozy_ggml_borrowed_cpu_buft_new` buffer type passed in
    /// `llama_model_params::tensor_buft_overrides` during `llama_model_init_from_user`.
    ///
    /// Every buffer returned by its `alloc_buffer_n` callback carries the immortal process-static
    /// `ggml_backend_cpu_buffer_type()` and holds its own strong `Arc<AlignedHostBuf>` lease, so
    /// dropping this guard right after `llama_model_init_from_user` returns is 100% sound.
    pub struct BorrowedCpuBuftGuard<'a> {
        #[cfg(cozy_llama_shim)]
        buft: *mut ffi::GgmlBackendBufferType,
        #[cfg(cozy_llama_shim)]
        _resolver: Box<BorrowedCpuResolver>,
        _marker: std::marker::PhantomData<&'a ()>,
    }

    impl<'a> BorrowedCpuBuftGuard<'a> {
        /// Create a borrowed-CPU placement buffer type backed by cached pageable buffers in
        /// `weights` for zero-copy warm reloads.
        pub fn from_pinned_weights(weights: &'a PinnedModelWeights) -> Option<Self> {
            #[cfg(cozy_llama_shim)]
            {
                if !weights.has_pageable_tensors() {
                    return None;
                }
                let resolver = Box::new(BorrowedCpuResolver {
                    data: (weights as *const PinnedModelWeights).cast::<c_void>(),
                    resolve: resolve_from_pinned_weights,
                });
                let resolver_ptr = (&*resolver as *const BorrowedCpuResolver)
                    .cast::<c_void>()
                    .cast_mut();
                // SAFETY: `resolver` stays pinned on the heap inside `Self` until after
                // `cozy_ggml_borrowed_cpu_buft_free(buft)` runs in `Drop`.
                let buft = unsafe {
                    ffi::cozy_ggml_borrowed_cpu_buft_new(
                        Some(place_borrowed_cpu_tensors),
                        resolver_ptr,
                    )
                };
                if buft.is_null() {
                    return None;
                }
                Some(Self {
                    buft,
                    _resolver: resolver,
                    _marker: std::marker::PhantomData,
                })
            }
            #[cfg(not(cozy_llama_shim))]
            {
                let _ = weights;
                None
            }
        }

        /// Create a borrowed-CPU placement buffer type that allocates each PLE tensor ONCE inside
        /// `fill_ctx`'s `PinnedModelWeightsBuilder` during cold load so `llama_model` and the
        /// host cache share one single aligned buffer with zero duplicate allocation.
        pub fn from_fill_context<'b>(fill_ctx: &'a FillContext<'b>) -> Option<Self> {
            #[cfg(cozy_llama_shim)]
            {
                if !fill_ctx.has_pageable_builder() {
                    return None;
                }
                let resolver = Box::new(BorrowedCpuResolver {
                    data: (fill_ctx as *const FillContext<'b>).cast::<c_void>(),
                    resolve: resolve_from_fill_context,
                });
                let resolver_ptr = (&*resolver as *const BorrowedCpuResolver)
                    .cast::<c_void>()
                    .cast_mut();
                // SAFETY: `resolver` stays pinned on the heap inside `Self` until after
                // `cozy_ggml_borrowed_cpu_buft_free(buft)` runs in `Drop`.
                let buft = unsafe {
                    ffi::cozy_ggml_borrowed_cpu_buft_new(
                        Some(place_borrowed_cpu_tensors),
                        resolver_ptr,
                    )
                };
                if buft.is_null() {
                    return None;
                }
                Some(Self {
                    buft,
                    _resolver: resolver,
                    _marker: std::marker::PhantomData,
                })
            }
            #[cfg(not(cozy_llama_shim))]
            {
                let _ = fill_ctx;
                None
            }
        }

        /// Raw `ggml_backend_buffer_type_t` pointer valid for the lifetime of this guard.
        #[inline]
        pub fn as_buft(&self) -> *mut ffi::GgmlBackendBufferType {
            #[cfg(cozy_llama_shim)]
            {
                self.buft
            }
            #[cfg(not(cozy_llama_shim))]
            {
                std::ptr::null_mut()
            }
        }
    }

    impl Drop for BorrowedCpuBuftGuard<'_> {
        fn drop(&mut self) {
            #[cfg(cozy_llama_shim)]
            if !self.buft.is_null() {
                // SAFETY: `self.buft` was created by `cozy_ggml_borrowed_cpu_buft_new` and is
                // freed once here before `self._resolver` is dropped.
                unsafe {
                    ffi::cozy_ggml_borrowed_cpu_buft_free(self.buft);
                }
                self.buft = std::ptr::null_mut();
            }
        }
    }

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
    struct FillState<'a> {
        staging_pool: Vec<Vec<u8>>,
        error: Option<String>,
        cache_writer: Option<&'a mut crate::gguf_cache::GgufWriteThroughSession>,
        pinned_builder: Option<&'a mut PinnedModelWeightsBuilder>,
        async_uploader: Option<AsyncH2dUploader>,
    }

    /// Context passed as `set_tensor_data_ud` to `llama_model_init_from_user`.
    ///
    /// Disk reads and transcoding execute completely outside the internal mutex (and overlap with
    /// GPU uploads via [`TensorPrefetcher`]), while shared bookkeeping (`cache_writer`,
    /// `pinned_builder`, `async_uploader`, `error`) stays mutex-synchronized so `fill_tensor_data`
    /// remains data-race-free even if `libllama` invokes callbacks concurrently.
    pub struct FillContext<'a> {
        pub checkpoint: &'a Checkpoint,
        pub plan: &'a GgufMetadataPlan,
        pub lora: Option<&'a crate::lora::LoraOverlay>,
        cpu_buft: usize,
        cuda_buft: usize,
        prefetch: Option<TensorPrefetcher>,
        filled_bytes: AtomicU64,
        disk_to_host_ns: AtomicU64,
        host_to_device_ns: AtomicU64,
        has_error: AtomicBool,
        state: Mutex<FillState<'a>>,
    }

    impl<'a> FillContext<'a> {
        pub fn new(checkpoint: &'a Checkpoint, plan: &'a GgufMetadataPlan) -> Self {
            Self::new_with_cache_lora_pinned_and_device(checkpoint, plan, None, None, None, None)
        }

        pub fn new_with_cache(
            checkpoint: &'a Checkpoint,
            plan: &'a GgufMetadataPlan,
            cache_writer: Option<&'a mut crate::gguf_cache::GgufWriteThroughSession>,
        ) -> Self {
            Self::new_with_cache_lora_pinned_and_device(
                checkpoint,
                plan,
                cache_writer,
                None,
                None,
                None,
            )
        }

        pub fn new_with_cache_and_lora(
            checkpoint: &'a Checkpoint,
            plan: &'a GgufMetadataPlan,
            cache_writer: Option<&'a mut crate::gguf_cache::GgufWriteThroughSession>,
            lora: Option<&'a crate::lora::LoraOverlay>,
        ) -> Self {
            Self::new_with_cache_lora_pinned_and_device(
                checkpoint,
                plan,
                cache_writer,
                lora,
                None,
                None,
            )
        }

        pub fn new_with_cache_lora_and_pinned(
            checkpoint: &'a Checkpoint,
            plan: &'a GgufMetadataPlan,
            cache_writer: Option<&'a mut crate::gguf_cache::GgufWriteThroughSession>,
            lora: Option<&'a crate::lora::LoraOverlay>,
            pinned_builder: Option<&'a mut PinnedModelWeightsBuilder>,
        ) -> Self {
            Self::new_with_cache_lora_pinned_and_device(
                checkpoint,
                plan,
                cache_writer,
                lora,
                pinned_builder,
                None,
            )
        }

        pub fn new_with_cache_lora_pinned_and_device(
            checkpoint: &'a Checkpoint,
            plan: &'a GgufMetadataPlan,
            cache_writer: Option<&'a mut crate::gguf_cache::GgufWriteThroughSession>,
            lora: Option<&'a crate::lora::LoraOverlay>,
            pinned_builder: Option<&'a mut PinnedModelWeightsBuilder>,
            async_cuda_device: Option<i32>,
        ) -> Self {
            let (async_uploader, cuda_buft) = match (async_cuda_device, pinned_builder.is_some()) {
                (Some(dev), true) => match AsyncH2dUploader::try_new(dev) {
                    Some(uploader) => (Some(uploader), resolve_cuda_buft(dev)),
                    None => (None, 0),
                },
                _ => (None, 0),
            };
            // SAFETY: `ggml_backend_cpu_buffer_type()` returns a process-static buffer type pointer.
            let cpu_buft = unsafe { ffi::ggml_backend_cpu_buffer_type() as usize };
            let prefetch = if pinned_builder.is_none() && plan.tensors.len() > 1 {
                TensorPrefetcher::from_live_host_budget()
            } else {
                None
            };
            Self {
                checkpoint,
                plan,
                lora,
                cpu_buft,
                cuda_buft,
                prefetch,
                filled_bytes: AtomicU64::new(0),
                disk_to_host_ns: AtomicU64::new(0),
                host_to_device_ns: AtomicU64::new(0),
                has_error: AtomicBool::new(false),
                state: Mutex::new(FillState {
                    cache_writer,
                    pinned_builder,
                    async_uploader,
                    ..FillState::default()
                }),
            }
        }

        /// Run `f` (typically `llama_model_init_from_user`) with background lookahead prefetch
        /// workers active, guaranteeing clean shutdown and thread join before returning.
        pub fn run_with_prefetch<R>(&self, f: impl FnOnce() -> R) -> R {
            if let Some(ref prefetcher) = self.prefetch {
                prefetcher.run_scoped(self.checkpoint, self.plan, self.lora, f)
            } else {
                f()
            }
        }

        fn record_error(&self, msg: String) {
            self.has_error.store(true, Ordering::Release);
            if let Some(ref prefetcher) = self.prefetch {
                prefetcher.stop();
            }
            match self.state.lock() {
                Ok(mut st) => {
                    if st.error.is_none() {
                        st.error = Some(msg);
                    }
                }
                Err(mut poisoned) => {
                    let st = poisoned.get_mut();
                    if st.error.is_none() {
                        st.error = Some(msg);
                    }
                }
            }
        }

        fn take_staging(&self, nbytes: usize) -> Vec<u8> {
            let mut buf = self
                .state
                .lock()
                .ok()
                .and_then(|mut st| st.staging_pool.pop())
                .unwrap_or_default();
            if buf.len() < nbytes {
                if buf.capacity() < nbytes {
                    // Drop prior buffer before allocating larger so peak host RSS never doubles.
                    buf = Vec::new();
                    if nbytes >= 16 * 1024 * 1024 {
                        buf.reserve_exact(nbytes);
                    } else {
                        buf.reserve(nbytes);
                    }
                }
                buf.resize(nbytes, 0);
            }
            buf
        }

        fn return_staging(&self, buf: Vec<u8>) {
            if buf.capacity() == 0 || buf.capacity() > super::PREFETCH_MAX_TENSOR_BYTES {
                return;
            }
            if let Ok(mut st) = self.state.lock()
                && st.staging_pool.len() < 4
            {
                st.staging_pool.push(buf);
            }
        }

        /// Returns `true` when an attached `PinnedModelWeightsBuilder` has a positive pageable
        /// budget for zero-copy CPU PLE allocation.
        pub fn has_pageable_builder(&self) -> bool {
            match self.state.lock() {
                Ok(st) => st
                    .pinned_builder
                    .as_deref()
                    .is_some_and(|b| b.pageable_budget_bytes() > 0),
                Err(_) => false,
            }
        }

        /// Allocate or reuse a 64-byte-aligned pageable buffer inside the attached builder for
        /// zero-copy CPU placement during cold load.
        pub fn prepare_pageable_aligned(
            &self,
            name: &str,
            nbytes: usize,
        ) -> Option<Arc<AlignedHostBuf>> {
            let mut st = self.state.lock().ok()?;
            st.pinned_builder
                .as_deref_mut()?
                .prepare_pageable_aligned(name, nbytes)
        }

        /// Synchronize any pipelined async H2D copies queued during `llama_model_init_from_user`.
        ///
        /// MUST be called unconditionally right after `llama_model_init_from_user` returns (on
        /// both success and error paths) so every DMA read from pinned slots completes before
        /// `pinned_builder` is released or inference begins.
        pub fn finish_async_uploads(&self) -> std::result::Result<(), String> {
            let mut st = match self.state.lock() {
                Ok(g) => g,
                Err(_) => return Err("fill_tensor_data mutex poisoned".into()),
            };
            if let Some(uploader) = st.async_uploader.as_mut() {
                let t_sync = std::time::Instant::now();
                let res = uploader.synchronize();
                let sync_ns = u64::try_from(t_sync.elapsed().as_nanos()).unwrap_or(u64::MAX);
                self.host_to_device_ns.fetch_add(sync_ns, Ordering::Relaxed);
                if let Err(code) = res {
                    let msg = format!("cuStreamSynchronize failed during cold H2D upload: {code}");
                    self.has_error.store(true, Ordering::Release);
                    if st.error.is_none() {
                        st.error = Some(msg.clone());
                    }
                    return Err(msg);
                }
            }
            Ok(())
        }

        pub fn filled_bytes(&self) -> u64 {
            self.filled_bytes.load(Ordering::Acquire)
        }

        pub fn disk_to_host_ms(&self) -> f64 {
            let direct_ns = self.disk_to_host_ns.load(Ordering::Acquire);
            let prefetch_ns = self
                .prefetch
                .as_ref()
                .map_or(0, TensorPrefetcher::disk_to_host_ns);
            (direct_ns.saturating_add(prefetch_ns) as f64) / 1_000_000.0
        }

        pub fn host_to_device_ms(&self) -> f64 {
            (self.host_to_device_ns.load(Ordering::Acquire) as f64) / 1_000_000.0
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
    /// bytes from TensorFS directly into `tensor` without holding locks during disk I/O.
    ///
    /// - Ordinary pageable CPU tensors (`ggml_backend_cpu_buffer_type`, guaranteed non-pinned via
    ///   `no_host = true` per `#4682`): read TensorFS chunks in parallel straight into
    ///   `tensor->data` with zero staging allocation and zero extra host memcpy.
    /// - GPU tensors (when no `PinnedModelWeightsBuilder` is attached): consume overlapped
    ///   background-prefetched pageable buffers from [`TensorPrefetcher`] and upload directly via
    ///   `ggml_backend_tensor_set` (zero middle host copy), falling back to bounded 32 MiB chunked
    ///   streaming for huge direct tensors.
    /// - Never unwinds across the C ABI boundary and checks `ggml_get_name` for NULL.
    ///
    /// # Safety
    /// `tensor` must be null or a valid `ggml_tensor*`, and `user_data` must be null or point to
    /// a live `FillContext` outliving the `llama_model_init_from_user` call.
    pub unsafe extern "C" fn fill_tensor_data(tensor: *mut ffi::GgmlTensor, user_data: *mut c_void) {
        if tensor.is_null() || user_data.is_null() {
            return;
        }
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            // SAFETY: Caller guarantees `user_data` points to a live `FillContext`.
            let ctx = unsafe { &*(user_data as *const FillContext<'_>) };
            if ctx.has_error.load(Ordering::Acquire) {
                return;
            }
            // SAFETY: `tensor` is non-null and valid per `llama_model_init_from_user`.
            let name_ptr = unsafe { ffi::ggml_get_name(tensor) };
            if name_ptr.is_null() {
                ctx.record_error("ggml_get_name returned null".into());
                return;
            }
            // SAFETY: `name_ptr` is non-null and NUL-terminated per `ggml_get_name`.
            let name = unsafe { CStr::from_ptr(name_ptr) }
                .to_string_lossy()
                .into_owned();
            // SAFETY: `tensor` is non-null and valid per `llama_model_init_from_user`.
            let nbytes = unsafe { ffi::ggml_nbytes(tensor) };

            // Inspect whether an optional `PinnedModelWeightsBuilder` is attached (takes lock
            // briefly ONLY to inspect metadata — never held during disk I/O).
            let (pinned_slot_meta, borrowed_ple_status, has_pageable_fallback, has_cache_writer) = {
                let st = match ctx.state.lock() {
                    Ok(g) => g,
                    Err(_) => return,
                };
                if st.error.is_some() {
                    return;
                }
                let p_meta = st
                    .pinned_builder
                    .as_deref()
                    .and_then(|b| b.slot_meta(&name, nbytes));
                let ple_status = if p_meta.is_none() {
                    st.pinned_builder
                        .as_deref()
                        .and_then(|b| b.pageable_aligned_status(&name, nbytes))
                } else {
                    None
                };
                let pageable_fb = p_meta.is_none()
                    && ple_status.is_none()
                    && st
                        .pinned_builder
                        .as_deref()
                        .is_some_and(|b| {
                            b.pageable_budget_bytes() > 0
                                && crate::engine::is_ple_embedding_tensor(&name)
                        });
                (p_meta, ple_status, pageable_fb, st.cache_writer.is_some())
            };

            // Path 1: Explicit `PinnedModelWeightsBuilder` attached (writes into uninitialized
            // pinned slots via pageable staging so kernel `pread()` NEVER touches `cuMemHostAlloc`
            // pages per `#4682`, releasing the mutex during disk I/O).
            if let Some((already_written, _, _)) = pinned_slot_meta {
                if !already_written {
                    if nbytes > super::DIRECT_STREAM_THRESHOLD_BYTES
                        && ctx.plan.can_stream_direct_tensor(&name, ctx.lora)
                    {
                        let chunk_cap = super::DIRECT_STREAM_CHUNK_BYTES.min(nbytes);
                        let mut staging = ctx.take_staging(chunk_cap);
                        let mut disk_ns = 0u64;
                        let mut chunk_start = std::time::Instant::now();
                        let stream_res = ctx.plan.stream_direct_tensor_chunks(
                            ctx.checkpoint,
                            &name,
                            nbytes as u64,
                            &mut staging[..chunk_cap],
                            |offset, slice| {
                                let read_elapsed = u64::try_from(chunk_start.elapsed().as_nanos())
                                    .unwrap_or(u64::MAX);
                                disk_ns = disk_ns.saturating_add(read_elapsed);
                                if let Ok(mut st) = ctx.state.lock()
                                    && let Some(builder) = st.pinned_builder.as_deref_mut()
                                {
                                    let _ = builder.write_slot_chunk(&name, offset as usize, slice);
                                }
                                chunk_start = std::time::Instant::now();
                                Ok(())
                            },
                        );
                        ctx.return_staging(staging);
                        if let Err(err) = stream_res {
                            ctx.record_error(format!("{name}: {err}"));
                            return;
                        }
                        ctx.disk_to_host_ns.fetch_add(disk_ns, Ordering::Relaxed);
                        if has_cache_writer
                            && let Ok(mut st) = ctx.state.lock()
                        {
                            let st_ref = &mut *st;
                            if let (Some(builder), Some(writer)) = (
                                st_ref.pinned_builder.as_deref(),
                                st_ref.cache_writer.as_deref_mut(),
                            ) && let Some(slot) = builder.written_slot_slice(&name, nbytes)
                            {
                                writer.write_tensor(&name, slot);
                            }
                        }
                    } else {
                        let mut staging = ctx.take_staging(nbytes);
                        let t_read = std::time::Instant::now();
                        let read_res = ctx.plan.read_tensor_bytes_with_lora(
                            ctx.checkpoint,
                            ctx.lora,
                            &name,
                            &mut staging[..nbytes],
                        );
                        let read_ns =
                            u64::try_from(t_read.elapsed().as_nanos()).unwrap_or(u64::MAX);
                        ctx.disk_to_host_ns.fetch_add(read_ns, Ordering::Relaxed);
                        if let Err(err) = read_res {
                            ctx.return_staging(staging);
                            ctx.record_error(format!("{name}: {err}"));
                            return;
                        }
                        if let Ok(mut st) = ctx.state.lock() {
                            let st_ref = &mut *st;
                            if let Some(writer) = st_ref.cache_writer.as_deref_mut() {
                                writer.write_tensor(&name, &staging[..nbytes]);
                            }
                            if let Some(builder) = st_ref.pinned_builder.as_deref_mut() {
                                let _ = builder.write_slot(&name, &staging[..nbytes]);
                            }
                        }
                        ctx.return_staging(staging);
                    }
                }
                let t_h2d = std::time::Instant::now();
                let mut uploaded_async = false;
                // SAFETY: `tensor` is non-null and valid per `llama_model_init_from_user`.
                let cuda_dst = unsafe { try_cuda_device_ptr(tensor, ctx.cuda_buft) };
                if let Ok(mut st) = ctx.state.lock() {
                    let st_ref = &mut *st;
                    if let Some(builder) = st_ref.pinned_builder.as_deref_mut()
                        && let Some(slot_ptr) =
                            builder.written_slot_slice(&name, nbytes).map(|s| s.as_ptr())
                    {
                        if let Some(dst_dev_ptr) = cuda_dst
                            && !crate::engine::is_ple_embedding_tensor(&name)
                            && let Some(uploader) = st_ref.async_uploader.as_mut()
                        {
                            // SAFETY: `dst_dev_ptr` is a valid device allocation on the target
                            // CUDA GPU of `nbytes` bytes; `slot_ptr` points to `nbytes` page-locked
                            // bytes inside `PinnedModelWeightsBuilder` that remain immutable until
                            // after `finish_async_uploads()` synchronizes.
                            match unsafe {
                                uploader.enqueue_htod(
                                    dst_dev_ptr,
                                    slot_ptr.cast::<c_void>(),
                                    nbytes,
                                )
                            } {
                                Ok(()) => {
                                    uploaded_async = true;
                                }
                                Err(code) => {
                                    tracing::warn!(
                                        tensor = %name,
                                        code,
                                        "async H2D enqueue failed during cold load; falling back to synchronous ggml_backend_tensor_set"
                                    );
                                    let _ = uploader.synchronize();
                                    st_ref.async_uploader = None;
                                }
                            }
                        }
                        if !uploaded_async {
                            // SAFETY: `slot_ptr` points to `nbytes` initialized page-locked bytes.
                            unsafe {
                                ffi::ggml_backend_tensor_set(
                                    tensor,
                                    slot_ptr.cast(),
                                    0,
                                    nbytes,
                                );
                            }
                        }
                        builder.mark_written(&name);
                    }
                }
                let h2d_ns = u64::try_from(t_h2d.elapsed().as_nanos()).unwrap_or(u64::MAX);
                ctx.host_to_device_ns.fetch_add(h2d_ns, Ordering::Relaxed);
                ctx.filled_bytes.fetch_add(nbytes as u64, Ordering::Relaxed);
                return;
            }

            // Path 2: Zero-copy CPU PLE cold-load path via `BorrowedCpuBuftGuard` (ordinary
            // page-aligned anonymous mmap, never `cuMemHostAlloc`; disk I/O runs unlocked).
            if let Some((already_written, arc_buf)) = borrowed_ple_status
                && {
                    // SAFETY: `tensor` is non-null and valid per `llama_model_init_from_user`.
                    unsafe { (*tensor).data == arc_buf.as_ptr().cast_mut().cast::<c_void>() }
                }
            {
                if !already_written {
                    let t_read = std::time::Instant::now();
                    // SAFETY: `arc_buf` owns `nbytes` writable pageable bytes allocated with
                    // read/write provenance (`mmap` / `alloc_zeroed`), and neither `llama_model`
                    // nor `PinnedModelWeights` reads `arc_buf` until after this write completes.
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(arc_buf.as_mut_ptr_raw(), nbytes)
                    };
                    if let Err(err) = ctx.plan.read_tensor_bytes_with_lora(
                        ctx.checkpoint,
                        ctx.lora,
                        &name,
                        dst,
                    ) {
                        ctx.record_error(format!("{name}: {err}"));
                        return;
                    }
                    let read_ns = u64::try_from(t_read.elapsed().as_nanos()).unwrap_or(u64::MAX);
                    ctx.disk_to_host_ns.fetch_add(read_ns, Ordering::Relaxed);
                    if let Ok(mut st) = ctx.state.lock() {
                        let st_ref = &mut *st;
                        if let Some(writer) = st_ref.cache_writer.as_deref_mut() {
                            writer.write_tensor(&name, arc_buf.as_slice());
                        }
                        if let Some(builder) = st_ref.pinned_builder.as_deref_mut() {
                            builder.mark_pageable_written(&name);
                        }
                    }
                }
                ctx.filled_bytes.fetch_add(nbytes as u64, Ordering::Relaxed);
                return;
            }

            // Path 3: Secondary fallback for CPU-resident PLE / Engram tables when the shim
            // borrowed CPU buffer type is unavailable.
            if has_pageable_fallback {
                let mut handled_pageable = false;
                let mut pageable_err: Option<String> = None;
                if let Ok(mut st) = ctx.state.lock() {
                    let st_ref = &mut *st;
                    if let Some(builder) = st_ref.pinned_builder.as_deref_mut() {
                        let copy_outcome = if let Some((already_written, slot)) =
                            builder.pageable_slot_mut(&name, nbytes)
                        {
                            if !already_written {
                                let t_read = std::time::Instant::now();
                                if let Err(err) = ctx.plan.read_tensor_bytes_with_lora(
                                    ctx.checkpoint,
                                    ctx.lora,
                                    &name,
                                    slot,
                                ) {
                                    Err(format!("{name}: {err}"))
                                } else {
                                    let read_ns = u64::try_from(t_read.elapsed().as_nanos())
                                        .unwrap_or(u64::MAX);
                                    ctx.disk_to_host_ns.fetch_add(read_ns, Ordering::Relaxed);
                                    if let Some(writer) = st_ref.cache_writer.as_deref_mut() {
                                        writer.write_tensor(&name, slot);
                                    }
                                    let t_h2d = std::time::Instant::now();
                                    // SAFETY: `slot` is a pageable slice holding `nbytes` bytes.
                                    unsafe {
                                        ffi::ggml_backend_tensor_set(
                                            tensor,
                                            slot.as_ptr().cast(),
                                            0,
                                            nbytes,
                                        );
                                    }
                                    let h2d_ns = u64::try_from(t_h2d.elapsed().as_nanos())
                                        .unwrap_or(u64::MAX);
                                    ctx.host_to_device_ns.fetch_add(h2d_ns, Ordering::Relaxed);
                                    Ok(true)
                                }
                            } else {
                                let t_h2d = std::time::Instant::now();
                                // SAFETY: `slot` is a pageable slice holding `nbytes` bytes.
                                unsafe {
                                    ffi::ggml_backend_tensor_set(
                                        tensor,
                                        slot.as_ptr().cast(),
                                        0,
                                        nbytes,
                                    );
                                }
                                let h2d_ns = u64::try_from(t_h2d.elapsed().as_nanos())
                                    .unwrap_or(u64::MAX);
                                ctx.host_to_device_ns.fetch_add(h2d_ns, Ordering::Relaxed);
                                Ok(true)
                            }
                        } else {
                            Ok(false)
                        };
                        match copy_outcome {
                            Ok(true) => {
                                builder.mark_pageable_written(&name);
                                ctx.filled_bytes.fetch_add(nbytes as u64, Ordering::Relaxed);
                                handled_pageable = true;
                            }
                            Ok(false) => {}
                            Err(msg) => {
                                pageable_err = Some(msg);
                            }
                        }
                    }
                }
                if let Some(err) = pageable_err {
                    ctx.record_error(err);
                    return;
                }
                if handled_pageable {
                    return;
                }
            }

            // Path 4 (Cold direct-to-CPU-tensor zero-copy fast path): when `tensor` lives in
            // ordinary pageable `ggml_backend_cpu_buffer_type()` RAM (NEVER `CUDA_Host` pinned
            // memory per `#4682`, NEVER `CPU_REPACK`), read TensorFS bytes directly into
            // `tensor->data` in parallel with ZERO staging allocation, ZERO middle copy, and ZERO
            // mutex held during disk I/O!
            // SAFETY: `tensor` is non-null and valid per `llama_model_init_from_user`.
            if let Some(cpu_ptr) = unsafe { try_plain_cpu_host_ptr(tensor, ctx.cpu_buft) } {
                if let Some(prefetch_res) = ctx
                    .prefetch
                    .as_ref()
                    .and_then(|p| p.take_or_claim(ctx.plan, &name))
                {
                    let buf = match prefetch_res {
                        Ok(b) => b,
                        Err(err) => {
                            ctx.record_error(format!("{name}: {err}"));
                            return;
                        }
                    };
                    if buf.len() != nbytes {
                        ctx.record_error(format!(
                            "{name}: prefetched byte length {} != ggml_nbytes {nbytes}",
                            buf.len()
                        ));
                        return;
                    }
                    if has_cache_writer
                        && let Ok(mut st) = ctx.state.lock()
                        && let Some(writer) = st.cache_writer.as_deref_mut()
                    {
                        writer.write_tensor(&name, &buf[..nbytes]);
                    }
                    let t_copy = std::time::Instant::now();
                    // SAFETY: `cpu_ptr` is `tensor->data` in ordinary pageable CPU RAM owning
                    // `nbytes` writable bytes, disjoint from `buf` (`buf.len() == nbytes`).
                    unsafe {
                        std::ptr::copy_nonoverlapping(buf.as_ptr(), cpu_ptr, nbytes);
                    }
                    let copy_ns = u64::try_from(t_copy.elapsed().as_nanos()).unwrap_or(u64::MAX);
                    ctx.host_to_device_ns.fetch_add(copy_ns, Ordering::Relaxed);
                    if let Some(ref p) = ctx.prefetch {
                        p.recycle_buf(buf);
                    }
                    ctx.filled_bytes.fetch_add(nbytes as u64, Ordering::Relaxed);
                    return;
                }

                let t_read = std::time::Instant::now();
                // SAFETY: `cpu_ptr` is `tensor->data` in ordinary pageable CPU RAM owning `nbytes`
                // writable bytes during `llama_model_init_from_user` construction.
                let dst = unsafe { std::slice::from_raw_parts_mut(cpu_ptr, nbytes) };
                if let Err(err) =
                    ctx.plan
                        .read_tensor_bytes_with_lora(ctx.checkpoint, ctx.lora, &name, dst)
                {
                    ctx.record_error(format!("{name}: {err}"));
                    return;
                }
                let read_ns = u64::try_from(t_read.elapsed().as_nanos()).unwrap_or(u64::MAX);
                ctx.disk_to_host_ns.fetch_add(read_ns, Ordering::Relaxed);
                if has_cache_writer
                    && let Ok(mut st) = ctx.state.lock()
                    && let Some(writer) = st.cache_writer.as_deref_mut()
                {
                    writer.write_tensor(&name, dst);
                }
                ctx.filled_bytes.fetch_add(nbytes as u64, Ordering::Relaxed);
                return;
            }

            // Path 5 (Cold GPU / generic direct upload with overlapped background prefetch):
            // Consume prefetched pageable buffer when ready (overlapping NVMe reads + transcoding
            // with PCIe H2D DMA, ZERO middle host copy!), or read directly without holding any
            // lock during disk I/O.
            if let Some(prefetch_res) = ctx
                .prefetch
                .as_ref()
                .and_then(|p| p.take_or_claim(ctx.plan, &name))
            {
                let buf = match prefetch_res {
                    Ok(b) => b,
                    Err(err) => {
                        ctx.record_error(format!("{name}: {err}"));
                        return;
                    }
                };
                if buf.len() != nbytes {
                    ctx.record_error(format!(
                        "{name}: prefetched byte length {} != ggml_nbytes {nbytes}",
                        buf.len()
                    ));
                    return;
                }
                if has_cache_writer
                    && let Ok(mut st) = ctx.state.lock()
                    && let Some(writer) = st.cache_writer.as_deref_mut()
                {
                    writer.write_tensor(&name, &buf[..nbytes]);
                }
                let t_h2d = std::time::Instant::now();
                // SAFETY: `buf[..nbytes]` holds the exact initialized bytes for `tensor`.
                unsafe {
                    ffi::ggml_backend_tensor_set(tensor, buf.as_ptr().cast(), 0, nbytes);
                }
                let h2d_ns = u64::try_from(t_h2d.elapsed().as_nanos()).unwrap_or(u64::MAX);
                ctx.host_to_device_ns.fetch_add(h2d_ns, Ordering::Relaxed);
                if let Some(ref p) = ctx.prefetch {
                    p.recycle_buf(buf);
                }
                ctx.filled_bytes.fetch_add(nbytes as u64, Ordering::Relaxed);
                return;
            }

            if !has_cache_writer
                && nbytes > super::DIRECT_STREAM_THRESHOLD_BYTES
                && ctx.plan.can_stream_direct_tensor(&name, ctx.lora)
            {
                // Bounded-RAM chunked streaming for huge direct tensors (e.g. >256 MiB embeddings
                // or Qwen4 PLE on non-plain-CPU buffers) keeping staging <= 32 MiB.
                let chunk_cap = super::DIRECT_STREAM_CHUNK_BYTES.min(nbytes);
                let mut staging = ctx.take_staging(chunk_cap);
                let mut disk_ns = 0u64;
                let mut h2d_ns = 0u64;
                let mut chunk_start = std::time::Instant::now();
                let stream_res = ctx.plan.stream_direct_tensor_chunks(
                    ctx.checkpoint,
                    &name,
                    nbytes as u64,
                    &mut staging[..chunk_cap],
                    |offset, slice| {
                        let read_elapsed =
                            u64::try_from(chunk_start.elapsed().as_nanos()).unwrap_or(u64::MAX);
                        disk_ns = disk_ns.saturating_add(read_elapsed);

                        let t_h2d = std::time::Instant::now();
                        // SAFETY: `offset + slice.len() <= nbytes` is guaranteed by
                        // `stream_direct_tensor_chunks` after matching `info.nbytes == nbytes`.
                        unsafe {
                            ffi::ggml_backend_tensor_set(
                                tensor,
                                slice.as_ptr().cast(),
                                offset as usize,
                                slice.len(),
                            );
                        }
                        let copy_elapsed =
                            u64::try_from(t_h2d.elapsed().as_nanos()).unwrap_or(u64::MAX);
                        h2d_ns = h2d_ns.saturating_add(copy_elapsed);
                        chunk_start = std::time::Instant::now();
                        Ok(())
                    },
                );
                ctx.return_staging(staging);
                if let Err(err) = stream_res {
                    ctx.record_error(format!("{name}: {err}"));
                    return;
                }
                ctx.disk_to_host_ns.fetch_add(disk_ns, Ordering::Relaxed);
                ctx.host_to_device_ns.fetch_add(h2d_ns, Ordering::Relaxed);
                ctx.filled_bytes.fetch_add(nbytes as u64, Ordering::Relaxed);
                return;
            }

            let mut staging = ctx.take_staging(nbytes);
            let t_read = std::time::Instant::now();
            let read_res = ctx.plan.read_tensor_bytes_with_lora(
                ctx.checkpoint,
                ctx.lora,
                &name,
                &mut staging[..nbytes],
            );
            let read_ns = u64::try_from(t_read.elapsed().as_nanos()).unwrap_or(u64::MAX);
            ctx.disk_to_host_ns.fetch_add(read_ns, Ordering::Relaxed);
            if let Err(err) = read_res {
                ctx.return_staging(staging);
                ctx.record_error(format!("{name}: {err}"));
                return;
            }

            if has_cache_writer
                && let Ok(mut st) = ctx.state.lock()
                && let Some(writer) = st.cache_writer.as_deref_mut()
            {
                writer.write_tensor(&name, &staging[..nbytes]);
            }

            let t_h2d = std::time::Instant::now();
            // SAFETY: `staging[..nbytes]` holds the exact tensor bytes for `tensor`.
            unsafe {
                ffi::ggml_backend_tensor_set(tensor, staging.as_ptr().cast(), 0, nbytes);
            }
            let h2d_ns = u64::try_from(t_h2d.elapsed().as_nanos()).unwrap_or(u64::MAX);
            ctx.host_to_device_ns.fetch_add(h2d_ns, Ordering::Relaxed);
            ctx.return_staging(staging);
            ctx.filled_bytes.fetch_add(nbytes as u64, Ordering::Relaxed);
        }));
        if outcome.is_err() {
            let _ = catch_unwind(AssertUnwindSafe(|| {
                // SAFETY: `user_data` was verified non-null above and points to `FillContext`.
                let ctx = unsafe { &*(user_data as *const FillContext<'_>) };
                ctx.record_error("panic inside fill_tensor_data".into());
            }));
        }
    }

    /// Context passed as `set_tensor_data_ud` to `llama_model_init_from_user` for zero-copy
    /// warm reloads directly from a cached [`PinnedModelWeights`] buffer in page-locked host RAM
    /// (via pipelined async H2D DMA + zero-copy borrowed CPU PLE buffers), with optional TensorFS
    /// fallback for uncached CPU-resident PLE / Engram embedding tables.
    pub struct PinnedFillContext<'a> {
        weights: &'a PinnedModelWeights,
        fallback_checkpoint: Option<&'a Checkpoint>,
        fallback_plan: Option<&'a GgufMetadataPlan>,
        fallback_lora: Option<&'a crate::lora::LoraOverlay>,
        fallback_staging: Mutex<Vec<u8>>,
        async_uploader: Mutex<Option<AsyncH2dUploader>>,
        cuda_buft: usize,
        filled_bytes: AtomicU64,
        zero_copy_cpu_bytes: AtomicU64,
        async_h2d_bytes: AtomicU64,
        host_to_device_ns: AtomicU64,
        error: Mutex<Option<String>>,
    }

    impl<'a> PinnedFillContext<'a> {
        pub fn new(weights: &'a PinnedModelWeights) -> Self {
            Self::new_with_fallback_and_device(weights, None, None, None, None)
        }

        pub fn new_with_fallback(
            weights: &'a PinnedModelWeights,
            fallback_checkpoint: Option<&'a Checkpoint>,
            fallback_plan: Option<&'a GgufMetadataPlan>,
            fallback_lora: Option<&'a crate::lora::LoraOverlay>,
        ) -> Self {
            Self::new_with_fallback_and_device(
                weights,
                fallback_checkpoint,
                fallback_plan,
                fallback_lora,
                None,
            )
        }

        pub fn new_with_fallback_and_device(
            weights: &'a PinnedModelWeights,
            fallback_checkpoint: Option<&'a Checkpoint>,
            fallback_plan: Option<&'a GgufMetadataPlan>,
            fallback_lora: Option<&'a crate::lora::LoraOverlay>,
            async_cuda_device: Option<i32>,
        ) -> Self {
            let (async_uploader, cuda_buft) = match async_cuda_device {
                Some(dev) => match AsyncH2dUploader::try_new(dev) {
                    Some(uploader) => (Some(uploader), resolve_cuda_buft(dev)),
                    None => (None, 0),
                },
                None => (None, 0),
            };
            Self {
                weights,
                fallback_checkpoint,
                fallback_plan,
                fallback_lora,
                fallback_staging: Mutex::new(Vec::new()),
                async_uploader: Mutex::new(async_uploader),
                cuda_buft,
                filled_bytes: AtomicU64::new(0),
                zero_copy_cpu_bytes: AtomicU64::new(0),
                async_h2d_bytes: AtomicU64::new(0),
                host_to_device_ns: AtomicU64::new(0),
                error: Mutex::new(None),
            }
        }

        pub fn filled_bytes(&self) -> u64 {
            self.filled_bytes.load(Ordering::Acquire)
        }

        /// Bytes satisfied via zero-copy CPU buffer borrowing (0 allocation, 0 page faults, 0 memcpy).
        pub fn zero_copy_cpu_bytes(&self) -> u64 {
            self.zero_copy_cpu_bytes.load(Ordering::Acquire)
        }

        /// Bytes uploaded to GPU VRAM via pipelined async `cuMemcpyHtoDAsync_v2`.
        pub fn async_h2d_bytes(&self) -> u64 {
            self.async_h2d_bytes.load(Ordering::Acquire)
        }

        pub fn host_to_device_ms(&self) -> f64 {
            (self.host_to_device_ns.load(Ordering::Acquire) as f64) / 1_000_000.0
        }

        /// Synchronize all pipelined async H2D copies queued during `llama_model_init_from_user`.
        ///
        /// MUST be called unconditionally right after `llama_model_init_from_user` returns so
        /// every DMA transfer from `self.weights` is globally visible before inference starts or
        /// before `self.weights` / `model` can be dropped.
        pub fn finish_async_uploads(&self) -> std::result::Result<(), String> {
            let mut guard = match self.async_uploader.lock() {
                Ok(g) => g,
                Err(_) => {
                    let msg = "fill_tensor_data_pinned async uploader mutex poisoned".to_owned();
                    self.record_error(msg.clone());
                    return Err(msg);
                }
            };
            if let Some(uploader) = guard.as_mut() {
                let t_sync = std::time::Instant::now();
                let res = uploader.synchronize();
                let sync_ns = u64::try_from(t_sync.elapsed().as_nanos()).unwrap_or(u64::MAX);
                self.host_to_device_ns.fetch_add(sync_ns, Ordering::Relaxed);
                if let Err(code) = res {
                    let msg =
                        format!("cuStreamSynchronize failed during pinned H2D reload: {code}");
                    self.record_error(msg.clone());
                    return Err(msg);
                }
            }
            Ok(())
        }

        pub fn error(&self) -> Option<String> {
            match self.error.lock() {
                Ok(g) => g.clone(),
                Err(poisoned) => poisoned
                    .into_inner()
                    .clone()
                    .or_else(|| Some("fill_tensor_data_pinned mutex poisoned".into())),
            }
        }

        fn record_error(&self, msg: String) {
            if let Ok(mut g) = self.error.lock()
                && g.is_none()
            {
                *g = Some(msg);
            }
        }
    }

    /// Zero-copy `set_tensor_data` callback for `llama_model_init_from_user` that passes a
    /// page-locked pointer (`pinned_buf.as_ptr().add(off)`) directly into
    /// `ggml_backend_tensor_set` — zero disk I/O, zero `mmap` page faults, zero `Vec<u8>`
    /// staging bounce, zero transcoding.
    ///
    /// # Safety
    /// `tensor` must be null or a valid `ggml_tensor*`, and `user_data` must be null or point to
    /// a live `PinnedFillContext` outliving the `llama_model_init_from_user` call.
    pub unsafe extern "C" fn fill_tensor_data_pinned(
        tensor: *mut ffi::GgmlTensor,
        user_data: *mut c_void,
    ) {
        if tensor.is_null() || user_data.is_null() {
            return;
        }
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            // SAFETY: Caller guarantees `user_data` points to a live `PinnedFillContext`.
            let ctx = unsafe { &*(user_data as *const PinnedFillContext<'_>) };
            if ctx.error().is_some() {
                return;
            }
            // SAFETY: `tensor` is non-null and valid per `llama_model_init_from_user`.
            let name_ptr = unsafe { ffi::ggml_get_name(tensor) };
            if name_ptr.is_null() {
                ctx.record_error("ggml_get_name returned null".into());
                return;
            }
            // SAFETY: `name_ptr` is non-null and NUL-terminated per `ggml_get_name`.
            let name = unsafe { CStr::from_ptr(name_ptr) }.to_string_lossy();
            // SAFETY: `tensor` is non-null and valid per `llama_model_init_from_user`.
            let nbytes = unsafe { ffi::ggml_nbytes(tensor) };
            let Some((off, len)) = ctx.weights.tensor_offset_and_len(name.as_ref()) else {
                if let Some(slice) = ctx.weights.pageable_tensor_slice(name.as_ref()) {
                    if slice.len() != nbytes {
                        ctx.record_error(format!(
                            "tensor `{name}` byte length mismatch in pageable PLE cache: cached {} B, expected {nbytes} B",
                            slice.len()
                        ));
                        return;
                    }
                    // Zero-copy borrow hit: `BorrowedCpuBuftGuard` already bound `tensor->data`
                    // directly to this `Arc<AlignedHostBuf>`, so zero allocation, zero page faults,
                    // and zero RAM-to-RAM `memcpy` are needed!
                    // SAFETY: `tensor` is non-null and valid per `llama_model_init_from_user`.
                    if unsafe { (*tensor).data == slice.as_ptr().cast_mut().cast::<c_void>() } {
                        ctx.zero_copy_cpu_bytes
                            .fetch_add(nbytes as u64, Ordering::Relaxed);
                        ctx.filled_bytes.fetch_add(nbytes as u64, Ordering::Relaxed);
                        return;
                    }
                    let t_copy = std::time::Instant::now();
                    // SAFETY: `slice` holds the exact `nbytes` bytes for `tensor` and
                    // `ctx.weights` outlives `llama_model_init_from_user`.
                    unsafe {
                        ffi::ggml_backend_tensor_set(tensor, slice.as_ptr().cast(), 0, nbytes);
                    }
                    let copy_ns =
                        u64::try_from(t_copy.elapsed().as_nanos()).unwrap_or(u64::MAX);
                    ctx.host_to_device_ns.fetch_add(copy_ns, Ordering::Relaxed);
                    ctx.filled_bytes
                        .fetch_add(nbytes as u64, Ordering::Relaxed);
                    return;
                }
                if crate::engine::is_ple_embedding_tensor(name.as_ref())
                    && let (Some(checkpoint), Some(plan)) =
                        (ctx.fallback_checkpoint, ctx.fallback_plan)
                {
                    let mut staging = match ctx.fallback_staging.lock() {
                        Ok(g) => g,
                        Err(_) => {
                            ctx.record_error(
                                "fill_tensor_data_pinned fallback staging mutex poisoned".into(),
                            );
                            return;
                        }
                    };
                    if nbytes > super::DIRECT_STREAM_THRESHOLD_BYTES
                        && plan.can_stream_direct_tensor(name.as_ref(), ctx.fallback_lora)
                    {
                        let chunk_cap = super::DIRECT_STREAM_CHUNK_BYTES.min(nbytes);
                        if staging.len() < chunk_cap {
                            staging.resize(chunk_cap, 0);
                        }
                        let mut copy_ns = 0u64;
                        let stream_res = plan.stream_direct_tensor_chunks(
                            checkpoint,
                            name.as_ref(),
                            nbytes as u64,
                            &mut staging[..chunk_cap],
                            |offset, slice| {
                                let t_copy = std::time::Instant::now();
                                // SAFETY: `offset + slice.len() <= nbytes` is guaranteed by
                                // `stream_direct_tensor_chunks` after checking `info.nbytes`.
                                unsafe {
                                    ffi::ggml_backend_tensor_set(
                                        tensor,
                                        slice.as_ptr().cast(),
                                        offset as usize,
                                        slice.len(),
                                    );
                                }
                                let elapsed =
                                    u64::try_from(t_copy.elapsed().as_nanos()).unwrap_or(u64::MAX);
                                copy_ns = copy_ns.saturating_add(elapsed);
                                Ok(())
                            },
                        );
                        if let Err(err) = stream_res {
                            ctx.record_error(format!("{name}: {err}"));
                            return;
                        }
                        ctx.host_to_device_ns.fetch_add(copy_ns, Ordering::Relaxed);
                        ctx.filled_bytes
                            .fetch_add(nbytes as u64, Ordering::Relaxed);
                        return;
                    }
                    if staging.len() < nbytes {
                        staging.resize(nbytes, 0);
                    }
                    if let Err(err) = plan.read_tensor_bytes_with_lora(
                        checkpoint,
                        ctx.fallback_lora,
                        name.as_ref(),
                        &mut staging[..nbytes],
                    ) {
                        ctx.record_error(format!("{name}: {err}"));
                        return;
                    }
                    let t_copy = std::time::Instant::now();
                    // SAFETY: `staging[..nbytes]` holds the exact bytes for `tensor`.
                    unsafe {
                        ffi::ggml_backend_tensor_set(
                            tensor,
                            staging.as_ptr().cast(),
                            0,
                            nbytes,
                        );
                    }
                    let copy_ns =
                        u64::try_from(t_copy.elapsed().as_nanos()).unwrap_or(u64::MAX);
                    ctx.host_to_device_ns.fetch_add(copy_ns, Ordering::Relaxed);
                    ctx.filled_bytes
                        .fetch_add(nbytes as u64, Ordering::Relaxed);
                    return;
                }
                ctx.record_error(format!(
                    "tensor `{name}` absent from pinned host-RAM weight cache"
                ));
                return;
            };
            if len != nbytes || off.checked_add(nbytes).is_none_or(|end| end > ctx.weights.byte_len())
            {
                ctx.record_error(format!(
                    "tensor `{name}` byte length mismatch in pinned cache: cached {len} B, expected {nbytes} B"
                ));
                return;
            }
            let t_h2d = std::time::Instant::now();
            // SAFETY: `off + nbytes <= ctx.weights.byte_len()` was verified above, and
            // `ctx.weights` owns a live page-locked host buffer outliving this callback and the
            // subsequent `finish_async_uploads()` barrier.
            let pinned_ptr = unsafe { ctx.weights.as_ptr().add(off).cast::<c_void>() };
            let mut uploaded_async = false;
            // SAFETY: `tensor` is non-null and valid per `llama_model_init_from_user`.
            let cuda_dst = unsafe { try_cuda_device_ptr(tensor, ctx.cuda_buft) };
            if let Some(dst_dev_ptr) = cuda_dst
                && !crate::engine::is_ple_embedding_tensor(name.as_ref())
                && let Ok(mut guard) = ctx.async_uploader.lock()
                && let Some(uploader) = guard.as_mut()
            {
                // SAFETY: `dst_dev_ptr` is valid device memory of `nbytes` bytes on the target
                // GPU, and `pinned_ptr` is page-locked immutable memory outliving `synchronize()`.
                match unsafe { uploader.enqueue_htod(dst_dev_ptr, pinned_ptr, nbytes) } {
                    Ok(()) => {
                        uploaded_async = true;
                    }
                    Err(code) => {
                        tracing::warn!(
                            tensor = %name,
                            code,
                            "async H2D enqueue failed during pinned reload; falling back to synchronous ggml_backend_tensor_set"
                        );
                        let _ = uploader.synchronize();
                        *guard = None;
                    }
                }
            }
            if uploaded_async {
                ctx.async_h2d_bytes
                    .fetch_add(nbytes as u64, Ordering::Relaxed);
            } else {
                // SAFETY: `pinned_ptr` points to `nbytes` valid bytes inside `ctx.weights`.
                unsafe {
                    ffi::ggml_backend_tensor_set(tensor, pinned_ptr, 0, nbytes);
                }
            }
            let h2d_ns = u64::try_from(t_h2d.elapsed().as_nanos()).unwrap_or(u64::MAX);
            ctx.host_to_device_ns.fetch_add(h2d_ns, Ordering::Relaxed);
            ctx.filled_bytes.fetch_add(nbytes as u64, Ordering::Relaxed);
        }));
        if outcome.is_err() {
            let _ = catch_unwind(AssertUnwindSafe(|| {
                // SAFETY: `user_data` was verified non-null above and points to `PinnedFillContext`.
                let ctx = unsafe { &*(user_data as *const PinnedFillContext<'_>) };
                ctx.record_error("panic inside fill_tensor_data_pinned".into());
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
        let store = Store::shared(dir.path()).expect("open store");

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

    fn dequantize_q8_0(bytes: &[u8]) -> Vec<f32> {
        assert_eq!(bytes.len() % 34, 0, "q8_0 bytes must be whole 34-byte blocks");
        let mut out = Vec::with_capacity((bytes.len() / 34) * 32);
        for block in bytes.as_chunks::<34>().0 {
            let d = decode::elem::f16(u16::from_le_bytes([block[0], block[1]]));
            for &q in &block[2..34] {
                out.push((q as i8 as f32) * d);
            }
        }
        out
    }

    fn encode_fp8_rowwise_parts(
        shape: &[u64],
        logical_dtype: &Dtype,
        values: &[f32],
    ) -> Vec<tensorfs_tools::format::encode::OwnedPart> {
        use tensorfs_tools::format::decode::PartBytes;
        use tensorfs_tools::format::encode::{quantize_measured, Input, FP8_ROWWISE_STRATEGY};

        let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let encoding = Encoding::fp8_rowwise();
        let arrays = BTreeMap::from([(
            "values",
            PartBytes {
                dtype: &Dtype::F32,
                shape,
                bytes: &raw,
            },
        )]);
        let input = Input {
            dtype: logical_dtype,
            shape,
            encoding: &encoding,
            arrays: &arrays,
        };
        quantize_measured(&input, FP8_ROWWISE_STRATEGY)
            .expect("fp8.rowwise encode")
            .parts
    }

    fn append_aligned_part(
        chunk: &mut Vec<u8>,
        role: &str,
        dtype: Dtype,
        shape: Vec<u64>,
        bytes: &[u8],
    ) -> Part {
        let aligned = chunk.len().next_multiple_of(4096);
        chunk.resize(aligned, 0);
        let offset = chunk.len() as u64;
        chunk.extend_from_slice(bytes);
        Part {
            role: role.to_owned(),
            dtype,
            shape,
            chunk: 0,
            offset,
            length: bytes.len() as u64,
        }
    }

    #[test]
    fn fp8_rowwise_2d_weight_transcodes_on_the_fly_to_q8_0_with_qk_permutation() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = Store::shared(dir.path()).expect("open store");
        let mut chunk = Vec::new();

        // 1. Standard 2D [4, 64] linear weight encoded with TensorFS's real `fp8.rowwise` encoder.
        // Values stay well within [-0.5, 0.5] so FP8 + Q8_0 roundtrip stays tightly bounded (< 0.02).
        let mlp_shape = vec![4u64, 64u64];
        let mut mlp_vals = Vec::with_capacity(4 * 64);
        for r in 0..4usize {
            for c in 0..64usize {
                let sign = if (r + c) % 2 == 0 { 1.0f32 } else { -1.0f32 };
                // Exact multiples of 1/32 in [-0.5, 0.5] plus a zero entry.
                let mag = if c == 0 {
                    0.0
                } else {
                    (((r * 7 + c) % 16) as f32 + 1.0) / 32.0
                };
                mlp_vals.push(sign * mag);
            }
        }
        let mlp_owned = encode_fp8_rowwise_parts(&mlp_shape, &Dtype::BF16, &mlp_vals);
        let mlp_parts: Vec<Part> = mlp_owned
            .iter()
            .map(|p| append_aligned_part(&mut chunk, &p.role, p.dtype.clone(), p.shape.clone(), &p.bytes))
            .collect();

        // 2. Q-projection [8, 64] under `mistral3` with 2 heads (head_dim = 4) to verify
        // Q/K row permutation happens BEFORE Q8_0 block packing.
        // Give each upstream row `u` a distinct constant value so permutation is unambiguous.
        let q_shape = vec![8u64, 64u64];
        let row_markers: [f32; 8] = [-0.4, -0.3, -0.2, -0.1, 0.1, 0.2, 0.3, 0.4];
        let mut q_vals = Vec::with_capacity(8 * 64);
        for &m in &row_markers {
            q_vals.extend(std::iter::repeat_n(m, 64));
        }
        let q_owned = encode_fp8_rowwise_parts(&q_shape, &Dtype::BF16, &q_vals);
        let q_parts: Vec<Part> = q_owned
            .iter()
            .map(|p| append_aligned_part(&mut chunk, &p.role, p.dtype.clone(), p.shape.clone(), &p.bytes))
            .collect();

        let chunk_ref = store.put_bytes(&chunk).expect("put chunk");

        let mut gguf_kv = serde_json::Map::new();
        gguf_kv.insert(
            "general.architecture".into(),
            serde_json::json!({"type": "STRING", "value": "mistral3"}),
        );
        gguf_kv.insert(
            "mistral3.attention.head_count".into(),
            serde_json::json!({"type": "UINT32", "value": 2}),
        );
        let mut config = Config::new();
        config.insert("gguf".into(), Json::Object(gguf_kv));

        let t_mlp = Tensor {
            key: "language_model.model.layers.0.mlp.up_proj.weight".into(),
            dtype: Dtype::BF16,
            shape: mlp_shape,
            body: Body::Encoded {
                encoding: Encoding::fp8_rowwise(),
                parts: mlp_parts,
            },
        };
        let t_q = Tensor {
            key: "language_model.model.layers.0.self_attn.q_proj.weight".into(),
            dtype: Dtype::BF16,
            shape: q_shape,
            body: Body::Encoded {
                encoding: Encoding::fp8_rowwise(),
                parts: q_parts,
            },
        };

        let header = Header::new(
            vec![chunk_ref],
            None,
            vec![Component {
                name: "text_encoder".into(),
                class: ClassRef::new("cozy", "0", "ggml"),
                config,
                tensors: vec![t_mlp, t_q],
                assets: BTreeMap::new(),
                config_file: None,
            }],
            BTreeMap::new(),
        )
        .expect("valid header");
        let header_ref = store
            .put_bytes(&header.to_cbor().expect("cbor"))
            .expect("put header");
        let ck = store.checkpoint(&header_ref).expect("open checkpoint");

        let plan = GgufMetadataPlan::from_checkpoint(&ck, Some("text_encoder"))
            .expect("build plan for fp8.rowwise component");

        // Verify MLP weight mapped to Q8_0 with exact (numel / 32) * 34 byte count.
        let mlp = plan.tensor("blk.0.ffn_up.weight").expect("ffn_up");
        assert_eq!(mlp.ggml_type_id, 8);
        assert_eq!(mlp.ggml_type_name, "q8_0");
        assert_eq!(mlp.ne, vec![64, 4]);
        assert_eq!(mlp.nbytes, ((4 * 64) / 32) * 34);
        assert!(matches!(
            mlp.read_mode,
            TensorReadMode::TranscodeEncodedToQ8_0 { .. }
        ));

        let mut mlp_q8_buf = vec![0u8; mlp.nbytes as usize];
        plan.read_tensor_bytes(&ck, "blk.0.ffn_up.weight", &mut mlp_q8_buf)
            .expect("read transcoded q8_0 bytes");
        let mlp_dequant = dequantize_q8_0(&mlp_q8_buf);
        assert_eq!(mlp_dequant.len(), mlp_vals.len());

        // Compare against both TensorFS decoded logical BF16 values and original f32 values.
        let decoded_logical = ck
            .read("text_encoder", "language_model.model.layers.0.mlp.up_proj.weight")
            .expect("ck.read");
        let logical_f32: Vec<f32> = decoded_logical
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| decode::elem::bf16(u16::from_le_bytes(*c)))
            .collect();
        let mut max_err_vs_logical = 0.0f32;
        let mut max_err_vs_orig = 0.0f32;
        for ((&got, &log_v), &orig) in mlp_dequant
            .iter()
            .zip(&logical_f32)
            .zip(&mlp_vals)
        {
            max_err_vs_logical = max_err_vs_logical.max((got - log_v).abs());
            max_err_vs_orig = max_err_vs_orig.max((got - orig).abs());
        }
        assert!(
            max_err_vs_logical < 0.01,
            "q8_0 error vs decoded logical BF16 too large: {max_err_vs_logical}"
        );
        assert!(
            max_err_vs_orig < 0.02,
            "fp8.rowwise -> q8_0 error vs original f32 too large: {max_err_vs_orig}"
        );

        // Verify Q-projection mapped to Q8_0 with permute_heads = Some(2) and rows interleaved.
        let q = plan.tensor("blk.0.attn_q.weight").expect("attn_q");
        assert_eq!(q.ggml_type_name, "q8_0");
        assert_eq!(q.ne, vec![64, 8]);
        assert_eq!(q.nbytes, ((8 * 64) / 32) * 34);
        assert_eq!(q.permute_heads, Some(2));

        let mut q_buf = vec![0u8; q.nbytes as usize];
        plan.read_tensor_bytes(&ck, "blk.0.attn_q.weight", &mut q_buf)
            .expect("read permuted q8_0 bytes");
        let q_dequant = dequantize_q8_0(&q_buf);
        // For head_dim=4, upstream [0,1,2,3] -> gguf [0,2,1,3], so gguf row g receives:
        // g=0 <- u=0 (-0.4), g=1 <- u=2 (-0.2), g=2 <- u=1 (-0.3), g=3 <- u=3 (-0.1),
        // g=4 <- u=4 (0.1),  g=5 <- u=6 (0.3),  g=6 <- u=5 (0.2),  g=7 <- u=7 (0.4).
        let expected_row_order = [-0.4f32, -0.2, -0.3, -0.1, 0.1, 0.3, 0.2, 0.4];
        for (g, &expected) in expected_row_order.iter().enumerate() {
            let row = &q_dequant[g * 64..(g + 1) * 64];
            for &val in row {
                assert!(
                    (val - expected).abs() < 0.02,
                    "permuted row {g}: expected ~{expected}, got {val}"
                );
            }
        }
    }

    #[test]
    fn fp8_encoded_non_multiple_of_32_and_1d_fallback_to_logical_dtype() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = Store::shared(dir.path()).expect("open store");
        let mut chunk = Vec::new();

        // 1. 2D `fp8.rowwise` with ne[0] = 20 (not divisible by 32) -> must fall back to BF16.
        let shape_2d = vec![2u64, 20u64];
        let vals_2d: Vec<f32> = (0..40).map(|i| (i as f32 - 20.0) * 0.05).collect();
        let owned_2d = encode_fp8_rowwise_parts(&shape_2d, &Dtype::BF16, &vals_2d);
        let parts_2d: Vec<Part> = owned_2d
            .iter()
            .map(|p| append_aligned_part(&mut chunk, &p.role, p.dtype.clone(), p.shape.clone(), &p.bytes))
            .collect();

        // 2. 1D `fp8.tensorwise` with shape [64] (rank 1 < 2 even though 64 % 32 == 0) -> F32.
        // Valid finite E4M3 codes (0x38 = 1.0, 0xb8 = -1.0; only 0x7f / 0xff are NaN).
        let codes_1d: Vec<u8> = (0..64u8)
            .map(|i| if i % 2 == 0 { 0x30 + (i / 2) } else { 0xb0 + (i / 2) })
            .collect();
        let scale_1d = 0.5f32.to_le_bytes();
        let parts_1d = vec![
            append_aligned_part(&mut chunk, "weight", Dtype::F8_E4M3, vec![64], &codes_1d),
            append_aligned_part(&mut chunk, "scale", Dtype::F32, vec![1], &scale_1d),
        ];

        let chunk_ref = store.put_bytes(&chunk).expect("put chunk");
        let header = Header::new(
            vec![chunk_ref],
            None,
            vec![Component {
                name: "model".into(),
                class: ClassRef::new("cozy", "0", "ggml"),
                config: Config::new(),
                tensors: vec![
                    Tensor {
                        key: "blk.0.narrow.weight".into(),
                        dtype: Dtype::BF16,
                        shape: shape_2d,
                        body: Body::Encoded {
                            encoding: Encoding::fp8_rowwise(),
                            parts: parts_2d,
                        },
                    },
                    Tensor {
                        key: "blk.0.vec.weight".into(),
                        dtype: Dtype::F32,
                        shape: vec![64],
                        body: Body::Encoded {
                            encoding: Encoding::fp8_tensorwise(),
                            parts: parts_1d,
                        },
                    },
                ],
                assets: BTreeMap::new(),
                config_file: None,
            }],
            BTreeMap::new(),
        )
        .expect("valid header");
        let header_ref = store
            .put_bytes(&header.to_cbor().expect("cbor"))
            .expect("put header");
        let ck = store.checkpoint(&header_ref).expect("open checkpoint");

        let plan = GgufMetadataPlan::from_checkpoint(&ck, Some("model")).expect("build plan");

        let narrow = plan.tensor("blk.0.narrow.weight").expect("narrow");
        assert_eq!(narrow.ggml_type_name, "bf16");
        assert_eq!(narrow.ne, vec![20, 2]);
        assert_eq!(narrow.nbytes, 2 * 20 * 2);
        assert!(matches!(
            narrow.read_mode,
            TensorReadMode::DecodeEncodedLogical { .. }
        ));
        let mut narrow_buf = vec![0u8; narrow.nbytes as usize];
        plan.read_tensor_bytes(&ck, "blk.0.narrow.weight", &mut narrow_buf)
            .expect("read narrow logical bf16");
        assert_eq!(
            narrow_buf,
            ck.read("model", "blk.0.narrow.weight").expect("ck.read narrow")
        );

        let vec_t = plan.tensor("blk.0.vec.weight").expect("vec");
        assert_eq!(vec_t.ggml_type_name, "f32");
        assert_eq!(vec_t.ne, vec![64]);
        assert_eq!(vec_t.nbytes, 64 * 4);
        assert!(matches!(
            vec_t.read_mode,
            TensorReadMode::DecodeEncodedLogical { .. }
        ));
        let mut vec_buf = vec![0u8; vec_t.nbytes as usize];
        plan.read_tensor_bytes(&ck, "blk.0.vec.weight", &mut vec_buf)
            .expect("read 1d logical f32");
        assert_eq!(
            vec_buf,
            ck.read("model", "blk.0.vec.weight").expect("ck.read 1d")
        );
    }

    #[test]
    fn int8_rowwise_transcodes_to_q8_0_and_unknown_or_malformed_schemes_fail_loudly() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = Store::shared(dir.path()).expect("open store");
        let mut chunk = Vec::new();

        // Synthetic 2D [2, 32] `int8.rowwise` tensor with exact integer codes and row scales.
        let mut weight_i8 = Vec::with_capacity(64);
        let scales = [0.02f32, 0.05f32];
        let mut expected = Vec::with_capacity(64);
        for (r, &s) in scales.iter().enumerate() {
            for c in 0..32i8 {
                let q = (c - 16) * 4 + (r as i8);
                weight_i8.push(q as u8);
                expected.push((q as f32) * s);
            }
        }
        let scale_bytes: Vec<u8> = scales.iter().flat_map(|s| s.to_le_bytes()).collect();
        let parts = vec![
            append_aligned_part(&mut chunk, "weight", Dtype::I8, vec![2, 32], &weight_i8),
            append_aligned_part(&mut chunk, "scale", Dtype::F32, vec![2], &scale_bytes),
        ];
        let chunk_ref = store.put_bytes(&chunk).expect("put chunk");

        let header = Header::new(
            vec![chunk_ref],
            None,
            vec![Component {
                name: "model".into(),
                class: ClassRef::new("cozy", "0", "ggml"),
                config: Config::new(),
                tensors: vec![Tensor {
                    key: "blk.0.attn_v.weight".into(),
                    dtype: Dtype::F16,
                    shape: vec![2, 32],
                    body: Body::Encoded {
                        encoding: Encoding {
                            scheme: "int8.rowwise".into(),
                            params: BTreeMap::new(),
                        },
                        parts,
                    },
                }],
                assets: BTreeMap::new(),
                config_file: None,
            }],
            BTreeMap::new(),
        )
        .expect("valid header");
        let header_ref = store
            .put_bytes(&header.to_cbor().expect("cbor"))
            .expect("put header");
        let ck = store.checkpoint(&header_ref).expect("open checkpoint");

        let plan = GgufMetadataPlan::from_checkpoint(&ck, Some("model")).expect("int8 plan");
        let v = plan.tensor("blk.0.attn_v.weight").expect("attn_v");
        assert_eq!(v.ggml_type_name, "q8_0");
        assert_eq!(v.nbytes, 68);
        let mut buf = vec![0u8; 68];
        plan.read_tensor_bytes(&ck, "blk.0.attn_v.weight", &mut buf)
            .expect("read int8.rowwise as q8_0");
        let dequant = dequantize_q8_0(&buf);
        for (&got, &want) in dequant.iter().zip(&expected) {
            assert!(
                (got - want).abs() < 0.015,
                "int8.rowwise -> q8_0 mismatch: got {got}, want {want}"
            );
        }

        // Negative test 1: unknown/bogus scheme MUST still fail loudly with UnsupportedEncoding.
        let bogus = Tensor {
            key: "blk.0.bogus.weight".into(),
            dtype: Dtype::BF16,
            shape: vec![2, 32],
            body: Body::Encoded {
                encoding: Encoding {
                    scheme: "unknown.bogus".into(),
                    params: BTreeMap::new(),
                },
                parts: vec![Part {
                    role: "weight".into(),
                    dtype: Dtype::U8,
                    shape: vec![2, 32],
                    chunk: 0,
                    offset: 0,
                    length: 64,
                }],
            },
        };
        let err = resolve_tensor_ggml(&bogus).expect_err("must reject unknown.bogus scheme");
        assert!(
            matches!(err, LoadError::UnsupportedEncoding { .. }),
            "expected UnsupportedEncoding, got {err}"
        );

        // Negative test 2: known scheme missing required `scale` part MUST fail at plan time.
        let malformed = Tensor {
            key: "blk.0.malformed.weight".into(),
            dtype: Dtype::BF16,
            shape: vec![2, 32],
            body: Body::Encoded {
                encoding: Encoding::fp8_rowwise(),
                parts: vec![Part {
                    role: "weight".into(),
                    dtype: Dtype::F8_E4M3,
                    shape: vec![2, 32],
                    chunk: 0,
                    offset: 0,
                    length: 64,
                }],
            },
        };
        let err =
            resolve_tensor_ggml(&malformed).expect_err("must reject malformed fp8.rowwise");
        assert!(
            matches!(err, LoadError::UnsupportedEncoding { .. }),
            "expected UnsupportedEncoding, got {err}"
        );
    }

    #[test]
    fn pack_logical_to_q8_0_handles_zeros_and_non_finite_values() {
        let mut vals = [0.0f32; 64];
        // Block 0: all zeros. Block 1: includes NaN, +Inf, -Inf alongside finite values.
        vals[32] = f32::NAN;
        vals[33] = f32::INFINITY;
        vals[34] = f32::NEG_INFINITY;
        vals[35] = 1.25;
        vals[36] = -2.5;
        let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut dst = vec![0u8; 68];
        pack_logical_to_q8_0(&Dtype::F32, &raw, &mut dst, "edge_cases")
            .expect("pack q8_0 edge cases");
        let dequant = dequantize_q8_0(&dst);
        assert!(dequant[..32].iter().all(|&v| v == 0.0));
        assert!(dequant[32..].iter().all(|v| v.is_finite()));
        assert_eq!(dequant[32], 0.0);
        assert_eq!(dequant[33], 0.0);
        assert_eq!(dequant[34], 0.0);
        assert!((dequant[35] - 1.25).abs() < 0.02);
        assert!((dequant[36] - (-2.5)).abs() < 0.02);
    }

    #[test]
    fn fp8_rowwise_fused_q8_0_is_bit_identical_to_generic_decode_and_pack() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();
        let align = tensorfs::format::ALIGN as usize;

        // Exercise both single-threaded (<4096 blocks) and multi-threaded (>=4096 blocks) paths,
        // both F8_E4M3 and F8_E5M2 codes, F32/BF16/F16 scales, and BF16/F32 logical dtypes!
        let cases: &[(&str, Dtype, Dtype, Dtype, usize, usize)] = &[
            ("e4m3_f32scale_bf16_small", Dtype::F8_E4M3, Dtype::F32, Dtype::BF16, 16, 64),
            ("e4m3_bf16scale_bf16_parallel", Dtype::F8_E4M3, Dtype::BF16, Dtype::BF16, 256, 512),
            ("e5m2_f32scale_f32_small", Dtype::F8_E5M2, Dtype::F32, Dtype::F32, 16, 64),
            ("e5m2_bf16scale_bf16_parallel", Dtype::F8_E5M2, Dtype::BF16, Dtype::BF16, 256, 512),
            ("e4m3_f16scale_f16_small", Dtype::F8_E4M3, Dtype::F16, Dtype::F16, 8, 64),
        ];

        let mut chunk_bytes = Vec::new();
        let mut tensors = Vec::new();

        for (case_idx, &(name, ref w_dtype, ref s_dtype, ref l_dtype, rows, cols)) in
            cases.iter().enumerate()
        {
            let pad = (align - (chunk_bytes.len() % align)) % align;
            chunk_bytes.resize(chunk_bytes.len() + pad, 0);
            let w_off = chunk_bytes.len() as u64;
            let total = rows * cols;
            for i in 0..total {
                // Sweep across all 256 byte codes (including sign bit, subnormals, max, NaN/Inf).
                let code = ((i.wrapping_mul(37) + case_idx * 19) & 0xff) as u8;
                chunk_bytes.push(code);
            }
            let w_len = total as u64;

            let pad = (align - (chunk_bytes.len() % align)) % align;
            chunk_bytes.resize(chunk_bytes.len() + pad, 0);
            let s_off = chunk_bytes.len() as u64;
            let s_start = chunk_bytes.len();
            for r in 0..rows {
                let scale = match r % 5 {
                    0 => 0.0f32,
                    1 => 1.0 / 64.0,
                    2 => -0.17325,
                    3 => 3.5,
                    _ => 0.0078125 * ((r % 17 + 1) as f32),
                };
                match s_dtype {
                    Dtype::F32 => chunk_bytes.extend_from_slice(&scale.to_le_bytes()),
                    Dtype::BF16 => {
                        chunk_bytes.extend_from_slice(&decode::bf16(scale).to_le_bytes())
                    }
                    Dtype::F16 => chunk_bytes
                        .extend_from_slice(&crate::mmproj::f32_to_f16(scale).to_le_bytes()),
                    _ => unreachable!(),
                }
            }
            let s_len = (chunk_bytes.len() - s_start) as u64;

            tensors.push(Tensor {
                key: format!("blk.{case_idx}.{name}.weight"),
                dtype: l_dtype.clone(),
                shape: vec![rows as u64, cols as u64],
                body: Body::Encoded {
                    encoding: Encoding::fp8_rowwise(),
                    parts: vec![
                        Part {
                            role: "weight".into(),
                            dtype: w_dtype.clone(),
                            shape: vec![rows as u64, cols as u64],
                            chunk: 0,
                            offset: w_off,
                            length: w_len,
                        },
                        Part {
                            role: "scale".into(),
                            dtype: s_dtype.clone(),
                            shape: vec![rows as u64],
                            chunk: 0,
                            offset: s_off,
                            length: s_len,
                        },
                    ],
                },
            });
        }

        let pad = (align - (chunk_bytes.len() % align)) % align;
        chunk_bytes.resize(chunk_bytes.len() + pad, 0);
        let chunk_obj = store.put_bytes(&chunk_bytes).unwrap();
        let comp = Component {
            name: "model".into(),
            class: ClassRef::new("cozy", "1.0.0", "TestFp8Model"),
            config: Config::new(),
            tensors,
            assets: BTreeMap::new(),
            config_file: None,
        };
        let header = Header::new(
            vec![chunk_obj],
            None,
            vec![comp],
            tensorfs::format::Metadata::new(),
        )
        .unwrap();
        let header_obj = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
        let ck = store.checkpoint(&header_obj).unwrap();

        for (case_idx, &(name, _, _, ref l_dtype, rows, cols)) in cases.iter().enumerate() {
            let key = format!("blk.{case_idx}.{name}.weight");
            let ne = vec![cols as u64, rows as u64];
            let nbytes = rows * (cols / 32) * 34;

            let mut fast_dst = vec![0u8; nbytes];
            let handled =
                try_transcode_fp8_rowwise_to_q8_0(&ck, "model", &key, l_dtype, &ne, &mut fast_dst)
                    .expect("fast path should succeed");
            assert!(handled, "case {name} must hit fused fp8.rowwise fast path");

            let decoded = ck.read("model", &key).expect("generic ck.read");
            let mut ref_dst = vec![0u8; nbytes];
            pack_logical_to_q8_0(l_dtype, &decoded, &mut ref_dst, &key)
                .expect("generic pack_logical_to_q8_0");

            assert_eq!(
                fast_dst, ref_dst,
                "case {name}: fused fp8.rowwise -> Q8_0 must be bit-identical to ck.read + pack_logical_to_q8_0"
            );
        }
    }

    #[test]
    fn fused_int8_schemes_to_q8_0_are_bit_identical_to_generic_decode_and_pack() {
        use tensorfs::format::{ClassRef, Component, Config, Encoding, Header, Part, Tensor, Value};
        use tensorfs::store::Store;

        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();
        let align = tensorfs::format::ALIGN as usize;

        enum CaseKind {
            Rowwise,
            Tensorwise,
            Columnwise,
            ConvRot(usize),
        }

        let cases: Vec<(&str, CaseKind, Dtype, Dtype, usize, usize)> = vec![
            ("rowwise_bf16_f32_small", CaseKind::Rowwise, Dtype::F32, Dtype::BF16, 16, 64),
            ("rowwise_f16_bf16_mt", CaseKind::Rowwise, Dtype::BF16, Dtype::F16, 256, 512),
            ("tensorwise_f32_f16_mt", CaseKind::Tensorwise, Dtype::F16, Dtype::F32, 256, 512),
            ("columnwise_bf16_f32_mt", CaseKind::Columnwise, Dtype::F32, Dtype::BF16, 256, 512),
            ("convrot64_bf16_f32_small", CaseKind::ConvRot(64), Dtype::F32, Dtype::BF16, 16, 128),
            ("convrot256_bf16_f32_mt", CaseKind::ConvRot(256), Dtype::F32, Dtype::BF16, 256, 512),
            ("convrot256_f32_bf16_mt", CaseKind::ConvRot(256), Dtype::BF16, Dtype::F32, 128, 512),
        ];

        let mut chunk_bytes = Vec::new();
        let mut tensors = Vec::new();

        for (case_idx, (name, kind, s_dtype, l_dtype, rows, cols)) in cases.iter().enumerate() {
            let pad = (align - (chunk_bytes.len() % align)) % align;
            chunk_bytes.resize(chunk_bytes.len() + pad, 0);
            let w_off = chunk_bytes.len() as u64;
            let n = rows * cols;
            for i in 0..n {
                let code = (((i.wrapping_mul(37).wrapping_add(case_idx * 13)) % 255) as i32 - 127)
                    as i8;
                chunk_bytes.push(code as u8);
            }
            let w_len = n as u64;

            let pad = (align - (chunk_bytes.len() % align)) % align;
            chunk_bytes.resize(chunk_bytes.len() + pad, 0);
            let s_off = chunk_bytes.len() as u64;
            let s_start = chunk_bytes.len();
            let (s_count, s_shape) = match kind {
                CaseKind::Rowwise | CaseKind::ConvRot(_) => (*rows, vec![*rows as u64]),
                CaseKind::Tensorwise => (1, vec![1]),
                CaseKind::Columnwise => (*cols, vec![*cols as u64]),
            };
            for r in 0..s_count {
                let scale = match r % 5 {
                    0 => 0.0f32,
                    1 => 1.0 / 64.0,
                    2 => -0.17325,
                    3 => 2.25,
                    _ => 0.0078125 * ((r % 17 + 1) as f32),
                };
                match s_dtype {
                    Dtype::F32 => chunk_bytes.extend_from_slice(&scale.to_le_bytes()),
                    Dtype::BF16 => {
                        chunk_bytes.extend_from_slice(&decode::bf16(scale).to_le_bytes())
                    }
                    Dtype::F16 => chunk_bytes
                        .extend_from_slice(&crate::mmproj::f32_to_f16(scale).to_le_bytes()),
                    _ => unreachable!(),
                }
            }
            let s_len = (chunk_bytes.len() - s_start) as u64;

            let encoding = match kind {
                CaseKind::Rowwise => Encoding {
                    scheme: "int8.rowwise".into(),
                    params: BTreeMap::new(),
                },
                CaseKind::Tensorwise => Encoding {
                    scheme: "int8.tensorwise".into(),
                    params: BTreeMap::new(),
                },
                CaseKind::Columnwise => Encoding {
                    scheme: "int8.columnwise".into(),
                    params: BTreeMap::new(),
                },
                CaseKind::ConvRot(block) => {
                    let mut params = BTreeMap::new();
                    params.insert("rotation".into(), Value::Str("kron_regular_h4".into()));
                    params.insert("rotation_size".into(), Value::Int(*block as i128));
                    Encoding {
                        scheme: "int8.convrot".into(),
                        params,
                    }
                }
            };

            tensors.push(Tensor {
                key: format!("blk.{case_idx}.{name}.weight"),
                dtype: l_dtype.clone(),
                shape: vec![*rows as u64, *cols as u64],
                body: Body::Encoded {
                    encoding,
                    parts: vec![
                        Part {
                            role: "weight".into(),
                            dtype: Dtype::I8,
                            shape: vec![*rows as u64, *cols as u64],
                            chunk: 0,
                            offset: w_off,
                            length: w_len,
                        },
                        Part {
                            role: "scale".into(),
                            dtype: s_dtype.clone(),
                            shape: s_shape,
                            chunk: 0,
                            offset: s_off,
                            length: s_len,
                        },
                    ],
                },
            });
        }

        let pad = (align - (chunk_bytes.len() % align)) % align;
        chunk_bytes.resize(chunk_bytes.len() + pad, 0);
        let chunk_obj = store.put_bytes(&chunk_bytes).unwrap();
        let comp = Component {
            name: "model".into(),
            class: ClassRef::new("cozy", "1.0.0", "TestInt8Model"),
            config: Config::new(),
            tensors,
            assets: BTreeMap::new(),
            config_file: None,
        };
        let header = Header::new(
            vec![chunk_obj],
            None,
            vec![comp],
            tensorfs::format::Metadata::new(),
        )
        .unwrap();
        let header_obj = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
        let ck = store.checkpoint(&header_obj).unwrap();

        for (case_idx, (name, _, _, l_dtype, rows, cols)) in cases.iter().enumerate() {
            let key = format!("blk.{case_idx}.{name}.weight");
            let ne = vec![*cols as u64, *rows as u64];
            let nbytes = rows * (cols / 32) * 34;

            let mut fast_dst = vec![0u8; nbytes];
            let handled =
                try_transcode_int8_to_q8_0(&ck, "model", &key, l_dtype, &ne, None, &mut fast_dst)
                    .expect("int8 fast path should succeed");
            assert!(handled, "case {name} must hit fused int8 fast path");

            let decoded = ck.read("model", &key).expect("generic ck.read");
            let mut ref_dst = vec![0u8; nbytes];
            pack_logical_to_q8_0(l_dtype, &decoded, &mut ref_dst, &key)
                .expect("generic pack_logical_to_q8_0");

            assert_eq!(
                fast_dst, ref_dst,
                "case {name}: fused int8 -> Q8_0 must be bit-identical to ck.read + pack_logical_to_q8_0"
            );
        }
    }

    #[test]
    fn fused_fp8_blockwise_and_qwen35_v_reorder_match_reference_bit_for_bit() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();

        let mut chunk = Vec::<u8>::new();
        let mut tensors = Vec::<Tensor>::new();
        let mut push_bytes = |data: &[u8]| -> (u64, u64) {
            let pad = (4096 - (chunk.len() % 4096)) % 4096;
            chunk.resize(chunk.len() + pad, 0);
            let off = chunk.len() as u64;
            chunk.extend_from_slice(data);
            (off, data.len() as u64)
        };

        // 1. fp8.blockwise [12, 64] with block_size=[4, 32] (F32 scales) + Qwen35VReorder::Cols (k=2, v_per_k=2, head_dim=16)
        let rows = 12usize;
        let cols = 64usize;
        let w_fp8: Vec<u8> = (0..rows * cols)
            .map(|i| ((i.wrapping_mul(37).wrapping_add(11)) & 0x7e) as u8)
            .collect();
        let (w_off, w_len) = push_bytes(&w_fp8);
        let scale_vals: Vec<f32> = (0..(rows / 4) * (cols / 32))
            .map(|i| 0.05 + (i as f32) * 0.03)
            .collect();
        let scale_bytes: Vec<u8> = scale_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let (s_off, s_len) = push_bytes(&scale_bytes);
        tensors.push(Tensor {
            key: "blk.0.ssm_out.weight".into(),
            dtype: Dtype::BF16,
            shape: vec![rows as u64, cols as u64],
            body: Body::Encoded {
                encoding: Encoding {
                    scheme: "fp8.blockwise".into(),
                    params: BTreeMap::from([(
                        "block_size".into(),
                        tensorfs::format::Value::List(vec![
                            tensorfs::format::Value::Int(4),
                            tensorfs::format::Value::Int(32),
                        ]),
                    )]),
                },
                parts: vec![
                    Part {
                        role: "weight".into(),
                        dtype: Dtype::F8_E4M3,
                        shape: vec![rows as u64, cols as u64],
                        chunk: 0,
                        offset: w_off,
                        length: w_len,
                    },
                    Part {
                        role: "scale".into(),
                        dtype: Dtype::F32,
                        shape: vec![(rows / 4) as u64, (cols / 32) as u64],
                        chunk: 0,
                        offset: s_off,
                        length: s_len,
                    },
                ],
            },
        });

        // 2. int8.convrot [12, 64] (rotation_size=16) + Qwen35VReorder::Cols (k=2, v_per_k=2, head_dim=16)
        let w_i8: Vec<u8> = (0..rows * cols)
            .map(|i| (((i.wrapping_mul(29) % 200) as i32) - 100) as i8 as u8)
            .collect();
        let (wi_off, wi_len) = push_bytes(&w_i8);
        let s_row_bytes: Vec<u8> = (0..rows)
            .flat_map(|r| (0.02 + r as f32 * 0.005).to_le_bytes())
            .collect();
        let (si_off, si_len) = push_bytes(&s_row_bytes);
        tensors.push(Tensor {
            key: "blk.1.ssm_out.weight".into(),
            dtype: Dtype::BF16,
            shape: vec![rows as u64, cols as u64],
            body: Body::Encoded {
                encoding: Encoding {
                    scheme: "int8.convrot".into(),
                    params: BTreeMap::from([
                        (
                            "rotation".into(),
                            tensorfs::format::Value::Str("kron_regular_h4".into()),
                        ),
                        ("rotation_size".into(), tensorfs::format::Value::Int(16)),
                    ]),
                },
                parts: vec![
                    Part {
                        role: "weight".into(),
                        dtype: Dtype::I8,
                        shape: vec![rows as u64, cols as u64],
                        chunk: 0,
                        offset: wi_off,
                        length: wi_len,
                    },
                    Part {
                        role: "scale".into(),
                        dtype: Dtype::F32,
                        shape: vec![rows as u64],
                        chunk: 0,
                        offset: si_off,
                        length: si_len,
                    },
                ],
            },
        });

        let chunk_obj = store.put_bytes(&chunk).unwrap();
        let comp = Component {
            name: "model".into(),
            class: ClassRef::new("cozy", "1", "TestModel"),
            config: Config::new(),
            tensors,
            assets: BTreeMap::new(),
            config_file: None,
        };
        let header = Header::new(
            vec![chunk_obj],
            None,
            vec![comp],
            tensorfs::format::Metadata::new(),
        )
        .unwrap();
        let header_obj = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
        let ck = store.checkpoint(&header_obj).unwrap();

        let ne = vec![cols as u64, rows as u64];
        let nbytes = rows * (cols / 32) * 34;
        let col_reorder = Some((2u64, 2u64, 16u64));
        let v_cols = Qwen35VReorder::Cols {
            num_k_heads: 2,
            num_v_per_k: 2,
            head_dim: 16,
        };

        // Verify fp8.blockwise + Qwen35VReorder::Cols bit-for-bit
        let mut fast_fp8 = vec![0u8; nbytes];
        assert!(
            try_transcode_fp8_to_q8_0(
                &ck,
                "model",
                "blk.0.ssm_out.weight",
                &Dtype::BF16,
                &ne,
                col_reorder,
                &mut fast_fp8,
            )
            .unwrap()
        );
        let ref_fp8_decoded = ck.read("model", "blk.0.ssm_out.weight").unwrap();
        let ref_fp8_reordered =
            reorder_qwen35_v_heads(&ref_fp8_decoded, &ne, 2, v_cols, "blk.0.ssm_out.weight")
                .unwrap();
        let mut ref_fp8 = vec![0u8; nbytes];
        pack_logical_to_q8_0(&Dtype::BF16, &ref_fp8_reordered, &mut ref_fp8, "blk.0.ssm_out.weight")
            .unwrap();
        assert_eq!(fast_fp8, ref_fp8);

        // Verify int8.convrot + Qwen35VReorder::Cols bit-for-bit
        let mut fast_i8 = vec![0u8; nbytes];
        assert!(
            try_transcode_int8_to_q8_0(
                &ck,
                "model",
                "blk.1.ssm_out.weight",
                &Dtype::BF16,
                &ne,
                col_reorder,
                &mut fast_i8,
            )
            .unwrap()
        );
        let ref_i8_decoded = ck.read("model", "blk.1.ssm_out.weight").unwrap();
        let ref_i8_reordered =
            reorder_qwen35_v_heads(&ref_i8_decoded, &ne, 2, v_cols, "blk.1.ssm_out.weight")
                .unwrap();
        let mut ref_i8 = vec![0u8; nbytes];
        pack_logical_to_q8_0(&Dtype::BF16, &ref_i8_reordered, &mut ref_i8, "blk.1.ssm_out.weight")
            .unwrap();
        assert_eq!(fast_i8, ref_i8);
    }

    #[test]
    fn qwen35_hf_transforms_ssm_conv1d_2d_f32_ssm_a_neg_exp_and_zero_centered_norms_not_ssm_norm() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();

        let mut chunk = Vec::<u8>::new();
        let mut tensors = Vec::<Tensor>::new();
        let push_bf16 =
            |buf: &mut Vec<u8>, ts: &mut Vec<Tensor>, key: &str, shape: Vec<u64>, vals: &[f32]| {
                let pad = (4096 - (buf.len() % 4096)) % 4096;
                buf.resize(buf.len() + pad, 0);
                let offset = buf.len() as u64;
                for &v in vals {
                    let bits = ((v.to_bits() + 0x7fff + ((v.to_bits() >> 16) & 1)) >> 16) as u16;
                    buf.extend_from_slice(&bits.to_le_bytes());
                }
                let length = buf.len() as u64 - offset;
                ts.push(Tensor {
                    key: key.to_owned(),
                    dtype: Dtype::BF16,
                    shape,
                    body: Body::Data(Location {
                        chunk: 0,
                        offset,
                        length,
                    }),
                });
            };
        let push_f32 =
            |buf: &mut Vec<u8>, ts: &mut Vec<Tensor>, key: &str, shape: Vec<u64>, vals: &[f32]| {
                let pad = (4096 - (buf.len() % 4096)) % 4096;
                buf.resize(buf.len() + pad, 0);
                let offset = buf.len() as u64;
                for &v in vals {
                    buf.extend_from_slice(&v.to_le_bytes());
                }
                let length = buf.len() as u64 - offset;
                ts.push(Tensor {
                    key: key.to_owned(),
                    dtype: Dtype::F32,
                    shape,
                    body: Body::Data(Location {
                        chunk: 0,
                        offset,
                        length,
                    }),
                });
            };

        let conv_vals: Vec<f32> = (0..12).map(|i| (i as f32) * 0.25 - 1.0).collect();
        let a_log_vals = vec![0.0_f32, 0.5, -1.0, 2.0];
        let attn_norm_vals = vec![0.25_f32, -0.5, 0.0, 1.5];
        let post_norm_vals = vec![-0.25_f32, 0.75, 0.5, -1.0];
        let q_norm_vals = vec![0.125_f32, -0.125];
        let k_norm_vals = vec![0.5_f32, 0.25];
        let out_norm_vals = vec![0.0_f32, 0.5, -0.25, 2.0];
        let ssm_norm_vals = vec![1.25_f32, 0.75, 1.5, 0.5];

        push_bf16(
            &mut chunk,
            &mut tensors,
            "model.language_model.embed_tokens.weight",
            vec![8, 4],
            &[0.5; 32],
        );
        // 1. 3D BF16 conv1d `[d_inner=3, 1, d_conv=4]` -> 2D F32 `ne=[4, 3]`.
        push_bf16(
            &mut chunk,
            &mut tensors,
            "model.language_model.layers.0.linear_attn.conv1d.weight",
            vec![3, 1, 4],
            &conv_vals,
        );
        // 2. `A_log` -> `blk.0.ssm_a` transformed via `-exp(x)` in F32.
        push_f32(
            &mut chunk,
            &mut tensors,
            "model.language_model.layers.0.linear_attn.A_log",
            vec![4],
            &a_log_vals,
        );
        // 3. `ssm_norm` (`Qwen3_5RMSNormGated`) -> promoted to F32, MUST NOT add +1.0!
        push_bf16(
            &mut chunk,
            &mut tensors,
            "model.language_model.layers.0.linear_attn.norm.weight",
            vec![4],
            &ssm_norm_vals,
        );
        // 4. All 5 zero-centered `Qwen3_5RMSNorm` weights -> promoted to F32 AND `+ 1.0`.
        push_bf16(
            &mut chunk,
            &mut tensors,
            "model.language_model.layers.0.input_layernorm.weight",
            vec![4],
            &attn_norm_vals,
        );
        push_bf16(
            &mut chunk,
            &mut tensors,
            "model.language_model.layers.0.post_attention_layernorm.weight",
            vec![4],
            &post_norm_vals,
        );
        push_bf16(
            &mut chunk,
            &mut tensors,
            "model.language_model.layers.1.self_attn.q_norm.weight",
            vec![2],
            &q_norm_vals,
        );
        push_bf16(
            &mut chunk,
            &mut tensors,
            "model.language_model.layers.1.self_attn.k_norm.weight",
            vec![2],
            &k_norm_vals,
        );
        push_f32(
            &mut chunk,
            &mut tensors,
            "model.language_model.norm.weight",
            vec![4],
            &out_norm_vals,
        );

        let chunk_ref = store.put_bytes(&chunk).unwrap();
        let tok_json = serde_json::to_vec(&serde_json::json!({
            "model": {
                "vocab": {"<|endoftext|>": 0, "a": 1, "b": 2},
                "merges": []
            }
        }))
        .unwrap();
        let mut assets = BTreeMap::new();
        assets.insert("tokenizer.json".into(), store.put_bytes(&tok_json).unwrap());

        let mut cfg = Config::new();
        cfg.insert(
            "architectures".into(),
            serde_json::json!(["Qwen3_5ForConditionalGeneration"]),
        );
        cfg.insert("model_type".into(), serde_json::json!("qwen3_5"));
        cfg.insert(
            "text_config".into(),
            serde_json::json!({
                "model_type": "qwen3_5_text",
                "vocab_size": 8,
                "hidden_size": 4,
                "intermediate_size": 8,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 2,
                "rms_norm_eps": 1e-6,
                "max_position_embeddings": 64,
                "linear_conv_kernel_dim": 4,
                "linear_key_head_dim": 2,
                "linear_value_head_dim": 2,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 2,
                "layer_types": ["linear_attention", "full_attention"],
                "rope_parameters": {
                    "rope_theta": 1000000.0,
                    "partial_rotary_factor": 0.5,
                    "mrope_section": [1, 0, 0]
                }
            }),
        );

        let header = Header::new(
            vec![chunk_ref],
            None,
            vec![Component {
                name: "model".into(),
                class: ClassRef::new("transformers", "4", "Qwen3_5ForConditionalGeneration"),
                config: cfg,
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
        assert_eq!(plan.architecture(), Some("qwen35"));

        let read_f32 = |name: &str| -> Vec<f32> {
            let info = plan
                .tensor(name)
                .unwrap_or_else(|| panic!("missing tensor {name}"));
            assert_eq!(info.ggml_type_name, "f32", "{name} must be F32");
            let mut buf = vec![0u8; info.nbytes as usize];
            plan.read_tensor_bytes(&ck, name, &mut buf)
                .unwrap_or_else(|e| panic!("read {name}: {e}"));
            buf.as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect()
        };

        // 1. ssm_conv1d squeezed to 2D ne=[4, 3] and promoted to F32.
        let conv_info = plan.tensor("blk.0.ssm_conv1d.weight").expect("ssm_conv1d");
        assert_eq!(conv_info.ne, vec![4, 3]);
        assert_eq!(conv_info.ggml_type_name, "f32");
        assert_eq!(conv_info.nbytes, 12 * 4);
        assert_eq!(read_f32("blk.0.ssm_conv1d.weight"), conv_vals);

        // 2. ssm_a transformed via `-exp(x)`.
        let got_a = read_f32("blk.0.ssm_a");
        for (got, &raw) in got_a.iter().zip(&a_log_vals) {
            let expected = -raw.exp();
            assert!(
                (got - expected).abs() < 1e-5,
                "ssm_a mismatch: got {got}, expected {expected}"
            );
        }

        // 3. Zero-centered RMSNorm weights have `+1.0` applied.
        assert_eq!(
            read_f32("blk.0.attn_norm.weight"),
            attn_norm_vals.iter().map(|v| v + 1.0).collect::<Vec<_>>()
        );
        assert_eq!(
            read_f32("blk.0.post_attention_norm.weight"),
            post_norm_vals.iter().map(|v| v + 1.0).collect::<Vec<_>>()
        );
        assert_eq!(
            read_f32("blk.1.attn_q_norm.weight"),
            q_norm_vals.iter().map(|v| v + 1.0).collect::<Vec<_>>()
        );
        assert_eq!(
            read_f32("blk.1.attn_k_norm.weight"),
            k_norm_vals.iter().map(|v| v + 1.0).collect::<Vec<_>>()
        );
        assert_eq!(
            read_f32("output_norm.weight"),
            out_norm_vals.iter().map(|v| v + 1.0).collect::<Vec<_>>()
        );

        // 4. ssm_norm MUST NOT have `+1.0` applied.
        assert_eq!(read_f32("blk.0.ssm_norm.weight"), ssm_norm_vals);
    }

    #[test]
    fn qwen35_hf_reorders_all_8_linear_attention_v_head_tensors_and_guards_q8_0_fast_path() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();

        // Asymmetric head counts: num_k_heads = 2, num_v_heads = 6 (num_v_per_k = 3)
        // so transpose(1, 0, 2) is NOT an involution (`[0, 3, 1, 4, 2, 5]` vs inverse `[0, 2, 4, 1, 3, 5]`).
        let num_k_heads = 2usize;
        let num_v_heads = 6usize;
        let num_v_per_k = 3usize;
        let head_k_dim = 4usize;
        let head_v_dim = 16usize;
        let key_dim = num_k_heads * head_k_dim; // 8
        let qk_rows = 2 * key_dim; // 16
        let value_dim = num_v_heads * head_v_dim; // 96 (multiple of 32 for Q8_0)
        let qkv_rows = qk_rows + value_dim; // 112
        let hidden = 32usize; // multiple of 32 for Q8_0
        let conv_k = 4usize;

        let mut chunk = Vec::<u8>::new();
        let mut tensors = Vec::<Tensor>::new();
        let push_bf16 =
            |buf: &mut Vec<u8>, ts: &mut Vec<Tensor>, key: &str, shape: Vec<u64>, vals: &[f32]| {
                let pad = (4096 - (buf.len() % 4096)) % 4096;
                buf.resize(buf.len() + pad, 0);
                let offset = buf.len() as u64;
                for &v in vals {
                    let bits = ((v.to_bits() + 0x7fff + ((v.to_bits() >> 16) & 1)) >> 16) as u16;
                    buf.extend_from_slice(&bits.to_le_bytes());
                }
                let length = buf.len() as u64 - offset;
                ts.push(Tensor {
                    key: key.to_owned(),
                    dtype: Dtype::BF16,
                    shape,
                    body: Body::Data(Location {
                        chunk: 0,
                        offset,
                        length,
                    }),
                });
            };
        let push_f32 =
            |buf: &mut Vec<u8>, ts: &mut Vec<Tensor>, key: &str, shape: Vec<u64>, vals: &[f32]| {
                let pad = (4096 - (buf.len() % 4096)) % 4096;
                buf.resize(buf.len() + pad, 0);
                let offset = buf.len() as u64;
                for &v in vals {
                    buf.extend_from_slice(&v.to_le_bytes());
                }
                let length = buf.len() as u64 - offset;
                ts.push(Tensor {
                    key: key.to_owned(),
                    dtype: Dtype::F32,
                    shape,
                    body: Body::Data(Location {
                        chunk: 0,
                        offset,
                        length,
                    }),
                });
            };

        // Helper for expected HF->GGUF head order: dst_head = r * num_k_heads + k takes src_head = k * num_v_per_k + r.
        let expected_head_src_order = [0usize, 3, 1, 4, 2, 5];
        let permute_rows_ref = |src: &[f32], cols: usize, row_offset: usize, h_dim: usize| -> Vec<f32> {
            let mut out = src.to_vec();
            for (dst_h, &src_h) in expected_head_src_order.iter().enumerate() {
                for d in 0..h_dim {
                    let s = (row_offset + src_h * h_dim + d) * cols;
                    let t = (row_offset + dst_h * h_dim + d) * cols;
                    out[t..t + cols].copy_from_slice(&src[s..s + cols]);
                }
            }
            out
        };
        let permute_cols_ref = |src: &[f32], rows: usize, cols: usize, h_dim: usize| -> Vec<f32> {
            let mut out = vec![0.0f32; src.len()];
            for row in 0..rows {
                let base = row * cols;
                for (dst_h, &src_h) in expected_head_src_order.iter().enumerate() {
                    let s = base + src_h * h_dim;
                    let t = base + dst_h * h_dim;
                    out[t..t + h_dim].copy_from_slice(&src[s..s + h_dim]);
                }
            }
            out
        };

        // Distinct per-head/per-element values so any mis-permutation fails loudly.
        let qkv_vals: Vec<f32> = (0..qkv_rows * hidden)
            .map(|i| {
                let r = i / hidden;
                let c = i % hidden;
                if r < qk_rows {
                    -100.0 - (r as f32) - (c as f32) * 0.01
                } else {
                    let vr = r - qk_rows;
                    let head = vr / head_v_dim;
                    let d = vr % head_v_dim;
                    (head as f32 + 1.0) * 10.0 + (d as f32) * 0.25 + (c as f32) * 0.001
                }
            })
            .collect();
        let gate_vals: Vec<f32> = (0..value_dim * hidden)
            .map(|i| {
                let r = i / hidden;
                let c = i % hidden;
                ((r / head_v_dim) as f32 + 1.0) * 5.0 + (r % head_v_dim) as f32 * 0.1 + c as f32 * 0.002
            })
            .collect();
        let alpha_vals: Vec<f32> = (0..num_v_heads * hidden)
            .map(|i| ((i / hidden) as f32 + 1.0) * 3.0 + (i % hidden) as f32 * 0.01)
            .collect();
        let beta_vals: Vec<f32> = (0..num_v_heads * hidden)
            .map(|i| -(((i / hidden) as f32 + 1.0) * 2.0) + (i % hidden) as f32 * 0.01)
            .collect();
        let a_log_vals: Vec<f32> = vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6];
        let dt_bias_vals: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let conv_vals: Vec<f32> = (0..qkv_rows * conv_k)
            .map(|i| {
                let r = i / conv_k;
                let k = i % conv_k;
                let raw = if r < qk_rows {
                    -50.0 - (r as f32) - (k as f32) * 0.25
                } else {
                    let vr = r - qk_rows;
                    ((vr / head_v_dim) as f32 + 1.0) * 4.0
                        + (vr % head_v_dim) as f32 * 0.25
                        + k as f32 * 0.0625
                };
                decode::elem::bf16(decode::bf16(raw))
            })
            .collect();
        let out_vals: Vec<f32> = (0..hidden * value_dim)
            .map(|i| {
                let r = i / value_dim;
                let c = i % value_dim;
                let head = c / head_v_dim;
                let d = c % head_v_dim;
                (head as f32 + 1.0) * 7.0 + (d as f32) * 0.125 + (r as f32) * 0.01
            })
            .collect();
        let ssm_norm_vals: Vec<f32> = (0..head_v_dim).map(|i| 0.5 + (i as f32) * 0.25).collect();

        push_bf16(
            &mut chunk,
            &mut tensors,
            "model.language_model.embed_tokens.weight",
            vec![8, hidden as u64],
            &vec![0.25; 8 * hidden],
        );
        // Layer 0: Direct F32 + PromoteDirectToF32 covering all 8 linear-attention tensors + ssm_norm.
        push_f32(
            &mut chunk,
            &mut tensors,
            "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
            vec![qkv_rows as u64, hidden as u64],
            &qkv_vals,
        );
        push_f32(
            &mut chunk,
            &mut tensors,
            "model.language_model.layers.0.linear_attn.in_proj_z.weight",
            vec![value_dim as u64, hidden as u64],
            &gate_vals,
        );
        push_f32(
            &mut chunk,
            &mut tensors,
            "model.language_model.layers.0.linear_attn.in_proj_a.weight",
            vec![num_v_heads as u64, hidden as u64],
            &alpha_vals,
        );
        push_f32(
            &mut chunk,
            &mut tensors,
            "model.language_model.layers.0.linear_attn.in_proj_b.weight",
            vec![num_v_heads as u64, hidden as u64],
            &beta_vals,
        );
        push_f32(
            &mut chunk,
            &mut tensors,
            "model.language_model.layers.0.linear_attn.A_log",
            vec![num_v_heads as u64],
            &a_log_vals,
        );
        push_bf16(
            &mut chunk,
            &mut tensors,
            "model.language_model.layers.0.linear_attn.dt_bias",
            vec![num_v_heads as u64],
            &dt_bias_vals,
        );
        push_bf16(
            &mut chunk,
            &mut tensors,
            "model.language_model.layers.0.linear_attn.conv1d.weight",
            vec![qkv_rows as u64, 1, conv_k as u64],
            &conv_vals,
        );
        push_f32(
            &mut chunk,
            &mut tensors,
            "model.language_model.layers.0.linear_attn.out_proj.weight",
            vec![hidden as u64, value_dim as u64],
            &out_vals,
        );
        push_bf16(
            &mut chunk,
            &mut tensors,
            "model.language_model.layers.0.linear_attn.norm.weight",
            vec![head_v_dim as u64],
            &ssm_norm_vals,
        );

        // Layer 1: `fp8.rowwise` encoded `in_proj_qkv` (V-slice rows) & `out_proj` (cols) -> Q8_0,
        // verifying the Q8_0 fast path is bypassed when `qwen35_v_reorder.is_some()`!
        // Keep values tightly bounded in [-0.5, 0.5] with distinct per-head signatures.
        let fp8_qkv_vals: Vec<f32> = (0..qkv_rows * hidden)
            .map(|i| {
                let r = i / hidden;
                let c = i % hidden;
                if r < qk_rows {
                    -0.4 + (r as f32) * 0.01 + (c as f32) * 0.001
                } else {
                    let head = (r - qk_rows) / head_v_dim;
                    ((head as f32) - 2.5) * 0.12 + (c as f32) * 0.001
                }
            })
            .collect();
        let fp8_out_vals: Vec<f32> = (0..hidden * value_dim)
            .map(|i| {
                let r = i / value_dim;
                let c = i % value_dim;
                let head = c / head_v_dim;
                ((head as f32) - 2.5) * 0.14 + (r as f32) * 0.002
            })
            .collect();
        let fp8_qkv_shape = vec![qkv_rows as u64, hidden as u64];
        let fp8_qkv_parts: Vec<Part> = encode_fp8_rowwise_parts(&fp8_qkv_shape, &Dtype::BF16, &fp8_qkv_vals)
            .into_iter()
            .map(|p| append_aligned_part(&mut chunk, &p.role, p.dtype, p.shape, &p.bytes))
            .collect();
        tensors.push(Tensor {
            key: "model.language_model.layers.1.linear_attn.in_proj_qkv.weight".into(),
            dtype: Dtype::BF16,
            shape: fp8_qkv_shape,
            body: Body::Encoded {
                encoding: Encoding::fp8_rowwise(),
                parts: fp8_qkv_parts,
            },
        });
        let fp8_out_shape = vec![hidden as u64, value_dim as u64];
        let fp8_out_parts: Vec<Part> = encode_fp8_rowwise_parts(&fp8_out_shape, &Dtype::BF16, &fp8_out_vals)
            .into_iter()
            .map(|p| append_aligned_part(&mut chunk, &p.role, p.dtype, p.shape, &p.bytes))
            .collect();
        tensors.push(Tensor {
            key: "model.language_model.layers.1.linear_attn.out_proj.weight".into(),
            dtype: Dtype::BF16,
            shape: fp8_out_shape,
            body: Body::Encoded {
                encoding: Encoding::fp8_rowwise(),
                parts: fp8_out_parts,
            },
        });
        // Also test `PromoteEncodedToF32` on a non-multiple-of-32 2D `fp8.rowwise` `conv1d` `[112, 4]`.
        let fp8_conv_vals: Vec<f32> = (0..qkv_rows * conv_k)
            .map(|i| {
                let r = i / conv_k;
                if r < qk_rows {
                    -0.35 + (r as f32) * 0.01
                } else {
                    let head = (r - qk_rows) / head_v_dim;
                    ((head as f32) - 2.5) * 0.15
                }
            })
            .collect();
        let fp8_conv_shape = vec![qkv_rows as u64, conv_k as u64];
        let fp8_conv_parts: Vec<Part> = encode_fp8_rowwise_parts(&fp8_conv_shape, &Dtype::BF16, &fp8_conv_vals)
            .into_iter()
            .map(|p| append_aligned_part(&mut chunk, &p.role, p.dtype, p.shape, &p.bytes))
            .collect();
        tensors.push(Tensor {
            key: "model.language_model.layers.1.linear_attn.conv1d.weight".into(),
            dtype: Dtype::BF16,
            shape: fp8_conv_shape,
            body: Body::Encoded {
                encoding: Encoding::fp8_rowwise(),
                parts: fp8_conv_parts,
            },
        });

        let chunk_ref = store.put_bytes(&chunk).unwrap();
        let tok_json = serde_json::to_vec(&serde_json::json!({
            "model": {
                "vocab": {"<|endoftext|>": 0, "a": 1, "b": 2},
                "merges": []
            }
        }))
        .unwrap();
        let mut assets = BTreeMap::new();
        assets.insert("tokenizer.json".into(), store.put_bytes(&tok_json).unwrap());

        let mut cfg = Config::new();
        cfg.insert(
            "architectures".into(),
            serde_json::json!(["Qwen3_5ForConditionalGeneration"]),
        );
        cfg.insert("model_type".into(), serde_json::json!("qwen3_5"));
        cfg.insert(
            "text_config".into(),
            serde_json::json!({
                "model_type": "qwen3_5_text",
                "vocab_size": 8,
                "hidden_size": hidden,
                "intermediate_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "rms_norm_eps": 1e-6,
                "max_position_embeddings": 64,
                "linear_conv_kernel_dim": conv_k,
                "linear_key_head_dim": head_k_dim,
                "linear_value_head_dim": head_v_dim,
                "linear_num_key_heads": num_k_heads,
                "linear_num_value_heads": num_v_heads,
                "layer_types": ["linear_attention", "linear_attention"],
                "rope_parameters": {
                    "rope_theta": 1000000.0,
                    "partial_rotary_factor": 0.5,
                    "mrope_section": [1, 1, 0]
                }
            }),
        );

        let header = Header::new(
            vec![chunk_ref],
            None,
            vec![Component {
                name: "model".into(),
                class: ClassRef::new("transformers", "4", "Qwen3_5ForConditionalGeneration"),
                config: cfg,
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

        let read_f32 = |name: &str| -> Vec<f32> {
            let info = plan.tensor(name).unwrap_or_else(|| panic!("missing {name}"));
            assert_eq!(info.ggml_type_name, "f32", "{name} must be f32");
            let mut buf = vec![0u8; info.nbytes as usize];
            plan.read_tensor_bytes(&ck, name, &mut buf).unwrap();
            buf.as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect()
        };

        // Verify metadata tags on all 8 tensors + exclusion of ssm_norm.
        assert_eq!(
            plan.tensor("blk.0.attn_qkv.weight").unwrap().qwen35_v_reorder,
            Some(Qwen35VReorder::Rows {
                row_offset: qk_rows as u64,
                num_k_heads: num_k_heads as u64,
                num_v_per_k: num_v_per_k as u64,
                head_dim: head_v_dim as u64,
            })
        );
        assert_eq!(
            plan.tensor("blk.0.ssm_out.weight").unwrap().qwen35_v_reorder,
            Some(Qwen35VReorder::Cols {
                num_k_heads: num_k_heads as u64,
                num_v_per_k: num_v_per_k as u64,
                head_dim: head_v_dim as u64,
            })
        );
        assert_eq!(
            plan.tensor("blk.0.ssm_norm.weight").unwrap().qwen35_v_reorder,
            None
        );

        // 1. attn_qkv.weight (Q/K untouched, V-slice rows reordered).
        let expected_qkv = permute_rows_ref(&qkv_vals, hidden, qk_rows, head_v_dim);
        assert_eq!(read_f32("blk.0.attn_qkv.weight"), expected_qkv);

        // 2. attn_gate.weight (full V rows reordered).
        let expected_gate = permute_rows_ref(&gate_vals, hidden, 0, head_v_dim);
        assert_eq!(read_f32("blk.0.attn_gate.weight"), expected_gate);

        // 3. ssm_alpha.weight & 4. ssm_beta.weight (head rows reordered).
        assert_eq!(
            read_f32("blk.0.ssm_alpha.weight"),
            permute_rows_ref(&alpha_vals, hidden, 0, 1)
        );
        assert_eq!(
            read_f32("blk.0.ssm_beta.weight"),
            permute_rows_ref(&beta_vals, hidden, 0, 1)
        );

        // 5. ssm_a (1D dim0 reordered + `-exp(x)`).
        let got_a = read_f32("blk.0.ssm_a");
        let expected_a: Vec<f32> = expected_head_src_order
            .iter()
            .map(|&h| -a_log_vals[h].exp())
            .collect();
        for (g, e) in got_a.iter().zip(&expected_a) {
            assert!((g - e).abs() < 1e-5, "ssm_a mismatch: got {g}, expected {e}");
        }

        // 6. ssm_dt.bias (1D BF16 promoted to F32 + dim0 reordered).
        let expected_dt: Vec<f32> = expected_head_src_order
            .iter()
            .map(|&h| dt_bias_vals[h])
            .collect();
        assert_eq!(read_f32("blk.0.ssm_dt.bias"), expected_dt);

        // 7. ssm_conv1d.weight (3D->2D BF16 promoted to F32 + V-slice rows reordered).
        let expected_conv = permute_rows_ref(&conv_vals, conv_k, qk_rows, head_v_dim);
        assert_eq!(read_f32("blk.0.ssm_conv1d.weight"), expected_conv);

        // 8. ssm_out.weight (2D columns reordered).
        let expected_out = permute_cols_ref(&out_vals, hidden, value_dim, head_v_dim);
        assert_eq!(read_f32("blk.0.ssm_out.weight"), expected_out);

        // 9. ssm_norm.weight MUST NOT be reordered or +1.0 shifted.
        assert_eq!(read_f32("blk.0.ssm_norm.weight"), ssm_norm_vals);

        // 10. Layer 1 Q8_0 fast-path guard: fp8.rowwise `attn_qkv` (V-slice rows) & `ssm_out` (cols)
        // must decode logically -> reorder -> pack_logical_to_q8_0.
        for (llama_name, expected_vals) in [
            (
                "blk.1.attn_qkv.weight",
                permute_rows_ref(&fp8_qkv_vals, hidden, qk_rows, head_v_dim),
            ),
            (
                "blk.1.ssm_out.weight",
                permute_cols_ref(&fp8_out_vals, hidden, value_dim, head_v_dim),
            ),
        ] {
            let info = plan.tensor(llama_name).unwrap();
            assert_eq!(info.ggml_type_name, "q8_0");
            assert!(info.qwen35_v_reorder.is_some());
            assert!(matches!(
                info.read_mode,
                TensorReadMode::TranscodeEncodedToQ8_0 { .. }
            ));
            let mut q8_buf = vec![0u8; info.nbytes as usize];
            plan.read_tensor_bytes(&ck, llama_name, &mut q8_buf).unwrap();
            let got = dequantize_q8_0(&q8_buf);
            let max_err = got
                .iter()
                .zip(&expected_vals)
                .map(|(g, e)| (g - e).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err < 0.03,
                "{llama_name} Q8_0 reordered values diverged from expected (max_err={max_err})"
            );
        }

        // 11. Layer 1 `PromoteEncodedToF32` on fp8.rowwise `ssm_conv1d.weight`.
        let conv1_info = plan.tensor("blk.1.ssm_conv1d.weight").unwrap();
        assert!(matches!(
            conv1_info.read_mode,
            TensorReadMode::PromoteEncodedToF32 { .. }
        ));
        let got_conv1 = read_f32("blk.1.ssm_conv1d.weight");
        let expected_conv1 = permute_rows_ref(&fp8_conv_vals, conv_k, qk_rows, head_v_dim);
        let conv1_err = got_conv1
            .iter()
            .zip(&expected_conv1)
            .map(|(g, e)| (g - e).abs())
            .fold(0.0f32, f32::max);
        assert!(
            conv1_err < 0.03,
            "blk.1.ssm_conv1d.weight PromoteEncodedToF32 V-slice reorder diverged (max_err={conv1_err})"
        );
    }

    #[test]
    fn missing_chunk_during_read_tensor_bytes_reports_tensor_and_object_hash() {
        let dir = tempfile::tempdir().unwrap();
        let store = tensorfs::store::Store::shared(dir.path()).unwrap();

        let missing_sha = "3764057e9d42925dcc58097f7e564fadc5fbb1c7123ad92d097a4e310092b93a";
        let missing_obj = ObjectRef {
            sha256: missing_sha.to_owned(),
            length: 64,
        };
        let comp = Component {
            name: "model".into(),
            class: ClassRef::new("llm", "1", "LlamaForCausalLM"),
            config: serde_json::Map::new(),
            tensors: vec![Tensor {
                key: "blk.0.attn_q.weight".into(),
                dtype: Dtype::F32,
                shape: vec![4, 4],
                body: Body::Data(Location {
                    chunk: 0,
                    offset: 0,
                    length: 64,
                }),
            }],
            assets: BTreeMap::new(),
            ..Default::default()
        };
        let header = Header::new(vec![missing_obj], None, vec![comp], BTreeMap::new()).unwrap();
        let header_ref = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
        let ck = store.checkpoint(&header_ref).unwrap();

        let plan = GgufMetadataPlan::from_checkpoint(&ck, Some("model")).unwrap();
        let mut dst = vec![0u8; 64];
        let err = plan
            .read_tensor_bytes(&ck, "blk.0.attn_q.weight", &mut dst)
            .unwrap_err()
            .to_string();
        assert!(err.contains("blk.0.attn_q.weight"), "{err}");
        assert!(err.contains(missing_sha), "{err}");
        assert!(err.contains("not downloaded locally"), "{err}");
        assert!(err.contains(&header_ref.sha256[..12]), "{err}");
    }

    #[test]
    fn read_tensor_bytes_with_lora_bakes_bf16_delta_and_leaves_unmatched_untouched() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();

        let mut base_chunk = Vec::new();
        let push_bf16 = |buf: &mut Vec<u8>, vals: &[f32]| -> Location {
            let pad = (4096 - (buf.len() % 4096)) % 4096;
            buf.resize(buf.len() + pad, 0);
            let offset = buf.len() as u64;
            for &v in vals {
                buf.extend_from_slice(&decode::bf16(v).to_le_bytes());
            }
            Location {
                chunk: 0,
                offset,
                length: (vals.len() * 2) as u64,
            }
        };
        let q_loc = push_bf16(&mut base_chunk, &[2.0; 16]);
        let k_loc = push_bf16(&mut base_chunk, &[3.0; 16]);
        let base_chunk_ref = store.put_bytes(&base_chunk).unwrap();

        let mut gguf_kv = serde_json::Map::new();
        gguf_kv.insert(
            "general.architecture".into(),
            serde_json::json!({"type": "STRING", "value": "qwen3vl"}),
        );
        let mut base_cfg = Config::new();
        base_cfg.insert("gguf".into(), Json::Object(gguf_kv));

        let base_header = Header::new(
            vec![base_chunk_ref],
            None,
            vec![Component {
                name: "model".into(),
                class: ClassRef::new("cozy", "0", "ggml"),
                config: base_cfg,
                tensors: vec![
                    Tensor {
                        key: "model.language_model.layers.0.self_attn.q_proj.weight".into(),
                        dtype: Dtype::BF16,
                        shape: vec![4, 4],
                        body: Body::Data(q_loc),
                    },
                    Tensor {
                        key: "model.language_model.layers.0.self_attn.k_proj.weight".into(),
                        dtype: Dtype::BF16,
                        shape: vec![4, 4],
                        body: Body::Data(k_loc),
                    },
                ],
                assets: BTreeMap::new(),
                config_file: None,
            }],
            BTreeMap::new(),
        )
        .unwrap();
        let base_ref = store.put_bytes(&base_header.to_cbor().unwrap()).unwrap();
        let base_ck = store.checkpoint(&base_ref).unwrap();

        // Build LoRA targeting q_proj only: r=2, alpha=0.5 -> scale=0.25, A=1, B=2 => delta=+1.0.
        let mut lora_chunk = Vec::new();
        let push_f32 = |buf: &mut Vec<u8>, vals: &[f32]| -> Location {
            let pad = (4096 - (buf.len() % 4096)) % 4096;
            buf.resize(buf.len() + pad, 0);
            let offset = buf.len() as u64;
            for &v in vals {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            Location {
                chunk: 0,
                offset,
                length: (vals.len() * 4) as u64,
            }
        };
        let a_loc = push_f32(&mut lora_chunk, &[1.0; 8]);
        let b_loc = push_f32(&mut lora_chunk, &[2.0; 8]);
        let lora_chunk_ref = store.put_bytes(&lora_chunk).unwrap();
        let mut lora_cfg = Config::new();
        lora_cfg.insert("peft_type".into(), serde_json::json!("LORA"));
        lora_cfg.insert("r".into(), serde_json::json!(2));
        lora_cfg.insert("lora_alpha".into(), serde_json::json!(0.5));
        let lora_header = Header::new(
            vec![lora_chunk_ref],
            None,
            vec![Component {
                name: "model".into(),
                class: ClassRef::default(),
                config: lora_cfg,
                tensors: vec![
                    Tensor {
                        key: "model.language_model.layers.0.self_attn.q_proj.lora_A.weight".into(),
                        dtype: Dtype::F32,
                        shape: vec![2, 4],
                        body: Body::Data(a_loc),
                    },
                    Tensor {
                        key: "model.language_model.layers.0.self_attn.q_proj.lora_B.weight".into(),
                        dtype: Dtype::F32,
                        shape: vec![4, 2],
                        body: Body::Data(b_loc),
                    },
                ],
                assets: BTreeMap::new(),
                config_file: Some("adapter_config.json".into()),
            }],
            BTreeMap::new(),
        )
        .unwrap();
        let lora_ref = store.put_bytes(&lora_header.to_cbor().unwrap()).unwrap();
        let lora_ck = store.checkpoint(&lora_ref).unwrap();
        let overlay = crate::lora::LoraOverlay::from_checkpoints(vec![(lora_ck, None)]).unwrap();

        let plan = GgufMetadataPlan::from_checkpoint(&base_ck, Some("model")).unwrap();
        let mut q_baked = vec![0u8; 32];
        plan.read_tensor_bytes_with_lora(
            &base_ck,
            Some(&overlay),
            "blk.0.attn_q.weight",
            &mut q_baked,
        )
        .unwrap();
        for pair in q_baked.as_chunks::<2>().0 {
            let v = decode::elem::bf16(u16::from_le_bytes(*pair));
            assert!((v - 3.0).abs() < 1e-3, "expected 2.0 + 1.0 = 3.0, got {v}");
        }

        let mut k_baked = vec![0u8; 32];
        let mut k_base = vec![0u8; 32];
        plan.read_tensor_bytes(&base_ck, "blk.0.attn_k.weight", &mut k_base)
            .unwrap();
        plan.read_tensor_bytes_with_lora(
            &base_ck,
            Some(&overlay),
            "blk.0.attn_k.weight",
            &mut k_baked,
        )
        .unwrap();
        assert_eq!(k_baked, k_base, "unmatched k_proj must remain bit-identical");
    }

    #[test]
    fn read_tensor_bytes_baked_lora_matches_reference_for_direct_fp8_and_convrot_with_permute() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();

        let push_aligned = |buf: &mut Vec<u8>, bytes: &[u8]| -> Location {
            let align = 4096usize;
            let pad = (align - (buf.len() % align)) % align;
            buf.resize(buf.len() + pad, 0);
            let offset = buf.len() as u64;
            buf.extend_from_slice(bytes);
            Location {
                chunk: 0,
                offset,
                length: bytes.len() as u64,
            }
        };

        // Deterministic FP32 generator with exact dyadic-friendly values so Q8_0/BF16 rounding
        // is well-conditioned and bit-identical across reference vs fused strip paths.
        let gen_f32 = |n: usize, seed: u64| -> Vec<f32> {
            let mut s = seed;
            (0..n)
                .map(|_| {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let q = (((s >> 48) & 0x3f) as i32) - 32;
                    (q as f32) * 0.03125
                })
                .collect()
        };

        // Case 1: Direct BF16 [64, 128] with permute_heads = 4
        // Case 2: Encoded fp8.rowwise -> Q8_0 [160, 128] (multi-threaded strip) with permute_heads = 4
        // Case 3: Encoded int8.convrot (rotation_size=64) -> Q8_0 [160, 128] (multi-threaded strip) with permute_heads = 4
        // Case 4: Encoded int8.convrot (rotation_size=16) -> Q8_0 [32, 64] with Qwen35VReorder::Cols
        let mut base_chunk = Vec::new();

        // 1. Direct BF16 [64, 128]
        let direct_vals = gen_f32(64 * 128, 0x1111);
        let direct_bytes: Vec<u8> = direct_vals
            .iter()
            .flat_map(|&v| decode::bf16(v).to_le_bytes())
            .collect();
        let direct_loc = push_aligned(&mut base_chunk, &direct_bytes);

        // 2. fp8.rowwise [160, 128]
        let fp8_codes: Vec<u8> = (0..(160 * 128))
            .map(|i| {
                let b = ((i * 37 + 13) & 0x7f) as u8;
                // Avoid E4M3 NaN (0x7f / 0xff)
                if (b & 0x7f) == 0x7f { 0x38 } else { b | (((i & 1) as u8) << 7) }
            })
            .collect();
        let fp8_scales: Vec<f32> = (0..160).map(|r| 0.015625 * (1.0 + (r % 7) as f32)).collect();
        let fp8_scale_bytes: Vec<u8> = fp8_scales.iter().flat_map(|s| s.to_le_bytes()).collect();
        let fp8_w_loc = push_aligned(&mut base_chunk, &fp8_codes);
        let fp8_s_loc = push_aligned(&mut base_chunk, &fp8_scale_bytes);

        // 3. int8.convrot [160, 128] (rotation_size = 64)
        let conv_codes: Vec<u8> = (0..(160 * 128))
            .map(|i| ((((i * 53 + 7) % 241) as i32) - 120) as i8 as u8)
            .collect();
        let conv_scales: Vec<f32> = (0..160).map(|r| 0.0078125 * (1.0 + (r % 5) as f32)).collect();
        let conv_scale_bytes: Vec<u8> = conv_scales.iter().flat_map(|s| s.to_le_bytes()).collect();
        let conv_w_loc = push_aligned(&mut base_chunk, &conv_codes);
        let conv_s_loc = push_aligned(&mut base_chunk, &conv_scale_bytes);

        // 4. int8.convrot [32, 64] (rotation_size = 16) for Qwen35VReorder::Cols
        let col_codes: Vec<u8> = (0..(32 * 64))
            .map(|i| ((((i * 29 + 11) % 201) as i32) - 100) as i8 as u8)
            .collect();
        let col_scales: Vec<f32> = (0..32).map(|r| 0.015625 * (1.0 + (r % 4) as f32)).collect();
        let col_scale_bytes: Vec<u8> = col_scales.iter().flat_map(|s| s.to_le_bytes()).collect();
        let col_w_loc = push_aligned(&mut base_chunk, &col_codes);
        let col_s_loc = push_aligned(&mut base_chunk, &col_scale_bytes);

        let base_chunk_ref = store.put_bytes(&base_chunk).unwrap();

        let mut conv64_params = BTreeMap::new();
        conv64_params.insert(
            "rotation".into(),
            tensorfs::format::Value::Str("kron_regular_h4".into()),
        );
        conv64_params.insert("rotation_size".into(), tensorfs::format::Value::Int(64));

        let mut conv16_params = BTreeMap::new();
        conv16_params.insert(
            "rotation".into(),
            tensorfs::format::Value::Str("kron_regular_h4".into()),
        );
        conv16_params.insert("rotation_size".into(), tensorfs::format::Value::Int(16));

        let base_header = Header::new(
            vec![base_chunk_ref],
            None,
            vec![Component {
                name: "model".into(),
                class: ClassRef::new("cozy", "0", "ggml"),
                config: Config::new(),
                tensors: vec![
                    Tensor {
                        key: "model.language_model.layers.0.self_attn.q_proj.weight".into(),
                        dtype: Dtype::BF16,
                        shape: vec![64, 128],
                        body: Body::Data(direct_loc.clone()),
                    },
                    Tensor {
                        key: "model.language_model.layers.0.self_attn.k_proj.weight".into(),
                        dtype: Dtype::BF16,
                        shape: vec![160, 128],
                        body: Body::Encoded {
                            encoding: Encoding {
                                scheme: "fp8.rowwise".into(),
                                params: BTreeMap::new(),
                            },
                            parts: vec![
                                Part {
                                    role: "weight".into(),
                                    dtype: Dtype::F8_E4M3,
                                    shape: vec![160, 128],
                                    chunk: 0,
                                    offset: fp8_w_loc.offset,
                                    length: fp8_w_loc.length,
                                },
                                Part {
                                    role: "scale".into(),
                                    dtype: Dtype::F32,
                                    shape: vec![160],
                                    chunk: 0,
                                    offset: fp8_s_loc.offset,
                                    length: fp8_s_loc.length,
                                },
                            ],
                        },
                    },
                    Tensor {
                        key: "model.language_model.layers.1.self_attn.q_proj.weight".into(),
                        dtype: Dtype::BF16,
                        shape: vec![160, 128],
                        body: Body::Encoded {
                            encoding: Encoding {
                                scheme: "int8.convrot".into(),
                                params: conv64_params,
                            },
                            parts: vec![
                                Part {
                                    role: "weight".into(),
                                    dtype: Dtype::I8,
                                    shape: vec![160, 128],
                                    chunk: 0,
                                    offset: conv_w_loc.offset,
                                    length: conv_w_loc.length,
                                },
                                Part {
                                    role: "scale".into(),
                                    dtype: Dtype::F32,
                                    shape: vec![160],
                                    chunk: 0,
                                    offset: conv_s_loc.offset,
                                    length: conv_s_loc.length,
                                },
                            ],
                        },
                    },
                    Tensor {
                        key: "model.language_model.layers.1.self_attn.o_proj.weight".into(),
                        dtype: Dtype::BF16,
                        shape: vec![32, 64],
                        body: Body::Encoded {
                            encoding: Encoding {
                                scheme: "int8.convrot".into(),
                                params: conv16_params,
                            },
                            parts: vec![
                                Part {
                                    role: "weight".into(),
                                    dtype: Dtype::I8,
                                    shape: vec![32, 64],
                                    chunk: 0,
                                    offset: col_w_loc.offset,
                                    length: col_w_loc.length,
                                },
                                Part {
                                    role: "scale".into(),
                                    dtype: Dtype::F32,
                                    shape: vec![32],
                                    chunk: 0,
                                    offset: col_s_loc.offset,
                                    length: col_s_loc.length,
                                },
                            ],
                        },
                    },
                ],
                assets: BTreeMap::new(),
                config_file: None,
            }],
            BTreeMap::new(),
        )
        .unwrap();
        let base_ref = store.put_bytes(&base_header.to_cbor().unwrap()).unwrap();
        let base_ck = store.checkpoint(&base_ref).unwrap();

        // Build LoRA checkpoint targeting all 4 tensors with non-multiple rank=37 (alpha=9.25 -> scale=0.25).
        let rank = 37usize;
        let scale = 0.25f32;
        let lora_specs = [
            ("model.language_model.layers.0.self_attn.q_proj", 64usize, 128usize, 0x2001u64),
            ("model.language_model.layers.0.self_attn.k_proj", 160, 128, 0x2002),
            ("model.language_model.layers.1.self_attn.q_proj", 160, 128, 0x2003),
            ("model.language_model.layers.1.self_attn.o_proj", 32, 64, 0x2004),
        ];

        let mut lora_chunk = Vec::new();
        let mut lora_tensors = Vec::new();
        let mut lora_ab: Vec<(Vec<f32>, Vec<f32>)> = Vec::new();
        for &(stem, rows, cols, seed) in &lora_specs {
            let a_vals = gen_f32(rank * cols, seed);
            let b_vals = gen_f32(rows * rank, seed ^ 0x5555);
            let a_bytes: Vec<u8> = a_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            let b_bytes: Vec<u8> = b_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            let a_loc = push_aligned(&mut lora_chunk, &a_bytes);
            let b_loc = push_aligned(&mut lora_chunk, &b_bytes);
            lora_tensors.push(Tensor {
                key: format!("base_model.model.{stem}.lora_A.weight"),
                dtype: Dtype::F32,
                shape: vec![rank as u64, cols as u64],
                body: Body::Data(a_loc),
            });
            lora_tensors.push(Tensor {
                key: format!("base_model.model.{stem}.lora_B.weight"),
                dtype: Dtype::F32,
                shape: vec![rows as u64, rank as u64],
                body: Body::Data(b_loc),
            });
            lora_ab.push((a_vals, b_vals));
        }
        let lora_chunk_ref = store.put_bytes(&lora_chunk).unwrap();
        let mut lora_cfg = Config::new();
        lora_cfg.insert("peft_type".into(), serde_json::json!("LORA"));
        lora_cfg.insert("r".into(), serde_json::json!(rank));
        lora_cfg.insert("lora_alpha".into(), serde_json::json!((rank as f64) * (scale as f64)));
        let lora_header = Header::new(
            vec![lora_chunk_ref],
            None,
            vec![Component {
                name: "model".into(),
                class: ClassRef::default(),
                config: lora_cfg,
                tensors: lora_tensors,
                assets: BTreeMap::new(),
                config_file: Some("adapter_config.json".into()),
            }],
            BTreeMap::new(),
        )
        .unwrap();
        let lora_ref = store.put_bytes(&lora_header.to_cbor().unwrap()).unwrap();
        let lora_ck = store.checkpoint(&lora_ref).unwrap();
        let overlay = crate::lora::LoraOverlay::from_checkpoints(vec![(lora_ck, None)]).unwrap();

        let plan = GgufMetadataPlan {
            version: 3,
            kv: Vec::new(),
            tensors: vec![
                MappedTensor {
                    llama_name: "blk.0.attn_q.weight".into(),
                    source_key: Some("model.language_model.layers.0.self_attn.q_proj.weight".into()),
                    ggml_type_name: "bf16".into(),
                    ggml_type_id: 30,
                    ne: vec![128, 64],
                    nbytes: (64 * 128 * 2) as u64,
                    sources: vec![direct_loc],
                    permute_heads: Some(4),
                    qwen35_v_reorder: None,
                    read_mode: TensorReadMode::Direct,
                    f32_transform: F32ElementTransform::None,
                },
                MappedTensor {
                    llama_name: "blk.0.attn_k.weight".into(),
                    source_key: Some("model.language_model.layers.0.self_attn.k_proj.weight".into()),
                    ggml_type_name: "q8_0".into(),
                    ggml_type_id: 8,
                    ne: vec![128, 160],
                    nbytes: (160 * (128 / 32) * 34) as u64,
                    sources: Vec::new(),
                    permute_heads: Some(4),
                    qwen35_v_reorder: None,
                    read_mode: TensorReadMode::TranscodeEncodedToQ8_0 {
                        component: "model".into(),
                        cozy_key: "model.language_model.layers.0.self_attn.k_proj.weight".into(),
                        logical_dtype: Dtype::BF16,
                    },
                    f32_transform: F32ElementTransform::None,
                },
                MappedTensor {
                    llama_name: "blk.1.attn_q.weight".into(),
                    source_key: Some("model.language_model.layers.1.self_attn.q_proj.weight".into()),
                    ggml_type_name: "q8_0".into(),
                    ggml_type_id: 8,
                    ne: vec![128, 160],
                    nbytes: (160 * (128 / 32) * 34) as u64,
                    sources: Vec::new(),
                    permute_heads: Some(4),
                    qwen35_v_reorder: None,
                    read_mode: TensorReadMode::TranscodeEncodedToQ8_0 {
                        component: "model".into(),
                        cozy_key: "model.language_model.layers.1.self_attn.q_proj.weight".into(),
                        logical_dtype: Dtype::BF16,
                    },
                    f32_transform: F32ElementTransform::None,
                },
                MappedTensor {
                    llama_name: "blk.1.attn_output.weight".into(),
                    source_key: Some("model.language_model.layers.1.self_attn.o_proj.weight".into()),
                    ggml_type_name: "q8_0".into(),
                    ggml_type_id: 8,
                    ne: vec![64, 32],
                    nbytes: (32 * (64 / 32) * 34) as u64,
                    sources: Vec::new(),
                    permute_heads: None,
                    qwen35_v_reorder: Some(Qwen35VReorder::Cols {
                        num_k_heads: 2,
                        num_v_per_k: 2,
                        head_dim: 16,
                    }),
                    read_mode: TensorReadMode::TranscodeEncodedToQ8_0 {
                        component: "model".into(),
                        cozy_key: "model.language_model.layers.1.self_attn.o_proj.weight".into(),
                        logical_dtype: Dtype::BF16,
                    },
                    f32_transform: F32ElementTransform::None,
                },
            ],
            tensor_index: [
                ("blk.0.attn_q.weight".into(), 0),
                ("blk.0.attn_k.weight".into(), 1),
                ("blk.1.attn_q.weight".into(), 2),
                ("blk.1.attn_output.weight".into(), 3),
            ]
            .into_iter()
            .collect(),
            unbakeable_lora_targets: Vec::new(),
        };

        // Reference sequential FP32 oracle for each tensor: ck.read -> decode -> naive W + scale*(B@A)
        // -> permute / reorder -> encode to target ggml bytes.
        for (idx, info) in plan.tensors.iter().enumerate() {
            let cols = info.ne[0] as usize;
            let rows = info.ne[1] as usize;
            let src_key = info.source_key.as_deref().unwrap();
            let raw_logical = base_ck.read("model", src_key).unwrap();
            let mut ref_f32: Vec<f32> = raw_logical
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| decode::elem::bf16(u16::from_le_bytes(b)))
                .collect();
            let (ref a, ref b) = lora_ab[idx];
            for r in 0..rows {
                for k in 0..rank {
                    let s_b = scale * b[r * rank + k];
                    for c in 0..cols {
                        ref_f32[r * cols + c] += s_b * a[k * cols + c];
                    }
                }
            }
            let mut ref_f32_bytes: Vec<u8> =
                ref_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
            if let Some(heads) = info.permute_heads {
                ref_f32_bytes = permute_qk_rows(&ref_f32_bytes, rows as u64, heads).unwrap();
            }
            if let Some(reorder) = info.qwen35_v_reorder {
                ref_f32_bytes =
                    reorder_qwen35_v_heads(&ref_f32_bytes, &info.ne, 4, reorder, &info.llama_name)
                        .unwrap();
            }
            let ref_permuted: Vec<f32> = ref_f32_bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b))
                .collect();
            let mut expected = vec![0u8; info.nbytes as usize];
            encode_f32_to_ggml_bytes(&info.ggml_type_name, &ref_permuted, &mut expected, &info.llama_name)
                .unwrap();

            let mut got = vec![0u8; info.nbytes as usize];
            plan.read_tensor_bytes_with_lora(&base_ck, Some(&overlay), &info.llama_name, &mut got)
                .unwrap();

            assert_eq!(
                got, expected,
                "LoRA-baked bytes diverged from reference FP32 oracle for `{}`",
                info.llama_name
            );
        }
    }

    #[test]
    fn from_cached_gguf_file_rejects_mismatched_tensor_and_offset_lengths() {
        let (_dir, ck) = make_ggml_fixture_checkpoint();
        let plan = GgufMetadataPlan::from_checkpoint(&ck, Some("model")).expect("plan");
        assert!(plan.tensors.len() >= 2);
        let mut layout = plan.encode_gguf_header_and_layout().expect("layout");
        // Drop one offset so `plan.tensors.len() != layout.tensor_offsets.len()`.
        layout.tensor_offsets.pop();

        let roomy = 32i64 * 1024 * 1024 * 1024;
        let buf = crate::allocator::PinnedHostBuf::try_alloc_for_test(
            layout.total_data_bytes as usize,
            roomy,
        )
        .expect("test pinned buf");
        let dummy_path = _dir.path().join("nonexistent.gguf");
        let err = PinnedModelWeights::from_cached_gguf_file(&dummy_path, &plan, &layout, buf)
            .err()
            .expect("mismatched tensor/offset table must return InvalidInput");
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
        assert!(err.to_string().contains("mismatch"), "{err}");
    }

    #[test]
    fn plain_f8_e4m3_maps_to_ggml_type_43_and_direct_streaming_matches_full_read() {
        let f8 = ggml_type_for_plain_dtype(&Dtype::F8_E4M3)
            .expect("plain Dtype::F8_E4M3 must map to GGML_TYPE_F8_E4M3");
        assert_eq!(f8.id, crate::ffi::GGML_TYPE_F8_E4M3);
        assert_eq!(f8.name, "f8_e4m3");

        // Verify `stream_direct_tensor_chunks` streams a tensor in tiny bounded chunks and
        // produces byte-identical output to `read_tensor_bytes`.
        let (_dir, ck) = make_ggml_fixture_checkpoint();
        let plan = GgufMetadataPlan::from_checkpoint(&ck, Some("model")).expect("plan");
        let target = plan
            .tensors
            .iter()
            .find(|t| plan.can_stream_direct_tensor(&t.llama_name, None) && t.nbytes >= 16)
            .expect("fixture has at least one streamable direct tensor");

        let mut expected = vec![0u8; target.nbytes as usize];
        plan.read_tensor_bytes(&ck, &target.llama_name, &mut expected)
            .expect("full read");

        let mut streamed = vec![0u8; target.nbytes as usize];
        let mut tiny_buf = [0u8; 7];
        let tiny_cap = tiny_buf.len();
        let mut chunk_count = 0usize;
        plan.stream_direct_tensor_chunks(
            &ck,
            &target.llama_name,
            target.nbytes,
            &mut tiny_buf,
            |off, bytes| {
                assert!(bytes.len() <= tiny_cap);
                let start = off as usize;
                streamed[start..start + bytes.len()].copy_from_slice(bytes);
                chunk_count += 1;
                Ok(())
            },
        )
        .expect("chunked stream");
        assert!(chunk_count >= 2, "expected multiple bounded chunks, got {chunk_count}");
        assert_eq!(streamed, expected);
    }

    #[test]
    fn qwen35moe_hf_plan_maps_fused_experts_squeezes_f32_gates_transforms_ssm_and_skips_mtp() {
        use serde_json::json;
        use tensorfs_tools::format::decode::PartBytes;
        use tensorfs_tools::format::encode::{quantize_measured, Input, FP8_ROWWISE_STRATEGY};
        use tensorfs::format::Encoding;

        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();
        let mut chunk = Vec::new();
        let mut tensors = Vec::new();

        let append_aligned = |chunk: &mut Vec<u8>, bytes: &[u8]| -> Location {
            let aligned = chunk.len().next_multiple_of(4096);
            chunk.resize(aligned, 0);
            let offset = chunk.len() as u64;
            chunk.extend_from_slice(bytes);
            Location {
                chunk: 0,
                offset,
                length: bytes.len() as u64,
            }
        };
        let push_bf16 = |chunk: &mut Vec<u8>,
                         tensors: &mut Vec<Tensor>,
                         key: &str,
                         shape: Vec<u64>,
                         vals: &[f32]| {
            let mut raw = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                raw.extend_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes());
            }
            let loc = append_aligned(chunk, &raw);
            tensors.push(Tensor {
                key: key.to_owned(),
                dtype: Dtype::BF16,
                shape,
                body: Body::Data(loc),
            });
        };
        let push_f32 = |chunk: &mut Vec<u8>,
                        tensors: &mut Vec<Tensor>,
                        key: &str,
                        shape: Vec<u64>,
                        vals: &[f32]| {
            let mut raw = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                raw.extend_from_slice(&v.to_le_bytes());
            }
            let loc = append_aligned(chunk, &raw);
            tensors.push(Tensor {
                key: key.to_owned(),
                dtype: Dtype::F32,
                shape,
                body: Body::Data(loc),
            });
        };
        let push_fp8_rowwise = |chunk: &mut Vec<u8>,
                                tensors: &mut Vec<Tensor>,
                                key: &str,
                                shape: Vec<u64>,
                                vals: &[f32]| {
            let mut raw = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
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
            .expect("encode fp8.rowwise");
            let mut parts = Vec::with_capacity(encoded.parts.len());
            for p in encoded.parts {
                let loc = append_aligned(chunk, &p.bytes);
                parts.push(Part {
                    role: p.role,
                    dtype: p.dtype,
                    shape: p.shape,
                    chunk: loc.chunk,
                    offset: loc.offset,
                    length: loc.length,
                });
            }
            tensors.push(Tensor {
                key: key.to_owned(),
                dtype: Dtype::BF16,
                shape,
                body: Body::Encoded { encoding, parts },
            });
        };

        let n_embd = 32usize;
        let n_expert = 4usize;
        let n_ff_exp = 16usize;
        let n_ff_shexp = 32usize;
        let num_k_heads = 2usize;
        let num_v_heads = 4usize; // asymmetric: num_v_per_k = 2
        let head_k_dim = 4usize;
        let head_v_dim = 4usize;
        let conv_dim = 2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim; // 32

        // Trunk embeddings & output norm
        push_bf16(&mut chunk, &mut tensors, "model.language_model.embed_tokens.weight", vec![8, n_embd as u64], &vec![0.5; 8 * n_embd]);
        let out_norm_vals: Vec<f32> = (0..n_embd).map(|i| (i as f32) * 0.25).collect();
        push_bf16(&mut chunk, &mut tensors, "model.language_model.norm.weight", vec![n_embd as u64], &out_norm_vals);

        // Layer 0 (linear_attention + MoE with plain BF16 routers/experts)
        let attn_norm_vals = vec![0.5f32; n_embd];
        let ssm_norm_vals = vec![2.0f32; head_v_dim];
        let a_log_vals = vec![0.0f32, 0.5, 1.0, 1.5];
        let conv_vals: Vec<f32> = (0..(conv_dim * 4)).map(|i| (i % 7) as f32 * 0.25).collect();
        let gate_inp_vals: Vec<f32> = (0..(n_expert * n_embd)).map(|i| ((i % 5) as f32) * 0.25).collect();
        let shexp_gate_vals: Vec<f32> = (0..n_embd).map(|i| ((i % 4) as f32 + 1.0) * 0.5).collect();

        push_bf16(&mut chunk, &mut tensors, "model.language_model.layers.0.input_layernorm.weight", vec![n_embd as u64], &attn_norm_vals);
        push_bf16(&mut chunk, &mut tensors, "model.language_model.layers.0.post_attention_layernorm.weight", vec![n_embd as u64], &attn_norm_vals);
        push_bf16(&mut chunk, &mut tensors, "model.language_model.layers.0.linear_attn.conv1d.weight", vec![conv_dim as u64, 1, 4], &conv_vals);
        push_f32(&mut chunk, &mut tensors, "model.language_model.layers.0.linear_attn.A_log", vec![num_v_heads as u64], &a_log_vals);
        push_bf16(&mut chunk, &mut tensors, "model.language_model.layers.0.linear_attn.dt_bias", vec![num_v_heads as u64], &[0.25, 0.5, 0.75, 1.0]);
        push_bf16(&mut chunk, &mut tensors, "model.language_model.layers.0.linear_attn.norm.weight", vec![head_v_dim as u64], &ssm_norm_vals);
        push_bf16(&mut chunk, &mut tensors, "model.language_model.layers.0.mlp.gate.weight", vec![n_expert as u64, n_embd as u64], &gate_inp_vals);
        push_bf16(&mut chunk, &mut tensors, "model.language_model.layers.0.mlp.experts.gate_up_proj", vec![n_expert as u64, (n_ff_exp * 2) as u64, n_embd as u64], &vec![0.25; n_expert * n_ff_exp * 2 * n_embd]);
        push_bf16(&mut chunk, &mut tensors, "model.language_model.layers.0.mlp.experts.down_proj", vec![n_expert as u64, n_embd as u64, n_ff_exp as u64], &vec![0.25; n_expert * n_embd * n_ff_exp]);
        push_bf16(&mut chunk, &mut tensors, "model.language_model.layers.0.mlp.shared_expert_gate.weight", vec![1, n_embd as u64], &shexp_gate_vals);
        push_bf16(&mut chunk, &mut tensors, "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight", vec![n_ff_shexp as u64, n_embd as u64], &vec![0.25; n_ff_shexp * n_embd]);
        push_bf16(&mut chunk, &mut tensors, "model.language_model.layers.0.mlp.shared_expert.up_proj.weight", vec![n_ff_shexp as u64, n_embd as u64], &vec![0.25; n_ff_shexp * n_embd]);
        push_bf16(&mut chunk, &mut tensors, "model.language_model.layers.0.mlp.shared_expert.down_proj.weight", vec![n_embd as u64, n_ff_shexp as u64], &vec![0.25; n_embd * n_ff_shexp]);

        // Layer 1 (full_attention + FP8-encoded router & shared gate — MUST STILL BE FORCED TO F32!)
        push_bf16(&mut chunk, &mut tensors, "model.language_model.layers.1.self_attn.q_proj.weight", vec![64, n_embd as u64], &vec![0.25; 64 * n_embd]);
        push_fp8_rowwise(&mut chunk, &mut tensors, "model.language_model.layers.1.mlp.gate.weight", vec![n_expert as u64, n_embd as u64], &gate_inp_vals);
        push_fp8_rowwise(&mut chunk, &mut tensors, "model.language_model.layers.1.mlp.shared_expert_gate.weight", vec![1, n_embd as u64], &shexp_gate_vals);
        {
            // 3D stacked experts stored as `fp8.tensorwise` transcode to `Q8_0`.
            let exp_shape = vec![n_expert as u64, (n_ff_exp * 2) as u64, n_embd as u64];
            let exp_numel = n_expert * n_ff_exp * 2 * n_embd;
            let weight_loc = append_aligned(&mut chunk, &vec![0x38u8; exp_numel]);
            let scale_loc = append_aligned(&mut chunk, &0.25f32.to_le_bytes());
            tensors.push(Tensor {
                key: "model.language_model.layers.1.mlp.experts.gate_up_proj".into(),
                dtype: Dtype::BF16,
                shape: exp_shape.clone(),
                body: Body::Encoded {
                    encoding: Encoding::fp8_tensorwise(),
                    parts: vec![
                        Part {
                            role: "weight".into(),
                            dtype: Dtype::F8_E4M3,
                            shape: exp_shape,
                            chunk: weight_loc.chunk,
                            offset: weight_loc.offset,
                            length: weight_loc.length,
                        },
                        Part {
                            role: "scale".into(),
                            dtype: Dtype::F32,
                            shape: vec![],
                            chunk: scale_loc.chunk,
                            offset: scale_loc.offset,
                            length: scale_loc.length,
                        },
                    ],
                },
            });
        }

        // MTP draft-head tensors that must be skipped without `nextn_predict_layers`.
        push_bf16(&mut chunk, &mut tensors, "mtp.fc.weight", vec![n_embd as u64, (2 * n_embd) as u64], &vec![0.1; 2 * n_embd * n_embd]);
        push_bf16(&mut chunk, &mut tensors, "model.mtp.layers.0.mlp.gate.weight", vec![n_expert as u64, n_embd as u64], &gate_inp_vals);

        let chunk_ref = store.put_bytes(&chunk).unwrap();
        let tok_json = serde_json::to_vec(&json!({
            "model": { "vocab": {"a": 0, "b": 1}, "merges": ["a b"] }
        }))
        .unwrap();
        let mut assets = BTreeMap::new();
        assets.insert("processor/tokenizer.json".into(), store.put_bytes(&tok_json).unwrap());

        let mut cfg = Config::new();
        cfg.insert("architectures".into(), json!(["Qwen3_5MoeForConditionalGeneration"]));
        cfg.insert("model_type".into(), json!("qwen3_5_moe"));
        cfg.insert(
            "text_config".into(),
            json!({
                "hidden_size": n_embd,
                "max_position_embeddings": 65536,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "num_hidden_layers": 2,
                "rms_norm_eps": 1e-6,
                "vocab_size": 8,
                "linear_conv_kernel_dim": 4,
                "linear_key_head_dim": head_k_dim,
                "linear_num_key_heads": num_k_heads,
                "linear_num_value_heads": num_v_heads,
                "linear_value_head_dim": head_v_dim,
                "full_attention_interval": 2,
                "layer_types": ["linear_attention", "full_attention"],
                "num_experts": n_expert,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": n_ff_exp,
                "shared_expert_intermediate_size": n_ff_shexp
            }),
        );

        let header = Header::new(
            vec![chunk_ref],
            None,
            vec![Component {
                name: "model".into(),
                class: ClassRef::new("transformers", "4", "Qwen3_5MoeForConditionalGeneration"),
                config: cfg,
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

        let read_f32 = |name: &str| -> Vec<f32> {
            let info = plan.tensor(name).unwrap_or_else(|| panic!("missing {name}"));
            assert_eq!(info.ggml_type_name, "f32", "{name} must be F32");
            let mut buf = vec![0u8; info.nbytes as usize];
            plan.read_tensor_bytes(&ck, name, &mut buf)
                .unwrap_or_else(|e| panic!("read {name}: {e}"));
            buf.as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect()
        };

        // 1. Fused expert tensors map with expected 3D ggml ne=[cols, rows, n_expert].
        let gate_up = plan.tensor("blk.0.ffn_gate_up_exps.weight").expect("blk.0 gate_up");
        assert_eq!(gate_up.ne, vec![n_embd as u64, (n_ff_exp * 2) as u64, n_expert as u64]);
        let down_exps = plan.tensor("blk.0.ffn_down_exps.weight").expect("blk.0 down_exps");
        assert_eq!(down_exps.ne, vec![n_ff_exp as u64, n_embd as u64, n_expert as u64]);
        // FP8-encoded fused experts transcode to Q8_0.
        let gate_up_fp8 = plan.tensor("blk.1.ffn_gate_up_exps.weight").expect("blk.1 gate_up");
        assert_eq!(gate_up_fp8.ggml_type_name, "q8_0");
        assert_eq!(gate_up_fp8.ne, vec![n_embd as u64, (n_ff_exp * 2) as u64, n_expert as u64]);

        // 2. Both plain BF16 and FP8-encoded router & shared-expert gate weights are forced to F32,
        //    and `ffn_gate_inp_shexp.weight` is squeezed from [1, n_embd] -> 1D [n_embd]!
        for blk in [0, 1] {
            let r_name = format!("blk.{blk}.ffn_gate_inp.weight");
            let r_info = plan.tensor(&r_name).unwrap();
            assert_eq!(r_info.ggml_type_name, "f32");
            assert_eq!(r_info.ne, vec![n_embd as u64, n_expert as u64]);
            let r_vals = read_f32(&r_name);
            assert_eq!(r_vals.len(), n_expert * n_embd);

            let s_name = format!("blk.{blk}.ffn_gate_inp_shexp.weight");
            let s_info = plan.tensor(&s_name).unwrap();
            assert_eq!(s_info.ggml_type_name, "f32");
            assert_eq!(s_info.ne, vec![n_embd as u64]);
            let s_vals = read_f32(&s_name);
            assert_eq!(s_vals.len(), n_embd);
            if blk == 0 {
                assert_eq!(s_vals, shexp_gate_vals);
            }
        }

        // 3. SSM conv1d squeezed to 2D F32, ssm_a has V-head reorder (`[0, 2, 1, 3]`) + `-exp`,
        //    zero-centered RMSNorm has `+1.0`, and `ssm_norm` does NOT have `+1.0`.
        let conv_info = plan.tensor("blk.0.ssm_conv1d.weight").expect("conv1d");
        assert_eq!(conv_info.ne, vec![4, conv_dim as u64]);
        assert_eq!(conv_info.ggml_type_name, "f32");
        assert!(conv_info.qwen35_v_reorder.is_some());

        let got_a = read_f32("blk.0.ssm_a");
        // V-head reorder for (num_k=2, num_v_per_k=2) transposes indices [0, 1, 2, 3] -> [0, 2, 1, 3].
        let expected_a = [
            -a_log_vals[0].exp(),
            -a_log_vals[2].exp(),
            -a_log_vals[1].exp(),
            -a_log_vals[3].exp(),
        ];
        for (got, exp) in got_a.iter().zip(expected_a.iter()) {
            assert!((got - exp).abs() < 1e-5, "ssm_a mismatch: got {got}, expected {exp}");
        }

        assert_eq!(
            read_f32("blk.0.attn_norm.weight"),
            attn_norm_vals.iter().map(|v| v + 1.0).collect::<Vec<_>>()
        );
        assert_eq!(
            read_f32("output_norm.weight"),
            out_norm_vals.iter().map(|v| v + 1.0).collect::<Vec<_>>()
        );
        assert_eq!(read_f32("blk.0.ssm_norm.weight"), ssm_norm_vals);

        // 4. MTP draft-head tensors skipped cleanly.
        assert!(plan.tensor("mtp.fc.weight").is_none());
        assert!(plan.tensor("model.mtp.layers.0.mlp.gate.weight").is_none());
    }

    #[test]
    fn stream_direct_tensor_chunks_spans_multiple_chunks_and_coalesces_sources() {
        // Build a 100-byte BF16 tensor `[50]` stored in ONE Location starting at non-zero 4 KiB
        // aligned offset 4096 in chunk 0 and spanning 4 chunks (chunks 0..=3):
        //   chunk 0: 4096 padding + 19 payload bytes (4115 bytes)
        //   chunk 1: 31 payload bytes
        //   chunk 2: 29 payload bytes
        //   chunk 3: 21 payload bytes + 11 trailing bytes (32 bytes)
        // Total payload = 19 + 31 + 29 + 21 = 100 bytes.
        let payload: Vec<u8> = (0u8..100).map(|i| i.wrapping_mul(37).wrapping_add(11)).collect();
        let mut c0 = vec![0xEEu8; 4096];
        c0.extend_from_slice(&payload[0..19]);
        let c1 = payload[19..50].to_vec();
        let c2 = payload[50..79].to_vec();
        let mut c3 = payload[79..100].to_vec();
        c3.extend_from_slice(&[0xDDu8; 11]);

        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();
        let r0 = store.put_bytes(&c0).unwrap();
        let r1 = store.put_bytes(&c1).unwrap();
        let r2 = store.put_bytes(&c2).unwrap();
        let r3 = store.put_bytes(&c3).unwrap();

        let header = Header::new(
            vec![r0, r1, r2, r3],
            None,
            vec![Component {
                name: "model".into(),
                class: ClassRef::new("cozy", "0", "ggml"),
                config: Config::new(),
                tensors: vec![Tensor {
                    key: "output.weight".into(),
                    dtype: Dtype::BF16,
                    shape: vec![50],
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: 4096,
                        length: payload.len() as u64,
                    }),
                }],
                assets: BTreeMap::new(),
                config_file: None,
            }],
            BTreeMap::new(),
        )
        .unwrap();
        let ck = store
            .checkpoint(&store.put_bytes(&header.to_cbor().unwrap()).unwrap())
            .unwrap();
        let mut plan = GgufMetadataPlan::from_checkpoint(&ck, Some("model")).expect("plan");

        let mut full = vec![0u8; payload.len()];
        plan.read_tensor_bytes(&ck, "output.weight", &mut full)
            .expect("read_tensor_bytes across 4 chunks");
        assert_eq!(full, payload);

        // Stream with tiny (< chunk), odd, exact-chunk, and larger-than-chunk buffers.
        for buf_cap in [7usize, 19, 32, 64, 128] {
            let mut streamed = vec![0u8; payload.len()];
            let mut buf = vec![0u8; buf_cap];
            let mut calls = 0usize;
            let mut expected_off = 0u64;
            plan.stream_direct_tensor_chunks(
                &ck,
                "output.weight",
                payload.len() as u64,
                &mut buf,
                |off, slice| {
                    assert_eq!(off, expected_off);
                    assert!(slice.len() <= buf_cap);
                    streamed[off as usize..off as usize + slice.len()].copy_from_slice(slice);
                    expected_off += slice.len() as u64;
                    calls += 1;
                    Ok(())
                },
            )
            .unwrap_or_else(|e| panic!("stream_direct_tensor_chunks cap={buf_cap} failed: {e}"));
            assert_eq!(streamed, full, "cap={buf_cap} must match read_tensor_bytes");
            assert_eq!(
                calls,
                payload.len().div_ceil(buf_cap),
                "cap={buf_cap} must coalesce spans into full chunk_buf batches"
            );
        }

        // Now also verify coalescing across multiple `sources` (e.g. 5 stacked slices of 20 bytes
        // each, where slices cross chunk boundaries) into a 50-byte `chunk_buf` -> 2 callbacks!
        let multi_sources: Vec<Location> = (0..5)
            .map(|i| {
                // Walk payload offset i*20 across chunks [19, 31, 29, 21] starting at (0, 4096).
                let rel = (i * 20) as u64;
                let (chunk, offset) = if rel < 19 {
                    (0, 4096 + rel)
                } else if rel < 50 {
                    (1, rel - 19)
                } else if rel < 79 {
                    (2, rel - 50)
                } else {
                    (3, rel - 79)
                };
                Location {
                    chunk,
                    offset,
                    length: 20,
                }
            })
            .collect();
        plan.tensors[0].sources = multi_sources;
        let mut coalesced = vec![0u8; payload.len()];
        let mut buf = vec![0u8; 50];
        let mut calls = 0usize;
        plan.stream_direct_tensor_chunks(
            &ck,
            "output.weight",
            payload.len() as u64,
            &mut buf,
            |off, slice| {
                coalesced[off as usize..off as usize + slice.len()].copy_from_slice(slice);
                calls += 1;
                Ok(())
            },
        )
        .expect("coalesced multi-source stream");
        assert_eq!(coalesced, payload);
        assert_eq!(calls, 2, "5 x 20B sources into 50B buffer must coalesce into 2 calls");
    }

    #[test]
    fn qwen35moe_split_experts_coalesce_bf16_int8_convrot_w4a8_convrot_and_logical_fallback() {
        use serde_json::json;
        use tensorfs_tools::format::decode::PartBytes;
        use tensorfs_tools::format::encode::{
            quantize_measured, Input, CONVROT_STRATEGY, FP8_ROWWISE_STRATEGY, W4A8_STRATEGY,
        };
        use tensorfs::format::Encoding;

        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();
        let mut chunk = Vec::new();
        let mut tensors = Vec::new();

        let append_aligned = |chunk: &mut Vec<u8>, bytes: &[u8]| -> Location {
            let aligned = chunk.len().next_multiple_of(4096);
            chunk.resize(aligned, 0);
            let offset = chunk.len() as u64;
            chunk.extend_from_slice(bytes);
            Location {
                chunk: 0,
                offset,
                length: bytes.len() as u64,
            }
        };
        let to_bf16_bytes = |vals: &[f32]| -> Vec<u8> {
            let mut raw = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                raw.extend_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes());
            }
            raw
        };
        let push_bf16 = |chunk: &mut Vec<u8>,
                         tensors: &mut Vec<Tensor>,
                         key: &str,
                         shape: Vec<u64>,
                         vals: &[f32]| {
            let raw = to_bf16_bytes(vals);
            let loc = append_aligned(chunk, &raw);
            tensors.push(Tensor {
                key: key.to_owned(),
                dtype: Dtype::BF16,
                shape,
                body: Body::Data(loc),
            });
        };
        let push_encoded = |chunk: &mut Vec<u8>,
                            tensors: &mut Vec<Tensor>,
                            key: &str,
                            shape: Vec<u64>,
                            vals: &[f32],
                            encoding: Encoding,
                            strategy: &str| {
            let mut raw = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                raw.extend_from_slice(&v.to_le_bytes());
            }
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
                strategy,
            )
            .unwrap_or_else(|e| panic!("encode {key} ({strategy}): {e}"));
            let mut parts = Vec::with_capacity(encoded.parts.len());
            for p in encoded.parts {
                let loc = append_aligned(chunk, &p.bytes);
                parts.push(Part {
                    role: p.role,
                    dtype: p.dtype,
                    shape: p.shape,
                    chunk: loc.chunk,
                    offset: loc.offset,
                    length: loc.length,
                });
            }
            tensors.push(Tensor {
                key: key.to_owned(),
                dtype: Dtype::BF16,
                shape,
                body: Body::Encoded { encoding, parts },
            });
        };

        // Use H = 256, I = 256 so `int8.convrot(256)` and `w4a8.convrot(256)` both apply cleanly.
        let n_embd = 256usize;
        let n_ff_exp = 256usize;
        let n_expert = 4usize;

        push_bf16(
            &mut chunk,
            &mut tensors,
            "model.language_model.embed_tokens.weight",
            vec![4, n_embd as u64],
            &vec![0.25; 4 * n_embd],
        );
        push_bf16(
            &mut chunk,
            &mut tensors,
            "model.language_model.norm.weight",
            vec![n_embd as u64],
            &vec![0.5; n_embd],
        );

        let make_vals = |seed: usize, len: usize| -> Vec<f32> {
            (0..len)
                .map(|i| ((((i * 17 + seed * 31) % 29) as f32) - 14.0) * 0.0625)
                .collect()
        };

        // Layer 0: plain BF16 split experts (inserted out-of-order: [2, 0, 3, 1]).
        // Use small rows (4 rows for gate_and_up, 2 rows for down) while keeping cols = 256
        // so test stays fast while exercising real 256-wide blocks.
        let gu_rows = 4usize;
        let dn_rows = 2usize;
        let mut ref_bf16_gu = Vec::new();
        let mut ref_bf16_dn = Vec::new();
        let bf16_gu_per_exp: Vec<Vec<f32>> = (0..n_expert)
            .map(|e| {
                let v = make_vals(10 + e, gu_rows * n_embd);
                ref_bf16_gu.extend_from_slice(&to_bf16_bytes(&v));
                v
            })
            .collect();
        let bf16_dn_per_exp: Vec<Vec<f32>> = (0..n_expert)
            .map(|e| {
                let v = make_vals(20 + e, dn_rows * n_ff_exp);
                ref_bf16_dn.extend_from_slice(&to_bf16_bytes(&v));
                v
            })
            .collect();
        for &e in &[2usize, 0, 3, 1] {
            push_bf16(
                &mut chunk,
                &mut tensors,
                &format!("model.language_model.layers.0.mlp.experts.{e}.gate_and_up_proj.weight"),
                vec![gu_rows as u64, n_embd as u64],
                &bf16_gu_per_exp[e],
            );
            push_bf16(
                &mut chunk,
                &mut tensors,
                &format!("model.language_model.layers.0.mlp.experts.{e}.down_proj.weight"),
                vec![dn_rows as u64, n_ff_exp as u64],
                &bf16_dn_per_exp[e],
            );
        }

        // Layer 1: `int8.convrot(256)` split experts (out-of-order: [3, 1, 0, 2]).
        for &e in &[3usize, 1, 0, 2] {
            push_encoded(
                &mut chunk,
                &mut tensors,
                &format!("model.language_model.layers.1.mlp.experts.{e}.gate_and_up_proj.weight"),
                vec![gu_rows as u64, n_embd as u64],
                &make_vals(30 + e, gu_rows * n_embd),
                Encoding::int8_convrot(256),
                CONVROT_STRATEGY,
            );
            push_encoded(
                &mut chunk,
                &mut tensors,
                &format!("model.language_model.layers.1.mlp.experts.{e}.down_proj.weight"),
                vec![dn_rows as u64, n_ff_exp as u64],
                &make_vals(40 + e, dn_rows * n_ff_exp),
                Encoding::int8_convrot(256),
                CONVROT_STRATEGY,
            );
        }

        // Layer 2: `w4a8.convrot(256)` split experts (exercises generic `ck.read` + `pack_logical_to_q8_0` fallback)
        // AND `fp8.rowwise` with non-32-aligned cols=20 on `gate_proj` (exercises `DecodeStackedEncodedLogical`).
        for e in 0..n_expert {
            push_encoded(
                &mut chunk,
                &mut tensors,
                &format!("model.language_model.layers.2.mlp.experts.{e}.gate_and_up_proj.weight"),
                vec![gu_rows as u64, n_embd as u64],
                &make_vals(50 + e, gu_rows * n_embd),
                Encoding::w4a8_convrot(256),
                W4A8_STRATEGY,
            );
            push_encoded(
                &mut chunk,
                &mut tensors,
                &format!("model.language_model.layers.2.mlp.experts.{e}.down_proj.weight"),
                vec![dn_rows as u64, n_ff_exp as u64],
                &make_vals(60 + e, dn_rows * n_ff_exp),
                Encoding::w4a8_convrot(256),
                W4A8_STRATEGY,
            );
            push_encoded(
                &mut chunk,
                &mut tensors,
                &format!("model.language_model.layers.2.mlp.experts.{e}.gate_proj.weight"),
                vec![2, 20],
                &make_vals(70 + e, 2 * 20),
                Encoding::fp8_rowwise(),
                FP8_ROWWISE_STRATEGY,
            );
        }

        // Layer 3 split expert (out of `block_cap = 3` — must be skipped even though incomplete!).
        push_bf16(
            &mut chunk,
            &mut tensors,
            "model.language_model.layers.3.mlp.experts.0.gate_and_up_proj.weight",
            vec![gu_rows as u64, n_embd as u64],
            &make_vals(99, gu_rows * n_embd),
        );

        let chunk_ref = store.put_bytes(&chunk).unwrap();
        let tok_json = serde_json::to_vec(&json!({
            "model": { "vocab": {"a": 0, "b": 1}, "merges": ["a b"] }
        }))
        .unwrap();
        let mut assets = BTreeMap::new();
        assets.insert(
            "processor/tokenizer.json".into(),
            store.put_bytes(&tok_json).unwrap(),
        );

        let mut cfg = Config::new();
        cfg.insert(
            "architectures".into(),
            json!(["Qwen3_5MoeForConditionalGeneration"]),
        );
        cfg.insert("model_type".into(), json!("qwen3_5_moe"));
        cfg.insert(
            "text_config".into(),
            json!({
                "hidden_size": n_embd,
                "max_position_embeddings": 65536,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 64,
                "num_hidden_layers": 3,
                "rms_norm_eps": 1e-6,
                "vocab_size": 4,
                "linear_conv_kernel_dim": 4,
                "linear_key_head_dim": 16,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 4,
                "linear_value_head_dim": 16,
                "full_attention_interval": 3,
                "layer_types": ["linear_attention", "linear_attention", "full_attention"],
                "num_experts": n_expert,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": n_ff_exp,
                "shared_expert_intermediate_size": n_ff_exp
            }),
        );

        let header = Header::new(
            vec![chunk_ref],
            None,
            vec![Component {
                name: "model".into(),
                class: ClassRef::new("transformers", "4", "Qwen3_5MoeForConditionalGeneration"),
                config: cfg,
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
        let plan = GgufMetadataPlan::from_checkpoint(&ck, Some("model")).expect("plan");

        // Zero raw `experts.{e}.*` keys left in `plan.tensors`!
        let raw_leftovers: Vec<&str> = plan
            .tensors
            .iter()
            .filter(|t| t.llama_name.contains(".experts."))
            .map(|t| t.llama_name.as_str())
            .collect();
        assert!(
            raw_leftovers.is_empty(),
            "raw split expert keys leaked into plan: {raw_leftovers:?}"
        );
        assert!(plan.has_transcoded_tensors());
        assert!(plan.tensor("blk.3.ffn_gate_up_exps.weight").is_none());

        // 1. Layer 0: BF16 Direct stacked experts.
        let l0_gu = plan
            .tensor("blk.0.ffn_gate_up_exps.weight")
            .expect("blk.0 gate_up");
        assert_eq!(l0_gu.ggml_type_name, "bf16");
        assert_eq!(l0_gu.read_mode, TensorReadMode::Direct);
        assert_eq!(l0_gu.sources.len(), n_expert);
        assert_eq!(l0_gu.ne, vec![n_embd as u64, gu_rows as u64, n_expert as u64]);
        let mut got_l0_gu = vec![0u8; l0_gu.nbytes as usize];
        plan.read_tensor_bytes(&ck, "blk.0.ffn_gate_up_exps.weight", &mut got_l0_gu)
            .expect("read l0 gate_up");
        assert_eq!(got_l0_gu, ref_bf16_gu);

        // Verify direct streaming coalesces 4 BF16 experts into 2 callbacks when chunk_buf = 2 experts.
        assert!(plan.can_stream_direct_tensor("blk.0.ffn_gate_up_exps.weight", None));
        let mut streamed_l0_gu = vec![0u8; l0_gu.nbytes as usize];
        let mut stream_buf = vec![0u8; (l0_gu.nbytes as usize) / 2];
        let mut stream_calls = 0usize;
        plan.stream_direct_tensor_chunks(
            &ck,
            "blk.0.ffn_gate_up_exps.weight",
            l0_gu.nbytes,
            &mut stream_buf,
            |off, bytes| {
                streamed_l0_gu[off as usize..off as usize + bytes.len()].copy_from_slice(bytes);
                stream_calls += 1;
                Ok(())
            },
        )
        .expect("stream l0 gate_up");
        assert_eq!(stream_calls, 2);
        assert_eq!(streamed_l0_gu, ref_bf16_gu);

        let l0_dn = plan
            .tensor("blk.0.ffn_down_exps.weight")
            .expect("blk.0 down");
        assert_eq!(l0_dn.ggml_type_name, "bf16");
        assert_eq!(l0_dn.sources.len(), n_expert);
        assert_eq!(l0_dn.ne, vec![n_ff_exp as u64, dn_rows as u64, n_expert as u64]);
        let mut got_l0_dn = vec![0u8; l0_dn.nbytes as usize];
        plan.read_tensor_bytes(&ck, "blk.0.ffn_down_exps.weight", &mut got_l0_dn)
            .expect("read l0 down");
        assert_eq!(got_l0_dn, ref_bf16_dn);

        // Helper: compute exact reference Q8_0 stacked bytes via per-expert `ck.read` + `pack_logical_to_q8_0`.
        let reference_stacked_q8_0 = |layer: usize, proj: &str| -> Vec<u8> {
            let mut out = Vec::new();
            for e in 0..n_expert {
                let key = format!("model.language_model.layers.{layer}.mlp.experts.{e}.{proj}");
                let decoded = ck.read("model", &key).expect("ck.read ref");
                let num_blocks = decoded.len() / (32 * 2);
                let mut q8 = vec![0u8; num_blocks * 34];
                pack_logical_to_q8_0(&Dtype::BF16, &decoded, &mut q8, &key).expect("pack ref");
                out.extend_from_slice(&q8);
            }
            out
        };

        // 2. Layer 1 (`int8.convrot` fast path) & Layer 2 (`w4a8.convrot` fallback path).
        for (layer, label) in [(1usize, "int8.convrot"), (2usize, "w4a8.convrot")] {
            for (gguf_suffix, hf_proj, rows, cols) in [
                ("ffn_gate_up_exps.weight", "gate_and_up_proj.weight", gu_rows, n_embd),
                ("ffn_down_exps.weight", "down_proj.weight", dn_rows, n_ff_exp),
            ] {
                let name = format!("blk.{layer}.{gguf_suffix}");
                let info = plan.tensor(&name).unwrap_or_else(|| panic!("missing {name}"));
                assert_eq!(info.ggml_type_name, "q8_0", "{label} {name}");
                assert_eq!(info.ne, vec![cols as u64, rows as u64, n_expert as u64]);
                assert!(
                    matches!(
                        &info.read_mode,
                        TensorReadMode::TranscodeStackedEncodedToQ8_0 { cozy_keys, .. }
                            if cozy_keys.len() == n_expert
                    ),
                    "{label} {name} must use TranscodeStackedEncodedToQ8_0"
                );
                let mut got = vec![0u8; info.nbytes as usize];
                plan.read_tensor_bytes(&ck, &name, &mut got)
                    .unwrap_or_else(|e| panic!("read {label} {name}: {e}"));
                let expected = reference_stacked_q8_0(layer, hf_proj);
                assert_eq!(
                    got, expected,
                    "{label} {name} stacked Q8_0 bytes must be bit-identical to reference"
                );
            }
        }

        // 3. Layer 2 `gate_proj` with cols=20 (% 32 != 0): `DecodeStackedEncodedLogical`.
        let l2_gate = plan
            .tensor("blk.2.ffn_gate_exps.weight")
            .expect("blk.2 gate_exps");
        assert_eq!(l2_gate.ggml_type_name, "bf16");
        assert_eq!(l2_gate.ne, vec![20, 2, n_expert as u64]);
        assert!(matches!(
            &l2_gate.read_mode,
            TensorReadMode::DecodeStackedEncodedLogical { cozy_keys, .. }
                if cozy_keys.len() == n_expert
        ));
        let mut got_l2_gate = vec![0u8; l2_gate.nbytes as usize];
        plan.read_tensor_bytes(&ck, "blk.2.ffn_gate_exps.weight", &mut got_l2_gate)
            .expect("read stacked logical");
        let mut ref_l2_gate = Vec::new();
        for e in 0..n_expert {
            let key = format!("model.language_model.layers.2.mlp.experts.{e}.gate_proj.weight");
            ref_l2_gate.extend_from_slice(&ck.read("model", &key).unwrap());
        }
        assert_eq!(got_l2_gate, ref_l2_gate);

        // 4. Cache key determinism for stacked modes.
        let layout = plan.encode_gguf_header_and_layout().expect("layout");
        let k1 = crate::gguf_cache::gguf_cache_key("fp", &plan, &layout);
        let k2 = crate::gguf_cache::gguf_cache_key("fp", &plan, &layout);
        assert_eq!(k1, k2);
    }

    #[test]
    fn qwen35moe_split_experts_rejects_gaps_duplicates_count_and_shape_mismatches() {
        use serde_json::json;

        let build_plan_for = |arch: &str,
                              expert_count: u32,
                              extra_tensors: Vec<(&str, Dtype, Vec<u64>, bool)>|
         -> Result<GgufMetadataPlan> {
            let dir = tempfile::tempdir().unwrap();
            let store = Store::shared(dir.path()).unwrap();
            let mut chunk = Vec::new();
            let mut tensors = Vec::new();

            let append = |chunk: &mut Vec<u8>, bytes: &[u8]| -> Location {
                let aligned = chunk.len().next_multiple_of(4096);
                chunk.resize(aligned, 0);
                let offset = chunk.len() as u64;
                chunk.extend_from_slice(bytes);
                Location {
                    chunk: 0,
                    offset,
                    length: bytes.len() as u64,
                }
            };

            for (key, dtype, shape, encoded_fp8) in extra_tensors {
                let numel: usize = shape.iter().product::<u64>() as usize;
                if encoded_fp8 {
                    let w_loc = append(&mut chunk, &vec![0x38u8; numel]);
                    let s_loc = append(&mut chunk, &0.5f32.to_le_bytes());
                    tensors.push(Tensor {
                        key: key.to_owned(),
                        dtype,
                        shape: shape.clone(),
                        body: Body::Encoded {
                            encoding: tensorfs::format::Encoding::fp8_tensorwise(),
                            parts: vec![
                                Part {
                                    role: "weight".into(),
                                    dtype: Dtype::F8_E4M3,
                                    shape,
                                    chunk: w_loc.chunk,
                                    offset: w_loc.offset,
                                    length: w_loc.length,
                                },
                                Part {
                                    role: "scale".into(),
                                    dtype: Dtype::F32,
                                    shape: vec![],
                                    chunk: s_loc.chunk,
                                    offset: s_loc.offset,
                                    length: s_loc.length,
                                },
                            ],
                        },
                    });
                } else {
                    let elem_bytes = match dtype {
                        Dtype::BF16 | Dtype::F16 => 2,
                        Dtype::F32 => 4,
                        _ => unreachable!(),
                    };
                    let loc = append(&mut chunk, &vec![0u8; numel * elem_bytes]);
                    tensors.push(Tensor {
                        key: key.to_owned(),
                        dtype,
                        shape,
                        body: Body::Data(loc),
                    });
                }
            }

            let chunk_ref = store.put_bytes(&chunk).unwrap();
            let mut cfg = Config::new();
            cfg.insert(
                "gguf".into(),
                json!({
                    "general.architecture": { "type": "string", "value": arch },
                    format!("{arch}.expert_count"): { "type": "u32", "value": expert_count }
                }),
            );
            let header = Header::new(
                vec![chunk_ref],
                None,
                vec![Component {
                    name: "model".into(),
                    class: ClassRef::new("cozy", "0", "ggml"),
                    config: cfg,
                    tensors,
                    assets: BTreeMap::new(),
                    config_file: None,
                }],
                BTreeMap::new(),
            )
            .unwrap();
            let ck = store
                .checkpoint(&store.put_bytes(&header.to_cbor().unwrap()).unwrap())
                .unwrap();
            GgufMetadataPlan::from_checkpoint(&ck, Some("model"))
        };

        // 1. Gap (missing expert 1: has 0 and 2).
        let err = build_plan_for(
            "qwen35moe",
            3,
            vec![
                ("model.language_model.layers.0.mlp.experts.0.down_proj.weight", Dtype::BF16, vec![4, 32], false),
                ("model.language_model.layers.0.mlp.experts.2.down_proj.weight", Dtype::BF16, vec![4, 32], false),
            ],
        )
        .expect_err("gap must fail");
        assert!(err.to_string().contains("non-contiguous"), "err: {err}");

        // 2. Duplicate expert index (two aliases mapping to eid 0).
        let err = build_plan_for(
            "qwen35moe",
            2,
            vec![
                ("model.language_model.layers.0.mlp.experts.0.down_proj.weight", Dtype::BF16, vec![4, 32], false),
                ("layers.0.mlp.experts.0.down_proj.weight", Dtype::BF16, vec![4, 32], false),
            ],
        )
        .expect_err("duplicate must fail");
        assert!(err.to_string().contains("duplicate expert index"), "err: {err}");

        // 3. Count mismatch (0, 1 present, metadata expects 4).
        let err = build_plan_for(
            "qwen35moe",
            4,
            vec![
                ("model.language_model.layers.0.mlp.experts.0.down_proj.weight", Dtype::BF16, vec![4, 32], false),
                ("model.language_model.layers.0.mlp.experts.1.down_proj.weight", Dtype::BF16, vec![4, 32], false),
            ],
        )
        .expect_err("count mismatch must fail");
        assert!(err.to_string().contains("count mismatch"), "err: {err}");

        // 4. Shape mismatch across experts.
        let err = build_plan_for(
            "qwen35moe",
            2,
            vec![
                ("model.language_model.layers.0.mlp.experts.0.down_proj.weight", Dtype::BF16, vec![4, 32], false),
                ("model.language_model.layers.0.mlp.experts.1.down_proj.weight", Dtype::BF16, vec![8, 32], false),
            ],
        )
        .expect_err("shape mismatch must fail");
        assert!(err.to_string().contains("shape mismatch"), "err: {err}");

        // 5. Encoding / ggml_type mismatch across experts.
        let err = build_plan_for(
            "qwen35moe",
            2,
            vec![
                ("model.language_model.layers.0.mlp.experts.0.down_proj.weight", Dtype::BF16, vec![4, 32], false),
                ("model.language_model.layers.0.mlp.experts.1.down_proj.weight", Dtype::BF16, vec![4, 32], true),
            ],
        )
        .expect_err("encoding mismatch must fail");
        assert!(err.to_string().contains("mismatch"), "err: {err}");

        // 6. `qwen3moe` split experts (`gate_proj`, `up_proj`, `down_proj`) coalesce cleanly.
        let plan = build_plan_for(
            "qwen3moe",
            2,
            vec![
                ("model.layers.0.mlp.experts.0.gate_proj.weight", Dtype::BF16, vec![4, 32], false),
                ("model.layers.0.mlp.experts.1.gate_proj.weight", Dtype::BF16, vec![4, 32], false),
                ("model.layers.0.mlp.experts.0.up_proj.weight", Dtype::BF16, vec![4, 32], false),
                ("model.layers.0.mlp.experts.1.up_proj.weight", Dtype::BF16, vec![4, 32], false),
                ("model.layers.0.mlp.experts.0.down_proj.weight", Dtype::BF16, vec![32, 4], false),
                ("model.layers.0.mlp.experts.1.down_proj.weight", Dtype::BF16, vec![32, 4], false),
            ],
        )
        .expect("qwen3moe split experts must coalesce");
        assert_eq!(plan.tensor("blk.0.ffn_gate_exps.weight").unwrap().ne, vec![32, 4, 2]);
        assert_eq!(plan.tensor("blk.0.ffn_up_exps.weight").unwrap().ne, vec![32, 4, 2]);
        assert_eq!(plan.tensor("blk.0.ffn_down_exps.weight").unwrap().ne, vec![4, 32, 2]);
    }

    fn encode_ggml_parts(
        ggml_name: &str,
        shape: &[u64],
        logical_dtype: &Dtype,
        values: &[f32],
    ) -> (Encoding, Vec<tensorfs_tools::format::encode::OwnedPart>) {
        use tensorfs_tools::format::decode::PartBytes;
        use tensorfs_tools::format::encode::{GGML_REF_STRATEGY, Input, quantize_measured};

        let ty = GgmlType::by_name(ggml_name).expect("known ggml type");
        let encoding = ty.encoding();
        let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let arrays = BTreeMap::from([(
            "values",
            PartBytes {
                dtype: &Dtype::F32,
                shape,
                bytes: &raw,
            },
        )]);
        let input = Input {
            dtype: logical_dtype,
            shape,
            encoding: &encoding,
            arrays: &arrays,
        };
        let parts = quantize_measured(&input, GGML_REF_STRATEGY)
            .expect("ggml encode")
            .parts;
        (encoding, parts)
    }

    #[test]
    fn promote_to_f32_falls_back_to_decode_for_ggml_encoded_tensors() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = Store::shared(dir.path()).expect("store");
        let mut chunk = Vec::new();
        let mut tensors = Vec::new();

        let hidden = 64usize;
        let experts = 8usize;

        // Plain BF16 embedding.
        let emb_bytes: Vec<u8> = vec![0.25f32; 8 * hidden]
            .into_iter()
            .flat_map(|v| decode::bf16(v).to_le_bytes())
            .collect();
        let emb_part = append_aligned_part(
            &mut chunk,
            "data",
            Dtype::BF16,
            vec![8, hidden as u64],
            &emb_bytes,
        );
        tensors.push(Tensor {
            key: "model.language_model.embed_tokens.weight".into(),
            dtype: Dtype::BF16,
            shape: vec![8, hidden as u64],
            body: Body::Data(emb_part.at()),
        });

        // 1. BF16 MoE router gate accidentally stored as `ggml.q8_0` (`Body::Encoded`):
        //    must NOT use `PromoteDirectToF32`; must decode via `PromoteEncodedToF32`.
        let gate_vals: Vec<f32> = (0..experts * hidden)
            .map(|i| (((i % 31) as f32) - 15.0) * 0.05)
            .collect();
        let (gate_enc, gate_parts) = encode_ggml_parts(
            "q8_0",
            &[experts as u64, hidden as u64],
            &Dtype::BF16,
            &gate_vals,
        );
        let gate_stored: Vec<Part> = gate_parts
            .into_iter()
            .map(|p| append_aligned_part(&mut chunk, &p.role, p.dtype, p.shape, &p.bytes))
            .collect();
        tensors.push(Tensor {
            key: "model.language_model.layers.0.mlp.gate.weight".into(),
            dtype: Dtype::BF16,
            shape: vec![experts as u64, hidden as u64],
            body: Body::Encoded {
                encoding: gate_enc,
                parts: gate_stored,
            },
        });

        // 2. F32 MoE shared-expert gate accidentally stored as `ggml.q8_0`:
        //    must decode to F32 via `DecodeEncodedLogical`.
        let shexp_vals: Vec<f32> = (0..hidden).map(|i| ((i as f32) - 32.0) * 0.03).collect();
        let (shexp_enc, shexp_parts) =
            encode_ggml_parts("q8_0", &[1, hidden as u64], &Dtype::F32, &shexp_vals);
        let shexp_stored: Vec<Part> = shexp_parts
            .into_iter()
            .map(|p| append_aligned_part(&mut chunk, &p.role, p.dtype, p.shape, &p.bytes))
            .collect();
        tensors.push(Tensor {
            key: "model.language_model.layers.0.mlp.shared_expert_gate.weight".into(),
            dtype: Dtype::F32,
            shape: vec![1, hidden as u64],
            body: Body::Encoded {
                encoding: shexp_enc,
                parts: shexp_stored,
            },
        });

        // 3. 1D BF16 norm accidentally stored as `ggml.q8_0`:
        //    must decode via `PromoteEncodedToF32` (never `PromoteDirectToF32`).
        let norm_vals: Vec<f32> = (0..hidden).map(|i| 0.5 + (i as f32) * 0.02).collect();
        let (norm_enc, norm_parts) =
            encode_ggml_parts("q8_0", &[1, hidden as u64], &Dtype::BF16, &norm_vals);
        let norm_block_bytes = &norm_parts[0].bytes;
        let norm_stored = vec![append_aligned_part(
            &mut chunk,
            "blocks",
            Dtype::U8,
            vec![(hidden / 32) as u64, 34],
            norm_block_bytes,
        )];
        tensors.push(Tensor {
            key: "model.language_model.layers.0.input_layernorm.weight".into(),
            dtype: Dtype::BF16,
            shape: vec![hidden as u64],
            body: Body::Encoded {
                encoding: norm_enc,
                parts: norm_stored,
            },
        });

        let chunk_ref = store.put_bytes(&chunk).expect("put chunk");
        let tok_json = serde_json::to_vec(&serde_json::json!({
            "model": { "vocab": {"a": 0, "b": 1}, "merges": ["a b"] }
        }))
        .unwrap();
        let mut assets = BTreeMap::new();
        assets.insert("tokenizer.json".into(), store.put_bytes(&tok_json).unwrap());

        let mut cfg = Config::new();
        cfg.insert(
            "architectures".into(),
            serde_json::json!(["Qwen3_5MoeForConditionalGeneration"]),
        );
        cfg.insert("model_type".into(), serde_json::json!("qwen3_5_moe"));
        cfg.insert(
            "text_config".into(),
            serde_json::json!({
                "model_type": "qwen3_5_moe_text",
                "vocab_size": 8,
                "hidden_size": hidden,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 16,
                "rms_norm_eps": 1e-6,
                "max_position_embeddings": 64,
                "linear_conv_kernel_dim": 4,
                "linear_key_head_dim": 16,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 4,
                "linear_value_head_dim": 16,
                "full_attention_interval": 4,
                "layer_types": ["linear_attention"],
                "num_experts": experts,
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
                config: cfg,
                tensors,
                assets,
                config_file: None,
            }],
            BTreeMap::new(),
        )
        .expect("header");
        let ck = store
            .checkpoint(&store.put_bytes(&header.to_cbor().unwrap()).unwrap())
            .expect("checkpoint");
        let plan = GgufMetadataPlan::from_checkpoint(&ck, Some("model")).expect("plan");

        let read_f32 = |name: &str| -> Vec<f32> {
            let info = plan.tensor(name).expect("tensor");
            assert_eq!(info.ggml_type_name, "f32");
            let mut buf = vec![0u8; info.nbytes as usize];
            plan.read_tensor_bytes(&ck, name, &mut buf)
                .expect("read promoted encoded tensor");
            buf.as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect()
        };

        assert!(matches!(
            plan.tensor("blk.0.ffn_gate_inp.weight").unwrap().read_mode,
            TensorReadMode::PromoteEncodedToF32 { .. }
        ));
        let got_gate = read_f32("blk.0.ffn_gate_inp.weight");
        let gate_err = got_gate
            .iter()
            .zip(&gate_vals)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(gate_err < 0.02, "gate max_err={gate_err}");

        assert!(matches!(
            plan.tensor("blk.0.ffn_gate_inp_shexp.weight")
                .unwrap()
                .read_mode,
            TensorReadMode::DecodeEncodedLogical { .. }
        ));
        let got_shexp = read_f32("blk.0.ffn_gate_inp_shexp.weight");
        let shexp_err = got_shexp
            .iter()
            .zip(&shexp_vals)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(shexp_err < 0.02, "shexp max_err={shexp_err}");

        assert!(matches!(
            plan.tensor("blk.0.attn_norm.weight").unwrap().read_mode,
            TensorReadMode::PromoteEncodedToF32 { .. }
        ));
        let got_norm = read_f32("blk.0.attn_norm.weight");
        let norm_err = got_norm
            .iter()
            .zip(&norm_vals)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        // `attn_norm.weight` in Qwen3.5 also applies `F32ElementTransform::AddOne` (+1.0).
        let norm_err_add_one = got_norm
            .iter()
            .zip(&norm_vals)
            .map(|(a, b)| (a - (b + 1.0)).abs())
            .fold(0.0f32, f32::max);
        assert!(
            norm_err_add_one < 0.02,
            "norm add-one max_err={norm_err_add_one} (raw={norm_err})"
        );
    }

    #[test]
    fn qwen35_v_reorder_supports_blocked_ggml_rows_and_cols_end_to_end() {
        let q8 = GgmlType::by_name("q8_0").expect("q8_0");
        let q4k = GgmlType::by_name("q4_k").expect("q4_k");

        let num_k_heads = 2usize;
        let num_v_per_k = 3usize;
        let num_v_heads = num_k_heads * num_v_per_k; // 6
        let head_k_dim = 16usize;
        let head_v_dim = 128usize; // real Qwen3.5 head_dim=128 (4 x 32-element q8_0 blocks)
        let qk_rows = 2 * num_k_heads * head_k_dim; // 64
        let value_dim = num_v_heads * head_v_dim; // 768
        let qkv_rows = qk_rows + value_dim; // 832
        let hidden = 256usize; // multiple of both 32 (q8_0) and 256 (q4_k)

        let reorder_rows = Qwen35VReorder::Rows {
            row_offset: qk_rows as u64,
            num_k_heads: num_k_heads as u64,
            num_v_per_k: num_v_per_k as u64,
            head_dim: head_v_dim as u64,
        };
        let reorder_cols = Qwen35VReorder::Cols {
            num_k_heads: num_k_heads as u64,
            num_v_per_k: num_v_per_k as u64,
            head_dim: head_v_dim as u64,
        };

        // 1. Direct unit check of `reorder_qwen35_v_heads_ggml` on `q8_0` and `q4_k` Rows:
        //    reordering packed blocks must be bit-for-bit identical to reordering F32 rows then quantizing.
        let qkv_vals: Vec<f32> = (0..qkv_rows * hidden)
            .map(|i| {
                let r = i / hidden;
                let c = i % hidden;
                if r < qk_rows {
                    -0.5 + (r as f32) * 0.005 + (c as f32) * 0.001
                } else {
                    let head = (r - qk_rows) / head_v_dim;
                    ((head as f32) - 2.5) * 0.15
                        + ((r % head_v_dim) as f32) * 0.002
                        + (c as f32) * 0.0005
                }
            })
            .collect();
        let qkv_f32_raw: Vec<u8> = qkv_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let qkv_reordered_f32_bytes = reorder_qwen35_v_heads(
            &qkv_f32_raw,
            &[hidden as u64, qkv_rows as u64],
            4,
            reorder_rows,
            "blk.0.attn_qkv.weight",
        )
        .expect("f32 row reorder");
        let qkv_reordered_f32: Vec<f32> = qkv_reordered_f32_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();

        for (ggml_name, ty) in [("q8_0", q8), ("q4_k", q4k)] {
            let (_, packed_parts) = encode_ggml_parts(
                ggml_name,
                &[qkv_rows as u64, hidden as u64],
                &Dtype::BF16,
                &qkv_vals,
            );
            let (_, expected_parts) = encode_ggml_parts(
                ggml_name,
                &[qkv_rows as u64, hidden as u64],
                &Dtype::BF16,
                &qkv_reordered_f32,
            );
            let got = reorder_qwen35_v_heads_ggml(
                &packed_parts[0].bytes,
                &[hidden as u64, qkv_rows as u64],
                ty,
                reorder_rows,
                "blk.0.attn_qkv.weight",
            )
            .expect("blocked row reorder");
            assert_eq!(
                got, expected_parts[0].bytes,
                "{ggml_name} blocked row reorder must match pre-reordered quantization bit-for-bit"
            );
        }

        // 2. Direct unit check of `reorder_qwen35_v_heads_ggml` on `q8_0` Cols (head_dim=128):
        //    bit-for-bit identical to reordering F32 cols then quantizing to `q8_0`.
        let out_rows = 16usize;
        let out_vals: Vec<f32> = (0..out_rows * value_dim)
            .map(|i| {
                let r = i / value_dim;
                let c = i % value_dim;
                let head = c / head_v_dim;
                ((head as f32) - 2.5) * 0.14
                    + ((c % head_v_dim) as f32) * 0.002
                    + (r as f32) * 0.003
            })
            .collect();
        let out_f32_raw: Vec<u8> = out_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let out_reordered_f32_bytes = reorder_qwen35_v_heads(
            &out_f32_raw,
            &[value_dim as u64, out_rows as u64],
            4,
            reorder_cols,
            "blk.0.ssm_out.weight",
        )
        .expect("f32 col reorder");
        let out_reordered_f32: Vec<f32> = out_reordered_f32_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();

        let (q8_out_enc, q8_out_parts) = encode_ggml_parts(
            "q8_0",
            &[out_rows as u64, value_dim as u64],
            &Dtype::BF16,
            &out_vals,
        );
        let (_, q8_out_expected) = encode_ggml_parts(
            "q8_0",
            &[out_rows as u64, value_dim as u64],
            &Dtype::BF16,
            &out_reordered_f32,
        );
        let got_cols = reorder_qwen35_v_heads_ggml(
            &q8_out_parts[0].bytes,
            &[value_dim as u64, out_rows as u64],
            q8,
            reorder_cols,
            "blk.0.ssm_out.weight",
        )
        .expect("q8_0 blocked col reorder");
        assert_eq!(
            got_cols, q8_out_expected[0].bytes,
            "q8_0 blocked col reorder must match pre-reordered quantization bit-for-bit"
        );

        // 3. `q4_k` (block=256) with head_dim=128 cannot permute half-blocks in place and must refuse cleanly.
        let (_, q4k_out_parts) = encode_ggml_parts(
            "q4_k",
            &[out_rows as u64, value_dim as u64],
            &Dtype::BF16,
            &out_vals,
        );
        let err = reorder_qwen35_v_heads_ggml(
            &q4k_out_parts[0].bytes,
            &[value_dim as u64, out_rows as u64],
            q4k,
            reorder_cols,
            "blk.0.ssm_out.weight",
        )
        .expect_err("q4_k col reorder with head_dim=128 must error");
        assert!(
            matches!(err, LoadError::UnsupportedEncoding { .. }),
            "err: {err}"
        );

        // 4. End-to-end `GgufMetadataPlan` + `read_tensor_bytes` via `TensorReadMode::Direct`
        //    on native `ggml.q8_0` Qwen3.5 `in_proj_qkv.weight` (Rows) and `out_proj.weight` (Cols).
        let dir = tempfile::tempdir().expect("tempdir");
        let store = Store::shared(dir.path()).expect("store");
        let mut chunk = Vec::new();
        let mut tensors = Vec::new();

        let (q8_qkv_enc, q8_qkv_parts) = encode_ggml_parts(
            "q8_0",
            &[qkv_rows as u64, hidden as u64],
            &Dtype::BF16,
            &qkv_vals,
        );
        let (_, q8_qkv_expected) = encode_ggml_parts(
            "q8_0",
            &[qkv_rows as u64, hidden as u64],
            &Dtype::BF16,
            &qkv_reordered_f32,
        );
        let stored_qkv: Vec<Part> = q8_qkv_parts
            .into_iter()
            .map(|p| append_aligned_part(&mut chunk, &p.role, p.dtype, p.shape, &p.bytes))
            .collect();
        tensors.push(Tensor {
            key: "model.language_model.layers.0.linear_attn.in_proj_qkv.weight".into(),
            dtype: Dtype::BF16,
            shape: vec![qkv_rows as u64, hidden as u64],
            body: Body::Encoded {
                encoding: q8_qkv_enc,
                parts: stored_qkv,
            },
        });

        let full_out_vals: Vec<f32> = (0..hidden * value_dim)
            .map(|i| {
                let r = i / value_dim;
                let c = i % value_dim;
                let head = c / head_v_dim;
                ((head as f32) - 2.5) * 0.14
                    + ((c % head_v_dim) as f32) * 0.002
                    + (r as f32) * 0.001
            })
            .collect();
        let full_out_f32_raw: Vec<u8> =
            full_out_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let full_out_reordered: Vec<f32> = reorder_qwen35_v_heads(
            &full_out_f32_raw,
            &[value_dim as u64, hidden as u64],
            4,
            reorder_cols,
            "blk.0.ssm_out.weight",
        )
        .unwrap()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
        let (full_out_enc, full_out_parts) = encode_ggml_parts(
            "q8_0",
            &[hidden as u64, value_dim as u64],
            &Dtype::BF16,
            &full_out_vals,
        );
        let (_, full_out_expected) = encode_ggml_parts(
            "q8_0",
            &[hidden as u64, value_dim as u64],
            &Dtype::BF16,
            &full_out_reordered,
        );
        let stored_out: Vec<Part> = full_out_parts
            .into_iter()
            .map(|p| append_aligned_part(&mut chunk, &p.role, p.dtype, p.shape, &p.bytes))
            .collect();
        tensors.push(Tensor {
            key: "model.language_model.layers.0.linear_attn.out_proj.weight".into(),
            dtype: Dtype::BF16,
            shape: vec![hidden as u64, value_dim as u64],
            body: Body::Encoded {
                encoding: full_out_enc,
                parts: stored_out,
            },
        });
        // Unused variable guard for `q8_out_enc`.
        assert_eq!(q8_out_enc.scheme, "ggml.q8_0");

        let chunk_ref = store.put_bytes(&chunk).expect("put chunk");
        let tok_json = serde_json::to_vec(&serde_json::json!({
            "model": { "vocab": {"<|endoftext|>": 0, "a": 1}, "merges": [] }
        }))
        .unwrap();
        let mut assets = BTreeMap::new();
        assets.insert("tokenizer.json".into(), store.put_bytes(&tok_json).unwrap());

        let mut cfg = Config::new();
        cfg.insert(
            "architectures".into(),
            serde_json::json!(["Qwen3_5ForConditionalGeneration"]),
        );
        cfg.insert("model_type".into(), serde_json::json!("qwen3_5"));
        cfg.insert(
            "text_config".into(),
            serde_json::json!({
                "model_type": "qwen3_5_text",
                "vocab_size": 8,
                "hidden_size": hidden,
                "intermediate_size": 64,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 16,
                "rms_norm_eps": 1e-6,
                "max_position_embeddings": 64,
                "linear_conv_kernel_dim": 4,
                "linear_key_head_dim": head_k_dim,
                "linear_value_head_dim": head_v_dim,
                "linear_num_key_heads": num_k_heads,
                "linear_num_value_heads": num_v_heads,
                "layer_types": ["linear_attention"],
                "rope_parameters": {
                    "rope_theta": 1000000.0,
                    "partial_rotary_factor": 0.5,
                    "mrope_section": [2, 2, 0]
                }
            }),
        );

        let header = Header::new(
            vec![chunk_ref],
            None,
            vec![Component {
                name: "model".into(),
                class: ClassRef::new("transformers", "4", "Qwen3_5ForConditionalGeneration"),
                config: cfg,
                tensors,
                assets,
                config_file: None,
            }],
            BTreeMap::new(),
        )
        .expect("header");
        let ck = store
            .checkpoint(&store.put_bytes(&header.to_cbor().unwrap()).unwrap())
            .expect("checkpoint");
        let plan = GgufMetadataPlan::from_checkpoint(&ck, Some("model")).expect("plan");

        for (llama_name, expected_bytes) in [
            ("blk.0.attn_qkv.weight", &q8_qkv_expected[0].bytes),
            ("blk.0.ssm_out.weight", &full_out_expected[0].bytes),
        ] {
            let info = plan.tensor(llama_name).expect("tensor");
            assert_eq!(info.ggml_type_name, "q8_0");
            assert_eq!(info.read_mode, TensorReadMode::Direct);
            assert!(info.qwen35_v_reorder.is_some());
            let mut dst = vec![0u8; info.nbytes as usize];
            plan.read_tensor_bytes(&ck, llama_name, &mut dst)
                .expect("read direct ggml.q8_0 reordered tensor");
            assert_eq!(
                &dst, expected_bytes,
                "direct ggml.q8_0 read of {llama_name} must match pre-reordered q8_0 bit-for-bit"
            );
        }
    }

    #[test]
    fn tensor_transform_rules_match_qwen35_and_moe_gates() {
        let conv = match_tensor_transform_rule(Some("qwen35"), "blk.0.ssm_conv1d.weight")
            .expect("qwen35 conv1d rule");
        assert_eq!(conv.shape_rewrite, ShapeRewrite::SqueezeAxis1Of3);
        assert_eq!(conv.shape_rewrite.apply(&[64, 1, 4]), vec![64, 4]);
        assert!(conv.force_f32);
        assert_eq!(conv.element_transform, F32ElementTransform::None);

        assert!(
            match_tensor_transform_rule(Some("llama"), "blk.0.ssm_conv1d.weight").is_none(),
            "qwen35 rules must not match non-qwen35 architectures"
        );

        let ssm_a =
            match_tensor_transform_rule(Some("qwen35moe"), "blk.2.ssm_a").expect("ssm_a rule");
        assert_eq!(ssm_a.element_transform, F32ElementTransform::NegExp);

        let norm = match_tensor_transform_rule(Some("qwen35"), "blk.1.attn_norm.weight")
            .expect("zero-centered norm rule");
        assert_eq!(norm.element_transform, F32ElementTransform::AddOne);

        let shexp =
            match_tensor_transform_rule(Some("qwen3moe"), "blk.0.ffn_gate_inp_shexp.weight")
                .expect("shared expert gate rule");
        assert_eq!(shexp.shape_rewrite, ShapeRewrite::SqueezeAxis0Of2);
        assert_eq!(shexp.shape_rewrite.apply(&[1, 128]), vec![128]);
        assert!(shexp.force_encoded_f32);

        let router = match_tensor_transform_rule(None, "blk.0.ffn_gate_inp.weight")
            .expect("MoE router gate rule");
        assert_eq!(router.shape_rewrite, ShapeRewrite::Identity);
        assert!(router.force_encoded_f32);
    }

    #[test]
    fn resolve_tensor_read_plan_covers_direct_transcode_and_decode_promotion() {
        let bf16_ty = GgmlType::by_name("bf16").expect("bf16");
        let q8_ty = GgmlType::by_name("q8_0").expect("q8_0");
        let loc = Location {
            chunk: 0,
            offset: 0,
            length: 16,
        };
        let direct_bf16 = Tensor {
            key: "blk.0.attn_norm.weight".into(),
            dtype: Dtype::BF16,
            shape: vec![8],
            body: Body::Data(loc),
        };

        let promoted = resolve_tensor_read_plan(
            ResolvedSource::Direct(loc),
            &direct_bf16,
            "model",
            "blk.0.attn_norm.weight",
            &[8],
            8,
            bf16_ty,
            16,
            true,
            false,
        )
        .expect("direct bf16 promotion");
        assert_eq!(promoted.ty.name, "f32");
        assert_eq!(promoted.nbytes, 32);
        assert_eq!(
            promoted.read_mode,
            TensorReadMode::PromoteDirectToF32 {
                source_dtype: Dtype::BF16
            }
        );

        let passthrough = resolve_tensor_read_plan(
            ResolvedSource::Direct(loc),
            &direct_bf16,
            "model",
            "blk.0.attn_norm.weight",
            &[8],
            8,
            bf16_ty,
            16,
            false,
            false,
        )
        .expect("direct passthrough");
        assert_eq!(passthrough.ty.name, "bf16");
        assert_eq!(passthrough.read_mode, TensorReadMode::Direct);

        let transcode_promoted = resolve_tensor_read_plan(
            ResolvedSource::TranscodeEncodedToQ8_0 {
                logical_dtype: Dtype::BF16,
            },
            &direct_bf16,
            "model",
            "blk.0.ffn_gate_inp.weight",
            &[8],
            8,
            q8_ty,
            16,
            true,
            true,
        )
        .expect("transcode promoted to f32");
        assert_eq!(transcode_promoted.ty.name, "f32");
        assert_eq!(transcode_promoted.nbytes, 32);
        assert!(matches!(
            transcode_promoted.read_mode,
            TensorReadMode::PromoteEncodedToF32 {
                logical_dtype: Dtype::BF16,
                ..
            }
        ));

        let decode_promoted = resolve_tensor_read_plan(
            ResolvedSource::DecodeEncodedLogical {
                logical_dtype: Dtype::F16,
            },
            &direct_bf16,
            "model",
            "blk.0.ffn_gate_inp.weight",
            &[8],
            8,
            bf16_ty,
            16,
            true,
            true,
        )
        .expect("decode promoted to f32");
        assert_eq!(decode_promoted.ty.name, "f32");
        assert_eq!(decode_promoted.nbytes, 32);
        assert!(matches!(
            decode_promoted.read_mode,
            TensorReadMode::PromoteEncodedToF32 {
                logical_dtype: Dtype::F16,
                ..
            }
        ));
    }

    #[test]
    fn tensor_prefetcher_parallel_reads_match_direct_reads_byte_exact_and_recycle_buffers() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = Store::shared(dir.path()).expect("open store");

        // Create 12 distinct tensors across 2 chunks (mix of small and multi-KiB shapes).
        let mut chunk0 = Vec::new();
        let mut chunk1 = Vec::new();
        let mut tensors = Vec::new();
        let mut expected_bytes: BTreeMap<String, Vec<u8>> = BTreeMap::new();

        for idx in 0..12usize {
            let len: usize = if idx % 3 == 0 { 65_536 } else { 16_384 };
            let payload: Vec<u8> = (0..len)
                .map(|j| ((idx.wrapping_mul(53) ^ j.wrapping_mul(17) ^ (j >> 5)) & 0xFF) as u8)
                .collect();
            let (chunk_id, chunk_buf) = if idx < 6 {
                (0u64, &mut chunk0)
            } else {
                (1u64, &mut chunk1)
            };
            let aligned = chunk_buf.len().next_multiple_of(4096);
            chunk_buf.resize(aligned, 0);
            let offset = chunk_buf.len() as u64;
            chunk_buf.extend_from_slice(&payload);
            let name = format!("blk.{idx}.attn_norm.weight");
            tensors.push(Tensor {
                key: name.clone(),
                dtype: Dtype::F32,
                shape: vec![(len / 4) as u64],
                body: Body::Data(Location {
                    chunk: chunk_id,
                    offset,
                    length: len as u64,
                }),
            });
            expected_bytes.insert(name, payload);
        }

        let c0_ref = store.put_bytes(&chunk0).expect("put chunk0");
        let c1_ref = store.put_bytes(&chunk1).expect("put chunk1");
        let mut gguf_kv = serde_json::Map::new();
        gguf_kv.insert(
            "general.architecture".into(),
            serde_json::json!({"type": "STRING", "value": "qwen3"}),
        );
        let mut config = Config::new();
        config.insert("gguf".into(), Json::Object(gguf_kv));
        let header = Header::new(
            vec![c0_ref, c1_ref],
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
        let ck = store.checkpoint(&header_ref).expect("checkpoint");
        let plan = GgufMetadataPlan::from_checkpoint(&ck, Some("text_encoder")).expect("plan");
        assert_eq!(plan.tensors.len(), 12);

        // 1. Sequential consumption with 4 background prefetch workers and tight 256 KiB budget.
        let prefetcher = TensorPrefetcher::new(4, 256 * 1024);
        prefetcher.run_scoped(&ck, &plan, None, || {
            for t in &plan.tensors {
                let nbytes = t.nbytes as usize;
                let got = match prefetcher.take_or_claim(&plan, &t.llama_name) {
                    Some(res) => {
                        let buf = res.expect("prefetched tensor ok");
                        let copy = buf.clone();
                        prefetcher.recycle_buf(buf);
                        copy
                    }
                    None => {
                        let mut direct = vec![0u8; nbytes];
                        plan.read_tensor_bytes_with_lora(&ck, None, &t.llama_name, &mut direct)
                            .expect("direct fallback ok");
                        direct
                    }
                };
                assert_eq!(
                    got, expected_bytes[&t.llama_name],
                    "prefetched bytes mismatch for {}",
                    t.llama_name
                );
            }
        });

        // 2. Reverse / out-of-order consumption must never deadlock and stays byte-exact.
        let ooo_prefetcher = TensorPrefetcher::new(4, 192 * 1024);
        ooo_prefetcher.run_scoped(&ck, &plan, None, || {
            for t in plan.tensors.iter().rev() {
                let nbytes = t.nbytes as usize;
                let got = match ooo_prefetcher.take_or_claim(&plan, &t.llama_name) {
                    Some(res) => {
                        let buf = res.expect("ooo prefetched ok");
                        let copy = buf.clone();
                        ooo_prefetcher.recycle_buf(buf);
                        copy
                    }
                    None => {
                        let mut direct = vec![0u8; nbytes];
                        plan.read_tensor_bytes_with_lora(&ck, None, &t.llama_name, &mut direct)
                            .expect("ooo direct ok");
                        direct
                    }
                };
                assert_eq!(got, expected_bytes[&t.llama_name]);
            }
        });

        // 3. Budget sizing honors host-RAM admission cleanly.
        let gib = 1024i64 * 1024 * 1024;
        assert_eq!(compute_prefetch_budget_bytes(8 * gib), 512 * 1024 * 1024);
        assert_eq!(compute_prefetch_budget_bytes(2 * gib), 128 * 1024 * 1024);
        assert_eq!(compute_prefetch_budget_bytes(512 * 1024 * 1024), 0);
        assert_eq!(compute_prefetch_budget_bytes(0), 0);
        assert_eq!(compute_prefetch_budget_bytes(i64::MAX), 256 * 1024 * 1024);
    }

    #[test]
    fn tensor_prefetcher_worker_panic_surfaces_as_typed_load_error() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = Store::shared(dir.path()).expect("open store");
        let mut chunk = Vec::new();
        let mut tensors = Vec::new();
        for idx in 0..4usize {
            chunk.resize(chunk.len().next_multiple_of(4096), 0);
            let offset = chunk.len() as u64;
            chunk.extend(std::iter::repeat_n(idx as u8, 16_384));
            tensors.push(Tensor {
                key: format!("blk.{idx}.attn_norm.weight"),
                dtype: Dtype::F32,
                shape: vec![4096],
                body: Body::Data(Location {
                    chunk: 0,
                    offset,
                    length: 16_384,
                }),
            });
        }
        let chunk_ref = store.put_bytes(&chunk).expect("put chunk");
        let mut gguf_kv = serde_json::Map::new();
        gguf_kv.insert(
            "general.architecture".into(),
            serde_json::json!({"type": "STRING", "value": "qwen3"}),
        );
        let mut config = Config::new();
        config.insert("gguf".into(), Json::Object(gguf_kv));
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
        let ck = store.checkpoint(&header_ref).expect("checkpoint");
        let mut plan = GgufMetadataPlan::from_checkpoint(&ck, Some("text_encoder")).expect("plan");
        // Corrupt one entry so the real read path panics in the worker (`info.ne[0]` on an empty
        // shape inside the Q/K row permutation).
        let poisoned = plan.tensors[2].llama_name.clone();
        plan.tensors[2].ne.clear();
        plan.tensors[2].permute_heads = Some(2);

        // Before the fix the consumer waited on `ready_cv` forever; the watchdog turns that hang
        // into a test failure instead of a stuck CI job.
        let (tx, rx) = std::sync::mpsc::channel();
        let expected = poisoned.clone();
        std::thread::spawn(move || {
            let prefetcher = TensorPrefetcher::new(2, 1024 * 1024);
            let outcome = prefetcher.run_scoped(&ck, &plan, None, || {
                // Let the workers claim every tensor so none is taken back for a direct read.
                while !prefetcher.state.lock().unwrap().queue.is_empty() {
                    std::thread::yield_now();
                }
                let mut poisoned_err = None;
                for t in &plan.tensors {
                    match prefetcher.take_or_claim(&plan, &t.llama_name) {
                        Some(Ok(buf)) => prefetcher.recycle_buf(buf),
                        Some(Err(err)) => {
                            assert_eq!(t.llama_name, expected, "unexpected error: {err}");
                            poisoned_err = Some(err);
                        }
                        None => panic!("{} was not prefetched", t.llama_name),
                    }
                }
                poisoned_err
            });
            let _ = tx.send(outcome);
        });
        let err = rx
            .recv_timeout(std::time::Duration::from_secs(120))
            .expect("consumer hung or panicked after a prefetch worker panic")
            .expect("poisoned tensor must surface an error");
        assert!(
            matches!(&err, LoadError::PrefetchWorkerPanicked { tensor, .. } if *tensor == poisoned),
            "{err}"
        );
    }
}
