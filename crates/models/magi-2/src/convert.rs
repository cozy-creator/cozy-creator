//! Streaming `cozytensors/2` converter, lossless `mesmertech` transcoder, and runtime checkpoint
//! store for MAGI-2 (`cr-805` Phase 2B).
//!
//! Supports all three verified upstream MAGI-2 HuggingFace checkpoint layouts:
//! 1. **Preview 114B (`sand-ai/MAGI-2-preview/preview/`, Apache 2.0, `cozy.magi2.preview/1`):**
//!    56 BF16 safetensors shards; transposes separate `W_gate [H*E, d_head, d_exp]`,
//!    `W_up [H*E, d_head, d_exp]`, and `W_down [H*E, d_exp, d_head]` into standard `[out, in]`
//!    layout, fuses `W_gate^T` + `W_up^T` into `SplitHalves` `W_gate_up [batch, 2*d_exp, d_head]`
//!    (matching `MagiMoEWeights` and fused `swiglu7` CUDA kernels verbatim), and quantizes across
//!    CPU cores via Rayon.
//! 2. **1080p Refiner 7B (`sand-ai/MAGI-2-preview/refiner/`, Apache 2.0, `cozy.magi2.refiner/1`):**
//!    3 BF16 dense shards (`0..30`, no MoE/mHC/sinks); cleanly falls back to plain BF16 for any
//!    projection whose inner dimension is not divisible by the target quantization block (such as
//!    Refiner `down_proj` with `intermediate_size = 10920`).
//! 3. **BYO Flagship 482B (`mesmertech/MAGI-2-{NVFP4,W4A8-ConvRot,INT4-ConvRot,INT8-ConvRot}` or
//!    BF16 `sand-ai/MAGI-2`, `cozy.magi2.dit/1`):**
//!    Enforces [`NonCommercialAttestation`] before converting or opening; losslessly transcodes
//!    `mesmertech` NVFP4 (`high_first` nibbles -> `low_first`, `cublas_128x4` scales -> `row_major`,
//!    `global_scale = multiply`) and passes through `w4a8.convrot`, `int4.convrot`, and
//!    `int8.convrot` without re-quantizing.
//!
//! Streaming & bounded-disk guarantees:
//! - Reads safetensors headers once and streams only one tensor or one paired expert slab
//!   (`<= 64 MiB`) via positioned `pread` slices at a time (`< 12 GiB` peak RAM even on 272 GB
//!   checkpoints).
//! - Pre-plans exact deterministic `cozytensors/2` chunk offsets (exploiting CBOR's fixed 32-byte
//!   SHA-256 encoding) so the portable `.cozytensors` file is written in-place, and optionally deletes
//!   the source shards (`delete_source_shards = true`) once it is on the disk under its name.
//! - Packs each routed expert batch `(layer, head, expert_start..expert_end)` into a single
//!   4 KiB-aligned `<= 64 MiB` paired slab (`W_gate_up` + `W_down` + scales) with
//!   `GroupSlabSpan::direct_aligned == true`, ready for direct reads.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

use cozytensors::direct::read_file_exact_at;
use cozytensors::exec_layout::ExecLayout;
use cozytensors::format::decode::{bf16 as f32_to_bf16, check_tensor_metadata, decode, elem};
use cozytensors::format::{
    ALIGN, Body, ClassRef, Component, ComponentV2, Config, Dtype, Encoding, GlobalScale, GroupKind,
    GroupMeta, GroupSlabSpan, Header, Location, Metadata, NibbleOrder, ObjectRef, Part, PartBytes,
    SLAB_ALIGN, ScaleLayout, Tensor, Value, V2_REQUIRED_ERROR,
};
use cozytensors::sha256::{Sha256, hex as sha256_hex};
use cozytensors::store::file::{
    header as read_cozytensors_header, layout as cozytensors_file_layout,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::Value as Json;
use strassen_model::{DEFAULT_MAX_SLAB_BYTES, DEFAULT_SLAB_ALIGN_BYTES, DitMoeLayoutSpec};
use tensorfs_tools::format::encode::{
    CONVROT_STRATEGY, Input as EncodeInput, MIN_SSE_STRATEGY, OwnedPart, QuantizationStats,
    W4A8_STRATEGY, quantize_measured,
};

use crate::config::{
    Magi2Config, Magi2Error, Magi2Variant, MoeExpertLayout, NUM_MODALITY, Result, SwiGlu7Layout,
};
use crate::{NonCommercialAttestation, verify_variant_license_gate};

/// Canonical component name inside MAGI-2 `cozytensors/2` checkpoints.
pub const MAGI2_COMPONENT_NAME: &str = "transformer";

/// Maximum `cozytensors/2` physical chunk size (`64 MiB`, matching `cozytensors::format::layout`).
pub const MAGI2_MAX_CHUNK_BYTES: u64 = 64 * 1024 * 1024;

/// Maximum safetensors JSON header length accepted by [`SafetensorsFileReader`] (`100 MiB`).
const MAX_SAFETENSORS_HEADER_BYTES: u64 = 100 * 1024 * 1024;

/// Canonical ConvRot Hadamard block width (`H_256 = H_4^{\otimes 4} / 16`).
const CONVROT_BLOCK_SIZE: u64 = 256;

/// NVFP4 block width (16 elements per E4M3 block scale).
const NVFP4_BLOCK_SIZE: usize = 16;

/// Lazy remote/on-demand shard fetcher invoked right before a missing shard is read:
/// `fetcher(shard_filename, destination_path)`.
pub type ShardFetcher = Box<dyn Fn(&str, &Path) -> Result<()> + Send + Sync>;

// ============================================================================
// Public Conversion & Reader Types
// ============================================================================

/// Target quantization representation stored in the output `cozytensors/2` checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Magi2QuantTarget {
    /// Plain BF16 weights (F32 adapters, norms, mHC, routers, and sinks remain F32).
    Bf16,
    /// Canonical `int8.convrot` (`rotation="kron_regular_h4"`, `rotation_size=256`).
    Int8ConvRot,
    /// Canonical `w4a8.convrot` (`group_size=16`, `rotation="kron_regular_h4"`, `rotation_size=256`).
    W4a8ConvRot,
    /// Canonical `nvfp4` (`block_size=16`, `global_scale="multiply"`, `nibble_order="low_first"`,
    /// `scale_layout="row_major"`).
    NvFp4,
    /// Canonical `int4.convrot` (`rotation="kron_regular_h4"`, `rotation_size=256`).
    Int4ConvRot,
}

impl Magi2QuantTarget {
    /// Short stable string label stored in conversion metadata.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Int8ConvRot => "int8.convrot",
            Self::W4a8ConvRot => "w4a8.convrot",
            Self::NvFp4 => "nvfp4",
            Self::Int4ConvRot => "int4.convrot",
        }
    }

    /// Required column (`in_features`) multiple for quantizing a 2D/3D matrix into this target.
    #[inline]
    pub const fn required_col_multiple(self) -> usize {
        match self {
            Self::Bf16 => 1,
            Self::NvFp4 => NVFP4_BLOCK_SIZE,
            Self::Int8ConvRot | Self::W4a8ConvRot | Self::Int4ConvRot => {
                CONVROT_BLOCK_SIZE as usize
            }
        }
    }

    /// Canonical `cozytensors/2` [`Encoding`] produced for quantized matrices (`None` for [`Self::Bf16`]).
    pub fn encoding(self) -> Option<Encoding> {
        match self {
            Self::Bf16 => None,
            Self::Int8ConvRot => Some(Encoding::int8_convrot(CONVROT_BLOCK_SIZE)),
            Self::W4a8ConvRot => Some(Encoding::w4a8_convrot(CONVROT_BLOCK_SIZE)),
            Self::NvFp4 => Some(Encoding::nvfp4(
                GlobalScale::Multiply,
                NibbleOrder::LowFirst,
                ScaleLayout::RowMajor,
            )),
            Self::Int4ConvRot => Some(Encoding::int4_convrot(CONVROT_BLOCK_SIZE)),
        }
    }
}

/// Source quantization encoding of an upstream MAGI-2 safetensors checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Magi2SourceFormat {
    /// Unquantized BF16/F32 safetensors (`sand-ai/MAGI-2-preview/{preview,refiner}` or BF16 `MAGI-2`).
    Bf16,
    /// `mesmertech/MAGI-2-NVFP4` or `colinb83/MAGI-2-preview-NVFP4` (`high_first` nibbles,
    /// `cublas_128x4` or `row_major` scales, `multiply` `scale_2`).
    MesmertechNvFp4,
    /// `mesmertech/MAGI-2-W4A8-ConvRot` (`asym_w4a8_int8`, `convrot_groupsize=256`, `group_size=16`).
    MesmertechW4a8ConvRot,
    /// `mesmertech/MAGI-2-INT4-ConvRot` (`convrot_w4a4`, `convrot_groupsize=256`).
    MesmertechInt4ConvRot,
    /// `mesmertech/MAGI-2-INT8-ConvRot` (`int8_tensorwise`, `convrot_groupsize=256`).
    MesmertechInt8ConvRot,
    /// Plain unrotated INT8 (`appmana/MAGI-2-preview-int8`, `i8` weights + F32/BF16 `weight_scale`
    /// without `H_256` ConvRot rotation). Always decoded to FP32 and re-encoded into the target
    /// canonical format (`nvfp4`, `int8.convrot`, `w4a8.convrot`, `int4.convrot`, or `bf16`).
    PlainInt8,
}

impl Magi2SourceFormat {
    /// Equivalent Cozy [`Magi2QuantTarget`] for lossless passthrough/transcode matching.
    ///
    /// [`Self::PlainInt8`] returns [`Magi2QuantTarget::Bf16`] so unrotated INT8 weights are never
    /// mistakenly passed through as `int8.convrot` without applying the `H_256` Hadamard rotation.
    #[inline]
    pub const fn native_target(self) -> Magi2QuantTarget {
        match self {
            Self::Bf16 | Self::PlainInt8 => Magi2QuantTarget::Bf16,
            Self::MesmertechNvFp4 => Magi2QuantTarget::NvFp4,
            Self::MesmertechW4a8ConvRot => Magi2QuantTarget::W4a8ConvRot,
            Self::MesmertechInt4ConvRot => Magi2QuantTarget::Int4ConvRot,
            Self::MesmertechInt8ConvRot => Magi2QuantTarget::Int8ConvRot,
        }
    }

    fn from_comfy_json(json: &Json) -> Result<Self> {
        let fmt = json.get("format").and_then(Json::as_str).ok_or_else(|| {
            Magi2Error::Convert("comfy_quant JSON missing \"format\" string".into())
        })?;
        let has_convrot = json.get("convrot").and_then(Json::as_bool);
        let has_convrot_gs = json.get("convrot_groupsize").and_then(Json::as_u64).is_some();
        match fmt {
            "bf16" => Ok(Self::Bf16),
            "nvfp4" => Ok(Self::MesmertechNvFp4),
            "asym_w4a8_int8" => Ok(Self::MesmertechW4a8ConvRot),
            "convrot_w4a4" => Ok(Self::MesmertechInt4ConvRot),
            "int8_tensorwise" => {
                if has_convrot == Some(false) {
                    Ok(Self::PlainInt8)
                } else {
                    Ok(Self::MesmertechInt8ConvRot)
                }
            }
            "int8" | "int8_per_channel" | "int8_weight_only" | "int8_blockwise" => {
                if has_convrot == Some(true) || has_convrot_gs {
                    Ok(Self::MesmertechInt8ConvRot)
                } else {
                    Ok(Self::PlainInt8)
                }
            }
            other => Err(Magi2Error::Convert(format!(
                "unsupported comfy_quant format {other:?}"
            ))),
        }
    }
}

/// Summary of quantization error statistics accumulated across all on-the-fly quantized tensors.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Magi2QuantizationSummary {
    pub amax: f64,
    pub max_abs_error: f64,
    pub sse: f64,
    pub energy: f64,
    pub saturated: u64,
}

impl Magi2QuantizationSummary {
    fn from_stats(stats: &QuantizationStats) -> Self {
        Self {
            amax: stats.amax,
            max_abs_error: stats.max_abs_error,
            sse: stats.sse,
            energy: stats.energy,
            saturated: stats.saturated,
        }
    }

    /// Relative root-mean-square error `sqrt(sse / energy)` (`0.0` when `energy == 0`).
    pub fn rel_rmse(&self) -> f64 {
        if self.energy <= 0.0 {
            0.0
        } else {
            (self.sse / self.energy).sqrt()
        }
    }
}

/// Options controlling streaming MAGI-2 safetensors -> `cozytensors/2` conversion.
pub struct Magi2ConvertOptions {
    /// Validated MAGI-2 architecture configuration.
    pub config: Magi2Config,
    /// Target quantization format for the experts, and for the other matrices unless `rest_target` says otherwise.
    pub quant_target: Magi2QuantTarget,
    /// Target of the matrices that aren't experts: under a tenth of the bytes, so they can stay in BF16.
    pub rest_target: Magi2QuantTarget,
    /// Required BYO non-commercial attestation when `config.variant == Magi2Variant::Flagship482B`.
    pub attestation: Option<NonCommercialAttestation>,
    /// Delete the source `.safetensors` shards once the finished output is on the disk under its name. Both have to fit there.
    pub delete_source_shards: bool,
    /// Maximum paired expert slab byte budget (default `64 MiB`; must be 4 KiB-aligned and
    /// `<= MAGI2_MAX_CHUNK_BYTES`).
    pub max_slab_bytes: u64,
    /// Optional explicit experts-per-slab count; when `None`, chooses the largest divisor of
    /// `moe.num_experts` whose aligned paired slab fits within `max_slab_bytes`.
    pub experts_per_slab: Option<usize>,
    /// Optional explicit source format hint (auto-detected from safetensors headers/index if `None`).
    pub source_format: Option<Magi2SourceFormat>,
    /// Optional lazy shard fetcher hook for remote shard-by-shard streaming conversion.
    pub shard_fetcher: Option<ShardFetcher>,
}

impl Magi2ConvertOptions {
    /// Create conversion options with canonical defaults (`64 MiB` max slab, no shard deletion).
    pub fn new(config: Magi2Config, quant_target: Magi2QuantTarget) -> Self {
        Self {
            config,
            quant_target,
            rest_target: quant_target,
            attestation: None,
            delete_source_shards: false,
            max_slab_bytes: DEFAULT_MAX_SLAB_BYTES,
            experts_per_slab: None,
            source_format: None,
            shard_fetcher: None,
        }
    }
}

/// Conversion summary returned by [`convert_magi2_checkpoint`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Magi2ConvertReport {
    pub variant: Magi2Variant,
    pub arch: String,
    pub source_format: Magi2SourceFormat,
    pub quant_target: Magi2QuantTarget,
    pub output_path: PathBuf,
    pub output_bytes: u64,
    pub header_bytes: u64,
    pub chunk_count: usize,
    pub non_routed_tensor_count: usize,
    pub routed_slab_count: usize,
    pub experts_per_slab: usize,
    pub bf16_fallback_keys: Vec<String>,
    pub deleted_source_shards: Vec<String>,
    pub quantization_stats: Magi2QuantizationSummary,
}

// ============================================================================
// Zero-Copy Offset-Table Safetensors Readers (Single-File + Sharded Streaming)
// ============================================================================

/// Zero-copy offset-table entry for one tensor inside a `.safetensors` file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SafetensorsTensorInfo {
    pub name: String,
    pub dtype: Dtype,
    pub shape: Vec<u64>,
    /// Absolute byte offset in the `.safetensors` file (`8 + header_len + data_offsets[0]`).
    pub file_offset: u64,
    /// Exact payload byte length (`data_offsets[1] - data_offsets[0]`).
    pub byte_len: u64,
}

/// Positioned (`pread`) single-file `.safetensors` reader with zero `unsafe`.
///
/// Used both internally by [`ShardedSafetensorsReader`] and directly for small companion
/// checkpoints (`MAGI-2-TurboVAED/model.safetensors`, `stable-audio-open-1.0/model.safetensors`,
/// `audio_latent_stats.safetensors`).
#[derive(Debug)]
pub struct SafetensorsFileReader {
    path: PathBuf,
    file: File,
    metadata: BTreeMap<String, String>,
    tensors: BTreeMap<String, SafetensorsTensorInfo>,
}

impl SafetensorsFileReader {
    /// Open a `.safetensors` file and parse only its JSON header into an exact offset table.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let mut file = File::open(&path)
            .map_err(|e| Magi2Error::Io(format!("open safetensors {}: {e}", path.display())))?;
        let file_len = file
            .metadata()
            .map_err(|e| Magi2Error::Io(format!("stat safetensors {}: {e}", path.display())))?
            .len();
        if file_len < 8 {
            return Err(Magi2Error::Convert(format!(
                "safetensors {} is truncated ({file_len} bytes < 8)",
                path.display()
            )));
        }
        let mut len_buf = [0u8; 8];
        file.read_exact(&mut len_buf)
            .map_err(|e| Magi2Error::Io(format!("read header length {}: {e}", path.display())))?;
        let header_len = u64::from_le_bytes(len_buf);
        if header_len == 0
            || header_len > MAX_SAFETENSORS_HEADER_BYTES
            || header_len > file_len - 8
        {
            return Err(Magi2Error::Convert(format!(
                "safetensors {} has invalid header length {header_len} (file_len={file_len})",
                path.display()
            )));
        }
        let mut header_bytes = vec![0u8; header_len as usize];
        file.read_exact(&mut header_bytes)
            .map_err(|e| Magi2Error::Io(format!("read header {}: {e}", path.display())))?;
        let root: Json = serde_json::from_slice(&header_bytes)
            .map_err(|e| Magi2Error::Convert(format!("parse safetensors header {}: {e}", path.display())))?;
        let obj = root.as_object().ok_or_else(|| {
            Magi2Error::Convert(format!("safetensors {} header must be a JSON object", path.display()))
        })?;

        let data_base = 8u64 + header_len;
        let mut metadata = BTreeMap::new();
        let mut tensors = BTreeMap::new();

        for (key, val) in obj {
            if key == "__metadata__" {
                if let Some(m) = val.as_object() {
                    for (mk, mv) in m {
                        if let Some(s) = mv.as_str() {
                            metadata.insert(mk.clone(), s.to_owned());
                        }
                    }
                }
                continue;
            }
            let entry = val.as_object().ok_or_else(|| {
                Magi2Error::Convert(format!(
                    "safetensors {} tensor {key:?} entry must be an object",
                    path.display()
                ))
            })?;
            let dtype_str = entry
                .get("dtype")
                .and_then(Json::as_str)
                .ok_or_else(|| {
                    Magi2Error::Convert(format!(
                        "safetensors {} tensor {key:?} missing string dtype",
                        path.display()
                    ))
                })?;
            let dtype = Dtype::parse(dtype_str);
            let shape_arr = entry
                .get("shape")
                .and_then(Json::as_array)
                .ok_or_else(|| {
                    Magi2Error::Convert(format!(
                        "safetensors {} tensor {key:?} missing shape array",
                        path.display()
                    ))
                })?;
            let mut shape = Vec::with_capacity(shape_arr.len());
            for dim in shape_arr {
                let d = dim.as_u64().ok_or_else(|| {
                    Magi2Error::Convert(format!(
                        "safetensors {} tensor {key:?} has non-u64 shape dim {dim}",
                        path.display()
                    ))
                })?;
                shape.push(d);
            }
            let offs = entry
                .get("data_offsets")
                .and_then(Json::as_array)
                .filter(|a| a.len() == 2)
                .ok_or_else(|| {
                    Magi2Error::Convert(format!(
                        "safetensors {} tensor {key:?} missing 2-element data_offsets",
                        path.display()
                    ))
                })?;
            let start = offs[0].as_u64().ok_or_else(|| {
                Magi2Error::Convert(format!("safetensors {} tensor {key:?} invalid start offset", path.display()))
            })?;
            let end = offs[1].as_u64().ok_or_else(|| {
                Magi2Error::Convert(format!("safetensors {} tensor {key:?} invalid end offset", path.display()))
            })?;
            if end < start {
                return Err(Magi2Error::Convert(format!(
                    "safetensors {} tensor {key:?} has reversed offsets [{start}, {end}]",
                    path.display()
                )));
            }
            let byte_len = end - start;
            let file_offset = data_base.checked_add(start).ok_or_else(|| {
                Magi2Error::Convert(format!("safetensors {} tensor {key:?} offset overflow", path.display()))
            })?;
            let file_end = file_offset.checked_add(byte_len).ok_or_else(|| {
                Magi2Error::Convert(format!("safetensors {} tensor {key:?} end overflow", path.display()))
            })?;
            if file_end > file_len {
                return Err(Magi2Error::Convert(format!(
                    "safetensors {} tensor {key:?} range [{file_offset}..{file_end}) exceeds file len {file_len}",
                    path.display()
                )));
            }
            if let Some(expected_len) = dtype.byte_len(&shape)
                && expected_len != byte_len
            {
                return Err(Magi2Error::Convert(format!(
                    "safetensors {} tensor {key:?} dtype={dtype} shape={shape:?} expects {expected_len} bytes, got {byte_len}",
                    path.display()
                )));
            }
            tensors.insert(
                key.clone(),
                SafetensorsTensorInfo {
                    name: key.clone(),
                    dtype,
                    shape,
                    file_offset,
                    byte_len,
                },
            );
        }

        Ok(Self {
            path,
            file,
            metadata,
            tensors,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn metadata(&self) -> &BTreeMap<String, String> {
        &self.metadata
    }

    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    pub fn tensor_info(&self, name: &str) -> Option<&SafetensorsTensorInfo> {
        self.tensors.get(name)
    }

    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    /// Read the exact raw little-endian bytes of tensor `name` via positioned `pread`.
    pub fn read_raw_bytes(&self, name: &str) -> Result<Vec<u8>> {
        let info = self.tensor_info(name).ok_or_else(|| {
            Magi2Error::Convert(format!(
                "tensor {name:?} not found in {}",
                self.path.display()
            ))
        })?;
        let len = usize::try_from(info.byte_len).map_err(|_| {
            Magi2Error::Convert(format!(
                "tensor {name:?} byte length {} exceeds host usize",
                info.byte_len
            ))
        })?;
        let mut buf = vec![0u8; len];
        read_file_exact_at(&self.file, &mut buf, info.file_offset).map_err(|e| {
            Magi2Error::Io(format!(
                "read tensor {name:?} from {}: {e}",
                self.path.display()
            ))
        })?;
        Ok(buf)
    }

    /// Read an exact byte sub-slice `[relative_offset .. relative_offset + byte_len)` of tensor
    /// `name` directly from disk via `pread` without touching the rest of the tensor.
    pub fn read_slice_bytes(
        &self,
        name: &str,
        relative_offset: u64,
        byte_len: usize,
    ) -> Result<Vec<u8>> {
        let info = self.tensor_info(name).ok_or_else(|| {
            Magi2Error::Convert(format!(
                "tensor {name:?} not found in {}",
                self.path.display()
            ))
        })?;
        let slice_end = relative_offset
            .checked_add(byte_len as u64)
            .ok_or_else(|| Magi2Error::Convert(format!("tensor {name:?} slice offset overflow")))?;
        if slice_end > info.byte_len {
            return Err(Magi2Error::Convert(format!(
                "tensor {name:?} slice [{relative_offset}..{slice_end}) exceeds tensor len {}",
                info.byte_len
            )));
        }
        let abs_offset = info
            .file_offset
            .checked_add(relative_offset)
            .ok_or_else(|| Magi2Error::Convert(format!("tensor {name:?} abs offset overflow")))?;
        let mut buf = vec![0u8; byte_len];
        read_file_exact_at(&self.file, &mut buf, abs_offset).map_err(|e| {
            Magi2Error::Io(format!(
                "read slice of {name:?} from {}: {e}",
                self.path.display()
            ))
        })?;
        Ok(buf)
    }

    /// Read tensor `name` and convert its elements to FP32 (`F32`, `BF16`, `F16`, `U8`, `I8`, `F8_E4M3`).
    pub fn read_f32(&self, name: &str) -> Result<Vec<f32>> {
        let info = self.tensor_info(name).ok_or_else(|| {
            Magi2Error::Convert(format!(
                "tensor {name:?} not found in {}",
                self.path.display()
            ))
        })?;
        let raw = self.read_raw_bytes(name)?;
        match info.dtype {
            Dtype::F32
            | Dtype::BF16
            | Dtype::F16
            | Dtype::U8
            | Dtype::I8
            | Dtype::F8_E4M3
            | Dtype::F8_E5M2
            | Dtype::F8_E8M0
            | Dtype::F4 => Ok(elem::floats(&info.dtype, &raw)),
            ref other => Err(Magi2Error::Convert(format!(
                "tensor {name:?} dtype {other} cannot be decoded to f32 directly"
            ))),
        }
    }

    /// Read a `mesmertech` `*.comfy_quant` `U8` tensor and parse its UTF-8 JSON payload.
    pub fn read_comfy_quant(&self, name: &str) -> Result<Json> {
        let raw = self.read_raw_bytes(name)?;
        let text = std::str::from_utf8(&raw).map_err(|e| {
            Magi2Error::Convert(format!("invalid UTF-8 in comfy_quant {name:?}: {e}"))
        })?;
        serde_json::from_str(text).map_err(|e| {
            Magi2Error::Convert(format!("invalid JSON in comfy_quant {name:?}: {e}"))
        })
    }
}

/// Streaming multi-shard safetensors reader supporting `model.safetensors.index.json`,
/// single-file `.safetensors`, positioned `pread` slicing, optional lazy remote shard fetching,
/// and per-shard deletion after consumption.
pub struct ShardedSafetensorsReader {
    root_dir: PathBuf,
    /// Tensor key -> shard filename relative to `root_dir`.
    weight_map: BTreeMap<String, String>,
    /// Distinct shard filenames in deterministic order.
    shard_names: Vec<String>,
    /// Currently open shard readers (evicted once all tensors in a shard are consumed).
    open_shards: BTreeMap<String, SafetensorsFileReader>,
    /// Optional lazy fetcher invoked when a shard is not yet present under `root_dir`.
    fetcher: Option<ShardFetcher>,
}

impl ShardedSafetensorsReader {
    /// Open a local safetensors directory (`model.safetensors.index.json`,
    /// `diffusion_pytorch_model.safetensors.index.json`, or single `.safetensors`) or a single
    /// `.safetensors` file directly.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_internal(path.as_ref(), None, None)
    }

    /// Open a safetensors directory with an optional explicit `index_path` and a lazy
    /// [`ShardFetcher`] hook for remote shard-by-shard streaming conversion.
    pub fn open_with_fetcher(
        root_dir: impl AsRef<Path>,
        index_path: Option<&Path>,
        fetcher: ShardFetcher,
    ) -> Result<Self> {
        Self::open_internal(root_dir.as_ref(), index_path, Some(fetcher))
    }

    fn open_internal(
        path: &Path,
        explicit_index: Option<&Path>,
        fetcher: Option<ShardFetcher>,
    ) -> Result<Self> {
        if path.is_file()
            && path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|ext| ext == "safetensors")
        {
            let root_dir = path
                .parent()
                .unwrap_or_else(|| Path::new("."))
                .to_path_buf();
            let shard_name = path
                .file_name()
                .and_then(|n| n.to_str())
                .ok_or_else(|| {
                    Magi2Error::Convert(format!("non-UTF8 safetensors path {}", path.display()))
                })?
                .to_owned();
            validate_shard_filename(&shard_name)?;
            let reader = SafetensorsFileReader::open(path)?;
            let mut weight_map = BTreeMap::new();
            for name in reader.tensor_names() {
                weight_map.insert(name.to_owned(), shard_name.clone());
            }
            let mut open_shards = BTreeMap::new();
            open_shards.insert(shard_name.clone(), reader);
            return Ok(Self {
                root_dir,
                weight_map,
                shard_names: vec![shard_name],
                open_shards,
                fetcher,
            });
        }

        let root_dir = if path.is_file() {
            path.parent()
                .unwrap_or_else(|| Path::new("."))
                .to_path_buf()
        } else {
            path.to_path_buf()
        };

        let index_file = if let Some(idx) = explicit_index {
            Some(idx.to_path_buf())
        } else if path.is_file() {
            Some(path.to_path_buf())
        } else {
            find_safetensors_index(&root_dir)?
        };

        if let Some(index_path) = index_file {
            let text = fs::read_to_string(&index_path).map_err(|e| {
                Magi2Error::Io(format!("read safetensors index {}: {e}", index_path.display()))
            })?;
            let root: Json = serde_json::from_str(&text).map_err(|e| {
                Magi2Error::Convert(format!(
                    "parse safetensors index {}: {e}",
                    index_path.display()
                ))
            })?;
            let wm_obj = root
                .get("weight_map")
                .and_then(Json::as_object)
                .ok_or_else(|| {
                    Magi2Error::Convert(format!(
                        "safetensors index {} missing weight_map object",
                        index_path.display()
                    ))
                })?;
            let mut weight_map = BTreeMap::new();
            let mut seen_shards = BTreeSet::new();
            for (tensor_key, shard_val) in wm_obj {
                let shard_name = shard_val.as_str().ok_or_else(|| {
                    Magi2Error::Convert(format!(
                        "safetensors index {} key {tensor_key:?} has non-string shard value",
                        index_path.display()
                    ))
                })?;
                validate_shard_filename(shard_name)?;
                weight_map.insert(tensor_key.clone(), shard_name.to_owned());
                seen_shards.insert(shard_name.to_owned());
            }
            if weight_map.is_empty() {
                return Err(Magi2Error::Convert(format!(
                    "safetensors index {} has empty weight_map",
                    index_path.display()
                )));
            }
            return Ok(Self {
                root_dir,
                weight_map,
                shard_names: seen_shards.into_iter().collect(),
                open_shards: BTreeMap::new(),
                fetcher,
            });
        }

        // Single unindexed `.safetensors` file inside `root_dir`.
        let mut candidates = Vec::new();
        for entry in fs::read_dir(&root_dir)
            .map_err(|e| Magi2Error::Io(format!("read dir {}: {e}", root_dir.display())))?
        {
            let entry = entry
                .map_err(|e| Magi2Error::Io(format!("read dir entry {}: {e}", root_dir.display())))?;
            let p = entry.path();
            if p.is_file()
                && p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|ext| ext == "safetensors")
            {
                candidates.push(p);
            }
        }
        candidates.sort();
        if candidates.len() != 1 {
            return Err(Magi2Error::Convert(format!(
                "expected model.safetensors.index.json or 1 .safetensors file in {}, found {}",
                root_dir.display(),
                candidates.len()
            )));
        }
        Self::open_internal(&candidates[0], None, fetcher)
    }

    pub fn root_dir(&self) -> &Path {
        &self.root_dir
    }

    pub fn shard_names(&self) -> &[String] {
        &self.shard_names
    }

    pub fn weight_map(&self) -> &BTreeMap<String, String> {
        &self.weight_map
    }

    pub fn contains(&self, name: &str) -> bool {
        self.weight_map.contains_key(name)
    }

    pub fn shard_for(&self, name: &str) -> Option<&str> {
        self.weight_map.get(name).map(String::as_str)
    }

    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.weight_map.keys().map(String::as_str)
    }

    /// True iff every shard listed in the index already exists locally under `root_dir`.
    pub fn all_shards_present_locally(&self) -> bool {
        self.shard_names
            .iter()
            .all(|s| self.root_dir.join(s).is_file())
    }

    /// Ensure `shard_name` is present locally (invoking `fetcher` if configured) and open its header.
    pub fn ensure_shard_open(&mut self, shard_name: &str) -> Result<&SafetensorsFileReader> {
        if !self.open_shards.contains_key(shard_name) {
            validate_shard_filename(shard_name)?;
            let shard_path = self.root_dir.join(shard_name);
            if !shard_path.is_file() {
                if let Some(fetcher) = &self.fetcher {
                    if let Some(parent) = shard_path.parent() {
                        fs::create_dir_all(parent).map_err(|e| {
                            Magi2Error::Io(format!(
                                "create shard dir {}: {e}",
                                parent.display()
                            ))
                        })?;
                    }
                    fetcher(shard_name, &shard_path)?;
                }
                if !shard_path.is_file() {
                    return Err(Magi2Error::Io(format!(
                        "missing safetensors shard {}",
                        shard_path.display()
                    )));
                }
            }
            let reader = SafetensorsFileReader::open(&shard_path)?;
            self.open_shards.insert(shard_name.to_owned(), reader);
        }
        Ok(self.open_shards.get(shard_name).expect("just inserted"))
    }

    pub fn tensor_info(&mut self, name: &str) -> Result<SafetensorsTensorInfo> {
        let shard = self
            .weight_map
            .get(name)
            .ok_or_else(|| Magi2Error::Convert(format!("tensor {name:?} missing from weight_map")))?
            .clone();
        let reader = self.ensure_shard_open(&shard)?;
        reader.tensor_info(name).cloned().ok_or_else(|| {
            Magi2Error::Convert(format!(
                "index maps {name:?} to shard {shard:?}, but shard does not contain it"
            ))
        })
    }

    pub fn read_raw_bytes(&mut self, name: &str) -> Result<Vec<u8>> {
        let shard = self
            .weight_map
            .get(name)
            .ok_or_else(|| Magi2Error::Convert(format!("tensor {name:?} missing from weight_map")))?
            .clone();
        let reader = self.ensure_shard_open(&shard)?;
        reader.read_raw_bytes(name)
    }

    pub fn read_slice_bytes(
        &mut self,
        name: &str,
        relative_offset: u64,
        byte_len: usize,
    ) -> Result<Vec<u8>> {
        let shard = self
            .weight_map
            .get(name)
            .ok_or_else(|| Magi2Error::Convert(format!("tensor {name:?} missing from weight_map")))?
            .clone();
        let reader = self.ensure_shard_open(&shard)?;
        reader.read_slice_bytes(name, relative_offset, byte_len)
    }

    pub fn read_f32(&mut self, name: &str) -> Result<Vec<f32>> {
        let shard = self
            .weight_map
            .get(name)
            .ok_or_else(|| Magi2Error::Convert(format!("tensor {name:?} missing from weight_map")))?
            .clone();
        let reader = self.ensure_shard_open(&shard)?;
        reader.read_f32(name)
    }

    pub fn read_comfy_quant(&mut self, name: &str) -> Result<Json> {
        let shard = self
            .weight_map
            .get(name)
            .ok_or_else(|| Magi2Error::Convert(format!("tensor {name:?} missing from weight_map")))?
            .clone();
        let reader = self.ensure_shard_open(&shard)?;
        reader.read_comfy_quant(name)
    }

    /// Close and drop the open file descriptor for `shard_name`.
    pub fn close_shard(&mut self, shard_name: &str) {
        self.open_shards.remove(shard_name);
    }

    /// Close `shard_name` and delete its backing `.safetensors` file from disk if present.
    pub fn close_and_delete_shard(&mut self, shard_name: &str) -> Result<bool> {
        self.open_shards.remove(shard_name);
        validate_shard_filename(shard_name)?;
        let path = self.root_dir.join(shard_name);
        if path.is_file() {
            fs::remove_file(&path).map_err(|e| {
                Magi2Error::Io(format!("delete source shard {}: {e}", path.display()))
            })?;
            Ok(true)
        } else {
            Ok(false)
        }
    }
}

fn validate_shard_filename(name: &str) -> Result<()> {
    if name.is_empty()
        || !name.ends_with(".safetensors")
        || name.contains('/')
        || name.contains('\\')
        || name.contains("..")
    {
        return Err(Magi2Error::Convert(format!(
            "invalid safetensors shard filename {name:?}"
        )));
    }
    Ok(())
}

fn find_safetensors_index(dir: &Path) -> Result<Option<PathBuf>> {
    for candidate in [
        "model.safetensors.index.json",
        "diffusion_pytorch_model.safetensors.index.json",
    ] {
        let p = dir.join(candidate);
        if p.is_file() {
            return Ok(Some(p));
        }
    }
    let mut found = Vec::new();
    for entry in fs::read_dir(dir)
        .map_err(|e| Magi2Error::Io(format!("read dir {}: {e}", dir.display())))?
    {
        let entry =
            entry.map_err(|e| Magi2Error::Io(format!("read dir entry {}: {e}", dir.display())))?;
        let p = entry.path();
        if p.is_file()
            && p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.ends_with(".safetensors.index.json"))
        {
            found.push(p);
        }
    }
    found.sort();
    Ok(found.into_iter().next())
}

// ============================================================================
// Pure Lossless NVFP4 Wire Transcoders & ConvRot-256 INT4 Encoder
// ============================================================================

/// Losslessly swap high-first nibbles (`mesmertech` / ComfyUI) to Cozy canonical low-first nibbles
/// (`(b >> 4) | ((b & 0x0f) << 4)` = `b.rotate_left(4)`).
#[inline]
pub fn transcode_nvfp4_high_to_low_nibbles(bytes: &mut [u8]) {
    for b in bytes.iter_mut() {
        *b = b.rotate_left(4);
    }
}

/// Losslessly untile ComfyUI / `mesmertech` `cublas_128x4` NVFP4 E4M3 scales for a 2D matrix
/// `[rows, cols]` (`cols % 16 == 0`) into Cozy canonical `row_major` `[rows, cols / 16]`.
///
/// Matches `cozytensors::format::decode::grid::ScaleLayout::Cublas128x4`,
/// `strassen::exec::graph::nvfp4_scale_at`, and `ComfyUI-MAGI2Wrapper/backend/unpack.py` verbatim.
pub fn untile_nvfp4_cublas_128x4(tiled: &[u8], rows: usize, cols: usize) -> Result<Vec<u8>> {
    if rows == 0 || cols == 0 || !cols.is_multiple_of(NVFP4_BLOCK_SIZE) {
        return Err(Magi2Error::Shape(format!(
            "untile_nvfp4_cublas_128x4 requires non-zero rows ({rows}) and cols ({cols}) multiple of 16"
        )));
    }
    let w = cols / NVFP4_BLOCK_SIZE;
    let padded_rows = rows.next_multiple_of(128);
    let padded_w = w.next_multiple_of(4);
    let expected_tiled = padded_rows * padded_w;
    if tiled.len() < expected_tiled {
        return Err(Magi2Error::Shape(format!(
            "cublas_128x4 tiled scales len {} < expected {expected_tiled} for [{rows}, {cols}]",
            tiled.len()
        )));
    }
    let tiles_per_row_group = padded_w / 4;
    let mut out = vec![0u8; rows * w];
    for r in 0..rows {
        let tile_row = (r / 128) * tiles_per_row_group;
        let intra_row = (r % 32) * 16 + ((r % 128) / 32) * 4;
        let dst_row = &mut out[r * w..(r + 1) * w];
        for (b, slot) in dst_row.iter_mut().enumerate() {
            let tile = tile_row + (b / 4);
            let src_idx = tile * 512 + intra_row + (b % 4);
            *slot = tiled[src_idx];
        }
    }
    Ok(out)
}

/// Inverse of [`untile_nvfp4_cublas_128x4`]: tile canonical `row_major` `[rows, cols / 16]` NVFP4
/// E4M3 scales into `cublas_128x4` (`[ceil128(rows), ceil4(cols/16)]`) order (exact match to
/// `strassen::exec::graph::nvfp4_scale_at`).
pub fn tile_nvfp4_cublas_128x4(row_major: &[u8], rows: usize, cols: usize) -> Result<Vec<u8>> {
    if rows == 0 || cols == 0 || !cols.is_multiple_of(NVFP4_BLOCK_SIZE) {
        return Err(Magi2Error::Shape(format!(
            "tile_nvfp4_cublas_128x4 requires non-zero rows ({rows}) and cols ({cols}) multiple of 16"
        )));
    }
    let w = cols / NVFP4_BLOCK_SIZE;
    if row_major.len() != rows * w {
        return Err(Magi2Error::Shape(format!(
            "row_major scales len {} != {} * {} for [{rows}, {cols}]",
            row_major.len(),
            rows,
            w
        )));
    }
    let padded_rows = rows.next_multiple_of(128);
    let padded_w = w.next_multiple_of(4);
    let tiles_per_row_group = padded_w / 4;
    let mut out = vec![0u8; padded_rows * padded_w];
    for r in 0..rows {
        let tile_row = (r / 128) * tiles_per_row_group;
        let intra_row = (r % 32) * 16 + ((r % 128) / 32) * 4;
        let src_row = &row_major[r * w..(r + 1) * w];
        for (b, &val) in src_row.iter().enumerate() {
            let tile = tile_row + (b / 4);
            let dst_idx = tile * 512 + intra_row + (b % 4);
            out[dst_idx] = val;
        }
    }
    Ok(out)
}

/// Unnormalized regular H256 (`kron_regular_h4` × 4), verbatim from
/// `crates/tensorfs-tools/src/format/encode/int8.rs`.
fn hadamard256_f64(block: &mut [f64; 256]) {
    for stride in [64, 16, 4, 1] {
        for group in block.chunks_exact_mut(stride * 4) {
            for offset in 0..stride {
                let [a, b, c, d] = [0, 1, 2, 3].map(|i| group[offset + i * stride]);
                for (i, value) in [a + b + c - d, a + b - c + d, a - b + c + d, b + c + d - a]
                    .into_iter()
                    .enumerate()
                {
                    group[offset + i * stride] = value;
                }
            }
        }
    }
}

/// Unnormalized regular H256 on `i32` for exact decoded quantization statistics.
fn hadamard256_i32(block: &mut [i32; 256]) {
    for stride in [64, 16, 4, 1] {
        for group in block.chunks_exact_mut(stride * 4) {
            for offset in 0..stride {
                let [a, b, c, d] = [0, 1, 2, 3].map(|i| group[offset + i * stride]);
                for (i, value) in [a + b + c - d, a + b - c + d, a - b + c + d, b + c + d - a]
                    .into_iter()
                    .enumerate()
                {
                    group[offset + i * stride] = value;
                }
            }
        }
    }
}

/// Pure-Rust deterministic ConvRot-256 symmetric signed INT4 encoder producing Cozy canonical
/// `int4.convrot` (`rotation="kron_regular_h4"`, `rotation_size=256`, low-nibble-first signed
/// 4-bit codes in `[-7, 7]` + per-row `F32` scale), matching `cozytensors::format::decode`
/// `INT4_CONVROT` verbatim.
pub fn quantize_int4_convrot256(
    values: &[f32],
    rows: usize,
    cols: usize,
) -> Result<(Vec<u8>, Vec<u8>, QuantizationStats)> {
    if rows == 0 || cols == 0 || !cols.is_multiple_of(CONVROT_BLOCK_SIZE as usize) {
        return Err(Magi2Error::Shape(format!(
            "int4.convrot requires non-zero rows ({rows}) and cols ({cols}) multiple of 256"
        )));
    }
    if values.len() != rows * cols {
        return Err(Magi2Error::Shape(format!(
            "int4.convrot values len {} != {rows} * {cols}",
            values.len()
        )));
    }
    let mut weight = Vec::with_capacity(rows * (cols / 2));
    let mut scale = Vec::with_capacity(rows * 4);
    let mut rotated = vec![0.0_f64; cols];
    let mut stats = QuantizationStats::default();

    for row in values.chunks_exact(cols) {
        for (dst, &v) in rotated.iter_mut().zip(row) {
            if !v.is_finite() {
                return Err(Magi2Error::Convert(
                    "int4.convrot encountered non-finite weight value".into(),
                ));
            }
            *dst = f64::from(v);
        }
        let mut amax = 0.0_f64;
        for blk in rotated.as_chunks_mut::<256>().0 {
            hadamard256_f64(blk);
            for v in blk.iter_mut() {
                *v /= 16.0;
                amax = amax.max(v.abs());
            }
        }
        let row_scale = (amax / 7.0).max(1e-12) as f32;
        scale.extend_from_slice(&row_scale.to_le_bytes());

        let mut row_codes = [0i8; 256];
        for (rot_blk, src_blk) in rotated
            .as_chunks::<256>()
            .0
            .iter()
            .zip(row.as_chunks::<256>().0)
        {
            for (dst_q, &rv) in row_codes.iter_mut().zip(rot_blk) {
                let scaled = (rv / f64::from(row_scale)).round_ties_even();
                stats.saturated += u64::from(scaled.abs() > 7.0);
                *dst_q = scaled.clamp(-7.0, 7.0) as i8;
            }
            for pair in row_codes.as_chunks::<2>().0 {
                let lo = (pair[0] as u8) & 0x0f;
                let hi = (pair[1] as u8) & 0x0f;
                weight.push(lo | (hi << 4));
            }
            let mut sums = row_codes.map(i32::from);
            hadamard256_i32(&mut sums);
            for (sum, &orig) in sums.into_iter().zip(src_blk) {
                stats.add(orig, f64::from(sum) * f64::from(row_scale) / 16.0);
            }
        }
    }

    Ok((weight, scale, stats))
}

// ============================================================================
// Paired-Slab Sizing, Canonical Naming & Group ID Helpers
// ============================================================================

/// Canonical `cozytensors/2` `group_id` for a paired routed MoE slab `(layer, head, slab_idx)`.
///
/// Group namespace:
/// - `0` (`GroupKind::PinnedShared`): `pre_adapter.*` and `post_adapter.*`
/// - `1..=num_layers` (`GroupKind::StreamedBlock { index: layer }`): non-routed weights of layer `L`
/// - `num_layers + 1 + ((moe_layer_ordinal * num_heads + head) * slabs_per_head + slab_idx)`:
///   paired routed expert slab `(W_gate_up, W_down, scales)` (`GroupKind::StreamedBlock`).
#[inline]
pub fn routed_slab_group_id(
    num_layers: usize,
    moe_layer_ordinal: usize,
    num_heads: usize,
    slabs_per_head: usize,
    head: usize,
    slab_idx: usize,
) -> u32 {
    let base = (num_layers as u32) + 1;
    let offset = (moe_layer_ordinal * num_heads + head) * slabs_per_head + slab_idx;
    base + (offset as u32)
}

/// Canonical `cozytensors/2` tensor key for a paired slab's stacked `W_gate_up` matrix.
pub fn slab_gate_up_key(
    layer: usize,
    head: usize,
    expert_start: usize,
    expert_end: usize,
) -> String {
    format!(
        "block.layers.{layer}.mlp.moe_mlp.slabs.h{head}.e{expert_start}_{expert_end}.W_gate_up"
    )
}

/// Canonical `cozytensors/2` tensor key for a paired slab's stacked `W_down` matrix.
pub fn slab_down_key(layer: usize, head: usize, expert_start: usize, expert_end: usize) -> String {
    format!("block.layers.{layer}.mlp.moe_mlp.slabs.h{head}.e{expert_start}_{expert_end}.W_down")
}

/// Exact 4 KiB-aligned byte footprint of one paired routed slab holding `expert_count` experts
/// (`W_gate_up [expert_count, 2*d_exp, d_head]` + `W_down [expert_count, d_head, d_exp]` + scales,
/// with 256B intra-slab part alignment and trailing 4 KiB alignment).
pub fn paired_slab_aligned_bytes(
    expert_count: usize,
    d_head: usize,
    d_exp: usize,
    target: Magi2QuantTarget,
) -> Result<u64> {
    let enc_gu = effective_encoding_for_cols(d_head, target);
    let enc_dn = effective_encoding_for_cols(d_exp, target);
    let gu_shape = [expert_count as u64, (2 * d_exp) as u64, d_head as u64];
    let dn_shape = [expert_count as u64, d_head as u64, d_exp as u64];
    let gu_parts = planned_parts_for_encoding(&Dtype::BF16, &gu_shape, enc_gu.as_ref())?;
    let dn_parts = planned_parts_for_encoding(&Dtype::BF16, &dn_shape, enc_dn.as_ref())?;

    let mut cur = 0u64;
    for (_, _, _, len) in gu_parts.into_iter().chain(dn_parts) {
        if len == 0 {
            continue;
        }
        cur = cur.next_multiple_of(SLAB_ALIGN);
        cur = cur
            .checked_add(len)
            .ok_or_else(|| Magi2Error::Convert("paired slab byte length overflows u64".into()))?;
    }
    cur.checked_next_multiple_of(ALIGN)
        .ok_or_else(|| Magi2Error::Convert("paired slab 4 KiB aligned size overflows u64".into()))
}

/// Choose the largest clean `experts_per_slab` (`1..=num_experts`) whose paired slab byte size fits
/// within `max_slab_bytes` (`<= 64 MiB`), preferring divisors of `num_experts`.
pub fn choose_experts_per_slab(
    num_experts: usize,
    d_head: usize,
    d_exp: usize,
    target: Magi2QuantTarget,
    max_slab_bytes: u64,
    override_count: Option<usize>,
) -> Result<usize> {
    if num_experts == 0 {
        return Err(Magi2Error::Config("num_experts must be > 0".into()));
    }
    if max_slab_bytes < ALIGN || !max_slab_bytes.is_multiple_of(ALIGN) || max_slab_bytes > MAGI2_MAX_CHUNK_BYTES {
        return Err(Magi2Error::Config(format!(
            "max_slab_bytes ({max_slab_bytes}) must be 4 KiB-aligned in {ALIGN}..={MAGI2_MAX_CHUNK_BYTES}"
        )));
    }
    if let Some(req) = override_count {
        if req == 0 || req > num_experts {
            return Err(Magi2Error::Config(format!(
                "experts_per_slab override ({req}) must be in 1..={num_experts}"
            )));
        }
        let bytes = paired_slab_aligned_bytes(req, d_head, d_exp, target)?;
        if bytes > max_slab_bytes {
            return Err(Magi2Error::Config(format!(
                "experts_per_slab={req} needs {bytes} bytes, exceeding max_slab_bytes={max_slab_bytes}"
            )));
        }
        return Ok(req);
    }
    for candidate in (1..=num_experts).rev() {
        if num_experts.is_multiple_of(candidate)
            && paired_slab_aligned_bytes(candidate, d_head, d_exp, target)? <= max_slab_bytes
        {
            return Ok(candidate);
        }
    }
    for candidate in (1..=num_experts).rev() {
        if paired_slab_aligned_bytes(candidate, d_head, d_exp, target)? <= max_slab_bytes {
            return Ok(candidate);
        }
    }
    Err(Magi2Error::Config(format!(
        "even 1 routed expert (d_head={d_head}, d_exp={d_exp}, target={target:?}) exceeds max_slab_bytes={max_slab_bytes}"
    )))
}

// ============================================================================
// Streaming `cozytensors/2` Conversion Planner & Executor
// ============================================================================

#[derive(Debug, Clone)]
struct SourceTensorSpec {
    dtype: Dtype,
    shape: Vec<u64>,
}

#[derive(Debug, Clone)]
enum NonRoutedSource {
    /// Plain tensor copied verbatim from a single source safetensors key.
    PlainCopy { key: String },
    /// Plain BF16/F16/F32 matrix quantized on-the-fly to `target`.
    QuantizeFromFloat { key: String, source_dtype: Dtype },
    /// Pre-quantized `mesmertech` 2D tensor family (`weight` + quantization aux tensors).
    MesmertechQuantized {
        source_format: Magi2SourceFormat,
        weight_key: String,
        aux_keys: Vec<String>,
    },
}

#[derive(Debug, Clone)]
struct PlannedNonRoutedTensor {
    output_key: String,
    logical_dtype: Dtype,
    logical_shape: Vec<u64>,
    encoding: Option<Encoding>,
    /// Planned stored parts: `(role, dtype, shape, location)`.
    parts: Vec<(String, Dtype, Vec<u64>, Location)>,
    source: NonRoutedSource,
    /// All safetensors source keys read when producing this tensor (for shard ref-counting).
    source_keys: Vec<String>,
}

#[derive(Debug, Clone)]
struct PlannedRoutedSlab {
    layer: usize,
    head: usize,
    expert_start: usize,
    expert_count: usize,
    group_id: u32,
    gate_up_key: String,
    gate_up_shape: Vec<u64>,
    gate_up_encoding: Option<Encoding>,
    gate_up_parts: Vec<(String, Dtype, Vec<u64>, Location)>,
    down_key: String,
    down_shape: Vec<u64>,
    down_encoding: Option<Encoding>,
    down_parts: Vec<(String, Dtype, Vec<u64>, Location)>,
    /// Source keys read when producing this slab (for shard ref-counting).
    source_keys: Vec<String>,
}

#[derive(Debug, Clone)]
enum PlannedGroupWork {
    NonRouted {
        group_id: u32,
        kind: GroupKind,
        first_chunk: usize,
        last_chunk: usize,
        aligned_bytes: u64,
        tensors: Vec<PlannedNonRoutedTensor>,
    },
    RoutedSlab {
        slab: PlannedRoutedSlab,
        first_chunk: usize,
        last_chunk: usize,
        aligned_bytes: u64,
    },
}

/// Convert a MAGI-2 HuggingFace safetensors checkpoint (Preview 114B BF16, Refiner 7B BF16, or
/// BYO Flagship 482B NVFP4 / W4A8 / INT4 / INT8 / BF16) into a streaming-ready portable
/// `cozytensors/2` file with 4 KiB-aligned `<= 64 MiB` paired routed-expert slabs.
///
/// Enforces [`verify_variant_license_gate`] before reading or writing any bytes.
pub fn convert_magi2_checkpoint(
    source_path: impl AsRef<Path>,
    output_path: impl AsRef<Path>,
    mut options: Magi2ConvertOptions,
) -> Result<Magi2ConvertReport> {
    options.config.validate()?;
    verify_variant_license_gate(options.config.variant, options.attestation.as_ref())?;

    let source_path = source_path.as_ref();
    let output_path = output_path.as_ref();
    let fetcher = options.shard_fetcher.take();

    let mut reader = match fetcher {
        Some(f) => ShardedSafetensorsReader::open_with_fetcher(source_path, None, f)?,
        None => ShardedSafetensorsReader::open(source_path)?,
    };

    // 1. Discover source format and tensor shapes (local headers when present, else deterministic
    //    config prediction for lazy remote shard-by-shard fetching).
    let (source_format, specs, comfy_formats) =
        inspect_or_predict_source(&mut reader, &options.config, options.source_format)?;

    // 2. Plan groups, chunk lengths, exact intra-chunk offsets, and shard consumer ref-counts.
    let (planned_groups, planned_chunk_lens, experts_per_slab, bf16_fallback_keys) =
        plan_conversion(
            &reader,
            &options.config,
            source_format,
            options.quant_target,
            options.rest_target,
            options.max_slab_bytes,
            options.experts_per_slab,
            &specs,
            &comfy_formats,
        )?;

    // 3. Build placeholder `Header::new_v2` with zeroed 32-byte SHA-256 digests to determine the
    //    exact CBOR byte length (invariant to actual SHA-256 values because CBOR encodes every
    //    `ObjectRef::sha256` as a fixed 32-byte byte string).
    let placeholder_chunks: Vec<ObjectRef> = planned_chunk_lens
        .iter()
        .enumerate()
        .map(|(i, &len)| ObjectRef::new(format!("{i:064x}"), len))
        .collect::<cozytensors::format::Result<Vec<_>>>()
        .map_err(|e| Magi2Error::Convert(format!("placeholder chunk refs: {e}")))?;
    let placeholder_header = build_v2_header(
        &options.config,
        options.quant_target,
        options.rest_target,
        source_format,
        experts_per_slab,
        placeholder_chunks,
        &planned_groups,
    )?;
    let placeholder_cbor = placeholder_header
        .to_cbor()
        .map_err(|e| Magi2Error::Convert(format!("serialize placeholder v2 header: {e}")))?;
    let header_len = placeholder_cbor.len() as u64;
    let (chunk_layout, total_file_len) = cozytensors_file_layout(&placeholder_header, header_len)
        .map_err(|e| Magi2Error::Convert(format!("compute portable file layout: {e}")))?;
    let chunk_file_offsets: Vec<u64> = chunk_layout.iter().map(|(off, _)| *off).collect();
    let header_padded_len = header_len.next_multiple_of(ALIGN);

    // 4. Count remaining consumer references per source shard, to close each after its last one.
    let mut shard_remaining_refs: BTreeMap<String, usize> = BTreeMap::new();
    for group in &planned_groups {
        match group {
            PlannedGroupWork::NonRouted { tensors, .. } => {
                for t in tensors {
                    for shard in unique_shards_for_keys(&reader, &t.source_keys) {
                        *shard_remaining_refs.entry(shard).or_insert(0) += 1;
                    }
                }
            }
            PlannedGroupWork::RoutedSlab { slab, .. } => {
                for shard in unique_shards_for_keys(&reader, &slab.source_keys) {
                    *shard_remaining_refs.entry(shard).or_insert(0) += 1;
                }
            }
        }
    }

    // 5. Create staging file beside `output_path` (same filesystem for atomic rename, never in
    //    shared system temp dir) and stream-write every group in-place.
    if let Some(parent) = output_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)
            .map_err(|e| Magi2Error::Io(format!("create output dir {}: {e}", parent.display())))?;
    }
    let staging_path = staging_path_for(output_path);
    let write_result: Result<(Vec<ObjectRef>, QuantizationStats)> = (|| {
        let mut out_file = OpenOptions::new()
            .create(true)
            .truncate(true)
            .write(true)
            .open(&staging_path)
            .map_err(|e| {
                Magi2Error::Io(format!("create staging file {}: {e}", staging_path.display()))
            })?;

        // Reserve exact 4 KiB-aligned header prefix with zero bytes.
        write_zeros(&mut out_file, header_padded_len)?;

        let mut real_chunks: Vec<Option<ObjectRef>> = vec![None; planned_chunk_lens.len()];
        let mut total_stats = QuantizationStats::default();

        for group in &planned_groups {
            match group {
                PlannedGroupWork::NonRouted {
                    first_chunk,
                    last_chunk,
                    tensors,
                    ..
                } => {
                    let mut stream = ChunkStreamWriter::open(
                        &mut out_file,
                        *first_chunk,
                        *last_chunk,
                        &planned_chunk_lens,
                        &chunk_file_offsets,
                    )?;
                    for tensor in tensors {
                        let (part_bytes, maybe_stats) = produce_non_routed_tensor(
                            &mut reader,
                            tensor,
                            options.rest_target,
                        )?;
                        if let Some(st) = maybe_stats {
                            total_stats.merge(&st);
                        }
                        if part_bytes.len() != tensor.parts.len() {
                            return Err(Magi2Error::Convert(format!(
                                "tensor {:?}: produced {} parts, planned {}",
                                tensor.output_key,
                                part_bytes.len(),
                                tensor.parts.len()
                            )));
                        }
                        for (bytes, (role, _, _, loc)) in part_bytes.iter().zip(&tensor.parts) {
                            if bytes.len() as u64 != loc.length {
                                return Err(Magi2Error::Convert(format!(
                                    "tensor {:?} part {role:?}: produced {} bytes, planned {}",
                                    tensor.output_key,
                                    bytes.len(),
                                    loc.length
                                )));
                            }
                            stream.write_part(loc, bytes)?;
                        }
                        release_source_shards(
                            &mut reader,
                            &tensor.source_keys,
                            &mut shard_remaining_refs,
                        );
                    }
                    stream.finish(&mut real_chunks)?;
                }
                PlannedGroupWork::RoutedSlab {
                    slab,
                    first_chunk,
                    last_chunk,
                    ..
                } => {
                    let mut stream = ChunkStreamWriter::open(
                        &mut out_file,
                        *first_chunk,
                        *last_chunk,
                        &planned_chunk_lens,
                        &chunk_file_offsets,
                    )?;
                    let (gu_bytes, dn_bytes, maybe_stats) = produce_routed_slab(
                        &mut reader,
                        &options.config,
                        source_format,
                        options.quant_target,
                        slab,
                    )?;
                    if let Some(st) = maybe_stats {
                        total_stats.merge(&st);
                    }
                    if gu_bytes.len() != slab.gate_up_parts.len() {
                        return Err(Magi2Error::Convert(format!(
                            "slab {:?}: produced {} gate_up parts, planned {}",
                            slab.gate_up_key,
                            gu_bytes.len(),
                            slab.gate_up_parts.len()
                        )));
                    }
                    for (bytes, (role, _, _, loc)) in gu_bytes.iter().zip(&slab.gate_up_parts) {
                        if bytes.len() as u64 != loc.length {
                            return Err(Magi2Error::Convert(format!(
                                "slab {:?} part {role:?}: produced {} bytes, planned {}",
                                slab.gate_up_key,
                                bytes.len(),
                                loc.length
                            )));
                        }
                        stream.write_part(loc, bytes)?;
                    }
                    if dn_bytes.len() != slab.down_parts.len() {
                        return Err(Magi2Error::Convert(format!(
                            "slab {:?}: produced {} down parts, planned {}",
                            slab.down_key,
                            dn_bytes.len(),
                            slab.down_parts.len()
                        )));
                    }
                    for (bytes, (role, _, _, loc)) in dn_bytes.iter().zip(&slab.down_parts) {
                        if bytes.len() as u64 != loc.length {
                            return Err(Magi2Error::Convert(format!(
                                "slab {:?} part {role:?}: produced {} bytes, planned {}",
                                slab.down_key,
                                bytes.len(),
                                loc.length
                            )));
                        }
                        stream.write_part(loc, bytes)?;
                    }
                    stream.finish(&mut real_chunks)?;
                    release_source_shards(
                        &mut reader,
                        &slab.source_keys,
                        &mut shard_remaining_refs,
                    );
                }
            }
        }

        let finalized_chunks: Vec<ObjectRef> = real_chunks
            .into_iter()
            .enumerate()
            .map(|(i, opt)| {
                opt.ok_or_else(|| {
                    Magi2Error::Convert(format!("internal error: chunk {i} was never finalized"))
                })
            })
            .collect::<Result<Vec<_>>>()?;

        // Build final validated `cozytensors/2` header with real chunk SHA-256 digests.
        let final_header = build_v2_header(
            &options.config,
            options.quant_target,
            options.rest_target,
            source_format,
            experts_per_slab,
            finalized_chunks.clone(),
            &planned_groups,
        )?;
        let final_cbor = final_header
            .to_cbor()
            .map_err(|e| Magi2Error::Convert(format!("serialize final v2 header: {e}")))?;
        if final_cbor.len() as u64 != header_len {
            return Err(Magi2Error::Convert(format!(
                "internal error: final CBOR header length {} != planned {header_len}",
                final_cbor.len()
            )));
        }

        // Write finalized CBOR header at byte 0 + zero pad up to `header_padded_len`.
        out_file
            .seek(SeekFrom::Start(0))
            .map_err(|e| Magi2Error::Io(format!("seek header {}: {e}", staging_path.display())))?;
        out_file.write_all(&final_cbor).map_err(|e| {
            Magi2Error::Io(format!("write final header {}: {e}", staging_path.display()))
        })?;
        let pad = header_padded_len - header_len;
        if pad > 0 {
            write_zeros(&mut out_file, pad)?;
        }
        out_file.sync_all().map_err(|e| {
            Magi2Error::Io(format!("sync staging file {}: {e}", staging_path.display()))
        })?;

        let actual_len = out_file
            .metadata()
            .map_err(|e| Magi2Error::Io(format!("stat staging file {}: {e}", staging_path.display())))?
            .len();
        if actual_len != total_file_len {
            return Err(Magi2Error::Convert(format!(
                "staging file size {actual_len} != planned portable layout {total_file_len}"
            )));
        }
        Ok((finalized_chunks, total_stats))
    })();

    let (finalized_chunks, total_stats) = match write_result {
        Ok(res) => res,
        Err(err) => {
            let _ = fs::remove_file(&staging_path);
            return Err(err);
        }
    };

    fs::rename(&staging_path, output_path).map_err(|e| {
        let _ = fs::remove_file(&staging_path);
        Magi2Error::Io(format!(
            "rename {} -> {}: {e}",
            staging_path.display(),
            output_path.display()
        ))
    })?;

    // Only now are the weights safe without their source.
    let mut deleted_source_shards = Vec::new();
    if options.delete_source_shards {
        let folder = output_path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
        platform::durable::sync_dir(folder).map_err(|e| Magi2Error::Io(format!("sync {}: {e}", folder.display())))?;
        for shard in reader.shard_names().to_vec() {
            if reader.close_and_delete_shard(&shard)? {
                deleted_source_shards.push(shard);
            }
        }
    }

    let mut non_routed_tensor_count = 0usize;
    let mut routed_slab_count = 0usize;
    for g in &planned_groups {
        match g {
            PlannedGroupWork::NonRouted { tensors, .. } => {
                non_routed_tensor_count += tensors.len();
            }
            PlannedGroupWork::RoutedSlab { .. } => {
                routed_slab_count += 1;
            }
        }
    }

    Ok(Magi2ConvertReport {
        variant: options.config.variant,
        arch: options.config.variant.arch().to_owned(),
        source_format,
        quant_target: options.quant_target,
        output_path: output_path.to_path_buf(),
        output_bytes: total_file_len,
        header_bytes: header_len,
        chunk_count: finalized_chunks.len(),
        non_routed_tensor_count,
        routed_slab_count,
        experts_per_slab,
        bf16_fallback_keys,
        deleted_source_shards,
        quantization_stats: Magi2QuantizationSummary::from_stats(&total_stats),
    })
}

fn staging_path_for(output_path: &Path) -> PathBuf {
    static STAGING_SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = STAGING_SEQ.fetch_add(1, AtomicOrdering::Relaxed);
    let dir = output_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let file_name = output_path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "magi2.cozytensors".to_owned());
    dir.join(format!(".{file_name}.{}.{seq}.staging", std::process::id()))
}

fn write_zeros(file: &mut File, mut count: u64) -> Result<()> {
    const BUF: [u8; 4096] = [0u8; 4096];
    while count > 0 {
        let n = (count as usize).min(BUF.len());
        file.write_all(&BUF[..n])
            .map_err(|e| Magi2Error::Io(format!("write zero padding: {e}")))?;
        count -= n as u64;
    }
    Ok(())
}

/// Streaming writer for one contiguous `cozytensors/2` group's chunk range `first_chunk..=last_chunk`.
struct ChunkStreamWriter<'a> {
    file: &'a mut File,
    first_chunk: usize,
    last_chunk: usize,
    planned_chunk_lens: &'a [u64],
    chunk_file_offsets: &'a [u64],
    cur_chunk: usize,
    cur_offset: u64,
    hasher: Sha256,
    finished: Vec<(usize, ObjectRef)>,
}

impl<'a> ChunkStreamWriter<'a> {
    fn open(
        file: &'a mut File,
        first_chunk: usize,
        last_chunk: usize,
        planned_chunk_lens: &'a [u64],
        chunk_file_offsets: &'a [u64],
    ) -> Result<Self> {
        file.seek(SeekFrom::Start(chunk_file_offsets[first_chunk]))
            .map_err(|e| Magi2Error::Io(format!("seek chunk {first_chunk}: {e}")))?;
        Ok(Self {
            file,
            first_chunk,
            last_chunk,
            planned_chunk_lens,
            chunk_file_offsets,
            cur_chunk: first_chunk,
            cur_offset: 0,
            hasher: Sha256::new(),
            finished: Vec::with_capacity(last_chunk - first_chunk + 1),
        })
    }

    fn write_zeros_hashed(&mut self, mut count: u64) -> Result<()> {
        const ZEROS: [u8; 4096] = [0u8; 4096];
        while count > 0 {
            let n = (count as usize).min(ZEROS.len());
            self.file
                .write_all(&ZEROS[..n])
                .map_err(|e| Magi2Error::Io(format!("write chunk padding: {e}")))?;
            self.hasher.update(&ZEROS[..n]);
            self.cur_offset += n as u64;
            count -= n as u64;
        }
        Ok(())
    }

    fn seal_current_chunk(&mut self) -> Result<()> {
        let target_len = self.planned_chunk_lens[self.cur_chunk];
        if self.cur_offset > target_len {
            return Err(Magi2Error::Convert(format!(
                "chunk {} overran planned length {} (at {})",
                self.cur_chunk, target_len, self.cur_offset
            )));
        }
        let pad = target_len - self.cur_offset;
        if pad > 0 {
            self.write_zeros_hashed(pad)?;
        }
        let hasher = std::mem::take(&mut self.hasher);
        let digest = sha256_hex(&hasher.finish());
        let obj = ObjectRef::new(digest, target_len)
            .map_err(|e| Magi2Error::Convert(format!("seal chunk {}: {e}", self.cur_chunk)))?;
        self.finished.push((self.cur_chunk, obj));
        Ok(())
    }

    fn advance_to_chunk(&mut self, target_chunk: usize) -> Result<()> {
        if target_chunk < self.cur_chunk || target_chunk > self.last_chunk {
            return Err(Magi2Error::Convert(format!(
                "target chunk {target_chunk} outside group range {}..={}",
                self.first_chunk, self.last_chunk
            )));
        }
        while self.cur_chunk < target_chunk {
            self.seal_current_chunk()?;
            self.cur_chunk += 1;
            self.cur_offset = 0;
            self.file
                .seek(SeekFrom::Start(self.chunk_file_offsets[self.cur_chunk]))
                .map_err(|e| Magi2Error::Io(format!("seek chunk {}: {e}", self.cur_chunk)))?;
        }
        Ok(())
    }

    fn write_part(&mut self, loc: &Location, data: &[u8]) -> Result<()> {
        if loc.length == 0 {
            return Ok(());
        }
        self.advance_to_chunk(loc.chunk as usize)?;
        if loc.offset < self.cur_offset {
            return Err(Magi2Error::Convert(format!(
                "non-monotonic part offset {} < {} in chunk {}",
                loc.offset, self.cur_offset, self.cur_chunk
            )));
        }
        let pad = loc.offset - self.cur_offset;
        if pad > 0 {
            self.write_zeros_hashed(pad)?;
        }

        let mut remaining = data;
        while !remaining.is_empty() {
            let chunk_cap = self.planned_chunk_lens[self.cur_chunk];
            let room = (chunk_cap - self.cur_offset) as usize;
            let take = remaining.len().min(room);
            let slice = &remaining[..take];
            self.file
                .write_all(slice)
                .map_err(|e| Magi2Error::Io(format!("write chunk {}: {e}", self.cur_chunk)))?;
            self.hasher.update(slice);
            self.cur_offset += take as u64;
            remaining = &remaining[take..];
            if !remaining.is_empty() {
                self.advance_to_chunk(self.cur_chunk + 1)?;
            }
        }
        Ok(())
    }

    fn finish(mut self, out: &mut [Option<ObjectRef>]) -> Result<()> {
        self.advance_to_chunk(self.last_chunk)?;
        self.seal_current_chunk()?;
        for (idx, obj) in self.finished {
            out[idx] = Some(obj);
        }
        Ok(())
    }
}

fn unique_shards_for_keys(reader: &ShardedSafetensorsReader, keys: &[String]) -> Vec<String> {
    let mut set = BTreeSet::new();
    for k in keys {
        if let Some(s) = reader.shard_for(k) {
            set.insert(s.to_owned());
        }
    }
    set.into_iter().collect()
}

/// Closes the source shards that nothing needs any more.
fn release_source_shards(
    reader: &mut ShardedSafetensorsReader,
    keys: &[String],
    remaining_refs: &mut BTreeMap<String, usize>,
) {
    for shard in unique_shards_for_keys(reader, keys) {
        if let Some(cnt) = remaining_refs.get_mut(&shard) {
            *cnt = cnt.saturating_sub(1);
            if *cnt == 0 {
                reader.close_shard(&shard);
            }
        }
    }
}

// ============================================================================
// Source Inspection, Deterministic Prediction & Conversion Planning
// ============================================================================

fn inspect_or_predict_source(
    reader: &mut ShardedSafetensorsReader,
    config: &Magi2Config,
    explicit_format: Option<Magi2SourceFormat>,
) -> Result<(
    Magi2SourceFormat,
    BTreeMap<String, SourceTensorSpec>,
    BTreeMap<String, Magi2SourceFormat>,
)> {
    let mut specs = BTreeMap::new();
    let mut comfy_formats = BTreeMap::new();

    if reader.all_shards_present_locally() {
        // Inspect every local shard's tiny JSON header (never reads weight payloads) and close
        // each shard right after reading its header so FD count stays O(1).
        let shard_names: Vec<String> = reader.shard_names().to_vec();
        for shard in &shard_names {
            // The index decides: a shard may hold tensors that another file replaces.
            let names: Vec<String> =
                reader.weight_map().iter().filter(|(_, s)| *s == shard).map(|(n, _)| n.clone()).collect();
            let comfy_keys: Vec<String> = {
                let sf = reader.ensure_shard_open(shard)?;
                let mut cq = Vec::new();
                for name in names.iter().map(String::as_str) {
                    if let Some(info) = sf.tensor_info(name) {
                        specs.insert(
                            name.to_owned(),
                            SourceTensorSpec {
                                dtype: info.dtype.clone(),
                                shape: info.shape.clone(),
                            },
                        );
                    }
                    if name.ends_with(".comfy_quant") {
                        cq.push(name.to_owned());
                    }
                }
                cq
            };
            for cq_key in comfy_keys {
                let json = reader.read_comfy_quant(&cq_key)?;
                if let Some(gs) = json.get("convrot_groupsize").and_then(Json::as_u64)
                    && gs != CONVROT_BLOCK_SIZE
                {
                    return Err(Magi2Error::Convert(format!(
                        "comfy_quant {cq_key:?} has unsupported convrot_groupsize={gs} (expected 256)"
                    )));
                }
                let fmt = Magi2SourceFormat::from_comfy_json(&json)?;
                let prefix = cq_key
                    .strip_suffix(".comfy_quant")
                    .expect("checked suffix")
                    .to_owned();
                comfy_formats.insert(prefix, fmt);
            }
            reader.close_shard(shard);
        }

        let detected = match explicit_format {
            Some(fmt) => fmt,
            None => infer_source_format_from_map(reader.weight_map(), &specs, &comfy_formats),
        };
        return Ok((detected, specs, comfy_formats));
    }

    // Lazy remote shard-by-shard mode: shards are not yet downloaded locally. Infer source format
    // from `index.json` keys (or `explicit_format`) and predict exact tensor shapes from `config`
    // without downloading a single shard during planning.
    let detected = match explicit_format {
        Some(fmt) => fmt,
        None => infer_source_format_from_keys(reader.weight_map())?,
    };
    let all_keys: Vec<String> = reader.tensor_names().map(str::to_owned).collect();
    for key in &all_keys {
        if let Some(prefix) = key.strip_suffix(".comfy_quant") {
            comfy_formats.insert(prefix.to_owned(), detected);
            specs.insert(
                key.clone(),
                SourceTensorSpec {
                    dtype: Dtype::U8,
                    shape: vec![0],
                },
            );
            continue;
        }
        let spec = predict_magi2_tensor_spec(key, config, detected)?;
        specs.insert(key.clone(), spec);
    }
    Ok((detected, specs, comfy_formats))
}

fn infer_source_format_from_map(
    weight_map: &BTreeMap<String, String>,
    specs: &BTreeMap<String, SourceTensorSpec>,
    comfy_formats: &BTreeMap<String, Magi2SourceFormat>,
) -> Magi2SourceFormat {
    // Prefer routed MoE expert format when non-routed layers are kept BF16 (e.g.
    // `colinb83/MAGI-2-preview-NVFP4` where experts are `nvfp4` and attention/adapters are `bf16`).
    if let Some(&fmt) = comfy_formats
        .iter()
        .find(|(k, v)| k.contains(".moe_mlp.") && **v != Magi2SourceFormat::Bf16)
        .map(|(_, v)| v)
    {
        return fmt;
    }
    if let Some(&fmt) = comfy_formats
        .values()
        .find(|&&v| v != Magi2SourceFormat::Bf16)
    {
        return fmt;
    }
    if weight_map.keys().any(|k| k.ends_with(".weight_scale_2")) {
        return Magi2SourceFormat::MesmertechNvFp4;
    }
    if weight_map.keys().any(|k| k.ends_with(".weight_s_rel")) {
        return Magi2SourceFormat::MesmertechW4a8ConvRot;
    }
    // Unrotated INT8 checkpoints (`appmana/MAGI-2-preview-int8`) store `Dtype::I8` `*.weight`
    // alongside `*.weight_scale` without ConvRot `.comfy_quant` tags.
    let has_plain_int8 = specs.iter().any(|(k, s)| {
        s.dtype == Dtype::I8
            && k.strip_suffix(".weight")
                .is_some_and(|p| weight_map.contains_key(&format!("{p}.weight_scale")))
    });
    if has_plain_int8 {
        return Magi2SourceFormat::PlainInt8;
    }
    Magi2SourceFormat::Bf16
}

fn infer_source_format_from_keys(
    weight_map: &BTreeMap<String, String>,
) -> Result<Magi2SourceFormat> {
    if weight_map.keys().any(|k| k.ends_with(".weight_scale_2")) {
        return Ok(Magi2SourceFormat::MesmertechNvFp4);
    }
    if weight_map.keys().any(|k| k.ends_with(".weight_s_rel")) {
        return Ok(Magi2SourceFormat::MesmertechW4a8ConvRot);
    }
    if weight_map.keys().any(|k| k.ends_with(".comfy_quant")) {
        return Err(Magi2Error::Convert(
            "ambiguous remote mesmertech checkpoint with .comfy_quant (could be INT4-ConvRot or \
             INT8-ConvRot); pass Magi2ConvertOptions.source_format explicitly"
                .into(),
        ));
    }
    Ok(Magi2SourceFormat::Bf16)
}

/// Deterministic upstream MAGI-2 tensor shape & dtype predictor used during lazy remote
/// shard-by-shard planning (when shards have not been downloaded yet).
fn predict_magi2_tensor_spec(
    key: &str,
    cfg: &Magi2Config,
    source_format: Magi2SourceFormat,
) -> Result<SourceTensorSpec> {
    let c = cfg.hidden_size as u64;
    let d = cfg.head_dim as u64;
    let hq = cfg.num_heads_q as u64;
    let hkv = cfg.num_heads_kv as u64;
    let q_size = hq * d;
    let kv_size = hkv * d;
    let n = cfg.mhc.num_stream as u64;
    let width = c * n;
    let m_all = NUM_MODALITY as u64;

    // Pre/Post Adapters
    match key {
        "pre_adapter.video_embedder.weight" => {
            return Ok(SourceTensorSpec {
                dtype: Dtype::F32,
                shape: vec![width, cfg.video_in_channels as u64],
            });
        }
        "pre_adapter.video_embedder.bias"
        | "pre_adapter.audio_embedder.bias"
        | "pre_adapter.text_embedder.bias"
        | "post_adapter.final_norm_video.weight"
        | "post_adapter.final_norm_audio.weight" => {
            return Ok(SourceTensorSpec {
                dtype: Dtype::F32,
                shape: vec![width],
            });
        }
        "pre_adapter.audio_embedder.weight" => {
            return Ok(SourceTensorSpec {
                dtype: Dtype::F32,
                shape: vec![width, cfg.audio_in_channels as u64],
            });
        }
        "pre_adapter.text_embedder.weight" => {
            return Ok(SourceTensorSpec {
                dtype: Dtype::F32,
                shape: vec![width, cfg.text_in_channels as u64],
            });
        }
        "pre_adapter.rope.bands" => {
            return Ok(SourceTensorSpec {
                dtype: Dtype::F32,
                shape: vec![cfg.rope_num_bands() as u64],
            });
        }
        "post_adapter.final_linear_video.weight" => {
            return Ok(SourceTensorSpec {
                dtype: Dtype::F32,
                shape: vec![cfg.video_in_channels as u64, width],
            });
        }
        "post_adapter.final_linear_audio.weight" => {
            return Ok(SourceTensorSpec {
                dtype: Dtype::F32,
                shape: vec![cfg.audio_in_channels as u64, width],
            });
        }
        _ => {}
    }

    let Some((layer_idx, rest)) = parse_layer_key(key) else {
        return Err(Magi2Error::Convert(format!(
            "cannot predict shape for unrecognized remote key {key:?}"
        )));
    };
    let m = if cfg.is_mm_layer(layer_idx) { m_all } else { 1 };
    let hc_out = 2 * n + n * n;

    // Non-quantized F32 / BF16 layer tensors
    match rest {
        "attention.pre_norm.weight" => {
            return Ok(SourceTensorSpec {
                dtype: Dtype::F32,
                shape: vec![m * c],
            });
        }
        "attention.q_norm.weight" | "attention.k_norm.weight" => {
            return Ok(SourceTensorSpec {
                dtype: Dtype::F32,
                shape: vec![m * d],
            });
        }
        "attention.sinks" => {
            let shape = if cfg.variant == Magi2Variant::Flagship482B {
                vec![hq]
            } else {
                vec![cfg.sink_token_num.max(1) as u64, hq]
            };
            return Ok(SourceTensorSpec {
                dtype: Dtype::F32,
                shape,
            });
        }
        "attention.linear_g.weight" => {
            let dtype = if cfg.variant == Magi2Variant::Flagship482B {
                Dtype::F32
            } else {
                Dtype::BF16
            };
            return Ok(SourceTensorSpec {
                dtype,
                shape: vec![m * hq, c],
            });
        }
        "mhc_attn.bias" | "mhc_mlp.bias" => {
            return Ok(SourceTensorSpec {
                dtype: Dtype::F32,
                shape: vec![hc_out],
            });
        }
        "mhc_attn.proj.weight" | "mhc_mlp.proj.weight" => {
            return Ok(SourceTensorSpec {
                dtype: Dtype::F32,
                shape: vec![m * hc_out, width],
            });
        }
        "mhc_alpha_pre_attn"
        | "mhc_alpha_post_attn"
        | "mhc_alpha_res_attn"
        | "mhc_alpha_pre_mlp"
        | "mhc_alpha_post_mlp"
        | "mhc_alpha_res_mlp" => {
            return Ok(SourceTensorSpec {
                dtype: Dtype::F32,
                shape: vec![1],
            });
        }
        "mhc_bias_pre_attn"
        | "mhc_bias_post_attn"
        | "mhc_bias_pre_mlp"
        | "mhc_bias_post_mlp" => {
            return Ok(SourceTensorSpec {
                dtype: Dtype::F32,
                shape: vec![n],
            });
        }
        "mhc_bias_res_attn" | "mhc_bias_res_mlp" => {
            return Ok(SourceTensorSpec {
                dtype: Dtype::F32,
                shape: vec![n, n],
            });
        }
        "mhc_norm.weight" => {
            return Ok(SourceTensorSpec {
                dtype: Dtype::F32,
                shape: vec![m * width],
            });
        }
        "mhc_phi_fused_attn" | "mhc_phi_fused_mlp" => {
            return Ok(SourceTensorSpec {
                dtype: Dtype::F32,
                shape: vec![width, hc_out],
            });
        }
        "mlp.pre_norm.weight" => {
            let norm_m = if cfg.is_moe_layer(layer_idx) { m_all } else { m };
            return Ok(SourceTensorSpec {
                dtype: Dtype::F32,
                shape: vec![norm_m * c],
            });
        }
        _ => {}
    }

    // MoE router & expert tensors
    if let Some(moe) = cfg.moe.as_ref().filter(|_| cfg.is_moe_layer(layer_idx)) {
        let total_e = (moe.num_heads * moe.num_experts) as u64;
        let d_head = moe.head_dim(cfg.hidden_size) as u64;
        let d_exp = moe.expert_intermediate_size as u64;
        match rest {
            "mlp.moe_mlp.router.weight" | "mlp.moe_mlp.gate" => {
                return Ok(SourceTensorSpec {
                    dtype: Dtype::F32,
                    shape: vec![total_e, d_head],
                });
            }
            "mlp.moe_mlp.router.expert_bias" | "mlp.moe_mlp.router.expert_bias_ema" => {
                return Ok(SourceTensorSpec {
                    dtype: Dtype::F32,
                    shape: vec![total_e],
                });
            }
            "mlp.moe_mlp.W_gate" | "mlp.moe_mlp.W_up" => {
                return Ok(SourceTensorSpec {
                    dtype: Dtype::BF16,
                    shape: vec![total_e, d_head, d_exp],
                });
            }
            "mlp.moe_mlp.W_down" if source_format == Magi2SourceFormat::Bf16 => {
                let shape = match moe.expert_layout {
                    MoeExpertLayout::SeparateGateUp => vec![total_e, d_exp, d_head],
                    MoeExpertLayout::PackedGateUp => vec![total_e, d_head, d_exp],
                };
                return Ok(SourceTensorSpec {
                    dtype: Dtype::BF16,
                    shape,
                });
            }
            "mlp.moe_mlp.W_gate_up" if source_format == Magi2SourceFormat::Bf16 => {
                return Ok(SourceTensorSpec {
                    dtype: Dtype::BF16,
                    shape: vec![total_e, 2 * d_exp, d_head],
                });
            }
            _ => {}
        }
        if let Some(suffix) = rest.strip_prefix("mlp.moe_mlp.W_gate_up.") {
            return predict_quantized_part_spec(
                &[total_e, 2 * d_exp, d_head],
                suffix,
                source_format,
            );
        }
        if let Some(suffix) = rest.strip_prefix("mlp.moe_mlp.W_down.") {
            return predict_quantized_part_spec(&[total_e, d_head, d_exp], suffix, source_format);
        }
    }

    // Quantizable 2D projection tensors (either BF16 `.weight` or mesmertech quantized parts)
    let linear_logical: Option<(&str, [u64; 2])> = if rest.starts_with("attention.linear_qkv.") {
        Some(("attention.linear_qkv.", [m * (q_size + 2 * kv_size), c]))
    } else if rest.starts_with("attention.linear_proj.") {
        Some(("attention.linear_proj.", [m * c, q_size]))
    } else if rest.starts_with("mlp.gate_up_proj.") {
        Some(("mlp.gate_up_proj.", [m * 2 * (cfg.intermediate_size as u64), c]))
    } else if rest.starts_with("mlp.up_gate_proj.") {
        Some(("mlp.up_gate_proj.", [m * 2 * (cfg.intermediate_size as u64), c]))
    } else if rest.starts_with("mlp.down_proj.") {
        Some(("mlp.down_proj.", [m * c, cfg.intermediate_size as u64]))
    } else if let Some(moe) = cfg.moe.as_ref().filter(|_| cfg.is_moe_layer(layer_idx)) {
        let mid = moe.moe_hidden_size(cfg.hidden_size) as u64;
        let sh = moe.shared_expert_intermediate_size as u64;
        let sp = moe.modality_specific_expert_intermediate_size as u64;
        if rest.starts_with("mlp.split_linear.") {
            Some(("mlp.split_linear.", [mid, c]))
        } else if rest.starts_with("mlp.merge_linear.") {
            Some(("mlp.merge_linear.", [c, mid]))
        } else if rest.starts_with("mlp.shared_gate_up_proj.") {
            Some(("mlp.shared_gate_up_proj.", [2 * sh, c]))
        } else if rest.starts_with("mlp.shared_expert_fc1.") {
            Some(("mlp.shared_expert_fc1.", [2 * sh, c]))
        } else if rest.starts_with("mlp.shared_down_proj.") {
            Some(("mlp.shared_down_proj.", [c, sh]))
        } else if rest.starts_with("mlp.shared_expert_fc2.") {
            Some(("mlp.shared_expert_fc2.", [c, sh]))
        } else if rest.starts_with("mlp.modality_gate_up_proj.") {
            Some(("mlp.modality_gate_up_proj.", [m_all * 2 * sp, c]))
        } else if rest.starts_with("mlp.modality_specific_shared_expert_fc1.") {
            Some(("mlp.modality_specific_shared_expert_fc1.", [m_all * 2 * sp, c]))
        } else if rest.starts_with("mlp.modality_down_proj.") {
            Some(("mlp.modality_down_proj.", [m_all * c, sp]))
        } else if rest.starts_with("mlp.modality_specific_shared_expert_fc2.") {
            Some(("mlp.modality_specific_shared_expert_fc2.", [m_all * c, sp]))
        } else {
            None
        }
    } else {
        None
    };

    if let Some((prefix, logical)) = linear_logical {
        let suffix = &rest[prefix.len()..];
        return predict_quantized_part_spec(&logical, suffix, source_format);
    }

    Err(Magi2Error::Convert(format!(
        "cannot predict shape for unrecognized remote key {key:?}"
    )))
}

fn predict_quantized_part_spec(
    logical_shape: &[u64],
    suffix: &str,
    source_format: Magi2SourceFormat,
) -> Result<SourceTensorSpec> {
    let rank = logical_shape.len();
    let cols = logical_shape[rank - 1];
    let rows = logical_shape[rank - 2];
    let lead = &logical_shape[..rank - 1];
    let stack = &logical_shape[..rank - 2];

    match (source_format, suffix) {
        (Magi2SourceFormat::Bf16, "weight") => Ok(SourceTensorSpec {
            dtype: Dtype::BF16,
            shape: logical_shape.to_vec(),
        }),
        (Magi2SourceFormat::MesmertechNvFp4, "weight") => Ok(SourceTensorSpec {
            dtype: Dtype::U8,
            shape: [lead, &[cols / 2]].concat(),
        }),
        (Magi2SourceFormat::MesmertechNvFp4, "weight_scale") => {
            let pr = rows.next_multiple_of(128);
            let pw = (cols / 16).next_multiple_of(4);
            Ok(SourceTensorSpec {
                dtype: Dtype::F8_E4M3,
                shape: [stack, &[pr, pw]].concat(),
            })
        }
        (Magi2SourceFormat::MesmertechNvFp4, "weight_scale_2") => Ok(SourceTensorSpec {
            dtype: Dtype::F32,
            shape: if rank == 2 {
                vec![]
            } else {
                vec![stack.iter().product()]
            },
        }),
        (Magi2SourceFormat::MesmertechW4a8ConvRot, "weight") => Ok(SourceTensorSpec {
            dtype: Dtype::I8,
            shape: [lead, &[cols / 2]].concat(),
        }),
        (Magi2SourceFormat::MesmertechW4a8ConvRot, "weight_s_rel") => Ok(SourceTensorSpec {
            dtype: Dtype::F8_E4M3,
            shape: [lead, &[cols / 16]].concat(),
        }),
        (Magi2SourceFormat::MesmertechW4a8ConvRot, "weight_s_channel") => Ok(SourceTensorSpec {
            dtype: Dtype::F32,
            shape: lead.to_vec(),
        }),
        (Magi2SourceFormat::MesmertechW4a8ConvRot, "weight_codebook") => Ok(SourceTensorSpec {
            dtype: Dtype::F32,
            shape: vec![16],
        }),
        (Magi2SourceFormat::MesmertechInt4ConvRot, "weight") => Ok(SourceTensorSpec {
            dtype: Dtype::I8,
            shape: [lead, &[cols / 2]].concat(),
        }),
        (Magi2SourceFormat::MesmertechInt4ConvRot, "weight_scale") => Ok(SourceTensorSpec {
            dtype: Dtype::F32,
            shape: lead.to_vec(),
        }),
        (Magi2SourceFormat::MesmertechInt8ConvRot | Magi2SourceFormat::PlainInt8, "weight") => {
            Ok(SourceTensorSpec {
                dtype: Dtype::I8,
                shape: logical_shape.to_vec(),
            })
        }
        (
            Magi2SourceFormat::MesmertechInt8ConvRot | Magi2SourceFormat::PlainInt8,
            "weight_scale",
        ) => Ok(SourceTensorSpec {
            dtype: Dtype::F32,
            shape: [lead, &[1]].concat(),
        }),
        _ => Err(Magi2Error::Convert(format!(
            "unexpected part suffix {suffix:?} for source format {source_format:?}"
        ))),
    }
}

fn parse_layer_key(key: &str) -> Option<(usize, &str)> {
    let after = key.strip_prefix("block.layers.")?;
    let (idx_s, rest) = after.split_once('.')?;
    let idx = idx_s.parse::<usize>().ok()?;
    Some((idx, rest))
}

fn is_routed_moe_source_key(rest: &str) -> bool {
    matches!(
        rest,
        "mlp.moe_mlp.W_gate"
            | "mlp.moe_mlp.W_up"
            | "mlp.moe_mlp.W_down"
            | "mlp.moe_mlp.W_gate_up"
    ) || rest.starts_with("mlp.moe_mlp.W_gate_up.")
        || rest.starts_with("mlp.moe_mlp.W_gate.")
        || rest.starts_with("mlp.moe_mlp.W_up.")
        || rest.starts_with("mlp.moe_mlp.W_down.")
}

fn is_quantizable_non_routed_key(key: &str, dtype: &Dtype, shape: &[u64]) -> bool {
    if shape.len() != 2 || !matches!(dtype, Dtype::BF16 | Dtype::F16 | Dtype::F32) {
        return false;
    }
    let Some((_, rest)) = parse_layer_key(key) else {
        return false;
    };
    matches!(
        rest,
        "attention.linear_qkv.weight"
            | "attention.linear_proj.weight"
            | "mlp.gate_up_proj.weight"
            | "mlp.up_gate_proj.weight"
            | "mlp.down_proj.weight"
            | "mlp.split_linear.weight"
            | "mlp.merge_linear.weight"
            | "mlp.shared_gate_up_proj.weight"
            | "mlp.shared_down_proj.weight"
            | "mlp.shared_expert_fc1.weight"
            | "mlp.shared_expert_fc2.weight"
            | "mlp.modality_gate_up_proj.weight"
            | "mlp.modality_down_proj.weight"
            | "mlp.modality_specific_shared_expert_fc1.weight"
            | "mlp.modality_specific_shared_expert_fc2.weight"
    )
}

fn effective_encoding_for_cols(cols: usize, target: Magi2QuantTarget) -> Option<Encoding> {
    if target == Magi2QuantTarget::Bf16 {
        return None;
    }
    let mult = target.required_col_multiple();
    if cols > 0 && cols.is_multiple_of(mult) {
        target.encoding()
    } else {
        None
    }
}

fn planned_parts_for_encoding(
    logical_dtype: &Dtype,
    logical_shape: &[u64],
    encoding: Option<&Encoding>,
) -> Result<Vec<(String, Dtype, Vec<u64>, u64)>> {
    let Some(enc) = encoding else {
        let len = logical_dtype.byte_len(logical_shape).ok_or_else(|| {
            Magi2Error::Shape(format!(
                "plain tensor dtype={logical_dtype} shape={logical_shape:?} byte_len overflow"
            ))
        })?;
        return Ok(vec![(
            String::new(),
            logical_dtype.clone(),
            logical_shape.to_vec(),
            len,
        )]);
    };

    if logical_shape.len() < 2 {
        return Err(Magi2Error::Shape(format!(
            "encoded tensor ({}) requires rank >= 2, got {logical_shape:?}",
            enc.scheme
        )));
    }
    let rank = logical_shape.len();
    let cols = logical_shape[rank - 1];
    let lead = &logical_shape[..rank - 1];
    let rows: u64 = lead
        .iter()
        .try_fold(1u64, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| Magi2Error::Shape("encoded tensor rows overflow".into()))?;

    match enc.scheme.as_str() {
        "nvfp4" => {
            if cols == 0 || !cols.is_multiple_of(16) {
                return Err(Magi2Error::Shape(format!(
                    "nvfp4 requires cols ({cols}) divisible by 16"
                )));
            }
            let w_len = Dtype::F4.byte_len(logical_shape).ok_or_else(|| {
                Magi2Error::Shape(format!("nvfp4 weight byte_len overflow for {logical_shape:?}"))
            })?;
            let blocks = cols / 16;
            let scale_shape = [lead, &[blocks]].concat();
            let scale_len = rows.checked_mul(blocks).ok_or_else(|| {
                Magi2Error::Shape("nvfp4 scale byte_len overflow".into())
            })?;
            let (s2_shape, s2_len) = if rank == 2 {
                (vec![], 4u64)
            } else {
                let matrices: u64 = logical_shape[..rank - 2].iter().product();
                (vec![matrices], matrices * 4)
            };
            Ok(vec![
                ("weight".into(), Dtype::F4, logical_shape.to_vec(), w_len),
                ("scale".into(), Dtype::F8_E4M3, scale_shape, scale_len),
                ("scale_2".into(), Dtype::F32, s2_shape, s2_len),
            ])
        }
        "w4a8.convrot" => {
            if cols == 0 || !cols.is_multiple_of(CONVROT_BLOCK_SIZE) {
                return Err(Magi2Error::Shape(format!(
                    "w4a8.convrot requires cols ({cols}) divisible by 256"
                )));
            }
            let w_shape = [lead, &[cols / 2]].concat();
            let gs_shape = [lead, &[cols / 16]].concat();
            Ok(vec![
                ("weight".into(), Dtype::I8, w_shape, rows * (cols / 2)),
                (
                    "group_scale".into(),
                    Dtype::F8_E4M3,
                    gs_shape,
                    rows * (cols / 16),
                ),
                ("scale".into(), Dtype::F32, lead.to_vec(), rows * 4),
                ("codebook".into(), Dtype::F32, vec![16], 64),
            ])
        }
        "int8.convrot" => {
            if cols == 0 || !cols.is_multiple_of(CONVROT_BLOCK_SIZE) {
                return Err(Magi2Error::Shape(format!(
                    "int8.convrot requires cols ({cols}) divisible by 256"
                )));
            }
            Ok(vec![
                (
                    "weight".into(),
                    Dtype::I8,
                    logical_shape.to_vec(),
                    rows * cols,
                ),
                ("scale".into(), Dtype::F32, lead.to_vec(), rows * 4),
            ])
        }
        "int4.convrot" => {
            if cols == 0 || !cols.is_multiple_of(CONVROT_BLOCK_SIZE) {
                return Err(Magi2Error::Shape(format!(
                    "int4.convrot requires cols ({cols}) divisible by 256"
                )));
            }
            let w_shape = [lead, &[cols / 2]].concat();
            Ok(vec![
                ("weight".into(), Dtype::I8, w_shape, rows * (cols / 2)),
                ("scale".into(), Dtype::F32, lead.to_vec(), rows * 4),
            ])
        }
        other => Err(Magi2Error::Convert(format!(
            "unsupported MAGI-2 output encoding scheme {other:?}"
        ))),
    }
}

struct ChunkLayoutPlanner {
    chunks: Vec<u64>,
}

impl ChunkLayoutPlanner {
    fn new() -> Self {
        Self { chunks: Vec::new() }
    }

    /// Reserve contiguous 4 KiB-aligned chunk(s) (`<= 64 MiB` each) for one group's ordered parts,
    /// placing every part on a 256B `SLAB_ALIGN` boundary.
    fn place_group_parts(
        &mut self,
        part_lens: &[u64],
    ) -> Result<(usize, usize, u64, Vec<Location>)> {
        let first_chunk = self.chunks.len();
        self.chunks.push(0);
        let mut cur_chunk = first_chunk;
        let mut cur_offset = 0u64;
        let mut locations = Vec::with_capacity(part_lens.len());

        for &len in part_lens {
            if len == 0 {
                locations.push(Location::default());
                continue;
            }
            if cur_offset > 0 {
                let aligned = cur_offset.next_multiple_of(SLAB_ALIGN);
                if aligned >= MAGI2_MAX_CHUNK_BYTES {
                    self.chunks[cur_chunk] = MAGI2_MAX_CHUNK_BYTES;
                    cur_chunk = self.chunks.len();
                    self.chunks.push(0);
                    cur_offset = 0;
                } else {
                    cur_offset = aligned;
                }
            }
            locations.push(Location {
                chunk: cur_chunk as u64,
                offset: cur_offset,
                length: len,
            });
            let mut left = len;
            while left > 0 {
                let room = MAGI2_MAX_CHUNK_BYTES - cur_offset;
                let take = left.min(room);
                cur_offset += take;
                self.chunks[cur_chunk] = cur_offset;
                left -= take;
                if left > 0 {
                    cur_chunk = self.chunks.len();
                    self.chunks.push(0);
                    cur_offset = 0;
                }
            }
        }

        // Round the group's final chunk length up to 4 KiB (`ALIGN`) so every group's
        // `GroupSlabSpan` is guaranteed `direct_aligned == true` for `O_DIRECT`.
        let final_len = self.chunks[cur_chunk].next_multiple_of(ALIGN);
        if final_len > MAGI2_MAX_CHUNK_BYTES {
            return Err(Magi2Error::Convert(
                "internal error: 4 KiB chunk rounding exceeded 64 MiB".into(),
            ));
        }
        self.chunks[cur_chunk] = final_len;
        let aligned_bytes: u64 = self.chunks[first_chunk..=cur_chunk].iter().copied().sum();
        Ok((first_chunk, cur_chunk, aligned_bytes, locations))
    }
}

#[allow(clippy::too_many_arguments)]
fn plan_conversion(
    reader: &ShardedSafetensorsReader,
    config: &Magi2Config,
    source_format: Magi2SourceFormat,
    quant_target: Magi2QuantTarget,
    rest_target: Magi2QuantTarget,
    max_slab_bytes: u64,
    experts_per_slab_override: Option<usize>,
    specs: &BTreeMap<String, SourceTensorSpec>,
    comfy_formats: &BTreeMap<String, Magi2SourceFormat>,
) -> Result<(Vec<PlannedGroupWork>, Vec<u64>, usize, Vec<String>)> {
    // Classify all non-routed tensors into `group 0` (adapters / non-layer) and `group 1+L`
    // (layer L non-routed), grouping `mesmertech` quantized families cleanly by prefix.
    let mut non_routed_by_group: BTreeMap<u32, Vec<PlannedNonRoutedTensor>> = BTreeMap::new();
    let mut bf16_fallback_keys = Vec::new();
    let mut consumed_keys = BTreeSet::new();

    // Collect all pre-quantized non-routed families: both explicit `<prefix>.comfy_quant` entries
    // AND tagless community checkpoints (`colinb83/MAGI-2-preview-NVFP4`,
    // `appmana/MAGI-2-preview-int8`) where `*.weight` sits next to `*.weight_scale[_2]`.
    let mut non_routed_quant_families: BTreeMap<String, Magi2SourceFormat> = BTreeMap::new();
    for (prefix, &src_fmt) in comfy_formats {
        if let Some((_, rest)) = parse_layer_key(prefix)
            && matches!(
                rest,
                "mlp.moe_mlp.W_gate_up"
                    | "mlp.moe_mlp.W_gate"
                    | "mlp.moe_mlp.W_up"
                    | "mlp.moe_mlp.W_down"
            )
        {
            continue;
        }
        non_routed_quant_families.insert(prefix.clone(), src_fmt);
    }
    for key in reader.tensor_names() {
        let Some(prefix) = key.strip_suffix(".weight") else {
            continue;
        };
        if non_routed_quant_families.contains_key(prefix) {
            continue;
        }
        if let Some((_, rest)) = parse_layer_key(key)
            && is_routed_moe_source_key(rest)
        {
            continue;
        }
        let Some(spec) = specs.get(key) else {
            continue;
        };
        if spec.shape.len() != 2 {
            continue;
        }
        let has_scale = reader.contains(&format!("{prefix}.weight_scale"));
        let has_scale_2 = reader.contains(&format!("{prefix}.weight_scale_2"));
        if spec.dtype == Dtype::U8 && has_scale && has_scale_2 {
            non_routed_quant_families.insert(prefix.to_owned(), Magi2SourceFormat::MesmertechNvFp4);
        } else if spec.dtype == Dtype::I8 && has_scale {
            non_routed_quant_families.insert(prefix.to_owned(), Magi2SourceFormat::PlainInt8);
        }
    }

    for (prefix, src_fmt) in non_routed_quant_families {
        let weight_key = format!("{prefix}.weight");
        let cq_key = format!("{prefix}.comfy_quant");
        let weight_spec = specs.get(&weight_key).ok_or_else(|| {
            Magi2Error::Convert(format!(
                "quantized prefix {prefix:?} missing companion weight tensor {weight_key:?}"
            ))
        })?;
        let aux_suffixes: &[&str] = match src_fmt {
            Magi2SourceFormat::MesmertechNvFp4 => &["weight_scale", "weight_scale_2"],
            Magi2SourceFormat::MesmertechW4a8ConvRot => {
                &["weight_s_rel", "weight_s_channel", "weight_codebook"]
            }
            Magi2SourceFormat::MesmertechInt4ConvRot
            | Magi2SourceFormat::MesmertechInt8ConvRot
            | Magi2SourceFormat::PlainInt8 => &["weight_scale"],
            Magi2SourceFormat::Bf16 => &[],
        };
        let mut aux_keys = Vec::with_capacity(aux_suffixes.len());
        let mut source_keys = vec![weight_key.clone()];
        if reader.contains(&cq_key) {
            source_keys.push(cq_key.clone());
            consumed_keys.insert(cq_key);
        }
        consumed_keys.insert(weight_key.clone());
        for &suf in aux_suffixes {
            let ak = format!("{prefix}.{suf}");
            if !reader.contains(&ak) {
                return Err(Magi2Error::Convert(format!(
                    "quantized tensor {weight_key:?} ({src_fmt:?}) missing aux key {ak:?}"
                )));
            }
            consumed_keys.insert(ak.clone());
            source_keys.push(ak.clone());
            aux_keys.push(ak);
        }

        // Recover logical shape from packed source weight shape.
        if weight_spec.shape.len() != 2 {
            return Err(Magi2Error::Shape(format!(
                "non-routed quantized tensor {weight_key:?} expected rank 2, got {:?}",
                weight_spec.shape
            )));
        }
        let packed_factor = match src_fmt {
            Magi2SourceFormat::MesmertechNvFp4
            | Magi2SourceFormat::MesmertechW4a8ConvRot
            | Magi2SourceFormat::MesmertechInt4ConvRot => 2u64,
            Magi2SourceFormat::MesmertechInt8ConvRot
            | Magi2SourceFormat::PlainInt8
            | Magi2SourceFormat::Bf16 => 1u64,
        };
        let logical_shape = vec![weight_spec.shape[0], weight_spec.shape[1] * packed_factor];
        let cols = logical_shape[1] as usize;
        let encoding = effective_encoding_for_cols(cols, rest_target);
        if rest_target != Magi2QuantTarget::Bf16 && encoding.is_none() {
            bf16_fallback_keys.push(weight_key.clone());
        }
        let planned_part_specs =
            planned_parts_for_encoding(&Dtype::BF16, &logical_shape, encoding.as_ref())?;
        let parts = planned_part_specs
            .into_iter()
            .map(|(role, dtype, shape, length)| {
                (
                    role,
                    dtype,
                    shape,
                    Location {
                        chunk: 0,
                        offset: 0,
                        length,
                    },
                )
            })
            .collect();

        let gid = match parse_layer_key(&weight_key) {
            Some((layer, _)) => (layer as u32) + 1,
            None => 0,
        };
        non_routed_by_group
            .entry(gid)
            .or_default()
            .push(PlannedNonRoutedTensor {
                output_key: weight_key.clone(),
                logical_dtype: Dtype::BF16,
                logical_shape,
                encoding,
                parts,
                source: NonRoutedSource::MesmertechQuantized {
                    source_format: src_fmt,
                    weight_key,
                    aux_keys,
                },
                source_keys,
            });
    }

    // Next collect all remaining non-routed plain tensors.
    for key in reader.tensor_names() {
        if consumed_keys.contains(key) {
            continue;
        }
        if let Some((_, rest)) = parse_layer_key(key)
            && is_routed_moe_source_key(rest)
        {
            continue;
        }
        let spec = specs.get(key).ok_or_else(|| {
            Magi2Error::Convert(format!("missing tensor spec for {key:?}"))
        })?;
        let gid = match parse_layer_key(key) {
            Some((layer, _)) => (layer as u32) + 1,
            None => 0,
        };

        let quantizable = is_quantizable_non_routed_key(key, &spec.dtype, &spec.shape);
        let (logical_dtype, encoding, source) = if quantizable && rest_target != Magi2QuantTarget::Bf16 {
            let cols = spec.shape[1] as usize;
            if let Some(enc) = effective_encoding_for_cols(cols, rest_target) {
                (
                    Dtype::BF16,
                    Some(enc),
                    NonRoutedSource::QuantizeFromFloat {
                        key: key.to_owned(),
                        source_dtype: spec.dtype.clone(),
                    },
                )
            } else {
                bf16_fallback_keys.push(key.to_owned());
                (
                    spec.dtype.clone(),
                    None,
                    NonRoutedSource::PlainCopy {
                        key: key.to_owned(),
                    },
                )
            }
        } else {
            (
                spec.dtype.clone(),
                None,
                NonRoutedSource::PlainCopy {
                    key: key.to_owned(),
                },
            )
        };

        let planned_part_specs =
            planned_parts_for_encoding(&logical_dtype, &spec.shape, encoding.as_ref())?;
        let parts = planned_part_specs
            .into_iter()
            .map(|(role, dtype, shape, length)| {
                (
                    role,
                    dtype,
                    shape,
                    Location {
                        chunk: 0,
                        offset: 0,
                        length,
                    },
                )
            })
            .collect();

        non_routed_by_group
            .entry(gid)
            .or_default()
            .push(PlannedNonRoutedTensor {
                output_key: key.to_owned(),
                logical_dtype,
                logical_shape: spec.shape.clone(),
                encoding,
                parts,
                source,
                source_keys: vec![key.to_owned()],
            });
    }

    // Sort tensors deterministically by key inside each non-routed group.
    for tensors in non_routed_by_group.values_mut() {
        tensors.sort_by(|a, b| a.output_key.cmp(&b.output_key));
    }

    // Choose `experts_per_slab` if this variant has MoE layers.
    let experts_per_slab = if let Some(moe) = &config.moe {
        let d_head = moe.head_dim(config.hidden_size);
        let d_exp = moe.expert_intermediate_size;
        choose_experts_per_slab(
            moe.num_experts,
            d_head,
            d_exp,
            quant_target,
            max_slab_bytes,
            experts_per_slab_override,
        )?
    } else {
        0
    };

    let mut planner = ChunkLayoutPlanner::new();
    let mut planned_groups: Vec<PlannedGroupWork> = Vec::new();

    // Helper to finalize chunk placements for a non-routed group.
    let place_non_routed = |planner: &mut ChunkLayoutPlanner,
                            gid: u32,
                            kind: GroupKind,
                            mut tensors: Vec<PlannedNonRoutedTensor>|
     -> Result<PlannedGroupWork> {
        let part_lens: Vec<u64> = tensors
            .iter()
            .flat_map(|t| t.parts.iter().map(|p| p.3.length))
            .collect();
        let (first_chunk, last_chunk, aligned_bytes, locs) = planner.place_group_parts(&part_lens)?;
        let mut loc_iter = locs.into_iter();
        for t in &mut tensors {
            for p in &mut t.parts {
                p.3 = loc_iter.next().expect("matching location count");
            }
        }
        Ok(PlannedGroupWork::NonRouted {
            group_id: gid,
            kind,
            first_chunk,
            last_chunk,
            aligned_bytes,
            tensors,
        })
    };

    // Emit Group 0 (adapters) first.
    if let Some(tensors) = non_routed_by_group.remove(&0)
        && !tensors.is_empty()
    {
        planned_groups.push(place_non_routed(
            &mut planner,
            0,
            GroupKind::PinnedShared,
            tensors,
        )?);
    }

    // Build sorted MoE layer index -> ordinal table for deterministic `routed_slab_group_id`.
    let moe_ordinals: BTreeMap<usize, usize> = config
        .moe
        .as_ref()
        .map(|m| {
            let mut sorted = m.moe_layers.clone();
            sorted.sort_unstable();
            sorted
                .into_iter()
                .enumerate()
                .map(|(ord, layer)| (layer, ord))
                .collect()
        })
        .unwrap_or_default();

    // Emit layer-by-layer in forward execution order:
    //   layer L non-routed (`gid = 1 + L`) -> layer L routed slabs (`h0..num_heads`, `e0..num_experts`).
    for layer in 0..config.num_layers {
        let layer_gid = (layer as u32) + 1;
        if let Some(tensors) = non_routed_by_group.remove(&layer_gid)
            && !tensors.is_empty()
        {
            planned_groups.push(place_non_routed(
                &mut planner,
                layer_gid,
                GroupKind::StreamedBlock {
                    index: layer as u32,
                },
                tensors,
            )?);
        }

        if let (Some(moe), Some(&moe_ord)) = (config.moe.as_ref(), moe_ordinals.get(&layer)) {
            let d_head = moe.head_dim(config.hidden_size);
            let d_exp = moe.expert_intermediate_size;
            let slabs_per_head = moe.num_experts.div_ceil(experts_per_slab);
            let routed_source_keys =
                routed_source_keys_for_layer(reader, layer, moe.expert_layout, source_format)?;

            let gu_enc = effective_encoding_for_cols(d_head, quant_target);
            let dn_enc = effective_encoding_for_cols(d_exp, quant_target);

            for head in 0..moe.num_heads {
                let mut e_start = 0usize;
                let mut slab_idx = 0usize;
                while e_start < moe.num_experts {
                    let e_count = (moe.num_experts - e_start).min(experts_per_slab);
                    let e_end = e_start + e_count;
                    let gid = routed_slab_group_id(
                        config.num_layers,
                        moe_ord,
                        moe.num_heads,
                        slabs_per_head,
                        head,
                        slab_idx,
                    );
                    let gu_key = slab_gate_up_key(layer, head, e_start, e_end);
                    let dn_key = slab_down_key(layer, head, e_start, e_end);
                    let gu_shape = vec![e_count as u64, (2 * d_exp) as u64, d_head as u64];
                    let dn_shape = vec![e_count as u64, d_head as u64, d_exp as u64];

                    let gu_raw_parts =
                        planned_parts_for_encoding(&Dtype::BF16, &gu_shape, gu_enc.as_ref())?;
                    let dn_raw_parts =
                        planned_parts_for_encoding(&Dtype::BF16, &dn_shape, dn_enc.as_ref())?;

                    let part_lens: Vec<u64> = gu_raw_parts
                        .iter()
                        .chain(dn_raw_parts.iter())
                        .map(|p| p.3)
                        .collect();
                    let (first_chunk, last_chunk, aligned_bytes, locs) =
                        planner.place_group_parts(&part_lens)?;
                    if first_chunk != last_chunk || aligned_bytes > max_slab_bytes {
                        return Err(Magi2Error::Convert(format!(
                            "paired routed slab (layer={layer}, head={head}, e={e_start}..{e_end}) \
                             spilled across chunks ({first_chunk}..={last_chunk}, {aligned_bytes} B > {max_slab_bytes} B)"
                        )));
                    }

                    let mut loc_iter = locs.into_iter();
                    let gate_up_parts: Vec<_> = gu_raw_parts
                        .into_iter()
                        .map(|(role, dtype, shape, _)| {
                            (role, dtype, shape, loc_iter.next().expect("loc"))
                        })
                        .collect();
                    let down_parts: Vec<_> = dn_raw_parts
                        .into_iter()
                        .map(|(role, dtype, shape, _)| {
                            (role, dtype, shape, loc_iter.next().expect("loc"))
                        })
                        .collect();

                    planned_groups.push(PlannedGroupWork::RoutedSlab {
                        slab: PlannedRoutedSlab {
                            layer,
                            head,
                            expert_start: e_start,
                            expert_count: e_count,
                            group_id: gid,
                            gate_up_key: gu_key,
                            gate_up_shape: gu_shape,
                            gate_up_encoding: gu_enc.clone(),
                            gate_up_parts,
                            down_key: dn_key,
                            down_shape: dn_shape,
                            down_encoding: dn_enc.clone(),
                            down_parts,
                            source_keys: routed_source_keys.clone(),
                        },
                        first_chunk,
                        last_chunk,
                        aligned_bytes,
                    });

                    e_start = e_end;
                    slab_idx += 1;
                }
            }
        }
    }

    // Emit any remaining unexpected group_ids cleanly (none for standard MAGI-2 checkpoints).
    for (gid, tensors) in non_routed_by_group {
        if !tensors.is_empty() {
            let kind = if gid == 0 {
                GroupKind::PinnedShared
            } else {
                GroupKind::StreamedBlock { index: gid - 1 }
            };
            planned_groups.push(place_non_routed(&mut planner, gid, kind, tensors)?);
        }
    }

    bf16_fallback_keys.sort();
    Ok((
        planned_groups,
        planner.chunks,
        experts_per_slab,
        bf16_fallback_keys,
    ))
}

fn routed_source_keys_for_layer(
    reader: &ShardedSafetensorsReader,
    layer: usize,
    expert_layout: MoeExpertLayout,
    source_format: Magi2SourceFormat,
) -> Result<Vec<String>> {
    let prefix = format!("block.layers.{layer}.mlp.moe_mlp");
    let mut keys = Vec::new();
    // Detect plain unquantized routed banks first (supports mixed checkpoints where non-routed
    // weights are quantized while routed experts remain BF16, or vice versa).
    if reader.contains(&format!("{prefix}.W_gate")) && reader.contains(&format!("{prefix}.W_up")) {
        for name in ["W_gate", "W_up", "W_down"] {
            let k = format!("{prefix}.{name}");
            if !reader.contains(&k) {
                return Err(Magi2Error::Convert(format!(
                    "Preview MoE layer {layer} missing required tensor {k:?}"
                )));
            }
            keys.push(k);
        }
        return Ok(keys);
    }
    if reader.contains(&format!("{prefix}.W_gate_up")) && reader.contains(&format!("{prefix}.W_down"))
    {
        keys.push(format!("{prefix}.W_gate_up"));
        keys.push(format!("{prefix}.W_down"));
        return Ok(keys);
    }
    match (expert_layout, source_format) {
        (MoeExpertLayout::SeparateGateUp, Magi2SourceFormat::Bf16) => {
            for name in ["W_gate", "W_up", "W_down"] {
                let k = format!("{prefix}.{name}");
                if !reader.contains(&k) {
                    return Err(Magi2Error::Convert(format!(
                        "Preview MoE layer {layer} missing required tensor {k:?}"
                    )));
                }
                keys.push(k);
            }
        }
        (MoeExpertLayout::PackedGateUp, Magi2SourceFormat::Bf16) => {
            for name in ["W_gate_up", "W_down"] {
                let k = format!("{prefix}.{name}");
                if !reader.contains(&k) {
                    return Err(Magi2Error::Convert(format!(
                        "Flagship BF16 MoE layer {layer} missing required tensor {k:?}"
                    )));
                }
                keys.push(k);
            }
        }
        (_, fmt) => {
            let suffixes: &[&str] = match fmt {
                Magi2SourceFormat::MesmertechNvFp4 => &["weight", "weight_scale", "weight_scale_2"],
                Magi2SourceFormat::MesmertechW4a8ConvRot => {
                    &["weight", "weight_s_rel", "weight_s_channel", "weight_codebook"]
                }
                Magi2SourceFormat::MesmertechInt4ConvRot
                | Magi2SourceFormat::MesmertechInt8ConvRot
                | Magi2SourceFormat::PlainInt8 => &["weight", "weight_scale"],
                Magi2SourceFormat::Bf16 => unreachable!("handled above"),
            };
            // Support both packed (`W_gate_up` + `W_down`, Flagship & ComfyUI packed Preview)
            // and separate pre-quantized Preview (`W_gate` + `W_up` + `W_down`) layouts.
            let banks: &[&str] = if reader.contains(&format!("{prefix}.W_gate_up.weight")) {
                &["W_gate_up", "W_down"]
            } else if reader.contains(&format!("{prefix}.W_gate.weight"))
                && reader.contains(&format!("{prefix}.W_up.weight"))
            {
                &["W_gate", "W_up", "W_down"]
            } else {
                &["W_gate_up", "W_down"]
            };
            for &bank in banks {
                for &suf in suffixes {
                    let k = format!("{prefix}.{bank}.{suf}");
                    if !reader.contains(&k) {
                        return Err(Magi2Error::Convert(format!(
                            "MoE layer {layer} ({fmt:?}) missing required tensor {k:?}"
                        )));
                    }
                    keys.push(k);
                }
                let cq = format!("{prefix}.{bank}.comfy_quant");
                if reader.contains(&cq) {
                    keys.push(cq);
                }
            }
        }
    }
    Ok(keys)
}

fn build_v2_header(
    config: &Magi2Config,
    quant_target: Magi2QuantTarget,
    rest_target: Magi2QuantTarget,
    source_format: Magi2SourceFormat,
    experts_per_slab: usize,
    chunks: Vec<ObjectRef>,
    planned_groups: &[PlannedGroupWork],
) -> Result<Header> {
    let mut tensors = Vec::new();
    let mut tensor_groups = Vec::new();
    let mut groups = BTreeMap::new();

    for group in planned_groups {
        match group {
            PlannedGroupWork::NonRouted {
                group_id,
                kind,
                aligned_bytes,
                tensors: g_tensors,
                ..
            } => {
                groups.insert(
                    *group_id,
                    GroupMeta {
                        kind: *kind,
                        aligned_bytes: *aligned_bytes,
                    },
                );
                for t in g_tensors {
                    let body = build_tensor_body(&t.encoding, &t.parts)?;
                    tensors.push(Tensor {
                        key: t.output_key.clone(),
                        dtype: t.logical_dtype.clone(),
                        shape: t.logical_shape.clone(),
                        body,
                    });
                    tensor_groups.push(*group_id);
                }
            }
            PlannedGroupWork::RoutedSlab {
                slab,
                aligned_bytes,
                ..
            } => {
                let kind = GroupKind::StreamedBlock {
                    index: slab.group_id - 1,
                };
                groups.insert(
                    slab.group_id,
                    GroupMeta {
                        kind,
                        aligned_bytes: *aligned_bytes,
                    },
                );
                tensors.push(Tensor {
                    key: slab.gate_up_key.clone(),
                    dtype: Dtype::BF16,
                    shape: slab.gate_up_shape.clone(),
                    body: build_tensor_body(&slab.gate_up_encoding, &slab.gate_up_parts)?,
                });
                tensor_groups.push(slab.group_id);
                tensors.push(Tensor {
                    key: slab.down_key.clone(),
                    dtype: Dtype::BF16,
                    shape: slab.down_shape.clone(),
                    body: build_tensor_body(&slab.down_encoding, &slab.down_parts)?,
                });
                tensor_groups.push(slab.group_id);
            }
        }
    }

    let config_map: Config = serde_json::to_value(config)
        .map_err(|e| Magi2Error::Config(format!("serialize Magi2Config: {e}")))?
        .as_object()
        .ok_or_else(|| Magi2Error::Config("Magi2Config must serialize to a JSON object".into()))?
        .clone();

    let comp = ComponentV2 {
        component: Component {
            name: MAGI2_COMPONENT_NAME.to_owned(),
            class: ClassRef::new("cozy-magi-2", "1", "Magi2Transformer"),
            config: config_map,
            tensors,
            assets: BTreeMap::new(),
            config_file: None,
        },
        arch: config.variant.arch().to_owned(),
        groups,
        tensor_groups,
    };

    let mut conv_meta = BTreeMap::new();
    conv_meta.insert(
        "quant_target".into(),
        Value::Str(quant_target.as_str().to_owned()),
    );
    conv_meta.insert("rest_target".into(), Value::Str(rest_target.as_str().to_owned()));
    conv_meta.insert(
        "source_format".into(),
        Value::Str(format!("{source_format:?}")),
    );
    conv_meta.insert(
        "experts_per_slab".into(),
        Value::Int(experts_per_slab as i128),
    );
    conv_meta.insert(
        "routed_gate_up_layout".into(),
        Value::Str("split_halves".to_owned()),
    );

    let mut metadata: Metadata = Metadata::new();
    metadata.insert("magi2_conversion".into(), Value::Map(conv_meta));

    Header::new_v2(chunks, None, vec![comp], metadata)
        .map_err(|e| Magi2Error::Convert(format!("validate cozytensors/2 header: {e}")))
}

fn build_tensor_body(
    encoding: &Option<Encoding>,
    parts: &[(String, Dtype, Vec<u64>, Location)],
) -> Result<Body> {
    match encoding {
        None => {
            let loc = parts
                .first()
                .map(|p| p.3)
                .ok_or_else(|| Magi2Error::Convert("plain tensor missing location".into()))?;
            Ok(Body::Data(loc))
        }
        Some(enc) => {
            let stored_parts = parts
                .iter()
                .map(|(role, dtype, shape, loc)| Part {
                    role: role.clone(),
                    dtype: dtype.clone(),
                    shape: shape.clone(),
                    chunk: loc.chunk,
                    offset: loc.offset,
                    length: loc.length,
                })
                .collect();
            Ok(Body::Encoded {
                encoding: enc.clone(),
                parts: stored_parts,
            })
        }
    }
}

// ============================================================================
// Per-Tensor & Per-Slab Streaming Producers (Rayon-Parallel Quantization)
// ============================================================================

fn produce_non_routed_tensor(
    reader: &mut ShardedSafetensorsReader,
    tensor: &PlannedNonRoutedTensor,
    quant_target: Magi2QuantTarget,
) -> Result<(Vec<Vec<u8>>, Option<QuantizationStats>)> {
    match &tensor.source {
        NonRoutedSource::PlainCopy { key } => {
            let raw = reader.read_raw_bytes(key)?;
            Ok((vec![raw], None))
        }
        NonRoutedSource::QuantizeFromFloat { key, source_dtype } => {
            let raw = reader.read_raw_bytes(key)?;
            let f32_vals = elem::floats(source_dtype, &raw);
            let rows = tensor.logical_shape[0] as usize;
            let cols = tensor.logical_shape[1] as usize;
            if tensor.encoding.is_none() {
                let bf16 = f32_slice_to_bf16_le_bytes(&f32_vals);
                return Ok((vec![bf16], None));
            }
            let (parts, stats) = quantize_2d_f32(&f32_vals, rows, cols, quant_target)?;
            Ok((parts, Some(stats)))
        }
        NonRoutedSource::MesmertechQuantized {
            source_format,
            weight_key,
            aux_keys,
        } => {
            let rows = tensor.logical_shape[0] as usize;
            let cols = tensor.logical_shape[1] as usize;
            let raw_w = reader.read_raw_bytes(weight_key)?;
            let mut raw_aux = Vec::with_capacity(aux_keys.len());
            let mut aux_dtypes = Vec::with_capacity(aux_keys.len());
            for ak in aux_keys {
                let info = reader.tensor_info(ak)?;
                aux_dtypes.push(info.dtype);
                raw_aux.push(reader.read_raw_bytes(ak)?);
            }

            // Lossless fast path when source encoding matches target encoding!
            if *source_format != Magi2SourceFormat::PlainInt8
                && tensor.encoding.is_some()
                && source_format.native_target() == quant_target
            {
                let parts =
                    transcode_mesmertech_2d_lossless(*source_format, rows, cols, raw_w, raw_aux)?;
                return Ok((parts, None));
            }

            // Cross-format or unrotated PlainInt8 fallback: decode to FP32 and re-encode.
            let f32_vals = if *source_format == Magi2SourceFormat::PlainInt8 {
                let scale_dtype = aux_dtypes.first().unwrap_or(&Dtype::F32);
                decode_plain_int8_2d_to_f32(&raw_w, &raw_aux[0], scale_dtype, rows, cols)?
            } else {
                decode_mesmertech_2d_to_f32(*source_format, rows, cols, raw_w, raw_aux)?
            };
            if tensor.encoding.is_none() {
                return Ok((vec![f32_slice_to_bf16_le_bytes(&f32_vals)], None));
            }
            let (parts, stats) = quantize_2d_f32(&f32_vals, rows, cols, quant_target)?;
            Ok((parts, Some(stats)))
        }
    }
}

fn transcode_mesmertech_2d_lossless(
    source_format: Magi2SourceFormat,
    rows: usize,
    cols: usize,
    mut raw_w: Vec<u8>,
    raw_aux: Vec<Vec<u8>>,
) -> Result<Vec<Vec<u8>>> {
    match source_format {
        Magi2SourceFormat::MesmertechNvFp4 => {
            transcode_nvfp4_high_to_low_nibbles(&mut raw_w);
            let rm_len = rows * (cols / NVFP4_BLOCK_SIZE);
            let tiled_len = rows.next_multiple_of(128) * (cols / NVFP4_BLOCK_SIZE).next_multiple_of(4);
            let scale_rm = if raw_aux[0].len() == rm_len && rm_len < tiled_len {
                raw_aux[0].clone()
            } else {
                untile_nvfp4_cublas_128x4(&raw_aux[0], rows, cols)?
            };
            let scale_2 = raw_aux[1].clone();
            Ok(vec![raw_w, scale_rm, scale_2])
        }
        Magi2SourceFormat::MesmertechW4a8ConvRot => {
            // Order: weight, group_scale (s_rel), scale (s_channel), codebook.
            Ok(vec![
                raw_w,
                raw_aux[0].clone(),
                raw_aux[1].clone(),
                raw_aux[2].clone(),
            ])
        }
        Magi2SourceFormat::MesmertechInt4ConvRot | Magi2SourceFormat::MesmertechInt8ConvRot => {
            Ok(vec![raw_w, raw_aux[0].clone()])
        }
        Magi2SourceFormat::Bf16 | Magi2SourceFormat::PlainInt8 => Ok(vec![raw_w]),
    }
}

/// Decode a plain unrotated INT8 2D matrix `[rows, cols]` (`i8` weights + scalar, per-row, or
/// per-block F32/BF16/F16 `weight_scale`) to FP32.
fn decode_plain_int8_2d_to_f32(
    raw_w: &[u8],
    raw_scale: &[u8],
    scale_dtype: &Dtype,
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>> {
    if raw_w.len() != rows * cols {
        return Err(Magi2Error::Shape(format!(
            "plain INT8 weight len {} != {rows} * {cols}",
            raw_w.len()
        )));
    }
    let scales = elem::floats(scale_dtype, raw_scale);
    let mut out = vec![0.0_f32; rows * cols];
    if scales.len() == 1 {
        let s = scales[0];
        for (dst, &q) in out.iter_mut().zip(raw_w) {
            *dst = f32::from(q as i8) * s;
        }
        return Ok(out);
    }
    if scales.len() == rows {
        for r in 0..rows {
            let s = scales[r];
            let src_row = &raw_w[r * cols..(r + 1) * cols];
            let dst_row = &mut out[r * cols..(r + 1) * cols];
            for (dst, &q) in dst_row.iter_mut().zip(src_row) {
                *dst = f32::from(q as i8) * s;
            }
        }
        return Ok(out);
    }
    if rows > 0 && scales.len().is_multiple_of(rows) {
        let blocks = scales.len() / rows;
        if blocks > 0 && cols.is_multiple_of(blocks) {
            let blk_w = cols / blocks;
            for r in 0..rows {
                for b in 0..blocks {
                    let s = scales[r * blocks + b];
                    let base = r * cols + b * blk_w;
                    for c in 0..blk_w {
                        out[base + c] = f32::from(raw_w[base + c] as i8) * s;
                    }
                }
            }
            return Ok(out);
        }
    }
    Err(Magi2Error::Shape(format!(
        "plain INT8 scale len {} incompatible with [{rows}, {cols}]",
        scales.len()
    )))
}

fn transpose_f32_2d(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut dst = vec![0.0_f32; rows * cols];
    for r in 0..rows {
        let base = r * cols;
        for c in 0..cols {
            dst[c * rows + r] = src[base + c];
        }
    }
    dst
}

fn decode_mesmertech_2d_to_f32(
    source_format: Magi2SourceFormat,
    rows: usize,
    cols: usize,
    raw_w: Vec<u8>,
    raw_aux: Vec<Vec<u8>>,
) -> Result<Vec<f32>> {
    if source_format == Magi2SourceFormat::Bf16 {
        return Ok(elem::floats(&Dtype::BF16, &raw_w));
    }
    if source_format == Magi2SourceFormat::PlainInt8 {
        return decode_plain_int8_2d_to_f32(&raw_w, &raw_aux[0], &Dtype::F32, rows, cols);
    }
    let canonical_parts = transcode_mesmertech_2d_lossless(source_format, rows, cols, raw_w, raw_aux)?;
    let target = source_format.native_target();
    let enc = target
        .encoding()
        .ok_or_else(|| Magi2Error::Convert("expected quantized encoding".into()))?;
    let shape = [rows as u64, cols as u64];
    let planned = planned_parts_for_encoding(&Dtype::F32, &shape, Some(&enc))?;
    let mut part_map = BTreeMap::new();
    for ((role, dtype, p_shape, _), bytes) in planned.iter().zip(&canonical_parts) {
        part_map.insert(
            role.as_str(),
            PartBytes {
                dtype,
                shape: p_shape.as_slice(),
                bytes: bytes.as_slice(),
            },
        );
    }
    let decoded = decode(&Dtype::F32, &shape, &enc, &part_map)
        .map_err(|e| Magi2Error::Convert(format!("decode mesmertech 2D tensor: {e}")))?;
    Ok(elem::floats(&Dtype::F32, &decoded))
}

fn produce_routed_slab(
    reader: &mut ShardedSafetensorsReader,
    config: &Magi2Config,
    source_format: Magi2SourceFormat,
    quant_target: Magi2QuantTarget,
    slab: &PlannedRoutedSlab,
) -> Result<(Vec<Vec<u8>>, Vec<Vec<u8>>, Option<QuantizationStats>)> {
    let moe = config
        .moe
        .as_ref()
        .ok_or_else(|| Magi2Error::Config("produce_routed_slab requires MoE config".into()))?;
    let d_head = moe.head_dim(config.hidden_size);
    let d_exp = moe.expert_intermediate_size;
    let g0 = slab.head * moe.num_experts + slab.expert_start;
    let count = slab.expert_count;
    let prefix = format!("block.layers.{}.mlp.moe_mlp", slab.layer);

    let effective_routed_fmt = if reader.contains(&format!("{prefix}.W_gate"))
        || reader.contains(&format!("{prefix}.W_gate_up"))
    {
        Magi2SourceFormat::Bf16
    } else {
        source_format
    };
    let effective_layout = if reader.contains(&format!("{prefix}.W_gate")) {
        MoeExpertLayout::SeparateGateUp
    } else if reader.contains(&format!("{prefix}.W_gate_up")) {
        MoeExpertLayout::PackedGateUp
    } else {
        moe.expert_layout
    };

    match (effective_layout, effective_routed_fmt) {
        // Preview 114B BF16: separate W_gate [H*E, d_head, d_exp], W_up [H*E, d_head, d_exp],
        // W_down [H*E, d_exp, d_head] -> transpose each expert to [out, in], fuse W_gate^T + W_up^T
        // into SplitHalves [2*d_exp, d_head], and quantize in parallel via Rayon!
        (MoeExpertLayout::SeparateGateUp, Magi2SourceFormat::Bf16) => {
            let gu_elem_bytes = (d_head * d_exp * 2) as u64;
            let wg_raw = reader.read_slice_bytes(
                &format!("{prefix}.W_gate"),
                (g0 as u64) * gu_elem_bytes,
                count * (gu_elem_bytes as usize),
            )?;
            let wu_raw = reader.read_slice_bytes(
                &format!("{prefix}.W_up"),
                (g0 as u64) * gu_elem_bytes,
                count * (gu_elem_bytes as usize),
            )?;
            let wd_raw = reader.read_slice_bytes(
                &format!("{prefix}.W_down"),
                (g0 as u64) * gu_elem_bytes,
                count * (gu_elem_bytes as usize),
            )?;

            let exp_bytes = gu_elem_bytes as usize;
            let per_expert: Result<Vec<(Vec<Vec<u8>>, Vec<Vec<u8>>, Option<QuantizationStats>)>> = (0..count)
                .into_par_iter()
                .map(|i| {
                    let wg_slice = &wg_raw[i * exp_bytes..(i + 1) * exp_bytes];
                    let wu_slice = &wu_raw[i * exp_bytes..(i + 1) * exp_bytes];
                    let wd_slice = &wd_raw[i * exp_bytes..(i + 1) * exp_bytes];

                    let (gu_parts, gu_stats) = if slab.gate_up_encoding.is_none() {
                        let mut fused = Vec::with_capacity(2 * exp_bytes);
                        fused.extend_from_slice(&transpose_bf16_raw(wg_slice, d_head, d_exp));
                        fused.extend_from_slice(&transpose_bf16_raw(wu_slice, d_head, d_exp));
                        (vec![fused], None)
                    } else {
                        let mut fused_f32 = Vec::with_capacity(2 * d_exp * d_head);
                        fused_f32.extend_from_slice(&transpose_bf16_to_f32(wg_slice, d_head, d_exp));
                        fused_f32.extend_from_slice(&transpose_bf16_to_f32(wu_slice, d_head, d_exp));
                        let (p, st) = quantize_2d_f32(&fused_f32, 2 * d_exp, d_head, quant_target)?;
                        (p, Some(st))
                    };

                    let (dn_parts, dn_stats) = if slab.down_encoding.is_none() {
                        (vec![transpose_bf16_raw(wd_slice, d_exp, d_head)], None)
                    } else {
                        let dn_f32 = transpose_bf16_to_f32(wd_slice, d_exp, d_head);
                        let (p, st) = quantize_2d_f32(&dn_f32, d_head, d_exp, quant_target)?;
                        (p, Some(st))
                    };

                    let merged_stats = match (gu_stats, dn_stats) {
                        (Some(mut a), Some(b)) => {
                            a.merge(&b);
                            Some(a)
                        }
                        (a, b) => a.or(b),
                    };
                    Ok((gu_parts, dn_parts, merged_stats))
                })
                .collect();

            combine_expert_slab_results(
                per_expert?,
                &slab.gate_up_parts,
                &slab.down_parts,
            )
        }

        // Flagship 482B BF16: W_gate_up [H*E, 2*d_exp, d_head] & W_down [H*E, d_head, d_exp]
        // already in [out, in] SplitHalves orientation.
        (MoeExpertLayout::PackedGateUp, Magi2SourceFormat::Bf16) => {
            let gu_exp_bytes = 2 * d_exp * d_head * 2;
            let dn_exp_bytes = d_head * d_exp * 2;
            let gu_raw = reader.read_slice_bytes(
                &format!("{prefix}.W_gate_up"),
                (g0 as u64) * (gu_exp_bytes as u64),
                count * gu_exp_bytes,
            )?;
            let dn_raw = reader.read_slice_bytes(
                &format!("{prefix}.W_down"),
                (g0 as u64) * (dn_exp_bytes as u64),
                count * dn_exp_bytes,
            )?;

            if slab.gate_up_encoding.is_none() && slab.down_encoding.is_none() {
                return Ok((vec![gu_raw], vec![dn_raw], None));
            }

            let per_expert: Result<Vec<(Vec<Vec<u8>>, Vec<Vec<u8>>, Option<QuantizationStats>)>> = (0..count)
                .into_par_iter()
                .map(|i| {
                    let gu_slice = &gu_raw[i * gu_exp_bytes..(i + 1) * gu_exp_bytes];
                    let dn_slice = &dn_raw[i * dn_exp_bytes..(i + 1) * dn_exp_bytes];

                    let (gu_parts, gu_stats) = if slab.gate_up_encoding.is_none() {
                        (vec![gu_slice.to_vec()], None)
                    } else {
                        let f32s = elem::floats(&Dtype::BF16, gu_slice);
                        let (p, st) = quantize_2d_f32(&f32s, 2 * d_exp, d_head, quant_target)?;
                        (p, Some(st))
                    };
                    let (dn_parts, dn_stats) = if slab.down_encoding.is_none() {
                        (vec![dn_slice.to_vec()], None)
                    } else {
                        let f32s = elem::floats(&Dtype::BF16, dn_slice);
                        let (p, st) = quantize_2d_f32(&f32s, d_head, d_exp, quant_target)?;
                        (p, Some(st))
                    };
                    let merged_stats = match (gu_stats, dn_stats) {
                        (Some(mut a), Some(b)) => {
                            a.merge(&b);
                            Some(a)
                        }
                        (a, b) => a.or(b),
                    };
                    Ok((gu_parts, dn_parts, merged_stats))
                })
                .collect();

            combine_expert_slab_results(
                per_expert?,
                &slab.gate_up_parts,
                &slab.down_parts,
            )
        }

        // Pre-quantized Flagship 482B (`mesmertech` NVFP4 / W4A8 / INT4 / INT8) OR community
        // pre-quantized Preview (`colinb83/MAGI-2-preview-NVFP4`, `appmana/MAGI-2-preview-int8`).
        (_, src_fmt) => {
            if reader.contains(&format!("{prefix}.W_gate_up.weight")) {
                let (gu_parts, gu_stats) = produce_mesmertech_3d_bank_slice(
                    reader,
                    &format!("{prefix}.W_gate_up"),
                    src_fmt,
                    quant_target,
                    slab.gate_up_encoding.is_some(),
                    g0,
                    count,
                    2 * d_exp,
                    d_head,
                    &slab.gate_up_parts,
                )?;
                let (dn_parts, dn_stats) = produce_mesmertech_3d_bank_slice(
                    reader,
                    &format!("{prefix}.W_down"),
                    src_fmt,
                    quant_target,
                    slab.down_encoding.is_some(),
                    g0,
                    count,
                    d_head,
                    d_exp,
                    &slab.down_parts,
                )?;
                let merged_stats = match (gu_stats, dn_stats) {
                    (Some(mut a), Some(b)) => {
                        a.merge(&b);
                        Some(a)
                    }
                    (a, b) => a.or(b),
                };
                Ok((gu_parts, dn_parts, merged_stats))
            } else {
                // Separate pre-quantized `W_gate.*` + `W_up.*` + `W_down.*` (community Preview).
                let gate_f32s = decode_3d_bank_slice_to_f32_oriented(
                    reader,
                    &format!("{prefix}.W_gate"),
                    src_fmt,
                    g0,
                    count,
                    d_exp,
                    d_head,
                )?;
                let up_f32s = decode_3d_bank_slice_to_f32_oriented(
                    reader,
                    &format!("{prefix}.W_up"),
                    src_fmt,
                    g0,
                    count,
                    d_exp,
                    d_head,
                )?;
                let dn_f32s = decode_3d_bank_slice_to_f32_oriented(
                    reader,
                    &format!("{prefix}.W_down"),
                    src_fmt,
                    g0,
                    count,
                    d_head,
                    d_exp,
                )?;
                let per_expert: Result<
                    Vec<(Vec<Vec<u8>>, Vec<Vec<u8>>, Option<QuantizationStats>)>,
                > = (0..count)
                    .into_par_iter()
                    .map(|i| {
                        let mut fused_gu = Vec::with_capacity(2 * d_exp * d_head);
                        fused_gu.extend_from_slice(&gate_f32s[i]);
                        fused_gu.extend_from_slice(&up_f32s[i]);
                        let (gu_p, gu_st) = if slab.gate_up_encoding.is_none() {
                            (vec![f32_slice_to_bf16_le_bytes(&fused_gu)], None)
                        } else {
                            let (p, st) = quantize_2d_f32(&fused_gu, 2 * d_exp, d_head, quant_target)?;
                            (p, Some(st))
                        };
                        let (dn_p, dn_st) = if slab.down_encoding.is_none() {
                            (vec![f32_slice_to_bf16_le_bytes(&dn_f32s[i])], None)
                        } else {
                            let (p, st) = quantize_2d_f32(&dn_f32s[i], d_head, d_exp, quant_target)?;
                            (p, Some(st))
                        };
                        let merged = match (gu_st, dn_st) {
                            (Some(mut a), Some(b)) => {
                                a.merge(&b);
                                Some(a)
                            }
                            (a, b) => a.or(b),
                        };
                        Ok((gu_p, dn_p, merged))
                    })
                    .collect();
                combine_expert_slab_results(per_expert?, &slab.gate_up_parts, &slab.down_parts)
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn produce_mesmertech_3d_bank_slice(
    reader: &mut ShardedSafetensorsReader,
    bank_prefix: &str,
    source_format: Magi2SourceFormat,
    quant_target: Magi2QuantTarget,
    target_is_encoded: bool,
    g0: usize,
    count: usize,
    rows: usize,
    cols: usize,
    planned_parts: &[(String, Dtype, Vec<u64>, Location)],
) -> Result<(Vec<Vec<u8>>, Option<QuantizationStats>)> {
    match source_format {
        Magi2SourceFormat::MesmertechNvFp4 => {
            let w_key = format!("{bank_prefix}.weight");
            let s_key = format!("{bank_prefix}.weight_scale");
            let s2_key = format!("{bank_prefix}.weight_scale_2");
            let w_info = reader.tensor_info(&w_key)?;
            // If stored transposed `[total_e, cols, rows/2]` (e.g. Preview layout before
            // transpose), decode -> transpose -> re-encode cleanly.
            let is_transposed = w_info.shape.len() == 3
                && rows != cols
                && w_info.shape[1] == cols as u64
                && w_info.shape[2] == (rows / 2) as u64;
            if is_transposed {
                let decoded = decode_3d_bank_slice_to_f32_oriented(
                    reader,
                    bank_prefix,
                    source_format,
                    g0,
                    count,
                    rows,
                    cols,
                )?;
                let per_expert: Result<Vec<(Vec<Vec<u8>>, Option<QuantizationStats>)>> = decoded
                    .into_par_iter()
                    .map(|f32s| {
                        if !target_is_encoded {
                            Ok((vec![f32_slice_to_bf16_le_bytes(&f32s)], None))
                        } else {
                            let (p, st) = quantize_2d_f32(&f32s, rows, cols, quant_target)?;
                            Ok((p, Some(st)))
                        }
                    })
                    .collect();
                return combine_single_bank_results(per_expert?, planned_parts);
            }

            let w_per_e = rows * (cols / 2);
            let s_tiled_per_e = rows.next_multiple_of(128) * (cols / 16).next_multiple_of(4);
            let s_rm_per_e = rows * (cols / 16);
            let s_info = reader.tensor_info(&s_key)?;
            let total_e = w_info.shape.first().copied().unwrap_or(1).max(1) as usize;
            let scale_is_unpadded_rm = s_rm_per_e < s_tiled_per_e
                && s_info.byte_len == (total_e as u64) * (s_rm_per_e as u64);
            let s_per_e = if scale_is_unpadded_rm {
                s_rm_per_e
            } else {
                s_tiled_per_e
            };

            let raw_w = reader.read_slice_bytes(
                &w_key,
                (g0 as u64) * (w_per_e as u64),
                count * w_per_e,
            )?;
            let raw_s = reader.read_slice_bytes(
                &s_key,
                (g0 as u64) * (s_per_e as u64),
                count * s_per_e,
            )?;
            let s2_info = reader.tensor_info(&s2_key)?;
            let raw_s2 = if s2_info.byte_len == 4 {
                let scalar = reader.read_raw_bytes(&s2_key)?;
                let mut repeated = Vec::with_capacity(count * 4);
                for _ in 0..count {
                    repeated.extend_from_slice(&scalar);
                }
                repeated
            } else {
                reader.read_slice_bytes(&s2_key, (g0 as u64) * 4, count * 4)?
            };

            if target_is_encoded && quant_target == Magi2QuantTarget::NvFp4 {
                // Parallel lossless nibble-swap + cublas_128x4 -> row_major untile!
                let mut w_out = raw_w;
                w_out.par_chunks_mut(w_per_e).for_each(transcode_nvfp4_high_to_low_nibbles);
                let scale_rm = if scale_is_unpadded_rm {
                    raw_s
                } else {
                    let scales_per_expert: Result<Vec<Vec<u8>>> = (0..count)
                        .into_par_iter()
                        .map(|i| {
                            untile_nvfp4_cublas_128x4(
                                &raw_s[i * s_per_e..(i + 1) * s_per_e],
                                rows,
                                cols,
                            )
                        })
                        .collect();
                    let mut rm = Vec::with_capacity(count * rows * (cols / 16));
                    for s in scales_per_expert? {
                        rm.extend_from_slice(&s);
                    }
                    rm
                };
                return Ok((vec![w_out, scale_rm, raw_s2], None));
            }

            // Cross-format re-quantization from NVFP4 slice.
            let per_expert: Result<Vec<(Vec<Vec<u8>>, Option<QuantizationStats>)>> = (0..count)
                .into_par_iter()
                .map(|i| {
                    let f32s = decode_mesmertech_2d_to_f32(
                        source_format,
                        rows,
                        cols,
                        raw_w[i * w_per_e..(i + 1) * w_per_e].to_vec(),
                        vec![
                            raw_s[i * s_per_e..(i + 1) * s_per_e].to_vec(),
                            raw_s2[i * 4..(i + 1) * 4].to_vec(),
                        ],
                    )?;
                    if !target_is_encoded {
                        Ok((vec![f32_slice_to_bf16_le_bytes(&f32s)], None))
                    } else {
                        let (p, st) = quantize_2d_f32(&f32s, rows, cols, quant_target)?;
                        Ok((p, Some(st)))
                    }
                })
                .collect();
            combine_single_bank_results(per_expert?, planned_parts)
        }
        Magi2SourceFormat::MesmertechW4a8ConvRot => {
            let w_per_e = rows * (cols / 2);
            let gs_per_e = rows * (cols / 16);
            let sc_per_e = rows * 4;
            let raw_w = reader.read_slice_bytes(
                &format!("{bank_prefix}.weight"),
                (g0 as u64) * (w_per_e as u64),
                count * w_per_e,
            )?;
            let raw_gs = reader.read_slice_bytes(
                &format!("{bank_prefix}.weight_s_rel"),
                (g0 as u64) * (gs_per_e as u64),
                count * gs_per_e,
            )?;
            let raw_sc = reader.read_slice_bytes(
                &format!("{bank_prefix}.weight_s_channel"),
                (g0 as u64) * (sc_per_e as u64),
                count * sc_per_e,
            )?;
            let raw_cb = reader.read_raw_bytes(&format!("{bank_prefix}.weight_codebook"))?;

            if target_is_encoded && quant_target == Magi2QuantTarget::W4a8ConvRot {
                return Ok((vec![raw_w, raw_gs, raw_sc, raw_cb], None));
            }

            let per_expert: Result<Vec<(Vec<Vec<u8>>, Option<QuantizationStats>)>> = (0..count)
                .into_par_iter()
                .map(|i| {
                    let f32s = decode_mesmertech_2d_to_f32(
                        source_format,
                        rows,
                        cols,
                        raw_w[i * w_per_e..(i + 1) * w_per_e].to_vec(),
                        vec![
                            raw_gs[i * gs_per_e..(i + 1) * gs_per_e].to_vec(),
                            raw_sc[i * sc_per_e..(i + 1) * sc_per_e].to_vec(),
                            raw_cb.clone(),
                        ],
                    )?;
                    if !target_is_encoded {
                        Ok((vec![f32_slice_to_bf16_le_bytes(&f32s)], None))
                    } else {
                        let (p, st) = quantize_2d_f32(&f32s, rows, cols, quant_target)?;
                        Ok((p, Some(st)))
                    }
                })
                .collect();
            combine_single_bank_results(per_expert?, planned_parts)
        }
        Magi2SourceFormat::MesmertechInt4ConvRot | Magi2SourceFormat::MesmertechInt8ConvRot => {
            let w_per_e = if source_format == Magi2SourceFormat::MesmertechInt4ConvRot {
                rows * (cols / 2)
            } else {
                rows * cols
            };
            let sc_per_e = rows * 4;
            let raw_w = reader.read_slice_bytes(
                &format!("{bank_prefix}.weight"),
                (g0 as u64) * (w_per_e as u64),
                count * w_per_e,
            )?;
            let raw_sc = reader.read_slice_bytes(
                &format!("{bank_prefix}.weight_scale"),
                (g0 as u64) * (sc_per_e as u64),
                count * sc_per_e,
            )?;

            if target_is_encoded && source_format.native_target() == quant_target {
                return Ok((vec![raw_w, raw_sc], None));
            }

            let per_expert: Result<Vec<(Vec<Vec<u8>>, Option<QuantizationStats>)>> = (0..count)
                .into_par_iter()
                .map(|i| {
                    let f32s = decode_mesmertech_2d_to_f32(
                        source_format,
                        rows,
                        cols,
                        raw_w[i * w_per_e..(i + 1) * w_per_e].to_vec(),
                        vec![raw_sc[i * sc_per_e..(i + 1) * sc_per_e].to_vec()],
                    )?;
                    if !target_is_encoded {
                        Ok((vec![f32_slice_to_bf16_le_bytes(&f32s)], None))
                    } else {
                        let (p, st) = quantize_2d_f32(&f32s, rows, cols, quant_target)?;
                        Ok((p, Some(st)))
                    }
                })
                .collect();
            combine_single_bank_results(per_expert?, planned_parts)
        }
        Magi2SourceFormat::PlainInt8 => {
            let decoded = decode_3d_bank_slice_to_f32_oriented(
                reader,
                bank_prefix,
                source_format,
                g0,
                count,
                rows,
                cols,
            )?;
            let per_expert: Result<Vec<(Vec<Vec<u8>>, Option<QuantizationStats>)>> = decoded
                .into_par_iter()
                .map(|f32s| {
                    if !target_is_encoded {
                        Ok((vec![f32_slice_to_bf16_le_bytes(&f32s)], None))
                    } else {
                        let (p, st) = quantize_2d_f32(&f32s, rows, cols, quant_target)?;
                        Ok((p, Some(st)))
                    }
                })
                .collect();
            combine_single_bank_results(per_expert?, planned_parts)
        }
        Magi2SourceFormat::Bf16 => Err(Magi2Error::Convert(
            "internal error: BF16 bank routed to mesmertech path".into(),
        )),
    }
}

/// Decode `count` experts starting at `g0` from a pre-quantized 3D bank into FP32 matrices
/// oriented as `[target_rows, target_cols]` (automatically transposing if stored as
/// `[total_e, target_cols, target_rows(/2)]`).
fn decode_3d_bank_slice_to_f32_oriented(
    reader: &mut ShardedSafetensorsReader,
    bank_prefix: &str,
    source_format: Magi2SourceFormat,
    g0: usize,
    count: usize,
    target_rows: usize,
    target_cols: usize,
) -> Result<Vec<Vec<f32>>> {
    let w_key = format!("{bank_prefix}.weight");
    let w_info = reader.tensor_info(&w_key)?;
    if w_info.shape.len() != 3 {
        return Err(Magi2Error::Shape(format!(
            "3D bank {w_key:?} expected rank 3, got {:?}",
            w_info.shape
        )));
    }
    let total_e = w_info.shape[0] as usize;
    let pack = match source_format {
        Magi2SourceFormat::MesmertechNvFp4
        | Magi2SourceFormat::MesmertechW4a8ConvRot
        | Magi2SourceFormat::MesmertechInt4ConvRot => 2usize,
        Magi2SourceFormat::MesmertechInt8ConvRot
        | Magi2SourceFormat::PlainInt8
        | Magi2SourceFormat::Bf16 => 1usize,
    };
    let stored_rows = w_info.shape[1] as usize;
    let stored_cols = (w_info.shape[2] as usize) * pack;
    let needs_transpose = if stored_rows == target_rows && stored_cols == target_cols {
        false
    } else if stored_rows == target_cols && stored_cols == target_rows {
        true
    } else {
        return Err(Magi2Error::Shape(format!(
            "3D bank {w_key:?} logical slice [{stored_rows}, {stored_cols}] does not match \
             [{target_rows}, {target_cols}] or its transpose"
        )));
    };

    let w_per_e = stored_rows * (stored_cols / pack);
    let raw_w = reader.read_slice_bytes(&w_key, (g0 as u64) * (w_per_e as u64), count * w_per_e)?;

    let decoded_stored: Vec<Vec<f32>> = match source_format {
        Magi2SourceFormat::MesmertechNvFp4 => {
            let s_key = format!("{bank_prefix}.weight_scale");
            let s2_key = format!("{bank_prefix}.weight_scale_2");
            let s_info = reader.tensor_info(&s_key)?;
            let s_per_e = (s_info.byte_len as usize) / total_e.max(1);
            let raw_s =
                reader.read_slice_bytes(&s_key, (g0 as u64) * (s_per_e as u64), count * s_per_e)?;
            let s2_info = reader.tensor_info(&s2_key)?;
            let raw_s2 = if s2_info.byte_len == 4 {
                let sc = reader.read_raw_bytes(&s2_key)?;
                let mut rep = Vec::with_capacity(count * 4);
                for _ in 0..count {
                    rep.extend_from_slice(&sc);
                }
                rep
            } else {
                reader.read_slice_bytes(&s2_key, (g0 as u64) * 4, count * 4)?
            };
            (0..count)
                .into_par_iter()
                .map(|i| {
                    decode_mesmertech_2d_to_f32(
                        source_format,
                        stored_rows,
                        stored_cols,
                        raw_w[i * w_per_e..(i + 1) * w_per_e].to_vec(),
                        vec![
                            raw_s[i * s_per_e..(i + 1) * s_per_e].to_vec(),
                            raw_s2[i * 4..(i + 1) * 4].to_vec(),
                        ],
                    )
                })
                .collect::<Result<Vec<_>>>()?
        }
        Magi2SourceFormat::PlainInt8 => {
            let s_key = format!("{bank_prefix}.weight_scale");
            let s_info = reader.tensor_info(&s_key)?;
            let scale_dtype = s_info.dtype.clone();
            let elem_bytes = scale_dtype.byte_len(&[1]).unwrap_or(4) as usize;
            let (raw_s, s_per_e) = if s_info.byte_len == elem_bytes as u64 {
                let sc = reader.read_raw_bytes(&s_key)?;
                let mut rep = Vec::with_capacity(count * elem_bytes);
                for _ in 0..count {
                    rep.extend_from_slice(&sc);
                }
                (rep, elem_bytes)
            } else {
                let spe = (s_info.byte_len as usize) / total_e.max(1);
                let bytes = reader.read_slice_bytes(&s_key, (g0 as u64) * (spe as u64), count * spe)?;
                (bytes, spe)
            };
            (0..count)
                .into_par_iter()
                .map(|i| {
                    decode_plain_int8_2d_to_f32(
                        &raw_w[i * w_per_e..(i + 1) * w_per_e],
                        &raw_s[i * s_per_e..(i + 1) * s_per_e],
                        &scale_dtype,
                        stored_rows,
                        stored_cols,
                    )
                })
                .collect::<Result<Vec<_>>>()?
        }
        Magi2SourceFormat::MesmertechW4a8ConvRot => {
            let gs_per_e = stored_rows * (stored_cols / 16);
            let sc_per_e = stored_rows * 4;
            let raw_gs = reader.read_slice_bytes(
                &format!("{bank_prefix}.weight_s_rel"),
                (g0 as u64) * (gs_per_e as u64),
                count * gs_per_e,
            )?;
            let raw_sc = reader.read_slice_bytes(
                &format!("{bank_prefix}.weight_s_channel"),
                (g0 as u64) * (sc_per_e as u64),
                count * sc_per_e,
            )?;
            let raw_cb = reader.read_raw_bytes(&format!("{bank_prefix}.weight_codebook"))?;
            (0..count)
                .into_par_iter()
                .map(|i| {
                    decode_mesmertech_2d_to_f32(
                        source_format,
                        stored_rows,
                        stored_cols,
                        raw_w[i * w_per_e..(i + 1) * w_per_e].to_vec(),
                        vec![
                            raw_gs[i * gs_per_e..(i + 1) * gs_per_e].to_vec(),
                            raw_sc[i * sc_per_e..(i + 1) * sc_per_e].to_vec(),
                            raw_cb.clone(),
                        ],
                    )
                })
                .collect::<Result<Vec<_>>>()?
        }
        Magi2SourceFormat::MesmertechInt4ConvRot | Magi2SourceFormat::MesmertechInt8ConvRot => {
            let sc_per_e = stored_rows * 4;
            let raw_sc = reader.read_slice_bytes(
                &format!("{bank_prefix}.weight_scale"),
                (g0 as u64) * (sc_per_e as u64),
                count * sc_per_e,
            )?;
            (0..count)
                .into_par_iter()
                .map(|i| {
                    decode_mesmertech_2d_to_f32(
                        source_format,
                        stored_rows,
                        stored_cols,
                        raw_w[i * w_per_e..(i + 1) * w_per_e].to_vec(),
                        vec![raw_sc[i * sc_per_e..(i + 1) * sc_per_e].to_vec()],
                    )
                })
                .collect::<Result<Vec<_>>>()?
        }
        Magi2SourceFormat::Bf16 => {
            (0..count)
                .into_par_iter()
                .map(|i| elem::floats(&Dtype::BF16, &raw_w[i * w_per_e..(i + 1) * w_per_e]))
                .collect()
        }
    };

    if needs_transpose {
        Ok(decoded_stored
            .into_par_iter()
            .map(|m| transpose_f32_2d(&m, stored_rows, stored_cols))
            .collect())
    } else {
        Ok(decoded_stored)
    }
}

fn combine_single_bank_results(
    per_expert: Vec<(Vec<Vec<u8>>, Option<QuantizationStats>)>,
    planned_parts: &[(String, Dtype, Vec<u64>, Location)],
) -> Result<(Vec<Vec<u8>>, Option<QuantizationStats>)> {
    let mut out_parts: Vec<Vec<u8>> = planned_parts
        .iter()
        .map(|(_, _, _, loc)| Vec::with_capacity(loc.length as usize))
        .collect();
    let mut merged: Option<QuantizationStats> = None;

    for (exp_idx, (parts, stats)) in per_expert.into_iter().enumerate() {
        if let Some(st) = stats {
            match &mut merged {
                Some(acc) => acc.merge(&st),
                None => merged = Some(st),
            }
        }
        if parts.len() != planned_parts.len() {
            return Err(Magi2Error::Convert(format!(
                "expert {exp_idx} produced {} parts, planned {}",
                parts.len(),
                planned_parts.len()
            )));
        }
        for (p_idx, bytes) in parts.into_iter().enumerate() {
            if planned_parts[p_idx].0 == "codebook" {
                if exp_idx == 0 {
                    out_parts[p_idx].extend_from_slice(&bytes);
                }
            } else {
                out_parts[p_idx].extend_from_slice(&bytes);
            }
        }
    }
    Ok((out_parts, merged))
}

fn combine_expert_slab_results(
    per_expert: Vec<(Vec<Vec<u8>>, Vec<Vec<u8>>, Option<QuantizationStats>)>,
    gu_planned: &[(String, Dtype, Vec<u64>, Location)],
    dn_planned: &[(String, Dtype, Vec<u64>, Location)],
) -> Result<(Vec<Vec<u8>>, Vec<Vec<u8>>, Option<QuantizationStats>)> {
    let mut gu_list = Vec::with_capacity(per_expert.len());
    let mut dn_list = Vec::with_capacity(per_expert.len());
    for (gu, dn, st) in per_expert {
        gu_list.push((gu, st));
        dn_list.push((dn, None));
    }
    let (gu_parts, gu_stats) = combine_single_bank_results(gu_list, gu_planned)?;
    let (dn_parts, _) = combine_single_bank_results(dn_list, dn_planned)?;
    Ok((gu_parts, dn_parts, gu_stats))
}

fn quantize_2d_f32(
    values: &[f32],
    rows: usize,
    cols: usize,
    target: Magi2QuantTarget,
) -> Result<(Vec<Vec<u8>>, QuantizationStats)> {
    let shape = [rows as u64, cols as u64];
    match target {
        Magi2QuantTarget::Bf16 => Ok((
            vec![f32_slice_to_bf16_le_bytes(values)],
            QuantizationStats::default(),
        )),
        Magi2QuantTarget::Int4ConvRot => {
            let (weight, scale, stats) = quantize_int4_convrot256(values, rows, cols)?;
            Ok((vec![weight, scale], stats))
        }
        Magi2QuantTarget::NvFp4 => {
            let enc = target.encoding().expect("nvfp4 encoding");
            let val_bytes = f32_slice_to_le_bytes(values);
            let amax = values
                .iter()
                .fold(0.0_f64, |acc, &v| acc.max(f64::from(v.abs())));
            let amax_bytes = amax.to_le_bytes();
            let arrays = BTreeMap::from([
                (
                    "values",
                    PartBytes {
                        dtype: &Dtype::F32,
                        shape: &shape,
                        bytes: &val_bytes,
                    },
                ),
                (
                    "tensor_amax",
                    PartBytes {
                        dtype: &Dtype::F64,
                        shape: &[],
                        bytes: &amax_bytes,
                    },
                ),
            ]);
            let input = EncodeInput {
                dtype: &Dtype::BF16,
                shape: &shape,
                encoding: &enc,
                arrays: &arrays,
            };
            let q = quantize_measured(&input, MIN_SSE_STRATEGY)
                .map_err(|e| Magi2Error::Convert(format!("nvfp4 quantize [{rows}, {cols}]: {e}")))?;
            Ok((owned_parts_bytes(q.parts), q.stats))
        }
        Magi2QuantTarget::W4a8ConvRot => {
            let enc = target.encoding().expect("w4a8 encoding");
            let val_bytes = f32_slice_to_le_bytes(values);
            let arrays = BTreeMap::from([(
                "values",
                PartBytes {
                    dtype: &Dtype::F32,
                    shape: &shape,
                    bytes: &val_bytes,
                },
            )]);
            let input = EncodeInput {
                dtype: &Dtype::BF16,
                shape: &shape,
                encoding: &enc,
                arrays: &arrays,
            };
            let q = quantize_measured(&input, W4A8_STRATEGY)
                .map_err(|e| Magi2Error::Convert(format!("w4a8 quantize [{rows}, {cols}]: {e}")))?;
            Ok((owned_parts_bytes(q.parts), q.stats))
        }
        Magi2QuantTarget::Int8ConvRot => {
            let enc = target.encoding().expect("int8 encoding");
            let val_bytes = f32_slice_to_le_bytes(values);
            let arrays = BTreeMap::from([(
                "values",
                PartBytes {
                    dtype: &Dtype::F32,
                    shape: &shape,
                    bytes: &val_bytes,
                },
            )]);
            let input = EncodeInput {
                dtype: &Dtype::BF16,
                shape: &shape,
                encoding: &enc,
                arrays: &arrays,
            };
            let q = quantize_measured(&input, CONVROT_STRATEGY)
                .map_err(|e| Magi2Error::Convert(format!("int8 quantize [{rows}, {cols}]: {e}")))?;
            Ok((owned_parts_bytes(q.parts), q.stats))
        }
    }
}

fn owned_parts_bytes(parts: Vec<OwnedPart>) -> Vec<Vec<u8>> {
    parts.into_iter().map(|p| p.bytes).collect()
}

fn f32_slice_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn f32_slice_to_bf16_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
    }
    out
}

/// Bit-exact transpose of a row-major BF16 `[rows, cols]` matrix into `[cols, rows]`.
fn transpose_bf16_raw(src: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    let mut dst = vec![0u8; rows * cols * 2];
    for r in 0..rows {
        let row_base = r * cols;
        for c in 0..cols {
            let s = (row_base + c) * 2;
            let d = (c * rows + r) * 2;
            dst[d] = src[s];
            dst[d + 1] = src[s + 1];
        }
    }
    dst
}

/// Transpose a row-major BF16 `[rows, cols]` matrix directly into F32 `[cols, rows]`.
fn transpose_bf16_to_f32(src: &[u8], rows: usize, cols: usize) -> Vec<f32> {
    let mut dst = vec![0.0_f32; rows * cols];
    for r in 0..rows {
        let row_base = r * cols;
        for c in 0..cols {
            let s = (row_base + c) * 2;
            let bits = u16::from_le_bytes([src[s], src[s + 1]]);
            dst[c * rows + r] = elem::bf16(bits);
        }
    }
    dst
}

// ============================================================================
// Runtime `cozytensors/2` Checkpoint Store & Slab Layout Descriptors
// ============================================================================

/// Stored bytes of one tensor part loaded from [`Magi2CheckpointStore`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Magi2TensorPartData {
    pub role: String,
    pub dtype: Dtype,
    pub shape: Vec<u64>,
    pub bytes: Vec<u8>,
}

/// One non-routed tensor read from [`Magi2CheckpointStore`], preserving canonical plain or
/// encoded parts for direct GPU upload as well as CPU FP32 decoding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Magi2LoadedTensor {
    pub key: String,
    pub dtype: Dtype,
    pub shape: Vec<u64>,
    pub encoding: Option<Encoding>,
    pub parts: Vec<Magi2TensorPartData>,
}

impl Magi2LoadedTensor {
    /// Return raw bytes when this tensor is plain (unencoded).
    pub fn raw_plain_bytes(&self) -> Option<&[u8]> {
        if self.encoding.is_none() {
            self.parts.first().map(|p| p.bytes.as_slice())
        } else {
            None
        }
    }

    /// Look up one encoded part by canonical role (`"weight"`, `"scale"`, `"scale_2"`,
    /// `"group_scale"`, `"codebook"`).
    pub fn part(&self, role: &str) -> Option<&Magi2TensorPartData> {
        self.parts.iter().find(|p| p.role == role)
    }

    /// Decode this tensor (plain or canonically encoded) into row-major FP32 values.
    pub fn decode_f32(&self) -> Result<Vec<f32>> {
        match &self.encoding {
            None => {
                let raw = self.raw_plain_bytes().ok_or_else(|| {
                    Magi2Error::Convert(format!("plain tensor {:?} missing data part", self.key))
                })?;
                Ok(elem::floats(&self.dtype, raw))
            }
            Some(enc) => {
                let mut map = BTreeMap::new();
                for p in &self.parts {
                    map.insert(
                        p.role.as_str(),
                        PartBytes {
                            dtype: &p.dtype,
                            shape: p.shape.as_slice(),
                            bytes: p.bytes.as_slice(),
                        },
                    );
                }
                let decoded = decode(&Dtype::F32, &self.shape, enc, &map).map_err(|e| {
                    Magi2Error::Convert(format!("decode tensor {:?} ({}): {e}", self.key, enc.scheme))
                })?;
                Ok(elem::floats(&Dtype::F32, &decoded))
            }
        }
    }
}

/// Exact byte offset and per-expert stride of one stored part inside a 4 KiB-aligned paired
/// routed-expert slab buffer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlabPartSlice {
    /// Part role (`""` for plain BF16, else `"weight"`, `"scale"`, `"scale_2"`, `"group_scale"`,
    /// `"codebook"`).
    pub role: String,
    pub dtype: Dtype,
    /// Full stacked part shape across the slab (e.g., `[expert_count, 2*d_exp, d_head]`, or `[16]`
    /// for a shared W4A8 codebook).
    pub shape: Vec<u64>,
    /// 256B-aligned byte offset from the start of the 4 KiB-aligned slab buffer.
    pub slab_offset: u64,
    /// Total byte length of this part inside the slab.
    pub byte_len: u64,
    /// Byte stride between consecutive experts `k` and `k + 1` (`0` for shared parts like W4A8
    /// `codebook`).
    pub per_expert_stride: u64,
}

impl SlabPartSlice {
    /// Exact `(byte_offset, byte_len)` inside the slab buffer for expert `local_expert`
    /// (`0..expert_count`).
    #[inline]
    pub fn expert_range(&self, local_expert: usize) -> (usize, usize) {
        if self.per_expert_stride == 0 {
            (self.slab_offset as usize, self.byte_len as usize)
        } else {
            let off = self.slab_offset + (local_expert as u64) * self.per_expert_stride;
            (off as usize, self.per_expert_stride as usize)
        }
    }
}

/// Byte layout of one stacked routed expert matrix (`W_gate_up` or `W_down`) inside a paired slab.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlabMatrixLayout {
    pub tensor_key: String,
    pub logical_dtype: Dtype,
    /// Stacked logical shape `[expert_count, out_features, in_features]`.
    pub logical_shape: Vec<u64>,
    pub encoding: Option<Encoding>,
    pub parts: Vec<SlabPartSlice>,
}

impl SlabMatrixLayout {
    pub fn part(&self, role: &str) -> Option<&SlabPartSlice> {
        self.parts.iter().find(|p| p.role == role)
    }
}

/// Complete byte-layout descriptor of one 4 KiB-aligned paired routed-expert slab
/// `(layer, head, expert_start..expert_start + expert_count)`.
///
/// Gives the GPU executor and the reader both the exact 4 KiB-aligned file span
/// (`file_offset`, `read_bytes`) and the exact intra-slab byte offset of every expert's
/// `W_gate_up`, `W_down`, and quantization scales.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertSlabLayout {
    pub layer: usize,
    pub head: usize,
    pub expert_start: usize,
    pub expert_count: usize,
    pub group_id: u32,
    /// Underlying `cozytensors/2` chunk index holding this paired slab.
    pub chunk: usize,
    /// Exact 4 KiB-aligned absolute byte offset inside the `.cozytensors` file.
    pub file_offset: u64,
    /// Exact 4 KiB-aligned read length (`<= 64 MiB`).
    pub read_bytes: u64,
    /// Exact payload byte span before trailing 4 KiB alignment padding.
    pub payload_bytes: u64,
    /// `true` iff `file_offset % 4096 == 0 && read_bytes % 4096 == 0`.
    pub direct_aligned: bool,
    /// Row layout of `W_gate_up` (always `SwiGlu7Layout::SplitHalves`: rows `0..d_exp` = gate,
    /// rows `d_exp..2*d_exp` = up).
    pub gate_up_layout: SwiGlu7Layout,
    pub w_gate_up: SlabMatrixLayout,
    pub w_down: SlabMatrixLayout,
}

impl ExpertSlabLayout {
    /// Convert this slab's file-level location to a [`GroupSlabSpan`] whose `start` is the
    /// exact 4 KiB-aligned file byte offset in the `.cozytensors` file.
    #[inline]
    pub fn file_slab_span(&self) -> GroupSlabSpan {
        GroupSlabSpan {
            chunk: self.chunk,
            start: self.file_offset,
            length: self.read_bytes,
            payload_bytes: self.payload_bytes,
            direct_aligned: self.direct_aligned,
        }
    }
}

/// Runtime `cozytensors/2` reader for converted MAGI-2 checkpoints.
///
/// Verifies `header.is_v2()`, canonical `arch` tag, typed [`Magi2Config`], canonical
/// [`ExecLayout`] / decode metadata, and [`verify_variant_license_gate`] on open, then serves
/// zero-copy positioned reads for non-routed tensors and exact 4 KiB-aligned [`GroupSlabSpan`] /
/// [`ExpertSlabLayout`] descriptors for the reader and `DitMoeStreamer`.
#[derive(Debug)]
pub struct Magi2CheckpointStore {
    path: PathBuf,
    file: File,
    header: Header,
    config: Magi2Config,
    chunk_file_offsets: Vec<u64>,
    non_routed_keys: Vec<String>,
    slab_layouts: BTreeMap<(usize, usize, usize, usize), ExpertSlabLayout>,
    expert_to_slab: BTreeMap<(usize, usize, usize), (usize, usize, usize, usize)>,
}

impl Magi2CheckpointStore {
    /// Open and strictly validate a converted MAGI-2 portable `.cozytensors` file.
    pub fn open(
        path: impl AsRef<Path>,
        attestation: Option<&NonCommercialAttestation>,
    ) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let (file, header_bytes, header) = read_cozytensors_header(&path).map_err(|e| {
            Magi2Error::Io(format!("open cozytensors {}: {e}", path.display()))
        })?;
        if !header.is_v2() {
            return Err(Magi2Error::Config(V2_REQUIRED_ERROR.into()));
        }
        let arch = header.component_arch(MAGI2_COMPONENT_NAME).ok_or_else(|| {
            Magi2Error::Config(format!(
                "cozytensors/2 {} missing component {:?} arch tag",
                path.display(),
                MAGI2_COMPONENT_NAME
            ))
        })?;
        let variant = Magi2Variant::from_arch(arch).ok_or_else(|| {
            Magi2Error::Config(format!(
                "cozytensors/2 {} has unrecognized MAGI-2 arch {arch:?}",
                path.display()
            ))
        })?;
        verify_variant_license_gate(variant, attestation)?;

        let comp = header.component(MAGI2_COMPONENT_NAME).ok_or_else(|| {
            Magi2Error::Config(format!(
                "cozytensors/2 {} missing component {:?}",
                path.display(),
                MAGI2_COMPONENT_NAME
            ))
        })?;
        let config = Magi2Config::from_cozytensors_component(comp, Some(arch))?;

        // Validate every tensor's canonical layout & decode metadata.
        for tensor in &comp.tensors {
            match &tensor.body {
                Body::Data(_) => {
                    ExecLayout::validate_canonical_v2(tensor).map_err(|e| {
                        Magi2Error::Convert(format!("tensor {:?}: {e}", tensor.key))
                    })?;
                }
                Body::Encoded { encoding, .. } => {
                    if ExecLayout::computes(&encoding.scheme) {
                        ExecLayout::validate_canonical_v2(tensor).map_err(|e| {
                            Magi2Error::Convert(format!("tensor {:?}: {e}", tensor.key))
                        })?;
                    } else {
                        check_tensor_metadata(tensor).map_err(|e| {
                            Magi2Error::Convert(format!("tensor {:?}: {e}", tensor.key))
                        })?;
                    }
                }
            }
        }

        // Compute exact portable file chunk offsets and verify complete file length.
        let (file_layout, expected_len) =
            cozytensors_file_layout(&header, header_bytes.len() as u64).map_err(|e| {
                Magi2Error::Convert(format!("portable layout {}: {e}", path.display()))
            })?;
        let actual_len = file
            .metadata()
            .map_err(|e| Magi2Error::Io(format!("stat {}: {e}", path.display())))?
            .len();
        if actual_len != expected_len {
            return Err(Magi2Error::Convert(format!(
                "cozytensors/2 {} truncated or corrupted: expected {expected_len} bytes, found {actual_len}",
                path.display()
            )));
        }
        let chunk_file_offsets: Vec<u64> = file_layout
            .iter()
            .take(header.chunks.len())
            .map(|(off, _)| *off)
            .collect();

        // Partition tensors into non-routed keys and paired routed-expert slabs.
        let mut non_routed_keys = Vec::new();
        let mut slab_pairs: BTreeMap<(usize, usize, usize, usize), (Option<&Tensor>, Option<&Tensor>)> =
            BTreeMap::new();

        for tensor in &comp.tensors {
            if let Some((layer, head, e_start, e_end, is_gate_up)) = parse_slab_tensor_key(&tensor.key)
            {
                let e_count = e_end.saturating_sub(e_start);
                let entry = slab_pairs.entry((layer, head, e_start, e_count)).or_default();
                if is_gate_up {
                    entry.0 = Some(tensor);
                } else {
                    entry.1 = Some(tensor);
                }
            } else {
                non_routed_keys.push(tensor.key.clone());
            }
        }

        let mut slab_layouts = BTreeMap::new();
        let mut expert_to_slab = BTreeMap::new();

        for ((layer, head, e_start, e_count), (gu_opt, dn_opt)) in slab_pairs {
            let gu = gu_opt.ok_or_else(|| {
                Magi2Error::Convert(format!(
                    "routed slab (layer={layer}, head={head}, e={e_start}..{}) missing W_gate_up",
                    e_start + e_count
                ))
            })?;
            let dn = dn_opt.ok_or_else(|| {
                Magi2Error::Convert(format!(
                    "routed slab (layer={layer}, head={head}, e={e_start}..{}) missing W_down",
                    e_start + e_count
                ))
            })?;
            let gu_gid = header
                .tensor_group_id(MAGI2_COMPONENT_NAME, &gu.key)
                .ok_or_else(|| {
                    Magi2Error::Convert(format!("slab tensor {:?} missing group_id", gu.key))
                })?;
            let dn_gid = header
                .tensor_group_id(MAGI2_COMPONENT_NAME, &dn.key)
                .ok_or_else(|| {
                    Magi2Error::Convert(format!("slab tensor {:?} missing group_id", dn.key))
                })?;
            if gu_gid != dn_gid {
                return Err(Magi2Error::Convert(format!(
                    "paired slab tensors {:?} (gid={gu_gid}) and {:?} (gid={dn_gid}) must share one group_id",
                    gu.key, dn.key
                )));
            }
            let spans = header
                .group_slab_spans(MAGI2_COMPONENT_NAME, gu_gid)
                .map_err(|e| {
                    Magi2Error::Convert(format!("group_slab_spans gid={gu_gid}: {e}"))
                })?;
            if spans.len() != 1 {
                return Err(Magi2Error::Convert(format!(
                    "paired slab gid={gu_gid} expected 1 contiguous chunk span, found {}",
                    spans.len()
                )));
            }
            let span = spans[0];
            let chunk_file_base = *chunk_file_offsets.get(span.chunk).ok_or_else(|| {
                Magi2Error::Convert(format!("slab gid={gu_gid} invalid chunk {}", span.chunk))
            })?;
            let file_offset = chunk_file_base.checked_add(span.start).ok_or_else(|| {
                Magi2Error::Convert(format!("slab gid={gu_gid} file offset overflow"))
            })?;
            let direct_aligned =
                span.direct_aligned && file_offset.is_multiple_of(ALIGN) && span.length.is_multiple_of(ALIGN);

            let w_gate_up = build_slab_matrix_layout(gu, span.chunk, span.start, e_count)?;
            let w_down = build_slab_matrix_layout(dn, span.chunk, span.start, e_count)?;

            let layout = ExpertSlabLayout {
                layer,
                head,
                expert_start: e_start,
                expert_count: e_count,
                group_id: gu_gid,
                chunk: span.chunk,
                file_offset,
                read_bytes: span.length,
                payload_bytes: span.payload_bytes,
                direct_aligned,
                gate_up_layout: SwiGlu7Layout::SplitHalves,
                w_gate_up,
                w_down,
            };
            let key = (layer, head, e_start, e_count);
            for local_e in 0..e_count {
                expert_to_slab.insert((layer, head, e_start + local_e), key);
            }
            slab_layouts.insert(key, layout);
        }

        Ok(Self {
            path,
            file,
            header,
            config,
            chunk_file_offsets,
            non_routed_keys,
            slab_layouts,
            expert_to_slab,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Underlying read-only file handle.
    pub fn file(&self) -> &File {
        &self.file
    }

    pub fn header(&self) -> &Header {
        &self.header
    }

    pub fn config(&self) -> &Magi2Config {
        &self.config
    }

    pub fn variant(&self) -> Magi2Variant {
        self.config.variant
    }

    pub fn arch(&self) -> &'static str {
        self.config.variant.arch()
    }

    /// Absolute 4 KiB-aligned byte offset of chunk `chunk_idx` inside the portable `.cozytensors` file.
    pub fn chunk_file_offset(&self, chunk_idx: usize) -> Option<u64> {
        self.chunk_file_offsets.get(chunk_idx).copied()
    }

    /// Keys of all non-routed tensors stored in the checkpoint (adapters, norms, mHC, attention,
    /// dense/shared/modality MLPs, routers, biases).
    pub fn non_routed_tensor_keys(&self) -> &[String] {
        &self.non_routed_keys
    }

    /// Bytes of the largest layer without its routed experts: what one staging slot must hold when that layer is streamed.
    pub fn max_layer_slab_bytes(&self) -> u64 {
        let mut layers = std::collections::BTreeMap::<&str, u64>::new();
        for key in &self.non_routed_keys {
            let Some(layer) = key.strip_prefix("block.layers.").and_then(|k| k.split('.').next()) else { continue };
            let Some(tensor) = self.header.tensor(MAGI2_COMPONENT_NAME, key) else { continue };
            *layers.entry(layer).or_default() += match &tensor.body {
                Body::Data(at) => at.length,
                Body::Encoded { parts, .. } => parts.iter().map(|p| p.at().length).sum(),
            };
        }
        layers.into_values().max().unwrap_or(0)
    }

    /// Uniform `experts_per_slab` count across routed expert slabs (`None` for dense Refiner 7B).
    pub fn experts_per_slab(&self) -> Option<usize> {
        self.slab_layouts.values().next().map(|s| s.expert_count)
    }

    /// Read one non-routed tensor (preserving canonical plain bytes or encoded parts) via
    /// positioned `pread`.
    pub fn read_non_routed_tensor(&self, key: &str) -> Result<Magi2LoadedTensor> {
        let tensor = self
            .header
            .tensor(MAGI2_COMPONENT_NAME, key)
            .ok_or_else(|| {
                Magi2Error::Convert(format!(
                    "tensor {key:?} not found in {}",
                    self.path.display()
                ))
            })?;
        match &tensor.body {
            Body::Data(loc) => {
                let bytes = self.read_location(loc)?;
                Ok(Magi2LoadedTensor {
                    key: tensor.key.clone(),
                    dtype: tensor.dtype.clone(),
                    shape: tensor.shape.clone(),
                    encoding: None,
                    parts: vec![Magi2TensorPartData {
                        role: String::new(),
                        dtype: tensor.dtype.clone(),
                        shape: tensor.shape.clone(),
                        bytes,
                    }],
                })
            }
            Body::Encoded { encoding, parts } => {
                let mut loaded = Vec::with_capacity(parts.len());
                for p in parts {
                    let bytes = self.read_location(&p.at())?;
                    loaded.push(Magi2TensorPartData {
                        role: p.role.clone(),
                        dtype: p.dtype.clone(),
                        shape: p.shape.clone(),
                        bytes,
                    });
                }
                Ok(Magi2LoadedTensor {
                    key: tensor.key.clone(),
                    dtype: tensor.dtype.clone(),
                    shape: tensor.shape.clone(),
                    encoding: Some(encoding.clone()),
                    parts: loaded,
                })
            }
        }
    }

    /// Read and decode one non-routed tensor directly to FP32.
    pub fn read_non_routed_f32(&self, key: &str) -> Result<Vec<f32>> {
        self.read_non_routed_tensor(key)?.decode_f32()
    }

    /// Return the exact 4 KiB-aligned file-level [`GroupSlabSpan`] for
    /// `(layer, head, expert_start, expert_count)`.
    pub fn slab_span_for(
        &self,
        layer: usize,
        head: usize,
        expert_start: usize,
        expert_count: usize,
    ) -> Result<GroupSlabSpan> {
        Ok(self
            .slab_layout_for(layer, head, expert_start, expert_count)?
            .file_slab_span())
    }

    /// Return the complete intra-slab byte descriptor [`ExpertSlabLayout`] for
    /// `(layer, head, expert_start, expert_count)`.
    pub fn slab_layout_for(
        &self,
        layer: usize,
        head: usize,
        expert_start: usize,
        expert_count: usize,
    ) -> Result<&ExpertSlabLayout> {
        self.slab_layouts
            .get(&(layer, head, expert_start, expert_count))
            .ok_or_else(|| {
                Magi2Error::Convert(format!(
                    "no routed slab found for (layer={layer}, head={head}, expert_start={expert_start}, expert_count={expert_count})"
                ))
            })
    }

    /// Look up the [`ExpertSlabLayout`] containing `(layer, head, expert)`.
    pub fn slab_layout_containing_expert(
        &self,
        layer: usize,
        head: usize,
        expert: usize,
    ) -> Result<&ExpertSlabLayout> {
        let key = self
            .expert_to_slab
            .get(&(layer, head, expert))
            .ok_or_else(|| {
                Magi2Error::Convert(format!(
                    "no routed slab contains (layer={layer}, head={head}, expert={expert})"
                ))
            })?;
        Ok(&self.slab_layouts[key])
    }

    /// All paired routed-expert slabs in deterministic `(layer, head, expert_start)` execution order.
    pub fn all_slab_layouts(&self) -> Vec<&ExpertSlabLayout> {
        self.slab_layouts.values().collect()
    }

    /// Read the exact 4 KiB-aligned bytes of one paired routed-expert slab from disk via `pread`.
    pub fn read_slab_bytes(&self, layout: &ExpertSlabLayout) -> Result<Vec<u8>> {
        let len = usize::try_from(layout.read_bytes).map_err(|_| {
            Magi2Error::Convert(format!(
                "slab read_bytes {} exceeds host usize",
                layout.read_bytes
            ))
        })?;
        let mut buf = vec![0u8; len];
        read_file_exact_at(&self.file, &mut buf, layout.file_offset).map_err(|e| {
            Magi2Error::Io(format!(
                "read slab (layer={}, head={}, e={}..{}) at offset {}: {e}",
                layout.layer,
                layout.head,
                layout.expert_start,
                layout.expert_start + layout.expert_count,
                layout.file_offset
            ))
        })?;
        Ok(buf)
    }

    /// Decode `(W_gate_up, W_down)` of a single expert (`local_expert` in `0..layout.expert_count`)
    /// from a paired slab into FP32 matrices (`[2*d_exp, d_head]` SplitHalves and `[d_head, d_exp]`).
    pub fn decode_slab_expert_f32(
        &self,
        layout: &ExpertSlabLayout,
        local_expert: usize,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        if local_expert >= layout.expert_count {
            return Err(Magi2Error::Shape(format!(
                "local_expert {local_expert} out of range 0..{}",
                layout.expert_count
            )));
        }
        let slab_bytes = self.read_slab_bytes(layout)?;
        let gu = decode_slab_matrix_expert(&slab_bytes, &layout.w_gate_up, local_expert)?;
        let dn = decode_slab_matrix_expert(&slab_bytes, &layout.w_down, local_expert)?;
        Ok((gu, dn))
    }

    /// Build a [`DitMoeLayoutSpec`] directly from the converted `.cozytensors` byte geometry so
    /// callers can invoke `strassen_model::plan_dit_moe_residency` and `plan_head_tiling` with
    /// exact on-disk non-routed and per-expert byte footprints (`None` for dense Refiner 7B).
    pub fn dit_moe_layout_spec(&self) -> Option<DitMoeLayoutSpec> {
        let moe = self.config.moe.as_ref()?;
        let first_slab = self.slab_layouts.values().next()?;

        let mut moe_layers = moe.moe_layers.clone();
        moe_layers.sort_unstable();

        // Sum exact 4 KiB-aligned bytes across all non-routed groups (`gid <= num_layers`).
        let mut non_routed_bytes = 0u64;
        if let Some(groups) = self.header.component_groups(MAGI2_COMPONENT_NAME) {
            let routed_base = (self.config.num_layers as u32) + 1;
            for (&gid, meta) in groups {
                if gid < routed_base {
                    non_routed_bytes = non_routed_bytes.saturating_add(meta.aligned_bytes);
                }
            }
        }
        let expert_bytes = first_slab
            .payload_bytes
            .div_ceil(first_slab.expert_count.max(1) as u64)
            .max(1);

        Some(DitMoeLayoutSpec {
            num_layers: self.config.num_layers,
            moe_layer_indices: moe_layers,
            moe_heads: moe.num_heads,
            experts_per_head: moe.num_experts,
            top_k: moe.top_k,
            hidden_dim: self.config.hidden_size,
            moe_head_dim: moe.head_dim(self.config.hidden_size),
            expert_inter_dim: moe.expert_intermediate_size,
            num_q_heads: self.config.num_heads_q,
            num_kv_heads: self.config.num_heads_kv,
            attn_head_dim: self.config.head_dim,
            mhc_streams: self.config.mhc.num_stream,
            has_split_merge: moe.has_split_merge_linear,
            non_routed_bytes,
            expert_bytes,
            slab_align_bytes: DEFAULT_SLAB_ALIGN_BYTES,
            max_slab_bytes: DEFAULT_MAX_SLAB_BYTES,
        })
    }

    fn read_location(&self, loc: &Location) -> Result<Vec<u8>> {
        let mut out = vec![0u8; loc.length as usize];
        let mut left = out.as_mut_slice();
        for (at, len) in self.lies_at(loc)? {
            let (now, rest) = left.split_at_mut(len);
            read_file_exact_at(&self.file, now, at)
                .map_err(|e| Magi2Error::Io(format!("read {len} B at offset {at} from {}: {e}", self.path.display())))?;
            left = rest;
        }
        Ok(out)
    }

    /// Where a location's bytes lie in the file, one stretch after the other: offset and length.
    fn lies_at(&self, loc: &Location) -> Result<Vec<(u64, usize)>> {
        let at = |span: cozytensors::format::Span| {
            let base = (self.chunk_file_offset(span.chunk))
                .ok_or_else(|| Magi2Error::Convert(format!("invalid chunk index {}", span.chunk)))?;
            Ok((base + span.start, span.length as usize))
        };
        self.header.spans(loc).into_iter().map(at).collect()
    }

    /// A tensor that isn't a routed expert's, unread.
    pub fn locate_tensor(&self, key: &str) -> Result<LocatedTensor> {
        let tensor = (self.header.tensor(MAGI2_COMPONENT_NAME, key))
            .ok_or_else(|| Magi2Error::Convert(format!("tensor {key:?} not found in {}", self.path.display())))?;
        let (encoding, parts) = match &tensor.body {
            Body::Data(at) => (None, vec![LocatedPart { role: String::new(), stretches: self.lies_at(at)? }]),
            Body::Encoded { encoding, parts } => {
                let part = |p: &cozytensors::format::Part| Ok(LocatedPart { role: p.role.clone(), stretches: self.lies_at(&p.at())? });
                (Some(encoding.clone()), parts.iter().map(part).collect::<Result<_>>()?)
            }
        };
        Ok(LocatedTensor { key: tensor.key.clone(), dtype: tensor.dtype.clone(), shape: tensor.shape.clone(), encoding, parts })
    }
}

/// A stored tensor by where its parts lie in the file.
pub struct LocatedTensor {
    pub key: String,
    pub dtype: Dtype,
    pub shape: Vec<u64>,
    pub encoding: Option<Encoding>,
    parts: Vec<LocatedPart>,
}

pub struct LocatedPart {
    role: String,
    stretches: Vec<(u64, usize)>,
}

impl LocatedTensor {
    /// A part by its role, which is empty for a plain tensor's only one.
    pub fn part(&self, role: &str) -> Result<&LocatedPart> {
        (self.parts.iter().find(|p| p.role == role))
            .ok_or_else(|| Magi2Error::Convert(format!("{:?} has no part {role:?}", self.key)))
    }
}

impl LocatedPart {
    /// Where the bytes of `range` lie: offset and length, one stretch after the other. Past the end there are none.
    pub fn stretches(&self, range: std::ops::Range<usize>) -> Vec<(u64, usize)> {
        let (mut skip, mut left, mut out) = (range.start, range.len(), Vec::new());
        for &(at, len) in &self.stretches {
            if skip >= len {
                skip -= len;
                continue;
            }
            let n = left.min(len - skip);
            if n > 0 {
                out.push((at + skip as u64, n));
            }
            (skip, left) = (0, left - n);
        }
        out
    }

    pub fn whole(&self) -> std::ops::Range<usize> {
        0..self.stretches.iter().map(|(_, len)| len).sum()
    }
}

fn parse_slab_tensor_key(key: &str) -> Option<(usize, usize, usize, usize, bool)> {
    let (layer, rest) = parse_layer_key(key)?;
    let after = rest.strip_prefix("mlp.moe_mlp.slabs.h")?;
    let (h_s, after_h) = after.split_once(".e")?;
    let head = h_s.parse::<usize>().ok()?;
    let (e_range, suffix) = after_h.split_once('.')?;
    let (e0_s, e1_s) = e_range.split_once('_')?;
    let e_start = e0_s.parse::<usize>().ok()?;
    let e_end = e1_s.parse::<usize>().ok()?;
    let is_gate_up = match suffix {
        "W_gate_up" => true,
        "W_down" => false,
        _ => return None,
    };
    Some((layer, head, e_start, e_end, is_gate_up))
}

fn build_slab_matrix_layout(
    tensor: &Tensor,
    slab_chunk: usize,
    slab_start: u64,
    expert_count: usize,
) -> Result<SlabMatrixLayout> {
    if expert_count == 0 {
        return Err(Magi2Error::Shape("slab expert_count must be > 0".into()));
    }
    let e_u64 = expert_count as u64;
    match &tensor.body {
        Body::Data(loc) => {
            if loc.chunk as usize != slab_chunk || loc.offset < slab_start {
                return Err(Magi2Error::Convert(format!(
                    "slab tensor {:?} outside slab chunk {slab_chunk}",
                    tensor.key
                )));
            }
            if !loc.length.is_multiple_of(e_u64) {
                return Err(Magi2Error::Shape(format!(
                    "slab tensor {:?} length {} not divisible by expert_count {expert_count}",
                    tensor.key, loc.length
                )));
            }
            Ok(SlabMatrixLayout {
                tensor_key: tensor.key.clone(),
                logical_dtype: tensor.dtype.clone(),
                logical_shape: tensor.shape.clone(),
                encoding: None,
                parts: vec![SlabPartSlice {
                    role: String::new(),
                    dtype: tensor.dtype.clone(),
                    shape: tensor.shape.clone(),
                    slab_offset: loc.offset - slab_start,
                    byte_len: loc.length,
                    per_expert_stride: loc.length / e_u64,
                }],
            })
        }
        Body::Encoded { encoding, parts } => {
            let mut slices = Vec::with_capacity(parts.len());
            for p in parts {
                if p.chunk as usize != slab_chunk || p.offset < slab_start {
                    return Err(Magi2Error::Convert(format!(
                        "slab tensor {:?} part {:?} outside slab chunk {slab_chunk}",
                        tensor.key, p.role
                    )));
                }
                let shared = p.role == "codebook";
                let stride = if shared {
                    0
                } else {
                    if !p.length.is_multiple_of(e_u64) {
                        return Err(Magi2Error::Shape(format!(
                            "slab tensor {:?} part {:?} length {} not divisible by expert_count {expert_count}",
                            tensor.key, p.role, p.length
                        )));
                    }
                    p.length / e_u64
                };
                slices.push(SlabPartSlice {
                    role: p.role.clone(),
                    dtype: p.dtype.clone(),
                    shape: p.shape.clone(),
                    slab_offset: p.offset - slab_start,
                    byte_len: p.length,
                    per_expert_stride: stride,
                });
            }
            Ok(SlabMatrixLayout {
                tensor_key: tensor.key.clone(),
                logical_dtype: tensor.dtype.clone(),
                logical_shape: tensor.shape.clone(),
                encoding: Some(encoding.clone()),
                parts: slices,
            })
        }
    }
}

fn decode_slab_matrix_expert(
    slab_bytes: &[u8],
    matrix: &SlabMatrixLayout,
    local_expert: usize,
) -> Result<Vec<f32>> {
    if matrix.logical_shape.len() != 3 {
        return Err(Magi2Error::Shape(format!(
            "slab matrix {:?} expected rank 3, got {:?}",
            matrix.tensor_key, matrix.logical_shape
        )));
    }
    let expert_shape = [matrix.logical_shape[1], matrix.logical_shape[2]];
    match &matrix.encoding {
        None => {
            let p = matrix.parts.first().ok_or_else(|| {
                Magi2Error::Convert(format!("slab matrix {:?} missing data part", matrix.tensor_key))
            })?;
            let (off, len) = p.expert_range(local_expert);
            Ok(elem::floats(&matrix.logical_dtype, &slab_bytes[off..off + len]))
        }
        Some(enc) => {
            let mut part_shapes: Vec<Vec<u64>> = Vec::with_capacity(matrix.parts.len());
            for p in &matrix.parts {
                let s = if p.per_expert_stride == 0 {
                    p.shape.clone()
                } else if p.shape.len() == 1 {
                    vec![]
                } else {
                    p.shape[1..].to_vec()
                };
                part_shapes.push(s);
            }
            let mut map = BTreeMap::new();
            for (p, p_shape) in matrix.parts.iter().zip(&part_shapes) {
                let (off, len) = p.expert_range(local_expert);
                map.insert(
                    p.role.as_str(),
                    PartBytes {
                        dtype: &p.dtype,
                        shape: p_shape.as_slice(),
                        bytes: &slab_bytes[off..off + len],
                    },
                );
            }
            let decoded = decode(&Dtype::F32, &expert_shape, enc, &map).map_err(|e| {
                Magi2Error::Convert(format!(
                    "decode slab matrix {:?} expert {local_expert}: {e}",
                    matrix.tensor_key
                ))
            })?;
            Ok(elem::floats(&Dtype::F32, &decoded))
        }
    }
}

// ============================================================================
// Comprehensive Unit Tests (Preview 114B, Refiner 7B, Flagship 482B, Companions)
// ============================================================================

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use serde_json::json;

    use super::*;
    use crate::config::{
        COZY_ARCH_MAGI2_DIT, COZY_ARCH_MAGI2_PREVIEW, COZY_ARCH_MAGI2_REFINER,
        LocalWindowAttnConfig, MhcConfig, MoeConfig,
    };

    /// Write a valid `.safetensors` file from `(name, dtype, shape, raw_bytes)` entries.
    fn write_safetensors(path: &Path, tensors: &[(&str, Dtype, Vec<u64>, Vec<u8>)]) {
        let mut header = serde_json::Map::new();
        let mut offset = 0u64;
        for (name, dtype, shape, bytes) in tensors {
            let start = offset;
            let end = offset + bytes.len() as u64;
            offset = end;
            header.insert(
                (*name).to_owned(),
                json!({
                    "dtype": dtype.name(),
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        }
        let header_bytes = serde_json::to_vec(&Json::Object(header)).unwrap();
        let mut file = File::create(path).unwrap();
        file.write_all(&(header_bytes.len() as u64).to_le_bytes())
            .unwrap();
        file.write_all(&header_bytes).unwrap();
        for (_, _, _, bytes) in tensors {
            file.write_all(bytes).unwrap();
        }
        file.flush().unwrap();
    }

    fn write_index_json(dir: &Path, entries: &[(&str, &str)]) {
        let mut wm = serde_json::Map::new();
        for (k, shard) in entries {
            wm.insert((*k).to_owned(), Json::String((*shard).to_owned()));
        }
        let doc = json!({
            "metadata": { "total_size": 0 },
            "weight_map": wm,
        });
        fs::write(
            dir.join("model.safetensors.index.json"),
            serde_json::to_vec_pretty(&doc).unwrap(),
        )
        .unwrap();
    }

    fn det_f32(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        (0..len)
            .map(|_| {
                s = s
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let u = ((s >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
                u * scale
            })
            .collect()
    }

    fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
        f32_slice_to_bf16_le_bytes(vals)
    }

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        f32_slice_to_le_bytes(vals)
    }

    fn rel_rmse(a: &[f32], b: &[f32]) -> f64 {
        assert_eq!(a.len(), b.len());
        let (mut sse, mut energy) = (0.0_f64, 0.0_f64);
        for (&x, &y) in a.iter().zip(b) {
            let d = f64::from(x) - f64::from(y);
            sse += d * d;
            energy += f64::from(x) * f64::from(x);
        }
        if energy == 0.0 {
            0.0
        } else {
            (sse / energy).sqrt()
        }
    }

    /// Tiny 256-aligned Preview 114B topology (2 layers: layer 0 dense, layer 1 MoE with
    /// 2 heads × 4 experts, `d_head = 256`, `d_exp = 256`, `hidden = 512`) split across 4 shards
    /// mirroring upstream Preview where `W_gate` and `W_up` sit in DIFFERENT shards!
    fn synth_preview_config() -> Magi2Config {
        let mut cfg = Magi2Config::preview_114b();
        cfg.num_layers = 2;
        cfg.hidden_size = 512;
        cfg.head_dim = 128;
        cfg.num_heads_q = 4;
        cfg.num_heads_kv = 4;
        cfg.intermediate_size = 256;
        cfg.mm_layers = vec![0];
        cfg.video_in_channels = 16;
        cfg.audio_in_channels = 16;
        cfg.text_in_channels = 32;
        cfg.mhc = MhcConfig::preview();
        cfg.mhc.num_stream = 2;
        cfg.moe = Some(MoeConfig {
            num_experts: 4,
            top_k: 2,
            route_scale: 4.9,
            num_heads: 2,
            moe_layers: vec![1],
            expert_intermediate_size: 256,
            shared_expert_intermediate_size: 256,
            modality_specific_expert_intermediate_size: 256,
            split_merge_intermediate_size: None,
            has_split_merge_linear: true,
            route_norm: true,
            expert_layout: MoeExpertLayout::SeparateGateUp,
        });
        cfg.validate().unwrap();
        cfg
    }

    struct PreviewGroundTruth {
        w_gate_raw: Vec<f32>,
        w_up_raw: Vec<f32>,
        w_down_raw: Vec<f32>,
        qkv_l0: Vec<f32>,
        video_emb: Vec<f32>,
    }

    fn write_synth_preview_shards(dir: &Path, cfg: &Magi2Config) -> PreviewGroundTruth {
        let c = cfg.hidden_size;
        let d = cfg.head_dim;
        let hq = cfg.num_heads_q;
        let width = cfg.residual_width();
        let moe = cfg.moe.as_ref().unwrap();
        let total_e = moe.num_heads * moe.num_experts;
        let d_head = moe.head_dim(c);
        let d_exp = moe.expert_intermediate_size;

        let video_emb = det_f32(width * cfg.video_in_channels, 1, 0.25);
        let qkv_l0 = det_f32(NUM_MODALITY * 3 * hq * d * c, 2, 0.2);
        let w_gate_raw = det_f32(total_e * d_head * d_exp, 100, 0.3);
        let w_up_raw = det_f32(total_e * d_head * d_exp, 200, 0.3);
        let w_down_raw = det_f32(total_e * d_exp * d_head, 300, 0.3);

        // Shard 1: adapters + layer 0 dense
        let s1_name = "model-00001-of-00004.safetensors";
        let s1 = vec![
            (
                "pre_adapter.video_embedder.weight",
                Dtype::F32,
                vec![width as u64, cfg.video_in_channels as u64],
                f32_bytes(&video_emb),
            ),
            (
                "pre_adapter.video_embedder.bias",
                Dtype::F32,
                vec![width as u64],
                f32_bytes(&det_f32(width, 3, 0.05)),
            ),
            (
                "post_adapter.final_linear_video.weight",
                Dtype::F32,
                vec![cfg.video_in_channels as u64, width as u64],
                f32_bytes(&det_f32(cfg.video_in_channels * width, 4, 0.1)),
            ),
            (
                "post_adapter.final_norm_video.weight",
                Dtype::F32,
                vec![width as u64],
                f32_bytes(&vec![0.0_f32; width]),
            ),
            (
                "pre_adapter.rope.bands",
                Dtype::F32,
                vec![cfg.rope_num_bands() as u64],
                f32_bytes(&det_f32(cfg.rope_num_bands(), 5, 1.0)),
            ),
            (
                "block.layers.0.attention.pre_norm.weight",
                Dtype::F32,
                vec![(NUM_MODALITY * c) as u64],
                f32_bytes(&vec![0.0_f32; NUM_MODALITY * c]),
            ),
            (
                "block.layers.0.attention.linear_qkv.weight",
                Dtype::BF16,
                vec![(NUM_MODALITY * 3 * hq * d) as u64, c as u64],
                bf16_bytes(&qkv_l0),
            ),
            (
                "block.layers.0.attention.linear_proj.weight",
                Dtype::BF16,
                vec![(NUM_MODALITY * c) as u64, (hq * d) as u64],
                bf16_bytes(&det_f32(NUM_MODALITY * c * hq * d, 6, 0.1)),
            ),
            (
                "block.layers.0.attention.linear_g.weight",
                Dtype::BF16,
                vec![(NUM_MODALITY * hq) as u64, c as u64],
                bf16_bytes(&det_f32(NUM_MODALITY * hq * c, 7, 0.1)),
            ),
            (
                "block.layers.0.attention.sinks",
                Dtype::F32,
                vec![1, hq as u64],
                f32_bytes(&det_f32(hq, 8, 0.1)),
            ),
            (
                "block.layers.0.mlp.up_gate_proj.weight",
                Dtype::BF16,
                vec![(NUM_MODALITY * 2 * cfg.intermediate_size) as u64, c as u64],
                bf16_bytes(&det_f32(NUM_MODALITY * 2 * cfg.intermediate_size * c, 9, 0.1)),
            ),
            (
                "block.layers.0.mlp.down_proj.weight",
                Dtype::BF16,
                vec![(NUM_MODALITY * c) as u64, cfg.intermediate_size as u64],
                bf16_bytes(&det_f32(NUM_MODALITY * c * cfg.intermediate_size, 10, 0.1)),
            ),
        ];
        write_safetensors(&dir.join(s1_name), &s1);

        // Shard 2: layer 1 non-routed + router
        let s2_name = "model-00002-of-00004.safetensors";
        let s2 = vec![
            (
                "block.layers.1.attention.linear_qkv.weight",
                Dtype::BF16,
                vec![(3 * hq * d) as u64, c as u64],
                bf16_bytes(&det_f32(3 * hq * d * c, 11, 0.1)),
            ),
            (
                "block.layers.1.mlp.split_linear.weight",
                Dtype::BF16,
                vec![c as u64, c as u64],
                bf16_bytes(&det_f32(c * c, 12, 0.1)),
            ),
            (
                "block.layers.1.mlp.merge_linear.weight",
                Dtype::BF16,
                vec![c as u64, c as u64],
                bf16_bytes(&det_f32(c * c, 13, 0.1)),
            ),
            (
                "block.layers.1.mlp.shared_expert_fc1.weight",
                Dtype::BF16,
                vec![(2 * moe.shared_expert_intermediate_size) as u64, c as u64],
                bf16_bytes(&det_f32(2 * moe.shared_expert_intermediate_size * c, 14, 0.1)),
            ),
            (
                "block.layers.1.mlp.shared_expert_fc2.weight",
                Dtype::BF16,
                vec![c as u64, moe.shared_expert_intermediate_size as u64],
                bf16_bytes(&det_f32(c * moe.shared_expert_intermediate_size, 15, 0.1)),
            ),
            (
                "block.layers.1.mlp.moe_mlp.gate",
                Dtype::F32,
                vec![total_e as u64, d_head as u64],
                f32_bytes(&det_f32(total_e * d_head, 16, 0.1)),
            ),
            (
                "block.layers.1.mlp.moe_mlp.router.expert_bias",
                Dtype::F32,
                vec![total_e as u64],
                f32_bytes(&det_f32(total_e, 17, 0.05)),
            ),
            (
                "block.layers.1.mlp.moe_mlp.router.expert_bias_ema",
                Dtype::F32,
                vec![total_e as u64],
                f32_bytes(&det_f32(total_e, 18, 0.05)),
            ),
        ];
        write_safetensors(&dir.join(s2_name), &s2);

        // Shard 3: W_gate + W_down (mirrors upstream Preview shard 18!)
        let s3_name = "model-00003-of-00004.safetensors";
        let s3 = vec![
            (
                "block.layers.1.mlp.moe_mlp.W_gate",
                Dtype::BF16,
                vec![total_e as u64, d_head as u64, d_exp as u64],
                bf16_bytes(&w_gate_raw),
            ),
            (
                "block.layers.1.mlp.moe_mlp.W_down",
                Dtype::BF16,
                vec![total_e as u64, d_exp as u64, d_head as u64],
                bf16_bytes(&w_down_raw),
            ),
        ];
        write_safetensors(&dir.join(s3_name), &s3);

        // Shard 4: W_up in a SEPARATE shard (mirrors upstream Preview shard 19!)
        let s4_name = "model-00004-of-00004.safetensors";
        let s4 = vec![(
            "block.layers.1.mlp.moe_mlp.W_up",
            Dtype::BF16,
            vec![total_e as u64, d_head as u64, d_exp as u64],
            bf16_bytes(&w_up_raw),
        )];
        write_safetensors(&dir.join(s4_name), &s4);

        let mut index = Vec::new();
        for (name, _, _, _) in &s1 {
            index.push((*name, s1_name));
        }
        for (name, _, _, _) in &s2 {
            index.push((*name, s2_name));
        }
        for (name, _, _, _) in &s3 {
            index.push((*name, s3_name));
        }
        for (name, _, _, _) in &s4 {
            index.push((*name, s4_name));
        }
        write_index_json(dir, &index);

        PreviewGroundTruth {
            w_gate_raw,
            w_up_raw,
            w_down_raw,
            qkv_l0,
            video_emb,
        }
    }

    #[test]
    fn preview_114b_bf16_streaming_roundtrip_across_all_targets_and_shard_deletion() {
        let cfg = synth_preview_config();
        let moe = cfg.moe.as_ref().unwrap();
        let d_head = moe.head_dim(cfg.hidden_size);
        let d_exp = moe.expert_intermediate_size;

        for (target, max_rel_err, delete_shards) in [
            (Magi2QuantTarget::Bf16, 0.01, false),
            (Magi2QuantTarget::NvFp4, 0.12, false),
            (Magi2QuantTarget::W4a8ConvRot, 0.12, true),
            (Magi2QuantTarget::Int8ConvRot, 0.03, false),
            (Magi2QuantTarget::Int4ConvRot, 0.25, false),
        ] {
            let tmp = tempfile::tempdir().unwrap();
            let src_dir = tmp.path().join("src_preview");
            fs::create_dir_all(&src_dir).unwrap();
            let gt = write_synth_preview_shards(&src_dir, &cfg);
            let out_path = tmp.path().join(format!("preview_{}.cozytensors", target.as_str()));

            let mut opts = Magi2ConvertOptions::new(cfg.clone(), target);
            opts.experts_per_slab = Some(2);
            opts.delete_source_shards = delete_shards;
            // Apache 2.0 Preview needs ZERO attestation!
            assert!(opts.attestation.is_none());

            let report = convert_magi2_checkpoint(&src_dir, &out_path, opts).unwrap();
            assert_eq!(report.variant, Magi2Variant::Preview114B);
            assert_eq!(report.arch, COZY_ARCH_MAGI2_PREVIEW);
            assert_eq!(report.experts_per_slab, 2);
            // 1 MoE layer * 2 heads * (4 experts / 2 per slab) = 4 paired slabs.
            assert_eq!(report.routed_slab_count, 4);
            assert!(report.bf16_fallback_keys.is_empty());

            if delete_shards {
                assert_eq!(report.deleted_source_shards.len(), 4);
                for i in 1..=4 {
                    assert!(!src_dir.join(format!("model-{i:05}-of-00004.safetensors")).exists());
                }
            }

            // Open via Magi2CheckpointStore (Apache 2.0: attestation = None).
            let store = Magi2CheckpointStore::open(&out_path, None).unwrap();
            assert!(store.header().is_v2());
            assert_eq!(store.arch(), COZY_ARCH_MAGI2_PREVIEW);
            assert_eq!(store.variant(), Magi2Variant::Preview114B);
            assert_eq!(store.experts_per_slab(), Some(2));
            assert_eq!(store.all_slab_layouts().len(), 4);

            // Check F32 adapter bit-exact roundtrip.
            let loaded_emb = store.read_non_routed_f32("pre_adapter.video_embedder.weight").unwrap();
            assert_eq!(loaded_emb, gt.video_emb);

            // Check non-routed linear quantized error bound.
            let loaded_qkv = store
                .read_non_routed_f32("block.layers.0.attention.linear_qkv.weight")
                .unwrap();
            let qkv_err = rel_rmse(&gt.qkv_l0, &loaded_qkv);
            assert!(
                qkv_err <= max_rel_err,
                "{target:?} qkv rel_rmse {qkv_err} > {max_rel_err}"
            );

            // Check 4 KiB-aligned GroupSlabSpan + SplitHalves W_gate^T / W_up^T fusion accuracy!
            let span = store.slab_span_for(1, 1, 2, 2).unwrap();
            assert!(span.direct_aligned);
            assert_eq!(span.start % ALIGN, 0);
            assert_eq!(span.length % ALIGN, 0);
            assert!(span.length <= DEFAULT_MAX_SLAB_BYTES);

            let layout = store.slab_layout_for(1, 1, 2, 2).unwrap();
            assert_eq!(layout.gate_up_layout, SwiGlu7Layout::SplitHalves);
            let (dec_gu, dec_dn) = store.decode_slab_expert_f32(layout, 1).unwrap();

            // Expert (head=1, local=3) => global expert index = 1 * 4 + 3 = 7.
            let global_e = 7usize;
            let mut expected_gu = vec![0.0_f32; 2 * d_exp * d_head];
            for r in 0..d_head {
                for c_idx in 0..d_exp {
                    let g = gt.w_gate_raw[(global_e * d_head + r) * d_exp + c_idx];
                    let u = gt.w_up_raw[(global_e * d_head + r) * d_exp + c_idx];
                    expected_gu[c_idx * d_head + r] = elem::bf16(f32_to_bf16(g));
                    expected_gu[(d_exp + c_idx) * d_head + r] = elem::bf16(f32_to_bf16(u));
                }
            }
            let mut expected_dn = vec![0.0_f32; d_head * d_exp];
            for r in 0..d_exp {
                for c_idx in 0..d_head {
                    let v = gt.w_down_raw[(global_e * d_exp + r) * d_head + c_idx];
                    expected_dn[c_idx * d_exp + r] = elem::bf16(f32_to_bf16(v));
                }
            }

            let gu_err = rel_rmse(&expected_gu, &dec_gu);
            let dn_err = rel_rmse(&expected_dn, &dec_dn);
            if target == Magi2QuantTarget::Bf16 {
                assert_eq!(dec_gu, expected_gu, "BF16 W_gate_up transpose/fuse must be bit-exact");
                assert_eq!(dec_dn, expected_dn, "BF16 W_down transpose must be bit-exact");
            } else {
                assert!(
                    gu_err <= max_rel_err,
                    "{target:?} W_gate_up rel_rmse {gu_err} > {max_rel_err}"
                );
                assert!(
                    dn_err <= max_rel_err,
                    "{target:?} W_down rel_rmse {dn_err} > {max_rel_err}"
                );
            }

            #[cfg(feature = "cuda")]
            crate::gpu_backend::slabs_hold_what_is_stored(&store);

            // Verify DitMoeLayoutSpec integrates cleanly with strassen_model planner.
            let moe_spec = store.dit_moe_layout_spec().unwrap();
            moe_spec.validate().unwrap();
            assert_eq!(moe_spec.moe_heads, 2);
            assert_eq!(moe_spec.experts_per_head, 4);
        }
    }

    #[test]
    fn source_shards_outlive_a_conversion_that_fails_at_its_end() {
        let tmp = tempfile::tempdir().unwrap();
        let cfg = synth_preview_config();
        write_synth_preview_shards(tmp.path(), &cfg);
        // A folder in the output's place: all is written, only the last step fails.
        let output = tmp.path().join("taken.cozytensors");
        fs::create_dir_all(output.join("something")).unwrap();
        let mut opts = Magi2ConvertOptions::new(cfg, Magi2QuantTarget::Bf16);
        opts.delete_source_shards = true;
        assert!(convert_magi2_checkpoint(tmp.path(), &output, opts).is_err());
        for i in 1..=4 {
            assert!(tmp.path().join(format!("model-{i:05}-of-00004.safetensors")).exists(), "shard {i} is gone");
        }
    }

    #[test]
    fn preview_remote_lazy_shard_fetcher_streams_and_deletes_each_shard() {
        let cfg = synth_preview_config();
        let tmp = tempfile::tempdir().unwrap();
        let remote_origin = tmp.path().join("remote_origin");
        let work_dir = tmp.path().join("lazy_work");
        fs::create_dir_all(&remote_origin).unwrap();
        fs::create_dir_all(&work_dir).unwrap();

        write_synth_preview_shards(&remote_origin, &cfg);
        // Copy ONLY `model.safetensors.index.json` into `work_dir` — zero shards present locally!
        fs::copy(
            remote_origin.join("model.safetensors.index.json"),
            work_dir.join("model.safetensors.index.json"),
        )
        .unwrap();

        let fetched_count = Arc::new(AtomicUsize::new(0));
        let fetched_cb = Arc::clone(&fetched_count);
        let origin_cb = remote_origin.clone();

        let mut opts = Magi2ConvertOptions::new(cfg, Magi2QuantTarget::NvFp4);
        opts.experts_per_slab = Some(2);
        opts.delete_source_shards = true;
        opts.shard_fetcher = Some(Box::new(move |shard_name: &str, dst: &Path| {
            fetched_cb.fetch_add(1, Ordering::SeqCst);
            fs::copy(origin_cb.join(shard_name), dst)
                .map_err(|e| Magi2Error::Io(format!("mock fetch {shard_name}: {e}")))?;
            Ok(())
        }));

        let out_path = tmp.path().join("lazy_preview.cozytensors");
        let report = convert_magi2_checkpoint(&work_dir, &out_path, opts).unwrap();
        assert_eq!(fetched_count.load(Ordering::SeqCst), 4);
        assert_eq!(report.deleted_source_shards.len(), 4);
        for i in 1..=4 {
            assert!(!work_dir.join(format!("model-{i:05}-of-00004.safetensors")).exists());
        }

        let store = Magi2CheckpointStore::open(&out_path, None).unwrap();
        assert_eq!(store.arch(), COZY_ARCH_MAGI2_PREVIEW);
        assert_eq!(store.all_slab_layouts().len(), 4);
    }

    #[test]
    fn refiner_7b_bf16_roundtrip_and_unaligned_down_proj_bf16_fallback() {
        let mut cfg = Magi2Config::refiner_7b();
        cfg.num_layers = 2;
        cfg.hidden_size = 256;
        cfg.head_dim = 64;
        cfg.num_heads_q = 4;
        cfg.num_heads_kv = 2;
        // Intentionally non-multiple of 16 & 256 (mirrors real Refiner 7B `intermediate_size = 10920`!)
        cfg.intermediate_size = 264;
        cfg.mm_layers = vec![0];
        cfg.video_in_channels = 16;
        cfg.audio_in_channels = 16;
        cfg.text_in_channels = 32;
        cfg.local_window = Some(LocalWindowAttnConfig {
            local_attn_layers: vec![0, 1],
            ..LocalWindowAttnConfig::refiner_7b()
        });
        cfg.validate().unwrap();

        let tmp = tempfile::tempdir().unwrap();
        let src_dir = tmp.path().join("refiner_src");
        fs::create_dir_all(&src_dir).unwrap();

        let c = cfg.hidden_size;
        let q_size = cfg.num_heads_q * cfg.head_dim;
        let kv_size = cfg.num_heads_kv * cfg.head_dim;
        let inter = cfg.intermediate_size;
        let down_l1 = det_f32(c * inter, 77, 0.15);

        let shard1 = vec![
            (
                "pre_adapter.video_embedder.weight",
                Dtype::F32,
                vec![c as u64, cfg.video_in_channels as u64],
                f32_bytes(&det_f32(c * cfg.video_in_channels, 1, 0.1)),
            ),
            (
                "post_adapter.final_linear_video.weight",
                Dtype::F32,
                vec![cfg.video_in_channels as u64, c as u64],
                f32_bytes(&det_f32(cfg.video_in_channels * c, 2, 0.1)),
            ),
            (
                "block.layers.0.attention.linear_qkv.weight",
                Dtype::BF16,
                vec![(NUM_MODALITY * (q_size + 2 * kv_size)) as u64, c as u64],
                bf16_bytes(&det_f32(NUM_MODALITY * (q_size + 2 * kv_size) * c, 3, 0.1)),
            ),
            (
                "block.layers.0.mlp.up_gate_proj.weight",
                Dtype::BF16,
                vec![(NUM_MODALITY * 2 * inter) as u64, c as u64],
                bf16_bytes(&det_f32(NUM_MODALITY * 2 * inter * c, 4, 0.1)),
            ),
            (
                "block.layers.0.mlp.down_proj.weight",
                Dtype::BF16,
                vec![(NUM_MODALITY * c) as u64, inter as u64],
                bf16_bytes(&det_f32(NUM_MODALITY * c * inter, 5, 0.1)),
            ),
        ];
        let shard2 = vec![
            (
                "block.layers.1.attention.linear_qkv.weight",
                Dtype::BF16,
                vec![(q_size + 2 * kv_size) as u64, c as u64],
                bf16_bytes(&det_f32((q_size + 2 * kv_size) * c, 6, 0.1)),
            ),
            (
                "block.layers.1.mlp.up_gate_proj.weight",
                Dtype::BF16,
                vec![(2 * inter) as u64, c as u64],
                bf16_bytes(&det_f32(2 * inter * c, 7, 0.1)),
            ),
            (
                "block.layers.1.mlp.down_proj.weight",
                Dtype::BF16,
                vec![c as u64, inter as u64],
                bf16_bytes(&down_l1),
            ),
        ];
        write_safetensors(&src_dir.join("model-00001-of-00002.safetensors"), &shard1);
        write_safetensors(&src_dir.join("model-00002-of-00002.safetensors"), &shard2);
        let mut idx = Vec::new();
        for (k, _, _, _) in &shard1 {
            idx.push((*k, "model-00001-of-00002.safetensors"));
        }
        for (k, _, _, _) in &shard2 {
            idx.push((*k, "model-00002-of-00002.safetensors"));
        }
        write_index_json(&src_dir, &idx);

        let out_path = tmp.path().join("refiner_nvfp4.cozytensors");
        let opts = Magi2ConvertOptions::new(cfg, Magi2QuantTarget::NvFp4);
        let report = convert_magi2_checkpoint(&src_dir, &out_path, opts).unwrap();
        assert_eq!(report.variant, Magi2Variant::Refiner7B);
        assert_eq!(report.arch, COZY_ARCH_MAGI2_REFINER);
        assert_eq!(report.routed_slab_count, 0);
        // `down_proj` (cols=264, not divisible by 16) cleanly fell back to plain BF16!
        assert_eq!(
            report.bf16_fallback_keys,
            vec![
                "block.layers.0.mlp.down_proj.weight".to_owned(),
                "block.layers.1.mlp.down_proj.weight".to_owned(),
            ]
        );

        let store = Magi2CheckpointStore::open(&out_path, None).unwrap();
        assert_eq!(store.arch(), COZY_ARCH_MAGI2_REFINER);
        assert!(store.dit_moe_layout_spec().is_none());
        let qkv_t = store
            .read_non_routed_tensor("block.layers.1.attention.linear_qkv.weight")
            .unwrap();
        assert_eq!(qkv_t.encoding.as_ref().map(|e| e.scheme.as_str()), Some("nvfp4"));
        let down_t = store
            .read_non_routed_tensor("block.layers.1.mlp.down_proj.weight")
            .unwrap();
        assert!(down_t.encoding.is_none(), "unaligned down_proj stays plain BF16");
        let expected_bf16: Vec<f32> = down_l1
            .iter()
            .map(|&v| elem::bf16(f32_to_bf16(v)))
            .collect();
        assert_eq!(down_t.decode_f32().unwrap(), expected_bf16);
    }

    fn synth_flagship_config() -> Magi2Config {
        let mut cfg = Magi2Config::flagship_482b();
        cfg.num_layers = 2;
        cfg.hidden_size = 512;
        cfg.head_dim = 128;
        cfg.num_heads_q = 4;
        cfg.num_heads_kv = 2;
        cfg.intermediate_size = 256;
        cfg.mm_layers = vec![0];
        cfg.video_in_channels = 16;
        cfg.audio_in_channels = 16;
        cfg.text_in_channels = 32;
        cfg.mhc = MhcConfig::flagship();
        cfg.mhc.num_stream = 2;
        cfg.moe = Some(MoeConfig {
            num_experts: 4,
            top_k: 2,
            route_scale: 5.16,
            num_heads: 2,
            moe_layers: vec![1],
            expert_intermediate_size: 256,
            shared_expert_intermediate_size: 256,
            modality_specific_expert_intermediate_size: 256,
            split_merge_intermediate_size: Some(512),
            has_split_merge_linear: true,
            route_norm: true,
            expert_layout: MoeExpertLayout::PackedGateUp,
        });
        cfg.validate().unwrap();
        cfg
    }

    /// Encode a 2D FP32 matrix into verbatim `mesmertech/MAGI-2-NVFP4` wire format
    /// (`high_first` U8 nibbles + `cublas_128x4` F8_E4M3 scales + `multiply` F32 `scale_2`).
    fn make_mesmertech_nvfp4_2d(
        vals: &[f32],
        rows: usize,
        cols: usize,
    ) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<f32>) {
        let (canonical_parts, _) =
            quantize_2d_f32(vals, rows, cols, Magi2QuantTarget::NvFp4).unwrap();
        // Reference decode of canonical parts (expected lossless transcode output!).
        let enc = Magi2QuantTarget::NvFp4.encoding().unwrap();
        let shape = [rows as u64, cols as u64];
        let planned = planned_parts_for_encoding(&Dtype::F32, &shape, Some(&enc)).unwrap();
        let mut pmap = BTreeMap::new();
        for ((role, dtype, ps, _), b) in planned.iter().zip(&canonical_parts) {
            pmap.insert(
                role.as_str(),
                PartBytes {
                    dtype,
                    shape: ps.as_slice(),
                    bytes: b.as_slice(),
                },
            );
        }
        let decoded = decode(&Dtype::F32, &shape, &enc, &pmap).unwrap();
        let ref_f32 = elem::floats(&Dtype::F32, &decoded);

        // Convert canonical Cozy -> mesmertech wire (`low_first -> high_first`, `row_major -> cublas_128x4`).
        let mut w_high = canonical_parts[0].clone();
        transcode_nvfp4_high_to_low_nibbles(&mut w_high);
        let s_tiled = tile_nvfp4_cublas_128x4(&canonical_parts[1], rows, cols).unwrap();
        let s2 = canonical_parts[2].clone();
        (w_high, s_tiled, s2, ref_f32)
    }

    #[test]
    fn flagship_482b_mesmertech_nvfp4_license_gate_and_lossless_transcode() {
        let cfg = synth_flagship_config();
        let c = cfg.hidden_size;
        let width = cfg.residual_width();
        let moe = cfg.moe.as_ref().unwrap();
        let total_e = moe.num_heads * moe.num_experts;
        let d_head = moe.head_dim(c);
        let d_exp = moe.expert_intermediate_size;

        let tmp = tempfile::tempdir().unwrap();
        let src_dir = tmp.path().join("flagship_nvfp4_src");
        fs::create_dir_all(&src_dir).unwrap();

        // Shard 1: adapters
        let s1_name = "model-00001-of-00003.safetensors";
        let s1 = vec![(
            "pre_adapter.video_embedder.weight",
            Dtype::F32,
            vec![width as u64, cfg.video_in_channels as u64],
            f32_bytes(&det_f32(width * cfg.video_in_channels, 1, 0.1)),
        )];
        write_safetensors(&src_dir.join(s1_name), &s1);

        // Shard 2: layer 0 dense linear_proj in mesmertech NVFP4
        let s2_name = "model-00002-of-00003.safetensors";
        let lp_rows = NUM_MODALITY * c;
        let lp_cols = cfg.num_heads_q * cfg.head_dim;
        let (lp_w, lp_s, lp_s2, lp_ref) =
            make_mesmertech_nvfp4_2d(&det_f32(lp_rows * lp_cols, 20, 0.2), lp_rows, lp_cols);
        let cq_linear = br#"{"format": "nvfp4"}"#.to_vec();
        let s2 = vec![
            (
                "block.layers.0.attention.linear_proj.comfy_quant",
                Dtype::U8,
                vec![cq_linear.len() as u64],
                cq_linear.clone(),
            ),
            (
                "block.layers.0.attention.linear_proj.weight",
                Dtype::U8,
                vec![lp_rows as u64, (lp_cols / 2) as u64],
                lp_w,
            ),
            (
                "block.layers.0.attention.linear_proj.weight_scale",
                Dtype::F8_E4M3,
                vec![
                    lp_rows.next_multiple_of(128) as u64,
                    (lp_cols / 16).next_multiple_of(4) as u64,
                ],
                lp_s,
            ),
            (
                "block.layers.0.attention.linear_proj.weight_scale_2",
                Dtype::F32,
                vec![],
                lp_s2,
            ),
        ];
        write_safetensors(&src_dir.join(s2_name), &s2);

        // Shard 3: layer 1 MoE in mesmertech NVFP4 (`high_first` + `cublas_128x4`)
        let s3_name = "model-00003-of-00003.safetensors";
        let mut gu_w_all = Vec::new();
        let mut gu_s_all = Vec::new();
        let mut gu_s2_all = Vec::new();
        let mut gu_refs = Vec::new();
        let mut dn_w_all = Vec::new();
        let mut dn_s_all = Vec::new();
        let mut dn_s2_all = Vec::new();
        let mut dn_refs = Vec::new();

        for e in 0..total_e {
            let (gw, gs, gs2, gref) = make_mesmertech_nvfp4_2d(
                &det_f32(2 * d_exp * d_head, 1000 + e as u64, 0.25),
                2 * d_exp,
                d_head,
            );
            gu_w_all.extend_from_slice(&gw);
            gu_s_all.extend_from_slice(&gs);
            gu_s2_all.extend_from_slice(&gs2);
            gu_refs.push(gref);

            let (dw, ds, ds2, dref) = make_mesmertech_nvfp4_2d(
                &det_f32(d_head * d_exp, 2000 + e as u64, 0.25),
                d_head,
                d_exp,
            );
            dn_w_all.extend_from_slice(&dw);
            dn_s_all.extend_from_slice(&ds);
            dn_s2_all.extend_from_slice(&ds2);
            dn_refs.push(dref);
        }
        let cq_moe = format!(r#"{{"format": "nvfp4", "num_experts": {total_e}}}"#).into_bytes();
        let s3 = vec![
            (
                "block.layers.1.mlp.moe_mlp.router.weight",
                Dtype::F32,
                vec![total_e as u64, d_head as u64],
                f32_bytes(&det_f32(total_e * d_head, 30, 0.1)),
            ),
            (
                "block.layers.1.mlp.moe_mlp.router.expert_bias",
                Dtype::F32,
                vec![total_e as u64],
                f32_bytes(&det_f32(total_e, 31, 0.02)),
            ),
            (
                "block.layers.1.mlp.moe_mlp.W_gate_up.comfy_quant",
                Dtype::U8,
                vec![cq_moe.len() as u64],
                cq_moe.clone(),
            ),
            (
                "block.layers.1.mlp.moe_mlp.W_gate_up.weight",
                Dtype::U8,
                vec![total_e as u64, (2 * d_exp) as u64, (d_head / 2) as u64],
                gu_w_all,
            ),
            (
                "block.layers.1.mlp.moe_mlp.W_gate_up.weight_scale",
                Dtype::F8_E4M3,
                vec![
                    total_e as u64,
                    (2 * d_exp).next_multiple_of(128) as u64,
                    (d_head / 16).next_multiple_of(4) as u64,
                ],
                gu_s_all,
            ),
            (
                "block.layers.1.mlp.moe_mlp.W_gate_up.weight_scale_2",
                Dtype::F32,
                vec![total_e as u64],
                gu_s2_all,
            ),
            (
                "block.layers.1.mlp.moe_mlp.W_down.comfy_quant",
                Dtype::U8,
                vec![cq_moe.len() as u64],
                cq_moe,
            ),
            (
                "block.layers.1.mlp.moe_mlp.W_down.weight",
                Dtype::U8,
                vec![total_e as u64, d_head as u64, (d_exp / 2) as u64],
                dn_w_all,
            ),
            (
                "block.layers.1.mlp.moe_mlp.W_down.weight_scale",
                Dtype::F8_E4M3,
                vec![
                    total_e as u64,
                    d_head.next_multiple_of(128) as u64,
                    (d_exp / 16).next_multiple_of(4) as u64,
                ],
                dn_s_all,
            ),
            (
                "block.layers.1.mlp.moe_mlp.W_down.weight_scale_2",
                Dtype::F32,
                vec![total_e as u64],
                dn_s2_all,
            ),
        ];
        write_safetensors(&src_dir.join(s3_name), &s3);

        let mut idx = Vec::new();
        for (k, _, _, _) in &s1 {
            idx.push((*k, s1_name));
        }
        for (k, _, _, _) in &s2 {
            idx.push((*k, s2_name));
        }
        for (k, _, _, _) in &s3 {
            idx.push((*k, s3_name));
        }
        write_index_json(&src_dir, &idx);

        let out_path = tmp.path().join("flagship_nvfp4.cozytensors");

        // 1. MUST refuse Flagship 482B conversion without explicit NonCommercialAttestation!
        let refused_opts = Magi2ConvertOptions::new(cfg.clone(), Magi2QuantTarget::NvFp4);
        assert!(matches!(
            convert_magi2_checkpoint(&src_dir, &out_path, refused_opts),
            Err(Magi2Error::LicenseGate(_))
        ));
        assert!(!out_path.exists());

        // 2. With valid BYO non-commercial attestation, conversion succeeds losslessly!
        let att = NonCommercialAttestation::byo_non_commercial("/local/byo/mesmertech-nvfp4");
        let mut ok_opts = Magi2ConvertOptions::new(cfg.clone(), Magi2QuantTarget::NvFp4);
        ok_opts.attestation = Some(att.clone());
        ok_opts.experts_per_slab = Some(2);
        ok_opts.delete_source_shards = true;

        let report = convert_magi2_checkpoint(&src_dir, &out_path, ok_opts).unwrap();
        assert_eq!(report.variant, Magi2Variant::Flagship482B);
        assert_eq!(report.arch, COZY_ARCH_MAGI2_DIT);
        assert_eq!(report.source_format, Magi2SourceFormat::MesmertechNvFp4);
        assert_eq!(report.deleted_source_shards.len(), 3);

        // 3. Opening Flagship `.cozytensors` without attestation MUST ALSO be refused loudly!
        assert!(matches!(
            Magi2CheckpointStore::open(&out_path, None),
            Err(Magi2Error::LicenseGate(_))
        ));

        // 4. Open with valid attestation and verify BIT-EXACT lossless transcode (`0.0` error)!
        let store = Magi2CheckpointStore::open(&out_path, Some(&att)).unwrap();
        assert_eq!(store.arch(), COZY_ARCH_MAGI2_DIT);
        let loaded_lp = store
            .read_non_routed_tensor("block.layers.0.attention.linear_proj.weight")
            .unwrap();
        assert_eq!(
            loaded_lp.encoding.as_ref(),
            Some(&Encoding::nvfp4(
                GlobalScale::Multiply,
                NibbleOrder::LowFirst,
                ScaleLayout::RowMajor,
            ))
        );
        // Bit-for-bit identical decoded floats prove zero loss from high_first/cublas_128x4 transcode!
        assert_eq!(loaded_lp.decode_f32().unwrap(), lp_ref);

        for head in 0..moe.num_heads {
            for e in 0..moe.num_experts {
                let layout = store.slab_layout_containing_expert(1, head, e).unwrap();
                assert!(layout.direct_aligned);
                let local_e = e - layout.expert_start;
                let (dec_gu, dec_dn) = store.decode_slab_expert_f32(layout, local_e).unwrap();
                let global_e = head * moe.num_experts + e;
                assert_eq!(dec_gu, gu_refs[global_e], "lossless W_gate_up expert {global_e}");
                assert_eq!(dec_dn, dn_refs[global_e], "lossless W_down expert {global_e}");
            }
        }
    }

    #[test]
    fn flagship_482b_mesmertech_w4a8_lossless_passthrough() {
        let cfg = synth_flagship_config();
        let c = cfg.hidden_size;
        let width = cfg.residual_width();
        let moe = cfg.moe.as_ref().unwrap();
        let total_e = moe.num_heads * moe.num_experts;
        let d_head = moe.head_dim(c);
        let d_exp = moe.expert_intermediate_size;

        let tmp = tempfile::tempdir().unwrap();
        let src_dir = tmp.path().join("flagship_w4a8_src");
        fs::create_dir_all(&src_dir).unwrap();

        let cq_linear =
            br#"{"format": "asym_w4a8_int8", "convrot": true, "convrot_groupsize": 256, "group_size": 16}"#
                .to_vec();
        let cq_moe = format!(
            r#"{{"format": "asym_w4a8_int8", "convrot": true, "convrot_groupsize": 256, "group_size": 16, "num_experts": {total_e}}}"#
        )
        .into_bytes();

        // Synthesize verbatim mesmertech W4A8 linear + MoE using Cozy's exact W4A8 encoder.
        let lp_rows = c;
        let lp_cols = c;
        let (lp_parts, _) = quantize_2d_f32(
            &det_f32(lp_rows * lp_cols, 50, 0.2),
            lp_rows,
            lp_cols,
            Magi2QuantTarget::W4a8ConvRot,
        )
        .unwrap();

        let mut gu_w = Vec::new();
        let mut gu_rel = Vec::new();
        let mut gu_sc = Vec::new();
        let mut gu_cb = Vec::new();
        let mut dn_w = Vec::new();
        let mut dn_rel = Vec::new();
        let mut dn_sc = Vec::new();
        let mut dn_cb = Vec::new();

        for e in 0..total_e {
            let (gp, _) = quantize_2d_f32(
                &det_f32(2 * d_exp * d_head, 500 + e as u64, 0.2),
                2 * d_exp,
                d_head,
                Magi2QuantTarget::W4a8ConvRot,
            )
            .unwrap();
            gu_w.extend_from_slice(&gp[0]);
            gu_rel.extend_from_slice(&gp[1]);
            gu_sc.extend_from_slice(&gp[2]);
            if e == 0 {
                gu_cb = gp[3].clone();
            }

            let (dp, _) = quantize_2d_f32(
                &det_f32(d_head * d_exp, 600 + e as u64, 0.2),
                d_head,
                d_exp,
                Magi2QuantTarget::W4a8ConvRot,
            )
            .unwrap();
            dn_w.extend_from_slice(&dp[0]);
            dn_rel.extend_from_slice(&dp[1]);
            dn_sc.extend_from_slice(&dp[2]);
            if e == 0 {
                dn_cb = dp[3].clone();
            }
        }

        let shard = vec![
            (
                "pre_adapter.video_embedder.weight",
                Dtype::F32,
                vec![width as u64, cfg.video_in_channels as u64],
                f32_bytes(&det_f32(width * cfg.video_in_channels, 1, 0.1)),
            ),
            (
                "block.layers.1.mlp.split_linear.comfy_quant",
                Dtype::U8,
                vec![cq_linear.len() as u64],
                cq_linear,
            ),
            (
                "block.layers.1.mlp.split_linear.weight",
                Dtype::I8,
                vec![lp_rows as u64, (lp_cols / 2) as u64],
                lp_parts[0].clone(),
            ),
            (
                "block.layers.1.mlp.split_linear.weight_s_rel",
                Dtype::F8_E4M3,
                vec![lp_rows as u64, (lp_cols / 16) as u64],
                lp_parts[1].clone(),
            ),
            (
                "block.layers.1.mlp.split_linear.weight_s_channel",
                Dtype::F32,
                vec![lp_rows as u64],
                lp_parts[2].clone(),
            ),
            (
                "block.layers.1.mlp.split_linear.weight_codebook",
                Dtype::F32,
                vec![16],
                lp_parts[3].clone(),
            ),
            (
                "block.layers.1.mlp.moe_mlp.W_gate_up.comfy_quant",
                Dtype::U8,
                vec![cq_moe.len() as u64],
                cq_moe.clone(),
            ),
            (
                "block.layers.1.mlp.moe_mlp.W_gate_up.weight",
                Dtype::I8,
                vec![total_e as u64, (2 * d_exp) as u64, (d_head / 2) as u64],
                gu_w.clone(),
            ),
            (
                "block.layers.1.mlp.moe_mlp.W_gate_up.weight_s_rel",
                Dtype::F8_E4M3,
                vec![total_e as u64, (2 * d_exp) as u64, (d_head / 16) as u64],
                gu_rel.clone(),
            ),
            (
                "block.layers.1.mlp.moe_mlp.W_gate_up.weight_s_channel",
                Dtype::F32,
                vec![total_e as u64, (2 * d_exp) as u64],
                gu_sc.clone(),
            ),
            (
                "block.layers.1.mlp.moe_mlp.W_gate_up.weight_codebook",
                Dtype::F32,
                vec![16],
                gu_cb.clone(),
            ),
            (
                "block.layers.1.mlp.moe_mlp.W_down.comfy_quant",
                Dtype::U8,
                vec![cq_moe.len() as u64],
                cq_moe,
            ),
            (
                "block.layers.1.mlp.moe_mlp.W_down.weight",
                Dtype::I8,
                vec![total_e as u64, d_head as u64, (d_exp / 2) as u64],
                dn_w.clone(),
            ),
            (
                "block.layers.1.mlp.moe_mlp.W_down.weight_s_rel",
                Dtype::F8_E4M3,
                vec![total_e as u64, d_head as u64, (d_exp / 16) as u64],
                dn_rel,
            ),
            (
                "block.layers.1.mlp.moe_mlp.W_down.weight_s_channel",
                Dtype::F32,
                vec![total_e as u64, d_head as u64],
                dn_sc,
            ),
            (
                "block.layers.1.mlp.moe_mlp.W_down.weight_codebook",
                Dtype::F32,
                vec![16],
                dn_cb,
            ),
        ];
        write_safetensors(&src_dir.join("model.safetensors"), &shard);

        let att = NonCommercialAttestation::byo_non_commercial("/local/byo/mesmertech-w4a8");
        let mut opts = Magi2ConvertOptions::new(cfg, Magi2QuantTarget::W4a8ConvRot);
        opts.attestation = Some(att.clone());
        opts.experts_per_slab = Some(4);

        let out_path = tmp.path().join("flagship_w4a8.cozytensors");
        let report = convert_magi2_checkpoint(&src_dir, &out_path, opts).unwrap();
        assert_eq!(report.source_format, Magi2SourceFormat::MesmertechW4a8ConvRot);
        assert_eq!(report.routed_slab_count, 2);

        let store = Magi2CheckpointStore::open(&out_path, Some(&att)).unwrap();
        let split_t = store
            .read_non_routed_tensor("block.layers.1.mlp.split_linear.weight")
            .unwrap();
        assert_eq!(split_t.encoding, Some(Encoding::w4a8_convrot(256)));
        assert_eq!(split_t.part("weight").unwrap().bytes, lp_parts[0]);
        assert_eq!(split_t.part("group_scale").unwrap().bytes, lp_parts[1]);
        assert_eq!(split_t.part("scale").unwrap().bytes, lp_parts[2]);
        assert_eq!(split_t.part("codebook").unwrap().bytes, lp_parts[3]);

        // Verify slab bytes match raw source bytes losslessly for head 0 (`e = 0..4`).
        let h0_layout = store.slab_layout_for(1, 0, 0, 4).unwrap();
        let slab_buf = store.read_slab_bytes(h0_layout).unwrap();
        let w_slice = h0_layout.w_gate_up.part("weight").unwrap();
        let expected_h0_len = 4 * (2 * d_exp) * (d_head / 2);
        assert_eq!(
            &slab_buf[w_slice.slab_offset as usize..w_slice.slab_offset as usize + expected_h0_len],
            &gu_w[..expected_h0_len]
        );
    }

    #[test]
    fn flagship_482b_mesmertech_int4_convrot_lossless_passthrough() {
        let cfg = synth_flagship_config();
        let c = cfg.hidden_size;
        let width = cfg.residual_width();
        let moe = cfg.moe.as_ref().unwrap();
        let total_e = moe.num_heads * moe.num_experts;
        let d_head = moe.head_dim(c);
        let d_exp = moe.expert_intermediate_size;

        let tmp = tempfile::tempdir().unwrap();
        let src_dir = tmp.path().join("flagship_int4_src");
        fs::create_dir_all(&src_dir).unwrap();

        let cq_linear =
            br#"{"format": "convrot_w4a4", "convrot": true, "convrot_groupsize": 256, "quant_group_size": 64}"#
                .to_vec();
        let cq_moe = format!(
            r#"{{"format": "convrot_w4a4", "convrot": true, "convrot_groupsize": 256, "quant_group_size": 64, "num_experts": {total_e}}}"#
        )
        .into_bytes();

        let (lp_w, lp_s, _) = quantize_int4_convrot256(&det_f32(c * c, 81, 0.25), c, c).unwrap();
        let mut gu_w = Vec::new();
        let mut gu_s = Vec::new();
        let mut dn_w = Vec::new();
        let mut dn_s = Vec::new();
        for e in 0..total_e {
            let (gw, gs, _) = quantize_int4_convrot256(
                &det_f32(2 * d_exp * d_head, 700 + e as u64, 0.2),
                2 * d_exp,
                d_head,
            )
            .unwrap();
            gu_w.extend_from_slice(&gw);
            gu_s.extend_from_slice(&gs);
            let (dw, ds, _) = quantize_int4_convrot256(
                &det_f32(d_head * d_exp, 800 + e as u64, 0.2),
                d_head,
                d_exp,
            )
            .unwrap();
            dn_w.extend_from_slice(&dw);
            dn_s.extend_from_slice(&ds);
        }

        let shard = vec![
            (
                "pre_adapter.video_embedder.weight",
                Dtype::F32,
                vec![width as u64, cfg.video_in_channels as u64],
                f32_bytes(&det_f32(width * cfg.video_in_channels, 1, 0.1)),
            ),
            (
                "block.layers.1.mlp.split_linear.comfy_quant",
                Dtype::U8,
                vec![cq_linear.len() as u64],
                cq_linear,
            ),
            (
                "block.layers.1.mlp.split_linear.weight",
                Dtype::I8,
                vec![c as u64, (c / 2) as u64],
                lp_w.clone(),
            ),
            (
                "block.layers.1.mlp.split_linear.weight_scale",
                Dtype::F32,
                vec![c as u64],
                lp_s.clone(),
            ),
            (
                "block.layers.1.mlp.moe_mlp.W_gate_up.comfy_quant",
                Dtype::U8,
                vec![cq_moe.len() as u64],
                cq_moe.clone(),
            ),
            (
                "block.layers.1.mlp.moe_mlp.W_gate_up.weight",
                Dtype::I8,
                vec![total_e as u64, (2 * d_exp) as u64, (d_head / 2) as u64],
                gu_w.clone(),
            ),
            (
                "block.layers.1.mlp.moe_mlp.W_gate_up.weight_scale",
                Dtype::F32,
                vec![total_e as u64, (2 * d_exp) as u64],
                gu_s.clone(),
            ),
            (
                "block.layers.1.mlp.moe_mlp.W_down.comfy_quant",
                Dtype::U8,
                vec![cq_moe.len() as u64],
                cq_moe,
            ),
            (
                "block.layers.1.mlp.moe_mlp.W_down.weight",
                Dtype::I8,
                vec![total_e as u64, d_head as u64, (d_exp / 2) as u64],
                dn_w,
            ),
            (
                "block.layers.1.mlp.moe_mlp.W_down.weight_scale",
                Dtype::F32,
                vec![total_e as u64, d_head as u64],
                dn_s,
            ),
        ];
        write_safetensors(&src_dir.join("model.safetensors"), &shard);

        let att = NonCommercialAttestation::byo_non_commercial("/local/byo/mesmertech-int4");
        let mut opts = Magi2ConvertOptions::new(cfg, Magi2QuantTarget::Int4ConvRot);
        opts.attestation = Some(att.clone());
        opts.experts_per_slab = Some(2);

        let out_path = tmp.path().join("flagship_int4.cozytensors");
        let report = convert_magi2_checkpoint(&src_dir, &out_path, opts).unwrap();
        assert_eq!(report.source_format, Magi2SourceFormat::MesmertechInt4ConvRot);
        assert_eq!(report.routed_slab_count, 4);

        let store = Magi2CheckpointStore::open(&out_path, Some(&att)).unwrap();
        let split_t = store
            .read_non_routed_tensor("block.layers.1.mlp.split_linear.weight")
            .unwrap();
        assert_eq!(split_t.encoding, Some(Encoding::int4_convrot(256)));
        assert_eq!(split_t.part("weight").unwrap().bytes, lp_w);
        assert_eq!(split_t.part("scale").unwrap().bytes, lp_s);

        let layout = store.slab_layout_for(1, 0, 0, 2).unwrap();
        assert!(layout.direct_aligned);
        let slab_buf = store.read_slab_bytes(layout).unwrap();
        let w_slice = layout.w_gate_up.part("weight").unwrap();
        let expected_len = 2 * (2 * d_exp) * (d_head / 2);
        assert_eq!(
            &slab_buf[w_slice.slab_offset as usize..w_slice.slab_offset as usize + expected_len],
            &gu_w[..expected_len]
        );
    }

    #[test]
    fn companion_safetensors_file_reader_reads_full_and_sliced_tensors() {
        let tmp = tempfile::tempdir().unwrap();
        let stats_path = tmp.path().join("audio_latent_stats.safetensors");
        let mean = det_f32(64, 7, 1.0);
        let std = det_f32(64, 8, 0.5);
        write_safetensors(
            &stats_path,
            &[
                ("mean", Dtype::F32, vec![64], f32_bytes(&mean)),
                ("std", Dtype::F32, vec![64], f32_bytes(&std)),
            ],
        );
        let reader = SafetensorsFileReader::open(&stats_path).unwrap();
        assert_eq!(reader.len(), 2);
        assert_eq!(reader.read_f32("mean").unwrap(), mean);
        assert_eq!(reader.read_f32("std").unwrap(), std);
        // Slice read of elements [10..20]
        let slice_bytes = reader.read_slice_bytes("mean", 10 * 4, 10 * 4).unwrap();
        let slice_f32 = elem::floats(&Dtype::F32, &slice_bytes);
        assert_eq!(slice_f32, mean[10..20]);
    }

    #[test]
    fn nvfp4_cublas_128x4_and_nibble_transcode_matches_cozytensors_decode_on_partial_tiles() {
        // Deliberately pick non-multiples of 128 rows and 4 block-columns (w = 5 => padded_w = 8).
        let (rows, cols) = (130usize, 80usize);
        let vals = det_f32(rows * cols, 4242, 0.5);
        let (w_high, s_tiled, s2, canonical_ref) = make_mesmertech_nvfp4_2d(&vals, rows, cols);

        // Decode the mesmertech wire bytes directly via `cozytensors::format::decode` with
        // `(HighFirst, Cublas128x4)` and verify bit-exact equality with our transcoded
        // `(LowFirst, RowMajor)` decode!
        let wire_enc = Encoding::nvfp4(
            GlobalScale::Multiply,
            NibbleOrder::HighFirst,
            ScaleLayout::Cublas128x4,
        );
        let shape = [rows as u64, cols as u64];
        let s_tiled_shape = [
            rows.next_multiple_of(128) as u64,
            (cols / 16).next_multiple_of(4) as u64,
        ];
        let wire_parts = BTreeMap::from([
            (
                "weight",
                PartBytes {
                    dtype: &Dtype::F4,
                    shape: &shape,
                    bytes: &w_high,
                },
            ),
            (
                "scale",
                PartBytes {
                    dtype: &Dtype::F8_E4M3,
                    shape: &s_tiled_shape,
                    bytes: &s_tiled,
                },
            ),
            (
                "scale_2",
                PartBytes {
                    dtype: &Dtype::F32,
                    shape: &[],
                    bytes: &s2,
                },
            ),
        ]);
        let wire_decoded =
            elem::floats(&Dtype::F32, &decode(&Dtype::F32, &shape, &wire_enc, &wire_parts).unwrap());
        assert_eq!(wire_decoded, canonical_ref);

        // Now run our lossless wire -> canonical transcode functions and verify bit-exact match.
        let mut w_low = w_high;
        transcode_nvfp4_high_to_low_nibbles(&mut w_low);
        let s_rm = untile_nvfp4_cublas_128x4(&s_tiled, rows, cols).unwrap();
        let canon_enc = Encoding::nvfp4(
            GlobalScale::Multiply,
            NibbleOrder::LowFirst,
            ScaleLayout::RowMajor,
        );
        let s_rm_shape = [rows as u64, (cols / 16) as u64];
        let canon_parts = BTreeMap::from([
            (
                "weight",
                PartBytes {
                    dtype: &Dtype::F4,
                    shape: &shape,
                    bytes: &w_low,
                },
            ),
            (
                "scale",
                PartBytes {
                    dtype: &Dtype::F8_E4M3,
                    shape: &s_rm_shape,
                    bytes: &s_rm,
                },
            ),
            (
                "scale_2",
                PartBytes {
                    dtype: &Dtype::F32,
                    shape: &[],
                    bytes: &s2,
                },
            ),
        ]);
        let transcoded_decoded = elem::floats(
            &Dtype::F32,
            &decode(&Dtype::F32, &shape, &canon_enc, &canon_parts).unwrap(),
        );
        assert_eq!(transcoded_decoded, wire_decoded);
    }
}
