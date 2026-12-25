//! Closed exhaustive execution layout contract (`tfs-315`).
//!
//! Runtime weight loaders (`strassen`, models) MUST validate every tensor through
//! [`ExecLayout::validate_canonical`] before binding raw stored bytes onto a GPU kernel.
//! Non-canonical wire encodings — such as ComfyUI NVFP4 (`nibble_order="high_first"`,
//! `scale_layout="cublas_128x4"`) or compressed-tensors reciprocal NVFP4
//! (`global_scale="divide"`) — are loudly refused instead of silently corrupting inference.

use std::collections::{BTreeMap, BTreeSet};

use crate::format::{Body, Dtype, Encoding, Error, Header, Metadata, Part, Result, Tensor, Value};

/// Valid ConvRot power-of-four block sizes (`H_B`, `cozytensors/1` spec §6).
const CONVROT_ROTATION_SIZES: &[u64] = &[4, 16, 64, 256, 1024, 4096, 16384, 65536];

/// Row-end element padding assumed by ggml-cuda MMQ/MMVQ kernels (`MATRIX_ROW_PADDING`,
/// `ggml-cuda/common.cuh`). Every quantized tensor whose last dimension `ne0` is not divisible by
/// `512` MUST reserve a zeroed trailing tail of `GgmlQuant::row_tail_bytes(ne0)` bytes past its
/// payload so MMQ/MMVQ kernels never read out-of-bounds or uninitialized NaN values (`tfs-315` Q4).
pub const GGML_MATRIX_ROW_PADDING: u64 = 512;

/// Canonical GGML block quantization variants for unified LLM `.cozytensors` lanes (`tfs-315`).
///
/// Those kernels compute with: what Cozy's Q4_K_M and Q8_0 recipes write, including their
/// shape fallbacks (`Q5_0` for `Q4_K`, `Q5_1` for `Q5_K`), and older GGUFs' `Q4_0` and `Q4_1`. Unquantized small/unaligned tensors
/// (`F16`, `F32`, `BF16`) use [`ExecLayout::Plain`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GgmlQuant {
    /// `ggml.q8_0`: 32-element blocks, 34-byte structs (`F16` scale + `I8[32]`).
    Q8_0,
    /// `ggml.q4_0`: 32-element blocks, 18-byte structs (`F16` scale + 32 nibbles).
    Q4_0,
    /// `ggml.q4_1`: 32-element blocks, 20-byte structs (`F16` scale and min + 32 nibbles).
    Q4_1,
    /// `ggml.q5_0`: 32-element blocks, 22-byte structs (Q4_K shape fallback when `ne0 % 256 != 0`).
    Q5_0,
    /// `ggml.q5_1`: 32-element blocks, 24-byte structs (Q5_K shape fallback when `ne0 % 256 != 0`).
    Q5_1,
    /// `ggml.q4_k`: 256-element super-blocks, 144-byte structs.
    Q4K,
    /// `ggml.q5_k`: 256-element super-blocks, 176-byte structs.
    Q5K,
    /// `ggml.q6_k`: 256-element super-blocks, 210-byte structs.
    Q6K,
}

impl GgmlQuant {
    /// All canonical GGML quantization variants in closed order.
    pub const ALL: &'static [Self] = &[
        Self::Q8_0,
        Self::Q4_0,
        Self::Q4_1,
        Self::Q5_0,
        Self::Q5_1,
        Self::Q4K,
        Self::Q5K,
        Self::Q6K,
    ];

    /// Canonical `cozytensors/1` scheme name for this GGML quantization variant.
    pub const fn scheme_name(self) -> &'static str {
        match self {
            Self::Q8_0 => "ggml.q8_0",
            Self::Q4_0 => "ggml.q4_0",
            Self::Q4_1 => "ggml.q4_1",
            Self::Q5_0 => "ggml.q5_0",
            Self::Q5_1 => "ggml.q5_1",
            Self::Q4K => "ggml.q4_k",
            Self::Q5K => "ggml.q5_k",
            Self::Q6K => "ggml.q6_k",
        }
    }

    /// Parse a canonical GGML scheme name.
    pub fn from_scheme(scheme: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|quant| quant.scheme_name() == scheme)
    }

    /// Number of logical scalar elements encoded by one GGML block struct (`n` in spec §6).
    pub const fn block_size(self) -> u64 {
        match self {
            Self::Q8_0 | Self::Q4_0 | Self::Q4_1 | Self::Q5_0 | Self::Q5_1 => 32,
            Self::Q4K | Self::Q5K | Self::Q6K => 256,
        }
    }

    /// Physical byte size of one GGML block struct (`S` in spec §6).
    pub const fn struct_bytes(self) -> u64 {
        match self {
            Self::Q8_0 => 34,
            Self::Q4_0 => 18,
            Self::Q4_1 => 20,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
        }
    }

    /// The values of whole `blocks`, as `llama.cpp` reads them.
    pub fn dequantize(self, blocks: &[u8], values: &mut [f32]) {
        let known = crate::format::decode::ggml::STRUCTS.iter().find(|known| self.scheme_name().strip_prefix("ggml.") == Some(known.name));
        let kind = known.expect("every ggml encoding that runs has a decoder");
        for (block, values) in blocks.chunks_exact(kind.size).zip(values.chunks_exact_mut(kind.n)) {
            (kind.decode)(block, values);
        }
    }

    /// Required zeroed trailing byte count past the end of a GGML tensor whose row width is
    /// `row_elements` (`ne0`) so ggml-cuda MMQ/MMVQ kernels can safely read up to
    /// [`GGML_MATRIX_ROW_PADDING`] (512 elements) past `ne0`.
    ///
    /// Returns `None` if `row_elements == 0` or `row_elements` is not whole blocks of
    /// [`Self::block_size`].
    pub const fn row_tail_bytes(self, row_elements: u64) -> Option<u64> {
        let block = self.block_size();
        if row_elements == 0 || row_elements % block != 0 {
            return None;
        }
        let rem = row_elements % GGML_MATRIX_ROW_PADDING;
        if rem == 0 {
            return Some(0);
        }
        let pad_elems = GGML_MATRIX_ROW_PADDING - rem;
        Some((pad_elems / block) * self.struct_bytes())
    }
}

/// Uniform-stride placement contract for stacked MoE expert tensors (`[E, ..., ne0]`, rank >= 3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GgmlExpertStack {
    /// Number of experts stacked contiguously along axis 0 (`shape[0]`).
    pub expert_count: u64,
    /// Number of quantized rows per expert (`product(shape[1..rank-1])`).
    pub rows_per_expert: u64,
    /// Constant byte stride between consecutive experts (`rows_per_expert * row_bytes`).
    pub expert_stride_bytes: u64,
    /// Constant block-struct stride between consecutive experts (checked `u32` for `mmvq.cu`).
    pub expert_stride_blocks: u32,
}

/// Validated device placement geometry for a canonical [`ExecLayout::Ggml`] tensor (`tfs-315` Q4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GgmlPlacement {
    pub quant: GgmlQuant,
    /// Logical inner row width (`ne0`, always non-zero and divisible by `quant.block_size()`).
    pub row_elements: u64,
    /// Exact encoded byte length of one row (`(ne0 / block_size) * struct_bytes`).
    pub row_bytes: u64,
    /// Total rows across all leading dimensions (`product(shape[..rank-1])`).
    pub total_rows: u64,
    /// Exact stored `"blocks"` payload length (`total_rows * row_bytes`).
    pub data_bytes: u64,
    /// Required zeroed trailing bytes past `data_bytes` for [`GGML_MATRIX_ROW_PADDING`] (512 elems).
    pub zeroed_tail_bytes: u64,
    /// Minimum device backing allocation (`data_bytes + zeroed_tail_bytes`).
    pub alloc_bytes: u64,
    /// Present for rank >= 3 stacked MoE expert weights (`[E, ..., ne0]`).
    pub moe_experts: Option<GgmlExpertStack>,
}

/// Verify that `backing` holds at least `placement.alloc_bytes` bytes and that every byte in the
/// [`GGML_MATRIX_ROW_PADDING`] trailing tail `[data_bytes .. alloc_bytes]` is zero (`0x00`).
pub fn validate_ggml_row_tail_zeroed(placement: &GgmlPlacement, backing: &[u8]) -> Result<()> {
    let alloc = usize::try_from(placement.alloc_bytes).map_err(|_| {
        Error::Decode(format!(
            "{}: alloc_bytes {} exceeds host usize",
            placement.quant.scheme_name(),
            placement.alloc_bytes
        ))
    })?;
    let data = usize::try_from(placement.data_bytes).map_err(|_| {
        Error::Decode(format!(
            "{}: data_bytes {} exceeds host usize",
            placement.quant.scheme_name(),
            placement.data_bytes
        ))
    })?;
    if backing.len() < alloc {
        return Err(Error::Decode(format!(
            "{}: backing buffer length {} is smaller than required {} bytes ({} payload + {} zeroed 512-elem row tail)",
            placement.quant.scheme_name(),
            backing.len(),
            alloc,
            data,
            placement.zeroed_tail_bytes
        )));
    }
    if let Some((idx, &byte)) = backing[data..alloc]
        .iter()
        .enumerate()
        .find(|(_, b)| **b != 0)
    {
        return Err(Error::Decode(format!(
            "{}: non-zero byte 0x{byte:02x} at tail offset {} (512-element row tail [{data}..{alloc}) must be zeroed)",
            placement.quant.scheme_name(),
            data + idx
        )));
    }
    Ok(())
}

/// Closed exhaustive set of canonical GPU execution weight layouts accepted directly by the
/// native Cozy runtime without offline transcoding.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ExecLayout {
    /// Unencoded row-major little-endian tensor in a known element [`Dtype`].
    Plain(Dtype),
    /// Canonical `int8.convrot` (`rotation="kron_regular_h4"`, power-of-four `rotation_size`).
    Int8ConvRot,
    /// FP8 codes with a single scale for the entire tensor.
    Fp8Tensorwise,
    /// Canonical parameter-free `fp8.rowwise`.
    Fp8Rowwise,
    /// Canonical Cozy `nvfp4`: `block_size=16`, `nibble_order="low_first"`,
    /// `scale_layout="row_major"`, `global_scale="multiply"`.
    Nvfp4,
    /// Canonical Cozy `svdq.nvfp4`: canonical NVFP4 params + `pre_quant_scale` + low-rank branch.
    SvdqNvfp4,
    /// Canonical Cozy `w4a8.convrot`: `group_size=16`, `rotation="kron_regular_h4"`,
    /// power-of-four `rotation_size`.
    W4a8ConvRot,
    /// Canonical GGML block quantization lane (`q4_k`, `q5_k`, `q6_k`, `q8_0`, plus fallbacks
    /// `q5_0` and `q5_1`) for unified LLM `.cozytensors` execution (`tfs-315`).
    Ggml(GgmlQuant),
}

impl ExecLayout {
    /// Validate that every tensor in `header` conforms strictly to a canonical [`ExecLayout`].
    ///
    /// For `cozytensors/2` headers, enforces [`ExecLayout::validate_canonical_v2`] (including
    /// pre-widened `F32` floating-point scale parts). Called at both publish and read-only open
    /// boundaries so non-canonical wire encodings (such as ComfyUI NVFP4 `high_first` /
    /// `cublas_128x4` or reciprocal `divide`) are loudly refused before reuse across models
    /// (`tfs-315`, `tfs-316`, `tfs-325`).
    pub fn validate_header(header: &Header) -> Result<()> {
        if header.is_v2() {
            for (_, tensor) in header.tensors() {
                Self::validate_canonical_v2(tensor)?;
            }
        } else {
            for (_, tensor) in header.tensors() {
                Self::validate_canonical(tensor)?;
            }
        }
        Ok(())
    }

    /// Validate that `tensor` conforms strictly to a `cozytensors/2` execution-ready layout:
    /// passes [`ExecLayout::validate_canonical`] AND requires pre-widened `F32` floating-point
    /// `scale` parts on `int8.convrot`, `fp8.rowwise`, `fp8.tensorwise`, and `w4a8.convrot`
    /// (eliminating load-time scale widening).
    pub fn validate_canonical_v2(tensor: &Tensor) -> Result<Self> {
        let layout = Self::validate_canonical(tensor)?;
        if matches!(
            layout,
            Self::Int8ConvRot | Self::Fp8Rowwise | Self::Fp8Tensorwise | Self::W4a8ConvRot
        ) {
            if let Some(scale) = tensor.part("scale")
                && scale.dtype != Dtype::F32
            {
                return Err(Error::Decode(format!(
                    "tensor {:?}: cozytensors/2 requires F32 scale part for {}, found {}",
                    tensor.key,
                    layout.scheme_name().unwrap_or("encoded"),
                    scale.dtype
                )));
            }
        }
        Ok(layout)
    }

    /// The zeroed bytes a `cozytensors/2` header reserves after `tensor`'s blocks (0 for all but `ggml.*`), once it is
    /// checked as [`Self::validate_canonical_v2`] does. A tensor in an encoding of none of these layouts is held as its
    /// source has it (spec §12.4) and reserves nothing.
    pub fn reserved_tail_v2(tensor: &Tensor) -> Result<u64> {
        if matches!(&tensor.body, Body::Encoded { encoding, .. } if !Self::computes(&encoding.scheme)) {
            return Ok(0);
        }
        Ok(match Self::validate_canonical_v2(tensor)? {
            Self::Ggml(_) => Self::ggml_placement(tensor)?.zeroed_tail_bytes,
            _ => 0,
        })
    }

    /// The encodings kernels compute with. The Hub chooses only among these by itself: TensorFS writes them into
    /// `selection.json`, which it reads.
    pub fn schemes() -> impl Iterator<Item = &'static str> {
        ["int8.convrot", "fp8.rowwise", "fp8.tensorwise", "nvfp4", "svdq.nvfp4", "w4a8.convrot"].into_iter()
            .chain(GgmlQuant::ALL.iter().map(|quant| quant.scheme_name()))
    }

    /// Whether kernels compute with `scheme`.
    pub fn computes(scheme: &str) -> bool {
        Self::schemes().any(|known| known == scheme)
    }

    /// By part, the encodings of `header` that no kernel computes with, as a person knows them: `ggml.q3_k` is a GGUF's Q3_K.
    pub fn foreign(header: &Header) -> BTreeMap<String, BTreeSet<String>> {
        let mut foreign = BTreeMap::<String, BTreeSet<String>>::new();
        for (part, tensor) in header.tensors() {
            if let Body::Encoded { encoding, .. } = &tensor.body && !Self::computes(&encoding.scheme) {
                foreign.entry(part.to_owned()).or_default().insert(Self::shown(&encoding.scheme));
            }
        }
        foreign
    }

    /// Why a model of `parts` parts can't run, `foreign` (as [`Self::foreign`]) being in it.
    pub fn cant_run(foreign: &BTreeMap<String, BTreeSet<String>>, parts: usize) -> String {
        let stored = |(part, encodings): (&String, &BTreeSet<String>)| {
            format!("its {part} is stored as {}", encodings.iter().map(String::as_str).collect::<Vec<_>>().join(" and "))
        };
        let stored: Vec<String> = foreign.iter().map(stored).collect();
        let whole = if parts > 1 { " A model opens only when all its parts can run, also those this run doesn't use." } else { "" };
        format!("{}, which this version of Cozy can't compute with.{whole}", stored.join(", "))
    }

    /// `scheme` as a person knows it.
    pub fn shown(scheme: &str) -> String {
        scheme.strip_prefix("ggml.").map_or_else(|| scheme.to_owned(), str::to_uppercase)
    }

    /// Validate that `tensor` conforms strictly to one of the closed canonical execution layouts.
    ///
    /// Loudly refuses:
    /// - Unknown plain dtypes (`Dtype::Other`)
    /// - Non-canonical NVFP4 / SVDQ-NVFP4 params (`nibble_order="high_first"`,
    ///   `scale_layout="cublas_128x4"`, `global_scale="divide"`, wrong/missing `block_size`, or
    ///   missing/extra params)
    /// - Non-canonical ConvRot rotation or group sizes
    /// - Non-canonical GGML params, struct dimensions, or unsupported `ggml.*` variants
    /// - Missing required encoded parts or mismatched part dtypes
    /// - Unsupported or third-party schemes (`comfy.*`, `bnb.*`, `mxfp8`, etc.)
    pub fn validate_canonical(tensor: &Tensor) -> Result<Self> {
        match &tensor.body {
            Body::Data(_) => {
                if let Dtype::Other(name) = &tensor.dtype {
                    return Err(Error::Decode(format!(
                        "tensor {:?}: unknown plain dtype {name:?} is not a canonical execution layout",
                        tensor.key
                    )));
                }
                Ok(Self::Plain(tensor.dtype.clone()))
            }
            Body::Encoded { encoding, parts } => {
                let layout = Self::validate_encoding(&tensor.key, encoding)?;
                // The native allowlist can be stricter than the portable codec.
                // Validate placement-specific invariants first for precise diagnostics.
                if let Self::Ggml(quant) = layout {
                    validate_canonical_ggml_parts(tensor, quant, parts)?;
                }
                crate::format::decode::check_tensor_metadata(tensor)?;
                Ok(layout)
            }
        }
    }

    /// Validate `encoding` scheme name and canonical parameters without inspecting stored parts.
    pub fn validate_encoding(tensor_key: &str, encoding: &Encoding) -> Result<Self> {
        match encoding.scheme.as_str() {
            "int8.convrot" => {
                validate_convrot_params(tensor_key, "int8.convrot", &encoding.params, false)?;
                Ok(Self::Int8ConvRot)
            }
            scheme @ ("fp8.rowwise" | "fp8.tensorwise") => {
                if !encoding.params.is_empty() {
                    return Err(Error::Decode(format!(
                        "tensor {tensor_key:?}: canonical {scheme} forbids params, found {:?}",
                        encoding.params
                    )));
                }
                Ok(if scheme == "fp8.rowwise" { Self::Fp8Rowwise } else { Self::Fp8Tensorwise })
            }
            "nvfp4" => {
                validate_canonical_nvfp4_params(tensor_key, "nvfp4", &encoding.params)?;
                Ok(Self::Nvfp4)
            }
            "svdq.nvfp4" => {
                validate_canonical_nvfp4_params(tensor_key, "svdq.nvfp4", &encoding.params)?;
                Ok(Self::SvdqNvfp4)
            }
            "w4a8.convrot" => {
                validate_convrot_params(tensor_key, "w4a8.convrot", &encoding.params, true)?;
                Ok(Self::W4a8ConvRot)
            }
            other => {
                if let Some(quant) = GgmlQuant::from_scheme(other) {
                    validate_canonical_ggml_params(tensor_key, quant, &encoding.params)?;
                    return Ok(Self::Ggml(quant));
                }
                Err(Error::Decode(format!(
                    "tensor {tensor_key:?} is stored as {other}, which this version of Cozy can't run. Take the model in \
                     another precision; of GGUF files, Q8_0, Q6_K, Q5_K and Q4_K run"
                )))
            }
        }
    }

    /// True if this layout belongs to the closed native GGML LLM execution set:
    /// `Ggml(Q4K | Q5K | Q6K | Q8_0 | Q5_0 | Q5_1)` or `Plain(F16 | F32 | BF16)`.
    pub const fn is_ggml_llm_native(&self) -> bool {
        matches!(
            self,
            Self::Ggml(_) | Self::Plain(Dtype::F16 | Dtype::F32 | Dtype::BF16)
        )
    }

    /// Validate a canonical [`ExecLayout::Ggml`] tensor and compute its exact device placement
    /// contract (whole-block rows, zeroed 512-element row tail, and uniform MoE expert stride).
    pub fn ggml_placement(tensor: &Tensor) -> Result<GgmlPlacement> {
        let layout = Self::validate_canonical(tensor)?;
        let Self::Ggml(quant) = layout else {
            return Err(Error::Decode(format!(
                "tensor {:?}: expected ExecLayout::Ggml, got {layout:?}",
                tensor.key
            )));
        };
        let Body::Encoded { parts, .. } = &tensor.body else {
            unreachable!("ExecLayout::Ggml only validates Body::Encoded");
        };
        validate_canonical_ggml_parts(tensor, quant, parts)
    }

    /// The canonical `cozytensors/1` encoding scheme name (`None` for [`ExecLayout::Plain`]).
    pub const fn scheme_name(&self) -> Option<&'static str> {
        match self {
            Self::Plain(_) => None,
            Self::Int8ConvRot => Some("int8.convrot"),
            Self::Fp8Tensorwise => Some("fp8.tensorwise"),
            Self::Fp8Rowwise => Some("fp8.rowwise"),
            Self::Nvfp4 => Some("nvfp4"),
            Self::SvdqNvfp4 => Some("svdq.nvfp4"),
            Self::W4a8ConvRot => Some("w4a8.convrot"),
            Self::Ggml(quant) => Some(quant.scheme_name()),
        }
    }

    /// Required stored part roles for this layout (`&[]` for [`ExecLayout::Plain`]).
    pub const fn required_part_roles(&self) -> &'static [&'static str] {
        match self {
            Self::Plain(_) => &[],
            Self::Int8ConvRot | Self::Fp8Rowwise | Self::Fp8Tensorwise => &["weight", "scale"],
            Self::Nvfp4 => &["weight", "scale", "scale_2"],
            Self::SvdqNvfp4 => &[
                "weight",
                "scale",
                "scale_2",
                "pre_quant_scale",
                "lowrank_down",
                "lowrank_up",
            ],
            Self::W4a8ConvRot => &["weight", "group_scale", "scale"],
            Self::Ggml(_) => &["blocks"],
        }
    }
}

/// Strictly enforce Cozy's canonical GGML parameters:
/// - Only `"block_size"` is permitted (no unknown/extra params)
/// - `block_size == quant.block_size()` (`32` for `q8_0`, `256` for `q4_k`/`q5_k`/`q6_k`)
fn validate_canonical_ggml_params(
    tensor_key: &str,
    quant: GgmlQuant,
    params: &Metadata,
) -> Result<()> {
    let scheme = quant.scheme_name();
    for key in params.keys() {
        if key != "block_size" {
            return Err(Error::Decode(format!(
                "tensor {tensor_key:?}: {scheme} has unsupported param {key:?}"
            )));
        }
    }
    let expected = quant.block_size();
    match params.get("block_size").and_then(Value::as_u64) {
        Some(actual) if actual == expected => Ok(()),
        Some(other) => Err(Error::Decode(format!(
            "tensor {tensor_key:?}: {scheme} non-canonical block_size={other} (canonical requires {expected})"
        ))),
        None => Err(Error::Decode(format!(
            "tensor {tensor_key:?}: {scheme} missing required param \"block_size\" (canonical requires {expected})"
        ))),
    }
}

/// Strictly enforce canonical GGML stored `"blocks"` part geometry and device placement rules
/// (`spec §6`, `tfs-315` Q4):
/// - Whole-block rows: `ne0 = shape.last()` is non-zero and divisible by `quant.block_size()`.
/// - `blocks` part shape equals `[lead..., ne0 / block_size, struct_bytes]`.
/// - Required zeroed 512-element row tail (`GGML_MATRIX_ROW_PADDING`) computed without overflow.
/// - Rank >= 3 MoE expert stacks `[E, ..., ne0]` have a uniform per-expert stride fitting in `u32`
///   block counts (matching ggml-cuda `mmvq.cu` / `mmq.cu` 32-bit block-offset addressing).
fn validate_canonical_ggml_parts(
    tensor: &Tensor,
    quant: GgmlQuant,
    parts: &[Part],
) -> Result<GgmlPlacement> {
    let scheme = quant.scheme_name();
    if parts.len() != 1 || parts[0].role != "blocks" {
        return Err(Error::Decode(format!(
            "tensor {:?}: {scheme} requires exactly one \"blocks\" part, found {} part(s)",
            tensor.key,
            parts.len()
        )));
    }
    if !matches!(tensor.dtype, Dtype::F32 | Dtype::BF16 | Dtype::F16) {
        return Err(Error::Decode(format!(
            "tensor {:?}: {scheme} logical dtype {} must be F32, BF16, or F16",
            tensor.key, tensor.dtype
        )));
    }
    let Some((&row_elements, lead)) = tensor.shape.split_last() else {
        return Err(Error::Decode(format!(
            "tensor {:?}: {scheme} requires non-empty logical shape (whole-block rows)",
            tensor.key
        )));
    };
    let block = quant.block_size();
    if row_elements == 0 || !row_elements.is_multiple_of(block) {
        return Err(Error::Decode(format!(
            "tensor {:?}: {scheme} row width ne0={row_elements} in shape {:?} must be non-zero whole blocks of block_size={block}",
            tensor.key, tensor.shape
        )));
    }
    let total_rows = lead
        .iter()
        .try_fold(1u64, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| {
            Error::Decode(format!(
                "tensor {:?}: {scheme} leading shape {:?} overflows",
                tensor.key, lead
            ))
        })?;
    if total_rows == 0 {
        return Err(Error::Decode(format!(
            "tensor {:?}: {scheme} shape {:?} has zero leading rows",
            tensor.key, tensor.shape
        )));
    }
    let blocks_per_row = row_elements / block;
    let struct_bytes = quant.struct_bytes();
    let expected_part_shape: Vec<u64> = lead
        .iter()
        .copied()
        .chain([blocks_per_row, struct_bytes])
        .collect();
    let part = &parts[0];
    if part.shape != expected_part_shape {
        return Err(Error::Decode(format!(
            "tensor {:?}: {scheme} blocks part shape {:?} does not match whole-block row shape {:?}",
            tensor.key, part.shape, expected_part_shape
        )));
    }
    let row_bytes = blocks_per_row.checked_mul(struct_bytes).ok_or_else(|| {
        Error::Decode(format!("tensor {:?}: {scheme} row_bytes overflows", tensor.key))
    })?;
    let data_bytes = total_rows.checked_mul(row_bytes).ok_or_else(|| {
        Error::Decode(format!("tensor {:?}: {scheme} byte length overflows", tensor.key))
    })?;
    if part.length != data_bytes {
        return Err(Error::Decode(format!(
            "tensor {:?}: {scheme} blocks part length {} does not match expected {data_bytes} bytes ({total_rows} rows × {row_bytes} B/row)",
            tensor.key, part.length
        )));
    }
    let zeroed_tail_bytes = quant.row_tail_bytes(row_elements).ok_or_else(|| {
        Error::Decode(format!(
            "tensor {:?}: {scheme} invalid row width {row_elements} for 512-element row tail",
            tensor.key
        ))
    })?;
    let alloc_bytes = data_bytes.checked_add(zeroed_tail_bytes).ok_or_else(|| {
        Error::Decode(format!(
            "tensor {:?}: {scheme} alloc_bytes ({data_bytes} + {zeroed_tail_bytes}) overflows",
            tensor.key
        ))
    })?;
    let moe_experts = if tensor.shape.len() >= 3 {
        let expert_count = lead[0];
        let rows_per_expert = lead[1..]
            .iter()
            .try_fold(1u64, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| {
                Error::Decode(format!(
                    "tensor {:?}: {scheme} MoE rows_per_expert overflows for shape {:?}",
                    tensor.key, tensor.shape
                ))
            })?;
        let expert_stride_bytes = rows_per_expert.checked_mul(row_bytes).ok_or_else(|| {
            Error::Decode(format!(
                "tensor {:?}: {scheme} MoE expert_stride_bytes overflows",
                tensor.key
            ))
        })?;
        let stride_blocks_u64 = rows_per_expert.checked_mul(blocks_per_row).ok_or_else(|| {
            Error::Decode(format!(
                "tensor {:?}: {scheme} MoE expert_stride_blocks overflows",
                tensor.key
            ))
        })?;
        let expert_stride_blocks = u32::try_from(stride_blocks_u64).map_err(|_| {
            Error::Decode(format!(
                "tensor {:?}: {scheme} MoE expert stride {stride_blocks_u64} blocks exceeds u32 ggml-cuda block offset limit",
                tensor.key
            ))
        })?;
        Some(GgmlExpertStack {
            expert_count,
            rows_per_expert,
            expert_stride_bytes,
            expert_stride_blocks,
        })
    } else {
        None
    };
    Ok(GgmlPlacement {
        quant,
        row_elements,
        row_bytes,
        total_rows,
        data_bytes,
        zeroed_tail_bytes,
        alloc_bytes,
        moe_experts,
    })
}

/// Strictly enforce Cozy's canonical NVFP4 wire contract:
/// - `block_size == 16`
/// - `nibble_order == "low_first"` (loudly refuse `"high_first"`, e.g. ComfyUI)
/// - `scale_layout == "row_major"` (loudly refuse `"cublas_128x4"`, e.g. ComfyUI)
/// - `global_scale == "multiply"` (loudly refuse `"divide"`, e.g. compressed-tensors)
/// - No unknown/extra parameter keys
fn validate_canonical_nvfp4_params(
    tensor_key: &str,
    scheme: &str,
    params: &Metadata,
) -> Result<()> {
    for key in params.keys() {
        if !matches!(
            key.as_str(),
            "block_size" | "global_scale" | "nibble_order" | "scale_layout"
        ) {
            return Err(Error::Decode(format!(
                "tensor {tensor_key:?}: {scheme} has unsupported param {key:?}"
            )));
        }
    }

    match params.get("block_size").and_then(Value::as_u64) {
        Some(16) => {}
        Some(other) => {
            return Err(Error::Decode(format!(
                "tensor {tensor_key:?}: {scheme} non-canonical block_size={other} (canonical requires 16)"
            )));
        }
        None => {
            return Err(Error::Decode(format!(
                "tensor {tensor_key:?}: {scheme} missing required param \"block_size\" (canonical requires 16)"
            )));
        }
    }

    match params.get("nibble_order").and_then(Value::as_str) {
        Some("low_first") => {}
        Some("high_first") => {
            return Err(Error::Decode(format!(
                "tensor {tensor_key:?}: {scheme} refuses non-canonical nibble_order=\"high_first\" \
                 (ComfyUI packing); canonical runtime requires nibble_order=\"low_first\""
            )));
        }
        Some(other) => {
            return Err(Error::Decode(format!(
                "tensor {tensor_key:?}: {scheme} refuses non-canonical nibble_order={other:?} \
                 (canonical requires \"low_first\")"
            )));
        }
        None => {
            return Err(Error::Decode(format!(
                "tensor {tensor_key:?}: {scheme} missing required param \"nibble_order\" \
                 (canonical requires \"low_first\")"
            )));
        }
    }

    match params.get("scale_layout").and_then(Value::as_str) {
        Some("row_major") => {}
        Some("cublas_128x4") => {
            return Err(Error::Decode(format!(
                "tensor {tensor_key:?}: {scheme} refuses non-canonical scale_layout=\"cublas_128x4\" \
                 (ComfyUI cuBLAS tiled scales); canonical runtime requires scale_layout=\"row_major\""
            )));
        }
        Some(other) => {
            return Err(Error::Decode(format!(
                "tensor {tensor_key:?}: {scheme} refuses non-canonical scale_layout={other:?} \
                 (canonical requires \"row_major\")"
            )));
        }
        None => {
            return Err(Error::Decode(format!(
                "tensor {tensor_key:?}: {scheme} missing required param \"scale_layout\" \
                 (canonical requires \"row_major\")"
            )));
        }
    }

    match params.get("global_scale").and_then(Value::as_str) {
        Some("multiply") => {}
        Some("divide") => {
            return Err(Error::Decode(format!(
                "tensor {tensor_key:?}: {scheme} refuses non-canonical global_scale=\"divide\" \
                 (reciprocal compressed-tensors scale); canonical runtime requires global_scale=\"multiply\""
            )));
        }
        Some(other) => {
            return Err(Error::Decode(format!(
                "tensor {tensor_key:?}: {scheme} refuses non-canonical global_scale={other:?} \
                 (canonical requires \"multiply\")"
            )));
        }
        None => {
            return Err(Error::Decode(format!(
                "tensor {tensor_key:?}: {scheme} missing required param \"global_scale\" \
                 (canonical requires \"multiply\")"
            )));
        }
    }

    Ok(())
}

fn validate_convrot_params(
    tensor_key: &str,
    scheme: &str,
    params: &Metadata,
    require_group_16: bool,
) -> Result<()> {
    for key in params.keys() {
        let allowed = if require_group_16 {
            matches!(key.as_str(), "group_size" | "rotation" | "rotation_size")
        } else {
            matches!(key.as_str(), "rotation" | "rotation_size")
        };
        if !allowed {
            return Err(Error::Decode(format!(
                "tensor {tensor_key:?}: {scheme} has unsupported param {key:?}"
            )));
        }
    }

    if require_group_16 {
        match params.get("group_size").and_then(Value::as_u64) {
            Some(16) => {}
            Some(other) => {
                return Err(Error::Decode(format!(
                    "tensor {tensor_key:?}: {scheme} non-canonical group_size={other} (canonical requires 16)"
                )));
            }
            None => {
                return Err(Error::Decode(format!(
                    "tensor {tensor_key:?}: {scheme} missing required param \"group_size\" (canonical requires 16)"
                )));
            }
        }
    }

    match params.get("rotation").and_then(Value::as_str) {
        Some("kron_regular_h4") => {}
        Some(other) => {
            return Err(Error::Decode(format!(
                "tensor {tensor_key:?}: {scheme} non-canonical rotation={other:?} (canonical requires \"kron_regular_h4\")"
            )));
        }
        None => {
            return Err(Error::Decode(format!(
                "tensor {tensor_key:?}: {scheme} missing required param \"rotation\""
            )));
        }
    }

    match params.get("rotation_size").and_then(Value::as_u64) {
        Some(size) if CONVROT_ROTATION_SIZES.contains(&size) => {}
        Some(other) => {
            return Err(Error::Decode(format!(
                "tensor {tensor_key:?}: {scheme} non-canonical rotation_size={other} (must be power of 4 in {CONVROT_ROTATION_SIZES:?})"
            )));
        }
        None => {
            return Err(Error::Decode(format!(
                "tensor {tensor_key:?}: {scheme} missing required param \"rotation_size\""
            )));
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::{GlobalScale, Location, NibbleOrder, ScaleLayout};

    fn nvfp4_parts() -> Vec<Part> {
        vec![
            Part {
                role: "weight".into(),
                dtype: Dtype::F4,
                shape: vec![64, 64],
                chunk: 0,
                offset: 0,
                length: 2048,
            },
            Part {
                role: "scale".into(),
                dtype: Dtype::F8_E4M3,
                shape: vec![64, 4],
                chunk: 0,
                offset: 4096,
                length: 256,
            },
            Part {
                role: "scale_2".into(),
                dtype: Dtype::F32,
                shape: vec![1],
                chunk: 0,
                offset: 8192,
                length: 4,
            },
        ]
    }

    fn svdq_parts() -> Vec<Part> {
        let mut parts = nvfp4_parts();
        parts.push(Part {
            role: "pre_quant_scale".into(),
            dtype: Dtype::BF16,
            shape: vec![64],
            chunk: 0,
            offset: 12288,
            length: 128,
        });
        parts.push(Part {
            role: "lowrank_down".into(),
            dtype: Dtype::BF16,
            shape: vec![16, 64],
            chunk: 0,
            offset: 16384,
            length: 2048,
        });
        parts.push(Part {
            role: "lowrank_up".into(),
            dtype: Dtype::BF16,
            shape: vec![64, 16],
            chunk: 0,
            offset: 20480,
            length: 2048,
        });
        parts
    }

    fn make_encoded(scheme: &str, params: Metadata, parts: Vec<Part>) -> Tensor {
        Tensor {
            key: "blocks.0.attn.to_q.weight".into(),
            dtype: Dtype::BF16,
            shape: vec![64, 64],
            body: Body::Encoded {
                encoding: Encoding {
                    scheme: scheme.into(),
                    params,
                },
                parts,
            },
        }
    }

    #[test]
    fn accepts_canonical_plain_and_quantized_layouts() {
        let plain = Tensor {
            key: "norm.weight".into(),
            dtype: Dtype::BF16,
            shape: vec![64],
            body: Body::Data(Location {
                chunk: 0,
                offset: 0,
                length: 128,
            }),
        };
        assert_eq!(
            ExecLayout::validate_canonical(&plain).unwrap(),
            ExecLayout::Plain(Dtype::BF16)
        );

        let nvfp4 = Tensor {
            key: "blocks.0.attn.to_q.weight".into(),
            dtype: Dtype::BF16,
            shape: vec![64, 64],
            body: Body::Encoded {
                encoding: Encoding::nvfp4(
                    GlobalScale::Multiply,
                    NibbleOrder::LowFirst,
                    ScaleLayout::RowMajor,
                ),
                parts: nvfp4_parts(),
            },
        };
        assert_eq!(
            ExecLayout::validate_canonical(&nvfp4).unwrap(),
            ExecLayout::Nvfp4
        );

        let mut svdq_enc = Encoding::nvfp4(
            GlobalScale::Multiply,
            NibbleOrder::LowFirst,
            ScaleLayout::RowMajor,
        );
        svdq_enc.scheme = "svdq.nvfp4".into();
        let svdq = Tensor {
            key: "blocks.0.attn.to_q.weight".into(),
            dtype: Dtype::BF16,
            shape: vec![64, 64],
            body: Body::Encoded {
                encoding: svdq_enc,
                parts: svdq_parts(),
            },
        };
        assert_eq!(
            ExecLayout::validate_canonical(&svdq).unwrap(),
            ExecLayout::SvdqNvfp4
        );

        let int8 = Tensor {
            key: "blocks.0.ff.up.weight".into(),
            dtype: Dtype::BF16,
            shape: vec![64, 256],
            body: Body::Encoded {
                encoding: Encoding::int8_convrot(256),
                parts: vec![
                    Part {
                        role: "weight".into(),
                        dtype: Dtype::I8,
                        shape: vec![64, 256],
                        chunk: 0,
                        offset: 0,
                        length: 16384,
                    },
                    Part {
                        role: "scale".into(),
                        dtype: Dtype::F32,
                        shape: vec![64],
                        chunk: 0,
                        offset: 16384,
                        length: 256,
                    },
                ],
            },
        };
        assert_eq!(
            ExecLayout::validate_canonical(&int8).unwrap(),
            ExecLayout::Int8ConvRot
        );

        let fp8 = Tensor {
            key: "blocks.0.ff.down.weight".into(),
            dtype: Dtype::BF16,
            shape: vec![64, 64],
            body: Body::Encoded {
                encoding: Encoding::fp8_rowwise(),
                parts: vec![
                    Part {
                        role: "weight".into(),
                        dtype: Dtype::F8_E4M3,
                        shape: vec![64, 64],
                        chunk: 0,
                        offset: 0,
                        length: 4096,
                    },
                    Part {
                        role: "scale".into(),
                        dtype: Dtype::F32,
                        shape: vec![64],
                        chunk: 0,
                        offset: 4096,
                        length: 256,
                    },
                ],
            },
        };
        assert_eq!(
            ExecLayout::validate_canonical(&fp8).unwrap(),
            ExecLayout::Fp8Rowwise
        );

        let w4a8 = Tensor {
            key: "blocks.0.ff.gate.weight".into(),
            dtype: Dtype::BF16,
            shape: vec![64, 256],
            body: Body::Encoded {
                encoding: Encoding::w4a8_convrot(256),
                parts: vec![
                    Part {
                        role: "weight".into(),
                        dtype: Dtype::I8,
                        shape: vec![64, 128],
                        chunk: 0,
                        offset: 0,
                        length: 8192,
                    },
                    Part {
                        role: "group_scale".into(),
                        dtype: Dtype::F8_E4M3,
                        shape: vec![64, 16],
                        chunk: 0,
                        offset: 8192,
                        length: 1024,
                    },
                    Part {
                        role: "scale".into(),
                        dtype: Dtype::F32,
                        shape: vec![64],
                        chunk: 0,
                        offset: 12288,
                        length: 256,
                    },
                ],
            },
        };
        assert_eq!(
            ExecLayout::validate_canonical(&w4a8).unwrap(),
            ExecLayout::W4a8ConvRot
        );
    }

    #[test]
    fn loudly_refuses_comfyui_high_first_nvfp4() {
        let comfy = Tensor {
            key: "blocks.0.attn.to_q.weight".into(),
            dtype: Dtype::BF16,
            shape: vec![64, 64],
            body: Body::Encoded {
                encoding: Encoding::nvfp4(
                    GlobalScale::Multiply,
                    NibbleOrder::HighFirst,
                    ScaleLayout::RowMajor,
                ),
                parts: nvfp4_parts(),
            },
        };
        let err = ExecLayout::validate_canonical(&comfy).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("high_first"), "expected high_first refusal, got: {msg}");
    }

    #[test]
    fn loudly_refuses_comfyui_cublas_128x4_nvfp4() {
        let comfy = Tensor {
            key: "blocks.0.attn.to_q.weight".into(),
            dtype: Dtype::BF16,
            shape: vec![64, 64],
            body: Body::Encoded {
                encoding: Encoding::nvfp4(
                    GlobalScale::Multiply,
                    NibbleOrder::LowFirst,
                    ScaleLayout::Cublas128x4,
                ),
                parts: nvfp4_parts(),
            },
        };
        let err = ExecLayout::validate_canonical(&comfy).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("cublas_128x4"),
            "expected cublas_128x4 refusal, got: {msg}"
        );
    }

    #[test]
    fn loudly_refuses_compressed_tensors_divide_global_scale_nvfp4() {
        let ct = Tensor {
            key: "blocks.0.attn.to_q.weight".into(),
            dtype: Dtype::BF16,
            shape: vec![64, 64],
            body: Body::Encoded {
                encoding: Encoding::nvfp4(
                    GlobalScale::Divide,
                    NibbleOrder::LowFirst,
                    ScaleLayout::RowMajor,
                ),
                parts: nvfp4_parts(),
            },
        };
        let err = ExecLayout::validate_canonical(&ct).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("divide"),
            "expected global_scale=\"divide\" refusal, got: {msg}"
        );
    }

    #[test]
    fn loudly_refuses_svdq_non_canonical_and_unknown_schemes() {
        let mut bad_svdq_enc = Encoding::nvfp4(
            GlobalScale::Multiply,
            NibbleOrder::HighFirst,
            ScaleLayout::Cublas128x4,
        );
        bad_svdq_enc.scheme = "svdq.nvfp4".into();
        let bad_svdq = make_encoded("svdq.nvfp4", bad_svdq_enc.params, svdq_parts());
        assert!(ExecLayout::validate_canonical(&bad_svdq).is_err());

        let unknown = make_encoded("comfy.asym_w4a8_int8", Metadata::new(), nvfp4_parts());
        let err = ExecLayout::validate_canonical(&unknown).unwrap_err();
        assert!(err.to_string().contains("comfy.asym_w4a8_int8"));

        let missing_scale_layout = {
            let mut p = Metadata::new();
            p.insert("block_size".into(), Value::Int(16));
            p.insert("global_scale".into(), Value::Str("multiply".into()));
            p.insert("nibble_order".into(), Value::Str("low_first".into()));
            make_encoded("nvfp4", p, nvfp4_parts())
        };
        let err = ExecLayout::validate_canonical(&missing_scale_layout).unwrap_err();
        assert!(err.to_string().contains("scale_layout"));
    }

    #[test]
    fn accepts_canonical_ggml_layouts_and_refuses_malformed_ggml() {
        let rows = 8u64;
        let cols = 512u64;
        for &quant in GgmlQuant::ALL {
            let blocks = cols / quant.block_size();
            let length = rows * blocks * quant.struct_bytes();
            let tensor = Tensor {
                key: format!("model.layers.0.self_attn.q_proj.weight.{}", quant.scheme_name()),
                dtype: Dtype::BF16,
                shape: vec![rows, cols],
                body: Body::Encoded {
                    encoding: Encoding::ggml(quant),
                    parts: vec![Part {
                        role: "blocks".into(),
                        dtype: Dtype::U8,
                        shape: vec![rows, blocks, quant.struct_bytes()],
                        chunk: 0,
                        offset: 0,
                        length,
                    }],
                },
            };
            let layout = ExecLayout::validate_canonical(&tensor).unwrap();
            assert_eq!(layout, ExecLayout::Ggml(quant));
            assert!(layout.is_ggml_llm_native());
            assert_eq!(layout.scheme_name(), Some(quant.scheme_name()));

            let placement = ExecLayout::ggml_placement(&tensor).unwrap();
            assert_eq!(placement.row_elements, cols);
            assert_eq!(placement.total_rows, rows);
            assert_eq!(placement.data_bytes, length);
            assert_eq!(placement.zeroed_tail_bytes, 0);
            assert_eq!(placement.alloc_bytes, length);
            assert_eq!(placement.moe_experts, None);
        }

        // Plain F16 / F32 fallback tensors belong to the native GGML LLM set.
        for dtype in [Dtype::F16, Dtype::F32] {
            let plain = Tensor {
                key: "model.norm.weight".into(),
                dtype: dtype.clone(),
                shape: vec![3840],
                body: Body::Data(Location {
                    chunk: 0,
                    offset: 0,
                    length: dtype.byte_len(&[3840]).unwrap(),
                }),
            };
            let layout = ExecLayout::validate_canonical(&plain).unwrap();
            assert_eq!(layout, ExecLayout::Plain(dtype));
            assert!(layout.is_ggml_llm_native());
        }

        // Placement contract: zeroed 512-element row tail (`MATRIX_ROW_PADDING`) for K % 512 != 0.
        // Worst-case q8_0 with ne0 % 512 == 32 (e.g. ne0 = 544) requires 480 elems = 15 blocks = 510 B!
        let unaligned_q8 = Tensor {
            key: "layers.0.mlp.down_proj.weight".into(),
            dtype: Dtype::F16,
            shape: vec![4, 544],
            body: Body::Encoded {
                encoding: Encoding::ggml(GgmlQuant::Q8_0),
                parts: vec![Part {
                    role: "blocks".into(),
                    dtype: Dtype::U8,
                    shape: vec![4, 17, 34],
                    chunk: 0,
                    offset: 0,
                    length: 4 * 17 * 34,
                }],
            },
        };
        let p544 = ExecLayout::ggml_placement(&unaligned_q8).unwrap();
        assert_eq!(p544.data_bytes, 4 * 17 * 34);
        assert_eq!(p544.zeroed_tail_bytes, 510);
        assert_eq!(p544.alloc_bytes, 4 * 17 * 34 + 510);
        // Zeroed tail passes; poisoned tail byte MUST fail loudly!
        let mut backing = vec![0x5Au8; p544.data_bytes as usize];
        backing.resize(p544.alloc_bytes as usize, 0);
        validate_ggml_row_tail_zeroed(&p544, &backing).unwrap();
        backing[p544.data_bytes as usize + 509] = 0x01;
        assert!(validate_ggml_row_tail_zeroed(&p544, &backing).is_err());
        // Undersized buffer (missing 512-elem tail) MUST fail loudly!
        assert!(validate_ggml_row_tail_zeroed(&p544, &backing[..p544.data_bytes as usize]).is_err());

        // Gemma-3-12B hidden=3840 (3840 % 512 == 256) with Q5_0 fallback (block=32, size=22):
        // pad = 256 elems = 8 blocks = 176 B.
        assert_eq!(GgmlQuant::Q5_0.row_tail_bytes(3840), Some(8 * 22));
        // Q5_1 fallback (block=32, size=24) with ne0=1152 (SigLIP, 1152 % 512 == 128):
        // pad = 384 elems = 12 blocks = 288 B.
        assert_eq!(GgmlQuant::Q5_1.row_tail_bytes(1152), Some(12 * 24));

        // MoE stacked experts `[E=8, out=16, in=1280]` with Q4_K (block=256, size=144):
        // uniform stride = 16 * (1280/256) * 144 = 16 * 5 * 144 = 11520 B (80 blocks),
        // zeroed tail = (512 - 256)/256 * 144 = 144 B.
        let moe = Tensor {
            key: "blk.0.ffn_gate_exps.weight".into(),
            dtype: Dtype::F32,
            shape: vec![8, 16, 1280],
            body: Body::Encoded {
                encoding: Encoding::ggml(GgmlQuant::Q4K),
                parts: vec![Part {
                    role: "blocks".into(),
                    dtype: Dtype::U8,
                    shape: vec![8, 16, 5, 144],
                    chunk: 0,
                    offset: 0,
                    length: 8 * 16 * 5 * 144,
                }],
            },
        };
        let p_moe = ExecLayout::ggml_placement(&moe).unwrap();
        assert_eq!(p_moe.zeroed_tail_bytes, 144);
        assert_eq!(
            p_moe.moe_experts,
            Some(GgmlExpertStack {
                expert_count: 8,
                rows_per_expert: 16,
                expert_stride_bytes: 16 * 5 * 144,
                expert_stride_blocks: 16 * 5,
            })
        );

        // Ragged (non-whole-block) row width ne0=128 for Q4_K (block=256) even though total
        // elements 8*128=1024 is divisible by 256 -> MUST be refused loudly!
        let ragged_row = Tensor {
            key: "layers.0.ragged.weight".into(),
            dtype: Dtype::BF16,
            shape: vec![8, 128],
            body: Body::Encoded {
                encoding: Encoding::ggml(GgmlQuant::Q4K),
                parts: vec![Part {
                    role: "blocks".into(),
                    dtype: Dtype::U8,
                    shape: vec![4, 144],
                    chunk: 0,
                    offset: 0,
                    length: 4 * 144,
                }],
            },
        };
        let err = ExecLayout::validate_canonical(&ragged_row).unwrap_err();
        assert!(err.to_string().contains("whole blocks"), "got: {err}");

        // Wrong block_size for ggml.q4_k (32 instead of 256)
        let mut wrong_block = Metadata::new();
        wrong_block.insert("block_size".into(), Value::Int(32));
        let bad_block = Tensor {
            key: "layers.0.weight".into(),
            dtype: Dtype::BF16,
            shape: vec![rows, cols],
            body: Body::Encoded {
                encoding: Encoding {
                    scheme: "ggml.q4_k".into(),
                    params: wrong_block,
                },
                parts: vec![Part {
                    role: "blocks".into(),
                    dtype: Dtype::U8,
                    shape: vec![rows, 2, 144],
                    chunk: 0,
                    offset: 0,
                    length: rows * 2 * 144,
                }],
            },
        };
        assert!(ExecLayout::validate_canonical(&bad_block).is_err());

        // Unsupported GGML variant (ggml.q2_k)
        let mut q2_params = Metadata::new();
        q2_params.insert("block_size".into(), Value::Int(256));
        let unsupported_ggml = Tensor {
            key: "layers.0.weight".into(),
            dtype: Dtype::BF16,
            shape: vec![rows, cols],
            body: Body::Encoded {
                encoding: Encoding {
                    scheme: "ggml.q2_k".into(),
                    params: q2_params,
                },
                parts: vec![Part {
                    role: "blocks".into(),
                    dtype: Dtype::U8,
                    shape: vec![rows, 2, 84],
                    chunk: 0,
                    offset: 0,
                    length: rows * 2 * 84,
                }],
            },
        };
        assert!(ExecLayout::validate_canonical(&unsupported_ggml).is_err());

        // Extra unknown param on ggml.q8_0
        let mut extra_params = Encoding::ggml(GgmlQuant::Q8_0).params;
        extra_params.insert("legacy_mode".into(), Value::Bool(true));
        let bad_extra = Tensor {
            key: "layers.0.weight".into(),
            dtype: Dtype::BF16,
            shape: vec![rows, cols],
            body: Body::Encoded {
                encoding: Encoding {
                    scheme: "ggml.q8_0".into(),
                    params: extra_params,
                },
                parts: vec![Part {
                    role: "blocks".into(),
                    dtype: Dtype::U8,
                    shape: vec![rows, 16, 34],
                    chunk: 0,
                    offset: 0,
                    length: rows * 16 * 34,
                }],
            },
        };
        assert!(ExecLayout::validate_canonical(&bad_extra).is_err());
    }

    #[test]
    fn validate_canonical_v2_enforces_f32_scales_for_fp_scale_schemes() {
        // fp8.rowwise with BF16 scale passes v1 validate_canonical, MUST fail v2!
        let fp8_bf16_scale = make_encoded(
            "fp8.rowwise",
            Metadata::new(),
            vec![
                Part {
                    role: "weight".into(),
                    dtype: Dtype::F8_E4M3,
                    shape: vec![64, 64],
                    chunk: 0,
                    offset: 0,
                    length: 4096,
                },
                Part {
                    role: "scale".into(),
                    dtype: Dtype::BF16,
                    shape: vec![64],
                    chunk: 0,
                    offset: 4096,
                    length: 128,
                },
            ],
        );
        assert_eq!(
            ExecLayout::validate_canonical(&fp8_bf16_scale).unwrap(),
            ExecLayout::Fp8Rowwise
        );
        let err = ExecLayout::validate_canonical_v2(&fp8_bf16_scale).unwrap_err();
        assert!(err.to_string().contains("F32 scale"), "got: {err}");

        // fp8.rowwise with F32 scale passes v2!
        let fp8_f32_scale = make_encoded(
            "fp8.rowwise",
            Metadata::new(),
            vec![
                Part {
                    role: "weight".into(),
                    dtype: Dtype::F8_E4M3,
                    shape: vec![64, 64],
                    chunk: 0,
                    offset: 0,
                    length: 4096,
                },
                Part {
                    role: "scale".into(),
                    dtype: Dtype::F32,
                    shape: vec![64],
                    chunk: 0,
                    offset: 4096,
                    length: 256,
                },
            ],
        );
        assert_eq!(
            ExecLayout::validate_canonical_v2(&fp8_f32_scale).unwrap(),
            ExecLayout::Fp8Rowwise
        );

        // Canonical nvfp4 keeps F8_E4M3 block scale + F32 scale_2 -> passes v2!
        let nvfp4 = Tensor {
            key: "blocks.0.attn.to_q.weight".into(),
            dtype: Dtype::BF16,
            shape: vec![64, 64],
            body: Body::Encoded {
                encoding: Encoding::nvfp4(
                    GlobalScale::Multiply,
                    NibbleOrder::LowFirst,
                    ScaleLayout::RowMajor,
                ),
                parts: nvfp4_parts(),
            },
        };
        assert_eq!(
            ExecLayout::validate_canonical_v2(&nvfp4).unwrap(),
            ExecLayout::Nvfp4
        );
    }
}

#[cfg(test)]
mod codec_tests;
