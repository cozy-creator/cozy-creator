//! Concrete single-recording logical op graph (`strassen::exec::graph`, D0/D5/D8/D17/D19).
//!
//! Records concrete-shape operations in a flat, deterministic DAG with typed [`OpKind`] variants
//! (zero string parsing), explicit D5 independent [`PrecisionReq`] effect constraints, explicit
//! [`StateUse`] versioning for KV caches / recurrent state / prefix reuse, block region markers,
//! and a canonical deterministic [`GraphFingerprint`] for plan caching.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use cozytensors::GgmlQuant;
use serde::{Deserialize, Serialize};

use crate::exec::expert_slots::{ExpertLayer, ExpertSlots, SlotLayers};
use crate::exec::kernels::ExecTarget;
use crate::exec::ulysses::UlyssesRankConfig;
pub use crate::DType;
pub use crate::shape::Layout;

/// Scoped value handle local to one [`OpGraph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ValId(pub u32);

impl ValId {
    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

impl fmt::Display for ValId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "v{}", self.0)
    }
}

/// Scoped operation node handle local to one [`OpGraph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct NodeId(pub u32);

impl NodeId {
    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

impl fmt::Display for NodeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "n{}", self.0)
    }
}

/// Scoped transformer/layer block handle local to one [`OpGraph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct BlockId(pub u32);

impl BlockId {
    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

impl fmt::Display for BlockId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "b{}", self.0)
    }
}

/// Scoped staging/ring weight slot handle local to one [`OpGraph`] / schedule.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SlotId(pub u32);

impl SlotId {
    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

impl fmt::Display for SlotId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "slot{}", self.0)
    }
}

/// Scoped mutable state handle (KV cache, recurrent state, or prefix reuse buffer).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct StateId(pub u32);

impl StateId {
    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

impl fmt::Display for StateId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "st{}", self.0)
    }
}

/// Canonicalized IEEE-754 `f32` bit pattern (`-0.0 -> +0.0`, canonical quiet NaN) so op
/// parameters support total `Eq`, `Hash`, and deterministic [`GraphFingerprint`] hashing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CanonicalF32(u32);

impl CanonicalF32 {
    /// Construct from an `f32`, normalizing `-0.0` to `+0.0` and NaNs to canonical quiet NaN.
    #[inline]
    pub fn new(value: f32) -> Self {
        if value == 0.0 {
            Self(0)
        } else if value.is_nan() {
            Self(0x7fc0_0000)
        } else {
            Self(value.to_bits())
        }
    }

    /// Construct directly from raw IEEE-754 bits.
    #[inline]
    pub const fn from_bits(bits: u32) -> Self {
        Self(bits)
    }

    /// Convert back to `f32`.
    #[inline]
    pub const fn to_f32(self) -> f32 {
        f32::from_bits(self.0)
    }

    /// Raw canonical bit pattern.
    #[inline]
    pub const fn to_bits(self) -> u32 {
        self.0
    }
}

impl From<f32> for CanonicalF32 {
    #[inline]
    fn from(value: f32) -> Self {
        Self::new(value)
    }
}

impl fmt::Display for CanonicalF32 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.to_f32())
    }
}

/// Typed errors emitted while constructing or validating an [`OpGraph`].
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum GraphError {
    #[error("invalid tensor descriptor for {context}: {reason}")]
    InvalidTensor { context: String, reason: String },
    #[error("unknown value handle {0}")]
    UnknownValue(ValId),
    #[error("unknown block handle {0}")]
    UnknownBlock(BlockId),
    #[error("unknown state handle {0}")]
    UnknownState(StateId),
    #[error("block nesting mismatch: expected to exit {expected}, got {got}")]
    BlockMismatch { expected: BlockId, got: BlockId },
    #[error("cannot exit block {0}: no block is currently open")]
    BlockNotOpen(BlockId),
    #[error("unclosed block(s) at graph finish: {0:?}")]
    UnclosedBlocks(Vec<BlockId>),
    #[error("state {state} version mismatch: expected {expected}, got {got}")]
    StateVersionMismatch {
        state: StateId,
        expected: u64,
        got: u64,
    },
    #[error(
        "empty precision intersection on field '{field}': no kernel can satisfy both constraints"
    )]
    EmptyPrecisionIntersection { field: &'static str },
    #[error("invalid Ulysses rank config: rank={rank} for world_size={world_size}")]
    InvalidUlyssesRank { rank: usize, world_size: usize },
    #[error("deferred graph builder errors ({count}): {summary}")]
    DeferredErrors { count: usize, summary: String },
}

/// Concrete tensor shape, element type, and logical layout.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TensorDesc {
    pub shape: Vec<usize>,
    pub dtype: DType,
    pub layout: Layout,
}

impl TensorDesc {
    /// Construct a descriptor with an explicit layout.
    pub fn new(shape: impl Into<Vec<usize>>, dtype: DType, layout: Layout) -> Self {
        Self {
            shape: shape.into(),
            dtype,
            layout,
        }
    }

    /// Construct a contiguous row-major descriptor.
    pub fn contiguous(shape: impl Into<Vec<usize>>, dtype: DType) -> Self {
        Self {
            shape: shape.into(),
            dtype,
            layout: Layout::Contiguous,
        }
    }

    /// Checked total element count (`1` for a scalar `[]`).
    pub fn numel(&self) -> Result<usize, GraphError> {
        let mut total: usize = 1;
        for &dim in &self.shape {
            total = total
                .checked_mul(dim)
                .ok_or_else(|| GraphError::InvalidTensor {
                    context: format!("shape {:?}", self.shape),
                    reason: "element count overflows usize".to_owned(),
                })?;
        }
        Ok(total)
    }

    /// Checked dense byte length in `u64`.
    pub fn byte_len(&self) -> Result<u64, GraphError> {
        let elements = self.numel()? as u64;
        let elem_bytes = self.dtype.byte_size() as u64;
        elements
            .checked_mul(elem_bytes)
            .ok_or_else(|| GraphError::InvalidTensor {
                context: format!("shape {:?} dtype {}", self.shape, self.dtype),
                reason: "byte length overflows u64".to_owned(),
            })
    }

    /// Whether this is `whole` with fewer rows along `axis`, or as many, and nothing before that
    /// axis: then its bytes are the first ones of `whole`.
    pub fn is_start_of(&self, whole: &TensorDesc, axis: usize) -> bool {
        (self.dtype, self.layout, self.shape.len())
            == (whole.dtype, whole.layout, whole.shape.len())
            && self.shape.iter().zip(&whole.shape).enumerate().all(|(i, (&n, &of))| {
                n == of && (i >= axis || n == 1) || i == axis && n < of
            })
    }

    /// Leading row count (product of all dimensions except the last, or `1` for rank <= 1).
    pub fn leading_rows(&self) -> Result<u64, GraphError> {
        if self.shape.len() <= 1 {
            return Ok(1);
        }
        let mut rows: u64 = 1;
        for &dim in &self.shape[..self.shape.len() - 1] {
            rows = rows
                .checked_mul(dim as u64)
                .ok_or_else(|| GraphError::InvalidTensor {
                    context: format!("shape {:?}", self.shape),
                    reason: "leading rows overflow u64".to_owned(),
                })?;
        }
        Ok(rows)
    }
}

/// On-device storage encoding of a weight tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WeightEncoding {
    Bf16,
    F16,
    F32,
    Int8,
    Fp8,
    NvFp4,
    /// `w4a8.convrot`: stored in 4 bits, unpacked for its layer's step and multiplied as `Int8`.
    W4a8,
    GgmlQ8_0,
    GgmlQ4_0,
    GgmlQ4_1,
    GgmlQ5_0,
    GgmlQ5_1,
    GgmlQ4K,
    GgmlQ5K,
    GgmlQ6K,
}

impl WeightEncoding {
    /// All supported weight encodings in canonical order.
    pub const ALL: &'static [Self] = &[
        Self::Bf16,
        Self::F16,
        Self::F32,
        Self::Int8,
        Self::Fp8,
        Self::NvFp4,
        Self::W4a8,
        Self::GgmlQ8_0,
        Self::GgmlQ4_0,
        Self::GgmlQ4_1,
        Self::GgmlQ5_0,
        Self::GgmlQ5_1,
        Self::GgmlQ4K,
        Self::GgmlQ5K,
        Self::GgmlQ6K,
    ];

    /// Canonical wire/diagnostic string.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::F16 => "f16",
            Self::F32 => "f32",
            Self::Int8 => "int8",
            Self::Fp8 => "fp8",
            Self::NvFp4 => "nvfp4",
            Self::W4a8 => "w4a8",
            Self::GgmlQ8_0 => "ggml_q8_0",
            Self::GgmlQ4_0 => "ggml_q4_0",
            Self::GgmlQ4_1 => "ggml_q4_1",
            Self::GgmlQ5_0 => "ggml_q5_0",
            Self::GgmlQ5_1 => "ggml_q5_1",
            Self::GgmlQ4K => "ggml_q4k",
            Self::GgmlQ5K => "ggml_q5k",
            Self::GgmlQ6K => "ggml_q6k",
        }
    }

    /// Corresponding D5 [`WeightFidelity`] effect tag for this weight encoding.
    #[inline]
    pub const fn fidelity(self) -> WeightFidelity {
        match self {
            Self::Bf16 | Self::F16 | Self::F32 => WeightFidelity::Exact,
            Self::Int8 => WeightFidelity::Int8,
            Self::Fp8 => WeightFidelity::Fp8,
            Self::NvFp4 => WeightFidelity::NvFp4,
            Self::W4a8 => WeightFidelity::W4a8,
            Self::GgmlQ8_0 => WeightFidelity::GgmlQ8_0,
            Self::GgmlQ4_0 => WeightFidelity::GgmlQ4_0,
            Self::GgmlQ4_1 => WeightFidelity::GgmlQ4_1,
            Self::GgmlQ5_0 => WeightFidelity::GgmlQ5_0,
            Self::GgmlQ5_1 => WeightFidelity::GgmlQ5_1,
            Self::GgmlQ4K => WeightFidelity::GgmlQ4K,
            Self::GgmlQ5K => WeightFidelity::GgmlQ5K,
            Self::GgmlQ6K => WeightFidelity::GgmlQ6K,
        }
    }

    /// What the matrix product reads: `Int8` for `W4a8`, else the encoding itself.
    #[inline]
    pub const fn computed(self) -> Self {
        match self {
            Self::W4a8 => Self::Int8,
            other => other,
        }
    }

    /// `bf16`, `f16` or `f32`: one stored element per logical element.
    #[inline]
    pub const fn is_dense(self) -> bool {
        matches!(self, Self::Bf16 | Self::F16 | Self::F32)
    }

    /// The ggml encoding this is: `GgmlQuant` knows its blocks.
    #[inline]
    pub const fn ggml(self) -> Option<GgmlQuant> {
        Some(match self {
            Self::GgmlQ8_0 => GgmlQuant::Q8_0,
            Self::GgmlQ4_0 => GgmlQuant::Q4_0,
            Self::GgmlQ4_1 => GgmlQuant::Q4_1,
            Self::GgmlQ5_0 => GgmlQuant::Q5_0,
            Self::GgmlQ5_1 => GgmlQuant::Q5_1,
            Self::GgmlQ4K => GgmlQuant::Q4K,
            Self::GgmlQ5K => GgmlQuant::Q5K,
            Self::GgmlQ6K => GgmlQuant::Q6K,
            Self::Bf16 | Self::F16 | Self::F32 | Self::Int8 | Self::Fp8 | Self::NvFp4 | Self::W4a8 => return None,
        })
    }

    /// Whether this is one of ggml's encodings.
    #[inline]
    pub const fn is_ggml(self) -> bool {
        self.ggml().is_some()
    }

    /// Device layout of a quantized `[n, k]` linear weight, the `cozytensors` parts its GEMM reads:
    /// `Int8` is `int8.convrot` (rotation 256) and `Fp8` is `fp8.rowwise` (E4M3), each `weight`
    /// `[n, k]` plus an F32 `scale` per row; `NvFp4` is `weight` `[n, k/2]`, an E4M3 `scale` per 16
    /// values in cuBLASLt's order ([`nvfp4_scale_at`]) and F32 `scale_2`; `W4a8` is `weight` `[n, k/2]`, E4M3 `group_scale` `[n, k/16]`, F32 `scale` per row
    /// and the 16 levels of `codebook`. `None` for other encodings or a shape that is not `[n, k]` or
    /// `[experts, n, k]`.
    pub fn quant_layout(self, shape: &[usize]) -> Option<QuantLayout> {
        let (n, k) = match *shape {
            [n, k] => (n, k),
            // Experts behind one another are one matrix.
            [experts, n, k] => (experts.checked_mul(n)?, k),
            _ => return None,
        };
        let (n, k) = (n as u64, k as u64);
        let (codes, groups, rows) = (n.checked_mul(k.div_ceil(2)), n.checked_mul(k.div_ceil(16)), n.checked_mul(4));
        let sizes: &[(&'static str, Option<u64>)] = match self {
            Self::Int8 | Self::Fp8 => &[("weight", n.checked_mul(k)), ("scale", rows)],
            Self::NvFp4 => &[("weight", codes), ("scale", nvfp4_scale_bytes(n, k)), ("scale_2", Some(4))],
            Self::W4a8 => &[("weight", codes), ("group_scale", groups), ("scale", rows), ("codebook", Some(64))],
            _ => return None,
        };
        let mut layout = QuantLayout {
            parts: [QuantPart::default(); 4],
            count: 0,
            bytes: 0,
        };
        for &(role, bytes) in sizes {
            let offset = layout.bytes.checked_next_multiple_of(QUANT_PART_ALIGN)?;
            let bytes = bytes?;
            layout.parts[layout.count] = QuantPart {
                role,
                offset,
                bytes,
            };
            layout.count += 1;
            layout.bytes = offset.checked_add(bytes)?;
        }
        layout.bytes = layout.bytes.checked_next_multiple_of(QUANT_PART_ALIGN)?;
        Some(layout)
    }

    /// Device bytes of a weight of `shape`: dense elements, GGML blocks, or a [`QuantLayout`].
    pub fn device_bytes(self, shape: &[usize]) -> Option<u64> {
        let numel = shape
            .iter()
            .try_fold(1u64, |acc, &d| acc.checked_mul(d as u64))?;
        match self {
            Self::F32 => numel.checked_mul(4),
            Self::Bf16 | Self::F16 => numel.checked_mul(2),
            Self::Int8 | Self::Fp8 | Self::NvFp4 | Self::W4a8 => self.quant_layout(shape).map(|l| l.bytes),
            _ => {
                let quant = self.ggml()?;
                numel.div_ceil(quant.block_size()).checked_mul(quant.struct_bytes())
            }
        }
    }
}

/// Where cuBLASLt reads the scale of block `blk` (16 values) of `row`, of a matrix with `num_blocks` in a row: tiles of 128 rows and 4
/// blocks. As `nvfp4_scales.cuh` has it for the kernels.
pub fn nvfp4_scale_at(row: usize, blk: usize, num_blocks: usize) -> usize {
    let tile = row / 128 * num_blocks.div_ceil(4) + blk / 4;
    (tile * 32 + row % 32) * 16 + row % 128 / 32 * 4 + blk % 4
}

/// Bytes of the scales of `[n, k]` in that order: whole tiles.
pub(crate) fn nvfp4_scale_bytes(n: u64, k: u64) -> Option<u64> {
    n.checked_next_multiple_of(128)?.checked_mul(k.div_ceil(16).checked_next_multiple_of(4)?)
}

/// The scales of an NVFP4 weight `[n, k]` in cuBLASLt's order, from a file that has them row by row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Nvfp4ScaleOrder {
    rows: usize,
    num_blocks: usize,
}

impl Nvfp4ScaleOrder {
    pub(crate) fn new(n: usize, k: usize) -> Self {
        Self { rows: n, num_blocks: k.div_ceil(16) }
    }

    /// Bytes in the file.
    pub(crate) fn file_bytes(self) -> usize {
        self.rows * self.num_blocks
    }

    /// Writes the bytes from `at` on. `read` gives those of the file from an offset on; it is asked for the rows of 128 at a time.
    pub(crate) fn write<E>(self, at: usize, mut out: &mut [u8], mut read: impl FnMut(usize, &mut [u8]) -> Result<(), E>) -> Result<(), E> {
        let (blocks, group) = (self.num_blocks, self.num_blocks.div_ceil(4) * 512);
        let (mut rows, mut part) = (vec![0u8; 128 * blocks], Vec::new());
        let mut at = at;
        while !out.is_empty() {
            let (nth, skip) = (at / group, at % group);
            let have = (128 * blocks).min(self.file_bytes().saturating_sub(nth * 128 * blocks));
            read(nth * 128 * blocks, &mut rows[..have])?;
            let now = (group - skip).min(out.len());
            let (to, rest) = std::mem::take(&mut out).split_at_mut(now);
            if now == group {
                self.order(&rows[..have], to);
            } else {
                part.resize(group, 0);
                self.order(&rows[..have], &mut part);
                to.copy_from_slice(&part[skip..skip + now]);
            }
            (at, out) = (at + now, rest);
        }
        Ok(())
    }

    /// Up to 128 rows of the file, as `nvfp4_scale_at` has them.
    fn order(self, rows: &[u8], out: &mut [u8]) {
        let blocks = self.num_blocks;
        if rows.len() < 128 * blocks || !blocks.is_multiple_of(4) {
            out.fill(0);
            for (row, scales) in rows.chunks_exact(blocks).enumerate() {
                for (blk, scale) in scales.iter().enumerate() {
                    out[nvfp4_scale_at(row, blk, blocks)] = *scale;
                }
            }
            return;
        }
        // Tile by tile, four scales at once: five times as fast as row by row. A streamed weight comes by in every step.
        for (nth, tile) in out.as_chunks_mut::<512>().0.iter_mut().enumerate() {
            for (row, line) in tile.as_chunks_mut::<16>().0.iter_mut().enumerate() {
                for (quarter, four) in line.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let at = (quarter * 32 + row) * blocks + nth * 4;
                    four.copy_from_slice(&rows[at..at + 4]);
                }
            }
        }
    }
}

/// A file's scales, row by row, in cuBLASLt's order.
pub fn nvfp4_scales_in_order(rows: &[u8], n: usize, k: usize, out: &mut [u8]) -> Result<(), String> {
    let order = Nvfp4ScaleOrder::new(n, k);
    if n == 0 || k == 0 || order.file_bytes() != rows.len() || nvfp4_scale_bytes(n as u64, k as u64) != Some(out.len() as u64) {
        return Err(format!("{} scales into {} bytes for an NVFP4 weight of [{n}, {k}]", rows.len(), out.len()));
    }
    order.write(0, out, |at, to| {
        to.copy_from_slice(&rows[at..at + to.len()]);
        Ok(())
    })
}

/// Alignment of every part, and of the total, in a quantized weight's device buffer.
pub const QUANT_PART_ALIGN: u64 = 256;

/// Zeroed trailing byte padding reserved after GGML block-quantized weight buffers on CUDA so
/// `ggml-cuda` `mmq` / `mmvq` kernels (`MATRIX_ROW_PADDING = 512`) never read unmapped pages or
/// uninitialized NaNs past rows whose width is not divisible by 512.
pub const GGML_WEIGHT_TAIL_BYTES: u64 = 512;

/// One part of a quantized weight in its device buffer.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct QuantPart {
    pub role: &'static str,
    pub offset: u64,
    pub bytes: u64,
}

/// Packed device layout of a quantized linear weight ([`WeightEncoding::quant_layout`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuantLayout {
    parts: [QuantPart; 4],
    count: usize,
    /// Buffer length, a multiple of [`QUANT_PART_ALIGN`].
    pub bytes: u64,
}

impl QuantLayout {
    pub fn parts(&self) -> &[QuantPart] {
        &self.parts[..self.count]
    }

    pub fn offset(&self, role: &str) -> Option<u64> {
        self.parts()
            .iter()
            .find(|p| p.role == role)
            .map(|p| p.offset)
    }
}

/// Total staging slot byte footprint for laying out `weights` sequentially with each weight
/// aligned to [`QUANT_PART_ALIGN`] (256 bytes), matching `LiveExecBackend::weight_h2d`.
pub fn staged_weights_bytes(weights: &[WeightRef]) -> Option<u64> {
    let mut cursor = 0u64;
    for w in weights {
        cursor = cursor.checked_next_multiple_of(QUANT_PART_ALIGN)?;
        cursor = cursor.checked_add(w.bytes)?;
        if w.encoding.is_ggml() {
            cursor = cursor.checked_add(GGML_WEIGHT_TAIL_BYTES)?;
        }
    }
    Some(cursor)
}

/// The slot that `weights` and, behind them, a block's `inputs` take, laid out as `LiveExecBackend::weight_h2d` does.
pub fn staged_bytes(weights: &[WeightRef], inputs: &[(ValId, u64)]) -> Option<u64> {
    inputs.iter().try_fold(staged_weights_bytes(weights)?, |end, &(_, bytes)| {
        end.checked_next_multiple_of(QUANT_PART_ALIGN)?.checked_add(bytes)
    })
}

impl From<GgmlQuant> for WeightEncoding {
    fn from(quant: GgmlQuant) -> Self {
        match quant {
            GgmlQuant::Q8_0 => Self::GgmlQ8_0,
            GgmlQuant::Q4_0 => Self::GgmlQ4_0,
            GgmlQuant::Q4_1 => Self::GgmlQ4_1,
            GgmlQuant::Q5_0 => Self::GgmlQ5_0,
            GgmlQuant::Q5_1 => Self::GgmlQ5_1,
            GgmlQuant::Q4K => Self::GgmlQ4K,
            GgmlQuant::Q5K => Self::GgmlQ5K,
            GgmlQuant::Q6K => Self::GgmlQ6K,
        }
    }
}

impl fmt::Display for WeightEncoding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// The rows of a weight that one projection reads, the first and of how many: it then makes only these of its outputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct WeightRows {
    pub start: usize,
    pub of: usize,
}

/// Declarative reference to a named weight tensor and its exact device byte footprint.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct WeightRef {
    pub slot: String,
    pub key: String,
    pub bytes: u64,
    pub encoding: WeightEncoding,
    /// Optional per-use adapter subset recorded from `Ops::slot_with(role, &set)` (`A11`).
    /// `None` applies all active adapters targeting `slot`; `Some(names)` applies ONLY matching
    /// adapters for this weight use.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adapter_subset: Option<Vec<String>>,
    /// Where this use reads a part of the rows. The weight is loaded whole all the same.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rows: Option<WeightRows>,
}

impl WeightRef {
    pub fn new(
        slot: impl Into<String>,
        key: impl Into<String>,
        bytes: u64,
        encoding: WeightEncoding,
    ) -> Self {
        Self {
            slot: slot.into(),
            key: key.into(),
            bytes,
            encoding,
            adapter_subset: None,
            rows: None,
        }
    }

    /// How many rows the weight has where this use reads `read` of them.
    pub fn rows_in_all(&self, read: usize) -> usize {
        self.rows.map_or(read, |rows| rows.of)
    }

    /// Where the rows of this use begin, in bytes. `None` for a weight with its scales behind all of its rows, where one
    /// place isn't enough.
    pub(crate) fn first_byte(&self) -> Option<u64> {
        let Some(rows) = self.rows else { return Some(0) };
        self.encoding.quant_layout(&[1, 1]).is_none().then(|| self.bytes / rows.of.max(1) as u64 * rows.start as u64)
    }

    /// Attach a canonicalized per-use adapter subset (`ops.slot_with`) to this weight reference.
    pub fn with_adapter_subset(mut self, subset: Option<Vec<String>>) -> Self {
        self.adapter_subset = subset.map(|mut names| {
            names.sort();
            names.dedup();
            names
        });
        self
    }

    /// Canonical `(slot, scoped_key)` cache identity distinguishing full-slot weight uses
    /// (`adapter_subset == None`) from subset-scoped `ops.slot_with` uses (`adapter_subset == Some`)
    /// so both can coexist safely in one graph, pinned map, or staging slot (`A11`).
    pub fn scoped_cache_key(&self) -> (String, String) {
        match &self.adapter_subset {
            None => (self.slot.clone(), self.key.clone()),
            Some(names) => (
                self.slot.clone(),
                format!("{}::adapters[{}]", self.key, names.join(",")),
            ),
        }
    }
}

/// D5 independent effect field: operand (activation) quantization performed by a kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OperandQuant {
    Full,
    Fp8,
    Int8,
    NvFp4,
}

impl OperandQuant {
    #[inline]
    pub const fn mask(self) -> OperandQuantMask {
        match self {
            Self::Full => OperandQuantMask::FULL,
            Self::Fp8 => OperandQuantMask::FP8,
            Self::Int8 => OperandQuantMask::INT8,
            Self::NvFp4 => OperandQuantMask::NVFP4,
        }
    }
}

/// Bitmask of allowed [`OperandQuant`] effects (no total order assumed).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct OperandQuantMask(u8);

impl OperandQuantMask {
    pub const FULL: Self = Self(1 << 0);
    pub const FP8: Self = Self(1 << 1);
    pub const INT8: Self = Self(1 << 2);
    pub const NVFP4: Self = Self(1 << 3);
    pub const ANY: Self = Self(0b1111);

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    pub const fn intersect(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    #[inline]
    pub const fn contains(self, value: OperandQuant) -> bool {
        (self.0 & value.mask().0) != 0
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

/// D5 independent effect field: weight fidelity consumed by a kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WeightFidelity {
    Exact,
    Fp8,
    Int8,
    NvFp4,
    W4a8,
    GgmlQ8_0,
    GgmlQ4_0,
    GgmlQ4_1,
    GgmlQ5_0,
    GgmlQ5_1,
    GgmlQ4K,
    GgmlQ5K,
    GgmlQ6K,
}

impl WeightFidelity {
    #[inline]
    pub const fn mask(self) -> WeightFidelityMask {
        match self {
            Self::Exact => WeightFidelityMask::EXACT,
            Self::Fp8 => WeightFidelityMask::FP8,
            Self::Int8 => WeightFidelityMask::INT8,
            Self::NvFp4 => WeightFidelityMask::NVFP4,
            Self::W4a8 => WeightFidelityMask::W4A8,
            Self::GgmlQ8_0 => WeightFidelityMask::GGML_Q8_0,
            Self::GgmlQ4_0 => WeightFidelityMask::GGML_Q4_0,
            Self::GgmlQ4_1 => WeightFidelityMask::GGML_Q4_1,
            Self::GgmlQ5_0 => WeightFidelityMask::GGML_Q5_0,
            Self::GgmlQ5_1 => WeightFidelityMask::GGML_Q5_1,
            Self::GgmlQ4K => WeightFidelityMask::GGML_Q4K,
            Self::GgmlQ5K => WeightFidelityMask::GGML_Q5K,
            Self::GgmlQ6K => WeightFidelityMask::GGML_Q6K,
        }
    }
}

/// Bitmask of allowed [`WeightFidelity`] effects.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct WeightFidelityMask(u16);

impl WeightFidelityMask {
    pub const EXACT: Self = Self(1 << 0);
    pub const FP8: Self = Self(1 << 1);
    pub const INT8: Self = Self(1 << 2);
    pub const NVFP4: Self = Self(1 << 3);
    pub const GGML_Q8_0: Self = Self(1 << 4);
    pub const GGML_Q4K: Self = Self(1 << 5);
    pub const GGML_Q5_0: Self = Self(1 << 6);
    pub const GGML_Q5_1: Self = Self(1 << 7);
    pub const GGML_Q5K: Self = Self(1 << 8);
    pub const GGML_Q6K: Self = Self(1 << 9);
    pub const GGML_Q4_0: Self = Self(1 << 10);
    pub const GGML_Q4_1: Self = Self(1 << 11);
    pub const W4A8: Self = Self(1 << 12);
    pub const ANY: Self = Self(0x1FFF);

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    pub const fn intersect(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    #[inline]
    pub const fn contains(self, value: WeightFidelity) -> bool {
        (self.0 & value.mask().0) != 0
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

/// D5 independent effect field: internal accumulation precision of a kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Accumulation {
    F32,
    F16,
    Bf16,
    I32,
}

impl Accumulation {
    #[inline]
    pub const fn mask(self) -> AccumulationMask {
        match self {
            Self::F32 => AccumulationMask::F32,
            Self::F16 => AccumulationMask::F16,
            Self::Bf16 => AccumulationMask::BF16,
            Self::I32 => AccumulationMask::I32,
        }
    }
}

/// Bitmask of allowed [`Accumulation`] precisions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AccumulationMask(u8);

impl AccumulationMask {
    pub const F32: Self = Self(1 << 0);
    pub const F16: Self = Self(1 << 1);
    pub const BF16: Self = Self(1 << 2);
    pub const I32: Self = Self(1 << 3);
    pub const F32_OR_I32: Self = Self((1 << 0) | (1 << 3));
    pub const ANY: Self = Self(0b1111);

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    pub const fn intersect(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    #[inline]
    pub const fn contains(self, value: Accumulation) -> bool {
        (self.0 & value.mask().0) != 0
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

/// D5 independent effect field: transcendental / elementary math approximation class.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Approximation {
    Exact,
    FastMath,
}

/// D5 independent effect field: sparsity / attention masking class.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Sparsity {
    Dense,
    Causal,
    BlockSparse,
}

impl Sparsity {
    #[inline]
    pub const fn mask(self) -> SparsityMask {
        match self {
            Self::Dense => SparsityMask::DENSE,
            Self::Causal => SparsityMask::CAUSAL,
            Self::BlockSparse => SparsityMask::BLOCK_SPARSE,
        }
    }
}

/// Bitmask of allowed [`Sparsity`] effects.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SparsityMask(u8);

impl SparsityMask {
    pub const DENSE: Self = Self(1 << 0);
    pub const CAUSAL: Self = Self(1 << 1);
    pub const BLOCK_SPARSE: Self = Self(1 << 2);
    pub const ANY: Self = Self(0b0111);

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    pub const fn intersect(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    #[inline]
    pub const fn contains(self, value: Sparsity) -> bool {
        (self.0 & value.mask().0) != 0
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

/// D5 independent effect field: determinism guarantee across identical invocations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Determinism {
    Deterministic,
    NonDeterministic,
}

/// Concrete numerical effect profile declared by one kernel table row (D5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PrecisionEffects {
    pub operand_quant: OperandQuant,
    pub weight_fidelity: WeightFidelity,
    pub accumulation: Accumulation,
    pub approximation: Approximation,
    pub sparsity: Sparsity,
    pub determinism: Determinism,
}

impl PrecisionEffects {
    /// Exact F32-accumulated dense deterministic kernel effects.
    pub const EXACT_DENSE_F32: Self = Self {
        operand_quant: OperandQuant::Full,
        weight_fidelity: WeightFidelity::Exact,
        accumulation: Accumulation::F32,
        approximation: Approximation::Exact,
        sparsity: Sparsity::Dense,
        determinism: Determinism::Deterministic,
    };
}

/// One field-level mismatch between a site's [`PrecisionReq`] and a candidate kernel's
/// [`PrecisionEffects`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum PrecisionMismatch {
    OperandQuant {
        kernel: OperandQuant,
        allowed: OperandQuantMask,
    },
    WeightFidelity {
        kernel: WeightFidelity,
        allowed: WeightFidelityMask,
    },
    Accumulation {
        kernel: Accumulation,
        allowed: AccumulationMask,
    },
    Approximation {
        kernel: Approximation,
    },
    Sparsity {
        kernel: Sparsity,
        allowed: SparsityMask,
    },
    Determinism {
        kernel: Determinism,
    },
}

impl fmt::Display for PrecisionMismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OperandQuant { kernel, allowed } => {
                write!(
                    f,
                    "operand_quant={kernel:?} not in allowed mask 0x{:02x}",
                    allowed.0
                )
            }
            Self::WeightFidelity { kernel, allowed } => {
                write!(
                    f,
                    "weight_fidelity={kernel:?} not in allowed mask 0x{:02x}",
                    allowed.0
                )
            }
            Self::Accumulation { kernel, allowed } => {
                write!(
                    f,
                    "accumulation={kernel:?} not in allowed mask 0x{:02x}",
                    allowed.0
                )
            }
            Self::Approximation { kernel } => {
                write!(
                    f,
                    "approximation={kernel:?} disallowed (exact math required)"
                )
            }
            Self::Sparsity { kernel, allowed } => {
                write!(
                    f,
                    "sparsity={kernel:?} not in allowed mask 0x{:02x}",
                    allowed.0
                )
            }
            Self::Determinism { kernel } => {
                write!(
                    f,
                    "determinism={kernel:?} disallowed (deterministic kernel required)"
                )
            }
        }
    }
}

/// Per-site numerical contract (D5: independent effect constraints, no total order).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PrecisionReq {
    pub allowed_operand_quant: OperandQuantMask,
    pub allowed_weight_fidelity: WeightFidelityMask,
    pub allowed_accumulation: AccumulationMask,
    pub allow_fast_math: bool,
    pub allowed_sparsity: SparsityMask,
    pub require_deterministic: bool,
}

impl PrecisionReq {
    /// Strict exact dense F32 accumulation, deterministic, no fast-math approximations.
    pub const fn strict_f32() -> Self {
        Self {
            allowed_operand_quant: OperandQuantMask::FULL,
            allowed_weight_fidelity: WeightFidelityMask::EXACT,
            allowed_accumulation: AccumulationMask::F32,
            allow_fast_math: false,
            allowed_sparsity: SparsityMask::DENSE,
            require_deterministic: true,
        }
    }

    /// Standard exact dense contract (full operands, exact weights, F32 accumulation, exact math).
    pub const fn exact_dense() -> Self {
        Self {
            allowed_operand_quant: OperandQuantMask::FULL,
            allowed_weight_fidelity: WeightFidelityMask::EXACT,
            allowed_accumulation: AccumulationMask::F32,
            allow_fast_math: false,
            allowed_sparsity: SparsityMask::DENSE,
            require_deterministic: false,
        }
    }

    /// Default site contract tailored to a declared [`WeightEncoding`].
    pub const fn for_weight_encoding(encoding: WeightEncoding) -> Self {
        let allowed_operand_quant = match encoding {
            WeightEncoding::Bf16 | WeightEncoding::F16 | WeightEncoding::F32 => {
                OperandQuantMask::FULL
            }
            WeightEncoding::Int8 | WeightEncoding::W4a8 => OperandQuantMask::FULL.union(OperandQuantMask::INT8),
            WeightEncoding::Fp8 => OperandQuantMask::FULL.union(OperandQuantMask::FP8),
            WeightEncoding::NvFp4 => OperandQuantMask::FULL.union(OperandQuantMask::NVFP4),
            _ => OperandQuantMask::FULL.union(OperandQuantMask::INT8),
        };
        let allowed_accumulation = match encoding {
            WeightEncoding::Int8 | WeightEncoding::W4a8 => AccumulationMask::F32_OR_I32,
            ggml if ggml.is_ggml() => AccumulationMask::F32_OR_I32,
            _ => AccumulationMask::F32,
        };
        Self {
            allowed_operand_quant,
            allowed_weight_fidelity: encoding.fidelity().mask(),
            allowed_accumulation,
            allow_fast_math: false,
            allowed_sparsity: SparsityMask::DENSE,
            require_deterministic: false,
        }
    }

    /// Permissive contract accepting any declared kernel effect.
    pub const fn permissive() -> Self {
        Self {
            allowed_operand_quant: OperandQuantMask::ANY,
            allowed_weight_fidelity: WeightFidelityMask::ANY,
            allowed_accumulation: AccumulationMask::ANY,
            allow_fast_math: true,
            allowed_sparsity: SparsityMask::ANY,
            require_deterministic: false,
        }
    }

    /// Override allowed sparsity mask.
    pub const fn with_sparsity(mut self, mask: SparsityMask) -> Self {
        self.allowed_sparsity = mask;
        self
    }

    /// Override allowed accumulation mask.
    pub const fn with_accumulation(mut self, mask: AccumulationMask) -> Self {
        self.allowed_accumulation = mask;
        self
    }

    /// Override allowed operand quantization mask.
    pub const fn with_operand_quant(mut self, mask: OperandQuantMask) -> Self {
        self.allowed_operand_quant = mask;
        self
    }

    /// Override determinism requirement.
    pub const fn with_deterministic(mut self, require_deterministic: bool) -> Self {
        self.require_deterministic = require_deterministic;
        self
    }

    /// Intersect two site precision contracts; fails loudly if any independent field becomes empty.
    pub fn intersect(&self, other: &Self) -> Result<Self, GraphError> {
        let allowed_operand_quant = self
            .allowed_operand_quant
            .intersect(other.allowed_operand_quant);
        if allowed_operand_quant.is_empty() {
            return Err(GraphError::EmptyPrecisionIntersection {
                field: "operand_quant",
            });
        }
        let allowed_weight_fidelity = self
            .allowed_weight_fidelity
            .intersect(other.allowed_weight_fidelity);
        if allowed_weight_fidelity.is_empty() {
            return Err(GraphError::EmptyPrecisionIntersection {
                field: "weight_fidelity",
            });
        }
        let allowed_accumulation = self
            .allowed_accumulation
            .intersect(other.allowed_accumulation);
        if allowed_accumulation.is_empty() {
            return Err(GraphError::EmptyPrecisionIntersection {
                field: "accumulation",
            });
        }
        let allowed_sparsity = self.allowed_sparsity.intersect(other.allowed_sparsity);
        if allowed_sparsity.is_empty() {
            return Err(GraphError::EmptyPrecisionIntersection { field: "sparsity" });
        }
        Ok(Self {
            allowed_operand_quant,
            allowed_weight_fidelity,
            allowed_accumulation,
            allow_fast_math: self.allow_fast_math && other.allow_fast_math,
            allowed_sparsity,
            require_deterministic: self.require_deterministic || other.require_deterministic,
        })
    }

    /// Verify a candidate kernel's declared [`PrecisionEffects`] against every independent axis.
    pub fn check_effects(&self, effects: &PrecisionEffects) -> Result<(), Vec<PrecisionMismatch>> {
        let mut mismatches = Vec::new();
        if !self.allowed_operand_quant.contains(effects.operand_quant) {
            mismatches.push(PrecisionMismatch::OperandQuant {
                kernel: effects.operand_quant,
                allowed: self.allowed_operand_quant,
            });
        }
        if !self
            .allowed_weight_fidelity
            .contains(effects.weight_fidelity)
        {
            mismatches.push(PrecisionMismatch::WeightFidelity {
                kernel: effects.weight_fidelity,
                allowed: self.allowed_weight_fidelity,
            });
        }
        if !self.allowed_accumulation.contains(effects.accumulation) {
            mismatches.push(PrecisionMismatch::Accumulation {
                kernel: effects.accumulation,
                allowed: self.allowed_accumulation,
            });
        }
        if !self.allow_fast_math && matches!(effects.approximation, Approximation::FastMath) {
            mismatches.push(PrecisionMismatch::Approximation {
                kernel: effects.approximation,
            });
        }
        if !self.allowed_sparsity.contains(effects.sparsity) {
            mismatches.push(PrecisionMismatch::Sparsity {
                kernel: effects.sparsity,
                allowed: self.allowed_sparsity,
            });
        }
        if self.require_deterministic
            && matches!(effects.determinism, Determinism::NonDeterministic)
        {
            mismatches.push(PrecisionMismatch::Determinism {
                kernel: effects.determinism,
            });
        }
        if mismatches.is_empty() {
            Ok(())
        } else {
            Err(mismatches)
        }
    }
}

impl Default for PrecisionReq {
    fn default() -> Self {
        Self::exact_dense()
    }
}

fn is_zero(n: &usize) -> bool {
    *n == 0
}

/// Attention masking mode for [`OpKind::Attention`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AttentionMask {
    Dense,
    Causal,
    BlockSparse { block_size: usize },
    SolBlockSparse {
        block_size: usize,
        sink_tokens: usize,
        /// Optional explicit query sink token count for asymmetric `[P | U_cached | TV]` attention
        /// where protected query tokens sit at `Q[0..sink_q]` while cached unprotected KV tokens
        /// are spliced between protected and target keys. When `None`, derived from `sink_tokens`
        /// assuming cached tokens precede `Q[0]`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        sink_q_tokens: Option<usize>,
        tau: CanonicalF32,
        /// Up to so many single keys outside the chosen blocks are exact as well, a multiple of 64 up to 256. Two neighbouring blocks
        /// of queries share them.
        #[serde(default, skip_serializing_if = "is_zero")]
        extra_tokens: usize,
        /// The exact rows are the last ones instead of the first. The rows before them, queries and keys, end together.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        exact_at_end: bool,
    },
    RowBias,
}

impl AttentionMask {
    /// NVIDIA Sol 64×64 dynamic block-sparse INT8 attention with `sink_tokens` exact prefix tokens
    /// and sparsity threshold `tau` (MiniMax-H3 default: `tau = 1.0`).
    #[inline]
    pub fn sol_block_sparse(sink_tokens: usize, tau: f32) -> Self {
        Self::SolBlockSparse {
            block_size: 64,
            sink_tokens,
            sink_q_tokens: None,
            tau: CanonicalF32::new(tau),
            extra_tokens: 0,
            exact_at_end: false,
        }
    }

    /// Asymmetric NVIDIA Sol 64×64 dynamic block-sparse INT8 attention with separate query and key
    /// exact sink counts (`sink_q_tokens` for `Q[0..sink_q]`, `sink_k_tokens` for `K[0..sink_k]`),
    /// preserving exact Sol mask geometry when cached unprotected KV tokens are spliced between
    /// protected and target tokens (`[P | U_cached | TV]`).
    #[inline]
    pub fn sol_block_sparse_asymmetric(
        sink_q_tokens: usize,
        sink_k_tokens: usize,
        tau: f32,
    ) -> Self {
        Self::SolBlockSparse {
            block_size: 64,
            sink_tokens: sink_k_tokens,
            sink_q_tokens: Some(sink_q_tokens),
            tau: CanonicalF32::new(tau),
            extra_tokens: 0,
            exact_at_end: false,
        }
    }

    /// Required [`Sparsity`] effect class for this attention mask.
    #[inline]
    pub const fn required_sparsity(self) -> Sparsity {
        match self {
            Self::Dense | Self::RowBias => Sparsity::Dense,
            Self::Causal => Sparsity::Causal,
            Self::BlockSparse { .. } | Self::SolBlockSparse { .. } => Sparsity::BlockSparse,
        }
    }
}

impl AttentionParams {
    /// Whether the sparse kernel has to share key heads, to choose single keys too, or has its exact rows at the end.
    pub(crate) fn needs_more_than_sol(&self) -> bool {
        matches!(self.mask, AttentionMask::SolBlockSparse { extra_tokens, exact_at_end, .. } if extra_tokens > 0 || exact_at_end || self.kv_heads != self.heads)
    }
}

/// Concrete attention configuration.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AttentionParams {
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub mask: AttentionMask,
    pub scale: Option<CanonicalF32>,
}

/// Exact unpadded global query/key lengths carried on a sequence-parallel attention node (`A14`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct UlyssesAttnMeta {
    pub global_seq_q: usize,
    pub global_seq_kv: usize,
}

/// Segment attention visibility class carried inside [`AttnExtraMeta`] (`A13` / `review-5400-delta` A3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AttnSegKind {
    Causal,
    Block,
    Dense,
    Isolated,
}

/// Additive attention score bias layout carried inside [`AttnExtraMeta`] (`A13` / `review-5400-delta` A3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AttnBiasKind {
    Key,
    Segment,
}

/// Extended masking, dynamic `key_len`, and additive score `bias` metadata for
/// [`OpKind::MaskedAttention`] (`A13` / `review-5400-delta` A3).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AttnExtraMeta {
    pub q_segments: Vec<(AttnSegKind, usize)>,
    pub k_segments: Vec<(AttnSegKind, usize)>,
    /// Index into `node.inputs` holding the runtime valid key-length tensor (`I64` or `I32`).
    pub key_len_input: Option<usize>,
    /// Index into `node.inputs` holding the additive score bias tensor plus its [`AttnBiasKind`].
    pub bias_input: Option<(usize, AttnBiasKind)>,
}

impl AttnExtraMeta {
    /// Returns `true` when this metadata requires explicit additive masking/biasing beyond plain
    /// dense/causal SDPA.
    #[inline]
    pub fn needs_mask_or_bias(&self) -> bool {
        self.key_len_input.is_some()
            || self.bias_input.is_some()
            || self
                .q_segments
                .iter()
                .any(|&(k, _)| k != AttnSegKind::Dense)
            || self
                .k_segments
                .iter()
                .any(|&(k, _)| k != AttnSegKind::Dense)
    }
}

/// FFN activation inside [`OpKind::Moe`] (`A15`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FfnAct {
    Silu,
    Gelu,
    GeluErf,
    SwiGlu,
    GeGlu,
    /// `gate * sigmoid(1.702 * gate) * (up + 1)`, the gate at most 7 and up within 7 of 0.
    SwiGlu7,
    Relu2,
}

/// Router probability scoring rule inside [`Router`] (`A15`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RouterScore {
    Softmax,
    Sigmoid,
}

/// Router precision, scoring, renormalization, and combine dtype contract (`A15`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Router {
    pub dtype: DType,
    pub score: RouterScore,
    pub renorm: bool,
    pub combine: DType,
    /// What the experts' weights are multiplied by in the end.
    #[serde(default = "Router::unscaled")]
    pub scale: CanonicalF32,
}

impl Default for Router {
    fn default() -> Self {
        Self {
            dtype: DType::F32,
            score: RouterScore::Softmax,
            renorm: true,
            combine: DType::F32,
            scale: Self::unscaled(),
        }
    }
}

impl Router {
    fn unscaled() -> CanonicalF32 {
        CanonicalF32::new(1.0)
    }

    /// The `top_k` experts of a token by its `logits`, the best first and of two alike the first, each with the weight of its
    /// output. `pick_bias` is added to the scores for the choice only.
    pub(crate) fn picks(&self, logits: &[f32], pick_bias: Option<&[f32]>, top_k: usize) -> Vec<(usize, f32)> {
        let scores: Vec<f32> = match self.score {
            RouterScore::Softmax => {
                let largest = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let powers: Vec<f32> = logits.iter().map(|&l| (l - largest).exp()).collect();
                let sum: f32 = powers.iter().sum();
                let inverse = if sum > 0.0 { 1.0 / sum } else { 0.0 };
                powers.into_iter().map(|p| p * inverse).collect()
            }
            RouterScore::Sigmoid => logits.iter().map(|&l| (1.0 / (1.0 + (-f64::from(l)).exp())) as f32).collect(),
        };
        let chosen_by = |e: usize| scores[e] + pick_bias.map_or(0.0, |bias| bias[e]);
        let mut order: Vec<usize> = (0..scores.len()).collect();
        order.sort_by(|&a, &b| chosen_by(b).total_cmp(&chosen_by(a)).then(a.cmp(&b)));
        order.truncate(top_k);
        let sum: f32 = order.iter().map(|&e| scores[e]).sum();
        let sum = if self.renorm && sum > 0.0 { sum } else { 1.0 };
        order.into_iter().map(|e| (e, scores[e] / sum * self.scale.to_f32())).collect()
    }
}

/// Weight-key naming convention for [`Moe`] (`A15`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MoeKeys {
    pub router: String,
    pub expert_prefix: String,
    pub shared_prefix: Option<String>,
    pub gate_proj: String,
    pub up_proj: String,
    pub down_proj: String,
    /// When `true`, routed experts are stored as 3 packed 3D `[experts, out, in]` tensors
    /// (`{gate_proj}.weight`, `{up_proj}.weight`, `{down_proj}.weight`) rather than `experts`
    /// separate `{expert_prefix}.{e}.{proj}.weight` tensors (GGUF Qwen4 / Qwen3.5-MoE layout).
    #[serde(default)]
    pub packed_experts: bool,
    /// One number for each expert that steers the choice only ([`Router`]), if the model has them.
    #[serde(default)]
    pub pick_bias: Option<String>,
}

impl Default for MoeKeys {
    fn default() -> Self {
        Self {
            router: "gate".to_owned(),
            expert_prefix: "experts".to_owned(),
            shared_prefix: Some("shared_experts".to_owned()),
            gate_proj: "gate_proj".to_owned(),
            up_proj: "up_proj".to_owned(),
            down_proj: "down_proj".to_owned(),
            packed_experts: false,
            pick_bias: None,
        }
    }
}

/// Author-facing Mixture-of-Experts specification (`A15`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Moe {
    pub experts: usize,
    pub top_k: usize,
    pub shared: usize,
    pub hidden: usize,
    pub act: FfnAct,
    pub router: Router,
    pub keys: MoeKeys,
}

/// Resolved weights for one routed or shared expert inside [`OpKind::Moe`].
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MoeExpertWeights {
    pub gate_proj: Option<WeightRef>,
    pub up_proj: WeightRef,
    pub down_proj: WeightRef,
}

impl MoeExpertWeights {
    /// In 8 bits, or in 4 that become 8 before the product.
    pub(crate) fn is_int8(&self) -> bool {
        let int8 = |w: &WeightRef| matches!(w.encoding, WeightEncoding::Int8 | WeightEncoding::W4a8);
        self.gate_proj.iter().chain([&self.up_proj, &self.down_proj]).all(int8)
    }
}

impl MoeExpertWeights {
    /// Gate, if there is one, up and down.
    pub(crate) fn parts(&self) -> impl Iterator<Item = &WeightRef> {
        self.gate_proj.iter().chain([&self.up_proj, &self.down_proj])
    }
}

/// Typed elementwise operation kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ElementwiseOp {
    Add,
    Sub,
    Mul,
    Silu,
    Gelu,
    Scale(CanonicalF32),
    Relu,
    LeakyRelu(CanonicalF32),
    Sigmoid,
    TwoSigmoid,
    GeluErf,
    Clamp {
        min: CanonicalF32,
        max: CanonicalF32,
    },
    /// Multiply tensor `a` by 1-element scalar tensor `b` (bound data, zero graph literal).
    ScaleBy,
    /// Numerically stable `softplus(x) = ln(1 + exp(x))` (`cr-445` M3 Qwen3.5 GDN).
    Softplus,
}

/// Normalization kind for explicit compound [`OpKind::Modulate`] and [`OpKind::ModulateLinear`]
/// ops (`cr-428`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NormKind {
    LayerNorm,
    RmsNorm,
}

/// Gate activation mode for explicit compound [`OpKind::GateResidual`] (`x + mode(gate) * y` in
/// F32 before output cast, `cr-428`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GateMode {
    /// `out = x + gate * y`
    Linear,
    /// `out = x + tanh(gate) * y` (F32 `tanhf` before output cast)
    Tanh,
    /// `out = x + sigmoid(gate) * y` (F32 `1 / (1 + exp(-gate))` before output cast)
    Sigmoid,
}

/// Compact `Copy` discriminant for [`OpKind`], used as lookup key in `const KERNEL_TABLE`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OpTag {
    RmsNorm,
    LayerNorm,
    GroupNorm,
    Linear,
    Attention,
    MaskedAttention,
    RoPE,
    QkNormRope,
    Modulate,
    ModulateLinear,
    GateResidual,
    SiluMul,
    Conv2d,
    Conv3d,
    CausalConv3d,
    Elementwise,
    Cast,
    Reshape,
    Slice,
    SliceAt,
    WriteSlice,
    ToRam,
    FromRam,
    Concat,
    Pad,
    UpsampleNearest2x,
    WeightH2D,
    BlockEnter,
    BlockExit,
    WeightConst,
    Permute,
    PixelShuffle,
    Pad2d,
    BatchNorm2d,
    AdaptiveAvgPool2d,
    Interpolate2dBilinear,
    Interpolate2dBicubic,
    WindowPartitionShift,
    WindowAttention,
    WindowAttention3d,
    WindowUnpartitionUnshift,
    DeformConv2d,
    MulSpatialGate,
    L2NormalizeRows,
    BmmNT,
    ScaleSoftmaxRows,
    QuickGelu,
    Expand,
    ScaleBy,
    ShardSequence,
    GatherSequence,
    Moe,
    Embedding,
    GatherRows,
    Argmax,
    RopePos,
    KvAttention,
    DeltaNet,
    GdnDecayGate,
    PleGateValue,
    GatedStreamSum,
    GatedStreamAdd,
    QsaIndexBlocks,
    TimestepEmbedding,
    Tap,
    Conv1d,
    ConvTranspose1d,
    Snake1d,
    KaiserSincResample1d,
}

impl OpTag {
    /// All supported operation tags in canonical order.
    pub const ALL: &'static [Self] = &[
        Self::RmsNorm,
        Self::LayerNorm,
        Self::GroupNorm,
        Self::Linear,
        Self::Attention,
        Self::MaskedAttention,
        Self::RoPE,
        Self::QkNormRope,
        Self::Modulate,
        Self::ModulateLinear,
        Self::GateResidual,
        Self::SiluMul,
        Self::Conv2d,
        Self::Conv3d,
        Self::CausalConv3d,
        Self::Elementwise,
        Self::Cast,
        Self::Reshape,
        Self::Slice,
        Self::SliceAt,
        Self::WriteSlice,
        Self::ToRam,
        Self::FromRam,
        Self::Concat,
        Self::Pad,
        Self::UpsampleNearest2x,
        Self::WeightH2D,
        Self::BlockEnter,
        Self::BlockExit,
        Self::WeightConst,
        Self::Permute,
        Self::PixelShuffle,
        Self::Pad2d,
        Self::BatchNorm2d,
        Self::AdaptiveAvgPool2d,
        Self::Interpolate2dBilinear,
        Self::Interpolate2dBicubic,
        Self::WindowPartitionShift,
        Self::WindowAttention,
        Self::WindowAttention3d,
        Self::WindowUnpartitionUnshift,
        Self::DeformConv2d,
        Self::MulSpatialGate,
        Self::L2NormalizeRows,
        Self::BmmNT,
        Self::ScaleSoftmaxRows,
        Self::QuickGelu,
        Self::Expand,
        Self::ScaleBy,
        Self::ShardSequence,
        Self::GatherSequence,
        Self::Moe,
        Self::Embedding,
        Self::GatherRows,
        Self::Argmax,
        Self::RopePos,
        Self::KvAttention,
        Self::DeltaNet,
        Self::GdnDecayGate,
        Self::PleGateValue,
        Self::GatedStreamSum,
        Self::GatedStreamAdd,
        Self::QsaIndexBlocks,
        Self::TimestepEmbedding,
        Self::Tap,
        Self::Conv1d,
        Self::ConvTranspose1d,
        Self::Snake1d,
        Self::KaiserSincResample1d,
    ];

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RmsNorm => "rms_norm",
            Self::LayerNorm => "layer_norm",
            Self::GroupNorm => "group_norm",
            Self::Linear => "linear",
            Self::Attention => "attention",
            Self::MaskedAttention => "masked_attention",
            Self::RoPE => "rope",
            Self::QkNormRope => "qk_norm_rope",
            Self::Modulate => "modulate",
            Self::ModulateLinear => "modulate_linear",
            Self::GateResidual => "gate_residual",
            Self::SiluMul => "silu_mul",
            Self::Conv2d => "conv2d",
            Self::Conv3d => "conv3d",
            Self::CausalConv3d => "causal_conv3d",
            Self::Elementwise => "elementwise",
            Self::Cast => "cast",
            Self::Reshape => "reshape",
            Self::Slice => "slice",
            Self::SliceAt => "slice_at",
            Self::WriteSlice => "write_slice",
            Self::ToRam => "to_ram",
            Self::FromRam => "from_ram",
            Self::Concat => "concat",
            Self::Pad => "pad",
            Self::UpsampleNearest2x => "upsample_nearest_2x",
            Self::WeightH2D => "weight_h2d",
            Self::BlockEnter => "block_enter",
            Self::BlockExit => "block_exit",
            Self::WeightConst => "weight_const",
            Self::Permute => "permute",
            Self::PixelShuffle => "pixel_shuffle",
            Self::Pad2d => "pad_2d",
            Self::BatchNorm2d => "batch_norm_2d",
            Self::AdaptiveAvgPool2d => "adaptive_avg_pool_2d",
            Self::Interpolate2dBilinear => "interpolate_2d_bilinear",
            Self::Interpolate2dBicubic => "interpolate_2d_bicubic",
            Self::WindowPartitionShift => "window_partition_shift",
            Self::WindowAttention => "window_attention",
            Self::WindowAttention3d => "window_attention_3d",
            Self::WindowUnpartitionUnshift => "window_unpartition_unshift",
            Self::DeformConv2d => "deform_conv_2d",
            Self::MulSpatialGate => "mul_spatial_gate",
            Self::L2NormalizeRows => "l2_normalize_rows",
            Self::BmmNT => "bmm_nt",
            Self::ScaleSoftmaxRows => "scale_softmax_rows",
            Self::QuickGelu => "quick_gelu",
            Self::Expand => "expand",
            Self::ScaleBy => "scale_by",
            Self::ShardSequence => "shard_sequence",
            Self::GatherSequence => "gather_sequence",
            Self::Moe => "moe",
            Self::Embedding => "embedding",
            Self::GatherRows => "gather_rows",
            Self::Argmax => "argmax",
            Self::RopePos => "rope_pos",
            Self::KvAttention => "kv_attention",
            Self::DeltaNet => "delta_net",
            Self::GdnDecayGate => "gdn_decay_gate",
            Self::PleGateValue => "ple_gate_value",
            Self::GatedStreamSum => "gated_stream_sum",
            Self::GatedStreamAdd => "gated_stream_add",
            Self::QsaIndexBlocks => "qsa_index_blocks",
            Self::TimestepEmbedding => "timestep_embedding",
            Self::Tap => "tap",
            Self::Conv1d => "conv1d",
            Self::ConvTranspose1d => "conv_transpose1d",
            Self::Snake1d => "snake1d",
            Self::KaiserSincResample1d => "kaiser_sinc_resample1d",
        }
    }
}

impl fmt::Display for OpTag {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

fn one() -> usize {
    1
}

/// The frames an [`OpKind::CausalConv3d`] sees ahead of its input's first one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FramesBefore {
    /// One less than the kernel's length in time, all zero.
    Zeros,
    /// As many times the input's first frame.
    First,
    /// `inputs[1]`: the last frames that the op kept of the piece before, so that both pieces come out as one would.
    Given,
    /// None: the input begins with them.
    Included,
}

/// What surrounds the input of an [`OpKind::CausalConv3d`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CausalPadding {
    pub before: FramesBefore,
    /// Pixels to the left, right, top and bottom.
    pub edges: [usize; 4],
    /// The edges mirror the picture; else they're zero.
    pub mirror: bool,
}

/// What an [`OpKind::CausalConv3d`] convolves, `[N, T, H, W, C]` with norm and padding, and what it makes of that.
/// `given` is the shape of the frames before it if they're [`FramesBefore::Given`]. `None` if the kernel doesn't fit.
pub fn causal_conv3d_shapes(
    x: &[usize],
    given: Option<&[usize]>,
    out_channels: usize,
    kernel: [usize; 3],
    stride: [usize; 3],
    padding: CausalPadding,
) -> Option<([usize; 5], Vec<usize>)> {
    let &[n, t, h, w, c] = x else { return None };
    let [left, right, top, bottom] = padding.edges;
    // A mirrored edge needs a pixel beyond the outermost one.
    if padding.mirror && (left.max(right) >= w || top.max(bottom) >= h) {
        return None;
    }
    let (h, w) = (h + top + bottom, w + left + right);
    let front = match (padding.before, given) {
        (FramesBefore::Given, Some(&[gn, front, gh, gw, gc])) if [gn, gh, gw, gc] == [n, h, w, c] => front,
        (FramesBefore::Zeros | FramesBefore::First, None) => kernel[0].checked_sub(1)?,
        (FramesBefore::Included, None) => 0,
        _ => return None,
    };
    let dim = |padded: usize, k: usize, s: usize| Some(padded.checked_sub(k)?.checked_div(s)? + 1);
    let out = [dim(front + t, kernel[0], stride[0])?, dim(h, kernel[1], stride[1])?, dim(w, kernel[2], stride[2])?];
    Some(([n, front + t, h, w, c], vec![n, out[0], out[1], out[2], out_channels]))
}

/// GroupNorm over each frame, then SiLU, ahead of an [`OpKind::CausalConv3d`].
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FrameNorm {
    pub groups: usize,
    pub eps: CanonicalF32,
    pub weight: WeightRef,
    pub bias: WeightRef,
}

/// Strongly-typed operation descriptor (zero string parsing, explicit composites per D17).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum OpKind {
    RmsNorm {
        eps: CanonicalF32,
        weight: Option<WeightRef>,
        #[serde(default)]
        zero_centered: bool,
        /// How many rows in turn have a part of the weight of their own; 1 where all rows share it.
        #[serde(default = "one")]
        streams: usize,
    },
    LayerNorm {
        eps: CanonicalF32,
        affine: bool,
        weight: Option<WeightRef>,
        bias: Option<WeightRef>,
    },
    GroupNorm {
        groups: usize,
        eps: CanonicalF32,
        weight: Option<WeightRef>,
        bias: Option<WeightRef>,
    },
    Linear {
        in_features: usize,
        out_features: usize,
        weight: WeightRef,
        bias: Option<WeightRef>,
    },
    Attention(AttentionParams),
    /// Attention with explicit segment masks (`Causal`/`Block`/`Dense`/`Isolated`), dynamic
    /// runtime `key_len`, additive score `bias` (`Key`/`Segment`), or block-causal masking
    /// (`A13` / `review-5400-delta` A3).
    MaskedAttention {
        params: AttentionParams,
        extra: AttnExtraMeta,
    },
    RoPE {
        head_dim: usize,
        interleaved: bool,
        theta: CanonicalF32,
    },
    /// Explicit fused composite: Q/K RMSNorm + RoPE (no fusion pass — D17).
    QkNormRope {
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        eps: CanonicalF32,
        interleaved: bool,
        q_weight: WeightRef,
        k_weight: WeightRef,
    },
    /// Explicit fused F32-safe AdaLN modulation: `(1.0f + scale) * norm(x, eps) + shift` (`cr-428`).
    /// Inputs are `[x, shift, scale]` (3 inputs) or `[x, scale]` (2 inputs, scale-only `A16`).
    Modulate {
        eps: CanonicalF32,
        norm_kind: NormKind,
        weight: Option<WeightRef>,
        bias: Option<WeightRef>,
        #[serde(default)]
        zero_centered: bool,
    },
    /// Explicit fused composite: AdaLN modulation + Linear projection (no fusion pass — D17, `cr-428`).
    /// Dispatches strictly by projection `weight.encoding` (`BF16`/`FP16` -> fused AdaLN + cuBLASLt;
    /// `Int8` with `NormKind::RmsNorm` -> `#5260` `rms_norm_adaln_quantize_int8` + INT8 MMA GEMM).
    ModulateLinear {
        in_features: usize,
        out_features: usize,
        eps: CanonicalF32,
        norm_kind: NormKind,
        norm_weight: Option<WeightRef>,
        #[serde(default)]
        zero_centered: bool,
        weight: WeightRef,
        bias: Option<WeightRef>,
    },
    /// Explicit fused F32-safe gated residual: `x + mode(gate) * y` (`cr-428`).
    GateResidual {
        mode: GateMode,
    },
    /// Explicit fused composite: `silu(gate) * up` (SwiGLU / gated MLP activation).
    SiluMul,
    /// Fused packed SwiGLU on `[..., 2 * D] -> [..., D]` without materializing split copies:
    /// `gate_first = true` computes `silu(x[..D]) * x[D..]`; `false` computes `silu(x[D..]) * x[..D]`. `clamped` is [`FfnAct::SwiGlu7`].
    SwiGluPacked {
        gate_first: bool,
        #[serde(default)]
        clamped: bool,
    },
    /// Fused packed SwiGLU + linear (`[..., 2 * K] -> [..., N]`) directly feeding
    /// `CozyInt8Prologue::ACT_SWIGLU` -> `rotate_quantize_prologue` + `gemm_int8_mma` /
    /// `gemm_fp8_tma` with ZERO materialized `[..., K]` BF16 activation buffer!
    SwiGluLinear {
        in_features: usize,
        out_features: usize,
        gate_first: bool,
        weight: WeightRef,
        bias: Option<WeightRef>,
    },
    Conv2d {
        in_channels: usize,
        out_channels: usize,
        kernel: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
        groups: usize,
        weight: WeightRef,
        bias: Option<WeightRef>,
    },
    Conv3d {
        in_channels: usize,
        out_channels: usize,
        kernel: [usize; 3],
        stride: [usize; 3],
        padding: [usize; 3],
        groups: usize,
        weight: WeightRef,
        bias: Option<WeightRef>,
    },
    /// 3D convolution with channels last, `[N, T, H, W, C] -> [N, T', H', W', K]`, together with what surrounds it in a
    /// residual block: GroupNorm over each frame, SiLU and the padding before it, and the sum with the last input, if there
    /// is one more than the padding takes, after it. Its temporal kernel sees only the past.
    CausalConv3d {
        in_channels: usize,
        out_channels: usize,
        kernel: [usize; 3],
        stride: [usize; 3],
        padding: CausalPadding,
        /// The second output, if this isn't 0: as many of the last frames that were convolved, padded as they were, for
        /// the next piece's [`FramesBefore::Given`].
        keep: usize,
        norm: Option<FrameNorm>,
        weight: WeightRef,
        bias: Option<WeightRef>,
    },
    Elementwise(ElementwiseOp),
    Cast {
        target: DType,
    },
    Reshape {
        target_shape: Vec<usize>,
    },
    Slice {
        axis: usize,
        start: usize,
        len: usize,
    },
    /// Contiguous slice along `axis` starting at a runtime-bound `i64` scalar `inputs[1]` (`A5`).
    SliceAt {
        axis: usize,
        len: usize,
    },
    /// Copies a value of the step to page-locked RAM. Its output is that copy: it lies there and nowhere else, neither on the
    /// card nor in a file, and only [`Self::FromRam`] reads it.
    ToRam,
    /// The rows `start..start + len` along `axis` of what [`Self::ToRam`] left in RAM. In front of the axis all lengths are 1, so
    /// they're one piece.
    FromRam {
        axis: usize,
        start: usize,
        len: usize,
    },
    /// Update a sub-region of `inputs[0]` (`base`) with `inputs[1]` (`update`) at `(axis, start)`
    /// offsets where `None` entries in `const_starts` consume bound `i64` scalar inputs (`A5`).
    WriteSlice {
        axes: Vec<usize>,
        const_starts: Vec<Option<usize>>,
    },
    Concat {
        axis: usize,
        #[serde(default)]
        update_in0_tail: bool,
        #[serde(default)]
        has_snap_out: bool,
    },
    /// General N-dimensional zero-padding (`pads` has one `(before, after)` pair per axis).
    Pad {
        pads: Vec<(usize, usize)>,
    },
    /// 2x nearest-neighbor spatial upsampling on NCHW `[B, C, H, W] -> [B, C, 2*H, 2*W]`.
    UpsampleNearest2x,
    WeightH2D {
        weight: WeightRef,
        slot: SlotId,
        block: Option<BlockId>,
    },
    BlockEnter(BlockId),
    BlockExit(BlockId),
    /// Materialize a named checkpoint weight tensor into an activation value (e.g. `rpe_biases`,
    /// `relative_position_bias_table`) while tracking it through the residency planner.
    WeightConst {
        weight: WeightRef,
    },
    /// General N-dimensional axis permutation (`dims` is a permutation of `0..rank`).
    Permute {
        dims: Vec<usize>,
    },
    /// 2D PixelShuffle (`[B, C * r * r, H, W] -> [B, C, H * r, W * r]`).
    PixelShuffle {
        factor: usize,
    },
    /// Zero-pad NCHW `[B, C, H, W]` on bottom and right (`[B, C, H + pad_bottom, W + pad_right]`).
    Pad2d {
        pad_bottom: usize,
        pad_right: usize,
    },
    /// Eval-mode 2D BatchNorm on NCHW `[B, C, H, W]` with FP32 `[C]` affine & running stats.
    BatchNorm2d {
        eps: CanonicalF32,
        abs_var: bool,
        weight: WeightRef,
        bias: WeightRef,
        running_mean: WeightRef,
        running_var: WeightRef,
    },
    /// Global average pooling `AdaptiveAvgPool2d((1, 1))` on NCHW `[B, C, H, W] -> [B, C, 1, 1]`.
    AdaptiveAvgPool2d,
    /// PyTorch-exact 2D bilinear spatial interpolation on NCHW `[B, C, H, W] -> [B, C, out_h, out_w]`.
    Interpolate2dBilinear {
        out_h: usize,
        out_w: usize,
        align_corners: bool,
    },
    /// PyTorch-exact Keys (`a = -0.75`) 2D bicubic spatial interpolation on NCHW
    /// `[B, C, H, W] -> [B, C, out_h, out_w]`.
    Interpolate2dBicubic {
        out_h: usize,
        out_w: usize,
        align_corners: bool,
    },
    /// Fused zero-pad, cyclic shift, and 2D window partition `[B, H*W, C] -> [B*nW, h_sp*w_sp, C]`.
    WindowPartitionShift {
        h: usize,
        w: usize,
        hp: usize,
        wp: usize,
        h_sp: usize,
        w_sp: usize,
        shift_h: usize,
        shift_w: usize,
    },
    /// Fused 2D windowed multi-head attention on packed QKV `[B*nW, h_sp*w_sp, 3*C]` with optional
    /// F32 relative position bias table (`inputs[1]`) and cyclic shift boundary masking (`-100.0`).
    WindowAttention {
        num_heads: usize,
        h_sp: usize,
        w_sp: usize,
        hp: usize,
        wp: usize,
        shift_h: usize,
        shift_w: usize,
        scale: CanonicalF32,
    },
    /// Fused 3D windowed / local grouped-query attention over stacked key planes (`comfy-kitchen`
    /// `window_attention_3d`):
    /// - `inputs[0]` (`q`): `[B, tq * height * width, num_heads, head_dim]`
    /// - `inputs[1]` (`k`): `[B, tk * height * width, kv_heads, head_dim]`
    /// - `inputs[2]` (`v`): `[B, tk * height * width, kv_heads, head_dim]`
    /// - `windows`: 1 shared `[kh, kw]` or `tk` per-plane `[kh, kw]` pairs (`1..=8`)
    /// - `clamp`: `true` = shifted-inward (`WanVSR`), `false` = half-open truncated (`FlashVSR`)
    WindowAttention3d {
        tq: usize,
        tk: usize,
        height: usize,
        width: usize,
        windows: Vec<[usize; 2]>,
        temporal_window: usize,
        clamp: bool,
        scale: CanonicalF32,
    },
    /// Fused 2D window unpartition, reverse cyclic shift, and crop `[B*nW, h_sp*w_sp, C] -> [B, H*W, C]`.
    WindowUnpartitionUnshift {
        batch: usize,
        h: usize,
        w: usize,
        hp: usize,
        wp: usize,
        h_sp: usize,
        w_sp: usize,
        shift_h: usize,
        shift_w: usize,
    },
    /// Modulated deformable 2D convolution (`DCNv2`: `inputs = [x, offset, mask?]`).
    DeformConv2d {
        in_channels: usize,
        out_channels: usize,
        kernel: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
        dilation: [usize; 2],
        groups: usize,
        has_mask: bool,
        weight: WeightRef,
        bias: Option<WeightRef>,
    },
    /// Broadcast-multiply NCHW `[B, C, H, W]` by spatial gate `[B, 1, H, W]`.
    MulSpatialGate,
    /// Strict-FP32 row-wise L2 normalization along the last dimension (`x / max(||x||_2, eps)`).
    L2NormalizeRows {
        eps: CanonicalF32,
    },
    /// Batched strict-FP32 matrix multiply `a[..., M, K] @ b[..., N, K]^T -> [..., M, N]`.
    BmmNT,
    /// Strict-FP32 per-head temperature scaling + row-wise softmax over `[B, H, R, C]`.
    ScaleSoftmaxRows {
        scales: Option<WeightRef>,
    },
    /// Fused OpenAI CLIP QuickGELU (`x * sigmoid(1.702 * x)` without intermediate BF16 sigmoid store).
    QuickGelu,
    /// Explicit broadcast expansion (`A16`, replaces implicit cyclic broadcasts).
    Expand {
        target_shape: Vec<usize>,
    },
    /// Multiply tensor `x` by a bound scalar tensor `s` (`A1`, avoids recompiling per step).
    ScaleBy,
    /// Declare sequence-parallel partitioning along `axis` with exact logical `global_len` (`A14`).
    ShardSequence {
        axis: usize,
        global_len: usize,
    },
    /// Gather sequence-parallel shards back to replicated tensor along `axis` (`A14`).
    GatherSequence {
        axis: usize,
        global_len: usize,
    },
    /// Routed Mixture-of-Experts with optional shared experts (`A15`).
    Moe {
        experts: usize,
        top_k: usize,
        shared: usize,
        in_features: usize,
        hidden: usize,
        act: FfnAct,
        router: Router,
        router_weight: WeightRef,
        router_bias: Option<WeightRef>,
        /// `[experts]`, added to the scores for the choice only.
        #[serde(default)]
        pick_bias: Option<WeightRef>,
        expert_weights: Vec<MoeExpertWeights>,
        /// Optional packed 3D `[experts, out, in]` routed expert weights (GGUF MoE layout).
        #[serde(default)]
        packed_experts: Option<MoeExpertWeights>,
        /// Set when only some of the packed experts are on the card ([`OpGraph::with_expert_slots`]).
        #[serde(default)]
        expert_slots: Option<ExpertSlots>,
        shared_weights: Vec<MoeExpertWeights>,
    },
    /// Logical token embedding row gather from a named checkpoint table (`cr-445`).
    Embedding {
        vocab_size: usize,
        embed_dim: usize,
        weight: WeightRef,
    },
    /// Indexed row gather along `axis` (`inputs = [x, indices]`, `cr-445`).
    GatherRows {
        axis: usize,
    },
    /// Device-side greedy argmax over flattened 1-row float logits -> `[1]` `I32` token ID (`cr-445`).
    Argmax,
    /// Position-indexed RoPE / NeoX / M-RoPE / 2D Vision RoPE (`inputs = [x, pos]`, `cr-445`).
    RopePos {
        head_dim: usize,
        rot_dim: usize,
        interleaved: bool,
        theta: CanonicalF32,
        sections: [i32; 4],
        #[serde(default)]
        vision: bool,
    },
    /// Cached / variable-length causal or sliding-window attention (`cr-445`).
    KvAttention {
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        mask: AttentionMask,
        scale: Option<CanonicalF32>,
        sliding_window: Option<u32>,
        has_prefix: bool,
        has_new_kv: bool,
        #[serde(default)]
        has_kv_len: bool,
        #[serde(default)]
        scatter_into_prefix: bool,
        #[serde(default)]
        has_scatter_pos: bool,
        /// Block granularity (`kpool`) for compact `[seq_q, top_k_blocks + 2]` `I32` block-index
        /// selection appended as the final input (`0` = dense attention, `> 0` = QSA sparse).
        #[serde(default)]
        select_block_size: usize,
        /// When `select_block_size > 0` and `mask == Causal`, key counts `<= mask_dense_up_to`
        /// are guaranteed dense-causal so prefill may use fast cuDNN causal SDPA directly.
        #[serde(default)]
        mask_dense_up_to: usize,
    },
    /// Gated DeltaNet linear-time recurrence (`inputs = [q, k, v, gate, beta, (state_in?), valid_rows, (state_snap?)]`,
    /// `outputs = [y, state_out]`, `cr-445` M3 Qwen3.5).
    DeltaNet {
        num_k_heads: usize,
        num_v_heads: usize,
        head_dim: usize,
        has_state_in: bool,
        #[serde(default)]
        in_place_state: bool,
        #[serde(default)]
        has_state_snap: bool,
    },
    /// Fused HF Qwen3.5 GDN log-decay gate `g = -exp(clamp(a_log, -20, 20)) * softplus(alpha + dt_bias)`
    /// (`inputs = [alpha]`, `weights = (a_log, dt_bias)`, `cr-445` M3).
    GdnDecayGate {
        num_v_heads: usize,
        a_log: WeightRef,
        dt_bias: WeightRef,
    },
    /// Qwen4Exp PLE signed-sqrt dot gate applied to broadcast value:
    /// `s = dot(key[t,h], query[t,h]) / sqrt(d)`, `gate = sigmoid(sign(s) * sqrt(max(|s|, 1e-6)))`,
    /// `out[t,h,c] = value[t,c] * gate` (`inputs = [key, query, value]`, `outputs = [out]`).
    PleGateValue,
    /// `out[t] = scale * sum_s(x[t, s] * sigmoid(gate[t, s]))` over `inputs = [x, gate]`, both
    /// `[T, S, D]`, or `gate: [T, S]` in F32; summed in F32 and rounded once.
    GatedStreamSum {
        scale: CanonicalF32,
    },
    /// `out[t, s] = x[t, s] + scale * sigmoid(gate[t, s]) * y[t]` over `inputs = [x: [T, S, D],
    /// y: [T, D], gate: [T, S]]`; added in F32 and rounded once.
    /// With `mix_iterations`, `x[t, s]` is `sum_j(M[t, s, j] * x[t, j])`, where `M` comes from a fourth input `[T, S, S]`, its logits,
    /// by so many Sinkhorn iterations; gate and logits are F32 then.
    GatedStreamAdd {
        scale: CanonicalF32,
        #[serde(default)]
        mix_iterations: Option<u32>,
    },
    /// Qwen4Exp QSA sparse lightning-indexer cache update + compact `[seq_q, top_k_blocks + 2]`
    /// `I32` block-index builder (sorted ascending pool IDs + `[n_valid, query_pos]`).
    QsaIndexBlocks {
        n_idx_heads: usize,
        idx_dim: usize,
        kpool: usize,
        top_k_blocks: usize,
        rope_dim: usize,
        rope_interleaved: bool,
        rope_theta: CanonicalF32,
        mrope_sections: [i32; 4],
        eps: CanonicalF32,
        zero_centered_k_norm: bool,
        k_norm_weight: WeightRef,
        has_cache: bool,
        #[serde(default)]
        in_place_cache: bool,
        #[serde(default)]
        has_scatter_pos: bool,
    },
    /// Sinusoidal timestep embedding (`API-REVISION.md` §3, spec §1 `TimeEmbed::FLUX`).
    TimestepEmbedding {
        dim: usize,
        scale: CanonicalF32,
        cos_first: bool,
        shift: CanonicalF32,
        max_period: CanonicalF32,
        round_input: bool,
    },
    /// Opt-in named activation probe for `cozy-eval` parity (`Ops::tap`).
    Tap {
        name: String,
    },
    /// Strict-FP32 1D convolution (`[B, C_in, L] -> [B, C_out, L_out]`, `pad_mode`: 0=zero, 1=replicate, 2=reflect).
    Conv1d {
        in_channels: usize,
        out_channels: usize,
        kernel: usize,
        stride: usize,
        pad_left: usize,
        pad_right: usize,
        dilation: usize,
        groups: usize,
        pad_mode: u8,
        weight: WeightRef,
        bias: Option<WeightRef>,
    },
    /// Strict-FP32 1D transposed convolution (`[B, C_in, L] -> [B, C_out, L_out]`).
    ConvTranspose1d {
        in_channels: usize,
        out_channels: usize,
        kernel: usize,
        stride: usize,
        padding: usize,
        output_padding: usize,
        dilation: usize,
        groups: usize,
        weight: WeightRef,
        bias: Option<WeightRef>,
    },
    /// Strict-FP32 channel-wise Snake1d (`beta: None`) or BigVGAN SnakeBeta (`beta: Some`) on `[B, C, L]`.
    Snake1d {
        alpha_logscale: bool,
        alpha: WeightRef,
        beta: Option<WeightRef>,
    },
    /// Strict-FP32 anti-aliased Kaiser-sinc 1D upsample/downsample on `[B, C, L]` with `[1, 1, K]` filter.
    KaiserSincResample1d {
        ratio: usize,
        upsample: bool,
        filter: WeightRef,
    },
}

impl OpKind {
    /// Return the compact [`OpTag`] discriminant for table lookup.
    pub const fn tag(&self) -> OpTag {
        match self {
            Self::RmsNorm { .. } => OpTag::RmsNorm,
            Self::LayerNorm { .. } => OpTag::LayerNorm,
            Self::GroupNorm { .. } => OpTag::GroupNorm,
            Self::Linear { .. } | Self::SwiGluLinear { .. } => OpTag::Linear,
            Self::Attention(_) => OpTag::Attention,
            Self::MaskedAttention { .. } => OpTag::MaskedAttention,
            Self::RoPE { .. } => OpTag::RoPE,
            Self::QkNormRope { .. } => OpTag::QkNormRope,
            Self::Modulate { .. } => OpTag::Modulate,
            Self::ModulateLinear { .. } => OpTag::ModulateLinear,
            Self::GateResidual { .. } => OpTag::GateResidual,
            Self::SiluMul | Self::SwiGluPacked { .. } => OpTag::SiluMul,
            Self::Conv2d { .. } => OpTag::Conv2d,
            Self::Conv3d { .. } => OpTag::Conv3d,
            Self::CausalConv3d { .. } => OpTag::CausalConv3d,
            Self::Elementwise(_) => OpTag::Elementwise,
            Self::Cast { .. } => OpTag::Cast,
            Self::Reshape { .. } => OpTag::Reshape,
            Self::Slice { .. } => OpTag::Slice,
            Self::SliceAt { .. } => OpTag::SliceAt,
            Self::WriteSlice { .. } => OpTag::WriteSlice,
            Self::ToRam => OpTag::ToRam,
            Self::FromRam { .. } => OpTag::FromRam,
            Self::Concat { .. } => OpTag::Concat,
            Self::Pad { .. } => OpTag::Pad,
            Self::UpsampleNearest2x => OpTag::UpsampleNearest2x,
            Self::WeightH2D { .. } => OpTag::WeightH2D,
            Self::BlockEnter(_) => OpTag::BlockEnter,
            Self::BlockExit(_) => OpTag::BlockExit,
            Self::WeightConst { .. } => OpTag::WeightConst,
            Self::Permute { .. } => OpTag::Permute,
            Self::PixelShuffle { .. } => OpTag::PixelShuffle,
            Self::Pad2d { .. } => OpTag::Pad2d,
            Self::BatchNorm2d { .. } => OpTag::BatchNorm2d,
            Self::AdaptiveAvgPool2d => OpTag::AdaptiveAvgPool2d,
            Self::Interpolate2dBilinear { .. } => OpTag::Interpolate2dBilinear,
            Self::Interpolate2dBicubic { .. } => OpTag::Interpolate2dBicubic,
            Self::WindowPartitionShift { .. } => OpTag::WindowPartitionShift,
            Self::WindowAttention { .. } => OpTag::WindowAttention,
            Self::WindowAttention3d { .. } => OpTag::WindowAttention3d,
            Self::WindowUnpartitionUnshift { .. } => OpTag::WindowUnpartitionUnshift,
            Self::DeformConv2d { .. } => OpTag::DeformConv2d,
            Self::MulSpatialGate => OpTag::MulSpatialGate,
            Self::L2NormalizeRows { .. } => OpTag::L2NormalizeRows,
            Self::BmmNT => OpTag::BmmNT,
            Self::ScaleSoftmaxRows { .. } => OpTag::ScaleSoftmaxRows,
            Self::QuickGelu => OpTag::QuickGelu,
            Self::Expand { .. } => OpTag::Expand,
            Self::ScaleBy => OpTag::ScaleBy,
            Self::ShardSequence { .. } => OpTag::ShardSequence,
            Self::GatherSequence { .. } => OpTag::GatherSequence,
            Self::Moe { .. } => OpTag::Moe,
            Self::Embedding { .. } => OpTag::Embedding,
            Self::GatherRows { .. } => OpTag::GatherRows,
            Self::Argmax => OpTag::Argmax,
            Self::RopePos { .. } => OpTag::RopePos,
            Self::KvAttention { .. } => OpTag::KvAttention,
            Self::DeltaNet { .. } => OpTag::DeltaNet,
            Self::GdnDecayGate { .. } => OpTag::GdnDecayGate,
            Self::PleGateValue => OpTag::PleGateValue,
            Self::GatedStreamSum { .. } => OpTag::GatedStreamSum,
            Self::GatedStreamAdd { .. } => OpTag::GatedStreamAdd,
            Self::QsaIndexBlocks { .. } => OpTag::QsaIndexBlocks,
            Self::TimestepEmbedding { .. } => OpTag::TimestepEmbedding,
            Self::Tap { .. } => OpTag::Tap,
            Self::Conv1d { .. } => OpTag::Conv1d,
            Self::ConvTranspose1d { .. } => OpTag::ConvTranspose1d,
            Self::Snake1d { .. } => OpTag::Snake1d,
            Self::KaiserSincResample1d { .. } => OpTag::KaiserSincResample1d,
        }
    }

    /// Primary weight tensor driving kernel encoding dispatch (if any).
    pub fn primary_weight(&self) -> Option<&WeightRef> {
        match self {
            Self::RmsNorm { weight, .. }
            | Self::LayerNorm { weight, .. }
            | Self::GroupNorm { weight, .. }
            | Self::Modulate { weight, .. } => weight.as_ref(),
            Self::Linear { weight, .. }
            | Self::SwiGluLinear { weight, .. }
            | Self::ModulateLinear { weight, .. }
            | Self::Conv2d { weight, .. }
            | Self::Conv3d { weight, .. }
            | Self::CausalConv3d { weight, .. }
            | Self::Conv1d { weight, .. }
            | Self::ConvTranspose1d { weight, .. }
            | Self::WeightH2D { weight, .. }
            | Self::WeightConst { weight }
            | Self::Embedding { weight, .. }
            | Self::BatchNorm2d { weight, .. }
            | Self::DeformConv2d { weight, .. } => Some(weight),
            Self::Snake1d { alpha, .. } => Some(alpha),
            Self::KaiserSincResample1d { filter, .. } => Some(filter),
            Self::ScaleSoftmaxRows { scales } => scales.as_ref(),
            Self::GdnDecayGate { a_log, .. } => Some(a_log),
            Self::QsaIndexBlocks { k_norm_weight, .. } => Some(k_norm_weight),
            Self::QkNormRope { q_weight, .. } => Some(q_weight),
            Self::Moe {
                expert_weights,
                packed_experts,
                router_weight,
                ..
            } => packed_experts
                .as_ref()
                .map(|e| &e.up_proj)
                .or_else(|| expert_weights.first().map(|e| &e.up_proj))
                .or(Some(router_weight)),
            Self::Attention(_)
            | Self::MaskedAttention { .. }
            | Self::RoPE { .. }
            | Self::GateResidual { .. }
            | Self::SiluMul
            | Self::SwiGluPacked { .. }
            | Self::Elementwise(_)
            | Self::Cast { .. }
            | Self::Reshape { .. }
            | Self::Slice { .. }
            | Self::SliceAt { .. }
            | Self::WriteSlice { .. }
            | Self::ToRam
            | Self::FromRam { .. }
            | Self::Concat { .. }
            | Self::Pad { .. }
            | Self::UpsampleNearest2x
            | Self::BlockEnter(_)
            | Self::BlockExit(_)
            | Self::Permute { .. }
            | Self::PixelShuffle { .. }
            | Self::Pad2d { .. }
            | Self::AdaptiveAvgPool2d
            | Self::Interpolate2dBilinear { .. }
            | Self::Interpolate2dBicubic { .. }
            | Self::WindowPartitionShift { .. }
            | Self::WindowAttention { .. }
            | Self::WindowAttention3d { .. }
            | Self::WindowUnpartitionUnshift { .. }
            | Self::MulSpatialGate
            | Self::L2NormalizeRows { .. }
            | Self::BmmNT
            | Self::QuickGelu
            | Self::Expand { .. }
            | Self::ScaleBy
            | Self::ShardSequence { .. }
            | Self::GatherSequence { .. }
            | Self::GatherRows { .. }
            | Self::Argmax
            | Self::RopePos { .. }
            | Self::KvAttention { .. }
            | Self::DeltaNet { .. }
            | Self::PleGateValue
            | Self::GatedStreamSum { .. }
            | Self::GatedStreamAdd { .. }
            | Self::TimestepEmbedding { .. }
            | Self::Tap { .. } => None,
        }
    }

    /// The matrix that a [`WeightEncoding::W4a8`] step unpacks before it multiplies, and its bytes as `Int8`. They are the
    /// end of the step's workspace.
    pub fn unpacks(&self) -> Option<(&WeightRef, [usize; 2], u64)> {
        let (Self::Linear { weight, in_features, out_features, .. }
        | Self::SwiGluLinear { weight, in_features, out_features, .. }
        | Self::ModulateLinear { weight, in_features, out_features, .. }) = self
        else {
            return None;
        };
        let shape = [weight.rows_in_all(*out_features), *in_features];
        (weight.encoding == WeightEncoding::W4a8).then_some(())?;
        Some((weight, shape, WeightEncoding::Int8.device_bytes(&shape)?))
    }

    /// All weight tensors referenced by this op.
    pub fn weight_refs(&self) -> Vec<&WeightRef> {
        let mut out = Vec::new();
        match self {
            Self::RmsNorm { weight, .. } => {
                if let Some(w) = weight {
                    out.push(w);
                }
            }
            Self::LayerNorm { weight, bias, .. }
            | Self::GroupNorm { weight, bias, .. }
            | Self::Modulate { weight, bias, .. } => {
                if let Some(w) = weight {
                    out.push(w);
                }
                if let Some(b) = bias {
                    out.push(b);
                }
            }
            Self::ModulateLinear {
                norm_weight,
                weight,
                bias,
                ..
            } => {
                if let Some(nw) = norm_weight {
                    out.push(nw);
                }
                out.push(weight);
                if let Some(b) = bias {
                    out.push(b);
                }
            }
            Self::Linear { weight, bias, .. }
            | Self::SwiGluLinear { weight, bias, .. }
            | Self::Conv2d { weight, bias, .. }
            | Self::Conv3d { weight, bias, .. }
            | Self::Conv1d { weight, bias, .. }
            | Self::ConvTranspose1d { weight, bias, .. }
            | Self::DeformConv2d { weight, bias, .. } => {
                out.push(weight);
                if let Some(b) = bias {
                    out.push(b);
                }
            }
            Self::CausalConv3d { norm, weight, bias, .. } => {
                if let Some(FrameNorm { weight, bias, .. }) = norm {
                    out.extend([weight, bias]);
                }
                out.push(weight);
                out.extend(bias);
            }
            Self::Snake1d { alpha, beta, .. } => {
                out.push(alpha);
                if let Some(b) = beta {
                    out.push(b);
                }
            }
            Self::KaiserSincResample1d { filter, .. } => {
                out.push(filter);
            }
            Self::BatchNorm2d {
                weight,
                bias,
                running_mean,
                running_var,
                ..
            } => {
                out.push(weight);
                out.push(bias);
                out.push(running_mean);
                out.push(running_var);
            }
            Self::ScaleSoftmaxRows { scales } => {
                if let Some(s) = scales {
                    out.push(s);
                }
            }
            Self::QkNormRope {
                q_weight, k_weight, ..
            } => {
                out.push(q_weight);
                out.push(k_weight);
            }
            Self::GdnDecayGate { a_log, dt_bias, .. } => {
                out.push(a_log);
                out.push(dt_bias);
            }
            Self::QsaIndexBlocks { k_norm_weight, .. } => {
                out.push(k_norm_weight);
            }
            Self::WeightH2D { weight, .. }
            | Self::WeightConst { weight }
            | Self::Embedding { weight, .. } => out.push(weight),
            Self::Moe {
                router_weight,
                router_bias,
                pick_bias,
                expert_weights,
                packed_experts,
                expert_slots,
                shared_weights,
                ..
            } => {
                out.push(router_weight);
                out.extend(router_bias);
                out.extend(pick_bias);
                if let Some(slots) = expert_slots {
                    out.push(&slots.room);
                }
                for ew in packed_experts
                    .iter()
                    .filter(|_| expert_slots.is_none())
                    .chain(expert_weights.iter())
                    .chain(shared_weights.iter())
                {
                    if let Some(g) = &ew.gate_proj {
                        out.push(g);
                    }
                    out.push(&ew.up_proj);
                    out.push(&ew.down_proj);
                }
            }
            Self::Attention(_)
            | Self::MaskedAttention { .. }
            | Self::RoPE { .. }
            | Self::GateResidual { .. }
            | Self::SiluMul
            | Self::SwiGluPacked { .. }
            | Self::Elementwise(_)
            | Self::Cast { .. }
            | Self::Reshape { .. }
            | Self::Slice { .. }
            | Self::SliceAt { .. }
            | Self::WriteSlice { .. }
            | Self::ToRam
            | Self::FromRam { .. }
            | Self::Concat { .. }
            | Self::Pad { .. }
            | Self::UpsampleNearest2x
            | Self::BlockEnter(_)
            | Self::BlockExit(_)
            | Self::Permute { .. }
            | Self::PixelShuffle { .. }
            | Self::Pad2d { .. }
            | Self::AdaptiveAvgPool2d
            | Self::Interpolate2dBilinear { .. }
            | Self::Interpolate2dBicubic { .. }
            | Self::WindowPartitionShift { .. }
            | Self::WindowAttention { .. }
            | Self::WindowAttention3d { .. }
            | Self::WindowUnpartitionUnshift { .. }
            | Self::MulSpatialGate
            | Self::L2NormalizeRows { .. }
            | Self::BmmNT
            | Self::QuickGelu
            | Self::Expand { .. }
            | Self::ScaleBy
            | Self::ShardSequence { .. }
            | Self::GatherSequence { .. }
            | Self::GatherRows { .. }
            | Self::Argmax
            | Self::RopePos { .. }
            | Self::KvAttention { .. }
            | Self::DeltaNet { .. }
            | Self::PleGateValue
            | Self::GatedStreamSum { .. }
            | Self::GatedStreamAdd { .. }
            | Self::TimestepEmbedding { .. }
            | Self::Tap { .. } => {}
        }
        out
    }

    /// The operands in whose place a card may write the result: its kernels read each number before they write there, or skip what
    /// is there already. The planner takes one of them in a tight plan, if nothing reads it any more.
    pub const fn may_write_over(&self) -> &'static [usize] {
        match self {
            Self::GroupNorm { .. }
            | Self::GateResidual { .. }
            | Self::WriteSlice { .. }
            | Self::GatedStreamAdd { mix_iterations: Some(_), .. }
            | Self::Elementwise(ElementwiseOp::Silu | ElementwiseOp::Add | ElementwiseOp::Mul) => &[0],
            _ => &[],
        }
    }

    /// Encoding of the primary weight tensor (if any).
    pub fn weight_encoding(&self) -> Option<WeightEncoding> {
        self.primary_weight().map(|w| w.encoding)
    }

    /// Whether this op supports token/spatial activation striping without altering semantics.
    pub const fn is_stripeable(&self) -> bool {
        match self {
            Self::RmsNorm { streams, .. } => *streams == 1,
            Self::LayerNorm { .. }
            | Self::Linear { .. }
            | Self::RoPE { .. }
            | Self::QkNormRope { .. }
            | Self::Modulate { .. }
            | Self::ModulateLinear { .. }
            | Self::SwiGluLinear { .. }
            | Self::GateResidual { .. }
            | Self::SiluMul
            | Self::SwiGluPacked { .. }
            | Self::Elementwise(_)
            | Self::QuickGelu
            | Self::ScaleBy
            | Self::Cast { .. }
            | Self::WeightH2D { .. }
            | Self::BlockEnter(_)
            | Self::BlockExit(_)
            | Self::L2NormalizeRows { .. }
            | Self::Moe { .. }
            | Self::Tap { .. } => true,
            Self::GroupNorm { .. }
            | Self::Attention(_)
            | Self::MaskedAttention { .. }
            | Self::TimestepEmbedding { .. }
            | Self::Conv2d { .. }
            | Self::Conv3d { .. }
            | Self::CausalConv3d { .. }
            | Self::Reshape { .. }
            | Self::Slice { .. }
            | Self::SliceAt { .. }
            | Self::WriteSlice { .. }
            | Self::ToRam
            | Self::FromRam { .. }
            | Self::Concat { .. }
            | Self::Pad { .. }
            | Self::UpsampleNearest2x
            | Self::Expand { .. }
            | Self::ShardSequence { .. }
            | Self::GatherSequence { .. }
            | Self::WeightConst { .. }
            | Self::Permute { .. }
            | Self::PixelShuffle { .. }
            | Self::Pad2d { .. }
            | Self::BatchNorm2d { .. }
            | Self::AdaptiveAvgPool2d
            | Self::Interpolate2dBilinear { .. }
            | Self::Interpolate2dBicubic { .. }
            | Self::WindowPartitionShift { .. }
            | Self::WindowAttention { .. }
            | Self::WindowAttention3d { .. }
            | Self::WindowUnpartitionUnshift { .. }
            | Self::DeformConv2d { .. }
            | Self::MulSpatialGate
            | Self::BmmNT
            | Self::ScaleSoftmaxRows { .. }
            | Self::Embedding { .. }
            | Self::GatherRows { .. }
            | Self::Argmax
            | Self::RopePos { .. }
            | Self::KvAttention { .. }
            | Self::DeltaNet { .. }
            | Self::GdnDecayGate { .. }
            | Self::PleGateValue
            | Self::GatedStreamSum { .. }
            | Self::GatedStreamAdd { .. }
            | Self::QsaIndexBlocks { .. }
            | Self::Conv1d { .. }
            | Self::ConvTranspose1d { .. }
            | Self::Snake1d { .. }
            | Self::KaiserSincResample1d { .. } => false,
        }
    }
}

/// Kind of versioned mutable state carried across steps or requests.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StateKind {
    KvCache,
    RecurrentState,
    PrefixReuse,
}

/// Static declaration of one versioned state buffer in an [`OpGraph`].
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct StateDecl {
    pub id: StateId,
    pub name: String,
    pub kind: StateKind,
    pub desc: TensorDesc,
    pub initial_version: u64,
}

/// Explicit state version read (`state_in`) or produced (`state_out`) by an [`OpNode`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct StateUse {
    pub state: StateId,
    pub version: u64,
}

/// Summary of one logical block (`BlockEnter(id) .. BlockExit(id)`) in an [`OpGraph`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlockSummary {
    pub id: BlockId,
    pub name: String,
    pub enter_node: NodeId,
    pub exit_node: NodeId,
    /// Deduplicated total byte size of all weights referenced inside this block.
    pub weight_bytes: u64,
    /// Deduplicated weights referenced inside this block.
    pub weights: Vec<WeightRef>,
    /// True when every op inside this block supports activation striping.
    pub is_stripeable: bool,
}

impl BlockSummary {
    /// Total 256-byte-aligned staging slot footprint required to hold all weights in this block
    /// in [`Self::weights`] order, matching `LiveExecBackend::weight_h2d`.
    pub fn staged_weight_bytes(&self) -> Option<u64> {
        staged_weights_bytes(&self.weights)
    }
}

/// One recorded value slot in an [`OpGraph`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ValueInfo {
    pub id: ValId,
    pub name: String,
    pub desc: TensorDesc,
    pub producer: Option<NodeId>,
}

/// One concrete recorded operation node in an [`OpGraph`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpNode {
    pub id: NodeId,
    pub name: String,
    pub op: OpKind,
    pub inputs: Vec<ValId>,
    pub outputs: Vec<ValId>,
    pub precision: PrecisionReq,
    pub state_in: Vec<StateUse>,
    pub state_out: Vec<StateUse>,
    pub block: Option<BlockId>,
    /// Opt-in runtime-owned Ulysses Sequence Parallelism flag (default `false`).
    #[serde(default)]
    pub sequence_parallel: bool,
    /// Optional exact unpadded global sequence lengths for SP attention (`A14`).
    #[serde(default)]
    pub ulysses_meta: Option<UlyssesAttnMeta>,
    /// True when this node consumes a sequence-partitioned value (`A14` bind rules).
    #[serde(default)]
    pub sequence_partitioned: bool,
}

/// Deterministic 256-bit structural fingerprint of a concrete [`OpGraph`] for plan caching.
///
/// Computed by length-prefixed canonical encoding over four domain-separated 64-bit mixing lanes
/// (non-cryptographic structural cache key, zero external dependencies, zero global interners).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct GraphFingerprint(pub [u64; 4]);

impl fmt::Display for GraphFingerprint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{:016x}{:016x}{:016x}{:016x}",
            self.0[0], self.0[1], self.0[2], self.0[3]
        )
    }
}

struct CanonicalHasher([u64; 4]);

impl CanonicalHasher {
    const SEEDS: [u64; 4] = [
        0xcbf2_9ce4_8422_2325,
        0x8422_2325_cbf2_9ce4,
        0x9e37_79b9_7f4a_7c15,
        0xbf58_476d_1ce4_e5b9,
    ];
    const PRIMES: [u64; 4] = [
        0x0000_0100_0000_01b3,
        0x0000_0100_0000_01c9,
        0x0000_0100_0000_01df,
        0x0000_0100_0000_01f3,
    ];

    fn new() -> Self {
        Self(Self::SEEDS)
    }

    fn write_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            let v = u64::from(b);
            for lane in 0..4 {
                self.0[lane] ^= v.wrapping_add((lane as u64).wrapping_mul(0x9e37_79b9));
                self.0[lane] = self.0[lane].wrapping_mul(Self::PRIMES[lane]);
                self.0[lane] = self.0[lane].rotate_left(7 + (lane as u32) * 3);
            }
        }
    }

    fn write_u8(&mut self, v: u8) {
        self.write_bytes(&[v]);
    }

    fn write_u16(&mut self, v: u16) {
        self.write_bytes(&v.to_le_bytes());
    }

    fn write_u32(&mut self, v: u32) {
        self.write_bytes(&v.to_le_bytes());
    }

    fn write_u64(&mut self, v: u64) {
        self.write_bytes(&v.to_le_bytes());
    }

    fn write_usize(&mut self, v: usize) {
        self.write_u64(v as u64);
    }

    fn write_str(&mut self, s: &str) {
        self.write_usize(s.len());
        self.write_bytes(s.as_bytes());
    }

    fn write_tensor_desc(&mut self, desc: &TensorDesc) {
        self.write_usize(desc.shape.len());
        for &dim in &desc.shape {
            self.write_usize(dim);
        }
        self.write_str(desc.dtype.as_str());
        let layout_tag: u8 = match desc.layout {
            Layout::Contiguous => 1,
            Layout::Nchw => 2,
            Layout::Nhwc => 3,
            Layout::Bshd => 4,
            Layout::Bhsd => 5,
            Layout::Strided => 6,
        };
        self.write_u8(layout_tag);
    }

    fn write_weight_ref(&mut self, w: &WeightRef) {
        self.write_str(&w.slot);
        self.write_str(&w.key);
        self.write_u64(w.bytes);
        self.write_str(w.encoding.as_str());
        if let Some(ref subset) = w.adapter_subset {
            self.write_u8(1);
            self.write_usize(subset.len());
            for name in subset {
                self.write_str(name);
            }
        }
        if let Some(rows) = w.rows {
            self.write_u8(2);
            self.write_usize(rows.start);
            self.write_usize(rows.of);
        }
    }

    fn write_opt_weight(&mut self, w: Option<&WeightRef>) {
        match w {
            Some(wr) => {
                self.write_u8(1);
                self.write_weight_ref(wr);
            }
            None => self.write_u8(0),
        }
    }

    fn write_precision_req(&mut self, p: &PrecisionReq) {
        self.write_u8(p.allowed_operand_quant.0);
        self.write_u16(p.allowed_weight_fidelity.0);
        self.write_u8(p.allowed_accumulation.0);
        self.write_u8(u8::from(p.allow_fast_math));
        self.write_u8(p.allowed_sparsity.0);
        self.write_u8(u8::from(p.require_deterministic));
    }

    fn write_op_kind(&mut self, op: &OpKind) {
        self.write_str(op.tag().as_str());
        match op {
            OpKind::RmsNorm {
                eps,
                weight,
                zero_centered,
                streams,
            } => {
                self.write_u32(eps.to_bits());
                self.write_opt_weight(weight.as_ref());
                if *zero_centered {
                    self.write_u8(1);
                }
                if *streams != 1 {
                    self.write_u8(2);
                    self.write_usize(*streams);
                }
            }
            OpKind::LayerNorm {
                eps,
                affine,
                weight,
                bias,
            } => {
                self.write_u32(eps.to_bits());
                self.write_u8(u8::from(*affine));
                self.write_opt_weight(weight.as_ref());
                self.write_opt_weight(bias.as_ref());
            }
            OpKind::GroupNorm {
                groups,
                eps,
                weight,
                bias,
            } => {
                self.write_usize(*groups);
                self.write_u32(eps.to_bits());
                self.write_opt_weight(weight.as_ref());
                self.write_opt_weight(bias.as_ref());
            }
            OpKind::Linear {
                in_features,
                out_features,
                weight,
                bias,
            } => {
                self.write_usize(*in_features);
                self.write_usize(*out_features);
                self.write_weight_ref(weight);
                self.write_opt_weight(bias.as_ref());
            }
            OpKind::Attention(p) => {
                self.write_usize(p.heads);
                self.write_usize(p.kv_heads);
                self.write_usize(p.head_dim);
                match p.mask {
                    AttentionMask::Dense => self.write_u8(1),
                    AttentionMask::Causal => self.write_u8(2),
                    AttentionMask::BlockSparse { block_size } => {
                        self.write_u8(3);
                        self.write_usize(block_size);
                    }
                    AttentionMask::RowBias => self.write_u8(4),
                    AttentionMask::SolBlockSparse {
                        block_size,
                        sink_tokens,
                        sink_q_tokens,
                        tau,
                        extra_tokens,
                        exact_at_end,
                    } => {
                        self.write_u8(5);
                        self.write_usize(block_size);
                        self.write_usize(sink_tokens);
                        match sink_q_tokens {
                            Some(sq) => {
                                self.write_u8(1);
                                self.write_usize(sq);
                            }
                            None => self.write_u8(0),
                        }
                        self.write_u32(tau.to_bits());
                        // Written only where there are any, so that plans without them keep their fingerprint.
                        if extra_tokens > 0 {
                            self.write_u8(6);
                            self.write_usize(extra_tokens);
                        }
                        if exact_at_end {
                            self.write_u8(7);
                        }
                    }
                }
                match p.scale {
                    Some(s) => {
                        self.write_u8(1);
                        self.write_u32(s.to_bits());
                    }
                    None => self.write_u8(0),
                }
            }
            OpKind::MaskedAttention { params: p, extra } => {
                self.write_usize(p.heads);
                self.write_usize(p.kv_heads);
                self.write_usize(p.head_dim);
                match p.mask {
                    AttentionMask::Dense => self.write_u8(1),
                    AttentionMask::Causal => self.write_u8(2),
                    AttentionMask::BlockSparse { block_size } => {
                        self.write_u8(3);
                        self.write_usize(block_size);
                    }
                    AttentionMask::RowBias => self.write_u8(4),
                    AttentionMask::SolBlockSparse {
                        block_size,
                        sink_tokens,
                        sink_q_tokens,
                        tau,
                        extra_tokens,
                        exact_at_end,
                    } => {
                        self.write_u8(5);
                        self.write_usize(block_size);
                        self.write_usize(sink_tokens);
                        match sink_q_tokens {
                            Some(sq) => {
                                self.write_u8(1);
                                self.write_usize(sq);
                            }
                            None => self.write_u8(0),
                        }
                        self.write_u32(tau.to_bits());
                        // Written only where there are any, so that plans without them keep their fingerprint.
                        if extra_tokens > 0 {
                            self.write_u8(6);
                            self.write_usize(extra_tokens);
                        }
                        if exact_at_end {
                            self.write_u8(7);
                        }
                    }
                }
                match p.scale {
                    Some(s) => {
                        self.write_u8(1);
                        self.write_u32(s.to_bits());
                    }
                    None => self.write_u8(0),
                }
                self.write_usize(extra.q_segments.len());
                for &(k, len) in &extra.q_segments {
                    self.write_u8(match k {
                        AttnSegKind::Causal => 1,
                        AttnSegKind::Block => 2,
                        AttnSegKind::Dense => 3,
                        AttnSegKind::Isolated => 4,
                    });
                    self.write_usize(len);
                }
                self.write_usize(extra.k_segments.len());
                for &(k, len) in &extra.k_segments {
                    self.write_u8(match k {
                        AttnSegKind::Causal => 1,
                        AttnSegKind::Block => 2,
                        AttnSegKind::Dense => 3,
                        AttnSegKind::Isolated => 4,
                    });
                    self.write_usize(len);
                }
                match extra.key_len_input {
                    Some(idx) => {
                        self.write_u8(1);
                        self.write_usize(idx);
                    }
                    None => self.write_u8(0),
                }
                match extra.bias_input {
                    Some((idx, kind)) => {
                        self.write_u8(1);
                        self.write_usize(idx);
                        self.write_u8(match kind {
                            AttnBiasKind::Key => 1,
                            AttnBiasKind::Segment => 2,
                        });
                    }
                    None => self.write_u8(0),
                }
            }
            OpKind::RoPE {
                head_dim,
                interleaved,
                theta,
            } => {
                self.write_usize(*head_dim);
                self.write_u8(u8::from(*interleaved));
                self.write_u32(theta.to_bits());
            }
            OpKind::QkNormRope {
                heads,
                kv_heads,
                head_dim,
                eps,
                interleaved,
                q_weight,
                k_weight,
            } => {
                self.write_usize(*heads);
                self.write_usize(*kv_heads);
                self.write_usize(*head_dim);
                self.write_u32(eps.to_bits());
                self.write_u8(u8::from(*interleaved));
                self.write_weight_ref(q_weight);
                self.write_weight_ref(k_weight);
            }
            OpKind::Modulate {
                eps,
                norm_kind,
                weight,
                bias,
                zero_centered,
            } => {
                self.write_u32(eps.to_bits());
                self.write_u8(match norm_kind {
                    NormKind::LayerNorm => 1,
                    NormKind::RmsNorm => 2,
                });
                self.write_opt_weight(weight.as_ref());
                self.write_opt_weight(bias.as_ref());
                self.write_u8(u8::from(*zero_centered));
            }
            OpKind::ModulateLinear {
                in_features,
                out_features,
                eps,
                norm_kind,
                norm_weight,
                zero_centered,
                weight,
                bias,
            } => {
                self.write_usize(*in_features);
                self.write_usize(*out_features);
                self.write_u32(eps.to_bits());
                self.write_u8(match norm_kind {
                    NormKind::LayerNorm => 1,
                    NormKind::RmsNorm => 2,
                });
                self.write_opt_weight(norm_weight.as_ref());
                self.write_u8(u8::from(*zero_centered));
                self.write_weight_ref(weight);
                self.write_opt_weight(bias.as_ref());
            }
            OpKind::GateResidual { mode } => {
                self.write_u8(match mode {
                    GateMode::Linear => 1,
                    GateMode::Tanh => 2,
                    GateMode::Sigmoid => 3,
                });
            }
            OpKind::SiluMul => {}
            OpKind::SwiGluPacked { gate_first, clamped } => {
                self.write_u8(u8::from(*gate_first) | u8::from(*clamped) << 1);
            }
            OpKind::SwiGluLinear {
                in_features,
                out_features,
                gate_first,
                weight,
                bias,
            } => {
                self.write_usize(*in_features);
                self.write_usize(*out_features);
                self.write_u8(u8::from(*gate_first));
                self.write_weight_ref(weight);
                self.write_opt_weight(bias.as_ref());
            }
            OpKind::Conv2d {
                in_channels,
                out_channels,
                kernel,
                stride,
                padding,
                groups,
                weight,
                bias,
            } => {
                self.write_usize(*in_channels);
                self.write_usize(*out_channels);
                for &v in kernel.iter().chain(stride.iter()).chain(padding.iter()) {
                    self.write_usize(v);
                }
                self.write_usize(*groups);
                self.write_weight_ref(weight);
                self.write_opt_weight(bias.as_ref());
            }
            OpKind::Conv3d {
                in_channels,
                out_channels,
                kernel,
                stride,
                padding,
                groups,
                weight,
                bias,
            } => {
                self.write_usize(*in_channels);
                self.write_usize(*out_channels);
                for &v in kernel.iter().chain(stride.iter()).chain(padding.iter()) {
                    self.write_usize(v);
                }
                self.write_usize(*groups);
                self.write_weight_ref(weight);
                self.write_opt_weight(bias.as_ref());
            }
            OpKind::CausalConv3d { in_channels, out_channels, kernel, stride, padding, keep, norm, weight, bias } => {
                self.write_usize(*in_channels);
                self.write_usize(*out_channels);
                for &v in kernel.iter().chain(stride).chain(&padding.edges).chain([keep]) {
                    self.write_usize(v);
                }
                self.write_u8(padding.before as u8);
                self.write_u8(u8::from(padding.mirror));
                match norm {
                    Some(FrameNorm { groups, eps, weight, bias }) => {
                        self.write_u8(1);
                        self.write_usize(*groups);
                        self.write_u32(eps.to_bits());
                        self.write_weight_ref(weight);
                        self.write_weight_ref(bias);
                    }
                    None => self.write_u8(0),
                }
                self.write_weight_ref(weight);
                self.write_opt_weight(bias.as_ref());
            }
            OpKind::Elementwise(ew) => match ew {
                ElementwiseOp::Add => self.write_u8(1),
                ElementwiseOp::Sub => self.write_u8(2),
                ElementwiseOp::Mul => self.write_u8(3),
                ElementwiseOp::Silu => self.write_u8(4),
                ElementwiseOp::Gelu => self.write_u8(5),
                ElementwiseOp::Scale(s) => {
                    self.write_u8(6);
                    self.write_u32(s.to_bits());
                }
                ElementwiseOp::Relu => self.write_u8(7),
                ElementwiseOp::LeakyRelu(s) => {
                    self.write_u8(8);
                    self.write_u32(s.to_bits());
                }
                ElementwiseOp::Sigmoid => self.write_u8(9),
                ElementwiseOp::TwoSigmoid => self.write_u8(10),
                ElementwiseOp::GeluErf => self.write_u8(11),
                ElementwiseOp::Clamp { min, max } => {
                    self.write_u8(12);
                    self.write_u32(min.to_bits());
                    self.write_u32(max.to_bits());
                }
                ElementwiseOp::ScaleBy => self.write_u8(13),
                ElementwiseOp::Softplus => self.write_u8(14),
            },
            OpKind::Cast { target } => self.write_str(target.as_str()),
            OpKind::Reshape { target_shape } => {
                self.write_usize(target_shape.len());
                for &d in target_shape {
                    self.write_usize(d);
                }
            }
            OpKind::Slice { axis, start, len } => {
                self.write_usize(*axis);
                self.write_usize(*start);
                self.write_usize(*len);
            }
            OpKind::ToRam => {}
            OpKind::FromRam { axis, start, len } => {
                self.write_usize(*axis);
                self.write_usize(*start);
                self.write_usize(*len);
            }
            OpKind::SliceAt { axis, len } => {
                self.write_usize(*axis);
                self.write_usize(*len);
            }
            OpKind::WriteSlice { axes, const_starts } => {
                self.write_usize(axes.len());
                for &a in axes {
                    self.write_usize(a);
                }
                self.write_usize(const_starts.len());
                for s in const_starts {
                    match s {
                        Some(v) => {
                            self.write_u8(1);
                            self.write_usize(*v);
                        }
                        None => self.write_u8(0),
                    }
                }
            }
            OpKind::Concat {
                axis,
                update_in0_tail,
                has_snap_out,
            } => {
                self.write_usize(*axis);
                if *update_in0_tail {
                    self.write_u8(1);
                }
                if *has_snap_out {
                    self.write_u8(2);
                }
            }
            OpKind::Pad { pads } => {
                self.write_usize(pads.len());
                for &(before, after) in pads {
                    self.write_usize(before);
                    self.write_usize(after);
                }
            }
            OpKind::UpsampleNearest2x => {}
            OpKind::WeightH2D {
                weight,
                slot,
                block,
            } => {
                self.write_weight_ref(weight);
                self.write_u32(slot.0);
                match block {
                    Some(b) => {
                        self.write_u8(1);
                        self.write_u32(b.0);
                    }
                    None => self.write_u8(0),
                }
            }
            OpKind::BlockEnter(b) | OpKind::BlockExit(b) => self.write_u32(b.0),
            OpKind::WeightConst { weight } => self.write_weight_ref(weight),
            OpKind::Permute { dims } => {
                self.write_usize(dims.len());
                for &d in dims {
                    self.write_usize(d);
                }
            }
            OpKind::PixelShuffle { factor } => self.write_usize(*factor),
            OpKind::Pad2d {
                pad_bottom,
                pad_right,
            } => {
                self.write_usize(*pad_bottom);
                self.write_usize(*pad_right);
            }
            OpKind::BatchNorm2d {
                eps,
                abs_var,
                weight,
                bias,
                running_mean,
                running_var,
            } => {
                self.write_u32(eps.to_bits());
                self.write_u8(u8::from(*abs_var));
                self.write_weight_ref(weight);
                self.write_weight_ref(bias);
                self.write_weight_ref(running_mean);
                self.write_weight_ref(running_var);
            }
            OpKind::AdaptiveAvgPool2d | OpKind::MulSpatialGate | OpKind::BmmNT => {}
            OpKind::Interpolate2dBilinear {
                out_h,
                out_w,
                align_corners,
            }
            | OpKind::Interpolate2dBicubic {
                out_h,
                out_w,
                align_corners,
            } => {
                self.write_usize(*out_h);
                self.write_usize(*out_w);
                self.write_u8(u8::from(*align_corners));
            }
            OpKind::WindowPartitionShift {
                h,
                w,
                hp,
                wp,
                h_sp,
                w_sp,
                shift_h,
                shift_w,
            } => {
                for &v in &[*h, *w, *hp, *wp, *h_sp, *w_sp, *shift_h, *shift_w] {
                    self.write_usize(v);
                }
            }
            OpKind::WindowAttention {
                num_heads,
                h_sp,
                w_sp,
                hp,
                wp,
                shift_h,
                shift_w,
                scale,
            } => {
                for &v in &[*num_heads, *h_sp, *w_sp, *hp, *wp, *shift_h, *shift_w] {
                    self.write_usize(v);
                }
                self.write_u32(scale.to_bits());
            }
            OpKind::WindowAttention3d {
                tq,
                tk,
                height,
                width,
                windows,
                temporal_window,
                clamp,
                scale,
            } => {
                for &v in &[*tq, *tk, *height, *width, *temporal_window, windows.len()] {
                    self.write_usize(v);
                }
                for &[wh, ww] in windows {
                    self.write_usize(wh);
                    self.write_usize(ww);
                }
                self.write_u8(u8::from(*clamp));
                self.write_u32(scale.to_bits());
            }
            OpKind::WindowUnpartitionUnshift {
                batch,
                h,
                w,
                hp,
                wp,
                h_sp,
                w_sp,
                shift_h,
                shift_w,
            } => {
                for &v in &[*batch, *h, *w, *hp, *wp, *h_sp, *w_sp, *shift_h, *shift_w] {
                    self.write_usize(v);
                }
            }
            OpKind::DeformConv2d {
                in_channels,
                out_channels,
                kernel,
                stride,
                padding,
                dilation,
                groups,
                has_mask,
                weight,
                bias,
            } => {
                self.write_usize(*in_channels);
                self.write_usize(*out_channels);
                for &v in kernel
                    .iter()
                    .chain(stride.iter())
                    .chain(padding.iter())
                    .chain(dilation.iter())
                {
                    self.write_usize(v);
                }
                self.write_usize(*groups);
                self.write_u8(u8::from(*has_mask));
                self.write_weight_ref(weight);
                self.write_opt_weight(bias.as_ref());
            }
            OpKind::L2NormalizeRows { eps } => self.write_u32(eps.to_bits()),
            OpKind::ScaleSoftmaxRows { scales } => self.write_opt_weight(scales.as_ref()),
            OpKind::QuickGelu | OpKind::ScaleBy => {}
            OpKind::Expand { target_shape } => {
                self.write_usize(target_shape.len());
                for &d in target_shape {
                    self.write_usize(d);
                }
            }
            OpKind::ShardSequence { axis, global_len }
            | OpKind::GatherSequence { axis, global_len } => {
                self.write_usize(*axis);
                self.write_usize(*global_len);
            }
            OpKind::Moe {
                experts,
                top_k,
                shared,
                in_features,
                hidden,
                act,
                router,
                router_weight,
                router_bias,
                pick_bias,
                expert_weights,
                packed_experts,
                expert_slots,
                shared_weights,
            } => {
                self.write_usize(*experts);
                self.write_usize(*top_k);
                self.write_usize(*shared);
                self.write_usize(*in_features);
                self.write_usize(*hidden);
                self.write_u8(match act {
                    FfnAct::Silu => 1,
                    FfnAct::Gelu => 2,
                    FfnAct::GeluErf => 3,
                    FfnAct::SwiGlu => 4,
                    FfnAct::GeGlu => 5,
                    FfnAct::Relu2 => 6,
                    FfnAct::SwiGlu7 => 7,
                });
                self.write_str(router.dtype.as_str());
                self.write_u8(match router.score {
                    RouterScore::Softmax => 1,
                    RouterScore::Sigmoid => 2,
                });
                self.write_u8(u8::from(router.renorm));
                self.write_str(router.combine.as_str());
                self.write_weight_ref(router_weight);
                self.write_opt_weight(router_bias.as_ref());
                self.write_opt_weight(pick_bias.as_ref());
                self.write_u32(router.scale.to_bits());
                self.write_usize(expert_weights.len());
                for ew in expert_weights {
                    self.write_opt_weight(ew.gate_proj.as_ref());
                    self.write_weight_ref(&ew.up_proj);
                    self.write_weight_ref(&ew.down_proj);
                }
                if let Some(pe) = packed_experts {
                    self.write_u8(1);
                    self.write_opt_weight(pe.gate_proj.as_ref());
                    self.write_weight_ref(&pe.up_proj);
                    self.write_weight_ref(&pe.down_proj);
                }
                if let Some(slots) = expert_slots {
                    self.write_u8(2);
                    self.write_usize(slots.count);
                    self.write_weight_ref(&slots.room);
                }
                self.write_usize(shared_weights.len());
                for ew in shared_weights {
                    self.write_opt_weight(ew.gate_proj.as_ref());
                    self.write_weight_ref(&ew.up_proj);
                    self.write_weight_ref(&ew.down_proj);
                }
            }
            OpKind::Embedding {
                vocab_size,
                embed_dim,
                weight,
            } => {
                self.write_usize(*vocab_size);
                self.write_usize(*embed_dim);
                self.write_weight_ref(weight);
            }
            OpKind::GatherRows { axis } => {
                self.write_usize(*axis);
            }
            OpKind::Argmax => {}
            OpKind::RopePos {
                head_dim,
                rot_dim,
                interleaved,
                theta,
                sections,
                vision,
            } => {
                self.write_usize(*head_dim);
                self.write_usize(*rot_dim);
                self.write_u8(u8::from(*interleaved));
                self.write_u32(theta.to_bits());
                for &s in sections {
                    self.write_u32(s as u32);
                }
                self.write_u8(u8::from(*vision));
            }
            OpKind::KvAttention {
                heads,
                kv_heads,
                head_dim,
                mask,
                scale,
                sliding_window,
                has_prefix,
                has_new_kv,
                has_kv_len,
                scatter_into_prefix,
                has_scatter_pos,
                select_block_size,
                mask_dense_up_to,
            } => {
                self.write_usize(*heads);
                self.write_usize(*kv_heads);
                self.write_usize(*head_dim);
                match mask {
                    AttentionMask::Dense => self.write_u8(1),
                    AttentionMask::Causal => self.write_u8(2),
                    AttentionMask::BlockSparse { block_size } => {
                        self.write_u8(3);
                        self.write_usize(*block_size);
                    }
                    AttentionMask::RowBias => self.write_u8(4),
                    AttentionMask::SolBlockSparse {
                        block_size,
                        sink_tokens,
                        sink_q_tokens,
                        tau,
                        extra_tokens,
                        exact_at_end,
                    } => {
                        self.write_u8(5);
                        self.write_usize(*block_size);
                        self.write_usize(*sink_tokens);
                        match *sink_q_tokens {
                            Some(sq) => {
                                self.write_u8(1);
                                self.write_usize(sq);
                            }
                            None => self.write_u8(0),
                        }
                        self.write_u32(tau.to_bits());
                        // Written only where there are any, so that plans without them keep their fingerprint.
                        if *extra_tokens > 0 {
                            self.write_u8(6);
                            self.write_usize(*extra_tokens);
                        }
                        if *exact_at_end {
                            self.write_u8(7);
                        }
                    }
                }
                match scale {
                    Some(s) => {
                        self.write_u8(1);
                        self.write_u32(s.to_bits());
                    }
                    None => self.write_u8(0),
                }
                match sliding_window {
                    Some(w) => {
                        self.write_u8(1);
                        self.write_u32(*w);
                    }
                    None => self.write_u8(0),
                }
                self.write_u8(u8::from(*has_prefix));
                self.write_u8(u8::from(*has_new_kv));
                self.write_u8(u8::from(*has_kv_len));
                self.write_u8(u8::from(*scatter_into_prefix));
                if *has_scatter_pos {
                    self.write_u8(1);
                }
                if *select_block_size > 0 {
                    self.write_u8(3);
                    self.write_usize(*select_block_size);
                    self.write_usize(*mask_dense_up_to);
                }
            }
            OpKind::DeltaNet {
                num_k_heads,
                num_v_heads,
                head_dim,
                has_state_in,
                in_place_state,
                has_state_snap,
            } => {
                self.write_usize(*num_k_heads);
                self.write_usize(*num_v_heads);
                self.write_usize(*head_dim);
                self.write_u8(u8::from(*has_state_in));
                if *in_place_state {
                    self.write_u8(1);
                }
                if *has_state_snap {
                    self.write_u8(2);
                }
            }
            OpKind::GdnDecayGate {
                num_v_heads,
                a_log,
                dt_bias,
            } => {
                self.write_usize(*num_v_heads);
                self.write_weight_ref(a_log);
                self.write_weight_ref(dt_bias);
            }
            OpKind::PleGateValue => {}
            OpKind::GatedStreamSum { scale } => self.write_u32(scale.to_bits()),
            OpKind::GatedStreamAdd { scale, mix_iterations } => {
                self.write_u32(scale.to_bits());
                self.write_u32(mix_iterations.unwrap_or(0));
            }
            OpKind::QsaIndexBlocks {
                n_idx_heads,
                idx_dim,
                kpool,
                top_k_blocks,
                rope_dim,
                rope_interleaved,
                rope_theta,
                mrope_sections,
                eps,
                zero_centered_k_norm,
                k_norm_weight,
                has_cache,
                in_place_cache,
                has_scatter_pos,
            } => {
                for &v in &[*n_idx_heads, *idx_dim, *kpool, *top_k_blocks, *rope_dim] {
                    self.write_usize(v);
                }
                self.write_u8(u8::from(*rope_interleaved));
                self.write_u32(rope_theta.to_bits());
                for &s in mrope_sections {
                    self.write_u32(s as u32);
                }
                self.write_u32(eps.to_bits());
                self.write_u8(u8::from(*zero_centered_k_norm));
                self.write_weight_ref(k_norm_weight);
                self.write_u8(u8::from(*has_cache));
                self.write_u8(u8::from(*in_place_cache));
                self.write_u8(u8::from(*has_scatter_pos));
            }
            OpKind::TimestepEmbedding {
                dim,
                scale,
                cos_first,
                shift,
                max_period,
                round_input,
            } => {
                self.write_usize(*dim);
                self.write_u32(scale.to_bits());
                self.write_u8(u8::from(*cos_first));
                self.write_u32(shift.to_bits());
                self.write_u32(max_period.to_bits());
                self.write_u8(u8::from(*round_input));
            }
            OpKind::Tap { name } => {
                self.write_str(name);
            }
            OpKind::Conv1d {
                in_channels,
                out_channels,
                kernel,
                stride,
                pad_left,
                pad_right,
                dilation,
                groups,
                pad_mode,
                weight,
                bias,
            } => {
                for &v in &[
                    *in_channels,
                    *out_channels,
                    *kernel,
                    *stride,
                    *pad_left,
                    *pad_right,
                    *dilation,
                    *groups,
                ] {
                    self.write_usize(v);
                }
                self.write_u8(*pad_mode);
                self.write_weight_ref(weight);
                self.write_opt_weight(bias.as_ref());
            }
            OpKind::ConvTranspose1d {
                in_channels,
                out_channels,
                kernel,
                stride,
                padding,
                output_padding,
                dilation,
                groups,
                weight,
                bias,
            } => {
                for &v in &[
                    *in_channels,
                    *out_channels,
                    *kernel,
                    *stride,
                    *padding,
                    *output_padding,
                    *dilation,
                    *groups,
                ] {
                    self.write_usize(v);
                }
                self.write_weight_ref(weight);
                self.write_opt_weight(bias.as_ref());
            }
            OpKind::Snake1d {
                alpha_logscale,
                alpha,
                beta,
            } => {
                self.write_u8(u8::from(*alpha_logscale));
                self.write_weight_ref(alpha);
                self.write_opt_weight(beta.as_ref());
            }
            OpKind::KaiserSincResample1d {
                ratio,
                upsample,
                filter,
            } => {
                self.write_usize(*ratio);
                self.write_u8(u8::from(*upsample));
                self.write_weight_ref(filter);
            }
        }
    }

    fn finish(mut self) -> GraphFingerprint {
        // Final SplitMix64 avalanche per lane.
        for lane in 0..4 {
            let mut z = self.0[lane];
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            self.0[lane] = z;
        }
        GraphFingerprint(self.0)
    }
}

/// Immutable concrete-shape recorded DAG ready for kernel selection, liveness allocation,
/// residency planning, verification, and execution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpGraph {
    pub values: Vec<ValueInfo>,
    pub inputs: Vec<ValId>,
    /// The inputs that kernels read and write where their owner holds them (`ExecInput::DeviceDirect`).
    /// A plan gives them no room.
    #[serde(default)]
    pub in_place: BTreeSet<ValId>,
    /// Values that nothing writes on a card, and that a plan gives no room there: those that repeat single rows for a norm or
    /// a gate, which reads the rows where they lie, and norms that go straight to 8 bits for the projections that read them.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub unwritten: BTreeSet<ValId>,
    /// Those a run may bind with fewer rows than they have here, and the axis of the rows: the plan
    /// stays, the kernels work on the rows there are.
    #[serde(default)]
    pub growing: BTreeMap<ValId, usize>,
    pub outputs: Vec<ValId>,
    /// The outputs copied to where they stay as soon as they're made: once this graph has read them, a plan gives
    /// their room to others.
    #[serde(default)]
    pub leaving: BTreeSet<ValId>,
    /// Those of `in_place` that only one block reads and of `leaving` that one makes, and its place in `blocks`. They're
    /// on the card while the block's weights stay there. If a plan copies those in for each run, such an input is copied
    /// with them from RAM, and such an output goes to RAM.
    #[serde(default)]
    pub travels: BTreeMap<ValId, usize>,
    /// The GPU memory of the others in `in_place` and `leaving`, if plans are to leave room for them beside their own.
    /// Language models' graphs say nothing here or in `travels`: where their experts have slots, their session makes that
    /// room.
    #[serde(default)]
    pub beside: u64,
    pub states: Vec<StateDecl>,
    pub nodes: Vec<OpNode>,
    pub blocks: Vec<BlockSummary>,
    /// Deduplicated non-block (always-pinned) weights referenced outside any block region.
    pub pinned_weights: Vec<WeightRef>,
    /// Total deduplicated bytes of [`Self::pinned_weights`].
    pub pinned_weight_bytes: u64,
    /// True when every compute op in the graph supports activation striping.
    pub is_stripeable: bool,
    /// Runtime-owned Ulysses rank topology (`world_size == 1` by default, zero-cost no-op).
    #[serde(default)]
    pub ulysses_rank: UlyssesRankConfig,
    /// Canonical deterministic structural fingerprint for plan caching.
    pub fingerprint: GraphFingerprint,
}

impl OpGraph {
    /// Products over ggml weights take their inputs as they are. ggml's own rounds them to 8 bits, 32 numbers at a time, and where one
    /// number is many times its neighbours that costs most of theirs (cr-805).
    pub fn keep_inputs_whole(&mut self) {
        for node in &mut self.nodes {
            if matches!(&node.op, OpKind::Linear { weight, .. } if weight.encoding.is_ggml()) {
                node.precision.allowed_operand_quant = OperandQuantMask::FULL;
            }
        }
        self.fingerprint = self.compute_fingerprint();
    }

    /// Clone this graph bound to `rank_cfg` and recompute its structural fingerprint.
    pub fn with_ulysses_rank(&self, rank_cfg: UlyssesRankConfig) -> Result<Self, GraphError> {
        if rank_cfg.world_size == 0 || rank_cfg.rank >= rank_cfg.world_size {
            return Err(GraphError::InvalidUlyssesRank {
                rank: rank_cfg.rank,
                world_size: rank_cfg.world_size,
            });
        }
        let mut cloned = self.clone();
        cloned.ulysses_rank = rank_cfg;
        cloned.fingerprint = cloned.compute_fingerprint();
        Ok(cloned)
    }

    /// Whether `val` is what [`OpKind::ToRam`] left in RAM.
    pub fn in_ram(&self, val: ValId) -> bool {
        let maker = self.values.get(val.index()).and_then(|value| value.producer).and_then(|maker| self.nodes.get(maker.index()));
        maker.is_some_and(|maker| matches!(maker.op, OpKind::ToRam))
    }

    /// Whether a plan for `target` gives `val` no room.
    pub fn has_no_room(&self, val: ValId, target: ExecTarget) -> bool {
        self.in_place.contains(&val) || self.in_ram(val) || (target != ExecTarget::CpuRef && self.unwritten.contains(&val))
    }

    /// This graph with `inputs` read and written in place.
    pub fn with_in_place(mut self, inputs: BTreeSet<ValId>) -> Self {
        self.in_place = inputs;
        self.fingerprint = self.compute_fingerprint();
        self
    }

    /// The large inputs that blocks read: those a step gains by reading where they lie. Its working memory is fullest in its
    /// blocks, and a copy of an input stays in it until the last read. What is used up before the blocks would take its own room
    /// on the card from them for nothing.
    pub fn large_inputs_of_blocks(&self) -> BTreeSet<ValId> {
        // Small ones may be what a kernel looks up in the arena before it launches.
        let large = |val: &ValId| self.value_desc(*val).is_some_and(|desc| desc.byte_len().is_ok_and(|n| n >= 1 << 20));
        let read = self.nodes.iter().filter(|node| node.block.is_some()).flat_map(|node| node.inputs.iter().copied());
        let inputs: BTreeSet<ValId> = self.inputs.iter().copied().filter(|val| large(val) && !self.outputs.contains(val)).collect();
        read.filter(|val| inputs.contains(val)).collect()
    }

    /// See [`Self::leaving`].
    pub fn with_leaving(mut self, outputs: BTreeSet<ValId>) -> Self {
        self.leaving = outputs;
        self.fingerprint = self.compute_fingerprint();
        self
    }

    /// See [`Self::travels`] and [`Self::beside`].
    pub fn with_room_beside(mut self) -> Self {
        self.travels = self.of_one_block(self.in_place.union(&self.leaving).copied().collect());
        self.with_the_rest_beside()
    }

    /// This graph with nothing in [`Self::travels`]: all of it is on the card for the whole run.
    pub(crate) fn with_all_beside(mut self) -> Self {
        self.travels.clear();
        self.with_the_rest_beside()
    }

    /// This graph where the card has no room for all of that during the whole run: what belongs to a block goes with it. If
    /// nothing does, the inputs are copied in when they're read, and can be in RAM.
    pub(crate) fn with_less_beside(self) -> Self {
        if self.travels.is_empty() { self.with_in_place(BTreeSet::new()).with_room_beside() } else { self }
    }

    fn with_the_rest_beside(mut self) -> Self {
        let held = self.in_place.union(&self.leaving).filter(|val| !self.travels.contains_key(*val));
        let taken = held.filter_map(|&val| super::planner::round_vmm_window(self.value_desc(val)?.byte_len().ok()?).ok());
        self.beside = taken.sum();
        self.fingerprint = self.compute_fingerprint();
        self
    }

    /// Those of `vals` that are inputs only one block reads, or outputs it makes, and its place in `blocks`.
    pub(crate) fn of_one_block(&self, vals: BTreeSet<ValId>) -> BTreeMap<ValId, usize> {
        let places: BTreeMap<BlockId, usize> = self.blocks.iter().enumerate().map(|(at, block)| (block.id, at)).collect();
        let mut blocks: BTreeMap<ValId, BTreeSet<Option<usize>>> = BTreeMap::new();
        for node in &self.nodes {
            let read = node.inputs.iter().filter(|val| self.inputs.contains(val) && !self.outputs.contains(val));
            let made = node.outputs.iter().filter(|val| self.outputs.contains(val));
            for &val in read.chain(made).filter(|val| vals.contains(*val)) {
                blocks.entry(val).or_default().insert(node.block.and_then(|id| places.get(&id).copied()));
            }
        }
        let one = |(val, of): (ValId, BTreeSet<Option<usize>>)| Some((val, of.first().copied().flatten().filter(|_| of.len() == 1)?));
        blocks.into_iter().filter_map(one).collect()
    }

    /// The inputs that travel with the block at `at`, and the bytes of each.
    pub fn block_takes(&self, at: usize) -> Vec<(ValId, u64)> {
        self.travelling(at).filter(|(val, _)| self.in_place.contains(val)).collect()
    }

    /// The inputs and outputs that travel with the block at `at`, and the bytes of each.
    pub(crate) fn travelling(&self, at: usize) -> impl Iterator<Item = (ValId, u64)> + '_ {
        let held = |val: &ValId| self.in_place.contains(val) || self.leaving.contains(val);
        let of_block = self.travels.iter().filter(move |&(val, &block)| block == at && held(val));
        of_block.filter_map(|(&val, _)| Some((val, self.value_desc(val)?.byte_len().ok()?)))
    }

    /// This graph for runs that have fewer rows along the axes of `inputs` than were recorded. It
    /// stays as it is if an operation needs them all.
    pub fn with_growing(mut self, inputs: BTreeMap<ValId, usize>) -> Self {
        let grows = |v: &ValId| inputs.contains_key(v);
        let reads_the_rows_there_are = |op: &OpKind| {
            matches!(
                op,
                OpKind::KvAttention {
                    has_prefix: true,
                    has_new_kv: true,
                    has_kv_len: true,
                    scatter_into_prefix: true,
                    ..
                } | OpKind::QsaIndexBlocks { in_place_cache: true, has_scatter_pos: true, .. }
            )
        };
        let fits = !self.outputs.iter().any(grows)
            && (self.nodes.iter())
                .all(|n| reads_the_rows_there_are(&n.op) || !n.inputs.iter().any(grows))
            && inputs.iter().all(|(&v, &axis)| {
                let one = |desc: &TensorDesc| desc.shape.iter().take(axis).all(|&n| n == 1);
                self.in_place.contains(&v) && self.value_desc(v).is_some_and(one)
            });
        if fits {
            self.growing = inputs;
            self.fingerprint = self.compute_fingerprint();
        }
        self
    }

    /// The shape of input `val` in a run that binds `bound` to it.
    pub fn bound_desc<'a>(&'a self, val: ValId, bound: &'a TensorDesc) -> Option<&'a TensorDesc> {
        let whole = self.value_desc(val)?;
        let fewer = self.growing.get(&val).is_some_and(|&axis| bound.is_start_of(whole, axis));
        Some(if fewer { bound } else { whole })
    }

    /// The shapes that may differ from the recorded ones in a run that binds inputs of `bound`.
    pub fn live_descs<'a>(
        &'a self,
        bound: impl Fn(ValId) -> Option<&'a TensorDesc>,
    ) -> BTreeMap<ValId, TensorDesc> {
        if self.growing.is_empty() {
            return BTreeMap::new();
        }
        self.growing
            .keys()
            .filter_map(|&v| Some((v, self.bound_desc(v, bound(v)?)?.clone())))
            .collect()
    }

    /// Returns `true` when any attention node opts into Ulysses sequence parallelism.
    pub fn has_sequence_parallel_attention(&self) -> bool {
        self.nodes.iter().any(|n| {
            n.sequence_parallel
                && matches!(
                    n.op,
                    OpKind::Attention(_) | OpKind::MaskedAttention { .. }
                )
        })
    }

    /// Returns `true` when the graph contains any sequence-partitioning op (`ShardSequence` /
    /// `GatherSequence` / SP attention).
    pub fn has_sequence_partition_ops(&self) -> bool {
        self.nodes.iter().any(|n| {
            n.sequence_parallel
                || n.sequence_partitioned
                || matches!(
                    n.op,
                    OpKind::ShardSequence { .. } | OpKind::GatherSequence { .. }
                )
        })
    }
    /// One physical transfer per value, in first-return order.
    pub(crate) fn unique_outputs(&self) -> impl Iterator<Item = ValId> + '_ {
        let mut seen = BTreeSet::new();
        self.outputs
            .iter()
            .copied()
            .filter(move |id| seen.insert(*id))
    }

    /// Look up the [`TensorDesc`] of a recorded value.
    pub fn value_desc(&self, id: ValId) -> Option<&TensorDesc> {
        self.values.get(id.index()).map(|v| &v.desc)
    }

    /// Look up an [`OpNode`] by [`NodeId`].
    pub fn node(&self, id: NodeId) -> Option<&OpNode> {
        self.nodes.get(id.index())
    }

    /// Keeps only some experts of the mixtures `kept` names on the card, and all of them in page-locked RAM.
    pub fn with_expert_slots(mut self, kept: SlotLayers) -> Result<Self, GraphError> {
        let (mut rooms, mut layer) = (BTreeMap::new(), 0);
        for node in &mut self.nodes {
            let OpKind::Moe { experts, top_k, hidden, act, packed_experts, expert_slots, .. } = &mut node.op else {
                continue;
            };
            layer += 1;
            let Some(count) = kept.of(layer - 1, *experts) else { continue };
            let slots = ExpertSlots::new(count, *experts, *top_k, *hidden, *act, packed_experts.as_ref())
                .map_err(|reason| GraphError::InvalidTensor { context: node.name.clone(), reason })?;
            for w in packed_experts.iter().flat_map(MoeExpertWeights::parts) {
                rooms.insert(w.scoped_cache_key(), vec![slots.room.clone()]);
            }
            *expert_slots = Some(slots);
        }
        Ok(self.with_weights_swapped(&rooms))
    }

    /// The same with every expert on the card.
    pub(crate) fn with_all_experts(mut self) -> Self {
        let mut parts = BTreeMap::new();
        for node in &mut self.nodes {
            if let OpKind::Moe { packed_experts: Some(w), expert_slots, .. } = &mut node.op
                && let Some(slots) = expert_slots.take()
            {
                parts.insert(slots.room.scoped_cache_key(), w.parts().cloned().collect());
            }
        }
        self.with_weights_swapped(&parts)
    }

    fn with_weights_swapped(mut self, others: &BTreeMap<(String, String), Vec<WeightRef>>) -> Self {
        let swap = |weights: &mut Vec<WeightRef>| {
            let swapped = std::mem::take(weights).into_iter();
            let swapped = swapped.flat_map(|w| others.get(&w.scoped_cache_key()).cloned().unwrap_or_else(|| vec![w]));
            let swapped = swapped.map(|w| (w.scoped_cache_key(), w));
            *weights = swapped.collect::<BTreeMap<_, _>>().into_values().collect();
            weights.iter().fold(0u64, |sum, w| sum.saturating_add(w.bytes))
        };
        self.pinned_weight_bytes = swap(&mut self.pinned_weights);
        for block in &mut self.blocks {
            block.weight_bytes = swap(&mut block.weights);
        }
        self.fingerprint = self.compute_fingerprint();
        self
    }

    /// The mixtures that keep only some experts on the card, by the key of their room there: slots, weights, experts.
    pub(crate) fn expert_rooms(&self) -> BTreeMap<(String, String), (&ExpertSlots, &MoeExpertWeights, usize)> {
        let rooms = self.nodes.iter().filter_map(|node| match &node.op {
            OpKind::Moe { experts, packed_experts: Some(w), expert_slots: Some(slots), .. } => {
                Some((slots.room.scoped_cache_key(), (slots, w, *experts)))
            }
            _ => None,
        });
        rooms.collect()
    }

    /// Whether it reads a text once, as an encoder does: its attention keeps nothing for a next step.
    pub(crate) fn reads_once(&self) -> bool {
        let mut keeps = self.nodes.iter().filter_map(|node| match node.op {
            OpKind::KvAttention { has_prefix, .. } => Some(has_prefix),
            _ => None,
        });
        keeps.next() == Some(false) && !keeps.any(|keeps| keeps)
    }

    /// The packed weights of every mixture, how many experts they are, and its slots.
    pub(crate) fn expert_weights(&self) -> impl Iterator<Item = (&MoeExpertWeights, usize, Option<&ExpertSlots>)> + Clone {
        self.nodes.iter().filter_map(|node| match &node.op {
            OpKind::Moe { experts, packed_experts: Some(w), expert_slots, .. } => Some((w, *experts, expert_slots.as_ref())),
            _ => None,
        })
    }

    /// The mixtures whose experts can leave the card, in order; none if one of them can't.
    pub(crate) fn expert_layers(&self) -> Vec<ExpertLayer> {
        let layers = self.nodes.iter().filter_map(|node| {
            let OpKind::Moe { experts, top_k, hidden, act, packed_experts, .. } = &node.op else { return None };
            let weights = packed_experts.clone();
            let slots = ExpertSlots::new(*top_k, *experts, *top_k, *hidden, *act, weights.as_ref()).ok();
            Some((|| Some(ExpertLayer { experts: *experts, top_k: *top_k, weights: weights?, slots: slots?.with_count(0) }))())
        });
        layers.collect::<Option<_>>().unwrap_or_default()
    }

    /// The bytes of every weight by its key, with or without the experts of mixtures and their rooms.
    pub(crate) fn weight_bytes(&self, with_experts: bool) -> BTreeMap<(String, String), u64> {
        let experts = self.expert_weights().filter(|_| !with_experts);
        let experts = experts.flat_map(|(w, _, slots)| w.parts().chain(slots.map(|s| &s.room)));
        let experts: BTreeSet<_> = experts.map(WeightRef::scoped_cache_key).collect();
        let all = self.pinned_weights.iter().chain(self.blocks.iter().flat_map(|b| &b.weights));
        let stay = all.map(|w| (w.scoped_cache_key(), w.bytes)).filter(|(key, _)| !experts.contains(key));
        stay.collect()
    }

    /// Total deduplicated weight bytes across all blocks.
    pub fn total_block_weight_bytes(&self) -> u64 {
        self.blocks
            .iter()
            .fold(0u64, |acc, b| acc.saturating_add(b.weight_bytes))
    }

    /// Recompute the canonical deterministic [`GraphFingerprint`] from graph structure.
    pub fn compute_fingerprint(&self) -> GraphFingerprint {
        let mut h = CanonicalHasher::new();
        h.write_str("strassen.exec.op_graph.v1");
        h.write_usize(self.ulysses_rank.rank);
        h.write_usize(self.ulysses_rank.world_size);

        h.write_usize(self.values.len());
        for v in &self.values {
            h.write_u32(v.id.0);
            h.write_tensor_desc(&v.desc);
        }

        h.write_usize(self.inputs.len());
        for &inp in &self.inputs {
            h.write_u32(inp.0);
        }

        h.write_usize(self.in_place.len());
        for &inp in &self.in_place {
            h.write_u32(inp.0);
        }
        if !self.unwritten.is_empty() {
            h.write_str("unwritten");
            for &val in &self.unwritten {
                h.write_u32(val.0);
            }
        }
        h.write_usize(self.growing.len());
        for (&inp, &axis) in &self.growing {
            h.write_u32(inp.0);
            h.write_usize(axis);
        }

        h.write_usize(self.outputs.len());
        for &out in &self.outputs {
            h.write_u32(out.0);
        }
        h.write_usize(self.leaving.len());
        for &out in &self.leaving {
            h.write_u32(out.0);
        }
        h.write_usize(self.travels.len());
        for (&val, &block) in &self.travels {
            h.write_u32(val.0);
            h.write_usize(block);
        }
        h.write_u64(self.beside);

        h.write_usize(self.states.len());
        for st in &self.states {
            h.write_u32(st.id.0);
            h.write_str(&st.name);
            let kind_tag: u8 = match st.kind {
                StateKind::KvCache => 1,
                StateKind::RecurrentState => 2,
                StateKind::PrefixReuse => 3,
            };
            h.write_u8(kind_tag);
            h.write_tensor_desc(&st.desc);
            h.write_u64(st.initial_version);
        }

        h.write_usize(self.nodes.len());
        for node in &self.nodes {
            h.write_u32(node.id.0);
            h.write_op_kind(&node.op);
            h.write_usize(node.inputs.len());
            for &v in &node.inputs {
                h.write_u32(v.0);
            }
            h.write_usize(node.outputs.len());
            for &v in &node.outputs {
                h.write_u32(v.0);
            }
            h.write_precision_req(&node.precision);
            h.write_usize(node.state_in.len());
            for su in &node.state_in {
                h.write_u32(su.state.0);
                h.write_u64(su.version);
            }
            h.write_usize(node.state_out.len());
            for su in &node.state_out {
                h.write_u32(su.state.0);
                h.write_u64(su.version);
            }
            match node.block {
                Some(b) => {
                    h.write_u8(1);
                    h.write_u32(b.0);
                }
                None => h.write_u8(0),
            }
            h.write_u8(u8::from(node.sequence_parallel));
            match node.ulysses_meta {
                Some(m) => {
                    h.write_u8(1);
                    h.write_usize(m.global_seq_q);
                    h.write_usize(m.global_seq_kv);
                }
                None => h.write_u8(0),
            }
            h.write_u8(u8::from(node.sequence_partitioned));
        }

        h.finish()
    }
}

struct OpenBlock {
    id: BlockId,
    name: String,
    enter_node: NodeId,
    weights: BTreeMap<(String, String), WeightRef>,
    is_stripeable: bool,
}

/// Concrete single-recording builder for [`OpGraph`].
///
/// Records every operation in execution order with concrete shapes and typed [`OpKind`]s;
/// builder errors are deferred and fail loudly at [`Self::finish`].
#[derive(Default)]
pub struct GraphBuilder {
    values: Vec<ValueInfo>,
    inputs: Vec<ValId>,
    outputs: Vec<ValId>,
    states: Vec<StateDecl>,
    state_versions: BTreeMap<StateId, u64>,
    nodes: Vec<OpNode>,
    blocks: Vec<BlockSummary>,
    open_blocks: Vec<OpenBlock>,
    pinned_weights: BTreeMap<(String, String), WeightRef>,
    ulysses_rank: UlyssesRankConfig,
    errors: Vec<String>,
}

impl GraphBuilder {
    /// Create an empty graph builder.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the runtime-owned Ulysses rank topology for the graph being recorded.
    pub fn set_ulysses_rank(&mut self, rank_cfg: UlyssesRankConfig) {
        if rank_cfg.world_size == 0 || rank_cfg.rank >= rank_cfg.world_size {
            self.record_error(
                GraphError::InvalidUlyssesRank {
                    rank: rank_cfg.rank,
                    world_size: rank_cfg.world_size,
                }
                .to_string(),
            );
            return;
        }
        self.ulysses_rank = rank_cfg;
    }

    /// Return the currently configured Ulysses rank topology for the graph being recorded.
    #[inline]
    pub fn ulysses_rank(&self) -> UlyssesRankConfig {
        self.ulysses_rank
    }

    /// Toggle runtime-owned Ulysses sequence parallelism on a previously recorded node.
    pub fn set_node_sequence_parallel(&mut self, node_id: NodeId, enabled: bool) {
        if let Some(node) = self.nodes.get_mut(node_id.index()) {
            node.sequence_parallel = enabled;
        } else {
            self.record_error(format!(
                "unknown node {node_id} for set_node_sequence_parallel"
            ));
        }
    }

    /// Attach exact unpadded global query/key lengths to a recorded sequence-parallel attention node.
    pub fn set_node_ulysses_meta(&mut self, node_id: NodeId, meta: UlyssesAttnMeta) {
        if let Some(node) = self.nodes.get_mut(node_id.index()) {
            node.ulysses_meta = Some(meta);
        } else {
            self.record_error(format!("unknown node {node_id} for set_node_ulysses_meta"));
        }
    }

    /// Mark a recorded node as operating on a sequence-partitioned activation (`A14`).
    pub fn set_node_sequence_partitioned(&mut self, node_id: NodeId, partitioned: bool) {
        if let Some(node) = self.nodes.get_mut(node_id.index()) {
            node.sequence_partitioned = partitioned;
        } else {
            self.record_error(format!(
                "unknown node {node_id} for set_node_sequence_partitioned"
            ));
        }
    }

    /// Index of the most recently pushed [`OpNode`], if any.
    pub fn last_node_id(&self) -> Option<NodeId> {
        self.nodes.last().map(|n| n.id)
    }

    fn record_error(&mut self, msg: impl Into<String>) {
        const MAX_DEFERRED_ERRORS: usize = 32;
        if self.errors.len() < MAX_DEFERRED_ERRORS {
            self.errors.push(msg.into());
        }
    }

    fn alloc_value(
        &mut self,
        name: impl Into<String>,
        desc: TensorDesc,
        producer: Option<NodeId>,
    ) -> ValId {
        if let Err(err) = desc.byte_len() {
            self.record_error(err.to_string());
        }
        let id = ValId(self.values.len() as u32);
        self.values.push(ValueInfo {
            id,
            name: name.into(),
            desc,
            producer,
        });
        id
    }

    fn current_block(&self) -> Option<BlockId> {
        self.open_blocks.last().map(|b| b.id)
    }

    /// Declare an external graph input tensor.
    pub fn input(&mut self, name: impl Into<String>, desc: TensorDesc) -> ValId {
        let id = self.alloc_value(name, desc, None);
        self.inputs.push(id);
        id
    }

    /// Declare a versioned state buffer (KV cache, recurrent state, or prefix reuse).
    pub fn declare_state(
        &mut self,
        name: impl Into<String>,
        kind: StateKind,
        desc: TensorDesc,
    ) -> StateId {
        if let Err(err) = desc.byte_len() {
            self.record_error(err.to_string());
        }
        let id = StateId(self.states.len() as u32);
        self.states.push(StateDecl {
            id,
            name: name.into(),
            kind,
            desc,
            initial_version: 0,
        });
        self.state_versions.insert(id, 0);
        id
    }

    pub(crate) fn state_desc(&self, id: StateId) -> Option<&TensorDesc> {
        self.states.get(id.index()).map(|state| &state.desc)
    }

    /// Query the current version of a declared state.
    pub fn state_version(&self, state: StateId) -> Option<u64> {
        self.state_versions.get(&state).copied()
    }

    /// Append a logical result in return order. Returning the same value twice
    /// declares two positions backed by a single value.
    pub fn mark_output(&mut self, val: ValId) {
        if val.index() >= self.values.len() {
            self.record_error(GraphError::UnknownValue(val).to_string());
            return;
        }
        self.outputs.push(val);
    }

    /// Open a block region (`OpKind::BlockEnter`). All ops recorded until the matching
    /// [`Self::block_exit`] belong to this block for residency planning and streaming.
    pub fn block_enter(&mut self, name: impl Into<String>) -> BlockId {
        let id = BlockId(self.blocks.len() as u32 + self.open_blocks.len() as u32);
        let name_str = name.into();
        let node_id = NodeId(self.nodes.len() as u32);
        self.nodes.push(OpNode {
            id: node_id,
            name: format!("block_enter:{name_str}"),
            op: OpKind::BlockEnter(id),
            inputs: Vec::new(),
            outputs: Vec::new(),
            precision: PrecisionReq::strict_f32(),
            state_in: Vec::new(),
            state_out: Vec::new(),
            block: Some(id),
            sequence_parallel: false,
            ulysses_meta: None,
            sequence_partitioned: false,
        });
        self.open_blocks.push(OpenBlock {
            id,
            name: name_str,
            enter_node: node_id,
            weights: BTreeMap::new(),
            is_stripeable: true,
        });
        id
    }

    /// Close the matching block region (`OpKind::BlockExit`).
    pub fn block_exit(&mut self, block: BlockId) {
        let Some(open) = self.open_blocks.pop() else {
            self.record_error(GraphError::BlockNotOpen(block).to_string());
            return;
        };
        if open.id != block {
            self.record_error(
                GraphError::BlockMismatch {
                    expected: open.id,
                    got: block,
                }
                .to_string(),
            );
            return;
        }
        let exit_node = NodeId(self.nodes.len() as u32);
        self.nodes.push(OpNode {
            id: exit_node,
            name: format!("block_exit:{}", open.name),
            op: OpKind::BlockExit(block),
            inputs: Vec::new(),
            outputs: Vec::new(),
            precision: PrecisionReq::strict_f32(),
            state_in: Vec::new(),
            state_out: Vec::new(),
            block: Some(block),
            sequence_parallel: false,
            ulysses_meta: None,
            sequence_partitioned: false,
        });
        let mut weight_bytes: u64 = 0;
        let weights: Vec<WeightRef> = open.weights.into_values().collect();
        for w in &weights {
            weight_bytes = weight_bytes.saturating_add(w.bytes);
        }
        self.blocks.push(BlockSummary {
            id: open.id,
            name: open.name,
            enter_node: open.enter_node,
            exit_node,
            weight_bytes,
            weights,
            is_stripeable: open.is_stripeable,
        });
    }

    /// Record a general operation node with explicit inputs, output descriptors, precision contract,
    /// and state reads/updates.
    pub fn push_op(
        &mut self,
        name: impl Into<String>,
        op: OpKind,
        inputs: Vec<ValId>,
        output_descs: Vec<(String, TensorDesc)>,
        precision: PrecisionReq,
        state_reads: &[StateId],
        state_updates: &[StateId],
    ) -> Vec<ValId> {
        for &inp in &inputs {
            if inp.index() >= self.values.len() {
                self.record_error(GraphError::UnknownValue(inp).to_string());
            }
        }

        let mut state_in = Vec::new();
        let mut state_out = Vec::new();
        let mut seen_read = BTreeSet::new();
        for &st in state_reads {
            match self.state_versions.get(&st).copied() {
                Some(ver) => {
                    if seen_read.insert(st) {
                        state_in.push(StateUse {
                            state: st,
                            version: ver,
                        });
                    }
                }
                None => self.record_error(GraphError::UnknownState(st).to_string()),
            }
        }
        for &st in state_updates {
            match self.state_versions.get(&st).copied() {
                Some(ver) => {
                    if seen_read.insert(st) {
                        state_in.push(StateUse {
                            state: st,
                            version: ver,
                        });
                    }
                    let next_ver = ver.saturating_add(1);
                    self.state_versions.insert(st, next_ver);
                    state_out.push(StateUse {
                        state: st,
                        version: next_ver,
                    });
                }
                None => self.record_error(GraphError::UnknownState(st).to_string()),
            }
        }

        let node_id = NodeId(self.nodes.len() as u32);
        let outputs: Vec<ValId> = output_descs
            .into_iter()
            .map(|(out_name, desc)| self.alloc_value(out_name, desc, Some(node_id)))
            .collect();

        // Register weight references into either the open block or the pinned non-block set.
        // Explicit `WeightH2D` nodes stage weights dynamically into a slot rather than pinning them.
        if !matches!(op, OpKind::WeightH2D { .. }) {
            let weights: Vec<WeightRef> =
                op.weight_refs().into_iter().map(|weight| WeightRef { rows: None, ..weight.clone() }).collect();
            if let Some(open) = self.open_blocks.last_mut() {
                for w in weights {
                    open.weights.entry(w.scoped_cache_key()).or_insert(w);
                }
                if !op.is_stripeable() {
                    open.is_stripeable = false;
                }
            } else {
                for w in weights {
                    self.pinned_weights.entry(w.scoped_cache_key()).or_insert(w);
                }
            }
        }

        let block = self.current_block();
        self.nodes.push(OpNode {
            id: node_id,
            name: name.into(),
            op,
            inputs,
            outputs: outputs.clone(),
            precision,
            state_in,
            state_out,
            block,
            sequence_parallel: false,
            ulysses_meta: None,
            sequence_partitioned: false,
        });
        outputs
    }

    /// Record an [`OpKind::RmsNorm`] node preserving input shape/dtype/layout.
    pub fn rms_norm(
        &mut self,
        name: impl Into<String>,
        input: ValId,
        eps: f32,
        weight: Option<WeightRef>,
        precision: PrecisionReq,
    ) -> ValId {
        let name = name.into();
        let out_desc = self
            .values
            .get(input.index())
            .map(|v| v.desc.clone())
            .unwrap_or_else(|| TensorDesc::contiguous(vec![0], DType::F32));
        let outs = self.push_op(
            name.clone(),
            OpKind::RmsNorm {
                eps: CanonicalF32::new(eps),
                weight,
                zero_centered: false,
                streams: 1,
            },
            vec![input],
            vec![(format!("{name}.out"), out_desc)],
            precision,
            &[],
            &[],
        );
        outs[0]
    }

    /// Record an [`OpKind::Linear`] node replacing the last dimension with `out_features`.
    pub fn linear(
        &mut self,
        name: impl Into<String>,
        input: ValId,
        in_features: usize,
        out_features: usize,
        weight: WeightRef,
        bias: Option<WeightRef>,
        precision: PrecisionReq,
    ) -> ValId {
        let name = name.into();
        let out_desc = if let Some((mut shape, dtype, layout)) = self
            .values
            .get(input.index())
            .map(|v| (v.desc.shape.clone(), v.desc.dtype, v.desc.layout))
        {
            if let Some(last) = shape.last_mut() {
                if *last != in_features {
                    self.record_error(format!(
                        "linear '{name}': input last dim {} != in_features {in_features}",
                        *last
                    ));
                }
                *last = out_features;
            } else {
                self.record_error(format!("linear '{name}': rank-0 input not allowed"));
            }
            TensorDesc::new(shape, dtype, layout)
        } else {
            TensorDesc::contiguous(vec![out_features], DType::F32)
        };
        let outs = self.push_op(
            name.clone(),
            OpKind::Linear {
                in_features,
                out_features,
                weight,
                bias,
            },
            vec![input],
            vec![(format!("{name}.out"), out_desc)],
            precision,
            &[],
            &[],
        );
        outs[0]
    }

    /// Record an [`OpKind::Modulate`] F32-safe AdaLN modulation node.
    #[allow(clippy::too_many_arguments)]
    pub fn modulate(
        &mut self,
        name: impl Into<String>,
        x: ValId,
        shift: ValId,
        scale: ValId,
        eps: f32,
        norm_kind: NormKind,
        weight: Option<WeightRef>,
        bias: Option<WeightRef>,
        precision: PrecisionReq,
    ) -> ValId {
        let name = name.into();
        let out_desc = self
            .values
            .get(x.index())
            .map(|v| v.desc.clone())
            .unwrap_or_else(|| TensorDesc::contiguous(vec![0], DType::F32));
        self.push_op(
            name.clone(),
            OpKind::Modulate {
                eps: CanonicalF32::new(eps),
                norm_kind,
                weight,
                bias,
                zero_centered: false,
            },
            vec![x, shift, scale],
            vec![(format!("{name}.out"), out_desc)],
            precision,
            &[],
            &[],
        )[0]
    }

    /// Record an [`OpKind::GateResidual`] F32-safe gated residual node (`x + mode(gate) * y`).
    pub fn gate_residual(
        &mut self,
        name: impl Into<String>,
        x: ValId,
        y: ValId,
        gate: ValId,
        mode: GateMode,
        precision: PrecisionReq,
    ) -> ValId {
        let name = name.into();
        let out_desc = self
            .values
            .get(x.index())
            .map(|v| v.desc.clone())
            .unwrap_or_else(|| TensorDesc::contiguous(vec![0], DType::F32));
        self.push_op(
            name.clone(),
            OpKind::GateResidual { mode },
            vec![x, y, gate],
            vec![(format!("{name}.out"), out_desc)],
            precision,
            &[],
            &[],
        )[0]
    }

    /// Record an [`OpKind::SiluMul`] composite node (`silu(gate) * up`).
    pub fn silu_mul(
        &mut self,
        name: impl Into<String>,
        gate: ValId,
        up: ValId,
        precision: PrecisionReq,
    ) -> ValId {
        let name = name.into();
        let out_desc = self
            .values
            .get(gate.index())
            .map(|v| v.desc.clone())
            .unwrap_or_else(|| TensorDesc::contiguous(vec![0], DType::F32));
        let outs = self.push_op(
            name.clone(),
            OpKind::SiluMul,
            vec![gate, up],
            vec![(format!("{name}.out"), out_desc)],
            precision,
            &[],
            &[],
        );
        outs[0]
    }

    /// Record an [`OpKind::Attention`] node (`q, k, v -> out`).
    pub fn attention(
        &mut self,
        name: impl Into<String>,
        q: ValId,
        k: ValId,
        v: ValId,
        params: AttentionParams,
        precision: PrecisionReq,
        state_reads: &[StateId],
        state_updates: &[StateId],
    ) -> ValId {
        let name = name.into();
        let out_desc = self
            .values
            .get(q.index())
            .map(|val| val.desc.clone())
            .unwrap_or_else(|| TensorDesc::contiguous(vec![0], DType::F32));
        let outs = self.push_op(
            name.clone(),
            OpKind::Attention(params),
            vec![q, k, v],
            vec![(format!("{name}.out"), out_desc)],
            precision,
            state_reads,
            state_updates,
        );
        outs[0]
    }

    /// Record an [`OpKind::Attention`] node (`q, k, v -> out`) opted into runtime-owned Ulysses
    /// Sequence Parallelism (`sequence_parallel = true`; zero-cost no-op when `world_size == 1`).
    #[allow(clippy::too_many_arguments)]
    pub fn attention_sequence_parallel(
        &mut self,
        name: impl Into<String>,
        q: ValId,
        k: ValId,
        v: ValId,
        params: AttentionParams,
        precision: PrecisionReq,
        state_reads: &[StateId],
        state_updates: &[StateId],
    ) -> ValId {
        let out = self.attention(name, q, k, v, params, precision, state_reads, state_updates);
        if let Some(last) = self.nodes.last_mut() {
            last.sequence_parallel = true;
            last.sequence_partitioned = true;
        }
        out
    }

    /// Record an [`OpKind::Attention`] node opted into Ulysses Sequence Parallelism with explicit
    /// unpadded global query/key lengths (`global_seq_q`, `global_seq_kv`) so uneven shards never
    /// leak padded keys into softmax (`cr-444` P0-4, `A14`).
    #[allow(clippy::too_many_arguments)]
    pub fn attention_sequence_parallel_with_global_seq(
        &mut self,
        name: impl Into<String>,
        q: ValId,
        k: ValId,
        v: ValId,
        params: AttentionParams,
        global_seq_q: usize,
        global_seq_kv: usize,
        precision: PrecisionReq,
        state_reads: &[StateId],
        state_updates: &[StateId],
    ) -> ValId {
        let out = self.attention(name, q, k, v, params, precision, state_reads, state_updates);
        if let Some(last) = self.nodes.last_mut() {
            last.sequence_parallel = true;
            last.sequence_partitioned = true;
            last.ulysses_meta = Some(UlyssesAttnMeta {
                global_seq_q,
                global_seq_kv,
            });
        }
        out
    }

    /// Record an explicit [`OpKind::WeightH2D`] transfer into a staging/ring slot.
    pub fn weight_h2d(
        &mut self,
        name: impl Into<String>,
        weight: WeightRef,
        slot: SlotId,
    ) -> NodeId {
        let block = self.current_block();
        let node_id = NodeId(self.nodes.len() as u32);
        let precision = PrecisionReq::for_weight_encoding(weight.encoding);
        let _ = self.push_op(
            name,
            OpKind::WeightH2D {
                weight,
                slot,
                block,
            },
            Vec::new(),
            Vec::new(),
            precision,
            &[],
            &[],
        );
        node_id
    }

    /// Finalize and validate the recorded [`OpGraph`], computing its canonical [`GraphFingerprint`].
    pub fn finish(mut self) -> Result<OpGraph, GraphError> {
        if !self.open_blocks.is_empty() {
            let unclosed: Vec<BlockId> = self.open_blocks.iter().map(|b| b.id).collect();
            return Err(GraphError::UnclosedBlocks(unclosed));
        }
        if !self.errors.is_empty() {
            let count = self.errors.len();
            let summary = self.errors.join("; ");
            return Err(GraphError::DeferredErrors { count, summary });
        }

        // Sort blocks by BlockId for deterministic canonical order.
        self.blocks.sort_by_key(|b| b.id);

        // `#5259` MF3: weights staged dynamically via explicit `OpKind::WeightH2D` are owned by
        // their staging slot, never double-counted as pinned non-block weights.
        let explicitly_staged_keys: BTreeSet<(String, String)> = self
            .nodes
            .iter()
            .filter_map(|n| match &n.op {
                OpKind::WeightH2D { weight, .. } => Some(weight.scoped_cache_key()),
                _ => None,
            })
            .collect();
        self.pinned_weights
            .retain(|k, _| !explicitly_staged_keys.contains(k));

        let pinned_weights: Vec<WeightRef> = self.pinned_weights.into_values().collect();
        let mut pinned_weight_bytes: u64 = 0;
        for w in &pinned_weights {
            pinned_weight_bytes = pinned_weight_bytes.saturating_add(w.bytes);
        }

        let is_stripeable = self.nodes.iter().all(|n| n.op.is_stripeable());

        let mut graph = OpGraph {
            values: self.values,
            inputs: self.inputs,
            in_place: BTreeSet::new(),
            unwritten: BTreeSet::new(),
            growing: BTreeMap::new(),
            outputs: self.outputs,
            leaving: BTreeSet::new(),
            travels: BTreeMap::new(),
            beside: 0,
            states: self.states,
            nodes: self.nodes,
            blocks: self.blocks,
            pinned_weights,
            pinned_weight_bytes,
            is_stripeable,
            ulysses_rank: self.ulysses_rank,
            fingerprint: GraphFingerprint([0; 4]),
        };
        graph.fingerprint = graph.compute_fingerprint();
        Ok(graph)
    }
}
