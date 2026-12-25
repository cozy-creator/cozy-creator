//! `ggml` type tags and block constants, matching the pinned `ggml-cuda` kernels.

use cozytensors::GgmlQuant;

use crate::exec::graph::WeightEncoding;
use crate::{DType, Error, Result};

/// Upstream `MATRIX_ROW_PADDING` required by `ggml-cuda` Q8_1 / MMQ activation quantization
/// and as trailing zero-padding at the end of quantized weight slabs.
pub const GGML_MATRIX_ROW_PADDING: usize = 512;

/// Elements per `block_q8_1` activation block (`QK8_1`).
pub const GGML_QK8_1: usize = 32;

/// Byte size of one `block_q8_1` (`half2 ds` + `int8_t qs[32]`).
pub const GGML_BLOCK_Q8_1_BYTES: usize = 36;

/// Byte size of one `ggml_cuda_mm_id_tile_spec` struct (`mmid.cuh`).
pub const GGML_MMID_TILE_SPEC_BYTES: usize = 16;

/// Maximum dense or MoE batch size accepted by `mmvq` (`MMVQ_MAX_BATCH_SIZE`).
pub const GGML_MMVQ_MAX_BATCH_SIZE: usize = 8;

/// Exact `enum ggml_type` discriminants locked to `llama.cpp` `b13235`
/// (`6790357d4f99d81e3ead72b4e7f64e33467d6066`, verified by compile-time `static_assert`s
/// in `crates/strassen-kernels/csrc/shims/ggml_cuda_stubs.cpp`).
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    I32 = 26,
    Bf16 = 30,
    F8E4m3 = 43,
}

impl GgmlType {
    /// Raw `enum ggml_type` discriminant passed across the C-ABI boundary.
    #[inline]
    pub const fn as_raw(self) -> i32 {
        self as i32
    }

    /// Decode a raw `enum ggml_type` discriminant.
    #[inline]
    pub const fn from_raw(raw: i32) -> Option<Self> {
        match raw {
            0 => Some(Self::F32),
            1 => Some(Self::F16),
            2 => Some(Self::Q4_0),
            3 => Some(Self::Q4_1),
            6 => Some(Self::Q5_0),
            7 => Some(Self::Q5_1),
            8 => Some(Self::Q8_0),
            9 => Some(Self::Q8_1),
            12 => Some(Self::Q4K),
            13 => Some(Self::Q5K),
            14 => Some(Self::Q6K),
            26 => Some(Self::I32),
            30 => Some(Self::Bf16),
            43 => Some(Self::F8E4m3),
            _ => None,
        }
    }

    /// The type of a weight in one of ggml's encodings.
    #[inline]
    pub const fn of(encoding: WeightEncoding) -> Option<Self> {
        Some(match encoding.ggml() {
            Some(GgmlQuant::Q8_0) => Self::Q8_0,
            Some(GgmlQuant::Q4_0) => Self::Q4_0,
            Some(GgmlQuant::Q4_1) => Self::Q4_1,
            Some(GgmlQuant::Q5_0) => Self::Q5_0,
            Some(GgmlQuant::Q5_1) => Self::Q5_1,
            Some(GgmlQuant::Q4K) => Self::Q4K,
            Some(GgmlQuant::Q5K) => Self::Q5K,
            Some(GgmlQuant::Q6K) => Self::Q6K,
            None => return None,
        })
    }

    /// Map a dense Strassen [`DType`] to its matching [`GgmlType`].
    #[inline]
    pub const fn from_dtype(dtype: DType) -> Option<Self> {
        match dtype {
            DType::F32 => Some(Self::F32),
            DType::Fp16 => Some(Self::F16),
            DType::Bf16 => Some(Self::Bf16),
            DType::I32 => Some(Self::I32),
            DType::Fp8E4m3 => Some(Self::F8E4m3),
            _ => None,
        }
    }

    /// Elements per quantization block (`ggml_blck_size`).
    #[inline]
    pub const fn block_size(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::I32 | Self::Bf16 | Self::F8E4m3 => 1,
            Self::Q4_0 | Self::Q4_1 | Self::Q5_0 | Self::Q5_1 | Self::Q8_0 | Self::Q8_1 => 32,
            Self::Q4K | Self::Q5K | Self::Q6K => 256,
        }
    }

    /// Bytes per quantization block (`ggml_type_size`).
    #[inline]
    pub const fn type_size(self) -> usize {
        match self {
            Self::F8E4m3 => 1,
            Self::F16 | Self::Bf16 => 2,
            Self::F32 | Self::I32 => 4,
            Self::Q4_0 => 18,
            Self::Q4_1 => 20,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Q8_0 => 34,
            Self::Q8_1 => 36,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
        }
    }

    /// Whether this type is a block-quantized GGUF format.
    #[inline]
    pub const fn is_quantized(self) -> bool {
        self.block_size() > 1
    }

    /// Whether fused gate/up/GLU MMQ is supported for this weight type (`!fallback`).
    #[inline]
    pub const fn is_mmq_fusion_supported(self) -> bool {
        matches!(self, Self::Q4K | Self::Q5K | Self::Q6K | Self::Q8_0)
    }

    /// Exact byte size of one contiguous row of `cols` elements.
    pub fn row_bytes(self, cols: usize) -> Result<usize> {
        let blck = self.block_size();
        if cols == 0 || !cols.is_multiple_of(blck) {
            return Err(Error::Config(format!(
                "ggml {:?}: row length {cols} must be a positive multiple of block_size {blck}",
                self
            )));
        }
        (cols / blck)
            .checked_mul(self.type_size())
            .ok_or_else(|| Error::Config(format!("ggml {:?}: row_bytes overflow for cols={cols}", self)))
    }

    /// Pad inner dimension `cols` up to `GGML_MATRIX_ROW_PADDING` (`512`) for Q8_1 / MMQ activations.
    #[inline]
    pub const fn padded_k(cols: usize) -> usize {
        cols.div_ceil(GGML_MATRIX_ROW_PADDING) * GGML_MATRIX_ROW_PADDING
    }

    /// Exact byte size of one padded `block_q8_1` activation row for `mmvq`.
    #[inline]
    pub const fn q8_1_row_bytes(cols: usize) -> usize {
        (Self::padded_k(cols) / GGML_QK8_1) * GGML_BLOCK_Q8_1_BYTES
    }

    /// Exact byte size of an MMQ `block_q8_1_mmq` activation buffer for `rows` rows of `cols`
    /// elements plus `src1_pad_bytes` from [`ggml_mmq_workspace_bytes`].
    #[inline]
    pub const fn mmq_q8_1_bytes(cols: usize, rows: usize, src1_pad_bytes: usize) -> usize {
        Self::q8_1_row_bytes(cols) * rows + src1_pad_bytes
    }

    /// Trailing zero-padding bytes recommended at the tail of packed quantized weight slabs
    /// so vectorized `ggml-cuda` loads never touch unmapped pages.
    #[inline]
    pub const fn weight_tail_bytes() -> usize {
        GGML_MATRIX_ROW_PADDING
    }
}

/// Exact `enum ggml_glu_op` discriminants (`llama.cpp` `b13235`).
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GgmlGluOp {
    Reglu = 0,
    Geglu = 1,
    Swiglu = 2,
    SwigluOai = 3,
    GegluErf = 4,
    GegluQuick = 5,
    SwigluClamp = 6,
}

/// Exact `GGML_ROPE_TYPE_*` mode bitmask values (`llama.cpp` `b13235`).
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GgmlRopeMode {
    Normal = 0,
    Neox = 2,
    MRope = 8,
    Vision = 24,
    IMRope = 40,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ggml_type_discriminants_and_block_sizes_match_llama_b13235() {
        assert_eq!(GgmlType::F32.as_raw(), 0);
        assert_eq!(GgmlType::F16.as_raw(), 1);
        assert_eq!(GgmlType::Q4_0.as_raw(), 2);
        assert_eq!(GgmlType::Q4_1.as_raw(), 3);
        assert_eq!(GgmlType::Q5_0.as_raw(), 6);
        assert_eq!(GgmlType::Q5_1.as_raw(), 7);
        assert_eq!(GgmlType::Q8_0.as_raw(), 8);
        assert_eq!(GgmlType::Q8_1.as_raw(), 9);
        assert_eq!(GgmlType::Q4K.as_raw(), 12);
        assert_eq!(GgmlType::Q5K.as_raw(), 13);
        assert_eq!(GgmlType::Q6K.as_raw(), 14);
        assert_eq!(GgmlType::I32.as_raw(), 26);
        assert_eq!(GgmlType::Bf16.as_raw(), 30);
        assert_eq!(GgmlType::F8E4m3.as_raw(), 43);

        assert_eq!(GgmlType::Q4K.row_bytes(4096).unwrap(), 16 * 144);
        assert_eq!(GgmlType::Q5K.row_bytes(4096).unwrap(), 16 * 176);
        assert_eq!(GgmlType::Q6K.row_bytes(4096).unwrap(), 16 * 210);
        assert_eq!(GgmlType::Q8_0.row_bytes(4096).unwrap(), 128 * 34);
        assert!(GgmlType::Q4K.row_bytes(300).is_err());
        assert!(GgmlType::Q4K.row_bytes(0).is_err());

        assert_eq!(GgmlType::padded_k(1), 512);
        assert_eq!(GgmlType::padded_k(512), 512);
        assert_eq!(GgmlType::padded_k(513), 1024);
        assert_eq!(GgmlType::q8_1_row_bytes(512), 16 * 36);
        assert_eq!(GgmlType::weight_tail_bytes(), 512);

        for raw in [0, 1, 2, 3, 6, 7, 8, 9, 12, 13, 14, 26, 30, 43] {
            let t = GgmlType::from_raw(raw).expect("known ggml_type");
            assert_eq!(t.as_raw(), raw);
        }
        assert!(GgmlType::from_raw(4).is_none());
        assert!(GgmlType::from_raw(44).is_none());
    }
}
