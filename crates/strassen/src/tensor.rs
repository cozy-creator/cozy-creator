//! Ergonomic PyTorch-like tensor metadata & zero-copy device view wrappers (`strassen::tensor`).
//!
//! Provides [`DType`], [`Shape`], [`TensorView`], and (under `--features cuda`) [`DeviceTensor`]
//! over `DeviceBuf` and `varena::Region` stable virtual addresses, supporting zero-copy
//! `.narrow()`, `.view()`, `.chunk()`, and `.byte_len()` without any `unsafe` code.

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::diffusion::bf16_bits_to_f32;
use crate::{Error, Result};

/// Summary statistics over a denoised latent or activation tensor.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LatentStats {
    pub elements: usize,
    pub min: f32,
    pub max: f32,
    pub mean: f64,
    pub l2_norm: f64,
    pub non_finite: usize,
}

/// Compute summary statistics over raw little-endian BF16 bytes, also returning widened `f32` values.
pub fn summarize_bf16_latent(raw: &[u8]) -> (Vec<f32>, LatentStats) {
    let n = raw.len() / 2;
    let mut values = Vec::with_capacity(n);
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    let mut sum = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    let mut non_finite = 0usize;

    for &[lo, hi] in raw.as_chunks::<2>().0 {
        let bits = u16::from_le_bytes([lo, hi]);
        let v = bf16_bits_to_f32(bits);
        values.push(v);
        if v.is_finite() {
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
            let vf = f64::from(v);
            sum += vf;
            sum_sq += vf * vf;
        } else {
            non_finite += 1;
        }
    }
    let finite_count = n.saturating_sub(non_finite);
    let stats = LatentStats {
        elements: n,
        min: if finite_count > 0 { min_v } else { 0.0 },
        max: if finite_count > 0 { max_v } else { 0.0 },
        mean: if finite_count > 0 {
            sum / (finite_count as f64)
        } else {
            0.0
        },
        l2_norm: sum_sq.sqrt(),
        non_finite,
    };
    (values, stats)
}

/// Read Linux process peak resident set size (`VmHWM`) in bytes from `/proc/self/status`.
/// Returns `0` on non-Linux targets or if `/proc/self/status` is unavailable.
pub fn read_peak_host_rss_bytes() -> u64 {
    #[cfg(target_os = "linux")]
    {
        if let Ok(text) = std::fs::read_to_string("/proc/self/status") {
            for line in text.lines() {
                if let Some(rest) = line.strip_prefix("VmHWM:") {
                    let kib_str = rest.split_whitespace().next().unwrap_or("0");
                    if let Ok(kib) = kib_str.parse::<u64>() {
                        return kib.saturating_mul(1024);
                    }
                }
            }
        }
        0
    }
    #[cfg(not(target_os = "linux"))]
    {
        0
    }
}

/// Scalar element data type supported by Strassen tensors and CUDA kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum DType {
    Bf16,
    Fp16,
    F32,
    I8,
    U8,
    Fp8E4m3,
    I32,
    I64,
}

impl DType {
    /// Exact element width in bytes.
    #[inline]
    pub const fn byte_size(self) -> usize {
        match self {
            Self::I8 | Self::U8 | Self::Fp8E4m3 => 1,
            Self::Bf16 | Self::Fp16 => 2,
            Self::F32 | Self::I32 => 4,
            Self::I64 => 8,
        }
    }

    /// Canonical short name (`"bf16"`, `"f32"`, `"i8"`, ...).
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Fp16 => "fp16",
            Self::F32 => "f32",
            Self::I8 => "i8",
            Self::U8 => "u8",
            Self::Fp8E4m3 => "fp8_e4m3",
            Self::I32 => "i32",
            Self::I64 => "i64",
        }
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Contiguous row-major tensor shape (e.g. `[batch, seq, dim]` or `[n, c, h, w]`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Shape {
    dims: Vec<usize>,
}

impl Shape {
    /// Construct a new shape from dimensions.
    pub fn new(dims: impl Into<Vec<usize>>) -> Self {
        Self { dims: dims.into() }
    }

    /// Raw dimension slice.
    #[inline]
    pub fn dims(&self) -> &[usize] {
        &self.dims
    }

    /// Number of axes (rank).
    #[inline]
    pub fn rank(&self) -> usize {
        self.dims.len()
    }

    /// Dimension size along `dim`.
    pub fn dim(&self, dim: usize) -> Result<usize> {
        self.dims.get(dim).copied().ok_or_else(|| {
            Error::Config(format!(
                "axis {dim} out of bounds for rank-{} shape {:?}",
                self.dims.len(),
                self.dims
            ))
        })
    }

    /// Checked total element count across all axes (`1` for scalar `[]`).
    pub fn numel(&self) -> Result<usize> {
        let mut total: usize = 1;
        for &d in &self.dims {
            total = total.checked_mul(d).ok_or_else(|| {
                Error::Config(format!("shape {:?} overflows usize element count", self.dims))
            })?;
        }
        Ok(total)
    }

    /// Checked contiguous byte length for `dtype`.
    pub fn byte_len(&self, dtype: DType) -> Result<usize> {
        let n = self.numel()?;
        n.checked_mul(dtype.byte_size()).ok_or_else(|| {
            Error::Config(format!(
                "shape {:?} with dtype {dtype} overflows usize byte length",
                self.dims
            ))
        })
    }

    /// Row-major element stride along `dim`.
    pub fn stride(&self, dim: usize) -> Result<usize> {
        if dim >= self.dims.len() {
            return Err(Error::Config(format!(
                "axis {dim} out of bounds for rank-{} shape {:?}",
                self.dims.len(),
                self.dims
            )));
        }
        let mut s: usize = 1;
        for &d in &self.dims[dim + 1..] {
            s = s.checked_mul(d).ok_or_else(|| {
                Error::Config(format!("stride overflow for shape {:?}", self.dims))
            })?;
        }
        Ok(s)
    }
}

impl From<Vec<usize>> for Shape {
    fn from(dims: Vec<usize>) -> Self {
        Self { dims }
    }
}

impl<const N: usize> From<[usize; N]> for Shape {
    fn from(dims: [usize; N]) -> Self {
        Self {
            dims: dims.to_vec(),
        }
    }
}

impl From<&[usize]> for Shape {
    fn from(dims: &[usize]) -> Self {
        Self {
            dims: dims.to_vec(),
        }
    }
}

/// Non-owning zero-copy descriptor over a contiguous GPU device virtual address (`u64`)
/// backed by a [`crate::cuda_ffi::DeviceBuf`] or a pinned `varena::Region`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorView {
    ptr: u64,
    dtype: DType,
    shape: Shape,
    byte_len: usize,
}

impl TensorView {
    /// Construct a validated contiguous tensor view starting at device virtual address `ptr`.
    pub fn new(ptr: u64, dtype: DType, shape: impl Into<Shape>) -> Result<Self> {
        let shape = shape.into();
        let byte_len = shape.byte_len(dtype)?;
        if byte_len > 0 && ptr == 0 {
            return Err(Error::Config(format!(
                "non-empty TensorView ({shape:?}, {dtype}) cannot have a null device pointer"
            )));
        }
        Ok(Self {
            ptr,
            dtype,
            shape,
            byte_len,
        })
    }

    /// Base device virtual address (`CUdeviceptr`).
    #[inline]
    pub fn ptr(&self) -> u64 {
        self.ptr
    }

    /// Scalar element type.
    #[inline]
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Contiguous shape.
    #[inline]
    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    /// Raw dimension slice.
    #[inline]
    pub fn dims(&self) -> &[usize] {
        self.shape.dims()
    }

    /// Total element count.
    #[inline]
    pub fn numel(&self) -> usize {
        self.byte_len / self.dtype.byte_size()
    }

    /// Exact contiguous byte length (`numel * dtype.byte_size()`).
    #[inline]
    pub fn byte_len(&self) -> usize {
        self.byte_len
    }

    /// Zero-copy reshape validating exact element count preservation.
    pub fn view(&self, new_shape: impl Into<Shape>) -> Result<Self> {
        let new_shape = new_shape.into();
        let new_bytes = new_shape.byte_len(self.dtype)?;
        if new_bytes != self.byte_len {
            return Err(Error::Config(format!(
                "cannot view {:?} ({} elems) as {:?} ({} elems)",
                self.shape.dims(),
                self.numel(),
                new_shape.dims(),
                new_bytes / self.dtype.byte_size()
            )));
        }
        Ok(Self {
            ptr: self.ptr,
            dtype: self.dtype,
            shape: new_shape,
            byte_len: new_bytes,
        })
    }

    /// Zero-copy contiguous slice along axis `dim` (`start..start + length`).
    ///
    /// Preserves contiguous row-major storage, so either `dim == 0` or every outer axis
    /// `0..dim` must have size `1`.
    pub fn narrow(&self, dim: usize, start: usize, length: usize) -> Result<Self> {
        let axis_len = self.shape.dim(dim)?;
        let end = start.checked_add(length).ok_or_else(|| {
            Error::Config(format!(
                "narrow overflow on axis {dim}: start={start}, length={length}"
            ))
        })?;
        if end > axis_len {
            return Err(Error::Config(format!(
                "narrow [{start}..{end}) exceeds axis {dim} length {axis_len} for shape {:?}",
                self.shape.dims()
            )));
        }
        if self.shape.dims()[..dim].iter().any(|&d| d != 1) && length != axis_len {
            return Err(Error::Config(format!(
                "narrow on axis {dim} of {:?} would be non-contiguous (outer dims must be 1)",
                self.shape.dims()
            )));
        }
        let stride_elems = self.shape.stride(dim)?;
        let byte_offset = start
            .checked_mul(stride_elems)
            .and_then(|e| e.checked_mul(self.dtype.byte_size()))
            .ok_or_else(|| Error::Config("narrow byte offset overflow".into()))?;
        let mut new_dims = self.shape.dims().to_vec();
        new_dims[dim] = length;
        let new_shape = Shape::new(new_dims);
        let new_bytes = new_shape.byte_len(self.dtype)?;
        let new_ptr = if new_bytes == 0 {
            self.ptr
        } else {
            self.ptr
                .checked_add(byte_offset as u64)
                .ok_or_else(|| Error::Config("narrow device pointer overflow".into()))?
        };
        Ok(Self {
            ptr: new_ptr,
            dtype: self.dtype,
            shape: new_shape,
            byte_len: new_bytes,
        })
    }

    /// Split into `chunks` contiguous zero-copy views along `dim` (PyTorch `tensor.chunk`).
    /// The final chunk may be smaller if `dim` is not evenly divisible by `chunks`.
    pub fn chunk(&self, chunks: usize, dim: usize) -> Result<Vec<Self>> {
        if chunks == 0 {
            return Err(Error::Config("chunk count must be >= 1".into()));
        }
        let axis_len = self.shape.dim(dim)?;
        if axis_len == 0 {
            return Ok(Vec::new());
        }
        let chunk_size = axis_len.div_ceil(chunks);
        let mut out = Vec::with_capacity(chunks);
        let mut offset = 0usize;
        while offset < axis_len {
            let len = (axis_len - offset).min(chunk_size);
            out.push(self.narrow(dim, offset, len)?);
            offset += len;
        }
        Ok(out)
    }
}

/// Owned GPU tensor backed by a [`crate::cuda_ffi::DeviceBuf`] with checked shape & dtype.
#[cfg(feature = "cuda")]
pub struct DeviceTensor {
    buf: crate::cuda_ffi::DeviceBuf,
    dtype: DType,
    shape: Shape,
    byte_len: usize,
}

#[cfg(feature = "cuda")]
impl DeviceTensor {
    /// Allocate a new GPU tensor on `runtime` sized for `(dtype, shape)`.
    pub fn alloc(
        runtime: &crate::cuda_ffi::CudaBlockGraphRuntime,
        dtype: DType,
        shape: impl Into<Shape>,
    ) -> Result<Self> {
        let shape = shape.into();
        let byte_len = shape.byte_len(dtype)?;
        let buf = runtime.alloc_buf(byte_len.max(1))?;
        Ok(Self {
            buf,
            dtype,
            shape,
            byte_len,
        })
    }

    /// Wrap an existing [`crate::cuda_ffi::DeviceBuf`], validating capacity >= `shape.byte_len(dtype)`.
    pub fn from_buf(
        buf: crate::cuda_ffi::DeviceBuf,
        dtype: DType,
        shape: impl Into<Shape>,
    ) -> Result<Self> {
        let shape = shape.into();
        let byte_len = shape.byte_len(dtype)?;
        if buf.bytes() < byte_len {
            return Err(Error::Config(format!(
                "DeviceBuf capacity ({} B) is smaller than tensor {:?} {dtype} ({byte_len} B)",
                buf.bytes(),
                shape.dims()
            )));
        }
        Ok(Self {
            buf,
            dtype,
            shape,
            byte_len,
        })
    }

    /// Create a zero-copy [`TensorView`] inside a `varena::Region` at `byte_offset`.
    pub fn view_in_region(
        region: &varena::Region,
        byte_offset: usize,
        dtype: DType,
        shape: impl Into<Shape>,
    ) -> Result<TensorView> {
        let shape = shape.into();
        let byte_len = shape.byte_len(dtype)?;
        let end = byte_offset
            .checked_add(byte_len)
            .ok_or_else(|| Error::Config("region tensor offset overflow".into()))?;
        if end > region.len() {
            return Err(Error::Config(format!(
                "tensor {:?} {dtype} at [{byte_offset}..{end}) exceeds varena::Region size {}",
                shape.dims(),
                region.len()
            )));
        }
        let ptr = region
            .ptr()
            .checked_add(byte_offset as u64)
            .ok_or_else(|| Error::Config("varena::Region VA overflow".into()))?;
        TensorView::new(ptr, dtype, shape)
    }

    /// Borrow as a zero-copy [`TensorView`].
    #[inline]
    pub fn as_view(&self) -> TensorView {
        TensorView {
            ptr: self.buf.ptr(),
            dtype: self.dtype,
            shape: self.shape.clone(),
            byte_len: self.byte_len,
        }
    }

    /// Underlying [`crate::cuda_ffi::DeviceBuf`].
    #[inline]
    pub fn buf(&self) -> &crate::cuda_ffi::DeviceBuf {
        &self.buf
    }

    /// Base device virtual address (`CUdeviceptr`).
    #[inline]
    pub fn ptr(&self) -> u64 {
        self.buf.ptr()
    }

    /// Element [`DType`].
    #[inline]
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Tensor [`Shape`].
    #[inline]
    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    /// Contiguous byte length.
    #[inline]
    pub fn byte_len(&self) -> usize {
        self.byte_len
    }

    /// Zero-copy narrow view along `dim`.
    pub fn narrow(&self, dim: usize, start: usize, length: usize) -> Result<TensorView> {
        self.as_view().narrow(dim, start, length)
    }

    /// Zero-copy reshaped view.
    pub fn view(&self, new_shape: impl Into<Shape>) -> Result<TensorView> {
        self.as_view().view(new_shape)
    }

    /// Zero-copy chunk views along `dim`.
    pub fn chunk(&self, chunks: usize, dim: usize) -> Result<Vec<TensorView>> {
        self.as_view().chunk(chunks, dim)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tensor_view_narrow_view_chunk_zero_copy() {
        let base = 0x1000_0000_u64;
        let tv = TensorView::new(base, DType::Bf16, [1, 8, 128]).unwrap();
        assert_eq!(tv.numel(), 1024);
        assert_eq!(tv.byte_len(), 2048);

        let reshaped = tv.view([8, 128]).unwrap();
        assert_eq!(reshaped.ptr(), base);
        assert_eq!(reshaped.dims(), &[8, 128]);

        let narrowed = reshaped.narrow(0, 2, 3).unwrap();
        assert_eq!(narrowed.ptr(), base + (2 * 128 * 2) as u64);
        assert_eq!(narrowed.dims(), &[3, 128]);
        assert_eq!(narrowed.byte_len(), 3 * 128 * 2);

        // Axis 1 narrow is valid when outer axis 0 has size 1.
        let inner = tv.narrow(1, 3, 2).unwrap();
        assert_eq!(inner.ptr(), base + (3 * 128 * 2) as u64);
        assert_eq!(inner.dims(), &[1, 2, 128]);

        // Axis 1 narrow on [8, 128] would be strided/non-contiguous and must be rejected.
        assert!(reshaped.narrow(1, 0, 64).is_err());

        // Chunking 8 rows into 3 chunks produces 3 + 3 + 2 contiguous slices.
        let chunks = reshaped.chunk(3, 0).unwrap();
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0].dims(), &[3, 128]);
        assert_eq!(chunks[0].ptr(), base);
        assert_eq!(chunks[1].dims(), &[3, 128]);
        assert_eq!(chunks[1].ptr(), base + (3 * 128 * 2) as u64);
        assert_eq!(chunks[2].dims(), &[2, 128]);
        assert_eq!(chunks[2].ptr(), base + (6 * 128 * 2) as u64);
    }

    #[test]
    fn tensor_view_rejects_null_and_mismatched_reshape() {
        assert!(TensorView::new(0, DType::Bf16, [4, 4]).is_err());
        let tv = TensorView::new(0x4000, DType::F32, [4, 4]).unwrap();
        assert!(tv.view([3, 5]).is_err());
        assert!(tv.narrow(0, 3, 2).is_err());
        assert!(tv.chunk(0, 0).is_err());
    }
}
