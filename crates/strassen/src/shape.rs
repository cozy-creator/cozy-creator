//! Tensor shapes and axis order (`strassen::shape`).

#![forbid(unsafe_code)]

use std::fmt;
use std::ops::{Deref, Index};

use serde::ser::SerializeSeq;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::{DType, Error, Result};

/// Maximum supported tensor rank for inline stack-allocated [`DimVec`] shapes and strides.
pub const MAX_NDIM: usize = 6;

/// Compact inline shape / stride vector (up to 6D, zero heap allocations, zero external deps).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct DimVec {
    dims: [usize; MAX_NDIM],
    ndim: u8,
}

impl DimVec {
    /// Construct an empty (0-D scalar) shape.
    #[inline]
    pub const fn new() -> Self {
        Self {
            dims: [0; MAX_NDIM],
            ndim: 0,
        }
    }

    /// Construct from a slice, rejecting rank > [`MAX_NDIM`].
    pub fn from_slice(slice: &[usize]) -> Result<Self> {
        if slice.len() > MAX_NDIM {
            return Err(Error::Config(format!(
                "tensor rank {} exceeds maximum supported rank {MAX_NDIM}",
                slice.len()
            )));
        }
        let mut dims = [0usize; MAX_NDIM];
        dims[..slice.len()].copy_from_slice(slice);
        Ok(Self {
            dims,
            ndim: slice.len() as u8,
        })
    }

    /// Number of axes (rank).
    #[inline]
    pub const fn len(&self) -> usize {
        self.ndim as usize
    }

    /// True if rank is 0 (scalar).
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.ndim == 0
    }

    /// Active dimension slice.
    #[inline]
    pub fn as_slice(&self) -> &[usize] {
        &self.dims[..self.ndim as usize]
    }

    /// Mutable active dimension slice.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [usize] {
        let n = self.ndim as usize;
        &mut self.dims[..n]
    }

    /// Append one dimension, failing if already at [`MAX_NDIM`].
    pub fn push(&mut self, value: usize) -> Result<()> {
        let n = self.ndim as usize;
        if n >= MAX_NDIM {
            return Err(Error::Config(format!(
                "cannot push dimension onto rank-{MAX_NDIM} DimVec"
            )));
        }
        self.dims[n] = value;
        self.ndim += 1;
        Ok(())
    }

    /// Insert one dimension at `index`, shifting right.
    pub fn insert(&mut self, index: usize, value: usize) -> Result<()> {
        let n = self.ndim as usize;
        if n >= MAX_NDIM {
            return Err(Error::Config(format!(
                "cannot insert dimension into rank-{MAX_NDIM} DimVec"
            )));
        }
        if index > n {
            return Err(Error::Config(format!(
                "insert index {index} out of bounds for rank-{n} DimVec"
            )));
        }
        for i in (index..n).rev() {
            self.dims[i + 1] = self.dims[i];
        }
        self.dims[index] = value;
        self.ndim += 1;
        Ok(())
    }

    /// Remove and return the dimension at `index`, shifting left.
    pub fn remove(&mut self, index: usize) -> Result<usize> {
        let n = self.ndim as usize;
        if index >= n {
            return Err(Error::Config(format!(
                "remove index {index} out of bounds for rank-{n} DimVec"
            )));
        }
        let removed = self.dims[index];
        for i in index..(n - 1) {
            self.dims[i] = self.dims[i + 1];
        }
        self.dims[n - 1] = 0;
        self.ndim -= 1;
        Ok(removed)
    }

    /// Checked total element product (`1` for scalar `[]`).
    pub fn numel(&self) -> Result<usize> {
        let mut total: usize = 1;
        for &d in self.as_slice() {
            total = total.checked_mul(d).ok_or_else(|| {
                Error::Config(format!(
                    "shape {:?} overflows usize element count",
                    self.as_slice()
                ))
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
                self.as_slice()
            ))
        })
    }

    /// Convert to `Vec<u64>` (for `ExpectedTensor` / `tensorfs` interop).
    pub fn to_u64_vec(&self) -> Vec<u64> {
        self.as_slice().iter().map(|&d| d as u64).collect()
    }
}

impl Deref for DimVec {
    type Target = [usize];

    #[inline]
    fn deref(&self) -> &[usize] {
        self.as_slice()
    }
}

impl AsRef<[usize]> for DimVec {
    #[inline]
    fn as_ref(&self) -> &[usize] {
        self.as_slice()
    }
}

impl Index<usize> for DimVec {
    type Output = usize;

    #[inline]
    fn index(&self, index: usize) -> &Self::Output {
        &self.as_slice()[index]
    }
}

impl fmt::Debug for DimVec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.as_slice().iter()).finish()
    }
}

impl Serialize for DimVec {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        let mut seq = serializer.serialize_seq(Some(self.len()))?;
        for &d in self.as_slice() {
            seq.serialize_element(&d)?;
        }
        seq.end()
    }
}

impl<'de> Deserialize<'de> for DimVec {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let v = Vec::<usize>::deserialize(deserializer)?;
        Self::from_slice(&v).map_err(serde::de::Error::custom)
    }
}

/// Logical axis order of a tensor. It says nothing about whether the memory is dense.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum Layout {
    /// Generic row-major contiguous layout.
    Contiguous,
    /// 2D image/latent channel-first `[N, C, H, W]`.
    Nchw,
    /// 2D image/latent channel-last `[N, H, W, C]` (cuDNN9 / conv8 native).
    Nhwc,
    /// Attention `[B, S, H, D]` (Strassen FA2 / cuDNN9 SDPA native).
    Bshd,
    /// Attention `[B, H, S, D]`.
    Bhsd,
    /// Arbitrary non-contiguous strided view.
    Strided,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dimvec_inline_and_rank_limit() {
        let dv = DimVec::from_slice(&[1, 2, 3, 4, 5, 6]).unwrap();
        assert_eq!(dv.len(), 6);
        assert_eq!(dv.as_slice(), &[1, 2, 3, 4, 5, 6]);
        assert_eq!(dv.numel().unwrap(), 720);
        assert!(DimVec::from_slice(&[1, 2, 3, 4, 5, 6, 7]).is_err());
    }
}
