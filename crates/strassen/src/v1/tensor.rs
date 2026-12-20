//! Safe, zero-unsafe PyTorch-familiar tensor handle & O(1) zero-copy views (`strassen::v1::tensor`).
//!
//! No raw device pointers are exposed anywhere in this module. Scratch tensors carry a
//! monotonic allocation epoch tied to their owning [`crate::v1::ctx::ScratchArena`] so
//! escaping a lexical `Scope` fails loudly and deterministically on CPU.

#![forbid(unsafe_code)]

use std::fmt;
use std::hash::{Hash, Hasher};
use std::ops::{Deref, Index, Range};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use serde::ser::SerializeSeq;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

#[cfg(feature = "cuda")]
use crate::cuda_ffi::DeviceBuf;
pub use crate::raw_tensor::DType;
use crate::v1::ctx::{ScratchEpochTracker, StepCtx};
#[cfg(any(feature = "cuda", feature = "metal"))]
use crate::v1::engine::Engine;
use crate::{Error, Result};
#[cfg(feature = "metal")]
use varena::metal::MetalBufferHandle;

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

    /// Compute standard contiguous row-major element strides for this shape.
    pub fn contiguous_strides(&self) -> Result<Self> {
        let n = self.len();
        let mut out = Self {
            dims: [0; MAX_NDIM],
            ndim: self.ndim,
        };
        if n == 0 {
            return Ok(out);
        }
        let mut stride: usize = 1;
        for i in (0..n).rev() {
            out.dims[i] = stride;
            stride = stride.checked_mul(self.dims[i]).ok_or_else(|| {
                Error::Config(format!("stride overflow for shape {:?}", self.as_slice()))
            })?;
        }
        Ok(out)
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

/// Conversion into a validated non-negative tensor [`DimVec`] shape.
pub trait IntoShape {
    fn into_shape(self) -> Result<DimVec>;
}

impl IntoShape for DimVec {
    #[inline]
    fn into_shape(self) -> Result<DimVec> {
        Ok(self)
    }
}

impl IntoShape for &DimVec {
    #[inline]
    fn into_shape(self) -> Result<DimVec> {
        Ok(*self)
    }
}

impl<const N: usize> IntoShape for [usize; N] {
    #[inline]
    fn into_shape(self) -> Result<DimVec> {
        DimVec::from_slice(&self)
    }
}

impl IntoShape for &[usize] {
    #[inline]
    fn into_shape(self) -> Result<DimVec> {
        DimVec::from_slice(self)
    }
}

impl IntoShape for Vec<usize> {
    #[inline]
    fn into_shape(self) -> Result<DimVec> {
        DimVec::from_slice(&self)
    }
}

impl IntoShape for &Vec<usize> {
    #[inline]
    fn into_shape(self) -> Result<DimVec> {
        DimVec::from_slice(self)
    }
}

/// One target axis in [`Tensor::view`]: either an exact size or `-1` (inferred).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ViewDim {
    Exact(usize),
    Infer,
}

/// Compact view-shape specification (supports `-1` dimension inference via `isize` inputs
/// as well as exact `usize` arrays).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ViewShape {
    dims: [ViewDim; MAX_NDIM],
    ndim: u8,
}

impl ViewShape {
    fn from_exact(shape: DimVec) -> Self {
        let mut dims = [ViewDim::Exact(0); MAX_NDIM];
        for (dst, &src) in dims.iter_mut().zip(shape.as_slice().iter()) {
            *dst = ViewDim::Exact(src);
        }
        Self {
            dims,
            ndim: shape.ndim,
        }
    }

    fn from_i64(slice: &[i64]) -> Result<Self> {
        if slice.len() > MAX_NDIM {
            return Err(Error::Config(format!(
                "view rank {} exceeds maximum supported rank {MAX_NDIM}",
                slice.len()
            )));
        }
        let mut dims = [ViewDim::Exact(0); MAX_NDIM];
        for (i, &d) in slice.iter().enumerate() {
            dims[i] = if d == -1 {
                ViewDim::Infer
            } else if d >= 0 {
                ViewDim::Exact(d as usize)
            } else {
                return Err(Error::Config(format!(
                    "invalid view dimension {d} at axis {i} (only -1 or >= 0 allowed)"
                )));
            };
        }
        Ok(Self {
            dims,
            ndim: slice.len() as u8,
        })
    }

    fn from_i32(slice: &[i32]) -> Result<Self> {
        if slice.len() > MAX_NDIM {
            return Err(Error::Config(format!(
                "view rank {} exceeds maximum supported rank {MAX_NDIM}",
                slice.len()
            )));
        }
        let mut dims = [ViewDim::Exact(0); MAX_NDIM];
        for (i, &d) in slice.iter().enumerate() {
            dims[i] = if d == -1 {
                ViewDim::Infer
            } else if d >= 0 {
                ViewDim::Exact(d as usize)
            } else {
                return Err(Error::Config(format!(
                    "invalid view dimension {d} at axis {i} (only -1 or >= 0 allowed)"
                )));
            };
        }
        Ok(Self {
            dims,
            ndim: slice.len() as u8,
        })
    }

    fn from_signed(slice: &[isize]) -> Result<Self> {
        if slice.len() > MAX_NDIM {
            return Err(Error::Config(format!(
                "view rank {} exceeds maximum supported rank {MAX_NDIM}",
                slice.len()
            )));
        }
        let mut dims = [ViewDim::Exact(0); MAX_NDIM];
        for (i, &d) in slice.iter().enumerate() {
            dims[i] = if d == -1 {
                ViewDim::Infer
            } else if d >= 0 {
                ViewDim::Exact(d as usize)
            } else {
                return Err(Error::Config(format!(
                    "invalid view dimension {d} at axis {i} (only -1 or >= 0 allowed)"
                )));
            };
        }
        Ok(Self {
            dims,
            ndim: slice.len() as u8,
        })
    }

    /// Resolve any single `ViewDim::Infer` (`-1`) axis against `numel`.
    pub fn resolve(self, numel: usize) -> Result<DimVec> {
        let n = self.ndim as usize;
        let mut infer_idx: Option<usize> = None;
        let mut known_prod: usize = 1;
        let mut out = DimVec {
            dims: [0; MAX_NDIM],
            ndim: self.ndim,
        };
        for i in 0..n {
            match self.dims[i] {
                ViewDim::Exact(d) => {
                    out.dims[i] = d;
                    known_prod = known_prod
                        .checked_mul(d)
                        .ok_or_else(|| Error::Config("view shape element count overflow".into()))?;
                }
                ViewDim::Infer => {
                    if infer_idx.is_some() {
                        return Err(Error::Config(
                            "view shape may contain at most one inferred (-1) dimension".into(),
                        ));
                    }
                    infer_idx = Some(i);
                }
            }
        }
        if let Some(idx) = infer_idx {
            if known_prod == 0 {
                return Err(Error::Config(
                    "cannot infer (-1) dimension when another dimension is 0".into(),
                ));
            }
            if !numel.is_multiple_of(known_prod) {
                return Err(Error::Config(format!(
                    "cannot infer (-1) dimension: numel {numel} is not divisible by {known_prod}"
                )));
            }
            out.dims[idx] = numel / known_prod;
        } else if known_prod != numel {
            return Err(Error::Config(format!(
                "cannot view tensor with {numel} elements as {:?} ({known_prod} elements)",
                out.as_slice()
            )));
        }
        Ok(out)
    }
}

/// Conversion into a [`ViewShape`] accepted by [`Tensor::view`].
///
/// Implemented for both `usize` shapes (exact sizes, e.g. `[1, s, heads, head_dim]`) and
/// `isize` shapes (supporting `-1` dimension inference, e.g. `[batch, -1, 128]`).
pub trait IntoViewShape {
    fn into_view_shape(self) -> Result<ViewShape>;
}

impl IntoViewShape for ViewShape {
    #[inline]
    fn into_view_shape(self) -> Result<ViewShape> {
        Ok(self)
    }
}

impl IntoViewShape for DimVec {
    #[inline]
    fn into_view_shape(self) -> Result<ViewShape> {
        Ok(ViewShape::from_exact(self))
    }
}

impl IntoViewShape for &DimVec {
    #[inline]
    fn into_view_shape(self) -> Result<ViewShape> {
        Ok(ViewShape::from_exact(*self))
    }
}

impl<const N: usize> IntoViewShape for [usize; N] {
    #[inline]
    fn into_view_shape(self) -> Result<ViewShape> {
        Ok(ViewShape::from_exact(DimVec::from_slice(&self)?))
    }
}

impl IntoViewShape for &[usize] {
    #[inline]
    fn into_view_shape(self) -> Result<ViewShape> {
        Ok(ViewShape::from_exact(DimVec::from_slice(self)?))
    }
}

impl IntoViewShape for Vec<usize> {
    #[inline]
    fn into_view_shape(self) -> Result<ViewShape> {
        Ok(ViewShape::from_exact(DimVec::from_slice(&self)?))
    }
}

impl<const N: usize> IntoViewShape for [isize; N] {
    #[inline]
    fn into_view_shape(self) -> Result<ViewShape> {
        ViewShape::from_signed(&self)
    }
}

impl IntoViewShape for &[isize] {
    #[inline]
    fn into_view_shape(self) -> Result<ViewShape> {
        ViewShape::from_signed(self)
    }
}

impl IntoViewShape for Vec<isize> {
    #[inline]
    fn into_view_shape(self) -> Result<ViewShape> {
        ViewShape::from_signed(&self)
    }
}

impl<const N: usize> IntoViewShape for [i32; N] {
    #[inline]
    fn into_view_shape(self) -> Result<ViewShape> {
        ViewShape::from_i32(&self)
    }
}

impl IntoViewShape for &[i32] {
    #[inline]
    fn into_view_shape(self) -> Result<ViewShape> {
        ViewShape::from_i32(self)
    }
}

impl IntoViewShape for Vec<i32> {
    #[inline]
    fn into_view_shape(self) -> Result<ViewShape> {
        ViewShape::from_i32(&self)
    }
}

impl<const N: usize> IntoViewShape for [i64; N] {
    #[inline]
    fn into_view_shape(self) -> Result<ViewShape> {
        ViewShape::from_i64(&self)
    }
}

impl IntoViewShape for &[i64] {
    #[inline]
    fn into_view_shape(self) -> Result<ViewShape> {
        ViewShape::from_i64(self)
    }
}

impl IntoViewShape for Vec<i64> {
    #[inline]
    fn into_view_shape(self) -> Result<ViewShape> {
        ViewShape::from_i64(&self)
    }
}

/// Semantic axis-order / layout tag for Strassen v1 tensors.
///
/// Note: `Layout::Nchw`, `Layout::Nhwc`, `Layout::Bshd`, and `Layout::Bhsd` describe the
/// **logical axis order** (for example after an O(1) `transpose` or `permute`) and do **not**
/// guarantee dense contiguous memory on their own. Callers requiring packed storage must also
/// check [`Tensor::is_contiguous`].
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

/// Internal backing storage owned by a [`PersistentHandle`].
///
/// Under `--features cuda`, the `Cuda` variant declares `Arc<DeviceBuf>` BEFORE `Arc<Engine>` so
/// Rust's field drop order guarantees the `DeviceBuf` (`cuMemFree_v2`) drops strictly BEFORE the
/// `Engine`'s retained CUDA primary context.
#[derive(Clone, Default)]
pub(crate) enum PersistentBacking {
    #[default]
    Empty,
    Cpu(Arc<Mutex<Vec<u8>>>),
    #[cfg(feature = "cuda")]
    Cuda(Arc<DeviceBuf>, #[allow(dead_code)] Arc<Engine>),
    #[cfg(feature = "metal")]
    Metal(Arc<MetalBufferHandle>, #[allow(dead_code)] Arc<Engine>),
}

/// Safe opaque handle to a persistent allocation (no raw pointers exposed).
pub struct PersistentHandle {
    id: u64,
    byte_len: usize,
    label: Option<String>,
    backing: PersistentBacking,
    write_version: AtomicU64,
}

impl Clone for PersistentHandle {
    fn clone(&self) -> Self {
        Self {
            id: self.id,
            byte_len: self.byte_len,
            label: self.label.clone(),
            backing: self.backing.clone(),
            write_version: AtomicU64::new(self.write_version.load(Ordering::Acquire)),
        }
    }
}

impl fmt::Debug for PersistentHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PersistentHandle")
            .field("id", &self.id)
            .field("byte_len", &self.byte_len)
            .field("label", &self.label)
            .finish()
    }
}

impl PartialEq for PersistentHandle {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id && self.byte_len == other.byte_len && self.label == other.label
    }
}

impl Eq for PersistentHandle {}

impl Hash for PersistentHandle {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.id.hash(state);
        self.byte_len.hash(state);
        self.label.hash(state);
    }
}

impl PersistentHandle {
    /// Construct a new persistent handle descriptor.
    pub fn new(id: u64, byte_len: usize, label: Option<String>) -> Self {
        Self {
            id,
            byte_len,
            label,
            backing: PersistentBacking::Empty,
            write_version: AtomicU64::new(0),
        }
    }

    pub(crate) fn with_backing(
        id: u64,
        byte_len: usize,
        label: Option<String>,
        backing: PersistentBacking,
    ) -> Self {
        Self {
            id,
            byte_len,
            label,
            backing,
            write_version: AtomicU64::new(0),
        }
    }

    #[inline]
    pub fn write_version(&self) -> u64 { self.write_version.load(Ordering::Acquire) }
    #[inline]
    pub fn bump_write_version(&self) -> u64 { self.write_version.fetch_add(1, Ordering::AcqRel) + 1 }

    pub(crate) fn cpu_buf(&self) -> Option<&Arc<Mutex<Vec<u8>>>> {
        match &self.backing {
            PersistentBacking::Cpu(b) => Some(b),
            _ => None,
        }
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn cuda_buf(&self) -> Option<&Arc<DeviceBuf>> {
        match &self.backing {
            PersistentBacking::Cuda(b, _) => Some(b),
            _ => None,
        }
    }

    #[cfg(feature = "metal")]
    pub(crate) fn metal_buf(&self) -> Option<&Arc<MetalBufferHandle>> {
        match &self.backing {
            PersistentBacking::Metal(b, _) => Some(b),
            _ => None,
        }
    }

    #[cfg(any(feature = "cuda", feature = "metal"))]
    pub(crate) fn owner_engine(&self) -> Option<&Arc<Engine>> {
        match &self.backing {
            #[cfg(feature = "cuda")]
            PersistentBacking::Cuda(_, engine) => Some(engine),
            #[cfg(feature = "metal")]
            PersistentBacking::Metal(_, engine) => Some(engine),
            _ => None,
        }
    }

    #[inline]
    pub fn id(&self) -> u64 {
        self.id
    }

    #[inline]
    pub fn byte_len(&self) -> usize {
        self.byte_len
    }

    #[inline]
    pub fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }
}

/// Safe logical slice into a weight group / packed region (no raw pointers exposed).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct WeightSlice {
    pub group: String,
    pub key: String,
    pub byte_offset: usize,
    pub byte_len: usize,
}

/// Backing storage descriptor for a [`Tensor`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum StorageRef {
    /// Bump-allocated inside a [`crate::v1::ctx::ScratchArena`] at a deterministic offset.
    Scratch {
        arena_id: u64,
        byte_offset: usize,
        byte_len: usize,
        epoch: u64,
    },
    /// Persistent device allocation owned across steps.
    Persistent(Arc<PersistentHandle>),
    /// Immutable model weight residing in a pinned or streamed weight group.
    Weight(WeightSlice),
    /// Host-resident immutable byte buffer (used for CPU tests, I/O, and reference paths).
    Host(Arc<Vec<u8>>),
}

/// Safe, typed tensor handle with O(1) zero-copy strided views and deterministic scratch-epoch
/// escape detection. No raw device pointers are exposed in the public API.
#[derive(Clone)]
pub struct Tensor {
    storage: StorageRef,
    byte_offset: usize,
    shape: DimVec,
    strides: DimVec,
    dtype: DType,
    layout: Layout,
    epoch_tracker: Option<Arc<ScratchEpochTracker>>,
    alias_group: Option<u64>,
}

impl fmt::Debug for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Tensor")
            .field("storage", &self.storage)
            .field("byte_offset", &self.byte_offset)
            .field("shape", &self.shape)
            .field("strides", &self.strides)
            .field("dtype", &self.dtype)
            .field("layout", &self.layout)
            .field("alias_group", &self.alias_group)
            .finish()
    }
}

impl Tensor {
    /// Construct a scratch-backed tensor (internal constructor used by `StepCtx`).
    pub(crate) fn from_scratch(
        arena_id: u64,
        arena_byte_offset: usize,
        byte_len: usize,
        epoch: u64,
        shape: DimVec,
        dtype: DType,
        tracker: Arc<ScratchEpochTracker>,
    ) -> Result<Self> {
        let strides = shape.contiguous_strides()?;
        Ok(Self {
            storage: StorageRef::Scratch {
                arena_id,
                byte_offset: arena_byte_offset,
                byte_len,
                epoch,
            },
            byte_offset: 0,
            shape,
            strides,
            dtype,
            layout: Layout::Contiguous,
            epoch_tracker: Some(tracker),
            alias_group: None,
        })
    }

    /// Construct a persistent-backed tensor (internal constructor used by `StepCtx`).
    pub(crate) fn from_persistent(
        handle: Arc<PersistentHandle>,
        shape: DimVec,
        dtype: DType,
    ) -> Result<Self> {
        let strides = shape.contiguous_strides()?;
        Ok(Self {
            storage: StorageRef::Persistent(handle),
            byte_offset: 0,
            shape,
            strides,
            dtype,
            layout: Layout::Contiguous,
            epoch_tracker: None,
            alias_group: None,
        })
    }

    /// Construct a weight-backed tensor handle.
    pub fn from_weight(slice: WeightSlice, shape: impl IntoShape, dtype: DType) -> Result<Self> {
        let shape = shape.into_shape()?;
        let expected_bytes = shape.byte_len(dtype)?;
        if slice.byte_len < expected_bytes {
            return Err(Error::Weights(format!(
                "weight slice {:?} ({} B) is smaller than shape {:?} {dtype} ({expected_bytes} B)",
                slice.key,
                slice.byte_len,
                shape.as_slice()
            )));
        }
        let strides = shape.contiguous_strides()?;
        Ok(Self {
            storage: StorageRef::Weight(slice),
            byte_offset: 0,
            shape,
            strides,
            dtype,
            layout: Layout::Contiguous,
            epoch_tracker: None,
            alias_group: None,
        })
    }

    /// Construct a host-backed tensor from raw little-endian bytes.
    pub fn from_host_bytes(data: Vec<u8>, shape: impl IntoShape, dtype: DType) -> Result<Self> {
        let shape = shape.into_shape()?;
        let expected_bytes = shape.byte_len(dtype)?;
        if data.len() != expected_bytes {
            return Err(Error::Config(format!(
                "host byte length {} does not match shape {:?} {dtype} ({expected_bytes} B)",
                data.len(),
                shape.as_slice()
            )));
        }
        let strides = shape.contiguous_strides()?;
        Ok(Self {
            storage: StorageRef::Host(Arc::new(data)),
            byte_offset: 0,
            shape,
            strides,
            dtype,
            layout: Layout::Contiguous,
            epoch_tracker: None,
            alias_group: None,
        })
    }

    /// Construct a host-backed BF16 tensor from raw little-endian BF16 bytes.
    pub fn from_host_bf16(data: &[u8], shape: impl IntoShape) -> Result<Self> {
        Self::from_host_bytes(data.to_vec(), shape, DType::Bf16)
    }

    /// Construct a host-backed F32 tensor from an `f32` slice.
    pub fn from_host_f32(data: &[f32], shape: impl IntoShape) -> Result<Self> {
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for &v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        Self::from_host_bytes(bytes, shape, DType::F32)
    }

    /// Tag this tensor with a semantic [`Layout`] (zero-copy metadata update).
    pub fn with_layout(mut self, layout: Layout) -> Self {
        self.layout = layout;
        self
    }

    /// Shape slice.
    #[inline]
    pub fn shape(&self) -> &[usize] {
        self.shape.as_slice()
    }

    /// Inline [`DimVec`] copy of shape.
    #[inline]
    pub fn dim_vec(&self) -> DimVec {
        self.shape
    }

    /// Element strides along each axis.
    #[inline]
    pub fn strides(&self) -> &[usize] {
        self.strides.as_slice()
    }

    /// Number of dimensions (rank).
    #[inline]
    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    /// Total number of elements (`1` for rank-0 scalars).
    #[inline]
    pub fn numel(&self) -> usize {
        self.shape.as_slice().iter().copied().product()
    }

    /// Logical byte size (`numel() * dtype().byte_size()`).
    #[inline]
    pub fn byte_len(&self) -> usize {
        self.numel() * self.dtype.byte_size()
    }

    /// Total spanned byte footprint relative to `view_byte_offset()` covering the highest
    /// addressable element of this tensor (equals `byte_len()` for contiguous tensors, and
    /// `((sum_i (shape[i] - 1) * strides[i]) + 1) * elem_bytes` for non-empty strided views).
    pub(crate) fn storage_span_bytes(&self) -> Result<usize> {
        if self.numel() == 0 {
            return Ok(0);
        }
        let mut max_elem: usize = 0;
        for (&dim, &stride) in self.shape.as_slice().iter().zip(self.strides.as_slice().iter()) {
            let term = (dim - 1)
                .checked_mul(stride)
                .ok_or_else(|| Error::Config("tensor storage span element overflow".into()))?;
            max_elem = max_elem
                .checked_add(term)
                .ok_or_else(|| Error::Config("tensor storage span element overflow".into()))?;
        }
        max_elem
            .checked_add(1)
            .and_then(|elems| elems.checked_mul(self.dtype.byte_size()))
            .ok_or_else(|| Error::Config("tensor storage span byte overflow".into()))
    }

    /// View byte offset relative to the start of `storage`.
    #[inline]
    pub fn view_byte_offset(&self) -> usize {
        self.byte_offset
    }

    /// Effective byte offset within a scratch arena (if backed by [`StorageRef::Scratch`]).
    #[inline]
    pub fn scratch_byte_offset(&self) -> Option<usize> {
        match &self.storage {
            StorageRef::Scratch { byte_offset, .. } => Some(byte_offset + self.byte_offset),
            _ => None,
        }
    }

    /// Dimension size along `axis`, supporting negative indexing (`-1` = last axis).
    pub fn dim(&self, axis: isize) -> Result<usize> {
        let idx = normalize_axis(axis, self.ndim())?;
        Ok(self.shape[idx])
    }

    /// Scalar element type.
    #[inline]
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Current layout tag.
    #[inline]
    pub fn layout(&self) -> Layout {
        self.layout
    }

    /// Backing storage descriptor.
    #[inline]
    pub fn storage(&self) -> &StorageRef {
        &self.storage
    }

    /// Virtual allocation alias group inherited across zero-copy views (`Engine::dry_run`).
    #[inline]
    pub fn alias_group(&self) -> Option<u64> { self.alias_group }
    #[inline]
    pub(crate) fn with_alias_group(mut self, alias_group: Option<u64>) -> Self { self.alias_group = alias_group; self }
    #[inline]
    pub(crate) fn scratch_epoch(&self) -> Option<u64> {
        match &self.storage { StorageRef::Scratch { epoch, .. } => Some(*epoch), _ => None }
    }

    #[inline]
    pub fn effective_byte_offset(&self) -> usize {
        match &self.storage {
            StorageRef::Scratch { byte_offset, .. } => byte_offset + self.byte_offset,
            StorageRef::Weight(s) => s.byte_offset + self.byte_offset,
            StorageRef::Persistent(_) | StorageRef::Host(_) => self.byte_offset,
        }
    }

    pub fn storage_id(&self) -> u64 {
        let mix = |mut h: u64, b: &[u8]| { for &x in b { h = (h ^ u64::from(x)).wrapping_mul(0x0000_0100_0000_01b3); } h };
        let h = 0xcbf2_9ce4_8422_2325u64;
        match &self.storage {
            StorageRef::Persistent(p) => mix(mix(h, &[1]), &p.id().to_le_bytes()),
            StorageRef::Scratch { arena_id, epoch, .. } => mix(mix(mix(h, &[2]), &arena_id.to_le_bytes()), &epoch.to_le_bytes()),
            StorageRef::Weight(s) => mix(mix(mix(mix(h, &[3]), s.group.as_bytes()), &[0xff]), s.key.as_bytes()),
            StorageRef::Host(b) => mix(mix(h, &[4]), &(Arc::as_ptr(b) as usize as u64).to_le_bytes()),
        }
    }

    #[inline]
    fn scratch_byte_range(&self, base: usize) -> (usize, usize) {
        let s = base + self.byte_offset;
        (s, s.saturating_add(self.storage_span_bytes().unwrap_or(self.byte_len()).max(1)))
    }

    pub fn write_version(&self) -> u64 {
        match &self.storage {
            StorageRef::Persistent(p) => p.write_version(),
            StorageRef::Scratch { byte_offset, .. } => {
                let (s, e) = self.scratch_byte_range(*byte_offset);
                self.epoch_tracker.as_ref().map_or(0, |t| t.write_version_for_range(s, e))
            }
            StorageRef::Weight(_) | StorageRef::Host(_) => 0,
        }
    }

    pub fn bump_write_version(&self) -> u64 {
        match &self.storage {
            StorageRef::Persistent(p) => p.bump_write_version(),
            StorageRef::Scratch { byte_offset, .. } => {
                let (s, e) = self.scratch_byte_range(*byte_offset);
                self.epoch_tracker.as_ref().map_or(0, |t| t.bump_write_version_range(s, e))
            }
            StorageRef::Weight(_) | StorageRef::Host(_) => 0,
        }
    }

    /// Live CUDA device virtual address of element 0 of this tensor (`0` on CPU/Metal/Weight/Host
    /// or unallocated scratch).
    ///
    /// Safe opaque `u64` address used strictly for graph-key VA fingerprinting and telemetry
    /// (zero `unsafe`).
    pub fn device_ptr(&self) -> u64 {
        match &self.storage {
            StorageRef::Persistent(handle) => {
                #[cfg(feature = "cuda")]
                if let Some(buf) = handle.cuda_buf() {
                    return buf.ptr().wrapping_add(self.byte_offset as u64);
                }
                #[cfg(not(feature = "cuda"))]
                let _ = handle;
                0
            }
            StorageRef::Scratch { byte_offset, .. } => {
                let base = self
                    .epoch_tracker
                    .as_ref()
                    .map_or(0, |t| t.base_device_ptr());
                if base == 0 {
                    0
                } else {
                    base.wrapping_add((byte_offset + self.byte_offset) as u64)
                }
            }
            StorageRef::Weight(_) | StorageRef::Host(_) => 0,
        }
    }

    /// Deterministic 64-bit storage/VA identity fingerprint for CUDA Graph cache keying.
    ///
    /// Guarantees that:
    /// - Cloning the same live persistent tensor (or taking an identical view) yields the EXACT
    ///   same fingerprint (zero spurious graph recapture on warm reuse).
    /// - Reallocating a fresh persistent tensor (even with identical shape/dtype, on CPU or CUDA,
    ///   and even if the driver recycles the freed VA!) yields a DISTINCT fingerprint because it
    ///   mixes both the global monotonic [`PersistentHandle::id`] and live [`Self::device_ptr`].
    /// - Scratch tensors mix `(arena_id, base_device_ptr, effective_byte_offset)` while omitting
    ///   the per-step `epoch` so identical bump offsets across steps replay cleanly.
    pub fn storage_va_fingerprint(&self) -> u64 {
        const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
        const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
        #[inline]
        fn mix(mut h: u64, bytes: &[u8]) -> u64 {
            for &b in bytes {
                h ^= u64::from(b);
                h = h.wrapping_mul(FNV_PRIME);
            }
            h
        }

        let mut h = FNV_OFFSET;
        match &self.storage {
            StorageRef::Persistent(handle) => {
                h = mix(h, &[1u8]);
                h = mix(h, &handle.id().to_le_bytes());
                h = mix(h, &self.device_ptr().to_le_bytes());
                h = mix(h, &(self.byte_offset as u64).to_le_bytes());
            }
            StorageRef::Scratch {
                arena_id,
                byte_offset,
                ..
            } => {
                let base_ptr = self
                    .epoch_tracker
                    .as_ref()
                    .map_or(0, |t| t.base_device_ptr());
                h = mix(h, &[2u8]);
                h = mix(h, &arena_id.to_le_bytes());
                h = mix(h, &base_ptr.to_le_bytes());
                h = mix(h, &((byte_offset + self.byte_offset) as u64).to_le_bytes());
            }
            StorageRef::Weight(slice) => {
                h = mix(h, &[3u8]);
                h = mix(h, slice.group.as_bytes());
                h = mix(h, &[0xff]);
                h = mix(h, slice.key.as_bytes());
                h = mix(
                    h,
                    &((slice.byte_offset + self.byte_offset) as u64).to_le_bytes(),
                );
            }
            StorageRef::Host(buf) => {
                h = mix(h, &[4u8]);
                h = mix(h, &(Arc::as_ptr(buf) as usize as u64).to_le_bytes());
                h = mix(h, &(self.byte_offset as u64).to_le_bytes());
            }
        }
        h
    }

    /// Returns `true` if this tensor's backing storage is still live.
    ///
    /// Always `true` for `Persistent`, `Weight`, and `Host` tensors; for `Scratch` tensors,
    /// returns `false` once the owning `Scope` or step has rewound past its epoch.
    pub fn is_live(&self) -> bool {
        match (&self.storage, &self.epoch_tracker) {
            (StorageRef::Scratch { epoch, .. }, Some(tracker)) => tracker.is_epoch_live(*epoch),
            _ => true,
        }
    }

    /// Fail loudly if a scratch-backed tensor has escaped its rewound `Scope` or step.
    pub fn validate_live(&self) -> Result<()> {
        if let (
            StorageRef::Scratch {
                arena_id, epoch, ..
            },
            Some(tracker),
        ) = (&self.storage, &self.epoch_tracker)
            && !tracker.is_epoch_live(*epoch)
        {
            return Err(Error::Schedule(format!(
                "scratch tensor escaped its scope: arena {arena_id} epoch {epoch} has already been rewound"
            )));
        }
        Ok(())
    }

    /// Returns `true` if this tensor is row-major contiguous (matching PyTorch semantics:
    /// empty/scalar tensors are contiguous, and size-1 axes do not constrain strides).
    pub fn is_contiguous(&self) -> bool {
        let n = self.ndim();
        if n == 0 || self.numel() == 0 {
            return true;
        }
        let mut expected_stride: usize = 1;
        for i in (0..n).rev() {
            let dim = self.shape[i];
            if dim == 1 {
                continue;
            }
            if self.strides[i] != expected_stride {
                return false;
            }
            expected_stride *= dim;
        }
        true
    }

    /// Read contiguous host bytes if this tensor is `StorageRef::Host` and contiguous.
    pub fn host_bytes(&self) -> Result<&[u8]> {
        self.validate_live()?;
        if !self.is_contiguous() {
            return Err(Error::Config(
                "cannot borrow contiguous host_bytes from a non-contiguous strided view".into(),
            ));
        }
        match &self.storage {
            StorageRef::Host(buf) => {
                let end = self
                    .byte_offset
                    .checked_add(self.byte_len())
                    .ok_or_else(|| Error::Config("host byte slice overflow".into()))?;
                buf.get(self.byte_offset..end).ok_or_else(|| {
                    Error::Config(format!(
                        "host tensor slice [{}..{end}) out of bounds for {} B buffer",
                        self.byte_offset,
                        buf.len()
                    ))
                })
            }
            other => Err(Error::Config(format!(
                "host_bytes is only available for Host-backed tensors (found {other:?})"
            ))),
        }
    }

    /// Zero-copy O(1) reshape supporting `-1` dimension inference (PyTorch `Tensor.view`).
    ///
    /// Rejects non-contiguous tensors and mismatched element counts.
    pub fn view(&self, shape: impl IntoViewShape) -> Result<Tensor> {
        self.validate_live()?;
        if !self.is_contiguous() {
            return Err(Error::Config(format!(
                "view requires a contiguous tensor (shape={:?}, strides={:?})",
                self.shape.as_slice(),
                self.strides.as_slice()
            )));
        }
        let view_shape = shape.into_view_shape()?;
        let new_shape = view_shape.resolve(self.numel())?;
        let new_strides = new_shape.contiguous_strides()?;
        Ok(Tensor {
            storage: self.storage.clone(),
            byte_offset: self.byte_offset,
            shape: new_shape,
            strides: new_strides,
            dtype: self.dtype,
            layout: Layout::Contiguous,
            epoch_tracker: self.epoch_tracker.clone(),
            alias_group: self.alias_group,
        })
    }

    /// Zero-copy O(1) slice along any dimension `dim` (`start..start + len`).
    ///
    /// Supports negative axis indexing and inner-dimension slicing (producing a strided view
    /// when non-contiguous).
    pub fn narrow(&self, dim: isize, start: usize, len: usize) -> Result<Tensor> {
        self.validate_live()?;
        let axis = normalize_axis(dim, self.ndim())?;
        let axis_len = self.shape[axis];
        let end = start.checked_add(len).ok_or_else(|| {
            Error::Config(format!(
                "narrow overflow on axis {axis}: start={start}, len={len}"
            ))
        })?;
        if end > axis_len {
            return Err(Error::Config(format!(
                "narrow [{start}..{end}) exceeds axis {axis} length {axis_len} for shape {:?}",
                self.shape.as_slice()
            )));
        }
        let elem_delta = start
            .checked_mul(self.strides[axis])
            .ok_or_else(|| Error::Config("narrow element offset overflow".into()))?;
        let byte_delta = elem_delta
            .checked_mul(self.dtype.byte_size())
            .ok_or_else(|| Error::Config("narrow byte offset overflow".into()))?;
        let new_byte_offset = if len == 0 {
            self.byte_offset
        } else {
            self.byte_offset
                .checked_add(byte_delta)
                .ok_or_else(|| Error::Config("narrow cumulative byte offset overflow".into()))?
        };
        let mut new_shape = self.shape;
        new_shape.as_mut_slice()[axis] = len;

        let mut out = Tensor {
            storage: self.storage.clone(),
            byte_offset: new_byte_offset,
            shape: new_shape,
            strides: self.strides,
            dtype: self.dtype,
            layout: self.layout,
            epoch_tracker: self.epoch_tracker.clone(),
            alias_group: self.alias_group,
        };
        out.layout = if out.is_contiguous() {
            if self.layout == Layout::Strided {
                Layout::Contiguous
            } else {
                self.layout
            }
        } else {
            Layout::Strided
        };
        Ok(out)
    }

    /// Zero-copy O(1) range slice along `dim` (`range.start..range.end`).
    pub fn slice(&self, dim: isize, range: Range<usize>) -> Result<Tensor> {
        if range.start > range.end {
            return Err(Error::Config(format!(
                "invalid slice range {}..{} (start > end)",
                range.start, range.end
            )));
        }
        self.narrow(dim, range.start, range.end - range.start)
    }

    /// Split into up to `chunks` zero-copy views along `dim` (PyTorch `torch.chunk`).
    /// The final chunk may be smaller if `dim` is not evenly divisible by `chunks`.
    pub fn chunk(&self, chunks: usize, dim: isize) -> Result<Vec<Tensor>> {
        self.validate_live()?;
        if chunks == 0 {
            return Err(Error::Config("chunk count must be >= 1".into()));
        }
        let axis = normalize_axis(dim, self.ndim())?;
        let axis_len = self.shape[axis];
        if axis_len == 0 {
            return Ok(Vec::new());
        }
        let chunk_size = axis_len.div_ceil(chunks);
        let mut out = Vec::with_capacity(chunks);
        let mut offset = 0usize;
        while offset < axis_len {
            let len = (axis_len - offset).min(chunk_size);
            out.push(self.narrow(axis as isize, offset, len)?);
            offset += len;
        }
        Ok(out)
    }

    /// Split into zero-copy views of explicit `sizes` along `dim` (PyTorch `torch.split`).
    pub fn split(&self, sizes: &[usize], dim: isize) -> Result<Vec<Tensor>> {
        self.validate_live()?;
        let axis = normalize_axis(dim, self.ndim())?;
        let axis_len = self.shape[axis];
        let total: usize = sizes
            .iter()
            .try_fold(0usize, |acc, &sz| acc.checked_add(sz))
            .ok_or_else(|| Error::Config("split sizes sum overflow".into()))?;
        if total != axis_len {
            return Err(Error::Config(format!(
                "split sizes {sizes:?} (sum {total}) do not match axis {axis} length {axis_len}"
            )));
        }
        let mut out = Vec::with_capacity(sizes.len());
        let mut offset = 0usize;
        for &sz in sizes {
            out.push(self.narrow(axis as isize, offset, sz)?);
            offset += sz;
        }
        Ok(out)
    }

    /// Zero-copy O(1) swap of two axes `d0` and `d1` (supports negative indexing).
    pub fn transpose(&self, d0: isize, d1: isize) -> Result<Tensor> {
        self.validate_live()?;
        let a0 = normalize_axis(d0, self.ndim())?;
        let a1 = normalize_axis(d1, self.ndim())?;
        if a0 == a1 {
            return Ok(self.clone());
        }
        let mut new_shape = self.shape;
        let mut new_strides = self.strides;
        new_shape.as_mut_slice().swap(a0, a1);
        new_strides.as_mut_slice().swap(a0, a1);

        let mut out = Tensor {
            storage: self.storage.clone(),
            byte_offset: self.byte_offset,
            shape: new_shape,
            strides: new_strides,
            dtype: self.dtype,
            layout: Layout::Strided,
            epoch_tracker: self.epoch_tracker.clone(),
            alias_group: self.alias_group,
        };
        let pair = (a0.min(a1), a0.max(a1));
        out.layout = match (self.layout, pair) {
            (Layout::Bshd, (1, 2)) => Layout::Bhsd,
            (Layout::Bhsd, (1, 2)) => Layout::Bshd,
            _ if out.is_contiguous() => Layout::Contiguous,
            _ => Layout::Strided,
        };
        Ok(out)
    }

    /// Zero-copy O(1) general axis permutation.
    pub fn permute(&self, order: &[usize]) -> Result<Tensor> {
        self.validate_live()?;
        let n = self.ndim();
        if order.len() != n {
            return Err(Error::Config(format!(
                "permute order {order:?} length {} does not match tensor rank {n}",
                order.len()
            )));
        }
        let mut seen = [false; MAX_NDIM];
        let mut new_shape = DimVec::new();
        let mut new_strides = DimVec::new();
        for &ax in order {
            if ax >= n {
                return Err(Error::Config(format!(
                    "permute axis {ax} out of bounds for rank-{n} tensor"
                )));
            }
            if seen[ax] {
                return Err(Error::Config(format!(
                    "duplicate axis {ax} in permute order {order:?}"
                )));
            }
            seen[ax] = true;
            new_shape.push(self.shape[ax])?;
            new_strides.push(self.strides[ax])?;
        }
        let mut out = Tensor {
            storage: self.storage.clone(),
            byte_offset: self.byte_offset,
            shape: new_shape,
            strides: new_strides,
            dtype: self.dtype,
            layout: Layout::Strided,
            epoch_tracker: self.epoch_tracker.clone(),
            alias_group: self.alias_group,
        };
        out.layout = match (self.layout, order) {
            (Layout::Nchw, [0, 2, 3, 1]) => Layout::Nhwc,
            (Layout::Nhwc, [0, 3, 1, 2]) => Layout::Nchw,
            (Layout::Bshd, [0, 2, 1, 3]) => Layout::Bhsd,
            (Layout::Bhsd, [0, 2, 1, 3]) => Layout::Bshd,
            _ if out.is_contiguous() => Layout::Contiguous,
            _ => Layout::Strided,
        };
        Ok(out)
    }

    /// Zero-copy O(1) removal of a size-1 axis (supports negative indexing).
    /// Fails loudly if `shape[dim] != 1`.
    pub fn squeeze(&self, dim: isize) -> Result<Tensor> {
        self.validate_live()?;
        let axis = normalize_axis(dim, self.ndim())?;
        if self.shape[axis] != 1 {
            return Err(Error::Config(format!(
                "cannot squeeze axis {axis} with size {} (must be 1) in shape {:?}",
                self.shape[axis],
                self.shape.as_slice()
            )));
        }
        let mut new_shape = self.shape;
        let mut new_strides = self.strides;
        new_shape.remove(axis)?;
        new_strides.remove(axis)?;
        let mut out = Tensor {
            storage: self.storage.clone(),
            byte_offset: self.byte_offset,
            shape: new_shape,
            strides: new_strides,
            dtype: self.dtype,
            layout: Layout::Contiguous,
            epoch_tracker: self.epoch_tracker.clone(),
            alias_group: self.alias_group,
        };
        if !out.is_contiguous() {
            out.layout = Layout::Strided;
        }
        Ok(out)
    }

    /// Zero-copy O(1) insertion of a size-1 axis at `dim` (supports negative indexing in
    /// `[-(ndim + 1), ndim]`, matching PyTorch `Tensor.unsqueeze`).
    pub fn unsqueeze(&self, dim: isize) -> Result<Tensor> {
        self.validate_live()?;
        let n = self.ndim();
        if n >= MAX_NDIM {
            return Err(Error::Config(format!(
                "cannot unsqueeze rank-{n} tensor past maximum rank {MAX_NDIM}"
            )));
        }
        let axis = normalize_axis(dim, n + 1)?;
        let inserted_stride = if axis < n {
            self.shape[axis]
                .checked_mul(self.strides[axis])
                .ok_or_else(|| Error::Config("unsqueeze stride overflow".into()))?
        } else {
            1
        };
        let mut new_shape = self.shape;
        let mut new_strides = self.strides;
        new_shape.insert(axis, 1)?;
        new_strides.insert(axis, inserted_stride)?;
        let mut out = Tensor {
            storage: self.storage.clone(),
            byte_offset: self.byte_offset,
            shape: new_shape,
            strides: new_strides,
            dtype: self.dtype,
            layout: Layout::Contiguous,
            epoch_tracker: self.epoch_tracker.clone(),
            alias_group: self.alias_group,
        };
        if !out.is_contiguous() {
            out.layout = Layout::Strided;
        }
        Ok(out)
    }

    /// Zero-copy O(1) expansion of axis `dim` into multiple dimensions `sizes` whose product equals
    /// `self.shape()[dim]` (matching PyTorch `Tensor.unflatten`, works on both contiguous and
    /// strided views).
    pub fn unflatten(&self, dim: isize, sizes: &[usize]) -> Result<Tensor> {
        self.validate_live()?;
        let n = self.ndim();
        let axis = normalize_axis(dim, n)?;
        if sizes.is_empty() {
            return Err(Error::Config(
                "unflatten requires a non-empty sizes slice".into(),
            ));
        }
        let new_ndim = n - 1 + sizes.len();
        if new_ndim > MAX_NDIM {
            return Err(Error::Config(format!(
                "unflatten rank {new_ndim} exceeds maximum supported rank {MAX_NDIM}"
            )));
        }
        let expected_axis_len = self.shape[axis];
        let prod = sizes
            .iter()
            .try_fold(1usize, |acc, &s| acc.checked_mul(s))
            .ok_or_else(|| {
                Error::Config(format!("unflatten sizes {sizes:?} overflow usize product"))
            })?;
        if prod != expected_axis_len {
            return Err(Error::Config(format!(
                "unflatten sizes {sizes:?} (product {prod}) do not match axis {axis} length {expected_axis_len} for shape {:?}",
                self.shape.as_slice()
            )));
        }
        let base_stride = self.strides[axis];
        let mut expanded_strides = [0usize; MAX_NDIM];
        let mut cur_stride = base_stride;
        for j in (0..sizes.len()).rev() {
            expanded_strides[j] = cur_stride;
            cur_stride = cur_stride
                .checked_mul(sizes[j])
                .ok_or_else(|| Error::Config("unflatten stride overflow".into()))?;
        }
        let mut new_shape = DimVec::new();
        let mut new_strides = DimVec::new();
        for i in 0..axis {
            new_shape.push(self.shape[i])?;
            new_strides.push(self.strides[i])?;
        }
        for j in 0..sizes.len() {
            new_shape.push(sizes[j])?;
            new_strides.push(expanded_strides[j])?;
        }
        for i in (axis + 1)..n {
            new_shape.push(self.shape[i])?;
            new_strides.push(self.strides[i])?;
        }
        let mut out = Tensor {
            storage: self.storage.clone(),
            byte_offset: self.byte_offset,
            shape: new_shape,
            strides: new_strides,
            dtype: self.dtype,
            layout: Layout::Contiguous,
            epoch_tracker: self.epoch_tracker.clone(),
            alias_group: self.alias_group,
        };
        if !out.is_contiguous() {
            out.layout = Layout::Strided;
        }
        Ok(out)
    }

    /// Materialize a contiguous copy in `ctx` scratch if non-contiguous (zero-cost clone if
    /// already contiguous).
    pub fn contiguous(&self, ctx: &StepCtx) -> Result<Tensor> {
        crate::v1::nn::contiguous(ctx, self)
    }

    /// Convert layout (e.g. `Layout::Nchw <-> Layout::Nhwc`) into a contiguous scratch tensor.
    pub fn to_layout(&self, ctx: &StepCtx, layout: Layout) -> Result<Tensor> {
        crate::v1::nn::to_layout(ctx, self, layout)
    }

    /// Cast element dtype into a contiguous scratch tensor (zero-cost clone if dtype matches
    /// and already contiguous).
    pub fn to_dtype(&self, ctx: &StepCtx, dtype: DType) -> Result<Tensor> {
        crate::v1::nn::to_dtype(ctx, self, dtype)
    }

    /// Concatenate `tensors` along `dim` into a contiguous scratch tensor.
    pub fn cat(ctx: &StepCtx, tensors: &[&Tensor], dim: isize) -> Result<Tensor> {
        crate::v1::nn::cat(ctx, tensors, dim)
    }

    /// Download this tensor's contiguous bytes to host memory (rejected loudly during capture).
    pub fn to_host_bytes(&self, ctx: &StepCtx) -> Result<Vec<u8>> {
        ctx.to_host_bytes(self)
    }

    /// Download and decode this tensor's values as `Vec<f32>` (rejected loudly during capture).
    pub fn to_host_f32(&self, ctx: &StepCtx) -> Result<Vec<f32>> {
        ctx.to_host_f32(self)
    }
}

/// Normalize a signed axis into `[0, ndim)`, returning a clear error if out of bounds.
pub(crate) fn normalize_axis(axis: isize, ndim: usize) -> Result<usize> {
    let n = ndim as isize;
    let resolved = if axis < 0 { axis + n } else { axis };
    if resolved < 0 || resolved >= n {
        return Err(Error::Config(format!(
            "axis {axis} out of bounds for rank-{ndim} tensor"
        )));
    }
    Ok(resolved as usize)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_host_tensor(shape: impl IntoShape) -> Tensor {
        let dv = shape.into_shape().unwrap();
        let n = dv.numel().unwrap();
        let data: Vec<f32> = (0..n).map(|i| i as f32).collect();
        Tensor::from_host_f32(&data, dv).unwrap()
    }

    #[test]
    fn dimvec_inline_and_rank_limit() {
        let dv = DimVec::from_slice(&[1, 2, 3, 4, 5, 6]).unwrap();
        assert_eq!(dv.len(), 6);
        assert_eq!(dv.as_slice(), &[1, 2, 3, 4, 5, 6]);
        assert_eq!(dv.numel().unwrap(), 720);
        assert_eq!(
            dv.contiguous_strides().unwrap().as_slice(),
            &[720, 360, 120, 30, 6, 1]
        );
        assert!(DimVec::from_slice(&[1, 2, 3, 4, 5, 6, 7]).is_err());
    }

    #[test]
    fn view_with_neg_one_inference_and_exact_usize() {
        let t = sample_host_tensor([2, 3, 4]);
        assert_eq!(t.ndim(), 3);
        assert_eq!(t.numel(), 24);
        assert_eq!(t.dim(-1).unwrap(), 4);
        assert_eq!(t.dim(-3).unwrap(), 2);
        assert!(t.dim(-4).is_err());
        assert!(t.dim(3).is_err());

        // -1 inference at any position
        let v1 = t.view([2, -1]).unwrap();
        assert_eq!(v1.shape(), &[2, 12]);
        assert_eq!(v1.strides(), &[12, 1]);
        assert!(v1.is_contiguous());

        let v2 = t.view([-1, 6]).unwrap();
        assert_eq!(v2.shape(), &[4, 6]);

        let v3 = t.view([1, -1, 4]).unwrap();
        assert_eq!(v3.shape(), &[1, 6, 4]);

        // Exact usize array (like model code `t.view([1, s, h, d])`)
        let (b, s, h, d) = (1usize, 3usize, 2usize, 4usize);
        let v4 = t.view([b, s, h, d]).unwrap();
        assert_eq!(v4.shape(), &[1, 3, 2, 4]);

        // Error cases: multiple -1, non-divisible, invalid negative, mismatch
        assert!(t.view([-1, -1]).is_err());
        assert!(t.view([5, -1]).is_err());
        assert!(t.view([-2, 12]).is_err());
        assert!(t.view([5usize, 5]).is_err());
    }

    #[test]
    fn narrow_slice_chunk_split_negative_axes_and_strided_contiguity() {
        let t = sample_host_tensor([4, 8]);
        assert!(t.is_contiguous());

        // Outer narrow stays contiguous
        let n0 = t.narrow(0, 1, 2).unwrap();
        assert_eq!(n0.shape(), &[2, 8]);
        assert_eq!(n0.strides(), &[8, 1]);
        assert_eq!(n0.view_byte_offset(), 8 * 4);
        assert!(n0.is_contiguous());
        assert_eq!(n0.layout(), Layout::Contiguous);

        // Inner narrow (negative axis -1) succeeds as a zero-copy strided view!
        let n1 = t.narrow(-1, 2, 4).unwrap();
        assert_eq!(n1.shape(), &[4, 4]);
        assert_eq!(n1.strides(), &[8, 1]);
        assert_eq!(n1.view_byte_offset(), 2 * 4);
        assert!(!n1.is_contiguous());
        assert_eq!(n1.layout(), Layout::Strided);
        // view() must reject non-contiguous strided views
        assert!(n1.view([16isize]).is_err());

        // slice()
        let sl = t.slice(-2, 1..3).unwrap();
        assert_eq!(sl.shape(), &[2, 8]);
        assert_eq!(sl.view_byte_offset(), 8 * 4);
        #[allow(clippy::reversed_empty_ranges)]
        let bad_range = 3..2;
        assert!(t.slice(0, bad_range).is_err());

        // chunk() on negative axis
        let chunks = t.chunk(3, -1).unwrap();
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0].shape(), &[4, 3]);
        assert_eq!(chunks[1].shape(), &[4, 3]);
        assert_eq!(chunks[2].shape(), &[4, 2]);
        assert!(!chunks[0].is_contiguous());

        // split() on outer & inner axis
        let parts = t.split(&[1, 3], 0).unwrap();
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0].shape(), &[1, 8]);
        assert_eq!(parts[1].shape(), &[3, 8]);
        assert!(parts[0].is_contiguous());
        assert!(parts[1].is_contiguous());
        assert!(t.split(&[2, 3], 0).is_err());
    }

    #[test]
    fn transpose_permute_squeeze_unsqueeze_and_layout_tracking() {
        let t = sample_host_tensor([1, 4, 8, 16]).with_layout(Layout::Bshd);
        let tr = t.transpose(1, 2).unwrap();
        assert_eq!(tr.shape(), &[1, 8, 4, 16]);
        assert_eq!(tr.strides(), &[512, 16, 128, 1]);
        assert!(!tr.is_contiguous());
        assert_eq!(tr.layout(), Layout::Bhsd);

        // Transposing back restores Bshd and contiguity
        let back = tr.transpose(-3, -2).unwrap();
        assert_eq!(back.shape(), &[1, 4, 8, 16]);
        assert!(back.is_contiguous());
        assert_eq!(back.layout(), Layout::Bshd);

        // Permute NCHW -> NHWC
        let img = sample_host_tensor([2, 3, 4, 5]).with_layout(Layout::Nchw);
        let nhwc = img.permute(&[0, 2, 3, 1]).unwrap();
        assert_eq!(nhwc.shape(), &[2, 4, 5, 3]);
        assert_eq!(nhwc.layout(), Layout::Nhwc);
        assert!(!nhwc.is_contiguous());
        assert!(img.permute(&[0, 0, 1, 2]).is_err());
        assert!(img.permute(&[0, 1, 2]).is_err());

        // Transposing a [1, 8] tensor to [8, 1] stays contiguous (PyTorch invariant)
        let row = sample_host_tensor([1, 8]);
        let col = row.transpose(0, 1).unwrap();
        assert_eq!(col.shape(), &[8, 1]);
        assert!(col.is_contiguous());

        // Squeeze & unsqueeze
        let sq = col.squeeze(-1).unwrap();
        assert_eq!(sq.shape(), &[8]);
        assert!(sq.is_contiguous());
        assert!(sq.squeeze(0).is_err()); // dim 0 has size 8 != 1

        let unsq = sq.unsqueeze(0).unwrap().unsqueeze(-1).unwrap();
        assert_eq!(unsq.shape(), &[1, 8, 1]);
        assert!(unsq.is_contiguous());
    }

    #[test]
    fn unflatten_zero_copy_contiguous_and_strided() {
        let t = sample_host_tensor([2, 12, 4]);
        let u = t.unflatten(1, &[3, 4]).unwrap();
        assert_eq!(u.shape(), &[2, 3, 4, 4]);
        assert_eq!(u.strides(), &[48, 16, 4, 1]);
        assert!(u.is_contiguous());

        // Negative axis & strided input (O(1) zero-copy without requiring contiguity!)
        let tr = t.transpose(0, 1).unwrap(); // shape [12, 2, 4], strides [4, 48, 1]
        assert!(!tr.is_contiguous());
        let u_strided = tr.unflatten(-3, &[3, 4]).unwrap();
        assert_eq!(u_strided.shape(), &[3, 4, 2, 4]);
        assert_eq!(u_strided.strides(), &[16, 4, 48, 1]);
        assert!(!u_strided.is_contiguous());

        // Error cases: empty sizes, mismatched product, rank overflow
        assert!(t.unflatten(1, &[]).is_err());
        assert!(t.unflatten(1, &[3, 5]).is_err());
        assert!(t.unflatten(1, &[2, 2, 3, 1, 1]).is_err()); // 2 + 5 = 7 > MAX_NDIM(6)
        assert_eq!(DType::I64.byte_size(), 8);
        assert_eq!(DType::I64.as_str(), "i64");
    }
}
