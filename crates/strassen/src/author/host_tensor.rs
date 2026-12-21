//! Explicit CPU-edge host tensors (`HostTensor`), general N-axis M-RoPE tables (`NdRopeTables`),
//! and concrete graph input/output validation helpers (`strassen::author::host_tensor`).
//!
//! Strictly `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use crate::author::net::{AuthorError, AuthorResult};
use crate::author::pipeline::{decode_f32_slice, encode_f32_slice};
use crate::exec::executor::ExecOutput;
use crate::exec::graph::{DType, Layout, OpGraph, TensorDesc, ValId};

/// Owned CPU-memory tensor carrying a validated [`TensorDesc`] and exact dense little-endian bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostTensor {
    desc: TensorDesc,
    bytes: Vec<u8>,
}

fn bad_shape(op: impl Into<String>, detail: String) -> AuthorError {
    AuthorError::InvalidShape { op: op.into(), detail }
}

fn bad_op(op: impl Into<String>, detail: String) -> AuthorError {
    AuthorError::InvalidOp { op: op.into(), detail }
}

impl HostTensor {
    pub fn from_f32(data: &[f32], shape: impl Into<Vec<usize>>) -> AuthorResult<Self> {
        Self::from_f32_as(data, shape, DType::F32)
    }

    pub fn from_f32_as(data: &[f32], shape: impl Into<Vec<usize>>, dtype: DType) -> AuthorResult<Self> {
        let desc = TensorDesc::contiguous(shape, dtype);
        let expected = desc.numel()?;
        if data.len() != expected {
            return Err(bad_shape("HostTensor::from_f32_as", format!("len {} != {:?} ({expected})", data.len(), desc.shape)));
        }
        Self::from_raw(desc, encode_f32_slice(data, dtype)?)
    }

    pub fn from_bf16_bits(bits: &[u16], shape: impl Into<Vec<usize>>) -> AuthorResult<Self> {
        let desc = TensorDesc::contiguous(shape, DType::Bf16);
        let expected = desc.numel()?;
        if bits.len() != expected {
            return Err(bad_shape("HostTensor::from_bf16_bits", format!("len {} != {:?} ({expected})", bits.len(), desc.shape)));
        }
        let mut bytes = Vec::with_capacity(bits.len().saturating_mul(2));
        for &b in bits { bytes.extend_from_slice(&b.to_le_bytes()); }
        Self::from_raw(desc, bytes)
    }

    pub fn from_raw(desc: TensorDesc, bytes: Vec<u8>) -> AuthorResult<Self> {
        let expected = desc.byte_len()?;
        if bytes.len() as u64 != expected {
            return Err(bad_shape("HostTensor::from_raw", format!("{} B != {:?} {} ({expected} B)", bytes.len(), desc.shape, desc.dtype)));
        }
        Ok(Self { desc, bytes })
    }

    pub fn zeros(desc: TensorDesc) -> AuthorResult<Self> {
        let expected = desc.byte_len()?;
        let len = usize::try_from(expected).map_err(|_| bad_shape("HostTensor::zeros", format!("{expected} B exceeds usize")))?;
        Ok(Self { desc, bytes: vec![0u8; len] })
    }

    #[inline] pub fn with_layout(mut self, layout: Layout) -> Self { self.desc.layout = layout; self }
    #[inline] pub fn desc(&self) -> &TensorDesc { &self.desc }
    #[inline] pub fn shape(&self) -> &[usize] { &self.desc.shape }
    #[inline] pub fn dtype(&self) -> DType { self.desc.dtype }
    #[inline] pub fn layout(&self) -> Layout { self.desc.layout }
    #[inline] pub fn bytes(&self) -> &[u8] { &self.bytes }
    #[inline] pub fn into_bytes(self) -> Vec<u8> { self.bytes }
    #[inline] pub fn byte_len(&self) -> usize { self.bytes.len() }
    #[inline] pub fn is_empty(&self) -> bool { self.bytes.is_empty() }
    #[inline] pub fn dim0_len(&self) -> Option<usize> { self.desc.shape.first().copied() }
    pub fn numel(&self) -> AuthorResult<usize> { Ok(self.desc.numel()?) }
    pub fn to_f32(&self) -> AuthorResult<Vec<f32>> { decode_f32_slice(&self.bytes, self.desc.dtype) }

    pub fn to_bf16_bits(&self) -> AuthorResult<Vec<u16>> {
        if self.desc.dtype != DType::Bf16 {
            return Err(bad_op("HostTensor::to_bf16_bits", format!("expected bf16, got {}", self.desc.dtype)));
        }
        Ok(self.bytes.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect())
    }

    /// Extract one contiguous slice along axis 0 (`[N, d1, ...] -> [d1, ...]`), e.g. per-step heads.
    pub fn slice_dim0(&self, index: usize) -> AuthorResult<Self> {
        let Some(&n) = self.desc.shape.first() else {
            return Err(bad_shape("HostTensor::slice_dim0", "cannot slice 0-D scalar".into()));
        };
        if index >= n {
            return Err(bad_shape("HostTensor::slice_dim0", format!("index {index} out of bounds for dim0={n}")));
        }
        let stride = self.bytes.len() / n;
        let desc = TensorDesc::new(self.desc.shape[1..].to_vec(), self.desc.dtype, self.desc.layout);
        Self::from_raw(desc, self.bytes[index * stride..(index + 1) * stride].to_vec())
    }

    /// Extract a contiguous range `[start..start + len]` along axis 0 (`[N, d1, ...] -> [len, d1, ...]`).
    pub fn slice_dim0_range(&self, start: usize, len: usize) -> AuthorResult<Self> {
        let Some(&n) = self.desc.shape.first() else {
            return Err(bad_shape("HostTensor::slice_dim0_range", "cannot slice 0-D scalar".into()));
        };
        let end = start.checked_add(len).ok_or_else(|| bad_shape("HostTensor::slice_dim0_range", "range overflow".into()))?;
        if end > n {
            return Err(bad_shape("HostTensor::slice_dim0_range", format!("range {start}..{end} exceeds dim0={n}")));
        }
        let stride = if n == 0 { 0 } else { self.bytes.len() / n };
        let mut shape = self.desc.shape.clone();
        shape[0] = len;
        let desc = TensorDesc::new(shape, self.desc.dtype, self.desc.layout);
        Self::from_raw(desc, self.bytes[start * stride..end * stride].to_vec())
    }
}

/// Precomputed FP32 `(cos, sin)` multi-axis M-RoPE tables (`[seq_len, sum(axes_dims) / 2]`)
/// matching [`crate::nn::RopeTable::from_nd_axes`] for 1D/2D/3-axis (Qwen/H3/LTX/Krea/Fibo) and
/// 4-axis (FLUX.2/Klein) positional grids.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NdRopeTables {
    pub cos: HostTensor,
    pub sin: HostTensor,
    pub rotary_dim: usize,
}

impl NdRopeTables {
    pub fn from_axes<P: AsRef<[f32]>>(positions: &[P], axes_dims: &[usize], theta: f64) -> AuthorResult<Self> {
        Self::from_axes_with_thetas(positions, axes_dims, &vec![theta; axes_dims.len()])
    }

    pub fn from_axes_with_thetas<P: AsRef<[f32]>>(positions: &[P], axes_dims: &[usize], axes_thetas: &[f64]) -> AuthorResult<Self> {
        if axes_dims.is_empty() || axes_dims.len() != axes_thetas.len() {
            return Err(bad_op("NdRopeTables::from_axes", format!("invalid axes_dims({}) / axes_thetas({})", axes_dims.len(), axes_thetas.len())));
        }
        let mut axis_freqs = Vec::with_capacity(axes_dims.len());
        for (ax, (&d, &theta)) in axes_dims.iter().zip(axes_thetas.iter()).enumerate() {
            if d == 0 || !d.is_multiple_of(2) || !theta.is_finite() || theta <= 0.0 {
                return Err(bad_op("NdRopeTables::from_axes", format!("axis {ax}: dim={d} must be even > 0 and theta={theta} finite > 0")));
            }
            axis_freqs.push((0..d / 2).map(|i| 1.0 / theta.powf((2 * i) as f64 / (d as f64))).collect::<Vec<_>>());
        }
        let rotary_dim: usize = axes_dims.iter().sum();
        let half = rotary_dim / 2;
        let (mut cos_vals, mut sin_vals) = (Vec::with_capacity(positions.len() * half), Vec::with_capacity(positions.len() * half));
        for (tok, pos) in positions.iter().enumerate() {
            let coords = pos.as_ref();
            if coords.len() != axes_dims.len() {
                return Err(bad_shape("NdRopeTables::from_axes", format!("token {tok} has {} coords != {} axes", coords.len(), axes_dims.len())));
            }
            for (&coord, freqs) in coords.iter().zip(&axis_freqs) {
                let p = f64::from(coord);
                for &freq in freqs {
                    let angle = p * freq;
                    cos_vals.push(angle.cos() as f32);
                    sin_vals.push(angle.sin() as f32);
                }
            }
        }
        Ok(Self {
            cos: HostTensor::from_f32(&cos_vals, [positions.len(), half])?,
            sin: HostTensor::from_f32(&sin_vals, [positions.len(), half])?,
            rotary_dim,
        })
    }

    pub fn from_1d(seq_len: usize, rotary_dim: usize, theta: f64) -> AuthorResult<Self> {
        let positions: Vec<[f32; 1]> = (0..seq_len).map(|i| [i as f32]).collect();
        Self::from_axes(&positions, &[rotary_dim], theta)
    }

    pub fn slice_tokens(&self, start: usize, len: usize) -> AuthorResult<Self> {
        Ok(Self { cos: self.cos.slice_dim0_range(start, len)?, sin: self.sin.slice_dim0_range(start, len)?, rotary_dim: self.rotary_dim })
    }
}

/// Validate named [`HostTensor`] inputs against `graph.inputs` and pack bytes in graph input order.
pub fn validate_graph_inputs(graph: &OpGraph, inputs: &[(&str, &HostTensor)]) -> AuthorResult<Vec<Vec<u8>>> {
    if inputs.len() != graph.inputs.len() {
        return Err(bad_op("validate_graph_inputs", format!("expected {} input(s), got {}", graph.inputs.len(), inputs.len())));
    }
    let mut seen = BTreeSet::new();
    let mut all_unique = true;
    for &id in &graph.inputs {
        let info = graph.values.get(id.index()).ok_or_else(|| bad_op("validate_graph_inputs", format!("missing {id}")))?;
        all_unique &= seen.insert(info.name.as_str());
    }
    let mut named = BTreeMap::new();
    if all_unique {
        for &(name, t) in inputs {
            if named.insert(name, t).is_some() {
                return Err(bad_op("validate_graph_inputs", format!("duplicate input '{name}'")));
            }
        }
    }
    let mut ordered = Vec::with_capacity(graph.inputs.len());
    for (idx, &id) in graph.inputs.iter().enumerate() {
        let info = &graph.values[id.index()];
        let tensor = if all_unique {
            named.get(info.name.as_str()).copied().ok_or_else(|| bad_op("validate_graph_inputs", format!("missing input '{}'", info.name)))?
        } else {
            let (provided, t) = inputs[idx];
            if provided != info.name { return Err(bad_op("validate_graph_inputs", format!("input {idx} expects '{}', got '{provided}'", info.name))); }
            t
        };
        let (exp, ctx) = (&info.desc, format!("input '{}'", info.name));
        if tensor.shape() != exp.shape.as_slice() { return Err(bad_shape(ctx, format!("expected {:?}, got {:?}", exp.shape, tensor.shape()))); }
        if tensor.dtype() != exp.dtype { return Err(bad_op(ctx, format!("expected {}, got {}", exp.dtype, tensor.dtype()))); }
        if tensor.layout() != exp.layout { return Err(bad_op(ctx, format!("expected layout {:?}, got {:?}", exp.layout, tensor.layout()))); }
        let exp_bytes = exp.byte_len()?;
        if tensor.byte_len() as u64 != exp_bytes { return Err(bad_shape(ctx, format!("expected {exp_bytes} B, got {} B", tensor.byte_len()))); }
        ordered.push(tensor.bytes().to_vec());
    }
    Ok(ordered)
}

/// Validate named [`HostTensor`] inputs and pack them into a `ValId -> Vec<u8>` map.
pub fn validate_graph_inputs_map(graph: &OpGraph, inputs: &[(&str, &HostTensor)]) -> AuthorResult<BTreeMap<ValId, Vec<u8>>> {
    Ok(graph.inputs.iter().copied().zip(validate_graph_inputs(graph, inputs)?).collect())
}

/// Decode declared `graph.outputs` from [`ExecOutput`] into typed [`HostTensor`]s in exact order,
/// preserving repeated-output aliases (e.g. `[y, y]`).
pub fn decode_graph_outputs(graph: &OpGraph, out: &ExecOutput) -> AuthorResult<Vec<HostTensor>> {
    graph.outputs.iter().map(|&id| {
        let desc = graph.value_desc(id).ok_or_else(|| bad_op("decode_graph_outputs", format!("missing desc {id}")))?.clone();
        let bytes = out.outputs.get(&id).ok_or_else(|| bad_op("decode_graph_outputs", format!("missing output {id}")))?.clone();
        HostTensor::from_raw(desc, bytes)
    }).collect()
}
