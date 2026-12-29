//! Explicit CPU-edge host tensors (`HostTensor`) and concrete graph input/output validation
//! helpers (`strassen::author::host_tensor`).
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
    AuthorError::InvalidShape {
        op: op.into(),
        detail,
    }
}

fn bad_op(op: impl Into<String>, detail: String) -> AuthorError {
    AuthorError::InvalidOp {
        op: op.into(),
        detail,
    }
}

impl HostTensor {
    pub fn from_f32(data: &[f32], shape: impl Into<Vec<usize>>) -> AuthorResult<Self> {
        Self::from_f32_as(data, shape, DType::F32)
    }

    pub fn from_f32_as(
        data: &[f32],
        shape: impl Into<Vec<usize>>,
        dtype: DType,
    ) -> AuthorResult<Self> {
        let desc = TensorDesc::contiguous(shape, dtype);
        let expected = desc.numel()?;
        if data.len() != expected {
            return Err(bad_shape(
                "HostTensor::from_f32_as",
                format!("len {} != {:?} ({expected})", data.len(), desc.shape),
            ));
        }
        Self::from_raw(desc, encode_f32_slice(data, dtype)?)
    }

    pub fn from_bf16_bits(bits: &[u16], shape: impl Into<Vec<usize>>) -> AuthorResult<Self> {
        let desc = TensorDesc::contiguous(shape, DType::Bf16);
        let expected = desc.numel()?;
        if bits.len() != expected {
            return Err(bad_shape(
                "HostTensor::from_bf16_bits",
                format!("len {} != {:?} ({expected})", bits.len(), desc.shape),
            ));
        }
        let mut bytes = Vec::with_capacity(bits.len().saturating_mul(2));
        for &b in bits {
            bytes.extend_from_slice(&b.to_le_bytes());
        }
        Self::from_raw(desc, bytes)
    }

    pub fn from_i32(vals: &[i32], shape: impl Into<Vec<usize>>) -> AuthorResult<Self> {
        let desc = TensorDesc::contiguous(shape, DType::I32);
        let expected = desc.numel()?;
        if vals.len() != expected {
            return Err(bad_shape(
                "HostTensor::from_i32",
                format!("len {} != {:?} ({expected})", vals.len(), desc.shape),
            ));
        }
        let mut bytes = Vec::with_capacity(vals.len().saturating_mul(4));
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        Self::from_raw(desc, bytes)
    }

    pub fn from_raw(desc: TensorDesc, bytes: Vec<u8>) -> AuthorResult<Self> {
        let expected = desc.byte_len()?;
        if bytes.len() as u64 != expected {
            return Err(bad_shape(
                "HostTensor::from_raw",
                format!(
                    "{} B != {:?} {} ({expected} B)",
                    bytes.len(),
                    desc.shape,
                    desc.dtype
                ),
            ));
        }
        Ok(Self { desc, bytes })
    }

    pub fn zeros(desc: TensorDesc) -> AuthorResult<Self> {
        let expected = desc.byte_len()?;
        let len = usize::try_from(expected)
            .map_err(|_| bad_shape("HostTensor::zeros", format!("{expected} B exceeds usize")))?;
        Ok(Self {
            desc,
            bytes: vec![0u8; len],
        })
    }

    #[inline]
    pub fn with_layout(mut self, layout: Layout) -> Self {
        self.desc.layout = layout;
        self
    }
    #[inline]
    pub fn desc(&self) -> &TensorDesc {
        &self.desc
    }
    #[inline]
    pub fn shape(&self) -> &[usize] {
        &self.desc.shape
    }
    #[inline]
    pub fn dtype(&self) -> DType {
        self.desc.dtype
    }
    #[inline]
    pub fn layout(&self) -> Layout {
        self.desc.layout
    }

    /// Returns `true` iff every element in this host tensor is finite (no `NaN` or `±Inf`).
    pub fn is_finite(&self) -> bool {
        match self.desc.dtype {
            DType::F32 => self
                .bytes
                .as_chunks::<4>()
                .0
                .iter()
                .all(|&b| (u32::from_le_bytes(b) & 0x7f80_0000) != 0x7f80_0000),
            DType::Fp16 => self
                .bytes
                .as_chunks::<2>()
                .0
                .iter()
                .all(|&b| (u16::from_le_bytes(b) & 0x7c00) != 0x7c00),
            DType::Bf16 => self
                .bytes
                .as_chunks::<2>()
                .0
                .iter()
                .all(|&b| (u16::from_le_bytes(b) & 0x7f80) != 0x7f80),
            DType::Fp8E4m3 => self.bytes.iter().all(|&b| (b & 0x7f) != 0x7f),
            DType::I8 | DType::U8 | DType::I32 | DType::I64 => true,
        }
    }
    #[inline]
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }
    #[inline]
    pub fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }
    #[inline]
    pub fn byte_len(&self) -> usize {
        self.bytes.len()
    }
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }
    #[inline]
    pub fn dim0_len(&self) -> Option<usize> {
        self.desc.shape.first().copied()
    }
    pub fn numel(&self) -> AuthorResult<usize> {
        Ok(self.desc.numel()?)
    }
    pub fn to_f32(&self) -> AuthorResult<Vec<f32>> {
        decode_f32_slice(&self.bytes, self.desc.dtype)
    }

    pub fn to_bf16_bits(&self) -> AuthorResult<Vec<u16>> {
        if self.desc.dtype != DType::Bf16 {
            return Err(bad_op(
                "HostTensor::to_bf16_bits",
                format!("expected bf16, got {}", self.desc.dtype),
            ));
        }
        Ok(self
            .bytes
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect())
    }

    /// Extract one contiguous slice along axis 0 (`[N, d1, ...] -> [d1, ...]`), e.g. per-step heads.
    pub fn slice_dim0(&self, index: usize) -> AuthorResult<Self> {
        let Some(&n) = self.desc.shape.first() else {
            return Err(bad_shape(
                "HostTensor::slice_dim0",
                "cannot slice 0-D scalar".into(),
            ));
        };
        if index >= n {
            return Err(bad_shape(
                "HostTensor::slice_dim0",
                format!("index {index} out of bounds for dim0={n}"),
            ));
        }
        let stride = self.bytes.len() / n;
        let desc = TensorDesc::new(
            self.desc.shape[1..].to_vec(),
            self.desc.dtype,
            self.desc.layout,
        );
        Self::from_raw(
            desc,
            self.bytes[index * stride..(index + 1) * stride].to_vec(),
        )
    }

    /// Extract a contiguous range `[start..start + len]` along axis 0 (`[N, d1, ...] -> [len, d1, ...]`).
    pub fn slice_dim0_range(&self, start: usize, len: usize) -> AuthorResult<Self> {
        let Some(&n) = self.desc.shape.first() else {
            return Err(bad_shape(
                "HostTensor::slice_dim0_range",
                "cannot slice 0-D scalar".into(),
            ));
        };
        let end = start
            .checked_add(len)
            .ok_or_else(|| bad_shape("HostTensor::slice_dim0_range", "range overflow".into()))?;
        if end > n {
            return Err(bad_shape(
                "HostTensor::slice_dim0_range",
                format!("range {start}..{end} exceeds dim0={n}"),
            ));
        }
        let stride = if n == 0 { 0 } else { self.bytes.len() / n };
        let mut shape = self.desc.shape.clone();
        shape[0] = len;
        let desc = TensorDesc::new(shape, self.desc.dtype, self.desc.layout);
        Self::from_raw(desc, self.bytes[start * stride..end * stride].to_vec())
    }
}

/// Validate named [`HostTensor`] inputs against `graph.inputs` and pack bytes in graph input order.
pub fn validate_graph_inputs(
    graph: &OpGraph,
    inputs: &[(&str, &HostTensor)],
) -> AuthorResult<Vec<Vec<u8>>> {
    if inputs.len() != graph.inputs.len() {
        return Err(bad_op(
            "validate_graph_inputs",
            format!(
                "expected {} input(s), got {}",
                graph.inputs.len(),
                inputs.len()
            ),
        ));
    }
    let mut seen = BTreeSet::new();
    let mut all_unique = true;
    for &id in &graph.inputs {
        let info = graph
            .values
            .get(id.index())
            .ok_or_else(|| bad_op("validate_graph_inputs", format!("missing {id}")))?;
        all_unique &= seen.insert(info.name.as_str());
    }
    let mut named = BTreeMap::new();
    if all_unique {
        for &(name, t) in inputs {
            if named.insert(name, t).is_some() {
                return Err(bad_op(
                    "validate_graph_inputs",
                    format!("duplicate input '{name}'"),
                ));
            }
        }
    }
    let mut ordered = Vec::with_capacity(graph.inputs.len());
    for (idx, &id) in graph.inputs.iter().enumerate() {
        let info = &graph.values[id.index()];
        let tensor = if all_unique {
            named.get(info.name.as_str()).copied().ok_or_else(|| {
                bad_op(
                    "validate_graph_inputs",
                    format!("missing input '{}'", info.name),
                )
            })?
        } else {
            let (provided, t) = inputs[idx];
            if provided != info.name {
                return Err(bad_op(
                    "validate_graph_inputs",
                    format!("input {idx} expects '{}', got '{provided}'", info.name),
                ));
            }
            t
        };
        let (exp, ctx) = (&info.desc, format!("input '{}'", info.name));
        if tensor.shape() != exp.shape.as_slice() {
            return Err(bad_shape(
                ctx,
                format!("expected {:?}, got {:?}", exp.shape, tensor.shape()),
            ));
        }
        if tensor.dtype() != exp.dtype {
            return Err(bad_op(
                ctx,
                format!("expected {}, got {}", exp.dtype, tensor.dtype()),
            ));
        }
        if tensor.layout() != exp.layout {
            return Err(bad_op(
                ctx,
                format!(
                    "expected layout {:?}, got {:?}",
                    exp.layout,
                    tensor.layout()
                ),
            ));
        }
        let exp_bytes = exp.byte_len()?;
        if tensor.byte_len() as u64 != exp_bytes {
            return Err(bad_shape(
                ctx,
                format!("expected {exp_bytes} B, got {} B", tensor.byte_len()),
            ));
        }
        ordered.push(tensor.bytes().to_vec());
    }
    Ok(ordered)
}

/// Validate named [`HostTensor`] inputs and pack them into a `ValId -> Vec<u8>` map.
pub fn validate_graph_inputs_map(
    graph: &OpGraph,
    inputs: &[(&str, &HostTensor)],
) -> AuthorResult<BTreeMap<ValId, Vec<u8>>> {
    Ok(graph
        .inputs
        .iter()
        .copied()
        .zip(validate_graph_inputs(graph, inputs)?)
        .collect())
}

/// Decode declared `graph.outputs` from [`ExecOutput`] into typed [`HostTensor`]s in exact order,
/// preserving repeated-output aliases (e.g. `[y, y]`).
pub fn decode_graph_outputs(graph: &OpGraph, out: &ExecOutput) -> AuthorResult<Vec<HostTensor>> {
    graph
        .outputs
        .iter()
        .map(|&id| {
            let desc = graph
                .value_desc(id)
                .ok_or_else(|| bad_op("decode_graph_outputs", format!("missing desc {id}")))?
                .clone();
            let bytes = out
                .outputs
                .get(&id)
                .ok_or_else(|| bad_op("decode_graph_outputs", format!("missing output {id}")))?
                .clone();
            HostTensor::from_raw(desc, bytes)
        })
        .collect()
}

/// Checked elementwise maximum absolute difference between two `f32` slices (`cr-444` Standards #5).
///
/// Delegates to [`crate::exec::metric::checked_max_abs_diff_f32`], rejecting mismatched lengths
/// and any non-finite operand (`NaN`, `+Inf`, `-Inf`) or non-finite difference loudly with a typed
/// [`AuthorError`] instead of letting `f32::max` ignore `NaN`.
pub fn checked_max_abs_diff_f32(lhs: &[f32], rhs: &[f32]) -> AuthorResult<f32> {
    crate::exec::metric::checked_max_abs_diff_f32(lhs, rhs).map_err(|detail| {
        if detail.starts_with("length mismatch") {
            bad_shape("checked_max_abs_diff_f32", detail)
        } else {
            bad_op("checked_max_abs_diff_f32", detail)
        }
    })
}

/// Checked maximum absolute difference between two [`HostTensor`]s (`cr-444` Standards #5).
///
/// Requires identical logical shape, dtype, layout, and byte length, and rejects any non-finite
/// element (`NaN`, `+Inf`, `-Inf`) loudly with a typed [`AuthorError`].
pub fn checked_max_abs_diff_tensors(lhs: &HostTensor, rhs: &HostTensor) -> AuthorResult<f32> {
    if lhs.shape() != rhs.shape() {
        return Err(bad_shape(
            "checked_max_abs_diff_tensors",
            format!(
                "shape mismatch: lhs={:?} vs rhs={:?}",
                lhs.shape(),
                rhs.shape()
            ),
        ));
    }
    if lhs.dtype() != rhs.dtype() {
        return Err(bad_op(
            "checked_max_abs_diff_tensors",
            format!("dtype mismatch: lhs={} vs rhs={}", lhs.dtype(), rhs.dtype()),
        ));
    }
    if lhs.layout() != rhs.layout() {
        return Err(bad_op(
            "checked_max_abs_diff_tensors",
            format!(
                "layout mismatch: lhs={:?} vs rhs={:?}",
                lhs.layout(),
                rhs.layout()
            ),
        ));
    }
    if lhs.byte_len() != rhs.byte_len() {
        return Err(bad_shape(
            "checked_max_abs_diff_tensors",
            format!(
                "byte length mismatch: lhs={} B vs rhs={} B",
                lhs.byte_len(),
                rhs.byte_len()
            ),
        ));
    }
    let a = lhs.to_f32()?;
    let b = rhs.to_f32()?;
    checked_max_abs_diff_f32(&a, &b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_tensor_is_finite_checks_f32_fp16_bf16_and_fp8() {
        for dt in [DType::F32, DType::Fp16, DType::Bf16] {
            let ok = HostTensor::from_f32_as(&[0.0, -1.5, 42.25, 1024.0], [4], dt).unwrap();
            assert!(ok.is_finite(), "finite values must pass for {dt}");
            let with_nan = HostTensor::from_f32_as(&[0.0, f32::NAN, 1.0, 2.0], [4], dt).unwrap();
            assert!(!with_nan.is_finite(), "NaN must fail for {dt}");
            let with_inf =
                HostTensor::from_f32_as(&[0.0, f32::INFINITY, 1.0, 2.0], [4], dt).unwrap();
            assert!(!with_inf.is_finite(), "+Inf must fail for {dt}");
            let with_ninf =
                HostTensor::from_f32_as(&[0.0, f32::NEG_INFINITY, 1.0, 2.0], [4], dt).unwrap();
            assert!(!with_ninf.is_finite(), "-Inf must fail for {dt}");
        }
        let fp8_ok = HostTensor::from_raw(
            TensorDesc::contiguous([3], DType::Fp8E4m3),
            vec![0x00, 0x7e, 0xfe],
        )
        .unwrap();
        assert!(fp8_ok.is_finite());
        let fp8_nan =
            HostTensor::from_raw(TensorDesc::contiguous([2], DType::Fp8E4m3), vec![0x00, 0x7f])
                .unwrap();
        assert!(!fp8_nan.is_finite());
        let fp8_neg_nan =
            HostTensor::from_raw(TensorDesc::contiguous([2], DType::Fp8E4m3), vec![0x00, 0xff])
                .unwrap();
        assert!(!fp8_neg_nan.is_finite());
    }

    #[test]
    fn from_i32_packs_little_endian_and_validates_shape() {
        let vals = [-7i32, 0, 42, i32::MAX, i32::MIN, 13];
        let ht = HostTensor::from_i32(&vals, [2, 3]).unwrap();
        assert_eq!(ht.shape(), &[2, 3]);
        assert_eq!(ht.dtype(), DType::I32);
        assert_eq!(ht.layout(), Layout::Contiguous);
        let unpacked: Vec<i32> = ht
            .bytes()
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(unpacked, vals);
        assert!(HostTensor::from_i32(&vals, [2, 2]).is_err());
    }
}
