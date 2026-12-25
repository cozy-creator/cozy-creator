//! Fail-closed step-boundary pause/resume checkpoint codec (`cr-497`, `cr-499`).
//!
//! Compact, model-agnostic, `#![forbid(unsafe_code)]` framed container shared across resumable
//! Strassen models:
//!
//! ```text
//! [8 B magic: "COZYSC01"][4 B version: u32 LE][BinaryPacketWriter(envelope, payloads...)]
//! ```
//!
//! [`StepCheckpointReader`] validates magic, format version, `kind`,
//! `1 <= next_step < expected_total_steps`, checked tensor element counts and byte lengths,
//! duplicate names, trailing bytes, `SourceImage` channels/dimensions, bool masks, and unconsumed
//! blobs BEFORE any GPU allocation.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::convert::Infallible;
use std::fmt;

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use strassen::prelude::{
    AuthorError, AuthorResult, DType, HostTensor, Layout, Request, Tensor, TensorDesc,
};
use strassen_media::edit_preserve::SourceImage;

use crate::ctx::{BinaryPacketReader, BinaryPacketWriter};
use crate::diffusion::FlowOutpaintDevice;

/// 8-byte container magic identifying a Strassen step-boundary checkpoint blob.
pub const STEP_CHECKPOINT_MAGIC: [u8; 8] = *b"COZYSC01";
/// Canonical wire format version for all `cr-497` step-boundary checkpoints.
pub const STEP_CHECKPOINT_FORMAT_VERSION: u32 = 1;
/// Host-side rectified-flow outpaint state `(z_orig, eps0, keep_weights)` matching [`FlowOutpaintDevice`].
pub type FlowOutpaintHost = (HostTensor, HostTensor, HostTensor);

const HEADER_BYTES: usize = 12;
const FLOW_OUTPAINT_Z0: &str = "__flow_outpaint_z_orig";
const FLOW_OUTPAINT_EPS0: &str = "__flow_outpaint_eps0";
const FLOW_OUTPAINT_KEEP: &str = "__flow_outpaint_keep";

#[inline]
fn invalid_op(op: &str, detail: impl ToString) -> AuthorError {
    AuthorError::InvalidOp { op: op.to_owned(), detail: detail.to_string() }
}

#[inline]
fn invalid_shape(op: &str, detail: impl ToString) -> AuthorError {
    AuthorError::InvalidShape { op: op.to_owned(), detail: detail.to_string() }
}

/// Expected tensor element type constraint on checkpoint resume.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorDtypeCheck {
    Exact(DType),
    /// Accepts `Bf16`, `Fp16`, or `F32`.
    AnyFloat,
}

impl TensorDtypeCheck {
    #[inline]
    pub fn matches(self, dt: DType) -> bool {
        match self {
            Self::Exact(expected) => dt == expected,
            Self::AnyFloat => matches!(dt, DType::Bf16 | DType::Fp16 | DType::F32),
        }
    }
}

impl fmt::Display for TensorDtypeCheck {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Exact(dt) => write!(f, "{dt:?}"),
            Self::AnyFloat => f.write_str("float (Bf16/Fp16/F32)"),
        }
    }
}

/// Canonical per-tensor header entry recorded in a step checkpoint envelope.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepCheckpointTensorMeta {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: DType,
    pub byte_len: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct StepCheckpointBlobMeta {
    name: String,
    byte_len: u64,
}

#[derive(Serialize, Deserialize)]
struct StepCheckpointEnvelope<M> {
    kind: String,
    next_step: usize,
    total_steps: usize,
    meta: M,
    tensors: Vec<StepCheckpointTensorMeta>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    blobs: Vec<StepCheckpointBlobMeta>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    outpaint_mask_len: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    edit_source_dims: Option<(usize, usize, usize)>,
}

// ============================================================================
// Shared Fail-Closed Validation Helpers
// ============================================================================

/// Checked `usize` area `h * w` for latent grids and pixel canvases.
pub fn checked_grid_area(h: u32, w: u32, op: &str) -> AuthorResult<usize> {
    usize::try_from(h)
        .ok()
        .and_then(|hu| usize::try_from(w).ok().and_then(|wu| hu.checked_mul(wu)))
        .ok_or_else(|| invalid_shape(op, format!("grid/canvas {h}x{w} overflows usize")))
}

/// Validate checkpoint reference grid count, per-grid divisibility by `cell_divisor`, positive
/// token count divisible by `token_multiple`, and overflow-safe summed token count.
pub fn validate_ref_grids_tokens(
    ref_grids: &[(u32, u32)],
    expected_count: usize,
    max_count: usize,
    cell_divisor: u32,
    token_multiple: usize,
    op: &str,
) -> AuthorResult<usize> {
    if ref_grids.len() != expected_count || ref_grids.len() > max_count {
        return Err(invalid_op(
            op,
            format!("checkpoint ref count {} != expected {expected_count} (max {max_count})", ref_grids.len()),
        ));
    }
    let mut total = 0usize;
    for &(h, w) in ref_grids {
        if h == 0 || w == 0 || cell_divisor == 0 || !h.is_multiple_of(cell_divisor) || !w.is_multiple_of(cell_divisor) {
            return Err(invalid_shape(
                op,
                format!("checkpoint reference grid {h}x{w} must be positive multiple of {cell_divisor}"),
            ));
        }
        let tokens = checked_grid_area(h / cell_divisor, w / cell_divisor, op)?;
        if tokens == 0 || token_multiple == 0 || !tokens.is_multiple_of(token_multiple) {
            return Err(invalid_shape(
                op,
                format!("checkpoint reference grid {h}x{w} ({tokens} tokens) must be positive multiple of {token_multiple}"),
            ));
        }
        total = total
            .checked_add(tokens)
            .ok_or_else(|| invalid_shape(op, "checkpoint total reference tokens overflow usize"))?;
    }
    Ok(total)
}

/// Validate a [`HostTensor`] matches `expected_shape` and `dtype` constraint.
pub fn expect_tensor(
    tensor: &HostTensor,
    expected_shape: &[usize],
    dtype: TensorDtypeCheck,
    op: &str,
    name: &str,
) -> AuthorResult<()> {
    if !dtype.matches(tensor.dtype()) || tensor.shape() != expected_shape {
        return Err(invalid_shape(
            op,
            format!("checkpoint tensor {name:?} {:?} ({:?}) != expected {expected_shape:?} ({dtype})", tensor.shape(), tensor.dtype()),
        ));
    }
    Ok(())
}

/// Validate a [`HostTensor`] has exact `expected_shape` and `expected_dtype`.
pub fn expect_exact_tensor(
    tensor: &HostTensor,
    expected_shape: &[usize],
    expected_dtype: DType,
    op: &str,
    name: &str,
) -> AuthorResult<()> {
    expect_tensor(tensor, expected_shape, TensorDtypeCheck::Exact(expected_dtype), op, name)
}

/// Validate a [`HostTensor`] has exact `expected_shape` and a floating-point dtype (`Bf16`/`Fp16`/`F32`).
pub fn expect_tensor_shape_and_float(
    tensor: &HostTensor,
    expected_shape: &[usize],
    op: &str,
    name: &str,
) -> AuthorResult<()> {
    expect_tensor(tensor, expected_shape, TensorDtypeCheck::AnyFloat, op, name)
}

/// Validate a 2D `[S, expected_dim]` or 3D `[1, S, expected_dim]` sequence tensor with `S > 0`,
/// optional exact `expected_seq` / `max_seq`, and `dtype` constraint, returning `S`.
pub fn expect_seq_tensor(
    tensor: &HostTensor,
    expected_dim: usize,
    expected_seq: Option<usize>,
    max_seq: Option<usize>,
    dtype: TensorDtypeCheck,
    op: &str,
    name: &str,
) -> AuthorResult<usize> {
    if !dtype.matches(tensor.dtype()) {
        return Err(invalid_shape(op, format!("checkpoint tensor {name:?} dtype {:?} != expected {dtype}", tensor.dtype())));
    }
    let seq = match tensor.shape() {
        &[s, d] | &[1, s, d] if d == expected_dim && s > 0 && max_seq.is_none_or(|m| s <= m) => s,
        other => {
            return Err(invalid_shape(
                op,
                format!("checkpoint tensor {name:?} shape {other:?} != [S>0, {expected_dim}] or [1, S>0, {expected_dim}]"),
            ));
        }
    };
    if let Some(exp) = expected_seq
        && seq != exp
    {
        return Err(invalid_shape(op, format!("checkpoint tensor {name:?} seq {seq} != metadata seq {exp}")));
    }
    Ok(seq)
}

/// Validate host-side rectified-flow outpaint triple `(z_orig, eps0, keep_weights)` shapes and `F32` dtypes.
pub fn expect_flow_outpaint_host(blend: &FlowOutpaintHost, rows: usize, channels: usize, op: &str) -> AuthorResult<()> {
    let (z0, eps0, kw) = blend;
    expect_exact_tensor(z0, &[rows, channels], DType::F32, op, FLOW_OUTPAINT_Z0)?;
    expect_exact_tensor(eps0, &[rows, channels], DType::F32, op, FLOW_OUTPAINT_EPS0)?;
    expect_exact_tensor(kw, &[rows, 1], DType::F32, op, FLOW_OUTPAINT_KEEP)
}

/// Validate optional outpaint mask & `SourceImage` dimensions against `(canvas_w, canvas_h)`.
pub fn validate_outpaint_artifacts(
    outpaint_mask: Option<&[u8]>,
    edit_source: Option<&SourceImage>,
    canvas_w: u32,
    canvas_h: u32,
    allowed: bool,
    op: &str,
) -> AuthorResult<()> {
    if !allowed && (outpaint_mask.is_some() || edit_source.is_some()) {
        return Err(invalid_op(op, "unexpected outpaint_mask/edit_source in checkpoint for non-outpaint request"));
    }
    let canvas_pixels = checked_grid_area(canvas_h, canvas_w, op)?;
    if let Some(mask) = outpaint_mask
        && mask.len() != canvas_pixels
    {
        return Err(invalid_shape(op, format!("checkpoint outpaint_mask len {} != canvas pixels {canvas_pixels}", mask.len())));
    }
    if let Some(src) = edit_source
        && (src.width != canvas_w as usize || src.height != canvas_h as usize)
    {
        return Err(invalid_shape(op, format!("checkpoint edit_source {}x{} != canvas {canvas_w}x{canvas_h}", src.width, src.height)));
    }
    Ok(())
}

// ============================================================================
// StepCheckpointWriter
// ============================================================================

/// Fail-closed writer packing typed model metadata `M`, named [`HostTensor`]s, optional
/// [`FlowOutpaintDevice`] triples, optional outpaint `(mask, SourceImage)` artifacts, and named
/// raw blobs into one framed byte vector.
pub struct StepCheckpointWriter<M> {
    kind: &'static str,
    next_step: usize,
    total_steps: usize,
    meta: M,
    tensor_metas: Vec<StepCheckpointTensorMeta>,
    tensor_bytes: Vec<Vec<u8>>,
    blob_metas: Vec<StepCheckpointBlobMeta>,
    blob_bytes: Vec<Vec<u8>>,
    outpaint_mask: Option<Vec<u8>>,
    edit_source: Option<(usize, usize, usize, Vec<u8>)>,
}

impl<M: Serialize> StepCheckpointWriter<M> {
    pub fn new(kind: &'static str, next_step: usize, total_steps: usize, meta: M) -> Self {
        Self {
            kind,
            next_step,
            total_steps,
            meta,
            tensor_metas: Vec::new(),
            tensor_bytes: Vec::new(),
            blob_metas: Vec::new(),
            blob_bytes: Vec::new(),
            outpaint_mask: None,
            edit_source: None,
        }
    }

    fn push_owned_host_tensor(&mut self, name: &str, tensor: HostTensor) -> AuthorResult<&mut Self> {
        let op = format!("{}::pack_step_checkpoint", self.kind);
        if name.is_empty() || self.tensor_metas.iter().any(|t| t.name == name) {
            return Err(invalid_op(&op, format!("invalid or duplicate checkpoint tensor name {name:?}")));
        }
        if tensor.layout() != Layout::Contiguous {
            return Err(invalid_op(&op, format!("checkpoint tensor {name:?} must be contiguous (got {:?})", tensor.layout())));
        }
        let (shape, dtype, bytes) = (tensor.shape().to_vec(), tensor.dtype(), tensor.into_bytes());
        self.tensor_metas.push(StepCheckpointTensorMeta {
            name: name.to_owned(),
            shape,
            dtype,
            byte_len: bytes.len() as u64,
        });
        self.tensor_bytes.push(bytes);
        Ok(self)
    }

    pub fn push_host_tensor(&mut self, name: &str, tensor: &HostTensor) -> AuthorResult<&mut Self> {
        self.push_owned_host_tensor(name, tensor.clone())
    }

    pub fn push_opt_host_tensor(&mut self, name: &str, tensor: Option<&HostTensor>) -> AuthorResult<&mut Self> {
        if let Some(t) = tensor {
            self.push_host_tensor(name, t)?;
        }
        Ok(self)
    }

    pub async fn push_tensor<'r>(&mut self, req: &mut Request<'r>, name: &str, tensor: &Tensor<'r>) -> AuthorResult<&mut Self> {
        let ht = req.readback(tensor).await?;
        self.push_owned_host_tensor(name, ht)
    }

    pub async fn push_opt_tensor<'r>(&mut self, req: &mut Request<'r>, name: &str, tensor: Option<&Tensor<'r>>) -> AuthorResult<&mut Self> {
        if let Some(t) = tensor {
            self.push_tensor(req, name, t).await?;
        }
        Ok(self)
    }

    pub fn push_flow_outpaint_host(&mut self, blend: Option<&FlowOutpaintHost>) -> AuthorResult<&mut Self> {
        if let Some((z0, eps0, kw)) = blend {
            self.push_host_tensor(FLOW_OUTPAINT_Z0, z0)?;
            self.push_host_tensor(FLOW_OUTPAINT_EPS0, eps0)?;
            self.push_host_tensor(FLOW_OUTPAINT_KEEP, kw)?;
        }
        Ok(self)
    }

    pub async fn push_flow_outpaint<'r>(&mut self, req: &mut Request<'r>, blend: Option<&FlowOutpaintDevice<'r>>) -> AuthorResult<&mut Self> {
        if let Some((z0, eps0, kw)) = blend {
            self.push_tensor(req, FLOW_OUTPAINT_Z0, z0).await?;
            self.push_tensor(req, FLOW_OUTPAINT_EPS0, eps0).await?;
            self.push_tensor(req, FLOW_OUTPAINT_KEEP, kw).await?;
        }
        Ok(self)
    }

    pub fn push_blob(&mut self, name: &str, bytes: &[u8]) -> AuthorResult<&mut Self> {
        let op = format!("{}::pack_step_checkpoint", self.kind);
        if name.is_empty() || self.blob_metas.iter().any(|b| b.name == name) {
            return Err(invalid_op(&op, format!("invalid or duplicate checkpoint blob name {name:?}")));
        }
        self.blob_metas.push(StepCheckpointBlobMeta { name: name.to_owned(), byte_len: bytes.len() as u64 });
        self.blob_bytes.push(bytes.to_vec());
        Ok(self)
    }

    pub fn push_bool_mask(&mut self, name: &str, mask: &[bool]) -> AuthorResult<&mut Self> {
        let encoded: Vec<u8> = mask.iter().map(|&b| u8::from(b)).collect();
        self.push_blob(name, &encoded)
    }

    pub fn push_opt_bool_mask(&mut self, name: &str, mask: Option<&[bool]>) -> AuthorResult<&mut Self> {
        if let Some(m) = mask {
            self.push_bool_mask(name, m)?;
        }
        Ok(self)
    }

    pub fn push_outpaint_artifacts(&mut self, outpaint_mask: Option<&[u8]>, edit_source: Option<&SourceImage>) -> AuthorResult<&mut Self> {
        let op = format!("{}::pack_step_checkpoint", self.kind);
        if let Some(mask) = outpaint_mask {
            if self.outpaint_mask.is_some() {
                return Err(invalid_op(&op, "duplicate outpaint_mask in checkpoint"));
            }
            self.outpaint_mask = Some(mask.to_vec());
        }
        if let Some(src) = edit_source {
            if self.edit_source.is_some() {
                return Err(invalid_op(&op, "duplicate edit_source in checkpoint"));
            }
            let expected = matches!(src.channels, 3 | 4)
                .then(|| src.width.checked_mul(src.height).and_then(|px| px.checked_mul(src.channels)))
                .flatten();
            if src.width == 0 || src.height == 0 || expected != Some(src.pixels.len()) {
                return Err(invalid_shape(
                    &op,
                    format!("invalid edit_source {}x{}x{} ({} B)", src.width, src.height, src.channels, src.pixels.len()),
                ));
            }
            self.edit_source = Some((src.width, src.height, src.channels, src.pixels.clone()));
        }
        Ok(self)
    }

    pub fn finish(self) -> AuthorResult<Vec<u8>> {
        let op = format!("{}::pack_step_checkpoint", self.kind);
        if self.next_step == 0 || self.next_step >= self.total_steps {
            return Err(invalid_op(&op, format!("checkpoint step {}/{} must satisfy 1 <= next_step < total_steps", self.next_step, self.total_steps)));
        }
        let env = StepCheckpointEnvelope {
            kind: self.kind.to_owned(),
            next_step: self.next_step,
            total_steps: self.total_steps,
            meta: self.meta,
            tensors: self.tensor_metas,
            blobs: self.blob_metas,
            outpaint_mask_len: self.outpaint_mask.as_ref().map(|m| m.len() as u64),
            edit_source_dims: self.edit_source.as_ref().map(|(w, h, c, _)| (*w, *h, *c)),
        };
        let mut w = BinaryPacketWriter::new(&env).map_err(|e| invalid_op(&op, e))?;
        for bytes in &self.tensor_bytes {
            w.push_bytes(bytes);
        }
        for bytes in &self.blob_bytes {
            w.push_bytes(bytes);
        }
        if let Some(ref mask) = self.outpaint_mask {
            w.push_bytes(mask);
        }
        if let Some((_, _, _, ref pixels)) = self.edit_source {
            w.push_bytes(pixels);
        }
        let payload = w.finish();
        let mut out = Vec::with_capacity(HEADER_BYTES + payload.len());
        out.extend_from_slice(&STEP_CHECKPOINT_MAGIC);
        out.extend_from_slice(&STEP_CHECKPOINT_FORMAT_VERSION.to_le_bytes());
        out.extend_from_slice(&payload);
        Ok(out)
    }

    /// Pack and commit atomically via [`Request::finish_paused`]. Always terminates with
    /// `Err(AuthorError::Paused { .. })` on success.
    pub fn finish_paused(self, req: &mut Request<'_>) -> AuthorResult<Infallible> {
        let (kind, next_step, total_steps) = (self.kind, self.next_step, self.total_steps);
        let bytes = self.finish()?;
        req.finish_paused(&bytes, next_step, total_steps)?;
        Err(invalid_op(&format!("{kind}::finish_paused"), "finish_paused unexpectedly returned Ok"))
    }
}

// ============================================================================
// StepCheckpointReader
// ============================================================================

/// Fail-closed reader validating magic, format version, `expected_kind`,
/// `1 <= next_step < expected_total_steps`, checked tensor bounds, and every expected tensor/blob
/// BEFORE any GPU allocation.
pub struct StepCheckpointReader<M> {
    pub next_step: usize,
    pub total_steps: usize,
    pub meta: M,
    kind: &'static str,
    tensors: BTreeMap<String, HostTensor>,
    blobs: BTreeMap<String, Vec<u8>>,
    outpaint_mask: Option<Vec<u8>>,
    edit_source: Option<SourceImage>,
}

impl<M: DeserializeOwned> StepCheckpointReader<M> {
    pub fn open(raw: &[u8], expected_kind: &'static str, expected_total_steps: usize) -> AuthorResult<Self> {
        let op = format!("{expected_kind}::unpack_step_checkpoint");
        if raw.len() < HEADER_BYTES {
            return Err(invalid_op(&op, "truncated step checkpoint header"));
        }
        if raw[..8] != STEP_CHECKPOINT_MAGIC {
            return Err(invalid_op(&op, "invalid step checkpoint magic"));
        }
        let version = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
        if version != STEP_CHECKPOINT_FORMAT_VERSION {
            return Err(invalid_op(&op, format!("unsupported step checkpoint version {version} (expected {STEP_CHECKPOINT_FORMAT_VERSION})")));
        }
        let (env, mut r) = BinaryPacketReader::open::<StepCheckpointEnvelope<M>>(&raw[HEADER_BYTES..])
            .map_err(|e| invalid_op(&op, e))?;
        if env.kind != expected_kind {
            return Err(invalid_op(&op, format!("checkpoint kind {:?} != expected {expected_kind:?}", env.kind)));
        }
        if env.total_steps != expected_total_steps || env.next_step == 0 || env.next_step >= expected_total_steps {
            return Err(invalid_op(
                &op,
                format!("checkpoint step {}/{} must satisfy 1 <= next_step < expected_total_steps {expected_total_steps}", env.next_step, env.total_steps),
            ));
        }

        let read_checked = |r: &mut BinaryPacketReader<'_>, label: &str, expected_len: u64, shape_err: bool| -> AuthorResult<Vec<u8>> {
            let bytes = r.next_bytes().map_err(|e| invalid_op(&op, e))?;
            if bytes.len() as u64 != expected_len {
                let msg = format!("checkpoint {label} payload {} B != header {expected_len} B", bytes.len());
                return Err(if shape_err { invalid_shape(&op, msg) } else { invalid_op(&op, msg) });
            }
            Ok(bytes.to_vec())
        };

        let mut tensors = BTreeMap::new();
        for tm in env.tensors {
            if tm.name.is_empty() || tensors.contains_key(&tm.name) {
                return Err(invalid_op(&op, format!("invalid or duplicate checkpoint tensor name {:?}", tm.name)));
            }
            let desc = TensorDesc::contiguous(tm.shape, tm.dtype);
            let expected_bytes = desc.byte_len()?;
            if tm.byte_len != expected_bytes {
                return Err(invalid_shape(&op, format!("checkpoint tensor {:?} header byte_len {} != {expected_bytes}", tm.name, tm.byte_len)));
            }
            let bytes = read_checked(&mut r, &format!("tensor {:?}", tm.name), tm.byte_len, true)?;
            tensors.insert(tm.name, HostTensor::from_raw(desc, bytes)?);
        }

        let mut blobs = BTreeMap::new();
        for bm in env.blobs {
            if bm.name.is_empty() || blobs.contains_key(&bm.name) {
                return Err(invalid_op(&op, format!("invalid or duplicate checkpoint blob name {:?}", bm.name)));
            }
            let bytes = read_checked(&mut r, &format!("blob {:?}", bm.name), bm.byte_len, false)?;
            blobs.insert(bm.name, bytes);
        }

        let outpaint_mask = env
            .outpaint_mask_len
            .map(|len| read_checked(&mut r, "outpaint_mask", len, false))
            .transpose()?;

        let edit_source = if let Some((width, height, channels)) = env.edit_source_dims {
            let pixels = r.next_bytes().map_err(|e| invalid_op(&op, e))?.to_vec();
            let src = match channels {
                3 => SourceImage::rgb8(width, height, pixels),
                4 => SourceImage::rgba8(width, height, pixels),
                other => return Err(invalid_op(&op, format!("unsupported checkpoint edit_source channels {other}"))),
            }
            .map_err(|e| invalid_op(&op, e))?;
            Some(src)
        } else {
            None
        };

        r.finish().map_err(|e| invalid_op(&op, e))?;
        Ok(Self {
            next_step: env.next_step,
            total_steps: env.total_steps,
            meta: env.meta,
            kind: expected_kind,
            tensors,
            blobs,
            outpaint_mask,
            edit_source,
        })
    }
}

impl<M> StepCheckpointReader<M> {
    fn op_name(&self) -> String {
        format!("{}::resume_checkpoint", self.kind)
    }

    pub fn take_host_tensor(&mut self, name: &str, expected_shape: &[usize], dtype: TensorDtypeCheck) -> AuthorResult<HostTensor> {
        let op = self.op_name();
        let ht = self.tensors.remove(name).ok_or_else(|| invalid_op(&op, format!("missing required checkpoint tensor {name:?}")))?;
        expect_tensor(&ht, expected_shape, dtype, &op, name)?;
        Ok(ht)
    }

    pub fn take_opt_host_tensor(&mut self, name: &str, expected_shape: &[usize], dtype: TensorDtypeCheck) -> AuthorResult<Option<HostTensor>> {
        let op = self.op_name();
        let Some(ht) = self.tensors.remove(name) else {
            return Ok(None);
        };
        expect_tensor(&ht, expected_shape, dtype, &op, name)?;
        Ok(Some(ht))
    }

    pub fn take_seq_host_tensor(
        &mut self,
        name: &str,
        expected_dim: usize,
        expected_seq: Option<usize>,
        max_seq: Option<usize>,
        dtype: TensorDtypeCheck,
    ) -> AuthorResult<(HostTensor, usize)> {
        let op = self.op_name();
        let ht = self.tensors.remove(name).ok_or_else(|| invalid_op(&op, format!("missing required checkpoint tensor {name:?}")))?;
        let seq = expect_seq_tensor(&ht, expected_dim, expected_seq, max_seq, dtype, &op, name)?;
        Ok((ht, seq))
    }

    pub fn take_flow_outpaint_host(&mut self, rows: usize, channels: usize, allowed: bool) -> AuthorResult<Option<FlowOutpaintHost>> {
        let op = self.op_name();
        match (
            self.tensors.remove(FLOW_OUTPAINT_Z0),
            self.tensors.remove(FLOW_OUTPAINT_EPS0),
            self.tensors.remove(FLOW_OUTPAINT_KEEP),
        ) {
            (None, None, None) => Ok(None),
            (Some(z0), Some(eps0), Some(kw)) => {
                if !allowed {
                    return Err(invalid_op(&op, "unexpected flow_outpaint in checkpoint"));
                }
                let blend = (z0, eps0, kw);
                expect_flow_outpaint_host(&blend, rows, channels, &op)?;
                Ok(Some(blend))
            }
            _ => Err(invalid_op(&op, "incomplete flow_outpaint tensors in checkpoint")),
        }
    }

    pub fn take_blob(&mut self, name: &str) -> AuthorResult<Option<Vec<u8>>> {
        Ok(self.blobs.remove(name))
    }

    pub fn take_bool_mask(&mut self, name: &str, expected_len: usize) -> AuthorResult<Option<Vec<bool>>> {
        let op = self.op_name();
        let Some(bytes) = self.blobs.remove(name) else {
            return Ok(None);
        };
        if bytes.len() != expected_len {
            return Err(invalid_shape(&op, format!("checkpoint bool mask {name:?} len {} != expected {expected_len}", bytes.len())));
        }
        let mut mask = Vec::with_capacity(bytes.len());
        for &b in &bytes {
            match b {
                0 => mask.push(false),
                1 => mask.push(true),
                other => return Err(invalid_op(&op, format!("invalid bool mask {name:?} byte {other}"))),
            }
        }
        Ok(Some(mask))
    }

    pub fn take_outpaint_artifacts(&mut self, canvas_w: u32, canvas_h: u32, allowed: bool) -> AuthorResult<(Option<Vec<u8>>, Option<SourceImage>)> {
        let op = self.op_name();
        let (mask, src) = (self.outpaint_mask.take(), self.edit_source.take());
        validate_outpaint_artifacts(mask.as_deref(), src.as_ref(), canvas_w, canvas_h, allowed, &op)?;
        Ok((mask, src))
    }

    /// Fail closed if any packed tensor, blob, or outpaint artifact was left unconsumed, returning `meta`.
    pub fn finish(self) -> AuthorResult<M> {
        let op = self.op_name();
        if !self.tensors.is_empty() {
            let extra: Vec<&str> = self.tensors.keys().map(String::as_str).collect();
            return Err(invalid_op(&op, format!("unexpected unconsumed checkpoint tensors: {extra:?}")));
        }
        if !self.blobs.is_empty() {
            let extra: Vec<&str> = self.blobs.keys().map(String::as_str).collect();
            return Err(invalid_op(&op, format!("unexpected unconsumed checkpoint blobs: {extra:?}")));
        }
        if self.outpaint_mask.is_some() || self.edit_source.is_some() {
            return Err(invalid_op(&op, "unexpected unconsumed outpaint artifacts in checkpoint"));
        }
        Ok(self.meta)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
    struct TestMeta {
        seed: u64,
        tag: String,
    }

    fn sample_meta() -> TestMeta {
        TestMeta { seed: 42, tag: "demo".into() }
    }

    fn build_raw_envelope<M: Serialize>(
        magic: [u8; 8],
        version: u32,
        env: &StepCheckpointEnvelope<M>,
        payloads: &[&[u8]],
        trailing: &[u8],
    ) -> Vec<u8> {
        let mut w = BinaryPacketWriter::new(env).unwrap();
        for p in payloads {
            w.push_bytes(p);
        }
        let body = w.finish();
        let mut out = Vec::with_capacity(HEADER_BYTES + body.len() + trailing.len());
        out.extend_from_slice(&magic);
        out.extend_from_slice(&version.to_le_bytes());
        out.extend_from_slice(&body);
        out.extend_from_slice(trailing);
        out
    }

    #[test]
    fn roundtrip_tensors_flow_outpaint_bool_mask_and_source_images_bit_exact() {
        let latent = HostTensor::from_f32(&[0.25, -0.5, 1.5, -2.0, 0.1, 0.2, 0.3, 0.4], [2, 4]).unwrap();
        let text_bf16 = HostTensor::from_f32_as(&[1.0_f32; 12], [1, 3, 4], DType::Bf16).unwrap();
        let text_fp16 = HostTensor::from_f32_as(&[-0.5_f32; 8], [2, 4], DType::Fp16).unwrap();
        let z0 = HostTensor::from_f32(&[0.5; 8], [2, 4]).unwrap();
        let eps0 = HostTensor::from_f32(&[-0.25; 8], [2, 4]).unwrap();
        let kw = HostTensor::from_f32(&[1.0, 0.0], [2, 1]).unwrap();
        let pad_mask = vec![false, true, false];
        let out_mask = vec![255u8, 0, 128, 255];

        for src in [
            SourceImage::rgb8(2, 2, vec![77u8; 12]).unwrap(),
            SourceImage::rgba8(2, 2, vec![42u8; 16]).unwrap(),
        ] {
            let mut w = StepCheckpointWriter::new("test-model", 3, 8, sample_meta());
            w.push_host_tensor("latent", &latent).unwrap();
            w.push_host_tensor("text_bf16", &text_bf16).unwrap();
            w.push_host_tensor("text_fp16", &text_fp16).unwrap();
            w.push_flow_outpaint_host(Some(&(z0.clone(), eps0.clone(), kw.clone()))).unwrap();
            w.push_bool_mask("pad_mask", &pad_mask).unwrap();
            w.push_blob("extra", b"raw-blob").unwrap();
            w.push_outpaint_artifacts(Some(&out_mask), Some(&src)).unwrap();
            let raw = w.finish().unwrap();

            let mut r = StepCheckpointReader::<TestMeta>::open(&raw, "test-model", 8).unwrap();
            assert_eq!((r.next_step, r.total_steps), (3, 8));
            assert_eq!(r.take_host_tensor("latent", &[2, 4], TensorDtypeCheck::Exact(DType::F32)).unwrap(), latent);
            assert_eq!(r.take_seq_host_tensor("text_bf16", 4, Some(3), Some(8), TensorDtypeCheck::AnyFloat).unwrap(), (text_bf16.clone(), 3));
            assert_eq!(r.take_seq_host_tensor("text_fp16", 4, Some(2), None, TensorDtypeCheck::AnyFloat).unwrap(), (text_fp16.clone(), 2));
            assert_eq!(r.take_flow_outpaint_host(2, 4, true).unwrap(), Some((z0.clone(), eps0.clone(), kw.clone())));
            assert_eq!(r.take_bool_mask("pad_mask", 3).unwrap(), Some(pad_mask.clone()));
            assert_eq!(r.take_blob("extra").unwrap().as_deref(), Some(&b"raw-blob"[..]));
            let (dec_mask, dec_src) = r.take_outpaint_artifacts(2, 2, true).unwrap();
            assert_eq!(dec_mask.as_deref(), Some(out_mask.as_slice()));
            assert_eq!(dec_src.as_ref(), Some(&src));
            assert_eq!(r.finish().unwrap(), sample_meta());
        }
    }

    #[test]
    fn rejects_corrupt_headers_version_kind_steps_overflow_trailing_and_unconsumed() {
        let latent = HostTensor::from_f32(&[1.0, 2.0, 3.0, 4.0], [2, 2]).unwrap();
        let mut w = StepCheckpointWriter::new("model-a", 2, 6, sample_meta());
        w.push_host_tensor("latent", &latent).unwrap();
        let valid = w.finish().unwrap();

        // Truncated header/payload, wrong magic, wrong version, wrong kind, wrong total_steps, trailing junk.
        assert!(StepCheckpointReader::<TestMeta>::open(&[], "model-a", 6).is_err());
        assert!(StepCheckpointReader::<TestMeta>::open(&valid[..11], "model-a", 6).is_err());
        assert!(StepCheckpointReader::<TestMeta>::open(&valid[..valid.len() - 3], "model-a", 6).is_err());
        let mut bad_magic = valid.clone();
        bad_magic[0] ^= 0xff;
        assert!(StepCheckpointReader::<TestMeta>::open(&bad_magic, "model-a", 6).is_err());
        let mut bad_ver = valid.clone();
        bad_ver[8..12].copy_from_slice(&99u32.to_le_bytes());
        assert!(StepCheckpointReader::<TestMeta>::open(&bad_ver, "model-a", 6).is_err());
        assert!(StepCheckpointReader::<TestMeta>::open(&valid, "model-b", 6).is_err());
        assert!(StepCheckpointReader::<TestMeta>::open(&valid, "model-a", 8).is_err());
        let mut trailing = valid.clone();
        trailing.extend_from_slice(b"junk");
        assert!(StepCheckpointReader::<TestMeta>::open(&trailing, "model-a", 6).is_err());

        // Out-of-range next_step rejected on both write and adversarial read.
        for bad_step in [0usize, 6usize, 99usize] {
            assert!(StepCheckpointWriter::new("model-a", bad_step, 6, sample_meta()).finish().is_err());
            let env = StepCheckpointEnvelope {
                kind: "model-a".into(), next_step: bad_step, total_steps: 6, meta: sample_meta(),
                tensors: vec![], blobs: vec![], outpaint_mask_len: None, edit_source_dims: None,
            };
            let raw = build_raw_envelope(STEP_CHECKPOINT_MAGIC, STEP_CHECKPOINT_FORMAT_VERSION, &env, &[], &[]);
            assert!(StepCheckpointReader::<TestMeta>::open(&raw, "model-a", 6).is_err());
        }

        // Shape overflow and header/payload byte_len spoofing fail closed.
        for (shape, byte_len, payload) in [
            (vec![usize::MAX, 2], 16u64, vec![0u8; 16]),
            (vec![2, 2], 8u64, vec![0u8; 8]),
            (vec![2, 2], 16u64, vec![0u8; 12]),
        ] {
            let env = StepCheckpointEnvelope {
                kind: "model-a".into(), next_step: 1, total_steps: 4, meta: sample_meta(),
                tensors: vec![StepCheckpointTensorMeta { name: "latent".into(), shape, dtype: DType::F32, byte_len }],
                blobs: vec![], outpaint_mask_len: None, edit_source_dims: None,
            };
            let raw = build_raw_envelope(STEP_CHECKPOINT_MAGIC, STEP_CHECKPOINT_FORMAT_VERSION, &env, &[payload.as_slice()], &[]);
            assert!(StepCheckpointReader::<TestMeta>::open(&raw, "model-a", 4).is_err());
        }

        // Duplicate tensor names & invalid SourceImage dims/channels fail closed.
        let mut dup_w = StepCheckpointWriter::new("model-a", 1, 4, sample_meta());
        dup_w.push_host_tensor("latent", &latent).unwrap();
        assert!(dup_w.push_host_tensor("latent", &latent).is_err());
        let dup_env = StepCheckpointEnvelope {
            kind: "model-a".into(), next_step: 1, total_steps: 4, meta: sample_meta(),
            tensors: vec![
                StepCheckpointTensorMeta { name: "x".into(), shape: vec![1], dtype: DType::F32, byte_len: 4 },
                StepCheckpointTensorMeta { name: "x".into(), shape: vec![1], dtype: DType::F32, byte_len: 4 },
            ],
            blobs: vec![], outpaint_mask_len: None, edit_source_dims: None,
        };
        let z4 = [0u8; 4];
        let dup_raw = build_raw_envelope(STEP_CHECKPOINT_MAGIC, STEP_CHECKPOINT_FORMAT_VERSION, &dup_env, &[z4.as_slice(), z4.as_slice()], &[]);
        assert!(StepCheckpointReader::<TestMeta>::open(&dup_raw, "model-a", 4).is_err());

        for (dims, pixels) in [((2usize, 2usize, 5usize), vec![0u8; 20]), ((2, 2, 4), vec![0u8; 12]), ((0, 2, 3), vec![])] {
            let env = StepCheckpointEnvelope {
                kind: "model-a".into(), next_step: 1, total_steps: 4, meta: sample_meta(),
                tensors: vec![], blobs: vec![], outpaint_mask_len: None, edit_source_dims: Some(dims),
            };
            let raw = build_raw_envelope(STEP_CHECKPOINT_MAGIC, STEP_CHECKPOINT_FORMAT_VERSION, &env, &[pixels.as_slice()], &[]);
            assert!(StepCheckpointReader::<TestMeta>::open(&raw, "model-a", 4).is_err());
        }

        // Unconsumed tensors, wrong shape/dtype, invalid bool byte, partial flow_outpaint, disallowed outpaint.
        assert!(StepCheckpointReader::<TestMeta>::open(&valid, "model-a", 6).unwrap().finish().is_err());
        assert!(StepCheckpointReader::<TestMeta>::open(&valid, "model-a", 6).unwrap().take_host_tensor("latent", &[2, 2], TensorDtypeCheck::Exact(DType::Bf16)).is_err());
        assert!(StepCheckpointReader::<TestMeta>::open(&valid, "model-a", 6).unwrap().take_host_tensor("latent", &[1, 4], TensorDtypeCheck::Exact(DType::F32)).is_err());

        let u8_t = HostTensor::from_raw(TensorDesc::contiguous(vec![2, 2], DType::U8), vec![0u8; 4]).unwrap();
        let mut w_bad = StepCheckpointWriter::new("model-a", 1, 4, sample_meta());
        w_bad.push_host_tensor("t", &u8_t).unwrap();
        w_bad.push_host_tensor(FLOW_OUTPAINT_Z0, &latent).unwrap();
        w_bad.push_blob("mask", &[0u8, 2u8]).unwrap();
        w_bad.push_outpaint_artifacts(Some(&[255u8; 4]), None).unwrap();
        let raw_bad = w_bad.finish().unwrap();

        let mut r = StepCheckpointReader::<TestMeta>::open(&raw_bad, "model-a", 4).unwrap();
        assert!(r.take_host_tensor("t", &[2, 2], TensorDtypeCheck::AnyFloat).is_err());
        assert!(r.take_flow_outpaint_host(2, 2, true).is_err());
        assert!(r.take_bool_mask("mask", 2).is_err());
        assert!(r.take_outpaint_artifacts(2, 2, false).is_err());
        assert!(validate_ref_grids_tokens(&[(u32::MAX, u32::MAX)], 1, 16, 1, 1, "test").is_err());
    }
}
