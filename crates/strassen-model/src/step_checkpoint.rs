//! Fail-closed step-boundary pause/resume checkpoint codec (`cr-497`, `cr-499`).
//!
//! Compact, model-agnostic, `#![forbid(unsafe_code)]` framed container shared across resumable
//! Strassen models:
//!
//! ```text
//! [8 B magic: "COZYSC01"][4 B version: u32 LE][BinaryPacketWriter(envelope, tensor/blob payloads...)]
//! ```
//!
//! [`StepCheckpointReader`] validates magic, format version, `kind`,
//! `1 <= next_step < expected_total_steps`, checked tensor element counts/byte lengths,
//! duplicate names, trailing bytes, `SourceImage` channels/dimensions, bool masks, and unconsumed
//! entries BEFORE any GPU allocation.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::convert::Infallible;

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use strassen::prelude::{
    AuthorError, AuthorResult, CompressedRefCoords, DType, HostTensor, Layout,
    RegioneBypassReason, RegionePartition, RegioneSelectionStats, Request, Tensor, TensorDesc,
    validate_compressed_ref_coords,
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
const OUTPAINT_MASK_BLOB: &str = "__outpaint_mask";
const EDIT_SOURCE_BLOB: &str = "__edit_source";
const REGIONE_ACTIVE_MASK_BLOB: &str = "__regione_active_mask";
const REGIONE_BG_ANCHOR_TENSOR: &str = "__regione_x_bg_anchor";
const REGIONE_KV_CAPTURE_TENSOR: &str = "__regione_x_kv_capture";

/// Serializable RegionE phase metadata persisted inside a `cr-497` step-boundary checkpoint
/// (`cr-744`) so runs paused at or after the probe step resume with the exact same active
/// partition, frozen background anchor, and reconstructed `bg_kv` (bit-exact with an unpaused run).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "phase", rename_all = "snake_case")]
pub enum RegionePauseMeta {
    /// Probe already bypassed (or mid-schedule refresh unfroze) back to full canvas.
    Bypassed {
        reason: RegioneBypassReason,
        stats: RegioneSelectionStats,
        #[serde(default)]
        unfrozen_at_refresh: bool,
    },
    /// Probe decided to prune right at `next_step == transition_step`; checkpoint also carries
    /// `__regione_active_mask` (`1 B/token`).
    BeforeTransition {
        stats: RegioneSelectionStats,
    },
    /// Pruning is active (`next_step > transition_step`); checkpoint also carries
    /// `__regione_active_mask` (`1 B/token`), `__regione_x_bg_anchor` (`F32`), and
    /// `__regione_x_kv_capture` (`BF16`) — a few MiB at 4 MP.
    Active {
        kv_capture_step: usize,
        sigma_anchor: f64,
        refresh_performed: bool,
        /// Whether frozen `bg_kv` was stored in FP8 `KvCache` (`true`) vs BF16 tensors (`false`),
        /// preserved across pause/resume for bit-exact determinism.
        #[serde(default)]
        bg_kv_fp8: bool,
        stats: RegioneSelectionStats,
    },
}

/// Device-side RegionE pause payload carried out of a paused denoising loop for checkpoint writing.
pub struct RegionePauseDevice<'r> {
    pub meta: RegionePauseMeta,
    pub active_mask: Option<Vec<bool>>,
    pub x_bg_anchor: Option<Tensor<'r>>,
    pub x_kv_capture: Option<Tensor<'r>>,
}

/// Decoded host-side RegionE pause payload returned by [`StepCheckpointReader::take_regione_pause_state`].
#[derive(Clone, Debug)]
pub struct RegionePauseHost {
    pub meta: RegionePauseMeta,
    pub partition: Option<RegionePartition>,
    pub x_bg_anchor: Option<HostTensor>,
    pub x_kv_capture: Option<HostTensor>,
}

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

#[derive(Serialize, Deserialize)]
struct TensorMeta {
    name: String,
    shape: Vec<usize>,
    dtype: DType,
    byte_len: u64,
}

#[derive(Serialize, Deserialize)]
struct Envelope<M> {
    kind: String,
    next_step: usize,
    total_steps: usize,
    meta: M,
    tensors: Vec<TensorMeta>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    blobs: Vec<(String, u64)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    edit_source_dims: Option<(u32, u32, u8)>,
    /// [`StepCheckpointWriter::in_try`].
    #[serde(default)]
    attempt: u64,
}

/// What a run goes on from, and the try it was paused in; `(0, None)` for a run that begins.
pub fn resumed_try(req: &Request<'_>) -> AuthorResult<(u64, Option<Vec<u8>>)> {
    let Some(raw) = req.resume_checkpoint().map(|b| b.to_vec()) else { return Ok((0, None)) };
    Ok((try_of(&raw)?, Some(raw)))
}

/// Which try a checkpoint was paused in; 0 in one that doesn't say.
pub fn try_of(raw: &[u8]) -> AuthorResult<u64> {
    let op = "step_checkpoint::try_of";
    let envelope = raw.get(HEADER_BYTES..).ok_or_else(|| invalid_op(op, "truncated step checkpoint"))?;
    let (env, _) = BinaryPacketReader::open::<Envelope<serde_json::Value>>(envelope).map_err(|e| invalid_op(op, e))?;
    Ok(env.attempt)
}

/// Checked `usize` area `h * w` for latent grids and pixel canvases.
pub fn checked_grid_area(h: u32, w: u32, op: &str) -> AuthorResult<usize> {
    usize::try_from(h)
        .ok()
        .and_then(|hu| usize::try_from(w).ok().and_then(|wu| hu.checked_mul(wu)))
        .ok_or_else(|| invalid_shape(op, format!("grid/canvas {h}x{w} overflows usize")))
}

/// Validate checkpoint reference grid count, per-grid divisibility by `cell_divisor`, positive
/// token count divisible by `token_multiple`, and overflow-safe summed token count.
pub(crate) fn validate_ref_grids_tokens(
    ref_grids: &[(u32, u32)],
    expected_count: usize,
    max_count: usize,
    cell_divisor: u32,
    token_multiple: usize,
    op: &str,
) -> AuthorResult<usize> {
    if ref_grids.len() != expected_count || ref_grids.len() > max_count {
        return Err(invalid_op(op, format!("checkpoint ref count {} != expected {expected_count} (max {max_count})", ref_grids.len())));
    }
    let mut total = 0usize;
    for &(h, w) in ref_grids {
        if h == 0 || w == 0 || cell_divisor == 0 || !h.is_multiple_of(cell_divisor) || !w.is_multiple_of(cell_divisor) {
            return Err(invalid_shape(op, format!("checkpoint reference grid {h}x{w} must be positive multiple of {cell_divisor}")));
        }
        let tokens = checked_grid_area(h / cell_divisor, w / cell_divisor, op)?;
        if tokens == 0 || token_multiple == 0 || !tokens.is_multiple_of(token_multiple) {
            return Err(invalid_shape(op, format!("checkpoint reference grid {h}x{w} ({tokens} tokens) must be positive multiple of {token_multiple}")));
        }
        total = total
            .checked_add(tokens)
            .ok_or_else(|| invalid_shape(op, "checkpoint total reference tokens overflow usize"))?;
    }
    Ok(total)
}

/// Validate checkpoint reference grids, optional compressed reference coordinates, and optional
/// primary-reference shifted-RoPE offset bounds (`cr-665`) in one fail-closed pass.
#[allow(clippy::too_many_arguments)]
pub fn validate_compressed_ref_grids_and_offset(
    ref_grids: &[(u32, u32)],
    expected_count: usize,
    max_count: usize,
    cell_divisor: u32,
    token_multiple: usize,
    compressed_coords: Option<&[CompressedRefCoords]>,
    primary_ref_rope_offset: Option<(u32, u32)>,
    target_patch_grid: (u32, u32),
    op: &str,
) -> AuthorResult<usize> {
    let raw_tokens = validate_ref_grids_tokens(
        ref_grids,
        expected_count,
        max_count,
        cell_divisor,
        token_multiple,
        op,
    )?;
    let total_tokens = match compressed_coords {
        Some(compressed) => validate_compressed_ref_coords(ref_grids, compressed, cell_divisor)
            .map_err(|e| invalid_shape(op, e))?,
        None => raw_tokens,
    };
    if let Some((ro, co)) = primary_ref_rope_offset {
        let Some(&(rh, rw)) = ref_grids.first() else {
            return Err(invalid_shape(
                op,
                "checkpoint primary_ref_rope_offset present with empty ref_grids",
            ));
        };
        let (pr, pc) = (rh / cell_divisor, rw / cell_divisor);
        let (target_rows, target_cols) = target_patch_grid;
        if ro.checked_add(pr).is_none_or(|end| end > target_rows)
            || co.checked_add(pc).is_none_or(|end| end > target_cols)
        {
            return Err(invalid_shape(
                op,
                format!(
                    "checkpoint primary_ref_rope_offset ({ro}, {co}) + patch grid ({pr}x{pc}) exceeds target ({target_rows}x{target_cols})"
                ),
            ));
        }
    }
    Ok(total_tokens)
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
        return Err(invalid_shape(op, format!("checkpoint tensor {name:?} {:?} ({:?}) != expected {expected_shape:?} ({dtype:?})", tensor.shape(), tensor.dtype())));
    }
    Ok(())
}

/// Validate host-side rectified-flow outpaint triple `(z_orig, eps0, keep_weights)` shapes and `F32` dtypes.
pub fn expect_flow_outpaint_host(blend: &FlowOutpaintHost, rows: usize, channels: usize, op: &str) -> AuthorResult<()> {
    let (z0, eps0, kw) = blend;
    let f32_dt = TensorDtypeCheck::Exact(DType::F32);
    expect_tensor(z0, &[rows, channels], f32_dt, op, FLOW_OUTPAINT_Z0)?;
    expect_tensor(eps0, &[rows, channels], f32_dt, op, FLOW_OUTPAINT_EPS0)?;
    expect_tensor(kw, &[rows, 1], f32_dt, op, FLOW_OUTPAINT_KEEP)
}

fn checked_edit_source_len(w: u32, h: u32, ch: u8, op: &str) -> AuthorResult<usize> {
    if !matches!(ch, 3 | 4) {
        return Err(invalid_op(op, format!("unsupported checkpoint edit_source channels {ch}")));
    }
    checked_grid_area(h, w, op)?
        .checked_mul(usize::from(ch))
        .filter(|&n| n > 0)
        .ok_or_else(|| invalid_shape(op, format!("invalid checkpoint edit_source dims {w}x{h}x{ch}")))
}

/// Fail-closed writer packing typed model metadata `M`, named [`HostTensor`]s, optional
/// [`FlowOutpaintDevice`] triples, optional bool masks, and optional outpaint artifacts into one
/// framed byte vector with a single final buffer allocation.
pub struct StepCheckpointWriter<M> {
    kind: &'static str,
    next_step: usize,
    total_steps: usize,
    meta: M,
    tensors: Vec<(TensorMeta, Vec<u8>)>,
    blobs: Vec<((String, u64), Vec<u8>)>,
    edit_source_dims: Option<(u32, u32, u8)>,
    attempt: u64,
}

impl<M: Serialize> StepCheckpointWriter<M> {
    pub fn new(kind: &'static str, next_step: usize, total_steps: usize, meta: M) -> Self {
        Self { kind, next_step, total_steps, meta, tensors: Vec::new(), blobs: Vec::new(), edit_source_dims: None, attempt: 0 }
    }

    /// For a picture that may be made more than once: which try this one is, from 0. [`resumed_try`] gives it back.
    pub fn in_try(mut self, attempt: u64) -> Self {
        self.attempt = attempt;
        self
    }

    fn push_raw_blob(&mut self, name: &str, bytes: Vec<u8>) -> AuthorResult<&mut Self> {
        let op = format!("{}::pack_step_checkpoint", self.kind);
        if name.is_empty() || self.blobs.iter().any(|((n, _), _)| n == name) {
            return Err(invalid_op(&op, format!("invalid or duplicate checkpoint blob name {name:?}")));
        }
        let len = bytes.len() as u64;
        self.blobs.push(((name.to_owned(), len), bytes));
        Ok(self)
    }

    pub fn push_host_tensor(&mut self, name: &str, tensor: HostTensor) -> AuthorResult<&mut Self> {
        let op = format!("{}::pack_step_checkpoint", self.kind);
        if name.is_empty() || self.tensors.iter().any(|(m, _)| m.name == name) {
            return Err(invalid_op(&op, format!("invalid or duplicate checkpoint tensor name {name:?}")));
        }
        if tensor.layout() != Layout::Contiguous {
            return Err(invalid_op(&op, format!("checkpoint tensor {name:?} must be contiguous (got {:?})", tensor.layout())));
        }
        let (shape, dtype, bytes) = (tensor.shape().to_vec(), tensor.dtype(), tensor.into_bytes());
        let byte_len = bytes.len() as u64;
        self.tensors.push((TensorMeta { name: name.to_owned(), shape, dtype, byte_len }, bytes));
        Ok(self)
    }

    pub fn push_opt_host_tensor(&mut self, name: &str, tensor: Option<HostTensor>) -> AuthorResult<&mut Self> {
        if let Some(t) = tensor { self.push_host_tensor(name, t)?; }
        Ok(self)
    }

    pub async fn push_tensor<'r>(&mut self, req: &mut Request<'r>, name: &str, tensor: &Tensor<'r>) -> AuthorResult<&mut Self> {
        let ht = req.readback(tensor).await?;
        self.push_host_tensor(name, ht)
    }

    pub async fn push_opt_tensor<'r>(&mut self, req: &mut Request<'r>, name: &str, tensor: Option<&Tensor<'r>>) -> AuthorResult<&mut Self> {
        if let Some(t) = tensor { self.push_tensor(req, name, t).await?; }
        Ok(self)
    }

    pub fn push_flow_outpaint_host(&mut self, blend: Option<FlowOutpaintHost>) -> AuthorResult<&mut Self> {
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

    pub fn push_opt_bool_mask(&mut self, name: &str, mask: Option<&[bool]>) -> AuthorResult<&mut Self> {
        if let Some(m) = mask { self.push_raw_blob(name, m.iter().map(|&b| u8::from(b)).collect())?; }
        Ok(self)
    }

    pub fn push_f64_slice(&mut self, name: &str, values: &[f64]) -> AuthorResult<&mut Self> {
        let op = format!("{}::pack_step_checkpoint", self.kind);
        let byte_len = values.len().checked_mul(8).ok_or_else(|| {
            invalid_shape(&op, format!("checkpoint f64 slice {name:?} len {} overflows usize", values.len()))
        })?;
        if let Some((idx, &v)) = values.iter().enumerate().find(|&(_, v)| !v.is_finite()) {
            return Err(invalid_op(&op, format!("checkpoint f64 slice {name:?} has non-finite value {v} at {idx}")));
        }
        let mut bytes = Vec::with_capacity(byte_len);
        for &v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.push_raw_blob(name, bytes)
    }

    pub fn push_f64_triples(&mut self, name: &str, triples: &[[f64; 3]]) -> AuthorResult<&mut Self> {
        let op = format!("{}::pack_step_checkpoint", self.kind);
        let byte_len = triples.len().checked_mul(24).ok_or_else(|| {
            invalid_shape(&op, format!("checkpoint f64 triples {name:?} len {} overflows usize", triples.len()))
        })?;
        for (idx, triple) in triples.iter().enumerate() {
            for (axis, &v) in triple.iter().enumerate() {
                if !v.is_finite() {
                    return Err(invalid_op(
                        &op,
                        format!("checkpoint f64 triples {name:?} has non-finite value {v} at [{idx}][{axis}]"),
                    ));
                }
            }
        }
        let mut bytes = Vec::with_capacity(byte_len);
        for triple in triples {
            for &v in triple {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        self.push_raw_blob(name, bytes)
    }

    pub fn push_outpaint_artifacts(&mut self, outpaint_mask: Option<&[u8]>, edit_source: Option<&SourceImage>) -> AuthorResult<&mut Self> {
        let op = format!("{}::pack_step_checkpoint", self.kind);
        if let Some(mask) = outpaint_mask { self.push_raw_blob(OUTPAINT_MASK_BLOB, mask.to_vec())?; }
        if let Some(src) = edit_source {
            let w = u32::try_from(src.width).map_err(|_| invalid_shape(&op, "edit_source width exceeds u32"))?;
            let h = u32::try_from(src.height).map_err(|_| invalid_shape(&op, "edit_source height exceeds u32"))?;
            let ch = u8::try_from(src.channels).map_err(|_| invalid_op(&op, "edit_source channels exceeds u8"))?;
            let expected = checked_edit_source_len(w, h, ch, &op)?;
            if src.pixels.len() != expected {
                return Err(invalid_shape(&op, format!("invalid edit_source {}x{}x{}: {} B != {expected} B", src.width, src.height, src.channels, src.pixels.len())));
            }
            self.edit_source_dims = Some((w, h, ch));
            self.push_raw_blob(EDIT_SOURCE_BLOB, src.pixels.clone())?;
        }
        Ok(self)
    }

    /// Pack optional device-side [`RegionePauseDevice`] payloads (`__regione_active_mask`,
    /// `__regione_x_bg_anchor`, `__regione_x_kv_capture`) for bit-exact RegionE resume (`cr-744`).
    pub async fn push_regione_pause_state<'r>(
        &mut self,
        req: &mut Request<'r>,
        state: Option<&RegionePauseDevice<'r>>,
    ) -> AuthorResult<&mut Self> {
        if let Some(s) = state {
            self.push_opt_bool_mask(REGIONE_ACTIVE_MASK_BLOB, s.active_mask.as_deref())?;
            self.push_opt_tensor(req, REGIONE_BG_ANCHOR_TENSOR, s.x_bg_anchor.as_ref()).await?;
            self.push_opt_tensor(req, REGIONE_KV_CAPTURE_TENSOR, s.x_kv_capture.as_ref()).await?;
        }
        Ok(self)
    }

    /// Host-side companion to [`Self::push_regione_pause_state`] for unit tests and host callers.
    pub fn push_regione_pause_state_host(
        &mut self,
        active_mask: Option<&[bool]>,
        x_bg_anchor: Option<HostTensor>,
        x_kv_capture: Option<HostTensor>,
    ) -> AuthorResult<&mut Self> {
        self.push_opt_bool_mask(REGIONE_ACTIVE_MASK_BLOB, active_mask)?;
        self.push_opt_host_tensor(REGIONE_BG_ANCHOR_TENSOR, x_bg_anchor)?;
        self.push_opt_host_tensor(REGIONE_KV_CAPTURE_TENSOR, x_kv_capture)?;
        Ok(self)
    }

    pub fn finish(self) -> AuthorResult<Vec<u8>> {
        let op = format!("{}::pack_step_checkpoint", self.kind);
        if self.next_step == 0 || self.next_step >= self.total_steps {
            return Err(invalid_op(&op, format!("checkpoint step {}/{} must satisfy 1 <= next_step < total_steps", self.next_step, self.total_steps)));
        }
        let (tensor_metas, tensor_bytes): (Vec<_>, Vec<_>) = self.tensors.into_iter().unzip();
        let (blob_metas, blob_bytes): (Vec<_>, Vec<_>) = self.blobs.into_iter().unzip();
        let payload_cap = tensor_bytes
            .iter()
            .chain(blob_bytes.iter())
            .fold(0usize, |acc, b| acc.saturating_add(8).saturating_add(b.len()));
        let mut prefix = [0u8; HEADER_BYTES];
        prefix[..8].copy_from_slice(&STEP_CHECKPOINT_MAGIC);
        prefix[8..12].copy_from_slice(&STEP_CHECKPOINT_FORMAT_VERSION.to_le_bytes());
        let env = Envelope {
            kind: self.kind.to_owned(), next_step: self.next_step, total_steps: self.total_steps,
            meta: self.meta, tensors: tensor_metas, blobs: blob_metas, edit_source_dims: self.edit_source_dims, attempt: self.attempt,
        };
        let mut w = BinaryPacketWriter::new_with_prefix(&prefix, &env, payload_cap).map_err(|e| invalid_op(&op, e))?;
        for bytes in tensor_bytes.iter().chain(blob_bytes.iter()) { w.push_bytes(bytes); }
        Ok(w.finish())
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
    edit_source_dims: Option<(u32, u32, u8)>,
}

impl<M: DeserializeOwned> StepCheckpointReader<M> {
    pub fn open(raw: &[u8], expected_kind: &'static str, expected_total_steps: usize) -> AuthorResult<Self> {
        let op = format!("{expected_kind}::unpack_step_checkpoint");
        if raw.len() < HEADER_BYTES || raw[..8] != STEP_CHECKPOINT_MAGIC {
            return Err(invalid_op(&op, "truncated or invalid step checkpoint magic"));
        }
        let version = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
        if version != STEP_CHECKPOINT_FORMAT_VERSION {
            return Err(invalid_op(&op, format!("unsupported step checkpoint version {version} (expected {STEP_CHECKPOINT_FORMAT_VERSION})")));
        }
        let (env, mut r) = BinaryPacketReader::open::<Envelope<M>>(&raw[HEADER_BYTES..]).map_err(|e| invalid_op(&op, e))?;
        if env.kind != expected_kind {
            return Err(invalid_op(&op, format!("checkpoint kind {:?} != expected {expected_kind:?}", env.kind)));
        }
        if env.total_steps != expected_total_steps || env.next_step == 0 || env.next_step >= expected_total_steps {
            return Err(invalid_op(&op, format!("checkpoint step {}/{} must satisfy 1 <= next_step < {expected_total_steps}", env.next_step, env.total_steps)));
        }
        // Validate edit_source channels & byte_len BEFORE allocating pixel buffers.
        let src_blob_len = env.blobs.iter().find(|(n, _)| n == EDIT_SOURCE_BLOB).map(|&(_, l)| l);
        match (env.edit_source_dims, src_blob_len) {
            (Some((w, h, ch)), Some(len)) => {
                let expected = checked_edit_source_len(w, h, ch, &op)?;
                if len != expected as u64 {
                    return Err(invalid_shape(&op, format!("checkpoint edit_source blob {len} B != {expected} B")));
                }
            }
            (None, None) => {}
            _ => return Err(invalid_op(&op, "inconsistent checkpoint edit_source metadata/blob")),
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
        for (name, byte_len) in env.blobs {
            if name.is_empty() || blobs.contains_key(&name) {
                return Err(invalid_op(&op, format!("invalid or duplicate checkpoint blob name {name:?}")));
            }
            let bytes = read_checked(&mut r, &format!("blob {name:?}"), byte_len, false)?;
            blobs.insert(name, bytes);
        }

        r.finish().map_err(|e| invalid_op(&op, e))?;
        Ok(Self {
            next_step: env.next_step, total_steps: env.total_steps, meta: env.meta,
            kind: expected_kind, tensors, blobs, edit_source_dims: env.edit_source_dims,
        })
    }
}

impl<M> StepCheckpointReader<M> {
    fn op_name(&self) -> String { format!("{}::resume_checkpoint", self.kind) }

    pub fn take_host_tensor(&mut self, name: &str, expected_shape: &[usize], dtype: TensorDtypeCheck) -> AuthorResult<HostTensor> {
        let op = self.op_name();
        let ht = self.tensors.remove(name).ok_or_else(|| invalid_op(&op, format!("missing required checkpoint tensor {name:?}")))?;
        expect_tensor(&ht, expected_shape, dtype, &op, name)?;
        Ok(ht)
    }

    pub fn take_opt_host_tensor(
        &mut self,
        name: &str,
        expected_shape: &[usize],
        dtype: TensorDtypeCheck,
        allowed: bool,
    ) -> AuthorResult<Option<HostTensor>> {
        let op = self.op_name();
        let Some(ht) = self.tensors.remove(name) else { return Ok(None); };
        if !allowed {
            return Err(invalid_op(&op, format!("unexpected checkpoint tensor {name:?}")));
        }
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
        if !dtype.matches(ht.dtype()) {
            return Err(invalid_shape(&op, format!("checkpoint tensor {name:?} dtype {:?} != {dtype:?}", ht.dtype())));
        }
        let seq = match ht.shape() {
            &[s, d] | &[1, s, d] if d == expected_dim && s > 0 && max_seq.is_none_or(|m| s <= m) => s,
            other => return Err(invalid_shape(&op, format!("checkpoint tensor {name:?} shape {other:?} != [S>0, {expected_dim}] or [1, S>0, {expected_dim}]"))),
        };
        if let Some(exp) = expected_seq && seq != exp {
            return Err(invalid_shape(&op, format!("checkpoint tensor {name:?} seq {seq} != metadata seq {exp}")));
        }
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
            (Some(z0), Some(eps0), Some(kw)) if allowed => {
                let blend = (z0, eps0, kw);
                expect_flow_outpaint_host(&blend, rows, channels, &op)?;
                Ok(Some(blend))
            }
            (Some(_), Some(_), Some(_)) => Err(invalid_op(&op, "unexpected flow_outpaint in checkpoint")),
            _ => Err(invalid_op(&op, "incomplete flow_outpaint tensors in checkpoint")),
        }
    }

    pub fn take_bool_mask(&mut self, name: &str, expected_len: usize) -> AuthorResult<Option<Vec<bool>>> {
        let op = self.op_name();
        let Some(bytes) = self.blobs.remove(name) else { return Ok(None); };
        if bytes.len() != expected_len {
            return Err(invalid_shape(&op, format!("checkpoint bool mask {name:?} len {} != expected {expected_len}", bytes.len())));
        }
        bytes
            .into_iter()
            .map(|b| match b {
                0 => Ok(false),
                1 => Ok(true),
                other => Err(invalid_op(&op, format!("invalid bool mask {name:?} byte {other}"))),
            })
            .collect::<AuthorResult<Vec<_>>>()
            .map(Some)
    }

    pub fn take_f64_slice(&mut self, name: &str, expected_len: usize) -> AuthorResult<Vec<f64>> {
        let op = self.op_name();
        let expected_bytes = expected_len.checked_mul(8).ok_or_else(|| {
            invalid_shape(&op, format!("checkpoint f64 slice {name:?} expected_len {expected_len} overflows usize"))
        })?;
        let bytes = self.blobs.remove(name).ok_or_else(|| {
            invalid_op(&op, format!("missing required checkpoint blob {name:?}"))
        })?;
        if bytes.len() != expected_bytes {
            return Err(invalid_shape(
                &op,
                format!("checkpoint f64 slice {name:?} len {} B != expected {expected_bytes} B ({expected_len} values)", bytes.len()),
            ));
        }
        let mut out = Vec::with_capacity(expected_len);
        for (idx, chunk) in bytes.chunks_exact(8).enumerate() {
            let v = f64::from_le_bytes(chunk.try_into().expect("8-byte f64 chunk"));
            if !v.is_finite() {
                return Err(invalid_op(&op, format!("checkpoint f64 slice {name:?} has non-finite value {v} at {idx}")));
            }
            out.push(v);
        }
        Ok(out)
    }

    pub fn take_f64_triples(&mut self, name: &str, expected_len: usize) -> AuthorResult<Vec<[f64; 3]>> {
        let op = self.op_name();
        let expected_bytes = expected_len.checked_mul(24).ok_or_else(|| {
            invalid_shape(&op, format!("checkpoint f64 triples {name:?} expected_len {expected_len} overflows usize"))
        })?;
        let bytes = self.blobs.remove(name).ok_or_else(|| {
            invalid_op(&op, format!("missing required checkpoint blob {name:?}"))
        })?;
        if bytes.len() != expected_bytes {
            return Err(invalid_shape(
                &op,
                format!("checkpoint f64 triples {name:?} len {} B != expected {expected_bytes} B ({expected_len} triples)", bytes.len()),
            ));
        }
        let mut out = Vec::with_capacity(expected_len);
        for (idx, chunk) in bytes.chunks_exact(24).enumerate() {
            let t0 = f64::from_le_bytes(chunk[0..8].try_into().expect("8-byte f64[0]"));
            let t1 = f64::from_le_bytes(chunk[8..16].try_into().expect("8-byte f64[1]"));
            let t2 = f64::from_le_bytes(chunk[16..24].try_into().expect("8-byte f64[2]"));
            if !t0.is_finite() || !t1.is_finite() || !t2.is_finite() {
                return Err(invalid_op(&op, format!("checkpoint f64 triples {name:?} has non-finite value at {idx}")));
            }
            out.push([t0, t1, t2]);
        }
        Ok(out)
    }

    pub fn take_outpaint_artifacts(&mut self, canvas_w: u32, canvas_h: u32, allowed: bool) -> AuthorResult<(Option<Vec<u8>>, Option<SourceImage>)> {
        let op = self.op_name();
        let mask = self.blobs.remove(OUTPAINT_MASK_BLOB);
        let src = match (self.edit_source_dims.take(), self.blobs.remove(EDIT_SOURCE_BLOB)) {
            (Some((w, h, 3)), Some(px)) => Some(SourceImage::rgb8(w as usize, h as usize, px).map_err(|e| invalid_op(&op, e))?),
            (Some((w, h, 4)), Some(px)) => Some(SourceImage::rgba8(w as usize, h as usize, px).map_err(|e| invalid_op(&op, e))?),
            (None, None) => None,
            _ => return Err(invalid_op(&op, "inconsistent checkpoint edit_source metadata/blob")),
        };
        if !allowed && (mask.is_some() || src.is_some()) {
            return Err(invalid_op(&op, "unexpected outpaint_mask/edit_source in checkpoint for non-outpaint request"));
        }
        let canvas_pixels = checked_grid_area(canvas_h, canvas_w, &op)?;
        if let Some(ref m) = mask && m.len() != canvas_pixels {
            return Err(invalid_shape(&op, format!("checkpoint outpaint_mask len {} != canvas pixels {canvas_pixels}", m.len())));
        }
        if let Some(ref s) = src && (s.width != canvas_w as usize || s.height != canvas_h as usize) {
            return Err(invalid_shape(&op, format!("checkpoint edit_source {}x{} != canvas {canvas_w}x{canvas_h}", s.width, s.height)));
        }
        Ok((mask, src))
    }

    /// Fail-closed unpack of optional RegionE pause payloads corresponding to `meta` (`cr-744`).
    ///
    /// Set `batched = true` for 3D `[1, N, C]` models (e.g. `qwen-image-2`) or `false` for 2D
    /// `[N, C]` models (e.g. `flux-3-klein`).
    pub fn take_regione_pause_state(
        &mut self,
        meta: Option<RegionePauseMeta>,
        total_tokens: usize,
        channels: usize,
        batched: bool,
    ) -> AuthorResult<Option<RegionePauseHost>> {
        let op = self.op_name();
        let ensure_absent = |reader: &Self, context: &str| -> AuthorResult<()> {
            if reader.blobs.contains_key(REGIONE_ACTIVE_MASK_BLOB)
                || reader.tensors.contains_key(REGIONE_BG_ANCHOR_TENSOR)
                || reader.tensors.contains_key(REGIONE_KV_CAPTURE_TENSOR)
            {
                return Err(invalid_op(
                    &op,
                    format!("unexpected RegionE checkpoint payload for {context}"),
                ));
            }
            Ok(())
        };
        let Some(meta) = meta else {
            ensure_absent(self, "non-RegionE checkpoint")?;
            return Ok(None);
        };
        match meta {
            RegionePauseMeta::Bypassed { .. } => {
                ensure_absent(self, "bypassed RegionE checkpoint")?;
                Ok(Some(RegionePauseHost {
                    meta,
                    partition: None,
                    x_bg_anchor: None,
                    x_kv_capture: None,
                }))
            }
            RegionePauseMeta::BeforeTransition { stats } => {
                if self.tensors.contains_key(REGIONE_BG_ANCHOR_TENSOR)
                    || self.tensors.contains_key(REGIONE_KV_CAPTURE_TENSOR)
                {
                    return Err(invalid_op(
                        &op,
                        "unexpected RegionE anchor/capture tensor before transition step",
                    ));
                }
                let mask = self
                    .take_bool_mask(REGIONE_ACTIVE_MASK_BLOB, total_tokens)?
                    .ok_or_else(|| {
                        invalid_op(&op, "missing required RegionE active mask in checkpoint")
                    })?;
                let partition = RegionePartition::from_active_mask(&mask, stats)
                    .map_err(|e| invalid_shape(&op, e))?;
                Ok(Some(RegionePauseHost {
                    meta,
                    partition: Some(partition),
                    x_bg_anchor: None,
                    x_kv_capture: None,
                }))
            }
            RegionePauseMeta::Active {
                kv_capture_step,
                sigma_anchor,
                stats,
                ..
            } => {
                if kv_capture_step >= self.next_step {
                    return Err(invalid_op(
                        &op,
                        format!(
                            "checkpoint RegionE kv_capture_step {kv_capture_step} must be < next_step {}",
                            self.next_step
                        ),
                    ));
                }
                if !sigma_anchor.is_finite() || sigma_anchor <= 0.0 || sigma_anchor > 1.0 {
                    return Err(invalid_op(
                        &op,
                        format!("invalid checkpoint RegionE sigma_anchor {sigma_anchor}"),
                    ));
                }
                let mask = self
                    .take_bool_mask(REGIONE_ACTIVE_MASK_BLOB, total_tokens)?
                    .ok_or_else(|| {
                        invalid_op(&op, "missing required RegionE active mask in checkpoint")
                    })?;
                let partition = RegionePartition::from_active_mask(&mask, stats)
                    .map_err(|e| invalid_shape(&op, e))?;
                let frozen_tokens = partition.frozen_indices.len();
                let anchor_shape: Vec<usize> = if batched {
                    vec![1, frozen_tokens, channels]
                } else {
                    vec![frozen_tokens, channels]
                };
                let capture_shape: Vec<usize> = if batched {
                    vec![1, total_tokens, channels]
                } else {
                    vec![total_tokens, channels]
                };
                let x_bg_anchor = self.take_host_tensor(
                    REGIONE_BG_ANCHOR_TENSOR,
                    &anchor_shape,
                    TensorDtypeCheck::Exact(DType::F32),
                )?;
                let x_kv_capture = self.take_host_tensor(
                    REGIONE_KV_CAPTURE_TENSOR,
                    &capture_shape,
                    TensorDtypeCheck::Exact(DType::Bf16),
                )?;
                Ok(Some(RegionePauseHost {
                    meta,
                    partition: Some(partition),
                    x_bg_anchor: Some(x_bg_anchor),
                    x_kv_capture: Some(x_kv_capture),
                }))
            }
        }
    }

    /// Fail closed if any packed tensor or blob was left unconsumed, returning `meta`.
    pub fn finish(self) -> AuthorResult<M> {
        let op = self.op_name();
        if !self.tensors.is_empty() {
            let extra: Vec<&str> = self.tensors.keys().map(String::as_str).collect();
            return Err(invalid_op(&op, format!("unexpected unconsumed checkpoint tensors: {extra:?}")));
        }
        if !self.blobs.is_empty() || self.edit_source_dims.is_some() {
            let extra: Vec<&str> = self.blobs.keys().map(String::as_str).collect();
            return Err(invalid_op(&op, format!("unexpected unconsumed checkpoint blobs: {extra:?}")));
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
        env: &Envelope<M>,
        payloads: &[&[u8]],
        trailing: &[u8],
    ) -> Vec<u8> {
        let mut prefix = [0u8; HEADER_BYTES];
        prefix[..8].copy_from_slice(&magic);
        prefix[8..12].copy_from_slice(&version.to_le_bytes());
        let mut w = BinaryPacketWriter::new_with_prefix(&prefix, env, 0).unwrap();
        for p in payloads {
            w.push_bytes(p);
        }
        let mut out = w.finish();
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
            w.push_host_tensor("latent", latent.clone()).unwrap();
            w.push_host_tensor("text_bf16", text_bf16.clone()).unwrap();
            w.push_host_tensor("text_fp16", text_fp16.clone()).unwrap();
            w.push_flow_outpaint_host(Some((z0.clone(), eps0.clone(), kw.clone()))).unwrap();
            w.push_opt_bool_mask("pad_mask", Some(&pad_mask)).unwrap();
            w.push_outpaint_artifacts(Some(&out_mask), Some(&src)).unwrap();
            let raw = w.finish().unwrap();

            let mut r = StepCheckpointReader::<TestMeta>::open(&raw, "test-model", 8).unwrap();
            assert_eq!((r.next_step, r.total_steps), (3, 8));
            assert_eq!(r.take_host_tensor("latent", &[2, 4], TensorDtypeCheck::Exact(DType::F32)).unwrap(), latent);
            assert_eq!(r.take_seq_host_tensor("text_bf16", 4, Some(3), Some(8), TensorDtypeCheck::AnyFloat).unwrap(), (text_bf16.clone(), 3));
            assert_eq!(r.take_seq_host_tensor("text_fp16", 4, Some(2), None, TensorDtypeCheck::AnyFloat).unwrap(), (text_fp16.clone(), 2));
            assert_eq!(r.take_flow_outpaint_host(2, 4, true).unwrap(), Some((z0.clone(), eps0.clone(), kw.clone())));
            assert_eq!(r.take_bool_mask("pad_mask", 3).unwrap(), Some(pad_mask.clone()));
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
        w.push_host_tensor("latent", latent.clone()).unwrap();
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
            let env = Envelope {
                kind: "model-a".into(), next_step: bad_step, total_steps: 6, meta: sample_meta(),
                tensors: vec![], blobs: vec![], edit_source_dims: None, attempt: 0,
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
            let env = Envelope {
                kind: "model-a".into(), next_step: 1, total_steps: 4, meta: sample_meta(),
                tensors: vec![TensorMeta { name: "latent".into(), shape, dtype: DType::F32, byte_len }],
                blobs: vec![], edit_source_dims: None, attempt: 0,
            };
            let raw = build_raw_envelope(STEP_CHECKPOINT_MAGIC, STEP_CHECKPOINT_FORMAT_VERSION, &env, &[payload.as_slice()], &[]);
            assert!(StepCheckpointReader::<TestMeta>::open(&raw, "model-a", 4).is_err());
        }

        // Duplicate tensor names & invalid SourceImage dims/channels fail closed before allocation.
        let mut dup_w = StepCheckpointWriter::new("model-a", 1, 4, sample_meta());
        dup_w.push_host_tensor("latent", latent.clone()).unwrap();
        assert!(dup_w.push_host_tensor("latent", latent.clone()).is_err());
        let dup_env = Envelope {
            kind: "model-a".into(), next_step: 1, total_steps: 4, meta: sample_meta(),
            tensors: vec![
                TensorMeta { name: "x".into(), shape: vec![1], dtype: DType::F32, byte_len: 4 },
                TensorMeta { name: "x".into(), shape: vec![1], dtype: DType::F32, byte_len: 4 },
            ],
            blobs: vec![], edit_source_dims: None, attempt: 0,
        };
        let z4 = [0u8; 4];
        let dup_raw = build_raw_envelope(STEP_CHECKPOINT_MAGIC, STEP_CHECKPOINT_FORMAT_VERSION, &dup_env, &[z4.as_slice(), z4.as_slice()], &[]);
        assert!(StepCheckpointReader::<TestMeta>::open(&dup_raw, "model-a", 4).is_err());

        for (dims, pixels) in [((2u32, 2u32, 5u8), vec![0u8; 20]), ((2, 2, 4), vec![0u8; 12]), ((0, 2, 3), vec![])] {
            let env = Envelope {
                kind: "model-a".into(), next_step: 1, total_steps: 4, meta: sample_meta(),
                tensors: vec![],
                blobs: vec![(EDIT_SOURCE_BLOB.into(), pixels.len() as u64)],
                edit_source_dims: Some(dims), attempt: 0,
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
        w_bad.push_host_tensor("t", u8_t).unwrap();
        w_bad.push_host_tensor(FLOW_OUTPAINT_Z0, latent).unwrap();
        w_bad.push_raw_blob("mask", vec![0u8, 2u8]).unwrap();
        w_bad.push_outpaint_artifacts(Some(&[255u8; 4]), None).unwrap();
        let raw_bad = w_bad.finish().unwrap();

        let mut r = StepCheckpointReader::<TestMeta>::open(&raw_bad, "model-a", 4).unwrap();
        assert!(r.take_host_tensor("t", &[2, 2], TensorDtypeCheck::AnyFloat).is_err());
        assert!(r.take_flow_outpaint_host(2, 2, true).is_err());
        assert!(r.take_bool_mask("mask", 2).is_err());
        assert!(r.take_outpaint_artifacts(2, 2, false).is_err());

        // `validate_ref_grids_tokens`: 64-bit checked_add overflow, odd dim under divisor=2, non-multiple of token_multiple, zero dim.
        assert!(validate_ref_grids_tokens(&[(u32::MAX, u32::MAX), (u32::MAX, u32::MAX)], 2, 16, 1, 1, "test").is_err());
        assert!(validate_ref_grids_tokens(&[(3, 4)], 1, 16, 2, 1, "test").is_err());
        assert!(validate_ref_grids_tokens(&[(3, 3)], 1, 16, 1, 4, "test").is_err());
        assert!(validate_ref_grids_tokens(&[(0, 4)], 1, 16, 1, 1, "test").is_err());
        assert_eq!(validate_ref_grids_tokens(&[(4, 6), (2, 2)], 2, 16, 2, 1, "test").unwrap(), 7);

        // `validate_compressed_ref_grids_and_offset`: compressed counts + offset bounds/overflow.
        let comp = vec![Some(vec![(0.0_f32, 0.0_f32), (0.5, 1.5)]), None];
        assert_eq!(
            validate_compressed_ref_grids_and_offset(&[(4, 6), (2, 2)], 2, 16, 2, 1, Some(&comp), Some((1, 2)), (4, 5), "test").unwrap(),
            3
        );
        assert!(validate_compressed_ref_grids_and_offset(&[], 0, 16, 1, 1, None, Some((0, 0)), (4, 4), "test").is_err());
        assert!(validate_compressed_ref_grids_and_offset(&[(4, 6)], 1, 16, 2, 1, None, Some((2, 2)), (4, 4), "test").is_err());
        assert!(validate_compressed_ref_grids_and_offset(&[(4, 6)], 1, 16, 2, 1, None, Some((u32::MAX, 0)), (4, 4), "test").is_err());
    }

    #[test]
    fn f64_slice_triples_and_opt_host_tensor_roundtrip_and_fail_closed() {
        let vals = [0.0_f64, -0.0, 1.25, -42.5, std::f64::consts::PI];
        let triples = [
            [0.0_f64, -16.0, 16.0],
            [5.0 / 3.0, 0.0, -32.0],
            [123.456, 7.89, -0.0],
        ];
        let opt_t = HostTensor::from_f32(&[0.5, -1.5, 2.0, 3.5], [2, 2]).unwrap();

        let mut w = StepCheckpointWriter::new("model-f64", 2, 8, sample_meta());
        w.push_f64_slice("vals", &vals).unwrap();
        w.push_f64_slice("empty_vals", &[]).unwrap();
        w.push_f64_triples("pos", &triples).unwrap();
        w.push_f64_triples("empty_pos", &[]).unwrap();
        w.push_opt_host_tensor("opt_present", Some(opt_t.clone())).unwrap();
        w.push_opt_host_tensor("opt_absent", None).unwrap();
        let raw = w.finish().unwrap();

        let mut r = StepCheckpointReader::<TestMeta>::open(&raw, "model-f64", 8).unwrap();
        let dec_vals = r.take_f64_slice("vals", vals.len()).unwrap();
        assert_eq!(
            dec_vals.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            vals.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert!(r.take_f64_slice("empty_vals", 0).unwrap().is_empty());
        let dec_triples = r.take_f64_triples("pos", triples.len()).unwrap();
        assert_eq!(
            dec_triples.iter().map(|t| t.map(f64::to_bits)).collect::<Vec<_>>(),
            triples.iter().map(|t| t.map(f64::to_bits)).collect::<Vec<_>>()
        );
        assert!(r.take_f64_triples("empty_pos", 0).unwrap().is_empty());
        assert_eq!(
            r.take_opt_host_tensor("opt_present", &[2, 2], TensorDtypeCheck::Exact(DType::F32), true).unwrap(),
            Some(opt_t.clone())
        );
        assert_eq!(
            r.take_opt_host_tensor("opt_absent", &[2, 2], TensorDtypeCheck::Exact(DType::F32), true).unwrap(),
            None
        );
        assert_eq!(
            r.take_opt_host_tensor("opt_absent", &[2, 2], TensorDtypeCheck::Exact(DType::F32), false).unwrap(),
            None
        );
        assert_eq!(r.finish().unwrap(), sample_meta());

        // `push_f64_slice` and `push_f64_triples` reject NaN and +/-Inf on write.
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut bw = StepCheckpointWriter::new("model-f64", 1, 4, sample_meta());
            assert!(matches!(bw.push_f64_slice("s", &[1.0, bad]), Err(AuthorError::InvalidOp { .. })));
            assert!(matches!(bw.push_f64_triples("t", &[[1.0, 2.0, bad]]), Err(AuthorError::InvalidOp { .. })));
            assert!(matches!(bw.push_f64_triples("t", &[[bad, 2.0, 3.0]]), Err(AuthorError::InvalidOp { .. })));
            assert!(matches!(bw.push_f64_triples("t", &[[1.0, bad, 3.0]]), Err(AuthorError::InvalidOp { .. })));
        }

        // `take_f64_slice` / `take_f64_triples` reject non-finite values crafted in raw blobs,
        // plus truncated, oversized, checked_mul-overflowing, and huge pre-allocation lengths.
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut bw = StepCheckpointWriter::new("model-f64", 1, 4, sample_meta());
            bw.push_raw_blob("bad_s", bad.to_le_bytes().to_vec()).unwrap();
            let mut triple_bytes = Vec::with_capacity(24);
            triple_bytes.extend_from_slice(&1.0_f64.to_le_bytes());
            triple_bytes.extend_from_slice(&bad.to_le_bytes());
            triple_bytes.extend_from_slice(&3.0_f64.to_le_bytes());
            bw.push_raw_blob("bad_t", triple_bytes).unwrap();
            let bad_raw = bw.finish().unwrap();
            let mut br = StepCheckpointReader::<TestMeta>::open(&bad_raw, "model-f64", 4).unwrap();
            assert!(matches!(br.take_f64_slice("bad_s", 1), Err(AuthorError::InvalidOp { .. })));
            assert!(matches!(br.take_f64_triples("bad_t", 1), Err(AuthorError::InvalidOp { .. })));
        }

        // Length checks happen BEFORE `Vec::with_capacity(expected_len)`: huge lengths and
        // `usize::MAX` overflow fail cleanly with `InvalidShape` without OOM.
        for bad_len in [0usize, 2, 10, 1usize << 40, usize::MAX] {
            let mut r = StepCheckpointReader::<TestMeta>::open(&raw, "model-f64", 8).unwrap();
            assert!(matches!(r.take_f64_slice("vals", bad_len), Err(AuthorError::InvalidShape { .. })));
            let mut r2 = StepCheckpointReader::<TestMeta>::open(&raw, "model-f64", 8).unwrap();
            assert!(matches!(r2.take_f64_triples("pos", bad_len), Err(AuthorError::InvalidShape { .. })));
        }
        // Truncated (non-multiple) raw blobs and missing blobs fail closed.
        let mut tw = StepCheckpointWriter::new("model-f64", 1, 4, sample_meta());
        tw.push_raw_blob("trunc_s", vec![0u8; 7]).unwrap();
        tw.push_raw_blob("trunc_t", vec![0u8; 23]).unwrap();
        let trunc_raw = tw.finish().unwrap();
        let mut tr = StepCheckpointReader::<TestMeta>::open(&trunc_raw, "model-f64", 4).unwrap();
        assert!(matches!(tr.take_f64_slice("trunc_s", 1), Err(AuthorError::InvalidShape { .. })));
        assert!(matches!(tr.take_f64_triples("trunc_t", 1), Err(AuthorError::InvalidShape { .. })));
        assert!(matches!(tr.take_f64_slice("missing", 1), Err(AuthorError::InvalidOp { .. })));
        assert!(matches!(tr.take_f64_triples("missing", 1), Err(AuthorError::InvalidOp { .. })));

        // `take_opt_host_tensor` fails closed when disallowed, wrong shape, or wrong dtype.
        let mut r_dis = StepCheckpointReader::<TestMeta>::open(&raw, "model-f64", 8).unwrap();
        assert!(matches!(
            r_dis.take_opt_host_tensor("opt_present", &[2, 2], TensorDtypeCheck::Exact(DType::F32), false),
            Err(AuthorError::InvalidOp { .. })
        ));
        let mut r_shape = StepCheckpointReader::<TestMeta>::open(&raw, "model-f64", 8).unwrap();
        assert!(matches!(
            r_shape.take_opt_host_tensor("opt_present", &[1, 4], TensorDtypeCheck::Exact(DType::F32), true),
            Err(AuthorError::InvalidShape { .. })
        ));
        let mut r_dt = StepCheckpointReader::<TestMeta>::open(&raw, "model-f64", 8).unwrap();
        assert!(matches!(
            r_dt.take_opt_host_tensor("opt_present", &[2, 2], TensorDtypeCheck::Exact(DType::Bf16), true),
            Err(AuthorError::InvalidShape { .. })
        ));
    }

    #[test]
    fn regione_pause_state_round_trips_and_fails_closed_on_corruption() {
        let stats = RegioneSelectionStats {
            total_tokens: 4,
            bucket_tokens: 2,
            frozen_tokens: 2,
            ..RegioneSelectionStats::default()
        };
        let mask = vec![true, false, true, false];
        let anchor = HostTensor::from_f32(&[1.0_f32; 8], [1, 2, 4]).unwrap();
        let capture = HostTensor::from_f32_as(&[0.5_f32; 16], [1, 4, 4], DType::Bf16).unwrap();

        let active_meta = RegionePauseMeta::Active {
            kv_capture_step: 2,
            sigma_anchor: 0.75,
            refresh_performed: false,
            bg_kv_fp8: true,
            stats,
        };
        let mut w = StepCheckpointWriter::new("reg-test", 4, 16, sample_meta());
        w.push_regione_pause_state_host(Some(&mask), Some(anchor.clone()), Some(capture.clone()))
            .unwrap();
        let raw = w.finish().unwrap();

        let mut r = StepCheckpointReader::<TestMeta>::open(&raw, "reg-test", 16).unwrap();
        let host = r
            .take_regione_pause_state(Some(active_meta.clone()), 4, 4, true)
            .unwrap()
            .expect("active host");
        assert_eq!(host.meta, active_meta);
        assert_eq!(host.partition.as_ref().unwrap().active_indices, vec![0, 2]);
        assert_eq!(host.partition.as_ref().unwrap().frozen_indices, vec![1, 3]);
        assert_eq!(host.x_bg_anchor.unwrap(), anchor);
        assert_eq!(host.x_kv_capture.unwrap(), capture);
        assert_eq!(r.finish().unwrap(), sample_meta());

        // Non-RegionE reader must fail closed on dangling RegionE payloads.
        let mut r_none = StepCheckpointReader::<TestMeta>::open(&raw, "reg-test", 16).unwrap();
        assert!(r_none.take_regione_pause_state(None, 4, 4, true).is_err());

        // `kv_capture_step >= next_step` must fail closed.
        let bad_step_meta = RegionePauseMeta::Active {
            kv_capture_step: 4,
            sigma_anchor: 0.75,
            refresh_performed: false,
            bg_kv_fp8: false,
            stats,
        };
        let mut r_bad = StepCheckpointReader::<TestMeta>::open(&raw, "reg-test", 16).unwrap();
        assert!(r_bad.take_regione_pause_state(Some(bad_step_meta), 4, 4, true).is_err());
    }
}
