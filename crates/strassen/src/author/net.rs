//! Ergonomic `D19` thin-model recording surface (`Net<'p>`, `Value<'p>`, `WeightSlot`,
//! `WeightResolver`) wrapping [`crate::exec::GraphBuilder`].
//!
//! One single recording of `forward(net, inputs)` drives weight validation, shape checking,
//! kernel selection, liveness arena allocation, 4-regime residency planning, schedule verification,
//! and execution — eliminating separate `keymap.rs`, weight inventories, dry-runs, and manual
//! graph descriptions in model crates.
//!
//! Strictly `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

#[cfg(test)]
mod broadcast_tests;
#[cfg(test)]
mod delta_net_tests;

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::marker::PhantomData;

use serde::{Deserialize, Serialize};

use crate::author::needs::SlotConfig;
use crate::exec::check::CheckError;
use crate::exec::executor::ExecError;
use crate::exec::graph::{
    AttentionMask, AttentionParams, AttnExtraMeta, AttnSegKind, BlockId, CanonicalF32, CausalPadding, DType,
    ElementwiseOp, FfnAct, FrameNorm, FramesBefore, GateMode, GraphBuilder, GraphError, Layout, Moe,
    MoeExpertWeights, NormKind, OpGraph, OpKind, PrecisionReq, StateId, StateKind, StateUse,
    TensorDesc, UlyssesAttnMeta, ValId, WeightEncoding, WeightRef, causal_conv3d_shapes,
};
use crate::exec::kernels::PlanError;
use crate::exec::ulysses::UlyssesRankConfig;

#[cfg(test)]
mod f32_tests;

/// What a paused call goes on from: its prompt's encodings, latents and source pictures (`Request::finish_paused`). Errors get
/// logged, so its `Debug` says only how large it is.
#[derive(Clone, PartialEq, Eq)]
pub struct PausedState(std::sync::Arc<[u8]>);
impl PausedState {
    pub fn bytes(&self) -> &[u8] { &self.0 }
}
impl From<&[u8]> for PausedState {
    fn from(bytes: &[u8]) -> Self { Self(bytes.into()) }
}
impl fmt::Debug for PausedState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { write!(f, "PausedState({} bytes)", self.0.len()) }
}

/// Typed authoring, recording, validation, planning, and execution error surface for thin models.
#[derive(Debug, thiserror::Error)]
pub enum AuthorError {
    #[error("missing weight '{key}' in slot '{slot}'")]
    MissingWeight { slot: String, key: String },
    #[error("unknown weight slot '{slot}'")]
    UnknownSlot { slot: String },
    #[error(
        "weight shape mismatch for '{slot}:{key}': expected {expected:?}, checkpoint has {actual:?}"
    )]
    WeightShapeMismatch {
        slot: String,
        key: String,
        expected: Vec<usize>,
        actual: Vec<usize>,
    },
    #[error("invalid tensor shape in op '{op}': {detail}")]
    InvalidShape { op: String, detail: String },
    #[error("invalid operation '{op}': {detail}")]
    InvalidOp { op: String, detail: String },
    #[error("unsupported operation '{op}': {detail}")]
    Unsupported { op: String, detail: String },
    #[error("schema hash mismatch for '{op}': expected {expected:#018x}, actual {actual:#018x}")]
    SchemaMismatch {
        op: String,
        expected: u64,
        actual: u64,
    },
    #[error("ambiguous slot '{role}': candidates {candidates:?}")]
    AmbiguousSlot {
        role: String,
        candidates: Vec<String>,
    },
    #[error("missing lineage in '{op}': {detail}")]
    MissingLineage { op: String, detail: String },
    #[error("graph recording error: {0}")]
    Graph(#[from] GraphError),
    #[error("execution planning error: {0}")]
    Plan(#[from] PlanError),
    #[error("schedule verification error: {0}")]
    Check(#[from] CheckError),
    #[error("execution error: {0}")]
    Exec(#[from] ExecError),
    /// `on_card`: the model reads more than `limit`, but this GPU had no room for it.
    #[error("context_length_exceeded: the conversation is {prompt} tokens and this model reads at most {limit}{}", if *on_card { " on this GPU" } else { "" })]
    ContextLengthExceeded { prompt: usize, limit: usize, on_card: bool },
    /// A function's own no to a request, told to the person in these words alone.
    #[error("{0}")]
    Refused(String),
    #[error("request cancelled")]
    Cancelled,
    #[error("request paused at step {next_step}/{total_steps}")]
    Paused {
        /// None on a follower.
        state: Option<PausedState>,
        next_step: usize,
        total_steps: usize,
    },
    #[error("child operation {call_index} cancelled")]
    ChildCancelled { call_index: u64 },
    /// Something else than memory, such as the GPU that a run gave back while it waited for a call.
    #[error("resource exhausted: {0}")]
    ResourceExhausted(String),
    #[error("child dispatch queue full (capacity {capacity})")]
    ChildQueueFull { capacity: usize },
    #[error("child dispatch error ({code}): {detail}")]
    ChildDispatch { code: String, detail: String },
    #[error("child serialization error: {0}")]
    ChildSerialization(String),
    #[error("strassen error: {0}")]
    Strassen(#[from] crate::Error),
}

impl AuthorError {
    /// The code a run ends with after [`AuthorError::Refused`].
    pub const REFUSED: &str = "request_refused";

    /// Whether the card can't hold a computation, by its plan or because its memory ran out in the run.
    pub fn lacks_room_on_card(&self) -> bool {
        self.is_oom() || matches!(self, Self::Plan(PlanError::InfeasibleFloor { .. } | PlanError::SearchExhausted { .. }))
    }

    /// Whether the card has no kernel for a shape in the type asked for. Another type may have one.
    pub fn is_declined(&self) -> bool {
        matches!(self, Self::Plan(PlanError::KernelDeclined { .. }) | Self::Exec(ExecError::Plan(PlanError::KernelDeclined { .. })))
    }

    /// Whether a computation was too large for the memory there is here, not for what others left of it: that can come back.
    pub(crate) fn outgrew_memory(&self) -> bool {
        match self.out_of_memory() {
            Some(full) => !full.short.others,
            None => matches!(self, Self::Plan(PlanError::SearchExhausted { .. })),
        }
    }

    /// Whether RAM was short, not the card.
    pub(crate) fn lacks_ram(&self) -> bool {
        matches!(self, Self::Exec(err) if err.lacks_ram())
    }

    /// Returns `true` when this error represents a recoverable GPU VRAM exhaustion condition
    /// (preserving typed OOM recovery for tiled VAE decode retries inside pure `#[entrypoint]`s).
    pub fn is_oom(&self) -> bool {
        match self {
            Self::Exec(ExecError::OutOfMemory { .. } | ExecError::LadderExhausted { .. }) => true,
            Self::ResourceExhausted(_) => true,
            Self::Strassen(crate::Error::OutOfMemory(_)) => true,
            Self::Strassen(crate::Error::ForeignMemoryPressure { .. }) => true,
            Self::Exec(ExecError::Backend { detail, .. }) => {
                let d = detail.to_ascii_lowercase();
                d.contains("out of memory") || d.contains("cuda_error_out_of_memory")
            }
            _ => false,
        }
    }

    /// What ran out, if it was memory.
    pub fn out_of_memory(&self) -> Option<crate::OutOfMemory> {
        match self {
            Self::Exec(err) => err.out_of_memory(),
            Self::Plan(err) => err.out_of_memory(),
            Self::Strassen(err) => err.out_of_memory(),
            _ => None,
        }
    }
}

/// Result alias for `strassen::author`.
pub type AuthorResult<T> = std::result::Result<T, AuthorError>;

/// Strongly-typed named weight slot handle (e.g. `"model"`, `"base"`, `"control"`, `"vae"`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct WeightSlot(String);

impl WeightSlot {
    /// Default single-checkpoint weight slot name.
    pub const DEFAULT: &'static str = "model";

    /// Construct a named weight slot handle.
    pub fn new(name: impl Into<String>) -> Self {
        Self(name.into())
    }

    /// Borrow the canonical slot name.
    #[inline]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl Default for WeightSlot {
    fn default() -> Self {
        Self(Self::DEFAULT.to_owned())
    }
}

impl AsRef<str> for WeightSlot {
    #[inline]
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for WeightSlot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Resolved checkpoint weight metadata validated during `Net::record`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeightMeta {
    /// Exact encoded device byte footprint.
    pub bytes: u64,
    /// On-device storage encoding driving kernel dispatch and D5 precision rules.
    pub encoding: WeightEncoding,
    /// Optional logical tensor shape validated eagerly against op geometry before any launch.
    pub shape: Option<Vec<usize>>,
}

impl WeightMeta {
    /// Construct metadata with known byte size and encoding.
    pub const fn new(bytes: u64, encoding: WeightEncoding) -> Self {
        Self {
            bytes,
            encoding,
            shape: None,
        }
    }

    /// Attach a concrete logical tensor shape for eager recording-time validation.
    pub fn with_shape(mut self, shape: impl Into<Vec<usize>>) -> Self {
        self.shape = Some(shape.into());
        self
    }

    /// Device byte size of a logical `shape` in `encoding` ([`WeightEncoding::device_bytes`]).
    pub fn from_shape(
        shape: impl Into<Vec<usize>>,
        encoding: WeightEncoding,
    ) -> AuthorResult<Self> {
        let shape = shape.into();
        let bytes = encoding
            .device_bytes(&shape)
            .ok_or_else(|| AuthorError::InvalidShape {
                op: "weight_bytes".to_owned(),
                detail: format!("no {encoding} device layout for shape {shape:?}"),
            })?;
        Ok(Self {
            bytes,
            encoding,
            shape: Some(shape),
        })
    }
}

/// Read-only weight metadata resolver consulted during [`Net::record`] to bind logical tensor
/// names to concrete checkpoint encodings, byte sizes, and shapes.
pub trait WeightResolver {
    /// Resolve required weight metadata for `(slot, key)`.
    fn resolve(&self, slot: &str, key: &str) -> AuthorResult<WeightMeta>;

    /// Return `true` if `(slot, key)` exists in this resolver.
    fn contains(&self, slot: &str, key: &str) -> bool {
        self.resolve(slot, key).is_ok()
    }

    /// The precision of the weights in `slot`: the encoding that holds most of their bytes, if that's known.
    fn encoding(&self, _slot: &str) -> Option<WeightEncoding> {
        None
    }

    /// Return `true` if `slot` is a known/permitted weight slot.
    fn has_slot(&self, _slot: &str) -> bool {
        true
    }

    /// Whether [`Self::load_weight_rows`] gives this table's rows as the card would read them.
    fn serves_rows(&self, _slot: &str, _key: &str) -> bool {
        false
    }

    /// Rows of `cols` values from a table that stays in the file: `[rows.len(), cols]` as `dtype`, times `scale`.
    fn load_weight_rows(
        &self,
        slot: &str,
        key: &str,
        _rows: &[usize],
        _cols: usize,
        _scale: f32,
        _dtype: DType,
    ) -> AuthorResult<Vec<u8>> {
        Err(AuthorError::Unsupported {
            op: "WeightResolver::load_weight_rows".into(),
            detail: format!("host row gather not implemented for '{slot}:{key}'"),
        })
    }

    /// Optional single-element scalar F32 weight read (e.g. `per_layer_token_embd.scale`).
    fn load_weight_scalar_f32(&self, _slot: &str, _key: &str) -> AuthorResult<Option<f32>> {
        Ok(None)
    }
}

/// In-memory [`WeightResolver`] of registered weight metadata.
#[derive(Debug, Clone, Default)]
pub struct MemoryWeightResolver {
    weights: BTreeMap<(String, String), WeightMeta>,
    slots: BTreeSet<String>,
    strict_slots: bool,
}

impl MemoryWeightResolver {
    /// Create an empty in-memory resolver.
    pub fn new() -> Self {
        Self::default()
    }

    /// When enabled, `net.slot(name)` fails loudly if `name` has no registered entries.
    pub fn with_strict_slots(mut self, strict: bool) -> Self {
        self.strict_slots = strict;
        self
    }

    /// Register explicit weight metadata for `(slot, key)`.
    pub fn insert(
        &mut self,
        slot: impl Into<String>,
        key: impl Into<String>,
        bytes: u64,
        encoding: WeightEncoding,
    ) -> &mut Self {
        let slot = slot.into();
        self.slots.insert(slot.clone());
        self.weights
            .insert((slot, key.into()), WeightMeta::new(bytes, encoding));
        self
    }

    /// Register a shaped weight tensor, computing exact encoded byte length automatically.
    pub fn insert_shaped(
        &mut self,
        slot: impl Into<String>,
        key: impl Into<String>,
        shape: impl Into<Vec<usize>>,
        encoding: WeightEncoding,
    ) -> AuthorResult<&mut Self> {
        let meta = WeightMeta::from_shape(shape, encoding)?;
        let slot = slot.into();
        self.slots.insert(slot.clone());
        self.weights.insert((slot, key.into()), meta);
        Ok(self)
    }

    /// Register an `F32` shaped weight tensor.
    pub fn insert_f32(
        &mut self,
        slot: impl Into<String>,
        key: impl Into<String>,
        shape: impl Into<Vec<usize>>,
    ) -> AuthorResult<&mut Self> {
        self.insert_shaped(slot, key, shape, WeightEncoding::F32)
    }

    /// Register a `BF16` shaped weight tensor.
    pub fn insert_bf16(
        &mut self,
        slot: impl Into<String>,
        key: impl Into<String>,
        shape: impl Into<Vec<usize>>,
    ) -> AuthorResult<&mut Self> {
        self.insert_shaped(slot, key, shape, WeightEncoding::Bf16)
    }

    /// Register an `F16` shaped weight tensor.
    pub fn insert_f16(
        &mut self,
        slot: impl Into<String>,
        key: impl Into<String>,
        shape: impl Into<Vec<usize>>,
    ) -> AuthorResult<&mut Self> {
        self.insert_shaped(slot, key, shape, WeightEncoding::F16)
    }

    /// Total number of registered weight entries.
    #[inline]
    pub fn len(&self) -> usize {
        self.weights.len()
    }

    /// True if no weights are registered.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.weights.is_empty()
    }
}

impl WeightResolver for MemoryWeightResolver {
    fn resolve(&self, slot: &str, key: &str) -> AuthorResult<WeightMeta> {
        self.weights
            .get(&(slot.to_owned(), key.to_owned()))
            .cloned()
            .ok_or_else(|| AuthorError::MissingWeight {
                slot: slot.to_owned(),
                key: key.to_owned(),
            })
    }

    fn contains(&self, slot: &str, key: &str) -> bool {
        self.weights
            .contains_key(&(slot.to_owned(), key.to_owned()))
    }

    fn has_slot(&self, slot: &str) -> bool {
        !self.strict_slots || self.slots.contains(slot)
    }
}

/// Scoped, `Copy`, invariant-lifetime tensor value handle valid strictly inside one
/// [`Net::record`] closure (`D19`).
///
/// Cannot escape its recording scope, cannot be stored in a global cache, and cannot be awaited.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Value<'p> {
    id: ValId,
    _invariant: PhantomData<fn(&'p ()) -> &'p ()>,
}

impl<'p> Value<'p> {
    /// Underlying graph [`ValId`].
    #[inline]
    pub const fn id(self) -> ValId {
        self.id
    }

    #[inline]
    pub(crate) const fn from_val_id(id: ValId) -> Self {
        Self {
            id,
            _invariant: PhantomData,
        }
    }
}

/// Static or runtime-bound `i64` axis index for [`Ops::slice_at`] and [`Ops::write_slice`]
/// (`API-REVISION` A5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Index<'g> {
    Const(usize),
    Bound(Value<'g>),
}

/// Crate-internal handle allowing [`crate::author::sampler::Step`] and [`crate::author::ops::Seq`]
/// to append bound scalar/noise inputs and look up recorded sequence layouts without exposing
/// `GraphBuilder` publicly.
#[derive(Clone, Copy)]
pub(crate) struct InputRecorder<'p> {
    sink: &'p (dyn RecordSink + 'p),
    _invariant: PhantomData<fn(&'p ()) -> &'p ()>,
}

impl<'p> InputRecorder<'p> {
    pub(crate) fn add_input(&self, name: &str, desc: TensorDesc) -> Value<'p> {
        let id = self.sink.add_input(name, desc);
        Value::from_val_id(id)
    }

    pub(crate) fn register_seq(&self, seq: RecordedSeq) -> u32 {
        self.sink.register_seq(seq)
    }

    pub(crate) fn seq_total_len_val(&self, seq_id: u32) -> Value<'p> {
        Value::from_val_id(self.sink.seq_total_len_val(seq_id))
    }

    pub(crate) fn seq_seg_len_val(&self, seq_id: u32, name: &str) -> AuthorResult<Value<'p>> {
        self.sink.seq_seg_len_val(seq_id, name).map(Value::from_val_id)
    }

    pub(crate) fn seq_host_meta(&self, seq_id: u32) -> (usize, usize, Vec<(AttnSegKind, usize)>) {
        self.sink.seq_host_meta(seq_id)
    }

    pub(crate) fn auto_i64_inputs(&self) -> BTreeMap<ValId, i64> {
        self.sink.auto_i64_inputs()
    }
}

#[derive(Debug, Clone)]
pub(crate) struct RecordedSeqSeg {
    pub(crate) name: String,
    pub(crate) kind: AttnSegKind,
    pub(crate) len: usize,
    pub(crate) len_val: Option<ValId>,
}

#[derive(Debug, Clone)]
pub(crate) struct RecordedSeq {
    pub(crate) total_len: usize,
    pub(crate) capacity: usize,
    pub(crate) total_len_val: Option<ValId>,
    pub(crate) segments: Vec<RecordedSeqSeg>,
}

/// A state declaration belongs to one recording, just like a tensor value.
/// A submodule can read it. A second recording cannot use its numeric index.
///
/// ```compile_fail,E0521
/// use strassen::author::{MemoryWeightResolver, Net};
/// use strassen::{DType, exec::{StateKind, TensorDesc}};
/// let desc = TensorDesc::contiguous(vec![1], DType::F32);
/// let mut saved = None;
/// let _ = Net::record(&[("x", desc.clone())], &MemoryWeightResolver::new(), |net, xs| {
///     saved = Some(net.declare_state("prefix", StateKind::PrefixReuse, desc.clone()));
///     Ok(xs[0])
/// });
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct State<'p> {
    id: StateId,
    _invariant: PhantomData<fn(&'p ()) -> &'p ()>,
}

#[cfg(test)]
mod state_tests;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PartitionInfo {
    pub(crate) axis: usize,
    pub(crate) global_len: usize,
}

struct RecordInner {
    builder: GraphBuilder,
    value_descs: Vec<TensorDesc>,
    partitioned: BTreeMap<ValId, PartitionInfo>,
    taps: Vec<(&'static str, Option<usize>, ValId)>,
    recorded_seqs: Vec<RecordedSeq>,
    auto_i64_inputs: BTreeMap<ValId, i64>,
    next_anon_op: usize,
}

impl RecordInner {
    fn new(ulysses_rank: UlyssesRankConfig) -> Self {
        let mut builder = GraphBuilder::new();
        builder.set_ulysses_rank(ulysses_rank);
        Self {
            builder,
            value_descs: Vec::new(),
            partitioned: BTreeMap::new(),
            taps: Vec::new(),
            recorded_seqs: Vec::new(),
            auto_i64_inputs: BTreeMap::new(),
            next_anon_op: 0,
        }
    }
}

/// Object-safe interior-mutable recording sink erasing the resolver's outer lifetime so `Net<'p>`
/// carries a single clean scope lifetime `'p` matching `07-authoring-contract.md`.
trait RecordSink {
    fn resolve_weight(&self, slot: &str, key: &str) -> AuthorResult<WeightMeta>;
    fn contains_weight(&self, slot: &str, key: &str) -> bool;
    fn serves_rows(&self, slot: &str, key: &str) -> bool;
    fn has_slot(&self, slot: &str) -> bool;
    fn slot_config_json(&self, slot: &str) -> AuthorResult<serde_json::Value>;
    fn record_tap(&self, name: &'static str, layer: Option<usize>, id: ValId);
    fn recorded_taps(&self) -> Vec<(&'static str, Option<usize>, ValId)>;
    fn value_desc(&self, id: ValId) -> AuthorResult<TensorDesc>;
    fn value_partition(&self, id: ValId) -> Option<PartitionInfo>;
    fn mark_partition(&self, id: ValId, info: PartitionInfo);
    fn register_seq(&self, seq: RecordedSeq) -> u32;
    fn seq_total_len_val(&self, seq_id: u32) -> ValId;
    fn seq_seg_len_val(&self, seq_id: u32, name: &str) -> AuthorResult<ValId>;
    fn seq_host_meta(&self, seq_id: u32) -> (usize, usize, Vec<(AttnSegKind, usize)>);
    fn auto_i64_inputs(&self) -> BTreeMap<ValId, i64>;
    fn ulysses_rank(&self) -> UlyssesRankConfig;
    fn set_last_node_sequence_parallel(&self, sp: bool);
    fn set_last_node_ulysses_meta(&self, meta: UlyssesAttnMeta);
    fn add_input(&self, name: &str, desc: TensorDesc) -> ValId;
    fn next_anon_id(&self) -> usize;
    fn block_enter(&self, name: String) -> BlockId;
    fn block_exit(&self, block: BlockId);
    fn declare_state(&self, name: String, kind: StateKind, desc: TensorDesc) -> StateId;
    fn state_desc(&self, state: StateId) -> AuthorResult<TensorDesc>;
    fn state_version(&self, state: StateId) -> AuthorResult<u64>;
    #[allow(clippy::too_many_arguments)]
    fn push_op(
        &self,
        name: String,
        op: OpKind,
        inputs: Vec<ValId>,
        output_descs: Vec<(String, TensorDesc)>,
        precision: PrecisionReq,
        state_reads: &[StateId],
        state_updates: &[StateId],
    ) -> Vec<ValId>;
}

struct RecordState<'r> {
    resolver: &'r dyn WeightResolver,
    slot_configs: Option<&'r BTreeMap<String, serde_json::Value>>,
    inner: RefCell<RecordInner>,
}

impl RecordSink for RecordState<'_> {
    fn resolve_weight(&self, slot: &str, key: &str) -> AuthorResult<WeightMeta> {
        self.resolver.resolve(slot, key)
    }

    fn contains_weight(&self, slot: &str, key: &str) -> bool {
        self.resolver.contains(slot, key)
    }

    fn serves_rows(&self, slot: &str, key: &str) -> bool {
        self.resolver.serves_rows(slot, key)
    }

    fn has_slot(&self, slot: &str) -> bool {
        self.resolver.has_slot(slot)
    }

    fn slot_config_json(&self, slot: &str) -> AuthorResult<serde_json::Value> {
        self.slot_configs
            .and_then(|m| m.get(slot))
            .cloned()
            .ok_or_else(|| AuthorError::UnknownSlot {
                slot: slot.to_owned(),
            })
    }

    fn record_tap(&self, name: &'static str, layer: Option<usize>, id: ValId) {
        self.inner.borrow_mut().taps.push((name, layer, id));
    }

    fn recorded_taps(&self) -> Vec<(&'static str, Option<usize>, ValId)> {
        self.inner.borrow().taps.clone()
    }

    fn value_desc(&self, id: ValId) -> AuthorResult<TensorDesc> {
        let inner = self.inner.borrow();
        inner
            .value_descs
            .get(id.index())
            .cloned()
            .ok_or_else(|| AuthorError::Graph(GraphError::UnknownValue(id)))
    }

    fn value_partition(&self, id: ValId) -> Option<PartitionInfo> {
        self.inner.borrow().partitioned.get(&id).copied()
    }

    fn mark_partition(&self, id: ValId, info: PartitionInfo) {
        self.inner.borrow_mut().partitioned.insert(id, info);
    }

    fn register_seq(&self, seq: RecordedSeq) -> u32 {
        let mut inner = self.inner.borrow_mut();
        let id = inner.recorded_seqs.len() as u32;
        inner.recorded_seqs.push(seq);
        id
    }

    fn seq_total_len_val(&self, seq_id: u32) -> ValId {
        let mut inner = self.inner.borrow_mut();
        if let Some(val) = inner
            .recorded_seqs
            .get(seq_id as usize)
            .and_then(|s| s.total_len_val)
        {
            return val;
        }
        let total_len = inner
            .recorded_seqs
            .get(seq_id as usize)
            .map_or(0, |s| s.total_len);
        let desc = TensorDesc::contiguous(Vec::new(), DType::I64);
        let id = inner
            .builder
            .input(format!("__seq_{seq_id}_total_len"), desc.clone());
        inner.value_descs.push(desc);
        inner.auto_i64_inputs.insert(id, total_len as i64);
        if let Some(seq) = inner.recorded_seqs.get_mut(seq_id as usize) {
            seq.total_len_val = Some(id);
        }
        id
    }

    fn seq_seg_len_val(&self, seq_id: u32, name: &str) -> AuthorResult<ValId> {
        let mut inner = self.inner.borrow_mut();
        let seq = inner
            .recorded_seqs
            .get(seq_id as usize)
            .ok_or_else(|| AuthorError::InvalidOp {
                op: "seq.seg_len_value".to_owned(),
                detail: format!("unknown recorded sequence handle {seq_id}"),
            })?;
        let Some(seg_idx) = seq.segments.iter().position(|s| s.name == name) else {
            return Err(AuthorError::InvalidOp {
                op: "seq.seg_len_value".to_owned(),
                detail: format!("sequence has no segment named '{name}'"),
            });
        };
        if let Some(val) = seq.segments[seg_idx].len_val {
            return Ok(val);
        }
        let seg_len = seq.segments[seg_idx].len;
        let desc = TensorDesc::contiguous(Vec::new(), DType::I64);
        let id = inner
            .builder
            .input(format!("__seq_{seq_id}_seg_{name}_len"), desc.clone());
        inner.value_descs.push(desc);
        inner.auto_i64_inputs.insert(id, seg_len as i64);
        inner.recorded_seqs[seq_id as usize].segments[seg_idx].len_val = Some(id);
        Ok(id)
    }

    fn seq_host_meta(&self, seq_id: u32) -> (usize, usize, Vec<(AttnSegKind, usize)>) {
        let inner = self.inner.borrow();
        match inner.recorded_seqs.get(seq_id as usize) {
            Some(s) => (
                s.total_len,
                s.capacity,
                s.segments.iter().map(|seg| (seg.kind, seg.len)).collect(),
            ),
            None => (0, 0, Vec::new()),
        }
    }

    fn auto_i64_inputs(&self) -> BTreeMap<ValId, i64> {
        self.inner.borrow().auto_i64_inputs.clone()
    }

    fn ulysses_rank(&self) -> UlyssesRankConfig {
        self.inner.borrow().builder.ulysses_rank()
    }

    fn set_last_node_sequence_parallel(&self, sp: bool) {
        let mut inner = self.inner.borrow_mut();
        if let Some(nid) = inner.builder.last_node_id() {
            inner.builder.set_node_sequence_parallel(nid, sp);
        }
    }

    fn set_last_node_ulysses_meta(&self, meta: UlyssesAttnMeta) {
        let mut inner = self.inner.borrow_mut();
        if let Some(nid) = inner.builder.last_node_id() {
            inner.builder.set_node_ulysses_meta(nid, meta);
        }
    }

    fn add_input(&self, name: &str, desc: TensorDesc) -> ValId {
        let mut inner = self.inner.borrow_mut();
        let id = inner.builder.input(name, desc.clone());
        inner.value_descs.push(desc);
        id
    }

    fn next_anon_id(&self) -> usize {
        let mut inner = self.inner.borrow_mut();
        let id = inner.next_anon_op;
        inner.next_anon_op = inner.next_anon_op.saturating_add(1);
        id
    }

    fn block_enter(&self, name: String) -> BlockId {
        self.inner.borrow_mut().builder.block_enter(name)
    }

    fn block_exit(&self, block: BlockId) {
        self.inner.borrow_mut().builder.block_exit(block);
    }

    fn declare_state(&self, name: String, kind: StateKind, desc: TensorDesc) -> StateId {
        self.inner
            .borrow_mut()
            .builder
            .declare_state(name, kind, desc)
    }

    fn state_desc(&self, state: StateId) -> AuthorResult<TensorDesc> {
        self.inner
            .borrow()
            .builder
            .state_desc(state)
            .cloned()
            .ok_or(AuthorError::Graph(GraphError::UnknownState(state)))
    }

    fn state_version(&self, state: StateId) -> AuthorResult<u64> {
        self.inner
            .borrow()
            .builder
            .state_version(state)
            .ok_or(AuthorError::Graph(GraphError::UnknownState(state)))
    }

    fn push_op(
        &self,
        name: String,
        op: OpKind,
        inputs: Vec<ValId>,
        output_descs: Vec<(String, TensorDesc)>,
        precision: PrecisionReq,
        state_reads: &[StateId],
        state_updates: &[StateId],
    ) -> Vec<ValId> {
        let mut inner = self.inner.borrow_mut();
        // Attention output inherits sequence partitioning strictly from Q (`inputs[0]`), never K/V.
        let in_part = if matches!(op, OpKind::Attention(_) | OpKind::MaskedAttention { .. }) {
            inputs
                .first()
                .and_then(|id| inner.partitioned.get(id).copied())
        } else {
            inputs
                .iter()
                .find_map(|id| inner.partitioned.get(id).copied())
        };
        // When concatenating along a partitioned sequence axis (e.g. sharded image K/V +
        // unpartitioned text K/V), sum every input's valid length instead of inheriting only
        // input 0's `global_len` (`review-5400-delta` A3).
        let out_part = if let (OpKind::Concat { axis, .. }, Some(part)) = (&op, in_part)
            && *axis == part.axis
        {
            let total_global_len: usize = inputs
                .iter()
                .map(|id| {
                    if let Some(p) = inner.partitioned.get(id)
                        && p.axis == *axis
                    {
                        p.global_len
                    } else {
                        inner
                            .value_descs
                            .get(id.index())
                            .and_then(|d| d.shape.get(*axis).copied())
                            .unwrap_or(0)
                    }
                })
                .sum();
            Some(PartitionInfo {
                axis: *axis,
                global_len: total_global_len,
            })
        } else {
            in_part
        };
        let is_gather = matches!(op, OpKind::GatherSequence { .. });
        let is_shard = matches!(op, OpKind::ShardSequence { .. });
        let descs_copy: Vec<TensorDesc> = output_descs.iter().map(|(_, d)| d.clone()).collect();
        let out_ids = inner.builder.push_op(
            name,
            op,
            inputs,
            output_descs,
            precision,
            state_reads,
            state_updates,
        );
        if out_part.is_some() && !is_gather {
            if let Some(nid) = inner.builder.last_node_id() {
                inner.builder.set_node_sequence_partitioned(nid, true);
            }
            if !is_shard && let Some(part) = out_part {
                for (&out_id, desc) in out_ids.iter().zip(descs_copy.iter()) {
                    if part.axis < desc.shape.len() {
                        inner.partitioned.insert(out_id, part);
                    }
                }
            }
        }
        inner.value_descs.extend(descs_copy);
        out_ids
    }
}

/// Legacy network math recorder (`Net<'p>`) retained for unmigrated crates outside
/// `strassen::prelude`; new code uses [`crate::author::ops::Ops`].
pub struct Net<'p> {
    sink: &'p (dyn RecordSink + 'p),
    slot: String,
    prefix: String,
    precision: Option<PrecisionReq>,
    adapter_subset: Option<Vec<String>>,
    _invariant: PhantomData<fn(&'p ()) -> &'p ()>,
}

impl<'p> Net<'p> {
    /// Record a single-output `forward(net, inputs)` into a concrete immutable [`OpGraph`] using
    /// the default weight slot (`"model"`).
    pub fn record<F>(
        input_descs: &[(&str, TensorDesc)],
        resolver: &dyn WeightResolver,
        f: F,
    ) -> AuthorResult<OpGraph>
    where
        F: for<'a> FnOnce(&Net<'a>, &[Value<'a>]) -> AuthorResult<Value<'a>>,
    {
        Self::record_with_slot(WeightSlot::DEFAULT, input_descs, resolver, f)
    }

    /// Record a single-output `forward(net, inputs)` with an explicit default weight slot name.
    pub fn record_with_slot<F>(
        default_slot: impl Into<String>,
        input_descs: &[(&str, TensorDesc)],
        resolver: &dyn WeightResolver,
        f: F,
    ) -> AuthorResult<OpGraph>
    where
        F: for<'a> FnOnce(&Net<'a>, &[Value<'a>]) -> AuthorResult<Value<'a>>,
    {
        Self::record_multi_with_slot(default_slot, input_descs, resolver, move |net, inputs| {
            Ok(vec![f(net, inputs)?])
        })
    }

    /// Record a multi-output `forward(net, inputs)` using the default weight slot (`"model"`).
    pub fn record_multi<F>(
        input_descs: &[(&str, TensorDesc)],
        resolver: &dyn WeightResolver,
        f: F,
    ) -> AuthorResult<OpGraph>
    where
        F: for<'a> FnOnce(&Net<'a>, &[Value<'a>]) -> AuthorResult<Vec<Value<'a>>>,
    {
        Self::record_multi_with_slot(WeightSlot::DEFAULT, input_descs, resolver, f)
    }

    /// Record a multi-output `forward(net, inputs)` with an explicit default weight slot name.
    pub fn record_multi_with_slot<F>(
        default_slot: impl Into<String>,
        input_descs: &[(&str, TensorDesc)],
        resolver: &dyn WeightResolver,
        f: F,
    ) -> AuthorResult<OpGraph>
    where
        F: for<'a> FnOnce(&Net<'a>, &[Value<'a>]) -> AuthorResult<Vec<Value<'a>>>,
    {
        Self::record_multi_with_slot_and_rank(
            default_slot,
            UlyssesRankConfig::single(),
            input_descs,
            resolver,
            f,
        )
    }

    /// Record a multi-output `forward(net, inputs)` with explicit slot and Ulysses rank topology.
    pub fn record_multi_with_slot_and_rank<F>(
        default_slot: impl Into<String>,
        ulysses_rank: UlyssesRankConfig,
        input_descs: &[(&str, TensorDesc)],
        resolver: &dyn WeightResolver,
        f: F,
    ) -> AuthorResult<OpGraph>
    where
        F: for<'a> FnOnce(&Net<'a>, &[Value<'a>]) -> AuthorResult<Vec<Value<'a>>>,
    {
        Self::record_multi_with_context(default_slot, ulysses_rank, input_descs, resolver, None, f)
    }

    /// Record a multi-output `forward(net, inputs)` with explicit slot, Ulysses rank topology,
    /// and validated per-slot JSON configurations (`Ops::config::<C>()`).
    pub(crate) fn record_multi_with_context<F>(
        default_slot: impl Into<String>,
        ulysses_rank: UlyssesRankConfig,
        input_descs: &[(&str, TensorDesc)],
        resolver: &dyn WeightResolver,
        slot_configs: Option<&BTreeMap<String, serde_json::Value>>,
        f: F,
    ) -> AuthorResult<OpGraph>
    where
        F: for<'a> FnOnce(&Net<'a>, &[Value<'a>]) -> AuthorResult<Vec<Value<'a>>>,
    {
        let state = RecordState {
            resolver,
            slot_configs,
            inner: RefCell::new(RecordInner::new(ulysses_rank)),
        };

        let input_ids: Vec<ValId> = {
            let mut inner = state.inner.borrow_mut();
            input_descs
                .iter()
                .map(|(name, desc)| {
                    let id = inner.builder.input(*name, desc.clone());
                    inner.value_descs.push(desc.clone());
                    id
                })
                .collect()
        };

        let output_ids: Vec<ValId> = {
            let sink: &dyn RecordSink = &state;
            let root = Net {
                sink,
                slot: default_slot.into(),
                prefix: String::new(),
                precision: None,
                adapter_subset: None,
                _invariant: PhantomData,
            };
            let input_vals: Vec<Value<'_>> = input_ids
                .iter()
                .map(|&id| Value {
                    id,
                    _invariant: PhantomData,
                })
                .collect();
            let outs = f(&root, &input_vals)?;
            outs.into_iter().map(|v| v.id).collect()
        };

        let mut inner = state.inner.into_inner();
        for out_id in output_ids {
            inner.builder.mark_output(out_id);
        }
        Ok(inner.builder.finish()?)
    }

    /// Current logical weight slot name bound to this scoped [`Ops`]/[`Net`] builder.
    #[inline]
    pub fn slot_name(&self) -> &str {
        &self.slot
    }

    /// Return a scoped [`Net`] bound to a named checkpoint weight slot (e.g., `net.slot("control")?`,
    /// `net.slot("base")?`) with a fresh empty key prefix, sharing the exact same recording graph
    /// and memory plan!
    pub fn slot(&self, slot: impl AsRef<str>) -> AuthorResult<Net<'p>> {
        let slot_name = slot.as_ref();
        if !self.sink.has_slot(slot_name) {
            return Err(AuthorError::UnknownSlot {
                slot: slot_name.to_owned(),
            });
        }
        Ok(Net {
            sink: self.sink,
            slot: slot_name.to_owned(),
            prefix: String::new(),
            precision: self.precision,
            adapter_subset: None,
            _invariant: PhantomData,
        })
    }

    /// Return a scoped [`Net`] bound to `role` with an explicit per-calculation adapter subset
    /// built via `req.adapter_set(role, names)?` (`API-REVISION.md` A9).
    pub fn slot_with(
        &self,
        role: impl AsRef<str>,
        set: &crate::author::needs::AdapterSet,
    ) -> AuthorResult<Net<'p>> {
        let role_name = role.as_ref();
        if set.role() != role_name {
            return Err(AuthorError::InvalidOp {
                op: "Ops::slot_with".into(),
                detail: format!(
                    "AdapterSet for role '{}' cannot be bound onto role '{role_name}'",
                    set.role()
                ),
            });
        }
        if !self.sink.has_slot(role_name) {
            return Err(AuthorError::UnknownSlot {
                slot: role_name.to_owned(),
            });
        }
        Ok(Net {
            sink: self.sink,
            slot: role_name.to_owned(),
            prefix: String::new(),
            precision: self.precision,
            adapter_subset: Some(set.names().to_vec()),
            _invariant: PhantomData,
        })
    }

    /// Inspect the logical [`TensorDesc`] (shape + logical dtype) of a bound weight in the
    /// active slot & prefix, or `None` if absent (`API-REVISION.md` A8/A9).
    pub fn weight_desc(&self, key: &str) -> Option<TensorDesc> {
        let full = self.full_key(key);
        let meta = self.sink.resolve_weight(&self.slot, &full).ok()?;
        let shape = meta.shape?;
        let dtype = match meta.encoding {
            WeightEncoding::F16 => DType::Fp16,
            WeightEncoding::F32 => DType::F32,
            WeightEncoding::Int8 => DType::I8,
            WeightEncoding::Fp8 => DType::Fp8E4m3,
            _ => DType::Bf16,
        };
        Some(TensorDesc::contiguous(shape, dtype))
    }

    /// Resolve the stored [`WeightEncoding`] for `"{prefix}.{local_key}"` in the active weight slot.
    pub fn weight_encoding(&self, local_key: &str) -> AuthorResult<WeightEncoding> {
        let full = self.full_key(local_key);
        Ok(self.sink.resolve_weight(&self.slot, &full)?.encoding)
    }

    /// Materialize a named checkpoint weight tensor in its stored dense dtype and cast to
    /// `target_dtype` if different (keeps CUDA `WeightConst` bind checks satisfied whether the
    /// checkpoint stores the parameter in `F32`, `BF16`, or `FP16`).
    pub fn weight_tensor_cast(
        &self,
        local_key: &str,
        shape: &[usize],
        target_dtype: DType,
    ) -> AuthorResult<Value<'p>> {
        let enc = self.weight_encoding(local_key)?;
        let native_dtype = match enc {
            WeightEncoding::F32 => DType::F32,
            WeightEncoding::Bf16 => DType::Bf16,
            WeightEncoding::F16 => DType::Fp16,
            other => {
                return Err(AuthorError::InvalidOp {
                    op: self.scoped_op_name(local_key),
                    detail: format!(
                        "weight_tensor_cast requires dense float encoding, got {other}"
                    ),
                });
            }
        };
        let v = self.weight_tensor(local_key, shape, native_dtype)?;
        if native_dtype == target_dtype {
            Ok(v)
        } else {
            self.cast(v, target_dtype)
        }
    }

    /// Active per-calculation adapter subset bound via [`Self::slot_with`], if any.
    #[inline]
    pub fn active_adapter_subset(&self) -> Option<&[String]> {
        self.adapter_subset.as_deref()
    }

    /// Read the scoped role's validated typed configuration (`SlotConfig`) during recording.
    pub fn config<C: SlotConfig>(&self) -> AuthorResult<C> {
        let raw = self.sink.slot_config_json(&self.slot)?;
        serde_json::from_value(raw).map_err(|e| AuthorError::InvalidOp {
            op: "Ops::config".into(),
            detail: format!("slot '{}' config decode failed: {e}", self.slot),
        })
    }

    /// Register a named upstream tap site (live only when selected by caller `Taps`).
    pub fn tap_layer(&self, name: &'static str, layer: Option<usize>, v: Value<'p>) -> Value<'p> {
        self.sink.record_tap(name, layer, v.id);
        v
    }

    /// Inspect all taps recorded so far in this recording.
    pub(crate) fn recorded_taps(&self) -> Vec<(&'static str, Option<usize>, Value<'p>)> {
        self.sink
            .recorded_taps()
            .into_iter()
            .map(|(n, l, id)| (n, l, self.wrap_val(id)))
            .collect()
    }

    /// Return a child [`Net`] with `name` appended to the dot-separated key prefix.
    pub fn sub(&self, name: impl AsRef<str>) -> Net<'p> {
        let segment = name.as_ref();
        let next_prefix = if self.prefix.is_empty() {
            segment.to_owned()
        } else if segment.is_empty() {
            self.prefix.clone()
        } else {
            format!("{}.{segment}", self.prefix)
        };
        Net {
            sink: self.sink,
            slot: self.slot.clone(),
            prefix: next_prefix,
            precision: self.precision,
            adapter_subset: self.adapter_subset.clone(),
            _invariant: PhantomData,
        }
    }

    /// Return a scoped [`Net`] overriding the default D5 [`PrecisionReq`] for sensitive layers
    /// (e.g., outlier projections or exact-F32 attention blocks).
    pub fn with_precision(&self, req: PrecisionReq) -> Net<'p> {
        Net {
            sink: self.sink,
            slot: self.slot.clone(),
            prefix: self.prefix.clone(),
            precision: Some(req),
            adapter_subset: self.adapter_subset.clone(),
            _invariant: PhantomData,
        }
    }

    /// Record an indexed transformer/residual block region (`BlockEnter` .. `BlockExit`) under
    /// prefix `"{collection}.{idx}"`, enabling the 4-regime `PartialResidentPin` + `StreamTail`
    /// lookahead residency planner automatically!
    pub fn block<T>(
        &self,
        idx: usize,
        collection: &str,
        f: impl FnOnce(&Net<'p>) -> AuthorResult<T>,
    ) -> AuthorResult<T> {
        let sub_name = if collection.is_empty() {
            idx.to_string()
        } else {
            format!("{collection}.{idx}")
        };
        self.block_named(&sub_name, f)
    }

    /// Record a named block region (`BlockEnter` .. `BlockExit`) under prefix `name`.
    pub fn block_named<T>(
        &self,
        name: &str,
        f: impl FnOnce(&Net<'p>) -> AuthorResult<T>,
    ) -> AuthorResult<T> {
        let child = self.sub(name);
        let block_label = format!("{}:{}", child.slot, child.prefix);
        let bid = self.sink.block_enter(block_label);
        let res = f(&child);
        self.sink.block_exit(bid);
        res
    }

    /// Borrow the crate-internal dynamic input recorder for `Step<'g>` tables and noise.
    #[inline]
    pub(crate) fn input_recorder(&self) -> InputRecorder<'p> {
        InputRecorder {
            sink: self.sink,
            _invariant: PhantomData,
        }
    }

    /// Current active weight slot name.
    #[inline]
    pub fn current_slot(&self) -> &str {
        &self.slot
    }

    /// Current active dot-separated weight key prefix.
    #[inline]
    pub fn current_prefix(&self) -> &str {
        &self.prefix
    }

    /// Inspect the concrete [`TensorDesc`] of a recorded [`Value`].
    pub fn desc(&self, val: Value<'p>) -> AuthorResult<TensorDesc> {
        self.sink.value_desc(val.id)
    }

    /// Inspect the concrete shape of a recorded [`Value`].
    pub fn shape(&self, val: Value<'p>) -> AuthorResult<Vec<usize>> {
        Ok(self.desc(val)?.shape)
    }

    /// Inspect the scalar [`DType`] of a recorded [`Value`].
    pub fn dtype(&self, val: Value<'p>) -> AuthorResult<DType> {
        Ok(self.desc(val)?.dtype)
    }

    /// Inspect the semantic [`Layout`] of a recorded [`Value`].
    pub fn layout(&self, val: Value<'p>) -> AuthorResult<Layout> {
        Ok(self.desc(val)?.layout)
    }

    /// Return `true` if `"{prefix}.{local_key}"` exists in the active weight slot.
    pub fn has_weight(&self, local_key: &str) -> bool {
        let full = self.full_key(local_key);
        self.sink.contains_weight(&self.slot, &full)
    }

    pub(crate) fn value_partition(&self, val: Value<'p>) -> Option<PartitionInfo> {
        self.sink.value_partition(val.id)
    }

    // ------------------------------------------------------------------------
    // Explicit versioned state (KV cache, recurrent state, prefix reuse)
    // ------------------------------------------------------------------------

    /// Declare a versioned state buffer (KV cache, recurrent state, or prefix reuse).
    pub fn declare_state(
        &self,
        name: impl Into<String>,
        kind: StateKind,
        desc: TensorDesc,
    ) -> State<'p> {
        State {
            id: self.sink.declare_state(name.into(), kind, desc),
            _invariant: PhantomData,
        }
    }

    /// Inspect the current version of a declared [`State`].
    pub fn state_version(&self, state: State<'p>) -> AuthorResult<u64> {
        self.sink.state_version(state.id)
    }

    /// Capture an explicit [`StateUse`] token for reading `state` at its current version.
    pub fn state_in(&self, state: State<'p>) -> AuthorResult<StateUse> {
        let version = self.state_version(state)?;
        Ok(StateUse {
            state: state.id,
            version,
        })
    }

    /// Record an explicit state commit node advancing `state`'s version after producing `value`.
    pub fn state_out(
        &self,
        name: &str,
        value: Value<'p>,
        state: State<'p>,
    ) -> AuthorResult<(Value<'p>, StateUse)> {
        let state = state.id;
        let desc = self.desc(value)?;
        let op_name = self.scoped_op_name(name);
        let expected = self.sink.state_desc(state)?;
        if expected != desc {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!("state {state} expects {expected:?}, got {desc:?}"),
            });
        }
        let prec = self.precision.unwrap_or_else(PrecisionReq::exact_dense);
        let outs = self.sink.push_op(
            op_name.clone(),
            OpKind::Reshape {
                target_shape: desc.shape.clone(),
            },
            vec![value.id],
            vec![(format!("{op_name}.out"), desc)],
            prec,
            &[state],
            &[state],
        );
        let new_ver = self.sink.state_version(state)?;
        Ok((
            self.wrap_val(outs[0]),
            StateUse {
                state,
                version: new_ver,
            },
        ))
    }

    // ------------------------------------------------------------------------
    // Named weight-backed neural network ops
    // ------------------------------------------------------------------------

    /// Linear projection `y = x @ W^T` deriving weight key `"{prefix}.{name}.weight"`.
    pub fn linear(&self, name: &str, x: Value<'p>, out_features: usize) -> AuthorResult<Value<'p>> {
        self.linear_impl(name, x, out_features, BiasMode::None)
    }

    /// Linear projection with required bias `y = x @ W^T + b` deriving
    /// `"{prefix}.{name}.weight"` and `"{prefix}.{name}.bias"`.
    pub fn linear_bias(
        &self,
        name: &str,
        x: Value<'p>,
        out_features: usize,
    ) -> AuthorResult<Value<'p>> {
        self.linear_impl(name, x, out_features, BiasMode::Required)
    }

    /// Linear projection attaching `"{prefix}.{name}.bias"` automatically if present in the
    /// checkpoint resolver.
    pub fn linear_opt_bias(
        &self,
        name: &str,
        x: Value<'p>,
        out_features: usize,
    ) -> AuthorResult<Value<'p>> {
        self.linear_impl(name, x, out_features, BiasMode::Optional)
    }

    /// Linear projection resolving explicit checkpoint `weight_key` (`[out_features, in_features]`)
    /// and optional `bias_key` (`[out_features]`), e.g. `MultiheadAttention` `in_proj_weight`/`in_proj_bias`.
    pub fn linear_with_keys(
        &self,
        name: &str,
        weight_key: &str,
        bias_key: Option<&str>,
        x: Value<'p>,
        out_features: usize,
    ) -> AuthorResult<Value<'p>> {
        let x_desc = self.desc(x)?;
        let in_features = *x_desc
            .shape
            .last()
            .ok_or_else(|| AuthorError::InvalidShape {
                op: self.scoped_op_name(name),
                detail: "linear requires rank >= 1 input".to_owned(),
            })?;
        let weight = if out_features == 1
            && self
                .weight_desc(weight_key)
                .is_some_and(|d| d.shape == [in_features])
        {
            self.resolve_weight_checked(weight_key, Some(&[in_features]))?
        } else {
            self.resolve_weight_checked(weight_key, Some(&[out_features, in_features]))?
        };
        let bias = bias_key
            .map(|bk| self.resolve_weight_checked(bk, Some(&[out_features])))
            .transpose()?;
        self.push_linear(name, x, x_desc, in_features, out_features, weight, bias)
    }

    fn linear_impl(
        &self,
        name: &str,
        x: Value<'p>,
        out_features: usize,
        bias_mode: BiasMode,
    ) -> AuthorResult<Value<'p>> {
        let x_desc = self.desc(x)?;
        let in_features = *x_desc
            .shape
            .last()
            .ok_or_else(|| AuthorError::InvalidShape {
                op: self.scoped_op_name(name),
                detail: "linear requires rank >= 1 input".to_owned(),
            })?;
        let w_key = format!("{name}.weight");
        let weight = if out_features == 1
            && self
                .weight_desc(&w_key)
                .is_some_and(|d| d.shape == [in_features])
        {
            self.resolve_weight_checked(&w_key, Some(&[in_features]))?
        } else {
            self.resolve_weight_checked(&w_key, Some(&[out_features, in_features]))?
        };
        let bias = self.resolve_bias(name, out_features, bias_mode)?;
        self.push_linear(name, x, x_desc, in_features, out_features, weight, bias)
    }

    #[allow(clippy::too_many_arguments)]
    fn push_linear(
        &self,
        name: &str,
        x: Value<'p>,
        x_desc: TensorDesc,
        in_features: usize,
        out_features: usize,
        weight: WeightRef,
        bias: Option<WeightRef>,
    ) -> AuthorResult<Value<'p>> {
        let mut out_shape = x_desc.shape.clone();
        if let Some(last) = out_shape.last_mut() {
            *last = out_features;
        }
        // Dense F32 linear weights (e.g. Qwen4 `ffn_gate_inp_shexp.weight` in GGUF) pair with
        // `cublaslt_matmul_f32` (F32 activations), so upcast BF16/FP16 activations and downcast
        // the linear output back to `x_desc.dtype`.
        let cast_f32_linear = weight.encoding == WeightEncoding::F32
            && x_desc.dtype != DType::F32
            && bias
                .as_ref()
                .is_none_or(|b| b.encoding == WeightEncoding::F32);
        let x_in = if cast_f32_linear {
            self.cast(x, DType::F32)?
        } else {
            x
        };
        let compute_dtype = if cast_f32_linear {
            DType::F32
        } else {
            x_desc.dtype
        };
        // Dense non-GGML `Linear` requires bias encoding == activation dtype on CUDA, whereas
        // GGUF `mmproj` checkpoints store `BF16`/`F16` weights alongside `F32` biases. Split
        // mismatched dense float biases into `WeightConst` (which casts natively) + `Add`.
        let bias_matches_compute = |enc: WeightEncoding, dt: DType| {
            matches!(
                (enc, dt),
                (WeightEncoding::F32, DType::F32)
                    | (WeightEncoding::Bf16, DType::Bf16)
                    | (WeightEncoding::F16, DType::Fp16)
            )
        };
        let (inline_bias, split_bias) = match bias {
            Some(b)
                if !weight.encoding.is_ggml()
                    && b.encoding.is_dense()
                    && !bias_matches_compute(b.encoding, compute_dtype) =>
            {
                (None, Some(b))
            }
            other => (other, None),
        };
        let out_desc = TensorDesc::new(out_shape.clone(), compute_dtype, x_desc.layout);
        let prec = self
            .precision
            .unwrap_or_else(|| PrecisionReq::for_weight_encoding(weight.encoding));
        let op_name = self.scoped_op_name(name);
        let outs = self.sink.push_op(
            op_name.clone(),
            OpKind::Linear {
                in_features,
                out_features,
                weight,
                bias: inline_bias,
            },
            vec![x_in.id],
            vec![(format!("{op_name}.out"), out_desc)],
            prec,
            &[],
            &[],
        );
        let mut y = self.wrap_val(outs[0]);
        if let Some(b_ref) = split_bias {
            let b_desc = TensorDesc::contiguous(vec![out_features], compute_dtype);
            let b_prec = self
                .precision
                .unwrap_or_else(|| PrecisionReq::for_weight_encoding(b_ref.encoding));
            let b_op_name = format!("{op_name}.bias");
            let b_outs = self.sink.push_op(
                b_op_name.clone(),
                OpKind::WeightConst { weight: b_ref },
                vec![],
                vec![(format!("{b_op_name}.out"), b_desc)],
                b_prec,
                &[],
                &[],
            );
            let mut b_val = self.wrap_val(b_outs[0]);
            if out_shape.len() > 1 {
                let mut b_shape = vec![1usize; out_shape.len()];
                *b_shape.last_mut().expect("rank >= 2") = out_features;
                b_val = self.reshape(b_val, b_shape)?;
                b_val = self.expand(b_val, &out_shape)?;
            }
            y = self.add(y, b_val)?;
        }
        if cast_f32_linear {
            self.cast(y, x_desc.dtype)
        } else {
            Ok(y)
        }
    }

    /// Affine-less RMSNorm (`weight = None`).
    pub fn rms_norm(&self, name: &str, x: Value<'p>, eps: f32) -> AuthorResult<Value<'p>> {
        let x_desc = self.desc(x)?;
        if x_desc.shape.is_empty() {
            return Err(AuthorError::InvalidShape {
                op: self.scoped_op_name(name),
                detail: "rms_norm requires rank >= 1 input".to_owned(),
            });
        }
        let op_name = self.scoped_op_name(name);
        let prec = self.precision.unwrap_or_else(PrecisionReq::exact_dense);
        let outs = self.sink.push_op(
            op_name.clone(),
            OpKind::RmsNorm {
                eps: CanonicalF32::new(eps),
                weight: None,
                zero_centered: false,
                streams: 1,
            },
            vec![x.id],
            vec![(format!("{op_name}.out"), x_desc)],
            prec,
            &[],
            &[],
        );
        Ok(self.wrap_val(outs[0]))
    }

    /// Weighted RMSNorm deriving `"{prefix}.{name}.weight"` and validating `[dim]`.
    pub fn rms_norm_weighted(&self, name: &str, x: Value<'p>, eps: f32) -> AuthorResult<Value<'p>> {
        let x_desc = self.desc(x)?;
        let dim = *x_desc
            .shape
            .last()
            .ok_or_else(|| AuthorError::InvalidShape {
                op: self.scoped_op_name(name),
                detail: "rms_norm_weighted requires rank >= 1 input".to_owned(),
            })?;
        self.rms_norm_with_weight_ext(name, &format!("{name}.weight"), &[dim], x, eps, false)
    }

    /// Zero-centered weighted RMSNorm `(1 + weight) * rms_norm(x, eps)` deriving
    /// `"{prefix}.{name}.weight"` and validating `[dim]` (`cr-445` Qwen3.5 HF weights).
    pub fn rms_norm_zero_centered(
        &self,
        name: &str,
        x: Value<'p>,
        eps: f32,
    ) -> AuthorResult<Value<'p>> {
        let x_desc = self.desc(x)?;
        let dim = *x_desc
            .shape
            .last()
            .ok_or_else(|| AuthorError::InvalidShape {
                op: self.scoped_op_name(name),
                detail: "rms_norm_zero_centered requires rank >= 1 input".to_owned(),
            })?;
        self.rms_norm_with_weight_ext(name, &format!("{name}.weight"), &[dim], x, eps, true)
    }

    /// Weighted RMSNorm resolving an explicit `weight_key` and checkpoint `weight_shape`, whose
    /// elements cover `x`'s last axis (e.g., Qwen-Image VAE's `"{name}.gamma"` stored as
    /// `[C, 1, 1, 1]` or `[C, 1, 1]`) or its last few: for `x: [tokens, streams, dim]` a weight of
    /// `streams * dim` has a part for each stream. Rows are normalized one by one either way.
    pub fn rms_norm_with_weight(
        &self,
        name: &str,
        weight_key: &str,
        weight_shape: &[usize],
        x: Value<'p>,
        eps: f32,
        zero_centered: bool,
    ) -> AuthorResult<Value<'p>> {
        self.rms_norm_with_weight_ext(name, weight_key, weight_shape, x, eps, zero_centered)
    }

    fn rms_norm_with_weight_ext(
        &self,
        name: &str,
        weight_key: &str,
        weight_shape: &[usize],
        x: Value<'p>,
        eps: f32,
        zero_centered: bool,
    ) -> AuthorResult<Value<'p>> {
        let x_desc = self.desc(x)?;
        let op_name = self.scoped_op_name(name);
        let dim = *x_desc
            .shape
            .last()
            .ok_or_else(|| AuthorError::InvalidShape {
                op: op_name.clone(),
                detail: "rms_norm_with_weight requires rank >= 1 input".to_owned(),
            })?;
        let w_numel = checked_shape_numel(weight_shape, &op_name)?;
        let mut covers = x_desc.shape.iter().rev().scan(1, |n: &mut usize, d| {
            *n = n.saturating_mul(*d);
            Some(*n)
        });
        if dim == 0 || !covers.any(|n| n == w_numel) {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!(
                    "rms_norm_with_weight '{weight_key}' shape {weight_shape:?} ({w_numel} elems) covers none of the last axes of {:?}",
                    x_desc.shape
                ),
            });
        }
        let weight = self.resolve_weight_checked(weight_key, Some(weight_shape))?;
        let prec = self
            .precision
            .unwrap_or_else(|| PrecisionReq::for_weight_encoding(weight.encoding));
        let outs = self.sink.push_op(
            op_name.clone(),
            OpKind::RmsNorm {
                eps: CanonicalF32::new(eps),
                weight: Some(weight),
                zero_centered,
                streams: w_numel / dim,
            },
            vec![x.id],
            vec![(format!("{op_name}.out"), x_desc)],
            prec,
            &[],
            &[],
        );
        Ok(self.wrap_val(outs[0]))
    }

    /// LayerNorm with optional affine parameters (`"{prefix}.{name}.weight"` / `".bias"`).
    pub fn layer_norm(
        &self,
        name: &str,
        x: Value<'p>,
        eps: f32,
        affine: bool,
    ) -> AuthorResult<Value<'p>> {
        let x_desc = self.desc(x)?;
        let dim = *x_desc
            .shape
            .last()
            .ok_or_else(|| AuthorError::InvalidShape {
                op: self.scoped_op_name(name),
                detail: "layer_norm requires rank >= 1 input".to_owned(),
            })?;
        let (weight, bias) = if affine {
            let w = self.resolve_weight_checked(&format!("{name}.weight"), Some(&[dim]))?;
            let b = self.resolve_bias(name, dim, BiasMode::Optional)?;
            (Some(w), b)
        } else {
            (None, None)
        };
        let cast_f32_ln = x_desc.dtype != DType::F32
            && weight
                .as_ref()
                .is_some_and(|w| w.encoding == WeightEncoding::F32)
            && bias
                .as_ref()
                .is_none_or(|b| b.encoding == WeightEncoding::F32);
        let x_in = if cast_f32_ln {
            self.cast(x, DType::F32)?
        } else {
            x
        };
        let out_desc = if cast_f32_ln {
            TensorDesc::new(x_desc.shape.clone(), DType::F32, x_desc.layout)
        } else {
            x_desc.clone()
        };
        let prec = self.precision.unwrap_or_else(|| match &weight {
            Some(w) => PrecisionReq::for_weight_encoding(w.encoding),
            None => PrecisionReq::exact_dense(),
        });
        let op_name = self.scoped_op_name(name);
        let outs = self.sink.push_op(
            op_name.clone(),
            OpKind::LayerNorm {
                eps: CanonicalF32::new(eps),
                affine,
                weight,
                bias,
            },
            vec![x_in.id],
            vec![(format!("{op_name}.out"), out_desc)],
            prec,
            &[],
            &[],
        );
        let y = self.wrap_val(outs[0]);
        if cast_f32_ln {
            self.cast(y, x_desc.dtype)
        } else {
            Ok(y)
        }
    }

    /// GroupNorm (`[N, C, ...]`) deriving optional `"{prefix}.{name}.weight"` and `".bias"`.
    pub fn group_norm(
        &self,
        name: &str,
        x: Value<'p>,
        groups: usize,
        eps: f32,
    ) -> AuthorResult<Value<'p>> {
        let x_desc = self.desc(x)?;
        if x_desc.shape.len() < 2 {
            return Err(AuthorError::InvalidShape {
                op: self.scoped_op_name(name),
                detail: format!("group_norm requires rank >= 2, got {:?}", x_desc.shape),
            });
        }
        let channels = x_desc.shape[1];
        if groups == 0 || !channels.is_multiple_of(groups) {
            return Err(AuthorError::InvalidShape {
                op: self.scoped_op_name(name),
                detail: format!("group_norm channels={channels} not divisible by groups={groups}"),
            });
        }
        let weight =
            self.resolve_optional_weight_checked(&format!("{name}.weight"), Some(&[channels]))?;
        let bias = self.resolve_bias(name, channels, BiasMode::Optional)?;
        let prec = self.precision.unwrap_or_else(|| match &weight {
            Some(w) => PrecisionReq::for_weight_encoding(w.encoding),
            None => PrecisionReq::exact_dense(),
        });
        let op_name = self.scoped_op_name(name);
        let outs = self.sink.push_op(
            op_name.clone(),
            OpKind::GroupNorm {
                groups,
                eps: CanonicalF32::new(eps),
                weight,
                bias,
            },
            vec![x.id],
            vec![(format!("{op_name}.out"), x_desc)],
            prec,
            &[],
            &[],
        );
        Ok(self.wrap_val(outs[0]))
    }

    /// 2D Convolution (`groups = 1`, optional bias auto-detected) deriving
    /// `"{prefix}.{name}.weight"` and optional `"{prefix}.{name}.bias"`.
    pub fn conv2d(
        &self,
        name: &str,
        x: Value<'p>,
        out_channels: usize,
        kernel: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
    ) -> AuthorResult<Value<'p>> {
        self.conv2d_grouped(
            name,
            x,
            out_channels,
            kernel,
            stride,
            padding,
            1,
            BiasMode::Optional,
        )
    }

    /// General grouped 2D Convolution with explicit bias policy.
    #[allow(clippy::too_many_arguments)]
    pub fn conv2d_grouped(
        &self,
        name: &str,
        x: Value<'p>,
        out_channels: usize,
        kernel: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
        groups: usize,
        bias_mode: BiasMode,
    ) -> AuthorResult<Value<'p>> {
        let weight_key = format!("{name}.weight");
        self.conv2d_grouped_with_weight_key(
            name,
            &weight_key,
            x,
            out_channels,
            kernel,
            stride,
            padding,
            groups,
            bias_mode,
        )
    }

    /// Grouped 2D convolution referencing an explicit relative `weight_key` (e.g. stock llama.cpp
    /// `v.patch_embd.weight.1` whose tensor name does not end with `.weight`).
    #[allow(clippy::too_many_arguments)]
    pub fn conv2d_grouped_with_weight_key(
        &self,
        name: &str,
        weight_key: &str,
        x: Value<'p>,
        out_channels: usize,
        kernel: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
        groups: usize,
        bias_mode: BiasMode,
    ) -> AuthorResult<Value<'p>> {
        let x_desc = self.desc(x)?;
        if x_desc.shape.len() != 4 {
            return Err(AuthorError::InvalidShape {
                op: self.scoped_op_name(name),
                detail: format!("conv2d requires 4D input, got {:?}", x_desc.shape),
            });
        }
        let is_nhwc = x_desc.layout == Layout::Nhwc;
        let (batch, in_channels, h_in, w_in) = if is_nhwc {
            (
                x_desc.shape[0],
                x_desc.shape[3],
                x_desc.shape[1],
                x_desc.shape[2],
            )
        } else {
            (
                x_desc.shape[0],
                x_desc.shape[1],
                x_desc.shape[2],
                x_desc.shape[3],
            )
        };
        if groups == 0
            || !in_channels.is_multiple_of(groups)
            || !out_channels.is_multiple_of(groups)
        {
            return Err(AuthorError::InvalidShape {
                op: self.scoped_op_name(name),
                detail: format!(
                    "conv2d in_channels={in_channels}, out_channels={out_channels} invalid for groups={groups}"
                ),
            });
        }
        let h_out = conv_out_dim(
            h_in,
            kernel[0],
            stride[0],
            padding[0],
            &self.scoped_op_name(name),
        )?;
        let w_out = conv_out_dim(
            w_in,
            kernel[1],
            stride[1],
            padding[1],
            &self.scoped_op_name(name),
        )?;

        let weight = {
            let full = self.full_key(weight_key);
            let meta = self.sink.resolve_weight(&self.slot, &full)?;
            let expected_4d = [out_channels, in_channels / groups, kernel[0], kernel[1]];
            let accept_conv1d = groups == in_channels
                && groups == out_channels
                && kernel[0] == 1
                && (meta.shape.as_deref() == Some(&[out_channels, 1, kernel[1]])
                    || meta.shape.as_deref() == Some(&[out_channels, kernel[1]]));
            if let Some(actual) = meta.shape.as_deref()
                && actual != expected_4d
                && !accept_conv1d
            {
                return Err(AuthorError::WeightShapeMismatch {
                    slot: self.slot.clone(),
                    key: full,
                    expected: expected_4d.to_vec(),
                    actual: actual.to_vec(),
                });
            }
            WeightRef::new(self.slot.clone(), full, meta.bytes, meta.encoding)
                .with_adapter_subset(self.adapter_subset.clone())
        };
        let bias = self.resolve_bias(name, out_channels, bias_mode)?;

        let out_shape = if is_nhwc {
            vec![batch, h_out, w_out, out_channels]
        } else {
            vec![batch, out_channels, h_out, w_out]
        };
        let cast_f32_conv = weight.encoding == WeightEncoding::F32
            && x_desc.dtype != DType::F32
            && bias
                .as_ref()
                .is_none_or(|b| b.encoding == WeightEncoding::F32);
        let x_in = if cast_f32_conv {
            self.cast(x, DType::F32)?
        } else {
            x
        };
        let compute_dtype = if cast_f32_conv {
            DType::F32
        } else {
            x_desc.dtype
        };
        let out_desc = TensorDesc::new(out_shape, compute_dtype, x_desc.layout);
        let prec = self
            .precision
            .unwrap_or_else(|| PrecisionReq::for_weight_encoding(weight.encoding));
        let op_name = self.scoped_op_name(name);
        let outs = self.sink.push_op(
            op_name.clone(),
            OpKind::Conv2d {
                in_channels,
                out_channels,
                kernel,
                stride,
                padding,
                groups,
                weight,
                bias,
            },
            vec![x_in.id],
            vec![(format!("{op_name}.out"), out_desc)],
            prec,
            &[],
            &[],
        );
        let out_val = self.wrap_val(outs[0]);
        if cast_f32_conv {
            self.cast(out_val, x_desc.dtype)
        } else {
            Ok(out_val)
        }
    }

    /// 3D Convolution (`[N, C, T, H, W]`, `groups = 1`, optional bias auto-detected).
    pub fn conv3d(
        &self,
        name: &str,
        x: Value<'p>,
        out_channels: usize,
        kernel: [usize; 3],
        stride: [usize; 3],
        padding: [usize; 3],
    ) -> AuthorResult<Value<'p>> {
        self.conv3d_grouped(
            name,
            x,
            out_channels,
            kernel,
            stride,
            padding,
            1,
            BiasMode::Optional,
        )
    }

    /// General grouped 3D Convolution (`[N, C, T, H, W]`) with explicit bias policy.
    #[allow(clippy::too_many_arguments)]
    pub fn conv3d_grouped(
        &self,
        name: &str,
        x: Value<'p>,
        out_channels: usize,
        kernel: [usize; 3],
        stride: [usize; 3],
        padding: [usize; 3],
        groups: usize,
        bias_mode: BiasMode,
    ) -> AuthorResult<Value<'p>> {
        let x_desc = self.desc(x)?;
        if x_desc.shape.len() != 5 {
            return Err(AuthorError::InvalidShape {
                op: self.scoped_op_name(name),
                detail: format!("conv3d requires 5D NCDHW input, got {:?}", x_desc.shape),
            });
        }
        let batch = x_desc.shape[0];
        let in_channels = x_desc.shape[1];
        if groups == 0
            || !in_channels.is_multiple_of(groups)
            || !out_channels.is_multiple_of(groups)
        {
            return Err(AuthorError::InvalidShape {
                op: self.scoped_op_name(name),
                detail: format!(
                    "conv3d in_channels={in_channels}, out_channels={out_channels} invalid for groups={groups}"
                ),
            });
        }
        let op_name = self.scoped_op_name(name);
        let t_out = conv_out_dim(x_desc.shape[2], kernel[0], stride[0], padding[0], &op_name)?;
        let h_out = conv_out_dim(x_desc.shape[3], kernel[1], stride[1], padding[1], &op_name)?;
        let w_out = conv_out_dim(x_desc.shape[4], kernel[2], stride[2], padding[2], &op_name)?;

        let weight = self.resolve_weight_checked(
            &format!("{name}.weight"),
            Some(&[
                out_channels,
                in_channels / groups,
                kernel[0],
                kernel[1],
                kernel[2],
            ]),
        )?;
        let bias = self.resolve_bias(name, out_channels, bias_mode)?;

        let out_desc = TensorDesc::new(
            vec![batch, out_channels, t_out, h_out, w_out],
            x_desc.dtype,
            x_desc.layout,
        );
        let prec = self
            .precision
            .unwrap_or_else(|| PrecisionReq::for_weight_encoding(weight.encoding));
        let outs = self.sink.push_op(
            op_name.clone(),
            OpKind::Conv3d {
                in_channels,
                out_channels,
                kernel,
                stride,
                padding,
                groups,
                weight,
                bias,
            },
            vec![x.id],
            vec![(format!("{op_name}.out"), out_desc)],
            prec,
            &[],
            &[],
        );
        Ok(self.wrap_val(outs[0]))
    }

    /// 3D convolution with channels last (`[N, T, H, W, C]`) whose temporal kernel sees only the past, in one op with what
    /// surrounds it in a residual block: GroupNorm over each frame, SiLU and padding before it, and a sum after it. The
    /// second value is there if [`CausalConv3d::keep`] asks for frames.
    pub fn causal_conv3d(
        &self,
        name: &str,
        x: Value<'p>,
        out_channels: usize,
        kernel: [usize; 3],
        with: CausalConv3d<'p, '_>,
    ) -> AuthorResult<(Value<'p>, Option<Value<'p>>)> {
        let CausalConv3d { stride, edges, mirror, before, keep, pre_norm, residual } = with;
        let op_name = self.scoped_op_name(name);
        let refuse = |detail: String| AuthorError::InvalidShape { op: op_name.clone(), detail };
        let x_desc = self.desc(x)?;
        let (before, given) = match before {
            Before::Zeros => (FramesBefore::Zeros, None),
            Before::First => (FramesBefore::First, None),
            Before::Given(frames) => (FramesBefore::Given, Some(frames)),
            Before::Included => (FramesBefore::Included, None),
        };
        let padding = CausalPadding { before, edges, mirror };
        let given_desc = given.map(|given| self.desc(given)).transpose()?;
        let given_shape = given_desc.as_ref().filter(|given| given.dtype == x_desc.dtype).map(|given| given.shape.as_slice());
        let (read, shape) = causal_conv3d_shapes(&x_desc.shape, given_shape, out_channels, kernel, stride, padding)
            .filter(|(read, _)| keep <= read[1])
            .ok_or_else(|| refuse(format!("causal_conv3d can't take {:?} with {padding:?}, {given_desc:?} and keep {keep} frames", x_desc.shape)))?;
        let in_channels = x_desc.shape[4];
        let norm = pre_norm
            .map(|PreNorm { name, groups, eps }| {
                if groups == 0 || !in_channels.is_multiple_of(groups) {
                    return Err(refuse(format!("{in_channels} channels do not split into {groups} groups")));
                }
                Ok(FrameNorm {
                    groups,
                    eps: CanonicalF32::new(eps),
                    weight: self.resolve_weight_checked(&format!("{name}.weight"), Some(&[in_channels]))?,
                    bias: self.resolve_weight_checked(&format!("{name}.bias"), Some(&[in_channels]))?,
                })
            })
            .transpose()?;
        // A checkpoint of a picture's network holds a kernel over one frame without the axis of time.
        let key = format!("{name}.weight");
        let flat = kernel[0] == 1 && self.sink.resolve_weight(&self.slot, &self.full_key(&key))?.shape.is_some_and(|held| held.len() == 4);
        let mut held = vec![out_channels, in_channels];
        held.extend_from_slice(&kernel[usize::from(flat)..]);
        let weight = self.resolve_weight_checked(&key, Some(&held))?;
        let bias = self.resolve_bias(name, out_channels, BiasMode::Optional)?;
        let out_desc = TensorDesc::contiguous(shape, x_desc.dtype);
        let kept_desc = TensorDesc::contiguous(vec![read[0], keep, read[2], read[3], read[4]], x_desc.dtype);
        if let Some(residual) = residual {
            let residual = self.desc(residual)?;
            if residual.shape != out_desc.shape || residual.dtype != out_desc.dtype {
                return Err(refuse(format!("the sum needs {:?} {}, got {:?} {}", out_desc.shape, out_desc.dtype, residual.shape, residual.dtype)));
            }
        }
        let prec = self.precision.unwrap_or_else(|| PrecisionReq::for_weight_encoding(weight.encoding));
        let outs = self.sink.push_op(
            op_name.clone(),
            OpKind::CausalConv3d { in_channels, out_channels, kernel, stride, padding, keep, norm, weight, bias },
            std::iter::once(x).chain(given).chain(residual).map(|value| value.id).collect(),
            std::iter::once((format!("{op_name}.out"), out_desc))
                .chain((keep > 0).then(|| (format!("{op_name}.kept"), kept_desc)))
                .collect(),
            prec,
            &[],
            &[],
        );
        Ok((self.wrap_val(outs[0]), outs.get(1).map(|&kept| self.wrap_val(kept))))
    }

    // ------------------------------------------------------------------------
    // Attention & explicit D17 fast composites
    // ------------------------------------------------------------------------

    /// Scaled dot-product attention (`q, k, v` in `[B, S, H, D]` BSHD layout).
    pub fn attention(
        &self,
        q: Value<'p>,
        k: Value<'p>,
        v: Value<'p>,
        params: AttentionParams,
    ) -> AuthorResult<Value<'p>> {
        self.attention_with_state("attn", q, k, v, params, &[], &[])
    }

    /// Attention reads explicit KV-cache dependencies. Use [`Self::state_out`]
    /// for writes. The update list must be empty because attention provides no
    /// separate result tensor to commit to those states.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_with_state(
        &self,
        name: &str,
        q: Value<'p>,
        k: Value<'p>,
        v: Value<'p>,
        params: AttentionParams,
        state_reads: &[State<'p>],
        state_updates: &[State<'p>],
    ) -> AuthorResult<Value<'p>> {
        if !state_updates.is_empty() {
            return Err(AuthorError::InvalidOp {
                op: self.scoped_op_name(name),
                detail: "attention cannot commit state without a value. Use Net::state_out to write each tensor".into(),
            });
        }
        let q_desc = self.desc(q)?;
        let k_desc = self.desc(k)?;
        let v_desc = self.desc(v)?;
        let op_name = self.scoped_op_name(name);
        if q_desc.shape.len() != 4 || k_desc.shape.len() != 4 || v_desc.shape.len() != 4 {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!(
                    "attention requires 4D [B, S, H, D] inputs, got q={:?}, k={:?}, v={:?}",
                    q_desc.shape, k_desc.shape, v_desc.shape
                ),
            });
        }
        if q_desc.shape[2] != params.heads || q_desc.shape[3] != params.head_dim {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!(
                    "attention q shape {:?} disagrees with heads={}, head_dim={}",
                    q_desc.shape, params.heads, params.head_dim
                ),
            });
        }
        if k_desc.shape[2] != params.kv_heads || k_desc.shape[3] != params.head_dim {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!(
                    "attention k shape {:?} disagrees with kv_heads={}, head_dim={}",
                    k_desc.shape, params.kv_heads, params.head_dim
                ),
            });
        }
        let base_prec = self.precision.unwrap_or_else(PrecisionReq::exact_dense);
        let prec = base_prec.with_sparsity(params.mask.required_sparsity().mask());
        let outs = self.sink.push_op(
            op_name.clone(),
            OpKind::Attention(params),
            vec![q.id, k.id, v.id],
            vec![(format!("{op_name}.out"), q_desc)],
            prec,
            &state_reads.iter().map(|s| s.id).collect::<Vec<_>>(),
            &[],
        );
        Ok(self.wrap_val(outs[0]))
    }

    /// Explicit D17 composite: fused per-head Q/K RMSNorm + interleaved RoPE using default weight
    /// names `"norm_q"` and `"norm_k"` (`"{prefix}.norm_q.weight"`, `"{prefix}.norm_k.weight"`).
    pub fn qk_norm_rope(
        &self,
        q: Value<'p>,
        k: Value<'p>,
        cos: Value<'p>,
        sin: Value<'p>,
        eps: f32,
    ) -> AuthorResult<(Value<'p>, Value<'p>)> {
        self.qk_norm_rope_named(q, k, cos, sin, "norm_q", "norm_k", eps, true)
    }

    /// Explicit D17 composite: fused per-head Q/K RMSNorm + RoPE with explicit norm weight names
    /// and pairing convention (`interleaved = true` for adjacent pairs, `false` for split-half).
    #[allow(clippy::too_many_arguments)]
    pub fn qk_norm_rope_named(
        &self,
        q: Value<'p>,
        k: Value<'p>,
        cos: Value<'p>,
        sin: Value<'p>,
        q_norm_name: &str,
        k_norm_name: &str,
        eps: f32,
        interleaved: bool,
    ) -> AuthorResult<(Value<'p>, Value<'p>)> {
        let q_desc = self.desc(q)?;
        let k_desc = self.desc(k)?;
        let op_name = self.scoped_op_name("qk_norm_rope");
        if q_desc.shape.len() != 4 || k_desc.shape.len() != 4 {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!(
                    "qk_norm_rope requires 4D [B, S, H, D] q and k, got q={:?}, k={:?}",
                    q_desc.shape, k_desc.shape
                ),
            });
        }
        let heads = q_desc.shape[2];
        let kv_heads = k_desc.shape[2];
        let head_dim = q_desc.shape[3];
        if k_desc.shape[3] != head_dim {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!(
                    "qk_norm_rope head_dim mismatch: q={}, k={}",
                    head_dim, k_desc.shape[3]
                ),
            });
        }
        let q_weight =
            self.resolve_weight_checked(&format!("{q_norm_name}.weight"), Some(&[head_dim]))?;
        let k_weight =
            self.resolve_weight_checked(&format!("{k_norm_name}.weight"), Some(&[head_dim]))?;
        let prec = self
            .precision
            .unwrap_or_else(|| PrecisionReq::for_weight_encoding(q_weight.encoding));
        let outs = self.sink.push_op(
            op_name.clone(),
            OpKind::QkNormRope {
                heads,
                kv_heads,
                head_dim,
                eps: CanonicalF32::new(eps),
                interleaved,
                q_weight,
                k_weight,
            },
            vec![q.id, k.id, cos.id, sin.id],
            vec![
                (format!("{op_name}.q"), q_desc),
                (format!("{op_name}.k"), k_desc),
            ],
            prec,
            &[],
            &[],
        );
        Ok((self.wrap_val(outs[0]), self.wrap_val(outs[1])))
    }

    /// Explicit F32-safe AdaLN modulation (`cr-428`):
    /// `(1.0f + scale) * norm(x, eps) + shift` computed in F32 before output store, fixing the
    /// BF16 `1 + scale` quantization grid across DiT blocks.
    pub fn modulate(
        &self,
        x: Value<'p>,
        shift: Value<'p>,
        scale: Value<'p>,
        eps: f32,
        norm_kind: NormKind,
    ) -> AuthorResult<Value<'p>> {
        self.modulate_impl(None, x, shift, scale, eps, norm_kind)
    }

    /// Weighted variant of [`Self::modulate`] deriving `"{prefix}.{name}.weight"` (and optional
    /// `".bias"` when `norm_kind == NormKind::LayerNorm`).
    pub fn modulate_weighted(
        &self,
        name: &str,
        x: Value<'p>,
        shift: Value<'p>,
        scale: Value<'p>,
        eps: f32,
        norm_kind: NormKind,
    ) -> AuthorResult<Value<'p>> {
        self.modulate_impl(Some(name), x, shift, scale, eps, norm_kind)
    }

    fn modulate_impl(
        &self,
        name: Option<&str>,
        x: Value<'p>,
        shift: Value<'p>,
        scale: Value<'p>,
        eps: f32,
        norm_kind: NormKind,
    ) -> AuthorResult<Value<'p>> {
        self.modulate_ext(name, x, Some(shift), scale, eps, norm_kind, false)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn modulate_ext(
        &self,
        weight_key: Option<&str>,
        x: Value<'p>,
        shift: Option<Value<'p>>,
        scale: Value<'p>,
        eps: f32,
        norm_kind: NormKind,
        zero_centered: bool,
    ) -> AuthorResult<Value<'p>> {
        let x_desc = self.desc(x)?;
        let scale_desc = self.desc(scale)?;
        let shift_desc = shift.map(|s| self.desc(s)).transpose()?;
        let op_name = match weight_key {
            Some(n) => self.scoped_op_name(n),
            None => self.anon_op_name("modulate"),
        };
        validate_mod_shape_and_dtype(&op_name, &x_desc, shift_desc.as_ref(), &scale_desc)?;
        let dim = *x_desc.shape.last().expect("validated non-empty");
        let (weight, bias) = match weight_key {
            Some(k) => {
                let w_key = if k.ends_with(".weight") {
                    k.to_owned()
                } else {
                    format!("{k}.weight")
                };
                let w = self.resolve_weight_checked(&w_key, Some(&[dim]))?;
                let b = match norm_kind {
                    NormKind::LayerNorm if !zero_centered => {
                        let base = k.strip_suffix(".weight").unwrap_or(k);
                        self.resolve_bias(base, dim, BiasMode::Optional)?
                    }
                    _ => None,
                };
                (Some(w), b)
            }
            None => (None, None),
        };
        let prec = self.precision.unwrap_or_else(|| match &weight {
            Some(w) => PrecisionReq::for_weight_encoding(w.encoding),
            None => PrecisionReq::exact_dense(),
        });
        let mut inputs = vec![x.id];
        if let Some(sh) = shift {
            inputs.push(sh.id);
        }
        inputs.push(scale.id);
        let outs = self.sink.push_op(
            op_name.clone(),
            OpKind::Modulate {
                eps: CanonicalF32::new(eps),
                norm_kind,
                zero_centered,
                weight,
                bias,
            },
            inputs,
            vec![(format!("{op_name}.out"), x_desc)],
            prec,
            &[],
            &[],
        );
        Ok(self.wrap_val(outs[0]))
    }

    /// Explicit D17 composite: AdaLN LayerNorm modulation + Linear projection:
    /// `Linear(LayerNorm(x, eps) * (1 + scale) + shift, "{prefix}.{name}.weight", optional bias)`.
    pub fn modulate_linear(
        &self,
        x: Value<'p>,
        shift: Value<'p>,
        scale: Value<'p>,
        name: &str,
        out_features: usize,
        eps: f32,
    ) -> AuthorResult<Value<'p>> {
        self.modulate_linear_with_norm(
            x,
            shift,
            scale,
            name,
            out_features,
            eps,
            NormKind::LayerNorm,
        )
    }

    /// Explicit `cr-428` composite: AdaLN modulation (`LayerNorm` or `RmsNorm`) + Linear projection
    /// dispatching strictly by projection weight encoding (`BF16`/`FP16` -> fused AdaLN + cuBLASLt;
    /// `Int8` with `NormKind::RmsNorm` -> `#5260` `rms_norm_adaln_quantize_int8` + INT8 MMA GEMM).
    #[allow(clippy::too_many_arguments)]
    pub fn modulate_linear_with_norm(
        &self,
        x: Value<'p>,
        shift: Value<'p>,
        scale: Value<'p>,
        name: &str,
        out_features: usize,
        eps: f32,
        norm_kind: NormKind,
    ) -> AuthorResult<Value<'p>> {
        self.modulate_linear_ext(
            x,
            Some(shift),
            scale,
            name,
            out_features,
            eps,
            norm_kind,
            None,
            false,
            BiasMode::Optional,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn modulate_linear_ext(
        &self,
        x: Value<'p>,
        shift: Option<Value<'p>>,
        scale: Value<'p>,
        name: &str,
        out_features: usize,
        eps: f32,
        norm_kind: NormKind,
        norm_weight_key: Option<&str>,
        zero_centered: bool,
        bias_mode: BiasMode,
    ) -> AuthorResult<Value<'p>> {
        let x_desc = self.desc(x)?;
        let scale_desc = self.desc(scale)?;
        let shift_desc = shift.map(|s| self.desc(s)).transpose()?;
        let op_name = self.scoped_op_name(name);
        validate_mod_shape_and_dtype(&op_name, &x_desc, shift_desc.as_ref(), &scale_desc)?;
        let in_features = *x_desc.shape.last().expect("validated non-empty");
        let norm_weight = match norm_weight_key {
            Some(k) => {
                let wk = if k.ends_with(".weight") {
                    k.to_owned()
                } else {
                    format!("{k}.weight")
                };
                Some(self.resolve_weight_checked(&wk, Some(&[in_features]))?)
            }
            None => None,
        };
        let weight = self.resolve_weight_checked(
            &format!("{name}.weight"),
            Some(&[out_features, in_features]),
        )?;
        let bias = self.resolve_bias(name, out_features, bias_mode)?;
        let mut out_shape = x_desc.shape.clone();
        if let Some(last) = out_shape.last_mut() {
            *last = out_features;
        }
        let out_desc = TensorDesc::new(out_shape, x_desc.dtype, x_desc.layout);
        let prec = self
            .precision
            .unwrap_or_else(|| PrecisionReq::for_weight_encoding(weight.encoding));
        let mut inputs = vec![x.id];
        if let Some(sh) = shift {
            inputs.push(sh.id);
        }
        inputs.push(scale.id);
        let outs = self.sink.push_op(
            op_name.clone(),
            OpKind::ModulateLinear {
                in_features,
                out_features,
                eps: CanonicalF32::new(eps),
                norm_kind,
                zero_centered,
                norm_weight,
                weight,
                bias,
            },
            inputs,
            vec![(format!("{op_name}.out"), out_desc)],
            prec,
            &[],
            &[],
        );
        Ok(self.wrap_val(outs[0]))
    }

    /// Explicit F32-safe gated residual (`cr-428`): `x + mode(gate) * y` computed with F32 gate
    /// activation (`Linear` / `tanhf` / `sigmoid`) before output cast. Accepts F32 `gate` alongside
    /// BF16/FP16 activations and `[1]` scalar gates, and refuses cyclic broadcast (`A16`).
    pub fn gate_residual(
        &self,
        x: Value<'p>,
        y: Value<'p>,
        gate: Value<'p>,
        mode: GateMode,
    ) -> AuthorResult<Value<'p>> {
        let x_desc = self.desc(x)?;
        let y_desc = self.desc(y)?;
        let gate_desc = self.desc(gate)?;
        let op_name = self.anon_op_name("gate_residual");
        if x_desc.shape != y_desc.shape || x_desc.dtype != y_desc.dtype {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!(
                    "gate_residual x={:?} ({}) != y={:?} ({})",
                    x_desc.shape, x_desc.dtype, y_desc.shape, y_desc.dtype
                ),
            });
        }
        validate_gate_shape_and_dtype(&op_name, &x_desc, &gate_desc)?;
        let prec = self.precision.unwrap_or_else(PrecisionReq::exact_dense);
        let outs = self.sink.push_op(
            op_name.clone(),
            OpKind::GateResidual { mode },
            vec![x.id, y.id, gate.id],
            vec![(format!("{op_name}.out"), x_desc)],
            prec,
            &[],
            &[],
        );
        Ok(self.wrap_val(outs[0]))
    }

    /// Explicit D17 composite: gated SiLU activation `silu(gate) * up` (SwiGLU).
    pub fn silu_mul(&self, gate: Value<'p>, up: Value<'p>) -> AuthorResult<Value<'p>> {
        let gate_desc = self.desc(gate)?;
        let up_desc = self.desc(up)?;
        let op_name = self.anon_op_name("silu_mul");
        if gate_desc.shape != up_desc.shape {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!(
                    "silu_mul shape mismatch: gate={:?}, up={:?}",
                    gate_desc.shape, up_desc.shape
                ),
            });
        }
        let prec = self.precision.unwrap_or_else(PrecisionReq::exact_dense);
        let outs = self.sink.push_op(
            op_name.clone(),
            OpKind::SiluMul,
            vec![gate.id, up.id],
            vec![(format!("{op_name}.out"), gate_desc)],
            prec,
            &[],
            &[],
        );
        Ok(self.wrap_val(outs[0]))
    }

    /// Packed fused SwiGLU on `[..., 2 * D] -> [..., D]` without materializing split copies.
    /// `gate_first = true` computes `silu(x[..D]) * x[D..]`; `false` computes `silu(x[D..]) * x[..D]`.
    pub fn swiglu_packed(&self, proj: Value<'p>, gate_first: bool) -> AuthorResult<Value<'p>> {
        self.packed_glu(proj, gate_first, false)
    }

    /// As [`Self::swiglu_packed`] with [`crate::exec::graph::FfnAct::SwiGlu7`].
    pub fn clamped_swiglu_packed(&self, proj: Value<'p>, gate_first: bool) -> AuthorResult<Value<'p>> {
        self.packed_glu(proj, gate_first, true)
    }

    fn packed_glu(&self, proj: Value<'p>, gate_first: bool, clamped: bool) -> AuthorResult<Value<'p>> {
        let in_desc = self.desc(proj)?;
        let op_name = self.anon_op_name("swiglu_packed");
        let last = *in_desc.shape.last().ok_or_else(|| AuthorError::InvalidShape {
            op: op_name.clone(),
            detail: "swiglu_packed requires rank >= 1".to_owned(),
        })?;
        if last == 0 || !last.is_multiple_of(2) {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!("swiglu_packed last dim must be positive even, got {last}"),
            });
        }
        let mut out_shape = in_desc.shape.clone();
        *out_shape.last_mut().expect("rank >= 1") = last / 2;
        let out_desc = TensorDesc::contiguous(out_shape, in_desc.dtype);
        let prec = self.precision.unwrap_or_else(PrecisionReq::exact_dense);
        let outs = self.sink.push_op(
            op_name.clone(),
            OpKind::SwiGluPacked { gate_first, clamped },
            vec![proj.id],
            vec![(format!("{op_name}.out"), out_desc)],
            prec,
            &[],
            &[],
        );
        Ok(self.wrap_val(outs[0]))
    }

    /// Fused packed SwiGLU + Linear (`[..., 2 * K] -> [..., out_features]`): fuses SwiGLU directly
    /// into `CozyInt8Prologue::ACT_SWIGLU` -> `rotate_quantize_prologue` + `gemm_int8_mma` /
    /// `gemm_fp8_tma` on quantized lanes with zero materialized `[..., K]` BF16 buffer!
    pub fn swiglu_linear(
        &self,
        name: &str,
        proj: Value<'p>,
        gate_first: bool,
        out_features: usize,
        bias_mode: BiasMode,
    ) -> AuthorResult<Value<'p>> {
        let in_desc = self.desc(proj)?;
        let op_name = self.scoped_op_name(name);
        let last = *in_desc.shape.last().ok_or_else(|| AuthorError::InvalidShape {
            op: op_name.clone(),
            detail: "swiglu_linear requires rank >= 1".to_owned(),
        })?;
        if last == 0 || !last.is_multiple_of(2) {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!("swiglu_linear last dim must be positive even, got {last}"),
            });
        }
        let in_features = last / 2;
        let weight = self.resolve_weight_checked(
            &format!("{name}.weight"),
            Some(&[out_features, in_features]),
        )?;
        let bias = self.resolve_bias(name, out_features, bias_mode)?;
        let mut out_shape = in_desc.shape.clone();
        *out_shape.last_mut().expect("rank >= 1") = out_features;
        let out_desc = TensorDesc::new(out_shape, in_desc.dtype, in_desc.layout);
        let prec = self
            .precision
            .unwrap_or_else(|| PrecisionReq::for_weight_encoding(weight.encoding));
        let outs = self.sink.push_op(
            op_name.clone(),
            OpKind::SwiGluLinear {
                in_features,
                out_features,
                gate_first,
                weight,
                bias,
            },
            vec![proj.id],
            vec![(format!("{op_name}.out"), out_desc)],
            prec,
            &[],
            &[],
        );
        Ok(self.wrap_val(outs[0]))
    }

    // ------------------------------------------------------------------------
    // Positional, elementwise, cast, layout, and collective ops
    // ------------------------------------------------------------------------

    /// Apply Rotary Positional Embeddings (`cos`, `sin` tables of shape `[S, head_dim / 2]`).
    pub fn rope(
        &self,
        x: Value<'p>,
        cos: Value<'p>,
        sin: Value<'p>,
        interleaved: bool,
        theta: f32,
    ) -> AuthorResult<Value<'p>> {
        let x_desc = self.desc(x)?;
        let op_name = self.anon_op_name("rope");
        if x_desc.shape.len() != 4 {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!(
                    "rope requires 4D [B, S, H, D] input, got {:?}",
                    x_desc.shape
                ),
            });
        }
        let head_dim = x_desc.shape[3];
        let prec = self.precision.unwrap_or_else(PrecisionReq::exact_dense);
        let outs = self.sink.push_op(
            op_name.clone(),
            OpKind::RoPE {
                head_dim,
                interleaved,
                theta: CanonicalF32::new(theta),
            },
            vec![x.id, cos.id, sin.id],
            vec![(format!("{op_name}.out"), x_desc)],
            prec,
            &[],
            &[],
        );
        Ok(self.wrap_val(outs[0]))
    }

    /// Elementwise addition `a + b` requires matching shapes and dtypes.
    /// There is no implicit broadcasting. Expand operands explicitly with [`Self::expand`]
    /// or [`Self::concat`] so the planner sees the expansion.
    pub fn add(&self, a: Value<'p>, b: Value<'p>) -> AuthorResult<Value<'p>> {
        self.binary_ew("add", ElementwiseOp::Add, a, b)
    }

    /// Elementwise subtraction `a - b` requires matching shapes and dtypes.
    /// Expand rows explicitly as in [`Self::add`].
    pub fn subtract(&self, a: Value<'p>, b: Value<'p>) -> AuthorResult<Value<'p>> {
        self.binary_ew("sub", ElementwiseOp::Sub, a, b)
    }

    /// Elementwise multiplication `a * b` requires matching shapes and dtypes.
    /// Expand rows explicitly as in [`Self::add`]. For a constant use [`Self::scale`].
    pub fn mul(&self, a: Value<'p>, b: Value<'p>) -> AuthorResult<Value<'p>> {
        self.binary_ew("mul", ElementwiseOp::Mul, a, b)
    }

    /// Elementwise SiLU activation `x * sigmoid(x)`.
    pub fn silu(&self, x: Value<'p>) -> AuthorResult<Value<'p>> {
        self.unary_ew("silu", ElementwiseOp::Silu, x)
    }

    /// Elementwise approximate GeLU (tanh).
    pub fn gelu(&self, x: Value<'p>) -> AuthorResult<Value<'p>> {
        self.unary_ew("gelu", ElementwiseOp::Gelu, x)
    }

    /// Multiply each element by a structural constant literal without materializing a second tensor.
    pub fn scale(&self, x: Value<'p>, factor: f32) -> AuthorResult<Value<'p>> {
        self.unary_ew("scale", ElementwiseOp::Scale(CanonicalF32::new(factor)), x)
    }

    /// Multiply `x` by a runtime-bound 1-element scalar value `s` without baking a constant into
    /// the recorded graph fingerprint (`API-REVISION` A1).
    ///
    /// When `s` is `F32` and `x` is `Bf16`/`Fp16`, computes the multiply in `F32` and casts back
    /// to preserve reference scalar precision.
    pub fn scale_by(&self, x: Value<'p>, s: Value<'p>) -> AuthorResult<Value<'p>> {
        let x_desc = self.desc(x)?;
        let s_desc = self.desc(s)?;
        let op_name = self.anon_op_name("scale_by");
        if s_desc.numel()? != 1 {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!(
                    "scale_by scalar must have 1 element, got shape {:?}",
                    s_desc.shape
                ),
            });
        }
        if x_desc.numel()? == 0 {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!("scale_by input must be non-empty, got {:?}", x_desc.shape),
            });
        }
        if x_desc.dtype == s_desc.dtype {
            if !matches!(x_desc.dtype, DType::F32 | DType::Bf16 | DType::Fp16) {
                return Err(AuthorError::InvalidShape {
                    op: op_name,
                    detail: format!("scale_by requires float dtype, got {}", x_desc.dtype),
                });
            }
            let prec = self.precision.unwrap_or_else(PrecisionReq::exact_dense);
            let outs = self.sink.push_op(
                op_name.clone(),
                OpKind::Elementwise(ElementwiseOp::ScaleBy),
                vec![x.id, s.id],
                vec![(format!("{op_name}.out"), x_desc)],
                prec,
                &[],
                &[],
            );
            return Ok(self.wrap_val(outs[0]));
        }
        if s_desc.dtype == DType::F32 && matches!(x_desc.dtype, DType::Bf16 | DType::Fp16) {
            let x_f32 = self.cast(x, DType::F32)?;
            let scaled = self.scale_by(x_f32, s)?;
            return self.cast(scaled, x_desc.dtype);
        }
        Err(AuthorError::InvalidShape {
            op: op_name,
            detail: format!(
                "scale_by incompatible dtypes: x={} vs s={}",
                x_desc.dtype, s_desc.dtype
            ),
        })
    }

    /// Elementwise ReLU activation `max(x, 0)`.
    pub fn relu(&self, x: Value<'p>) -> AuthorResult<Value<'p>> {
        self.unary_ew("relu", ElementwiseOp::Relu, x)
    }

    /// Elementwise LeakyReLU activation `x >= 0 ? x : x * negative_slope`.
    pub fn leaky_relu(&self, x: Value<'p>, negative_slope: f32) -> AuthorResult<Value<'p>> {
        self.unary_ew(
            "leaky_relu",
            ElementwiseOp::LeakyRelu(CanonicalF32::new(negative_slope)),
            x,
        )
    }

    /// Elementwise Sigmoid activation `1 / (1 + exp(-x))`.
    pub fn sigmoid(&self, x: Value<'p>) -> AuthorResult<Value<'p>> {
        self.unary_ew("sigmoid", ElementwiseOp::Sigmoid, x)
    }

    /// Numerically stable Softplus activation `ln(1 + exp(x))` (`cr-445` M3 Qwen3.5 GDN).
    pub fn softplus(&self, x: Value<'p>) -> AuthorResult<Value<'p>> {
        self.unary_ew("softplus", ElementwiseOp::Softplus, x)
    }

    /// Fused HF Qwen3.5 GDN log-decay gate `g = -exp(clamp(a_log, -20, 20)) * softplus(alpha + dt_bias)`.
    pub fn gdn_decay_gate(
        &self,
        alpha: Value<'p>,
        a_log_key: &str,
        dt_bias_key: &str,
    ) -> AuthorResult<Value<'p>> {
        let a_desc = self.desc(alpha)?;
        let op_name = self.anon_op_name("gdn_decay_gate");
        let num_v_heads = *a_desc.shape.last().ok_or_else(|| AuthorError::InvalidShape {
            op: op_name.clone(),
            detail: "gdn_decay_gate input must have rank >= 1".into(),
        })?;
        let resolve_1d = |key: &str| -> AuthorResult<WeightRef> {
            let full = self.full_key(key);
            if self.sink.contains_weight(&self.slot, &full) {
                self.resolve_weight_checked(key, Some(&[num_v_heads]))
            } else {
                self.resolve_weight_checked(&format!("{key}.weight"), Some(&[num_v_heads]))
            }
        };
        let a_log = resolve_1d(a_log_key)?;
        let dt_bias = resolve_1d(dt_bias_key)?;
        let prec = self.precision.unwrap_or_else(PrecisionReq::exact_dense);
        let outs = self.sink.push_op(
            op_name.clone(),
            OpKind::GdnDecayGate {
                num_v_heads,
                a_log,
                dt_bias,
            },
            vec![alpha.id],
            vec![(format!("{op_name}.out"), a_desc)],
            prec,
            &[],
            &[],
        );
        Ok(self.wrap_val(outs[0]))
    }

    /// Elementwise `2 * sigmoid(x)` activation (DCNv2 modulation gate).
    pub fn two_sigmoid(&self, x: Value<'p>) -> AuthorResult<Value<'p>> {
        self.unary_ew("two_sigmoid", ElementwiseOp::TwoSigmoid, x)
    }

    /// Elementwise exact `GELU(approximate="none")` (`0.5 * x * (1 + erf(x / sqrt(2)))`).
    pub fn gelu_erf(&self, x: Value<'p>) -> AuthorResult<Value<'p>> {
        self.unary_ew("gelu_erf", ElementwiseOp::GeluErf, x)
    }

    /// Fused CLIP QuickGELU (`x * sigmoid(1.702 * x)`) avoiding intermediate BF16 sigmoid rounding.
    pub fn quick_gelu(&self, x: Value<'p>) -> AuthorResult<Value<'p>> {
        let x_desc = self.desc(x)?;
        let op_name = self.anon_op_name("quick_gelu");
        let prec = self.precision.unwrap_or_else(PrecisionReq::exact_dense);
        let outs = self.sink.push_op(
            op_name.clone(),
            OpKind::QuickGelu,
            vec![x.id],
            vec![(format!("{op_name}.out"), x_desc)],
            prec,
            &[],
            &[],
        );
        Ok(self.wrap_val(outs[0]))
    }

    /// Exact elementwise clamp `min(max(x, min), max)` preserving BF16/FP16/F32 precision bit-exact.
    pub fn clamp(&self, x: Value<'p>, min: f32, max: f32) -> AuthorResult<Value<'p>> {
        if !min.is_finite() || !max.is_finite() || min > max {
            return Err(AuthorError::InvalidOp {
                op: self.anon_op_name("clamp"),
                detail: format!("clamp requires finite min ({min}) <= max ({max})"),
            });
        }
        self.unary_ew(
            "clamp",
            ElementwiseOp::Clamp {
                min: CanonicalF32::new(min),
                max: CanonicalF32::new(max),
            },
            x,
        )
    }

    /// Explicit singleton-axis broadcast expansion (`A16`), replacing implicit cyclic broadcast.
    pub fn expand(&self, x: Value<'p>, target_shape: &[usize]) -> AuthorResult<Value<'p>> {
        let x_desc = self.desc(x)?;
        let op_name = self.anon_op_name("expand");
        if target_shape.is_empty() || target_shape.len() < x_desc.shape.len() {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!(
                    "expand target {target_shape:?} must have rank >= input {:?}",
                    x_desc.shape
                ),
            });
        }
        let pad = target_shape.len() - x_desc.shape.len();
        for (i, &in_dim) in x_desc.shape.iter().enumerate() {
            let out_dim = target_shape[pad + i];
            if in_dim != out_dim && in_dim != 1 {
                return Err(AuthorError::InvalidShape {
                    op: op_name,
                    detail: format!(
                        "expand axis {i}: input dim {in_dim} cannot expand to {out_dim} (must match or be 1)"
                    ),
                });
            }
        }
        let out_layout = if target_shape.len() == x_desc.shape.len() {
            x_desc.layout
        } else {
            Layout::Contiguous
        };
        let out_desc = TensorDesc::new(target_shape.to_vec(), x_desc.dtype, out_layout);
        let prec = self.precision.unwrap_or_else(PrecisionReq::exact_dense);
        let outs = self.sink.push_op(
            op_name.clone(),
            OpKind::Expand {
                target_shape: target_shape.to_vec(),
            },
            vec![x.id],
            vec![(format!("{op_name}.out"), out_desc)],
            prec,
            &[],
            &[],
        );
        Ok(self.wrap_val(outs[0]))
    }

    /// Materialize a named checkpoint weight tensor into a scoped [`Value`] (e.g. `rpe_biases`,
    /// `relative_position_bias_table`) while tracking residency through `OpGraph`.
    pub fn weight_tensor(
        &self,
        local_key: &str,
        shape: &[usize],
        dtype: DType,
    ) -> AuthorResult<Value<'p>> {
        let weight = self.resolve_weight_checked(local_key, Some(shape))?;
        let out_desc = TensorDesc::contiguous(shape.to_vec(), dtype);
        let prec = self
            .precision
            .unwrap_or_else(|| PrecisionReq::for_weight_encoding(weight.encoding));
        let op_name = self.scoped_op_name(local_key);
        let outs = self.sink.push_op(
            op_name.clone(),
            OpKind::WeightConst { weight },
            vec![],
            vec![(format!("{op_name}.out"), out_desc)],
            prec,
            &[],
            &[],
        );
        Ok(self.wrap_val(outs[0]))
    }

    /// General N-dimensional axis permutation (`dims` is a permutation of `0..rank`).
    pub fn permute(&self, x: Value<'p>, dims: &[usize]) -> AuthorResult<Value<'p>> {
        let x_desc = self.desc(x)?;
        let op_name = self.anon_op_name("permute");
        let rank = x_desc.shape.len();
        if dims.len() != rank {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!("permute dims {dims:?} length != rank {rank}"),
            });
        }
        let mut seen = vec![false; rank];
        let mut out_shape = Vec::with_capacity(rank);
        for &ax in dims {
            if ax >= rank || seen[ax] {
                return Err(AuthorError::InvalidShape {
                    op: op_name,
                    detail: format!(
                        "permute dims {dims:?} is not a valid permutation of 0..{rank}"
                    ),
                });
            }
            seen[ax] = true;
            out_shape.push(x_desc.shape[ax]);
        }
        let out_desc = TensorDesc::contiguous(out_shape, x_desc.dtype);
        let prec = self.precision.unwrap_or_else(PrecisionReq::exact_dense);
        let outs = self.sink.push_op(
            op_name.clone(),
            OpKind::Permute {
                dims: dims.to_vec(),
            },
            vec![x.id],
            vec![(format!("{op_name}.out"), out_desc)],
            prec,
            &[],
            &[],
        );
        Ok(self.wrap_val(outs[0]))
    }

    /// 2D PixelShuffle (`[B, C * r * r, H, W] -> [B, C, H * r, W * r]`).
    pub fn pixel_shuffle_2d(&self, x: Value<'p>, factor: usize) -> AuthorResult<Value<'p>> {
        let x_desc = self.desc(x)?;
        let op_name = self.anon_op_name("pixel_shuffle");
        if x_desc.shape.len() != 4 || factor == 0 {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!(
                    "pixel_shuffle_2d requires 4D NCHW input and factor >= 1, got {:?}, factor={factor}",
                    x_desc.shape
                ),
            });
        }
        let r2 = factor
            .checked_mul(factor)
            .ok_or_else(|| AuthorError::InvalidShape {
                op: op_name.clone(),
                detail: "pixel_shuffle factor^2 overflow".to_owned(),
            })?;
        let [b, c_in, h, w] = [
            x_desc.shape[0],
            x_desc.shape[1],
            x_desc.shape[2],
            x_desc.shape[3],
        ];
        if !c_in.is_multiple_of(r2) {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!("pixel_shuffle channels {c_in} not divisible by factor^2 ({r2})"),
            });
        }
        let out_desc = TensorDesc::new(
            vec![b, c_in / r2, h * factor, w * factor],
            x_desc.dtype,
            Layout::Nchw,
        );
        let prec = self.precision.unwrap_or_else(PrecisionReq::exact_dense);
        let outs = self.sink.push_op(
            op_name.clone(),
            OpKind::PixelShuffle { factor },
            vec![x.id],
            vec![(format!("{op_name}.out"), out_desc)],
            prec,
            &[],
            &[],
        );
        Ok(self.wrap_val(outs[0]))
    }

    /// General N-dimensional zero-padding (`pads` specifies `(before, after)` per axis).
    pub fn pad(&self, x: Value<'p>, pads: &[(usize, usize)]) -> AuthorResult<Value<'p>> {
        let x_desc = self.desc(x)?;
        let op_name = self.anon_op_name("pad");
        if pads.len() != x_desc.shape.len() || pads.is_empty() {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!(
                    "pad expects {} (before, after) pairs matching {:?}, got {}",
                    x_desc.shape.len(),
                    x_desc.shape,
                    pads.len()
                ),
            });
        }
        if pads.iter().all(|&(b, a)| b == 0 && a == 0) {
            return Ok(x);
        }
        let mut out_shape = Vec::with_capacity(x_desc.shape.len());
        for (&d, &(before, after)) in x_desc.shape.iter().zip(pads.iter()) {
            let grown = d
                .checked_add(before)
                .and_then(|v| v.checked_add(after))
                .ok_or_else(|| AuthorError::InvalidShape {
                    op: op_name.clone(),
                    detail: format!(
                        "pad dimension overflow on axis size {d} + ({before}, {after})"
                    ),
                })?;
            out_shape.push(grown);
        }
        let out_desc = TensorDesc::new(out_shape, x_desc.dtype, x_desc.layout);
        let prec = self.precision.unwrap_or_else(PrecisionReq::exact_dense);
        let outs = self.sink.push_op(
            op_name.clone(),
            OpKind::Pad {
                pads: pads.to_vec(),
            },
            vec![x.id],
            vec![(format!("{op_name}.out"), out_desc)],
            prec,
            &[],
            &[],
        );
        Ok(self.wrap_val(outs[0]))
    }

    /// 2x nearest-neighbor spatial upsampling on NCHW `[B, C, H, W] -> [B, C, 2*H, 2*W]`.
    pub fn upsample_nearest_2x(&self, x: Value<'p>) -> AuthorResult<Value<'p>> {
        let x_desc = self.desc(x)?;
        let op_name = self.anon_op_name("upsample_nearest_2x");
        if x_desc.shape.len() != 4 || x_desc.shape.contains(&0) {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!(
                    "upsample_nearest_2x requires nonempty 4D NCHW input, got {:?}",
                    x_desc.shape
                ),
            });
        }
        let h2 = x_desc.shape[2]
            .checked_mul(2)
            .ok_or_else(|| AuthorError::InvalidShape {
                op: op_name.clone(),
                detail: "upsample_nearest_2x height overflow".to_owned(),
            })?;
        let w2 = x_desc.shape[3]
            .checked_mul(2)
            .ok_or_else(|| AuthorError::InvalidShape {
                op: op_name.clone(),
                detail: "upsample_nearest_2x width overflow".to_owned(),
            })?;
        let out_desc = TensorDesc::new(
            vec![x_desc.shape[0], x_desc.shape[1], h2, w2],
            x_desc.dtype,
            Layout::Nchw,
        );
        let prec = self.precision.unwrap_or_else(PrecisionReq::exact_dense);
        let outs = self.sink.push_op(
            op_name.clone(),
            OpKind::UpsampleNearest2x,
            vec![x.id],
            vec![(format!("{op_name}.out"), out_desc)],
            prec,
            &[],
            &[],
        );
        Ok(self.wrap_val(outs[0]))
    }

    /// Zero-pad NCHW `[B, C, H, W]` on bottom and right.
    pub fn pad_2d(
        &self,
        x: Value<'p>,
        pad_bottom: usize,
        pad_right: usize,
    ) -> AuthorResult<Value<'p>> {
        let x_desc = self.desc(x)?;
        let op_name = self.anon_op_name("pad_2d");
        if x_desc.shape.len() != 4 {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!("pad_2d requires 4D NCHW input, got {:?}", x_desc.shape),
            });
        }
        if pad_bottom == 0 && pad_right == 0 {
            return Ok(x);
        }
        let out_desc = TensorDesc::new(
            vec![
                x_desc.shape[0],
                x_desc.shape[1],
                x_desc.shape[2] + pad_bottom,
                x_desc.shape[3] + pad_right,
            ],
            x_desc.dtype,
            Layout::Nchw,
        );
        let prec = self.precision.unwrap_or_else(PrecisionReq::exact_dense);
        let outs = self.sink.push_op(
            op_name.clone(),
            OpKind::Pad2d {
                pad_bottom,
                pad_right,
            },
            vec![x.id],
            vec![(format!("{op_name}.out"), out_desc)],
            prec,
            &[],
            &[],
        );
        Ok(self.wrap_val(outs[0]))
    }

    /// Eval-mode 2D BatchNorm on NCHW `[B, C, H, W]` resolving `weight`, `bias`, `running_mean`,
    /// `running_var` under `"{prefix}.{name}.*"` (or `"{prefix}.*"` when `name` is empty).
    pub fn batch_norm_2d(
        &self,
        name: &str,
        x: Value<'p>,
        eps: f32,
        abs_var: bool,
    ) -> AuthorResult<Value<'p>> {
        let x_desc = self.desc(x)?;
        let op_name = self.scoped_op_name(if name.is_empty() { "bn" } else { name });
        if x_desc.shape.len() != 4 {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!(
                    "batch_norm_2d requires 4D NCHW input, got {:?}",
                    x_desc.shape
                ),
            });
        }
        let channels = x_desc.shape[1];
        let key_of = |leaf: &str| {
            if name.is_empty() {
                leaf.to_owned()
            } else {
                format!("{name}.{leaf}")
            }
        };
        let weight = self.resolve_weight_checked(&key_of("weight"), Some(&[channels]))?;
        let bias = self.resolve_weight_checked(&key_of("bias"), Some(&[channels]))?;
        let running_mean =
            self.resolve_weight_checked(&key_of("running_mean"), Some(&[channels]))?;
        let running_var = self.resolve_weight_checked(&key_of("running_var"), Some(&[channels]))?;
        let prec = self
            .precision
            .unwrap_or_else(|| PrecisionReq::for_weight_encoding(weight.encoding));
        let outs = self.sink.push_op(
            op_name.clone(),
            OpKind::BatchNorm2d {
                eps: CanonicalF32::new(eps),
                abs_var,
                weight,
                bias,
                running_mean,
                running_var,
            },
            vec![x.id],
            vec![(format!("{op_name}.out"), x_desc)],
            prec,
            &[],
            &[],
        );
        Ok(self.wrap_val(outs[0]))
    }

    /// Global average pooling `AdaptiveAvgPool2d((1, 1))` on NCHW `[B, C, H, W] -> [B, C, 1, 1]`.
    pub fn adaptive_avg_pool2d_1x1(&self, x: Value<'p>) -> AuthorResult<Value<'p>> {
        let x_desc = self.desc(x)?;
        let op_name = self.anon_op_name("adaptive_avg_pool2d");
        if x_desc.shape.len() != 4 {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!(
                    "adaptive_avg_pool2d_1x1 requires 4D NCHW input, got {:?}",
                    x_desc.shape
                ),
            });
        }
        let out_desc = TensorDesc::new(
            vec![x_desc.shape[0], x_desc.shape[1], 1, 1],
            x_desc.dtype,
            Layout::Nchw,
        );
        let prec = self.precision.unwrap_or_else(PrecisionReq::exact_dense);
        let outs = self.sink.push_op(
            op_name.clone(),
            OpKind::AdaptiveAvgPool2d,
            vec![x.id],
            vec![(format!("{op_name}.out"), out_desc)],
            prec,
            &[],
            &[],
        );
        Ok(self.wrap_val(outs[0]))
    }

    /// PyTorch-exact 2D bilinear spatial interpolation on NCHW `[B, C, H, W] -> [B, C, out_h, out_w]`.
    pub fn interpolate_2d_bilinear(
        &self,
        x: Value<'p>,
        out_h: usize,
        out_w: usize,
        align_corners: bool,
    ) -> AuthorResult<Value<'p>> {
        let x_desc = self.desc(x)?;
        let op_name = self.anon_op_name("interpolate_bilinear");
        if x_desc.shape.len() != 4 || out_h == 0 || out_w == 0 {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!(
                    "interpolate_2d_bilinear requires 4D NCHW input and positive target ({out_h},{out_w}), got {:?}",
                    x_desc.shape
                ),
            });
        }
        if x_desc.shape[2] == out_h && x_desc.shape[3] == out_w {
            return Ok(x);
        }
        let out_desc = TensorDesc::new(
            vec![x_desc.shape[0], x_desc.shape[1], out_h, out_w],
            x_desc.dtype,
            Layout::Nchw,
        );
        let prec = self.precision.unwrap_or_else(PrecisionReq::exact_dense);
        let outs = self.sink.push_op(
            op_name.clone(),
            OpKind::Interpolate2dBilinear {
                out_h,
                out_w,
                align_corners,
            },
            vec![x.id],
            vec![(format!("{op_name}.out"), out_desc)],
            prec,
            &[],
            &[],
        );
        Ok(self.wrap_val(outs[0]))
    }

    /// PyTorch-exact Keys (`a = -0.75`) 2D bicubic spatial interpolation on NCHW
    /// `[B, C, H, W] -> [B, C, out_h, out_w]`.
    pub fn interpolate_2d_bicubic(
        &self,
        x: Value<'p>,
        out_h: usize,
        out_w: usize,
        align_corners: bool,
    ) -> AuthorResult<Value<'p>> {
        let x_desc = self.desc(x)?;
        let op_name = self.anon_op_name("interpolate_bicubic");
        if x_desc.shape.len() != 4
            || x_desc.shape[2] == 0
            || x_desc.shape[3] == 0
            || out_h == 0
            || out_w == 0
        {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!(
                    "interpolate_2d_bicubic requires non-empty 4D NCHW input and positive target ({out_h},{out_w}), got {:?}",
                    x_desc.shape
                ),
            });
        }
        if x_desc.shape[2] == out_h && x_desc.shape[3] == out_w {
            return Ok(x);
        }
        let out_desc = TensorDesc::new(
            vec![x_desc.shape[0], x_desc.shape[1], out_h, out_w],
            x_desc.dtype,
            Layout::Nchw,
        );
        let prec = self.precision.unwrap_or_else(PrecisionReq::exact_dense);
        let outs = self.sink.push_op(
            op_name.clone(),
            OpKind::Interpolate2dBicubic {
                out_h,
                out_w,
                align_corners,
            },
            vec![x.id],
            vec![(format!("{op_name}.out"), out_desc)],
            prec,
            &[],
            &[],
        );
        Ok(self.wrap_val(outs[0]))
    }

    /// Fused zero-pad, cyclic shift, and 2D window partition `[B, H*W, C] -> [B*nW, h_sp*w_sp, C]`.
    #[allow(clippy::too_many_arguments)]
    pub fn window_partition_shift(
        &self,
        x: Value<'p>,
        h: usize,
        w: usize,
        hp: usize,
        wp: usize,
        h_sp: usize,
        w_sp: usize,
        shift_h: usize,
        shift_w: usize,
    ) -> AuthorResult<Value<'p>> {
        let x_desc = self.desc(x)?;
        let op_name = self.anon_op_name("window_partition");
        if x_desc.shape.len() != 3
            || x_desc.shape[1] != h * w
            || h_sp == 0
            || w_sp == 0
            || !hp.is_multiple_of(h_sp)
            || !wp.is_multiple_of(w_sp)
        {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!(
                    "window_partition_shift invalid geometry: x={:?}, hw=({h},{w}), padded=({hp},{wp}), win=({h_sp},{w_sp})",
                    x_desc.shape
                ),
            });
        }
        let n_w = (hp / h_sp) * (wp / w_sp);
        let out_desc = TensorDesc::contiguous(
            vec![x_desc.shape[0] * n_w, h_sp * w_sp, x_desc.shape[2]],
            x_desc.dtype,
        );
        let prec = self.precision.unwrap_or_else(PrecisionReq::exact_dense);
        let outs = self.sink.push_op(
            op_name.clone(),
            OpKind::WindowPartitionShift {
                h,
                w,
                hp,
                wp,
                h_sp,
                w_sp,
                shift_h,
                shift_w,
            },
            vec![x.id],
            vec![(format!("{op_name}.out"), out_desc)],
            prec,
            &[],
            &[],
        );
        Ok(self.wrap_val(outs[0]))
    }

    /// Fused 2D windowed multi-head attention on packed QKV `[B*nW, h_sp*w_sp, 3*C]` with optional
    /// F32 relative position bias table and cyclic shift boundary masking (`-100.0`).
    #[allow(clippy::too_many_arguments)]
    pub fn window_attention(
        &self,
        qkv: Value<'p>,
        rpb: Option<Value<'p>>,
        num_heads: usize,
        h_sp: usize,
        w_sp: usize,
        hp: usize,
        wp: usize,
        shift_h: usize,
        shift_w: usize,
        scale: f32,
    ) -> AuthorResult<Value<'p>> {
        let qkv_desc = self.desc(qkv)?;
        let op_name = self.anon_op_name("window_attn");
        if qkv_desc.shape.len() != 3 || !qkv_desc.shape[2].is_multiple_of(3) {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!(
                    "window_attention expects [B*nW, win_n, 3*C], got {:?}",
                    qkv_desc.shape
                ),
            });
        }
        let c = qkv_desc.shape[2] / 3;
        if num_heads == 0 || !c.is_multiple_of(num_heads) {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!(
                    "window_attention channels {c} not divisible by num_heads {num_heads}"
                ),
            });
        }
        let mut inputs = vec![qkv.id];
        if let Some(r) = rpb {
            inputs.push(r.id);
        }
        let out_desc = TensorDesc::contiguous(
            vec![qkv_desc.shape[0], qkv_desc.shape[1], c],
            qkv_desc.dtype,
        );
        let prec = self.precision.unwrap_or_else(PrecisionReq::exact_dense);
        let outs = self.sink.push_op(
            op_name.clone(),
            OpKind::WindowAttention {
                num_heads,
                h_sp,
                w_sp,
                hp,
                wp,
                shift_h,
                shift_w,
                scale: CanonicalF32::new(scale),
            },
            inputs,
            vec![(format!("{op_name}.out"), out_desc)],
            prec,
            &[],
            &[],
        );
        Ok(self.wrap_val(outs[0]))
    }

    /// Fused 3D windowed / local grouped-query attention over stacked key planes
    /// (`q`: `[B, tq * height * width, num_heads, head_dim]`,
    /// `k`/`v`: `[B, tk * height * width, kv_heads, head_dim]`).
    ///
    /// Supports both shifted-inward windows (`clamp = true`, e.g. `WanVSR`) and half-open
    /// truncated per-plane windows with GQA (`clamp = false`, e.g. `FlashVSR`).
    #[allow(clippy::too_many_arguments)]
    pub fn window_attention_3d(
        &self,
        q: Value<'p>,
        k: Value<'p>,
        v: Value<'p>,
        tq: usize,
        tk: usize,
        height: usize,
        width: usize,
        windows: &[[usize; 2]],
        temporal_window: usize,
        clamp: bool,
        scale: Option<f32>,
    ) -> AuthorResult<Value<'p>> {
        let q_desc = self.desc(q)?;
        let k_desc = self.desc(k)?;
        let v_desc = self.desc(v)?;
        let op_name = self.anon_op_name("window_attention_3d");
        if q_desc.shape.len() != 4 || k_desc.shape.len() != 4 || v_desc.shape.len() != 4 {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!(
                    "window_attention_3d expects 4D [B, S, H, D] tensors, got q={:?}, k={:?}, v={:?}",
                    q_desc.shape, k_desc.shape, v_desc.shape
                ),
            });
        }
        let [b, sq, num_heads, head_dim] = [
            q_desc.shape[0],
            q_desc.shape[1],
            q_desc.shape[2],
            q_desc.shape[3],
        ];
        let [bk, sk, kv_heads, dk] = [
            k_desc.shape[0],
            k_desc.shape[1],
            k_desc.shape[2],
            k_desc.shape[3],
        ];
        let hw = height.checked_mul(width).ok_or_else(|| AuthorError::InvalidShape {
            op: op_name.clone(),
            detail: "window_attention_3d height * width overflow".into(),
        })?;
        if b == 0
            || tq == 0
            || tk < tq
            || height == 0
            || width == 0
            || temporal_window == 0
            || num_heads == 0
            || kv_heads == 0
            || head_dim == 0
            || !num_heads.is_multiple_of(kv_heads)
            || Some(sq) != tq.checked_mul(hw)
            || Some(sk) != tk.checked_mul(hw)
            || bk != b
            || dk != head_dim
            || k_desc.shape != v_desc.shape
            || q_desc.dtype != k_desc.dtype
            || q_desc.dtype != v_desc.dtype
        {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!(
                    "window_attention_3d shape/dtype mismatch: q={:?} ({}), k={:?} ({}), v={:?} ({}), tq={tq}, tk={tk}, grid=({height},{width}), tw={temporal_window}",
                    q_desc.shape, q_desc.dtype, k_desc.shape, k_desc.dtype, v_desc.shape, v_desc.dtype
                ),
            });
        }
        if windows.is_empty()
            || windows.len() > 8
            || (windows.len() != 1 && windows.len() != tk)
            || windows.iter().any(|&[wh, ww]| wh == 0 || ww == 0)
        {
            return Err(AuthorError::InvalidOp {
                op: op_name,
                detail: format!("window_attention_3d invalid windows {windows:?} for tk={tk}"),
            });
        }
        let eff_scale = scale.unwrap_or_else(|| 1.0f32 / (head_dim as f32).sqrt());
        if !eff_scale.is_finite() || eff_scale <= 0.0 {
            return Err(AuthorError::InvalidOp {
                op: op_name,
                detail: format!("window_attention_3d requires positive finite scale, got {eff_scale}"),
            });
        }
        let out_desc = TensorDesc::new(
            vec![b, sq, num_heads, head_dim],
            q_desc.dtype,
            Layout::Bshd,
        );
        let prec = self.precision.unwrap_or_else(PrecisionReq::exact_dense);
        let outs = self.sink.push_op(
            op_name.clone(),
            OpKind::WindowAttention3d {
                tq,
                tk,
                height,
                width,
                windows: windows.to_vec(),
                temporal_window,
                clamp,
                scale: CanonicalF32::new(eff_scale),
            },
            vec![q.id, k.id, v.id],
            vec![(format!("{op_name}.out"), out_desc)],
            prec,
            &[],
            &[],
        );
        Ok(self.wrap_val(outs[0]))
    }

    /// Fused 2D window unpartition, reverse cyclic shift, and crop `[B*nW, h_sp*w_sp, C] -> [B, H*W, C]`.
    #[allow(clippy::too_many_arguments)]
    pub fn window_unpartition_unshift(
        &self,
        x: Value<'p>,
        batch: usize,
        h: usize,
        w: usize,
        hp: usize,
        wp: usize,
        h_sp: usize,
        w_sp: usize,
        shift_h: usize,
        shift_w: usize,
    ) -> AuthorResult<Value<'p>> {
        let x_desc = self.desc(x)?;
        let op_name = self.anon_op_name("window_unpartition");
        if x_desc.shape.len() != 3 {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!(
                    "window_unpartition_unshift expects 3D input, got {:?}",
                    x_desc.shape
                ),
            });
        }
        let out_desc = TensorDesc::contiguous(vec![batch, h * w, x_desc.shape[2]], x_desc.dtype);
        let prec = self.precision.unwrap_or_else(PrecisionReq::exact_dense);
        let outs = self.sink.push_op(
            op_name.clone(),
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
            },
            vec![x.id],
            vec![(format!("{op_name}.out"), out_desc)],
            prec,
            &[],
            &[],
        );
        Ok(self.wrap_val(outs[0]))
    }

    /// Modulated deformable 2D convolution (`DCNv2`) deriving `"{prefix}.{name}.weight"` and
    /// optional `"{prefix}.{name}.bias"`.
    #[allow(clippy::too_many_arguments)]
    pub fn deform_conv2d(
        &self,
        name: &str,
        x: Value<'p>,
        offset: Value<'p>,
        mask: Option<Value<'p>>,
        out_channels: usize,
        kernel: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
        dilation: [usize; 2],
        groups: usize,
        bias_mode: BiasMode,
    ) -> AuthorResult<Value<'p>> {
        let x_desc = self.desc(x)?;
        let op_name = self.scoped_op_name(name);
        if x_desc.shape.len() != 4 {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!(
                    "deform_conv2d requires 4D NCHW input, got {:?}",
                    x_desc.shape
                ),
            });
        }
        let [batch, in_channels, h_in, w_in] = [
            x_desc.shape[0],
            x_desc.shape[1],
            x_desc.shape[2],
            x_desc.shape[3],
        ];
        if groups == 0
            || !in_channels.is_multiple_of(groups)
            || !out_channels.is_multiple_of(groups)
        {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!(
                    "deform_conv2d invalid groups={groups} for {in_channels}->{out_channels}"
                ),
            });
        }
        let eff_kh = dilation[0] * (kernel[0].saturating_sub(1)) + 1;
        let eff_kw = dilation[1] * (kernel[1].saturating_sub(1)) + 1;
        let h_out = conv_out_dim(h_in, eff_kh, stride[0], padding[0], &op_name)?;
        let w_out = conv_out_dim(w_in, eff_kw, stride[1], padding[1], &op_name)?;
        let weight = self.resolve_weight_checked(
            &format!("{name}.weight"),
            Some(&[out_channels, in_channels / groups, kernel[0], kernel[1]]),
        )?;
        let bias = self.resolve_bias(name, out_channels, bias_mode)?;
        let mut inputs = vec![x.id, offset.id];
        let has_mask = if let Some(m) = mask {
            inputs.push(m.id);
            true
        } else {
            false
        };
        let out_desc = TensorDesc::new(
            vec![batch, out_channels, h_out, w_out],
            x_desc.dtype,
            Layout::Nchw,
        );
        let prec = self
            .precision
            .unwrap_or_else(|| PrecisionReq::for_weight_encoding(weight.encoding));
        let outs = self.sink.push_op(
            op_name.clone(),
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
            },
            inputs,
            vec![(format!("{op_name}.out"), out_desc)],
            prec,
            &[],
            &[],
        );
        Ok(self.wrap_val(outs[0]))
    }

    /// Broadcast-multiply NCHW `[B, C, H, W]` feature map by `[B, 1, H, W]` spatial gate.
    pub fn mul_spatial_gate(&self, x: Value<'p>, gate: Value<'p>) -> AuthorResult<Value<'p>> {
        let x_desc = self.desc(x)?;
        let gate_desc = self.desc(gate)?;
        let op_name = self.anon_op_name("mul_spatial_gate");
        if x_desc.shape.len() != 4
            || gate_desc.shape.len() != 4
            || gate_desc.shape[0] != x_desc.shape[0]
            || gate_desc.shape[1] != 1
            || gate_desc.shape[2] != x_desc.shape[2]
            || gate_desc.shape[3] != x_desc.shape[3]
        {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!(
                    "mul_spatial_gate mismatch: x={:?}, gate={:?}",
                    x_desc.shape, gate_desc.shape
                ),
            });
        }
        let prec = self.precision.unwrap_or_else(PrecisionReq::exact_dense);
        let outs = self.sink.push_op(
            op_name.clone(),
            OpKind::MulSpatialGate,
            vec![x.id, gate.id],
            vec![(format!("{op_name}.out"), x_desc)],
            prec,
            &[],
            &[],
        );
        Ok(self.wrap_val(outs[0]))
    }

    fn check_dense_f32(op: &str, operand: &str, desc: &TensorDesc) -> AuthorResult<()> {
        if desc.dtype != DType::F32 || desc.layout == Layout::Strided || desc.shape.contains(&0) {
            return Err(AuthorError::InvalidShape {
                op: op.to_owned(),
                detail: format!(
                    "{operand} requires dense, nonempty F32 data, got {:?} ({} {:?})",
                    desc.shape, desc.dtype, desc.layout
                ),
            });
        }
        Ok(())
    }

    // The row kernels launch one block per row and use signed 32-bit column
    // indices. Scaled softmax also computes B * H * R in a signed int.
    fn check_f32_rows(op: &str, desc: &TensorDesc) -> AuthorResult<()> {
        Self::check_dense_f32(op, "input", desc)?;
        let rows = desc.leading_rows()?;
        if desc
            .shape
            .last()
            .is_none_or(|&cols| i32::try_from(cols).is_err())
            || i32::try_from(rows).is_err()
        {
            return Err(AuthorError::InvalidShape {
                op: op.to_owned(),
                detail: format!(
                    "expected rows and columns in 1..=i32::MAX, got {:?}",
                    desc.shape
                ),
            });
        }
        Ok(())
    }

    /// Normalize dense F32 rows along the last dimension (`x / max(||x||_2, eps)`).
    pub fn l2_normalize_rows(&self, x: Value<'p>, eps: f32) -> AuthorResult<Value<'p>> {
        let x_desc = self.desc(x)?;
        let op_name = self.anon_op_name("l2_norm");
        Self::check_f32_rows(&op_name, &x_desc)?;
        let prec = self.precision.unwrap_or_else(PrecisionReq::exact_dense);
        let outs = self.sink.push_op(
            op_name.clone(),
            OpKind::L2NormalizeRows {
                eps: CanonicalF32::new(eps),
            },
            vec![x.id],
            vec![(format!("{op_name}.out"), x_desc)],
            prec,
            &[],
            &[],
        );
        Ok(self.wrap_val(outs[0]))
    }

    /// Dense F32 matrix multiply `a[..., M, K] @ b[..., N, K]^T -> [..., M, N]`
    /// with matching batch dimensions.
    pub fn bmm_nt(&self, a: Value<'p>, b: Value<'p>) -> AuthorResult<Value<'p>> {
        let a_desc = self.desc(a)?;
        let b_desc = self.desc(b)?;
        let op_name = self.anon_op_name("bmm_nt");
        Self::check_dense_f32(&op_name, "left operand", &a_desc)?;
        Self::check_dense_f32(&op_name, "right operand", &b_desc)?;
        let rank = a_desc.shape.len();
        if rank < 2
            || b_desc.shape.len() != rank
            || a_desc.shape[..rank - 2] != b_desc.shape[..rank - 2]
            || a_desc.shape[rank - 1] != b_desc.shape[rank - 1]
        {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!(
                    "bmm_nt incompatible shapes: a={:?}, b={:?}",
                    a_desc.shape, b_desc.shape
                ),
            });
        }
        let mut out_shape = a_desc.shape.clone();
        out_shape[rank - 1] = b_desc.shape[rank - 2];
        let out_desc = TensorDesc::contiguous(out_shape, a_desc.dtype);
        let prec = self.precision.unwrap_or_else(PrecisionReq::exact_dense);
        let outs = self.sink.push_op(
            op_name.clone(),
            OpKind::BmmNT,
            vec![a.id, b.id],
            vec![(format!("{op_name}.out"), out_desc)],
            prec,
            &[],
            &[],
        );
        Ok(self.wrap_val(outs[0]))
    }

    /// Dense F32 per-head temperature scaling and softmax over `[B, H, R, C]`.
    /// Optional scales must supply one F32 per head, shaped `[H, 1, 1]` when known.
    pub fn scale_softmax_rows(
        &self,
        x: Value<'p>,
        scales_key: Option<&str>,
    ) -> AuthorResult<Value<'p>> {
        let x_desc = self.desc(x)?;
        let op_name = match scales_key {
            Some(k) => self.scoped_op_name(k),
            None => self.anon_op_name("softmax"),
        };
        if x_desc.shape.len() != 4 || !matches!(x_desc.layout, Layout::Contiguous | Layout::Bhsd) {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!(
                    "scale_softmax_rows expects [B, H, R, C], got {:?} ({:?})",
                    x_desc.shape, x_desc.layout
                ),
            });
        }
        Self::check_f32_rows(&op_name, &x_desc)?;
        let num_heads = x_desc.shape[1];
        let scales = match scales_key {
            Some(k) => {
                let weight = self.resolve_weight_checked(k, Some(&[num_heads, 1, 1]))?;
                let expected_bytes = TensorDesc::contiguous([num_heads], DType::F32).byte_len()?;
                if weight.encoding != WeightEncoding::F32 || weight.bytes != expected_bytes {
                    return Err(AuthorError::InvalidOp {
                        op: op_name,
                        detail: format!(
                            "scale {}:{} requires {num_heads} F32 values ({expected_bytes} bytes), got {} ({} bytes)",
                            weight.slot, weight.key, weight.encoding, weight.bytes
                        ),
                    });
                }
                Some(weight)
            }
            None => None,
        };
        let prec = self.precision.unwrap_or_else(|| match &scales {
            Some(s) => PrecisionReq::for_weight_encoding(s.encoding),
            None => PrecisionReq::exact_dense(),
        });
        let outs = self.sink.push_op(
            op_name.clone(),
            OpKind::ScaleSoftmaxRows { scales },
            vec![x.id],
            vec![(format!("{op_name}.out"), x_desc)],
            prec,
            &[],
            &[],
        );
        Ok(self.wrap_val(outs[0]))
    }

    /// Strict-FP32 1D Convolution on `[B, C, L]` with asymmetric `(pad_left, pad_right)`,
    /// dilation, groups, and pad mode (`0 = zero`, `1 = replicate`, `2 = reflect`).
    #[allow(clippy::too_many_arguments)]
    pub fn conv1d(
        &self,
        name: &str,
        x: Value<'p>,
        out_channels: usize,
        kernel: usize,
        stride: usize,
        pad_left: usize,
        pad_right: usize,
        dilation: usize,
        groups: usize,
        pad_mode: u8,
        bias_mode: BiasMode,
    ) -> AuthorResult<Value<'p>> {
        let x_desc = self.desc(x)?;
        let op_name = self.scoped_op_name(name);
        Self::check_dense_f32(&op_name, "input", &x_desc)?;
        if x_desc.shape.len() != 3 {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!("conv1d requires 3D [B, C, L] input, got {:?}", x_desc.shape),
            });
        }
        let [batch, in_channels, l_in] = [x_desc.shape[0], x_desc.shape[1], x_desc.shape[2]];
        if groups == 0
            || !in_channels.is_multiple_of(groups)
            || !out_channels.is_multiple_of(groups)
            || kernel == 0
            || stride == 0
            || dilation == 0
            || pad_mode > 2
        {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!(
                    "conv1d invalid params c_in={in_channels} c_out={out_channels} k={kernel} s={stride} d={dilation} g={groups} pad_mode={pad_mode}"
                ),
            });
        }
        let eff_k = dilation * (kernel - 1) + 1;
        let padded = l_in + pad_left + pad_right;
        if padded < eff_k {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!("conv1d padded length {padded} < effective kernel {eff_k}"),
            });
        }
        let l_out = (padded - eff_k) / stride + 1;
        let weight = {
            let full = self.full_key(&format!("{name}.weight"));
            let meta = self.sink.resolve_weight(&self.slot, &full)?;
            let expected_3d = [out_channels, in_channels / groups, kernel];
            // GGUF depthwise 1D conv weights (e.g. Qwen4 `blk.1.ple_conv1d.weight`) are stored
            // as 2D `[out_channels, kernel]` with identical contiguous layout to `[out_channels, 1, kernel]`.
            let accept_2d_depthwise = groups == in_channels
                && groups == out_channels
                && meta.shape.as_deref() == Some(&[out_channels, kernel]);
            if let Some(actual) = meta.shape.as_deref()
                && actual != expected_3d
                && !accept_2d_depthwise
            {
                return Err(AuthorError::WeightShapeMismatch {
                    slot: self.slot.clone(),
                    key: full,
                    expected: expected_3d.to_vec(),
                    actual: actual.to_vec(),
                });
            }
            WeightRef::new(self.slot.clone(), full, meta.bytes, meta.encoding)
                .with_adapter_subset(self.adapter_subset.clone())
        };
        let bias = self.resolve_bias(name, out_channels, bias_mode)?;
        let out_desc = TensorDesc::contiguous(vec![batch, out_channels, l_out], DType::F32);
        let prec = self
            .precision
            .unwrap_or_else(|| PrecisionReq::for_weight_encoding(weight.encoding));
        let outs = self.sink.push_op(
            op_name.clone(),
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
            },
            vec![x.id],
            vec![(format!("{op_name}.out"), out_desc)],
            prec,
            &[],
            &[],
        );
        Ok(self.wrap_val(outs[0]))
    }

    /// Strict-FP32 1D Transposed Convolution on `[B, C, L]` (weight shape
    /// `[in_channels, out_channels / groups, kernel]`).
    #[allow(clippy::too_many_arguments)]
    pub fn conv_transpose1d(
        &self,
        name: &str,
        x: Value<'p>,
        out_channels: usize,
        kernel: usize,
        stride: usize,
        padding: usize,
        output_padding: usize,
        dilation: usize,
        groups: usize,
        bias_mode: BiasMode,
    ) -> AuthorResult<Value<'p>> {
        let x_desc = self.desc(x)?;
        let op_name = self.scoped_op_name(name);
        Self::check_dense_f32(&op_name, "input", &x_desc)?;
        if x_desc.shape.len() != 3 {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!(
                    "conv_transpose1d requires 3D [B, C, L] input, got {:?}",
                    x_desc.shape
                ),
            });
        }
        let [batch, in_channels, l_in] = [x_desc.shape[0], x_desc.shape[1], x_desc.shape[2]];
        if groups == 0
            || !in_channels.is_multiple_of(groups)
            || !out_channels.is_multiple_of(groups)
            || kernel == 0
            || stride == 0
            || dilation == 0
        {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!(
                    "conv_transpose1d invalid params c_in={in_channels} c_out={out_channels} k={kernel} s={stride} d={dilation} g={groups}"
                ),
            });
        }
        let eff_k = dilation * (kernel - 1) + 1;
        let raw_len = (l_in - 1) * stride + eff_k + output_padding;
        if raw_len < 2 * padding {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!(
                    "conv_transpose1d output length underflow: {raw_len} < {}",
                    2 * padding
                ),
            });
        }
        let l_out = raw_len - 2 * padding;
        let weight = self.resolve_weight_checked(
            &format!("{name}.weight"),
            Some(&[in_channels, out_channels / groups, kernel]),
        )?;
        let bias = self.resolve_bias(name, out_channels, bias_mode)?;
        let out_desc = TensorDesc::contiguous(vec![batch, out_channels, l_out], DType::F32);
        let prec = self
            .precision
            .unwrap_or_else(|| PrecisionReq::for_weight_encoding(weight.encoding));
        let outs = self.sink.push_op(
            op_name.clone(),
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
            },
            vec![x.id],
            vec![(format!("{op_name}.out"), out_desc)],
            prec,
            &[],
            &[],
        );
        Ok(self.wrap_val(outs[0]))
    }

    /// Strict-FP32 per-channel Snake activation on `[B, C, L]`:
    /// `x + (1 / alpha) * sin^2(alpha * x)`.
    pub fn snake1d(
        &self,
        name: &str,
        x: Value<'p>,
        alpha_key: &str,
        alpha_shape: &[usize],
        alpha_logscale: bool,
    ) -> AuthorResult<Value<'p>> {
        self.snake_impl(name, x, alpha_key, None, alpha_shape, alpha_logscale)
    }

    /// Strict-FP32 per-channel SnakeBeta activation on `[B, C, L]` (BigVGAN):
    /// `x + (1 / beta) * sin^2(alpha * x)`.
    pub fn snake_beta(
        &self,
        name: &str,
        x: Value<'p>,
        alpha_key: &str,
        beta_key: &str,
        param_shape: &[usize],
        alpha_logscale: bool,
    ) -> AuthorResult<Value<'p>> {
        self.snake_impl(name, x, alpha_key, Some(beta_key), param_shape, alpha_logscale)
    }

    fn snake_impl(
        &self,
        name: &str,
        x: Value<'p>,
        alpha_key: &str,
        beta_key: Option<&str>,
        param_shape: &[usize],
        alpha_logscale: bool,
    ) -> AuthorResult<Value<'p>> {
        let x_desc = self.desc(x)?;
        let op_name = self.scoped_op_name(name);
        Self::check_dense_f32(&op_name, "input", &x_desc)?;
        if x_desc.shape.len() != 3 {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!("snake1d requires 3D [B, C, L] input, got {:?}", x_desc.shape),
            });
        }
        let channels = x_desc.shape[1];
        let numel = checked_shape_numel(param_shape, &op_name)?;
        if numel != channels {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!(
                    "snake1d parameter shape {param_shape:?} ({numel} elems) != channels {channels}"
                ),
            });
        }
        let alpha = self.resolve_weight_checked(alpha_key, Some(param_shape))?;
        let beta = beta_key
            .map(|bk| self.resolve_weight_checked(bk, Some(param_shape)))
            .transpose()?;
        let prec = self
            .precision
            .unwrap_or_else(|| PrecisionReq::for_weight_encoding(alpha.encoding));
        let outs = self.sink.push_op(
            op_name.clone(),
            OpKind::Snake1d {
                alpha_logscale,
                alpha,
                beta,
            },
            vec![x.id],
            vec![(format!("{op_name}.out"), x_desc)],
            prec,
            &[],
            &[],
        );
        Ok(self.wrap_val(outs[0]))
    }

    /// Strict-FP32 anti-aliased Kaiser-windowed sinc 1D resampling on `[B, C, L]` (BigVGAN AMP).
    pub fn kaiser_sinc_resample1d(
        &self,
        name: &str,
        x: Value<'p>,
        filter_key: &str,
        filter_len: usize,
        ratio: usize,
        upsample: bool,
    ) -> AuthorResult<Value<'p>> {
        let x_desc = self.desc(x)?;
        let op_name = self.scoped_op_name(name);
        Self::check_dense_f32(&op_name, "input", &x_desc)?;
        if x_desc.shape.len() != 3 || ratio == 0 || filter_len == 0 {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!(
                    "kaiser_sinc_resample1d requires 3D [B, C, L] input with ratio>0 and filter_len>0, got {:?} ratio={ratio} filter_len={filter_len}",
                    x_desc.shape
                ),
            });
        }
        let [batch, channels, l_in] = [x_desc.shape[0], x_desc.shape[1], x_desc.shape[2]];
        let l_out = if upsample {
            l_in.checked_mul(ratio)
                .ok_or_else(|| AuthorError::InvalidShape {
                    op: op_name.clone(),
                    detail: "kaiser_sinc_resample1d length overflow".to_owned(),
                })?
        } else {
            l_in.div_ceil(ratio)
        };
        let filter_full = self.full_key(filter_key);
        let filter_meta = self.sink.resolve_weight(&self.slot, &filter_full)?;
        if let Some(actual) = filter_meta.shape.as_deref()
            && actual != [filter_len]
            && actual != [1, 1, filter_len]
        {
            return Err(AuthorError::WeightShapeMismatch {
                slot: self.slot.clone(),
                key: filter_full,
                expected: vec![filter_len],
                actual: actual.to_vec(),
            });
        }
        let filter = WeightRef::new(
            self.slot.clone(),
            filter_full,
            filter_meta.bytes,
            filter_meta.encoding,
        )
        .with_adapter_subset(self.adapter_subset.clone());
        let out_desc = TensorDesc::contiguous(vec![batch, channels, l_out], DType::F32);
        let prec = self
            .precision
            .unwrap_or_else(|| PrecisionReq::for_weight_encoding(filter.encoding));
        let outs = self.sink.push_op(
            op_name.clone(),
            OpKind::KaiserSincResample1d {
                ratio,
                upsample,
                filter,
            },
            vec![x.id],
            vec![(format!("{op_name}.out"), out_desc)],
            prec,
            &[],
            &[],
        );
        Ok(self.wrap_val(outs[0]))
    }

    /// Elementwise dtype conversion (`F32` <-> `Bf16` <-> `Fp16`).
    pub fn cast(&self, x: Value<'p>, target: DType) -> AuthorResult<Value<'p>> {
        let x_desc = self.desc(x)?;
        let out_desc = TensorDesc::new(x_desc.shape, target, x_desc.layout);
        let op_name = self.anon_op_name("cast");
        let prec = self.precision.unwrap_or_else(PrecisionReq::exact_dense);
        let outs = self.sink.push_op(
            op_name.clone(),
            OpKind::Cast { target },
            vec![x.id],
            vec![(format!("{op_name}.out"), out_desc)],
            prec,
            &[],
            &[],
        );
        Ok(self.wrap_val(outs[0]))
    }

    /// Reshape `x` to `target_shape` (validating identical element count).
    pub fn reshape(
        &self,
        x: Value<'p>,
        target_shape: impl Into<Vec<usize>>,
    ) -> AuthorResult<Value<'p>> {
        let x_desc = self.desc(x)?;
        let target_shape = target_shape.into();
        let op_name = self.anon_op_name("reshape");
        let old_n = x_desc.numel()?;
        let new_n = checked_shape_numel(&target_shape, &op_name)?;
        if old_n != new_n {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!(
                    "cannot reshape {:?} ({old_n} elems) to {target_shape:?} ({new_n} elems)",
                    x_desc.shape
                ),
            });
        }
        let out_desc = TensorDesc::contiguous(target_shape.clone(), x_desc.dtype);
        let prec = self.precision.unwrap_or_else(PrecisionReq::exact_dense);
        let outs = self.sink.push_op(
            op_name.clone(),
            OpKind::Reshape { target_shape },
            vec![x.id],
            vec![(format!("{op_name}.out"), out_desc)],
            prec,
            &[],
            &[],
        );
        Ok(self.wrap_val(outs[0]))
    }

    /// Contiguous slice along `axis` covering `start..start + len`.
    pub fn slice(
        &self,
        x: Value<'p>,
        axis: usize,
        start: usize,
        len: usize,
    ) -> AuthorResult<Value<'p>> {
        let x_desc = self.desc(x)?;
        let op_name = self.anon_op_name("slice");
        if axis >= x_desc.shape.len() {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!(
                    "slice axis {axis} out of bounds for rank {}",
                    x_desc.shape.len()
                ),
            });
        }
        let end = start
            .checked_add(len)
            .ok_or_else(|| AuthorError::InvalidShape {
                op: op_name.clone(),
                detail: "slice start + len overflow".to_owned(),
            })?;
        if end > x_desc.shape[axis] {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!(
                    "slice [{start}..{end}) exceeds axis {axis} length {}",
                    x_desc.shape[axis]
                ),
            });
        }
        let mut out_shape = x_desc.shape.clone();
        out_shape[axis] = len;
        let out_desc = TensorDesc::new(out_shape, x_desc.dtype, x_desc.layout);
        let prec = self.precision.unwrap_or_else(PrecisionReq::exact_dense);
        let outs = self.sink.push_op(
            op_name.clone(),
            OpKind::Slice { axis, start, len },
            vec![x.id],
            vec![(format!("{op_name}.out"), out_desc)],
            prec,
            &[],
            &[],
        );
        Ok(self.wrap_val(outs[0]))
    }

    /// Contiguous slice along `axis` starting at a static or runtime-bound `i64` [`Index`]
    /// covering `start..start + len` (`API-REVISION` A5).
    pub fn slice_at(
        &self,
        x: Value<'p>,
        axis: usize,
        start: Index<'p>,
        len: usize,
    ) -> AuthorResult<Value<'p>> {
        match start {
            Index::Const(s) => self.slice(x, axis, s, len),
            Index::Bound(start_val) => {
                let x_desc = self.desc(x)?;
                let idx_desc = self.desc(start_val)?;
                let op_name = self.anon_op_name("slice_at");
                if idx_desc.dtype != DType::I64 || idx_desc.numel()? != 1 {
                    return Err(AuthorError::InvalidShape {
                        op: op_name,
                        detail: format!(
                            "slice_at bound index must be 1-element I64, got {:?} {}",
                            idx_desc.shape, idx_desc.dtype
                        ),
                    });
                }
                if axis >= x_desc.shape.len() {
                    return Err(AuthorError::InvalidShape {
                        op: op_name,
                        detail: format!(
                            "slice_at axis {axis} out of bounds for rank {}",
                            x_desc.shape.len()
                        ),
                    });
                }
                if len > x_desc.shape[axis] {
                    return Err(AuthorError::InvalidShape {
                        op: op_name,
                        detail: format!(
                            "slice_at len {len} exceeds axis {axis} length {}",
                            x_desc.shape[axis]
                        ),
                    });
                }
                let mut out_shape = x_desc.shape.clone();
                out_shape[axis] = len;
                let out_desc = TensorDesc::new(out_shape, x_desc.dtype, x_desc.layout);
                let prec = self.precision.unwrap_or_else(PrecisionReq::exact_dense);
                let outs = self.sink.push_op(
                    op_name.clone(),
                    OpKind::SliceAt { axis, len },
                    vec![x.id, start_val.id],
                    vec![(format!("{op_name}.out"), out_desc)],
                    prec,
                    &[],
                    &[],
                );
                Ok(self.wrap_val(outs[0]))
            }
        }
    }

    /// Write `update` into a sub-region of `base` specified by `(axis, start)` pairs, returning
    /// the updated tensor with `base`'s shape/dtype/layout (`API-REVISION` A5).
    ///
    /// When applied directly to an unaliased [`crate::prelude::State`] value inside
    /// `Request::advance`, the runtime performs the update in place with an undo copy sized only
    /// to `update`.
    pub fn write_slice(
        &self,
        base: Value<'p>,
        at: &[(usize, Index<'p>)],
        update: Value<'p>,
    ) -> AuthorResult<Value<'p>> {
        let base_desc = self.desc(base)?;
        let upd_desc = self.desc(update)?;
        let op_name = self.anon_op_name("write_slice");
        if base_desc.dtype != upd_desc.dtype {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!(
                    "write_slice dtype mismatch: base={} update={}",
                    base_desc.dtype, upd_desc.dtype
                ),
            });
        }
        if base_desc.shape.len() != upd_desc.shape.len() {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!(
                    "write_slice rank mismatch: base={:?} update={:?}",
                    base_desc.shape, upd_desc.shape
                ),
            });
        }
        let rank = base_desc.shape.len();
        let mut seen = vec![false; rank];
        let mut axes = Vec::with_capacity(at.len());
        let mut const_starts = Vec::with_capacity(at.len());
        let mut inputs = Vec::with_capacity(2 + at.len());
        inputs.push(base.id);
        inputs.push(update.id);
        for &(axis, idx) in at {
            if axis >= rank {
                return Err(AuthorError::InvalidShape {
                    op: op_name,
                    detail: format!("write_slice axis {axis} out of bounds for rank {rank}"),
                });
            }
            if std::mem::replace(&mut seen[axis], true) {
                return Err(AuthorError::InvalidShape {
                    op: op_name,
                    detail: format!("write_slice duplicate axis {axis}"),
                });
            }
            if upd_desc.shape[axis] > base_desc.shape[axis] {
                return Err(AuthorError::InvalidShape {
                    op: op_name,
                    detail: format!(
                        "write_slice update axis {axis} len {} > base {}",
                        upd_desc.shape[axis], base_desc.shape[axis]
                    ),
                });
            }
            axes.push(axis);
            match idx {
                Index::Const(s) => {
                    let end = s.checked_add(upd_desc.shape[axis]).ok_or_else(|| {
                        AuthorError::InvalidShape {
                            op: op_name.clone(),
                            detail: "write_slice start + len overflow".to_owned(),
                        }
                    })?;
                    if end > base_desc.shape[axis] {
                        return Err(AuthorError::InvalidShape {
                            op: op_name,
                            detail: format!(
                                "write_slice [{s}..{end}) exceeds axis {axis} length {}",
                                base_desc.shape[axis]
                            ),
                        });
                    }
                    const_starts.push(Some(s));
                }
                Index::Bound(v) => {
                    let v_desc = self.desc(v)?;
                    if v_desc.dtype != DType::I64 || v_desc.numel()? != 1 {
                        return Err(AuthorError::InvalidShape {
                            op: op_name,
                            detail: format!(
                                "write_slice bound index must be 1-element I64, got {:?} {}",
                                v_desc.shape, v_desc.dtype
                            ),
                        });
                    }
                    const_starts.push(None);
                    inputs.push(v.id);
                }
            }
        }
        for (ax, &is_sliced) in seen.iter().enumerate() {
            if !is_sliced && upd_desc.shape[ax] != base_desc.shape[ax] {
                return Err(AuthorError::InvalidShape {
                    op: op_name,
                    detail: format!(
                        "write_slice unsliced axis {ax} mismatch: base={} update={}",
                        base_desc.shape[ax], upd_desc.shape[ax]
                    ),
                });
            }
        }
        let prec = self.precision.unwrap_or_else(PrecisionReq::exact_dense);
        let outs = self.sink.push_op(
            op_name.clone(),
            OpKind::WriteSlice { axes, const_starts },
            inputs,
            vec![(format!("{op_name}.out"), base_desc)],
            prec,
            &[],
            &[],
        );
        Ok(self.wrap_val(outs[0]))
    }

    /// Concatenate one or more tensors along `axis`.
    pub fn concat(&self, inputs: &[Value<'p>], axis: usize) -> AuthorResult<Value<'p>> {
        let op_name = self.anon_op_name("concat");
        if inputs.is_empty() {
            return Err(AuthorError::InvalidOp {
                op: op_name,
                detail: "concat requires at least 1 input tensor".to_owned(),
            });
        }
        let first = self.desc(inputs[0])?;
        if axis >= first.shape.len() {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!(
                    "concat axis {axis} out of bounds for rank {}",
                    first.shape.len()
                ),
            });
        }
        let mut total_axis = first.shape[axis];
        for &inp in &inputs[1..] {
            let d = self.desc(inp)?;
            if d.dtype != first.dtype || d.shape.len() != first.shape.len() {
                return Err(AuthorError::InvalidShape {
                    op: op_name,
                    detail: format!(
                        "concat incompatible input {:?} ({}) vs first {:?} ({})",
                        d.shape, d.dtype, first.shape, first.dtype
                    ),
                });
            }
            for (ax, (&a, &b)) in first.shape.iter().zip(d.shape.iter()).enumerate() {
                if ax != axis && a != b {
                    return Err(AuthorError::InvalidShape {
                        op: op_name,
                        detail: format!("concat non-axis dim mismatch on axis {ax}: {a} != {b}"),
                    });
                }
            }
            total_axis =
                total_axis
                    .checked_add(d.shape[axis])
                    .ok_or_else(|| AuthorError::InvalidShape {
                        op: op_name.clone(),
                        detail: "concat axis length overflow".to_owned(),
                    })?;
        }
        let mut out_shape = first.shape.clone();
        out_shape[axis] = total_axis;
        let out_desc = TensorDesc::new(out_shape, first.dtype, first.layout);
        let prec = self.precision.unwrap_or_else(PrecisionReq::exact_dense);
        let ids: Vec<ValId> = inputs.iter().map(|v| v.id).collect();
        let outs = self.sink.push_op(
            op_name.clone(),
            OpKind::Concat {
                axis,
                update_in0_tail: false,
                has_snap_out: false,
            },
            ids,
            vec![(format!("{op_name}.out"), out_desc)],
            prec,
            &[],
            &[],
        );
        Ok(self.wrap_val(outs[0]))
    }

    /// Concatenate `[prev_hist, x]` along `axis`, optionally copy the full concatenated window
    /// into `snap_out` (`DeviceDirect`), and update `prev_hist` (`DeviceDirect`) in-place with
    /// the trailing `prev_hist.shape[axis]` rows (`cr-445` direct decode / speculative verify).
    pub(crate) fn concat_update_in0_tail(
        &self,
        prev_hist: Value<'p>,
        x: Value<'p>,
        axis: usize,
        snap_out: Option<Value<'p>>,
    ) -> AuthorResult<Value<'p>> {
        let op_name = self.anon_op_name("concat_hist");
        let first = self.desc(prev_hist)?;
        let second = self.desc(x)?;
        if axis >= first.shape.len() || first.shape.len() != second.shape.len() || first.dtype != second.dtype {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!(
                    "concat_update_in0_tail incompatible prev={:?} ({}) vs x={:?} ({}) axis={axis}",
                    first.shape, first.dtype, second.shape, second.dtype
                ),
            });
        }
        for (ax, (&a, &b)) in first.shape.iter().zip(second.shape.iter()).enumerate() {
            if ax != axis && a != b {
                return Err(AuthorError::InvalidShape {
                    op: op_name,
                    detail: format!("concat_update_in0_tail non-axis dim mismatch on axis {ax}: {a} != {b}"),
                });
            }
        }
        let mut out_shape = first.shape.clone();
        out_shape[axis] = first.shape[axis]
            .checked_add(second.shape[axis])
            .ok_or_else(|| AuthorError::InvalidShape {
                op: op_name.clone(),
                detail: "concat_update_in0_tail axis length overflow".to_owned(),
            })?;
        let out_desc = TensorDesc::new(out_shape.clone(), first.dtype, first.layout);
        let mut inputs = vec![prev_hist.id, x.id];
        let has_snap_out = snap_out.is_some();
        if let Some(sn) = snap_out {
            let sd = self.desc(sn)?;
            if sd.shape != out_shape || sd.dtype != first.dtype {
                return Err(AuthorError::InvalidShape {
                    op: op_name,
                    detail: format!(
                        "concat_update_in0_tail snap_out {:?} {} != expected {:?} {}",
                        sd.shape, sd.dtype, out_shape, first.dtype
                    ),
                });
            }
            inputs.push(sn.id);
        }
        let prec = self.precision.unwrap_or_else(PrecisionReq::exact_dense);
        let outs = self.sink.push_op(
            op_name.clone(),
            OpKind::Concat {
                axis,
                update_in0_tail: true,
                has_snap_out,
            },
            inputs,
            vec![(format!("{op_name}.out"), out_desc)],
            prec,
            &[],
            &[],
        );
        Ok(self.wrap_val(outs[0]))
    }

    /// Declare a sequence-sharded tensor along `axis` (`A14`). On `world_size > 1`, splits
    /// `global_len` into balanced per-rank shards (padded uniformly to `next_multiple_of(world_size)`);
    /// on `world_size == 1`, preserves the unpadded tensor while recording true `global_len`.
    pub fn shard_sequence_raw(
        &self,
        x: Value<'p>,
        axis: usize,
        global_len: usize,
    ) -> AuthorResult<Value<'p>> {
        let x_desc = self.desc(x)?;
        let op_name = self.anon_op_name("shard_sequence");
        if axis >= x_desc.shape.len() {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!(
                    "shard_sequence axis {axis} out of bounds for rank {}",
                    x_desc.shape.len()
                ),
            });
        }
        if global_len == 0 || global_len > x_desc.shape[axis] {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!(
                    "shard_sequence global_len={global_len} invalid for axis {axis} size {}",
                    x_desc.shape[axis]
                ),
            });
        }
        if self.sink.value_partition(x.id).is_some() {
            return Err(AuthorError::InvalidOp {
                op: op_name,
                detail: "value is already sequence-partitioned; call gather_sequence first"
                    .to_owned(),
            });
        }
        let rank_cfg = self.sink.ulysses_rank();
        let ws = rank_cfg.world_size.max(1);
        let local_len = if ws > 1 {
            global_len
                .checked_next_multiple_of(ws)
                .ok_or_else(|| AuthorError::InvalidShape {
                    op: op_name.clone(),
                    detail: "shard_sequence padded length overflow".to_owned(),
                })?
                / ws
        } else {
            x_desc.shape[axis]
        };
        let mut out_shape = x_desc.shape.clone();
        out_shape[axis] = local_len;
        let out_desc = TensorDesc::new(out_shape, x_desc.dtype, x_desc.layout);
        let prec = self.precision.unwrap_or_else(PrecisionReq::exact_dense);
        let outs = self.sink.push_op(
            op_name.clone(),
            OpKind::ShardSequence { axis, global_len },
            vec![x.id],
            vec![(format!("{op_name}.out"), out_desc)],
            prec,
            &[],
            &[],
        );
        self.sink
            .mark_partition(outs[0], PartitionInfo { axis, global_len });
        Ok(self.wrap_val(outs[0]))
    }

    /// Re-assemble a sequence-partitioned tensor back to its unpadded `global_len` (`A14`).
    pub fn gather_sequence(&self, x: Value<'p>) -> AuthorResult<Value<'p>> {
        let x_desc = self.desc(x)?;
        let op_name = self.anon_op_name("gather_sequence");
        let part = self
            .sink
            .value_partition(x.id)
            .ok_or_else(|| AuthorError::InvalidOp {
                op: op_name.clone(),
                detail: "gather_sequence requires a value previously partitioned by shard_sequence"
                    .to_owned(),
            })?;
        let mut out_shape = x_desc.shape.clone();
        out_shape[part.axis] = part.global_len;
        let out_desc = TensorDesc::new(out_shape, x_desc.dtype, x_desc.layout);
        let prec = self.precision.unwrap_or_else(PrecisionReq::exact_dense);
        let outs = self.sink.push_op(
            op_name.clone(),
            OpKind::GatherSequence {
                axis: part.axis,
                global_len: part.global_len,
            },
            vec![x.id],
            vec![(format!("{op_name}.out"), out_desc)],
            prec,
            &[],
            &[],
        );
        Ok(self.wrap_val(outs[0]))
    }

    #[inline]
    pub(crate) fn ulysses_rank(&self) -> UlyssesRankConfig {
        self.sink.ulysses_rank()
    }

    /// Sequence-parallel scaled dot-product attention with explicit unpadded global sequence
    /// lengths and optional segment/key_len/bias metadata (`cr-444` P0-4 / `A13` / `A14`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attention_ext(
        &self,
        name: &str,
        q: Value<'p>,
        k: Value<'p>,
        v: Value<'p>,
        params: AttentionParams,
        sequence_parallel: bool,
        global_seq_q: Option<usize>,
        global_seq_kv: Option<usize>,
        precision_override: Option<PrecisionReq>,
        extra_inputs: &[Value<'p>],
        attn_extra: Option<AttnExtraMeta>,
    ) -> AuthorResult<Value<'p>> {
        let q_desc = self.desc(q)?;
        let k_desc = self.desc(k)?;
        let v_desc = self.desc(v)?;
        let op_name = self.scoped_op_name(name);
        if q_desc.shape.len() != 4 || k_desc.shape.len() != 4 || v_desc.shape.len() != 4 {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!(
                    "attention requires 4D [B, S, H, D] inputs, got q={:?}, k={:?}, v={:?}",
                    q_desc.shape, k_desc.shape, v_desc.shape
                ),
            });
        }
        if q_desc.shape[2] != params.heads || q_desc.shape[3] != params.head_dim {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!(
                    "attention q shape {:?} disagrees with heads={}, head_dim={}",
                    q_desc.shape, params.heads, params.head_dim
                ),
            });
        }
        if k_desc.shape[2] != params.kv_heads || k_desc.shape[3] != params.head_dim {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!(
                    "attention k shape {:?} disagrees with kv_heads={}, head_dim={}",
                    k_desc.shape, params.kv_heads, params.head_dim
                ),
            });
        }
        if v_desc.shape != k_desc.shape {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!(
                    "attention v shape {:?} != k shape {:?}",
                    v_desc.shape, k_desc.shape
                ),
            });
        }
        let base_prec = precision_override
            .or(self.precision)
            .unwrap_or_else(PrecisionReq::exact_dense);
        let prec = base_prec.with_sparsity(params.mask.required_sparsity().mask());
        let use_masked = attn_extra
            .as_ref()
            .is_some_and(AttnExtraMeta::needs_mask_or_bias)
            || matches!(
                params.mask,
                AttentionMask::BlockSparse { .. } | AttentionMask::RowBias
            );
        let mut inputs = Vec::with_capacity(3 + extra_inputs.len());
        inputs.push(q.id);
        inputs.push(k.id);
        inputs.push(v.id);
        for &ev in extra_inputs {
            inputs.push(ev.id);
        }
        let op_kind = if use_masked {
            let extra = attn_extra.unwrap_or(AttnExtraMeta {
                q_segments: Vec::new(),
                k_segments: Vec::new(),
                key_len_input: None,
                bias_input: None,
            });
            OpKind::MaskedAttention { params, extra }
        } else {
            OpKind::Attention(params)
        };
        let outs = self.sink.push_op(
            op_name.clone(),
            op_kind,
            inputs,
            vec![(format!("{op_name}.out"), q_desc)],
            prec,
            &[],
            &[],
        );
        if sequence_parallel {
            self.sink.set_last_node_sequence_parallel(true);
        }
        if let (Some(gq), Some(gkv)) = (global_seq_q, global_seq_kv) {
            self.sink.set_last_node_ulysses_meta(UlyssesAttnMeta {
                global_seq_q: gq,
                global_seq_kv: gkv,
            });
        }
        Ok(self.wrap_val(outs[0]))
    }

    /// Logical embedding lookup `table[ids]` (`cr-445`).
    pub fn embedding(&self, table: &str, ids: Value<'p>) -> AuthorResult<Value<'p>> {
        let ids_desc = self.desc(ids)?;
        let op_name = self.scoped_op_name(table);
        if !matches!(ids_desc.dtype, DType::I32 | DType::I64) {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!("embedding ids must be I32 or I64, got {}", ids_desc.dtype),
            });
        }
        let (weight, [vocab_size, embed_dim], out_dtype) = self.token_table(table)?;
        let mut out_shape = ids_desc.shape.clone();
        out_shape.push(embed_dim);
        let out_desc = TensorDesc::contiguous(out_shape, out_dtype);
        let prec = self
            .precision
            .unwrap_or_else(|| PrecisionReq::for_weight_encoding(weight.encoding));
        let outs = self.sink.push_op(
            op_name.clone(),
            OpKind::Embedding {
                vocab_size,
                embed_dim,
                weight,
            },
            vec![ids.id],
            vec![(format!("{op_name}.out"), out_desc)],
            prec,
            &[],
            &[],
        );
        Ok(self.wrap_val(outs[0]))
    }

    /// A table's weight, its shape and the type its rows are given out in.
    fn token_table(&self, table: &str) -> AuthorResult<(WeightRef, [usize; 2], DType)> {
        let op_name = self.scoped_op_name(table);
        let weight_key = {
            let suffixed = format!("{table}.weight");
            if self.has_weight(&suffixed) {
                suffixed
            } else if self.has_weight(table) {
                table.to_owned()
            } else {
                suffixed
            }
        };
        let full = self.full_key(&weight_key);
        let meta = self.sink.resolve_weight(&self.slot, &full)?;
        let shape = meta
            .shape
            .as_deref()
            .ok_or_else(|| AuthorError::InvalidShape {
                op: op_name.clone(),
                detail: format!("embedding weight '{full}' missing shape metadata"),
            })?;
        if shape.len() != 2 || shape[0] == 0 || shape[1] == 0 {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!("embedding weight '{full}' must be 2D [vocab, dim], got {shape:?}"),
            });
        }
        let shape = [shape[0], shape[1]];
        let weight = WeightRef::new(self.slot.clone(), full, meta.bytes, meta.encoding);
        let out_dtype = match meta.encoding {
            WeightEncoding::F32 => DType::F32,
            WeightEncoding::F16 => DType::Fp16,
            _ => DType::Bf16,
        };
        Ok((weight, shape, out_dtype))
    }

    /// The key, row length and type of a table whose rows the processor can look up as the card would.
    pub(crate) fn rows_off_card(&self, table: &str) -> AuthorResult<Option<(String, usize, DType)>> {
        let (weight, [_, cols], dtype) = self.token_table(table)?;
        Ok(self.sink.serves_rows(&weight.slot, &weight.key).then_some((weight.key, cols, dtype)))
    }

    /// Indexed row gather along `axis` (`inputs = [x, indices]`, `cr-445`).
    pub fn gather_rows(
        &self,
        x: Value<'p>,
        indices: Value<'p>,
        axis: usize,
    ) -> AuthorResult<Value<'p>> {
        let x_desc = self.desc(x)?;
        let idx_desc = self.desc(indices)?;
        let op_name = self.anon_op_name("gather_rows");
        if axis >= x_desc.shape.len() {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!(
                    "gather_rows axis {axis} out of bounds for {:?}",
                    x_desc.shape
                ),
            });
        }
        if idx_desc.shape.len() != 1 || !matches!(idx_desc.dtype, DType::I32 | DType::I64) {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!(
                    "gather_rows indices must be 1D I32/I64, got {:?} {}",
                    idx_desc.shape, idx_desc.dtype
                ),
            });
        }
        let mut out_shape = x_desc.shape.clone();
        out_shape[axis] = idx_desc.shape[0];
        let out_desc = TensorDesc::new(out_shape, x_desc.dtype, x_desc.layout);
        let prec = self.precision.unwrap_or_else(PrecisionReq::exact_dense);
        let outs = self.sink.push_op(
            op_name.clone(),
            OpKind::GatherRows { axis },
            vec![x.id, indices.id],
            vec![(format!("{op_name}.out"), out_desc)],
            prec,
            &[],
            &[],
        );
        Ok(self.wrap_val(outs[0]))
    }

    /// Device-side greedy argmax over 1-row float logits -> `[1]` `I32` token ID (`cr-445`).
    pub(crate) fn argmax(&self, x: Value<'p>) -> AuthorResult<Value<'p>> {
        let x_desc = self.desc(x)?;
        let op_name = self.anon_op_name("argmax");
        if !matches!(x_desc.dtype, DType::F32 | DType::Bf16 | DType::Fp16) {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!("argmax requires F32/BF16/FP16 logits, got {}", x_desc.dtype),
            });
        }
        let cols = x_desc.shape.last().copied().unwrap_or(0);
        let numel = x_desc.numel()?;
        let rows = if cols > 0 { numel / cols } else { 0 };
        if cols == 0 || rows == 0 || cols > i32::MAX as usize {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!("argmax invalid logits shape {:?}", x_desc.shape),
            });
        }
        let out_desc = TensorDesc::contiguous(vec![rows], DType::I32);
        let prec = self.precision.unwrap_or_else(PrecisionReq::exact_dense);
        let outs = self.sink.push_op(
            op_name.clone(),
            OpKind::Argmax,
            vec![x.id],
            vec![(format!("{op_name}.out"), out_desc)],
            prec,
            &[],
            &[],
        );
        Ok(self.wrap_val(outs[0]))
    }

    /// Position-indexed RoPE / NeoX / M-RoPE (`inputs = [x, pos]`, `cr-445`).
    pub fn rope_pos_sections(
        &self,
        x: Value<'p>,
        pos: Value<'p>,
        rot_dim: usize,
        interleaved: bool,
        theta: f32,
        sections: [i32; 4],
    ) -> AuthorResult<Value<'p>> {
        self.rope_pos_inner(x, pos, rot_dim, interleaved, theta, sections, false)
    }

    /// Position-indexed 2D Vision RoPE (`GGML_ROPE_TYPE_VISION`, `rot_dim == head_dim / 2`,
    /// `inputs = [x, pos_4d]`, `cr-445` M2 Qwen3-VL vision tower).
    pub fn rope_vision_pos(
        &self,
        x: Value<'p>,
        pos: Value<'p>,
        rot_dim: usize,
        theta: f32,
        sections: [i32; 4],
    ) -> AuthorResult<Value<'p>> {
        self.rope_pos_inner(x, pos, rot_dim, false, theta, sections, true)
    }

    #[allow(clippy::too_many_arguments)]
    fn rope_pos_inner(
        &self,
        x: Value<'p>,
        pos: Value<'p>,
        rot_dim: usize,
        interleaved: bool,
        theta: f32,
        sections: [i32; 4],
        vision: bool,
    ) -> AuthorResult<Value<'p>> {
        let x_desc = self.desc(x)?;
        let pos_desc = self.desc(pos)?;
        let op_name = self.anon_op_name("rope_pos");
        if x_desc.shape.len() != 4 {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!("rope_pos requires 4D [B, S, H, D], got {:?}", x_desc.shape),
            });
        }
        let seq = x_desc.shape[1];
        let head_dim = x_desc.shape[3];
        if rot_dim == 0
            || rot_dim > head_dim
            || !rot_dim.is_multiple_of(2)
            || (vision && rot_dim != head_dim / 2)
        {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!(
                    "rope_pos invalid rot_dim={rot_dim} for head_dim={head_dim} (vision={vision})"
                ),
            });
        }
        if pos_desc.dtype != DType::I32 || (pos_desc.shape != [seq] && pos_desc.shape != [4, seq]) {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!(
                    "rope_pos pos must be I32 [{seq}] or [4, {seq}], got {:?} {}",
                    pos_desc.shape, pos_desc.dtype
                ),
            });
        }
        let prec = self.precision.unwrap_or_else(PrecisionReq::exact_dense);
        let outs = self.sink.push_op(
            op_name.clone(),
            OpKind::RopePos {
                head_dim,
                rot_dim,
                interleaved,
                theta: CanonicalF32::new(theta),
                sections,
                vision,
            },
            vec![x.id, pos.id],
            vec![(format!("{op_name}.out"), x_desc)],
            prec,
            &[],
            &[],
        );
        Ok(self.wrap_val(outs[0]))
    }

    /// Cached / variable-length causal or sliding-window attention (`cr-445`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn kv_attention(
        &self,
        name: &str,
        q: Value<'p>,
        k_new: Option<Value<'p>>,
        v_new: Option<Value<'p>>,
        k_prefix: Option<Value<'p>>,
        v_prefix: Option<Value<'p>>,
        prefix_len: Option<Value<'p>>,
        valid_q_len: Value<'p>,
        kv_len_i32: Option<Value<'p>>,
        scatter_pos: Option<Value<'p>>,
        scatter_into_prefix: bool,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        mask: crate::exec::graph::AttentionMask,
        scale: Option<CanonicalF32>,
        sliding_window: Option<u32>,
        select_blocks: Option<Value<'p>>,
        select_block_size: usize,
        mask_dense_up_to: usize,
        precision_override: Option<PrecisionReq>,
    ) -> AuthorResult<Value<'p>> {
        let q_desc = self.desc(q)?;
        let op_name = self.scoped_op_name(name);
        if q_desc.shape.len() != 4 || q_desc.shape[2] != heads || q_desc.shape[3] != head_dim {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!(
                    "kv_attention q {:?} disagrees with heads={heads}, head_dim={head_dim}",
                    q_desc.shape
                ),
            });
        }
        if kv_heads == 0 || !heads.is_multiple_of(kv_heads) {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!("kv_attention heads={heads} not divisible by kv_heads={kv_heads}"),
            });
        }
        let has_new_kv = k_new.is_some() && v_new.is_some();
        let has_prefix = k_prefix.is_some() && v_prefix.is_some();
        if k_new.is_some() != v_new.is_some()
            || k_prefix.is_some() != v_prefix.is_some()
            || (!has_new_kv && !has_prefix)
        {
            return Err(AuthorError::InvalidOp {
                op: op_name,
                detail: "kv_attention requires valid (k, v) pairs for new and/or prefix KV".into(),
            });
        }
        let mut inputs = vec![q.id];
        if let (Some(kn), Some(vn)) = (k_new, v_new) {
            let kn_d = self.desc(kn)?;
            let vn_d = self.desc(vn)?;
            if kn_d.shape.len() != 4
                || kn_d.shape[2] != kv_heads
                || kn_d.shape[3] != head_dim
                || vn_d.shape != kn_d.shape
                || kn_d.dtype != q_desc.dtype
                || vn_d.dtype != q_desc.dtype
            {
                return Err(AuthorError::InvalidShape {
                    op: op_name,
                    detail: format!(
                        "kv_attention new KV {:?}/{:?} incompatible with q {:?}",
                        kn_d.shape, vn_d.shape, q_desc.shape
                    ),
                });
            }
            inputs.push(kn.id);
            inputs.push(vn.id);
        }
        if let (Some(kp), Some(vp)) = (k_prefix, v_prefix) {
            let kp_d = self.desc(kp)?;
            let vp_d = self.desc(vp)?;
            if kp_d.shape.len() != 4
                || kp_d.shape[2] != kv_heads
                || kp_d.shape[3] != head_dim
                || vp_d.shape != kp_d.shape
                || kp_d.dtype != q_desc.dtype
                || vp_d.dtype != q_desc.dtype
            {
                return Err(AuthorError::InvalidShape {
                    op: op_name,
                    detail: format!(
                        "kv_attention prefix KV {:?}/{:?} incompatible with q {:?}",
                        kp_d.shape, vp_d.shape, q_desc.shape
                    ),
                });
            }
            let pl = prefix_len.ok_or_else(|| AuthorError::InvalidOp {
                op: op_name.clone(),
                detail: "kv_attention with prefix KV requires prefix_len scalar".into(),
            })?;
            inputs.push(kp.id);
            inputs.push(vp.id);
            inputs.push(pl.id);
        }
        inputs.push(valid_q_len.id);
        let has_kv_len = kv_len_i32.is_some();
        if let Some(kvl) = kv_len_i32 {
            inputs.push(kvl.id);
        }
        let has_scatter_pos = scatter_pos.is_some();
        if let Some(sp) = scatter_pos {
            inputs.push(sp.id);
        }
        let eff_select_block_size = if let Some(sel) = select_blocks {
            if select_block_size == 0 {
                return Err(AuthorError::InvalidOp {
                    op: op_name,
                    detail: "kv_attention with select_blocks requires select_block_size > 0"
                        .into(),
                });
            }
            let sel_d = self.desc(sel)?;
            if sel_d.shape.len() != 2
                || sel_d.shape[0] != q_desc.shape[1]
                || sel_d.shape[1] < 3
                || sel_d.dtype != DType::I32
            {
                return Err(AuthorError::InvalidShape {
                    op: op_name,
                    detail: format!(
                        "kv_attention select_blocks {:?} {} must be [{}, top_k_blocks + 2] I32",
                        sel_d.shape, sel_d.dtype, q_desc.shape[1]
                    ),
                });
            }
            inputs.push(sel.id);
            select_block_size
        } else {
            if select_block_size != 0 {
                return Err(AuthorError::InvalidOp {
                    op: op_name,
                    detail: "kv_attention select_block_size > 0 requires select_blocks tensor"
                        .into(),
                });
            }
            0
        };

        let base_prec = precision_override
            .or(self.precision)
            .unwrap_or_else(PrecisionReq::exact_dense);
        let prec = base_prec.with_sparsity(mask.required_sparsity().mask());
        let outs = self.sink.push_op(
            op_name.clone(),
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
                select_block_size: eff_select_block_size,
                mask_dense_up_to,
            },
            inputs,
            vec![(format!("{op_name}.out"), q_desc)],
            prec,
            &[],
            &[],
        );
        Ok(self.wrap_val(outs[0]))
    }

    /// Gated DeltaNet linear-time recurrence (`cr-445` M3 Qwen3.5).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn delta_net_op(
        &self,
        name: &str,
        q: Value<'p>,
        k: Value<'p>,
        v: Value<'p>,
        gate: Value<'p>,
        beta: Value<'p>,
        state_in: Option<Value<'p>>,
        valid_rows: Value<'p>,
        in_place_state: bool,
        state_snap: Option<Value<'p>>,
    ) -> AuthorResult<(Value<'p>, Value<'p>)> {
        let q_desc = self.desc(q)?;
        let k_desc = self.desc(k)?;
        let v_desc = self.desc(v)?;
        let g_desc = self.desc(gate)?;
        let b_desc = self.desc(beta)?;
        let op_name = self.scoped_op_name(name);
        if q_desc.shape.len() != 4 || v_desc.shape.len() != 4 || q_desc.shape != k_desc.shape {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!(
                    "delta_net requires 4D q/k/v with q==k, got q={:?} k={:?} v={:?}",
                    q_desc.shape, k_desc.shape, v_desc.shape
                ),
            });
        }
        let [batch, seq, num_k_heads, head_dim] = [
            q_desc.shape[0],
            q_desc.shape[1],
            q_desc.shape[2],
            q_desc.shape[3],
        ];
        let num_v_heads = v_desc.shape[2];
        let ok_dt = |dt: DType| dt == v_desc.dtype || dt == DType::F32;
        if batch != 1
            || v_desc.shape[0] != batch
            || v_desc.shape[1] != seq
            || v_desc.shape[3] != head_dim
            || !matches!(v_desc.dtype, DType::F32 | DType::Bf16 | DType::Fp16)
            || num_k_heads == 0
            || num_v_heads == 0
            || !num_v_heads.is_multiple_of(num_k_heads)
            || q_desc.dtype != k_desc.dtype
            || !ok_dt(q_desc.dtype)
            || !ok_dt(g_desc.dtype)
            || !ok_dt(b_desc.dtype)
            || g_desc.shape != [batch, seq, num_v_heads]
            || b_desc.shape != [batch, seq, num_v_heads]
        {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!(
                    "delta_net incompatible shapes/dtypes q={:?}({}) k={:?}({}) v={:?}({}) gate={:?}({}) beta={:?}({})",
                    q_desc.shape, q_desc.dtype, k_desc.shape, k_desc.dtype, v_desc.shape, v_desc.dtype,
                    g_desc.shape, g_desc.dtype, b_desc.shape, b_desc.dtype
                ),
            });
        }
        let state_desc = TensorDesc::contiguous(vec![batch, num_v_heads, head_dim, head_dim], DType::F32);
        let mut inputs = vec![q.id, k.id, v.id, gate.id, beta.id];
        let has_state_in = state_in.is_some();
        if let Some(st) = state_in {
            let sd = self.desc(st)?;
            if sd.shape != state_desc.shape || sd.dtype != DType::F32 {
                return Err(AuthorError::InvalidShape {
                    op: op_name,
                    detail: format!(
                        "delta_net state_in {:?} {} != expected {:?} F32",
                        sd.shape, sd.dtype, state_desc.shape
                    ),
                });
            }
            inputs.push(st.id);
        }
        inputs.push(valid_rows.id);
        let has_state_snap = state_snap.is_some();
        if let Some(sn) = state_snap {
            let sd = self.desc(sn)?;
            if sd.shape != [seq, num_v_heads, head_dim, head_dim] || sd.dtype != DType::F32 {
                return Err(AuthorError::InvalidShape {
                    op: op_name,
                    detail: format!(
                        "delta_net state_snap {:?} {} != expected [{seq}, {num_v_heads}, {head_dim}, {head_dim}] F32",
                        sd.shape, sd.dtype
                    ),
                });
            }
            inputs.push(sn.id);
        }
        let prec = self.precision.unwrap_or_else(PrecisionReq::exact_dense);
        let outs = self.sink.push_op(
            op_name.clone(),
            OpKind::DeltaNet {
                num_k_heads,
                num_v_heads,
                head_dim,
                has_state_in,
                in_place_state,
                has_state_snap,
            },
            inputs,
            vec![
                (format!("{op_name}.out"), v_desc),
                (format!("{op_name}.state"), state_desc),
            ],
            prec,
            &[],
            &[],
        );
        Ok((self.wrap_val(outs[0]), self.wrap_val(outs[1])))
    }

    /// Qwen4Exp PLE signed-sqrt dot gate applied to broadcast value:
    /// `out[t, h, c] = value[t, c] * sigmoid(sign(s) * sqrt(max(|s|, 1e-6)))`,
    /// where `s = dot(key[t, h], query[t, h]) / sqrt(d)`.
    pub fn ple_gate_value(
        &self,
        key: Value<'p>,
        query: Value<'p>,
        value: Value<'p>,
    ) -> AuthorResult<Value<'p>> {
        let kd = self.desc(key)?;
        let qd = self.desc(query)?;
        let vd = self.desc(value)?;
        let op_name = self.anon_op_name("ple_gate_value");
        if kd.shape.len() != 3
            || qd.shape != kd.shape
            || vd.shape.len() != 2
            || vd.shape[0] != kd.shape[0]
            || vd.shape[1] != kd.shape[2]
            || qd.dtype != kd.dtype
            || vd.dtype != kd.dtype
        {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!(
                    "ple_gate_value expects [T, hc, d] key/query and [T, d] value of matching dtype, got key={:?} {} query={:?} {} value={:?} {}",
                    kd.shape, kd.dtype, qd.shape, qd.dtype, vd.shape, vd.dtype
                ),
            });
        }
        let prec = self.precision.unwrap_or_else(PrecisionReq::exact_dense);
        let outs = self.sink.push_op(
            op_name.clone(),
            OpKind::PleGateValue,
            vec![key.id, query.id, value.id],
            vec![(format!("{op_name}.out"), kd)],
            prec,
            &[],
            &[],
        );
        Ok(self.wrap_val(outs[0]))
    }

    /// Sum `S` parallel streams under a gate per element, `scale * sum_s(x[t, s] * sigmoid(gate[t, s]))`:
    /// `x` and `gate` are `[T, S, D]`, the result `[T, D]`. A gate per stream is `[T, S]` in F32.
    pub fn gated_stream_sum(
        &self,
        x: Value<'p>,
        gate: Value<'p>,
        scale: f32,
    ) -> AuthorResult<Value<'p>> {
        let (xd, gd) = (self.desc(x)?, self.desc(gate)?);
        let op = self.anon_op_name("gated_stream_sum");
        let [t, s, d] = stream_shape(&op, &xd)?;
        let one_a_stream = gd.shape == [t, s] && gd.dtype == DType::F32;
        if !one_a_stream && (gd.shape != xd.shape || gd.dtype != xd.dtype) {
            return Err(AuthorError::InvalidShape {
                op,
                detail: format!(
                    "gate {:?} {} must match x {:?} {}, or be [T, S] in F32",
                    gd.shape, gd.dtype, xd.shape, xd.dtype
                ),
            });
        }
        let scale = CanonicalF32::new(scale);
        self.push_stream_op(
            op,
            OpKind::GatedStreamSum { scale },
            &[x, gate],
            vec![t, d],
            xd.dtype,
        )
    }

    /// Add `y: [T, D]` to each of the `S` streams of `x: [T, S, D]` under one gate per stream,
    /// `x[t, s] + scale * sigmoid(gate[t, s]) * y[t]`, with `gate: [T, S]`.
    pub fn gated_stream_add(
        &self,
        x: Value<'p>,
        y: Value<'p>,
        gate: Value<'p>,
        scale: f32,
    ) -> AuthorResult<Value<'p>> {
        let (xd, yd, gd) = (self.desc(x)?, self.desc(y)?, self.desc(gate)?);
        let op = self.anon_op_name("gated_stream_add");
        let [t, s, d] = stream_shape(&op, &xd)?;
        if yd.shape != [t, d] || gd.shape != [t, s] || yd.dtype != xd.dtype || gd.dtype != xd.dtype
        {
            return Err(AuthorError::InvalidShape {
                op,
                detail: format!(
                    "x {:?} {} takes y [{t}, {d}] and gate [{t}, {s}] of its dtype, got {:?} {} and {:?} {}",
                    xd.shape, xd.dtype, yd.shape, yd.dtype, gd.shape, gd.dtype
                ),
            });
        }
        let scale = CanonicalF32::new(scale);
        self.push_stream_op(
            op,
            OpKind::GatedStreamAdd { scale, mix_iterations: None },
            &[x, y, gate],
            xd.shape,
            xd.dtype,
        )
    }

    /// As [`Self::gated_stream_add`], with the `S` streams mixed first: `sum_j(M[t, s, j] * x[t, j]) + scale * sigmoid(gate[t, s]) * y[t]`.
    /// `M[t]` is doubly stochastic, by `iterations` of Sinkhorn-Knopp from `mix: [T, S, S]`, its logits. Gate and logits are F32.
    pub fn mixed_stream_add(&self, x: Value<'p>, y: Value<'p>, gate: Value<'p>, mix: Value<'p>, scale: f32, iterations: u32) -> AuthorResult<Value<'p>> {
        let (xd, yd, gd, md) = (self.desc(x)?, self.desc(y)?, self.desc(gate)?, self.desc(mix)?);
        let op = self.anon_op_name("mixed_stream_add");
        let [t, s, d] = stream_shape(&op, &xd)?;
        let fits = yd.shape == [t, d] && yd.dtype == xd.dtype && gd.shape == [t, s] && md.shape == [t, s, s] && [gd.dtype, md.dtype] == [DType::F32; 2];
        if !fits || iterations == 0 {
            return Err(AuthorError::InvalidShape {
                op,
                detail: format!(
                    "x {:?} {} takes y [{t}, {d}] of its dtype, gate [{t}, {s}] and logits [{t}, {s}, {s}] in F32 and at least 1 iteration, got {:?} {}, {:?} {}, {:?} {} and {iterations}",
                    xd.shape, xd.dtype, yd.shape, yd.dtype, gd.shape, gd.dtype, md.shape, md.dtype
                ),
            });
        }
        let kind = OpKind::GatedStreamAdd { scale: CanonicalF32::new(scale), mix_iterations: Some(iterations) };
        self.push_stream_op(op, kind, &[x, y, gate, mix], xd.shape, xd.dtype)
    }

    /// The kernels read BF16 and F32, so FP16 operands are worked out in F32.
    fn push_stream_op(
        &self,
        op_name: String,
        op: OpKind,
        inputs: &[Value<'p>],
        out_shape: Vec<usize>,
        dtype: DType,
    ) -> AuthorResult<Value<'p>> {
        let half = dtype == DType::Fp16;
        let work = if half { DType::F32 } else { dtype };
        let mut ids = Vec::with_capacity(inputs.len());
        for &v in inputs {
            ids.push(if half { self.cast(v, work)? } else { v }.id);
        }
        let prec = self.precision.unwrap_or_else(PrecisionReq::exact_dense);
        let out = vec![(
            format!("{op_name}.out"),
            TensorDesc::contiguous(out_shape, work),
        )];
        let outs = self.sink.push_op(op_name, op, ids, out, prec, &[], &[]);
        let out = self.wrap_val(outs[0]);
        if half { self.cast(out, dtype) } else { Ok(out) }
    }

    /// Qwen4Exp QSA sparse lightning-indexer cache update + compact `[seq_q, top_k_blocks + 2]`
    /// `I32` block-index builder (sorted ascending pool IDs + `[n_valid, query_pos]`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn qsa_index_blocks(
        &self,
        name: &str,
        idx_q: Value<'p>,
        idx_k_raw: Value<'p>,
        pos_ids: Value<'p>,
        prefix_len: Option<Value<'p>>,
        valid_q_len: Value<'p>,
        key_cache: Option<Value<'p>>,
        pooled_keys: Option<Value<'p>>,
        scatter_pos: Option<Value<'p>>,
        k_norm_key: &str,
        n_idx_heads: usize,
        idx_dim: usize,
        kpool: usize,
        top_k_blocks: usize,
        rope_dim: usize,
        rope_interleaved: bool,
        rope_theta: f32,
        mrope_sections: [i32; 4],
        eps: f32,
        zero_centered_k_norm: bool,
        in_place_cache: bool,
    ) -> AuthorResult<(Value<'p>, Option<(Value<'p>, Value<'p>)>)> {
        let iq_d = self.desc(idx_q)?;
        let ik_d = self.desc(idx_k_raw)?;
        let op_name = self.scoped_op_name(name);
        let seq_q = if iq_d.shape.len() == 4 && iq_d.shape[0] == 1 {
            if iq_d.shape[2] != n_idx_heads || iq_d.shape[3] != idx_dim {
                return Err(AuthorError::InvalidShape {
                    op: op_name,
                    detail: format!(
                        "qsa_index_blocks idx_q {:?} disagrees with ({n_idx_heads}, {idx_dim})",
                        iq_d.shape
                    ),
                });
            }
            iq_d.shape[1]
        } else if iq_d.shape.len() == 3 {
            if iq_d.shape[1] != n_idx_heads || iq_d.shape[2] != idx_dim {
                return Err(AuthorError::InvalidShape {
                    op: op_name,
                    detail: format!(
                        "qsa_index_blocks idx_q {:?} disagrees with ({n_idx_heads}, {idx_dim})",
                        iq_d.shape
                    ),
                });
            }
            iq_d.shape[0]
        } else {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!(
                    "qsa_index_blocks idx_q must be 3D or 4D, got {:?}",
                    iq_d.shape
                ),
            });
        };
        if ik_d.shape != [seq_q, idx_dim] || ik_d.dtype != iq_d.dtype {
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!(
                    "qsa_index_blocks idx_k_raw {:?} {} incompatible with idx_q",
                    ik_d.shape, ik_d.dtype
                ),
            });
        }
        let k_norm_weight = self.resolve_weight_checked(k_norm_key, Some(&[idx_dim]))?;
        let has_cache = key_cache.is_some() && pooled_keys.is_some();
        let has_scatter_pos = scatter_pos.is_some();
        let mut inputs = vec![idx_q.id, idx_k_raw.id, pos_ids.id];
        let blocks_desc = TensorDesc::contiguous(vec![seq_q, top_k_blocks + 2], DType::I32);
        let (out_descs, returns_cache_outs) = if has_cache {
            let pl = prefix_len.ok_or_else(|| AuthorError::InvalidOp {
                op: op_name.clone(),
                detail: "stateful qsa_index_blocks requires prefix_len".into(),
            })?;
            let kc = key_cache.expect("checked");
            let pk = pooled_keys.expect("checked");
            let kc_d = self.desc(kc)?;
            let pk_d = self.desc(pk)?;
            inputs.push(pl.id);
            inputs.push(valid_q_len.id);
            inputs.push(kc.id);
            inputs.push(pk.id);
            if let Some(sp) = scatter_pos {
                inputs.push(sp.id);
            }
            if in_place_cache {
                (vec![(format!("{op_name}.blocks"), blocks_desc)], false)
            } else {
                (
                    vec![
                        (format!("{op_name}.blocks"), blocks_desc),
                        (format!("{op_name}.key_cache"), kc_d),
                        (format!("{op_name}.pooled_keys"), pk_d),
                    ],
                    true,
                )
            }
        } else {
            inputs.push(valid_q_len.id);
            (vec![(format!("{op_name}.blocks"), blocks_desc)], false)
        };
        let prec = self.precision.unwrap_or_else(PrecisionReq::exact_dense);
        let outs = self.sink.push_op(
            op_name,
            OpKind::QsaIndexBlocks {
                n_idx_heads,
                idx_dim,
                kpool,
                top_k_blocks,
                rope_dim,
                rope_interleaved,
                rope_theta: CanonicalF32::new(rope_theta),
                mrope_sections,
                eps: CanonicalF32::new(eps),
                zero_centered_k_norm,
                k_norm_weight,
                has_cache,
                in_place_cache,
                has_scatter_pos,
            },
            inputs,
            out_descs,
            prec,
            &[],
            &[],
        );
        if returns_cache_outs {
            Ok((
                self.wrap_val(outs[0]),
                Some((self.wrap_val(outs[1]), self.wrap_val(outs[2]))),
            ))
        } else {
            Ok((self.wrap_val(outs[0]), None))
        }
    }

    /// Sinusoidal timestep embedding (`review-5400-delta` §4 #10, spec §1 `TimeEmbed::FLUX`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn timestep_embedding(
        &self,
        t: Value<'p>,
        dim: usize,
        scale: f32,
        cos_first: bool,
        shift: f32,
        max_period: f32,
        round_input: bool,
    ) -> AuthorResult<Value<'p>> {
        let t_desc = self.desc(t)?;
        let op_name = self.anon_op_name("timestep_embedding");
        if dim == 0 {
            return Err(AuthorError::InvalidOp {
                op: op_name,
                detail: "timestep_embedding dim must be > 0".to_owned(),
            });
        }
        if !matches!(t_desc.dtype, DType::F32 | DType::Bf16 | DType::Fp16) {
            return Err(AuthorError::InvalidOp {
                op: op_name,
                detail: format!("timestep_embedding requires floating-point t, got {}", t_desc.dtype),
            });
        }
        if !scale.is_finite() || !shift.is_finite() || !max_period.is_finite() || max_period <= 0.0
        {
            return Err(AuthorError::InvalidOp {
                op: op_name,
                detail: format!(
                    "timestep_embedding requires finite scale/shift and positive finite max_period (got scale={scale}, shift={shift}, max_period={max_period})"
                ),
            });
        }
        let mut out_shape = if t_desc.shape.is_empty() {
            vec![1]
        } else {
            t_desc.shape.clone()
        };
        out_shape.push(dim);
        let out_desc = TensorDesc::contiguous(out_shape, t_desc.dtype);
        let prec = self.precision.unwrap_or_else(PrecisionReq::exact_dense);
        let outs = self.sink.push_op(
            op_name.clone(),
            OpKind::TimestepEmbedding {
                dim,
                scale: CanonicalF32::new(scale),
                cos_first,
                shift: CanonicalF32::new(shift),
                max_period: CanonicalF32::new(max_period),
                round_input,
            },
            vec![t.id],
            vec![(format!("{op_name}.out"), out_desc)],
            prec,
            &[],
            &[],
        );
        Ok(self.wrap_val(outs[0]))
    }

    /// Opt-in named activation probe (`Ops::tap`, zero host readback when no tap sink is enabled).
    pub(crate) fn tap(&self, name: &str, v: Value<'p>) -> AuthorResult<Value<'p>> {
        let desc = self.desc(v)?;
        let op_name = self.anon_op_name("tap");
        let prec = self.precision.unwrap_or_else(PrecisionReq::exact_dense);
        let outs = self.sink.push_op(
            op_name.clone(),
            OpKind::Tap {
                name: name.to_owned(),
            },
            vec![v.id],
            vec![(format!("{op_name}.out"), desc)],
            prec,
            &[],
            &[],
        );
        Ok(self.wrap_val(outs[0]))
    }

    /// Mixture-of-Experts FFN layer (`A15`) resolving router, routed expert, and shared expert
    /// weights under `scope` into the recording graph and weight contract.
    pub fn moe(&self, scope: &str, x: Value<'p>, m: &Moe) -> AuthorResult<Value<'p>> {
        let x_desc = self.desc(x)?;
        let scoped = self.sub(scope);
        let op_name = scoped.scoped_op_name("moe");
        let in_features = *x_desc
            .shape
            .last()
            .ok_or_else(|| AuthorError::InvalidShape {
                op: op_name.clone(),
                detail: "moe requires rank >= 1 input".to_owned(),
            })?;
        if m.experts == 0 || m.top_k == 0 || m.top_k > m.experts || m.hidden == 0 {
            return Err(AuthorError::InvalidOp {
                op: op_name,
                detail: format!(
                    "moe invalid config: experts={}, top_k={}, hidden={}",
                    m.experts, m.top_k, m.hidden
                ),
            });
        }
        let router_weight = scoped.resolve_weight_checked(
            &format!("{}.weight", m.keys.router),
            Some(&[m.experts, in_features]),
        )?;
        let router_bias = scoped.resolve_optional_weight_checked(
            &format!("{}.bias", m.keys.router),
            Some(&[m.experts]),
        )?;
        let pick_bias = match &m.keys.pick_bias {
            Some(key) => Some(scoped.resolve_weight_checked(key, Some(&[m.experts]))?),
            None => None,
        };
        let needs_gate = matches!(m.act, FfnAct::SwiGlu | FfnAct::GeGlu | FfnAct::SwiGlu7);
        let resolve_expert = |prefix: &str| -> AuthorResult<MoeExpertWeights> {
            let gate_proj = if needs_gate {
                Some(scoped.resolve_weight_checked(
                    &format!("{prefix}.{}.weight", m.keys.gate_proj),
                    Some(&[m.hidden, in_features]),
                )?)
            } else {
                None
            };
            let up_proj = scoped.resolve_weight_checked(
                &format!("{prefix}.{}.weight", m.keys.up_proj),
                Some(&[m.hidden, in_features]),
            )?;
            let down_proj = scoped.resolve_weight_checked(
                &format!("{prefix}.{}.weight", m.keys.down_proj),
                Some(&[in_features, m.hidden]),
            )?;
            Ok(MoeExpertWeights {
                gate_proj,
                up_proj,
                down_proj,
            })
        };
        let (expert_weights, packed_experts) = if m.keys.packed_experts {
            let gate_proj = if needs_gate {
                Some(scoped.resolve_weight_checked(
                    &format!("{}.weight", m.keys.gate_proj),
                    Some(&[m.experts, m.hidden, in_features]),
                )?)
            } else {
                None
            };
            let up_proj = scoped.resolve_weight_checked(
                &format!("{}.weight", m.keys.up_proj),
                Some(&[m.experts, m.hidden, in_features]),
            )?;
            let down_proj = scoped.resolve_weight_checked(
                &format!("{}.weight", m.keys.down_proj),
                Some(&[m.experts, in_features, m.hidden]),
            )?;
            (
                Vec::new(),
                Some(MoeExpertWeights {
                    gate_proj,
                    up_proj,
                    down_proj,
                }),
            )
        } else {
            let mut ew = Vec::with_capacity(m.experts);
            for e in 0..m.experts {
                let prefix = format!("{}.{e}", m.keys.expert_prefix);
                ew.push(resolve_expert(&prefix)?);
            }
            (ew, None)
        };
        let mut shared_weights = Vec::with_capacity(m.shared);
        let shared_base = m.keys.shared_prefix.as_deref().unwrap_or("shared_experts");
        for s in 0..m.shared {
            let prefix = if m.shared == 1
                && !scoped.has_weight(&format!("{shared_base}.0.{}.weight", m.keys.up_proj))
            {
                shared_base.to_owned()
            } else {
                format!("{shared_base}.{s}")
            };
            shared_weights.push(resolve_expert(&prefix)?);
        }
        let primary_enc = packed_experts
            .as_ref()
            .map(|e| e.up_proj.encoding)
            .or_else(|| expert_weights.first().map(|e| e.up_proj.encoding))
            .unwrap_or(router_weight.encoding);
        let prec = self
            .precision
            .unwrap_or_else(|| PrecisionReq::for_weight_encoding(primary_enc));
        let outs = self.sink.push_op(
            op_name.clone(),
            OpKind::Moe {
                experts: m.experts,
                top_k: m.top_k,
                shared: m.shared,
                in_features,
                hidden: m.hidden,
                act: m.act,
                router: m.router,
                router_weight,
                router_bias,
                pick_bias,
                expert_weights,
                packed_experts,
                expert_slots: None,
                shared_weights,
            },
            vec![x.id],
            vec![(format!("{op_name}.out"), x_desc)],
            prec,
            &[],
            &[],
        );
        Ok(self.wrap_val(outs[0]))
    }

    // ------------------------------------------------------------------------
    // Internal helpers
    // ------------------------------------------------------------------------

    #[inline]
    fn wrap_val(&self, id: ValId) -> Value<'p> {
        Value {
            id,
            _invariant: PhantomData,
        }
    }

    fn full_key(&self, local: &str) -> String {
        if self.prefix.is_empty() {
            local.to_owned()
        } else if local.is_empty() {
            self.prefix.clone()
        } else {
            format!("{}.{local}", self.prefix)
        }
    }

    fn scoped_op_name(&self, name: &str) -> String {
        let key = self.full_key(name);
        if self.slot == WeightSlot::DEFAULT {
            key
        } else {
            format!("{}:{key}", self.slot)
        }
    }

    fn anon_op_name(&self, op: &str) -> String {
        let id = self.sink.next_anon_id();
        if self.prefix.is_empty() {
            format!("{op}_{id}")
        } else {
            format!("{}.{op}_{id}", self.prefix)
        }
    }

    fn resolve_weight_checked(
        &self,
        local_key: &str,
        expected_shape: Option<&[usize]>,
    ) -> AuthorResult<WeightRef> {
        let full = self.full_key(local_key);
        let meta = self.sink.resolve_weight(&self.slot, &full)?;
        if let (Some(exp), Some(actual)) = (expected_shape, meta.shape.as_deref()) {
            if exp != actual {
                return Err(AuthorError::WeightShapeMismatch {
                    slot: self.slot.clone(),
                    key: full,
                    expected: exp.to_vec(),
                    actual: actual.to_vec(),
                });
            }
        }
        Ok(WeightRef::new(
            self.slot.clone(),
            full,
            meta.bytes,
            meta.encoding,
        )
        .with_adapter_subset(self.adapter_subset.clone()))
    }

    fn resolve_optional_weight_checked(
        &self,
        local_key: &str,
        expected_shape: Option<&[usize]>,
    ) -> AuthorResult<Option<WeightRef>> {
        let full = self.full_key(local_key);
        if !self.sink.contains_weight(&self.slot, &full) {
            return Ok(None);
        }
        self.resolve_weight_checked(local_key, expected_shape)
            .map(Some)
    }

    fn resolve_bias(
        &self,
        layer_name: &str,
        out_dim: usize,
        mode: BiasMode,
    ) -> AuthorResult<Option<WeightRef>> {
        let bias_key = format!("{layer_name}.bias");
        match mode {
            BiasMode::None => Ok(None),
            BiasMode::Required => self
                .resolve_weight_checked(&bias_key, Some(&[out_dim]))
                .map(Some),
            BiasMode::Optional => self.resolve_optional_weight_checked(&bias_key, Some(&[out_dim])),
        }
    }

    fn unary_ew(&self, tag: &str, op: ElementwiseOp, x: Value<'p>) -> AuthorResult<Value<'p>> {
        let x_desc = self.desc(x)?;
        let op_name = self.anon_op_name(tag);
        let prec = self.precision.unwrap_or_else(PrecisionReq::exact_dense);
        let outs = self.sink.push_op(
            op_name.clone(),
            OpKind::Elementwise(op),
            vec![x.id],
            vec![(format!("{op_name}.out"), x_desc)],
            prec,
            &[],
            &[],
        );
        Ok(self.wrap_val(outs[0]))
    }

    fn binary_ew(
        &self,
        tag: &str,
        op: ElementwiseOp,
        a: Value<'p>,
        b: Value<'p>,
    ) -> AuthorResult<Value<'p>> {
        let a_desc = self.desc(a)?;
        let b_desc = self.desc(b)?;
        let op_name = self.anon_op_name(tag);
        // The elementwise kernels take one count for both operands. Divisible
        // element counts cannot establish which axes a caller intends to repeat.
        if a_desc.shape != b_desc.shape || a_desc.dtype != b_desc.dtype {
            let hint = if a_desc.shape != b_desc.shape {
                "Expand operands explicitly with Net::expand or Net::concat."
            } else {
                "Use Net::cast for an explicit dtype conversion."
            };
            return Err(AuthorError::InvalidShape {
                op: op_name,
                detail: format!(
                    "{tag} requires matching shapes and dtypes, got {:?} ({}) and {:?} ({}). {hint}",
                    a_desc.shape, a_desc.dtype, b_desc.shape, b_desc.dtype
                ),
            });
        }
        let prec = self.precision.unwrap_or_else(PrecisionReq::exact_dense);
        let outs = self.sink.push_op(
            op_name.clone(),
            OpKind::Elementwise(op),
            vec![a.id, b.id],
            vec![(format!("{op_name}.out"), a_desc)],
            prec,
            &[],
            &[],
        );
        Ok(self.wrap_val(outs[0]))
    }
}

/// Bias resolution mode for weight-backed projections and convolutions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BiasMode {
    None,
    Optional,
    Required,
}

/// What a [`Net::causal_conv3d`] sees ahead of its first frame.
#[derive(Debug, Clone, Copy, Default)]
pub enum Before<'p> {
    #[default]
    Zeros,
    /// The first frame again.
    First,
    /// What the op kept of the piece before ([`CausalConv3d::keep`]).
    Given(Value<'p>),
    /// Nothing: the input begins with them.
    Included,
}

/// What goes with a [`Net::causal_conv3d`]; by default nothing but zero frames ahead.
#[derive(Debug, Clone, Copy)]
pub struct CausalConv3d<'p, 'a> {
    pub stride: [usize; 3],
    /// Pixels to the left, right, top and bottom, zero or, with `mirror`, mirrored.
    pub edges: [usize; 4],
    pub mirror: bool,
    pub before: Before<'p>,
    /// How many of the last frames to hand out, normed and padded, for the next piece's [`Before::Given`].
    pub keep: usize,
    pub pre_norm: Option<PreNorm<'a>>,
    /// Added to the result.
    pub residual: Option<Value<'p>>,
}

impl Default for CausalConv3d<'_, '_> {
    fn default() -> Self {
        Self { stride: [1; 3], edges: [0; 4], mirror: false, before: Before::Zeros, keep: 0, pre_norm: None, residual: None }
    }
}

/// GroupNorm over each frame with `"{name}.weight"` and `"{name}.bias"`, then SiLU, ahead of a [`Net::causal_conv3d`].
#[derive(Debug, Clone, Copy)]
pub struct PreNorm<'a> {
    pub name: &'a str,
    pub groups: usize,
    pub eps: f32,
}

fn valid_mod_param_dtype(x_dt: DType, p_dt: DType) -> bool {
    p_dt == x_dt || (matches!(x_dt, DType::Bf16 | DType::Fp16) && p_dt == DType::F32)
}

fn validate_mod_shape_and_dtype(
    op_name: &str,
    x_desc: &TensorDesc,
    shift_desc: Option<&TensorDesc>,
    scale_desc: &TensorDesc,
) -> AuthorResult<()> {
    let dim = *x_desc
        .shape
        .last()
        .ok_or_else(|| AuthorError::InvalidShape {
            op: op_name.to_owned(),
            detail: "modulate requires rank >= 1 input".to_owned(),
        })?;
    let rows = x_desc.numel()? / dim.max(1);
    let batch = x_desc.shape[0];
    let check_one = |label: &str, p: &TensorDesc| -> AuthorResult<()> {
        if !valid_mod_param_dtype(x_desc.dtype, p.dtype) {
            return Err(AuthorError::InvalidShape {
                op: op_name.to_owned(),
                detail: format!(
                    "modulate {label} dtype {} incompatible with activation dtype {} (must match or be F32)",
                    p.dtype, x_desc.dtype
                ),
            });
        }
        if p.shape.last() != Some(&dim) {
            return Err(AuthorError::InvalidShape {
                op: op_name.to_owned(),
                detail: format!("modulate {label} trailing dim {:?} != {dim}", p.shape),
            });
        }
        let p_rows = p.numel()? / dim.max(1);
        let legal_broadcast = p_rows == 1
            || p_rows == rows
            || (p_rows == batch
                && ((p.shape.len() == 2 && p.shape[0] == batch)
                    || (p.shape.len() == x_desc.shape.len()
                        && p.shape[0] == batch
                        && p.shape[1..p.shape.len() - 1].iter().all(|&d| d == 1))));
        if !legal_broadcast {
            return Err(AuthorError::InvalidShape {
                op: op_name.to_owned(),
                detail: format!(
                    "modulate {label} shape {:?} (rows={p_rows}) does not match PerBatch (B={batch}) or Full (rows={rows}) of x={:?} (cyclic broadcast refused)",
                    p.shape, x_desc.shape
                ),
            });
        }
        Ok(())
    };
    check_one("scale", scale_desc)?;
    if let Some(sh) = shift_desc {
        check_one("shift", sh)?;
        if sh.shape != scale_desc.shape {
            return Err(AuthorError::InvalidShape {
                op: op_name.to_owned(),
                detail: format!(
                    "modulate shift shape {:?} != scale shape {:?}",
                    sh.shape, scale_desc.shape
                ),
            });
        }
    }
    Ok(())
}

fn stream_shape(op: &str, x: &TensorDesc) -> AuthorResult<[usize; 3]> {
    match x.shape[..] {
        [t, s, d] if t > 0 && s > 0 && d > 0 => Ok([t, s, d]),
        _ => Err(AuthorError::InvalidShape {
            op: op.to_owned(),
            detail: format!(
                "streams are [T, S, D] with no empty axis, got {:?}",
                x.shape
            ),
        }),
    }
}

fn validate_gate_shape_and_dtype(
    op_name: &str,
    x_desc: &TensorDesc,
    gate_desc: &TensorDesc,
) -> AuthorResult<()> {
    let dim = *x_desc
        .shape
        .last()
        .ok_or_else(|| AuthorError::InvalidShape {
            op: op_name.to_owned(),
            detail: "gate_residual requires rank >= 1 input".to_owned(),
        })?;
    if !valid_mod_param_dtype(x_desc.dtype, gate_desc.dtype) {
        return Err(AuthorError::InvalidShape {
            op: op_name.to_owned(),
            detail: format!(
                "gate_residual gate dtype {} incompatible with activation dtype {} (must match or be F32)",
                gate_desc.dtype, x_desc.dtype
            ),
        });
    }
    let g_numel = gate_desc.numel()?;
    if g_numel == 1 {
        return Ok(());
    }
    if gate_desc.shape.last() != Some(&dim) {
        return Err(AuthorError::InvalidShape {
            op: op_name.to_owned(),
            detail: format!(
                "gate_residual gate shape {:?} trailing dim != {dim}",
                gate_desc.shape
            ),
        });
    }
    let rows = x_desc.numel()? / dim.max(1);
    let batch = x_desc.shape[0];
    let gate_rows = g_numel / dim.max(1);
    let legal_broadcast = gate_rows == 1
        || gate_rows == rows
        || (gate_rows == batch
            && ((gate_desc.shape.len() == 2 && gate_desc.shape[0] == batch)
                || (gate_desc.shape.len() == x_desc.shape.len()
                    && gate_desc.shape[0] == batch
                    && gate_desc.shape[1..gate_desc.shape.len() - 1]
                        .iter()
                        .all(|&d| d == 1))));
    if !legal_broadcast {
        return Err(AuthorError::InvalidShape {
            op: op_name.to_owned(),
            detail: format!(
                "gate_residual gate shape {:?} (rows={gate_rows}) does not match PerBatch (B={batch}), Full (rows={rows}), or scalar [1] of x={:?} (cyclic broadcast refused)",
                gate_desc.shape, x_desc.shape
            ),
        });
    }
    Ok(())
}

fn checked_shape_numel(shape: &[usize], op: &str) -> AuthorResult<usize> {
    shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| AuthorError::InvalidShape {
            op: op.to_owned(),
            detail: format!("shape {shape:?} element count overflow"),
        })
}

fn conv_out_dim(
    in_dim: usize,
    kernel: usize,
    stride: usize,
    padding: usize,
    op: &str,
) -> AuthorResult<usize> {
    if stride == 0 || kernel == 0 {
        return Err(AuthorError::InvalidShape {
            op: op.to_owned(),
            detail: format!("conv stride={stride} and kernel={kernel} must be >= 1"),
        });
    }
    let padded = in_dim + 2 * padding;
    if padded < kernel {
        return Err(AuthorError::InvalidShape {
            op: op.to_owned(),
            detail: format!("conv padded input {padded} < kernel {kernel}"),
        });
    }
    Ok((padded - kernel) / stride + 1)
}
