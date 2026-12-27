//! Narrow `cr-434` / `cr-444` lifetime-branded author facade (`Request<'r>`, `Pending<'r, T>`,
//! `Tensor<'r>`, `State<'r, S>`, sealed `Bindings<'r>` / `StateBindings<'r>` / `Conditioning<'r>`,
//! higher-ranked `with_request`, `SessionRequestHost`) backed directly by host-owned
//! [`AuthorSession`], [`crate::exec::DeviceTensorStore`] (`#5389`), canonical
//! [`crate::author::child`] (`#5390`), and canonical [`crate::author::sampler`] (`#5392`).
//!
//! Strictly `#![forbid(unsafe_code)]`. Exposes ZERO backend, `Engine`, `CudaExecBackend`, or
//! `HardwareBudget` controls to model authors.

#![forbid(unsafe_code)]

/// Canonical host-resource key storing the typed per-request state prepared once at the runtime
/// boundary (`Request::prepared::<T>()`, `cr-455`).
pub const PREPARED_STATE_RESOURCE_KEY: &str = "__cozy_prepared_state__";

use std::any::Any;
use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::marker::PhantomData;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(any(test, feature = "test-hooks"))]
use std::sync::atomic::AtomicUsize;
use std::sync::{Arc, Mutex};

use cozytensors::sha256::Sha256;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::author::child::{
    CancelToken, Child, ChildDispatcher, ChildWaitPermit, Operation, SharedChildWaitPermit,
    spawn_via_dispatcher,
};
use crate::exec::GraphFingerprint;
use crate::exec::expert_slots::{ExpertFitted, SlotLayers};
use crate::author::host_tensor::HostTensor;
use crate::author::kv_cache::{KvCache, KvCacheNeeds, KvResidencyPolicy};
use crate::author::llm::{
    CachedPrefixEntry, Chat, Drafted, FastGraphInput, GenerateOptions, Generating,
    LlmPrefixQuery, LlmRuntimeStats, LlmStatEvent, Lm, ModelState, Session, TextDelta, Tokens,
    execute_encode_text, render_chat_template, start_generate,
};
use crate::author::media::{
    Artifact, ArtifactStore, Audio, AudioSpec, EncodedVideoOutput, HostImage, HostMedia,
    ImageEncode, PixelSpec, SidecarArtifactSpec, TensorArtifact, TensorSpace, Text, Video,
    VideoReader, VideoSpec, VideoWriter, host_tensor_to_image,
};
use crate::author::multi_stream::{MultiStreamSampler, apply_stream_euler_update_op};
use crate::author::needs::{AdapterSet, SlotConfig, TokenizeOpts};
use crate::author::net::{
    AuthorError, AuthorResult, Index, MemoryWeightResolver, Value, WeightResolver, WeightSlot,
};
use crate::author::noise::{NoiseSpec, generate_noise_bytes};
use crate::author::ops::{DenseAttention, Ops, Seq, SeqLayout};
use crate::author::pending::{Pending, block_on};
use crate::author::pipeline::ComputeHost;
use crate::author::registry::{DispatchToken, OperationDescriptor};
use crate::author::sampler::{
    Branches, DynamicStepInput, Guidance, Guided, Interval, Prediction, Preds,
    ResolvedDynamicInput, Sampler, Step, StepFactReads, StepInfo,
};
use crate::author::session::{AuthorSession, ReusableCachedOutputs, ReusableResultKey};
use crate::author::text::{Encoded, EncodedHostOutput, TextEncode, TextEncoderRole, TokenKind};
use crate::author::tile::{
    Region, TilePlan, tile_inv_weight_sum_nd_f32, tile_window_nd_f32,
};
use crate::exec::TapSink;
use crate::exec::executor::ExecError;
use crate::exec::graph::{DType, Layout, OpGraph, OpKind, TensorDesc, ValId};
use crate::exec::kv_cache::{
    KvCacheConfig, KvCacheStats, KvExecContext, KvLayerInfo, KvTier, TieredKvStore,
};
use crate::exec::tensor_store::{
    BoundOutputValue, DeviceTensorId, ExecInput, ExecOutputBinding, SliceUndoRegion, StateSlotId,
};
use crate::exec::ulysses::{UlyssesRankConfig, UlyssesRowShardPlan, scatter_rank_shards_f32};
use crate::Memory;
use crate::tokenizer::{EncodeOptions, Tokenizer};
use crate::yield_gate::StepYieldGate;

type Brand<'a> = PhantomData<fn(&'a ()) -> &'a ()>;

/// Interior-mutable request-scoped host handle shared between [`Request<'r>`], [`VideoWriter<'r>`],
/// and [`VideoReader<'r>`] so streaming media handles can read back / import frames without
/// holding a Rust `&mut Request<'r>` borrow (`review-5400-delta` A13).
pub(crate) type SharedHost<'r> = Rc<RefCell<&'r mut (dyn RequestHost + 'r)>>;

/// Process-global monotonic nonce stamped onto every [`Request<'r>`] and its owned handles so
/// two requests in the same scope (even sharing `request_id == 1`) can never cross-read handles
/// (`review-5400-author.md` S12).
static NEXT_REQUEST_NONCE: AtomicU64 = AtomicU64::new(1);

/// Resolved handle triple `(handle_id, backing_id, desc)` issued by a `RequestHost`.
pub(crate) type HandleRecord = (u64, u64, TensorDesc);

/// Canonical deterministic seed type (`cr-434` §1).
pub type Seed = u64;
/// Canonical denoising step count (`cr-434` §1).
pub type Steps = u32;
/// Alias preserving backwards references to `OperationDescriptor`.
pub type EntrypointDescriptor = OperationDescriptor;

// Re-export key facade-owned value types for callers importing via `strassen::author::facade`.
pub use crate::author::media::{Canvas, Image, Prompt};

/// Request-wide host transfer accounting across imports, readbacks, scalar/noise uploads, and
/// graph executions (`cr-444` Spec #4). No transfer between graphs can hide from receipts.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct RequestTransferTotals {
    pub memo_attempted_bytes: u64,
    pub memo_admitted_bytes: u64,
    pub memo_skipped_bytes: u64,
    pub memo_duplicate_handles: u64,
    pub memo_d2h_bytes: u64,
    pub memo_h2d_bytes: u64,
    pub import_bytes: u64,
    pub readback_bytes: u64,
    pub scalar_upload_bytes: u64,
    pub noise_upload_bytes: u64,
    pub graph_h2d_bytes: u64,
    pub graph_d2h_bytes: u64,
    pub host_sync_count: u64,
}

impl RequestTransferTotals {
    #[inline]
    pub fn total_h2d_bytes(&self) -> u64 {
        self.import_bytes
            .saturating_add(self.memo_h2d_bytes)
            .saturating_add(self.scalar_upload_bytes)
            .saturating_add(self.noise_upload_bytes)
            .saturating_add(self.graph_h2d_bytes)
    }

    #[inline]
    pub fn total_d2h_bytes(&self) -> u64 {
        self.readback_bytes
            .saturating_add(self.memo_d2h_bytes)
            .saturating_add(self.graph_d2h_bytes)
    }
}

struct TensorDropGuard {
    handle_id: u64,
    drop_queue: Arc<Mutex<Vec<u64>>>,
}

impl Drop for TensorDropGuard {
    fn drop(&mut self) {
        if let Ok(mut q) = self.drop_queue.lock() {
            q.push(self.handle_id);
        }
    }
}

/// Immutable, request-branded logical tensor handle surviving across forwards (`cr-434` §6).
///
/// Cheap `Clone` (increments handle interest count), invariant in `'r`, exposes NO device
/// pointers, raw bytes, internal handle IDs, or serialization (`review-5400-author.md` S12).
/// Dropping the final clone enqueues immediate device reclamation on the owning host
/// (`cr-444` Standards #2).
#[derive(Clone)]
pub struct Tensor<'r> {
    request_id: u64,
    request_nonce: u64,
    handle_id: u64,
    backing_id: u64,
    lineage_digest: Option<[u8; 32]>,
    desc: TensorDesc,
    drop_guard: Arc<TensorDropGuard>,
    _brand: Brand<'r>,
}

impl std::fmt::Debug for Tensor<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tensor")
            .field("request_id", &self.request_id)
            .field("handle_id", &self.handle_id)
            .field("backing_id", &self.backing_id)
            .field("desc", &self.desc)
            .finish()
    }
}

impl<'r> Tensor<'r> {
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
    #[inline]
    pub(crate) fn from_handle_record(
        (handle_id, backing_id, desc): HandleRecord,
        request_id: u64,
        request_nonce: u64,
        drop_queue: Arc<Mutex<Vec<u64>>>,
        lineage_digest: Option<[u8; 32]>,
    ) -> Self {
        Self {
            request_id,
            request_nonce,
            handle_id,
            backing_id,
            lineage_digest,
            desc,
            drop_guard: Arc::new(TensorDropGuard {
                handle_id,
                drop_queue,
            }),
            _brand: PhantomData,
        }
    }

    #[inline]
    pub(crate) fn request_id(&self) -> u64 {
        self.request_id
    }

    #[inline]
    pub(crate) fn request_nonce(&self) -> u64 {
        self.request_nonce
    }

    #[inline]
    pub(crate) fn handle_id(&self) -> u64 {
        self.handle_id
    }
    #[inline]
    #[allow(dead_code)]
    pub(crate) fn backing_id(&self) -> u64 {
        self.backing_id
    }
    #[inline]
    pub(crate) fn lineage_digest(&self) -> Option<[u8; 32]> {
        self.lineage_digest
    }
    #[inline]
    pub(crate) fn interest_count(&self) -> usize {
        Arc::strong_count(&self.drop_guard)
    }
}

pub(crate) fn lineage_for_host_tensor(tag: &str, t: &HostTensor, extra: Option<&[u8]>) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"strassen.lineage.host/1:");
    h.update(tag.as_bytes());
    h.update(&[0u8]);
    let desc = t.desc();
    h.update(&(desc.shape.len() as u64).to_le_bytes());
    for &d in &desc.shape {
        h.update(&(d as u64).to_le_bytes());
    }
    h.update(desc.dtype.as_str().as_bytes());
    h.update(&[desc.layout as u8]);
    if let Some(ex) = extra {
        h.update(&(ex.len() as u64).to_le_bytes());
        h.update(ex);
    } else {
        h.update(&0u64.to_le_bytes());
    }
    h.update(&(t.bytes().len() as u64).to_le_bytes());
    h.update(t.bytes());
    h.finish()
}

fn lineage_for_scalar_f32(v: f32) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"strassen.lineage.f32/1:");
    h.update(&v.to_bits().to_le_bytes());
    h.finish()
}

fn lineage_for_scalar_i64(v: i64) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"strassen.lineage.i64/1:");
    h.update(&v.to_le_bytes());
    h.finish()
}

fn lineage_for_tokens_i32(ids: &[i32]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"strassen.lineage.tokens_i32/1:");
    h.update(&(ids.len() as u64).to_le_bytes());
    for &id in ids {
        h.update(&id.to_le_bytes());
    }
    h.finish()
}

pub(crate) fn lineage_for_llm_encoded(
    cond_digest: &[u8; 32],
    graph_fp: [u64; 4],
    weight_ctx: (u64, u64, [u8; 32]),
    output_tag: &str,
) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"strassen.lineage.llm_encoded/1:");
    h.update(cond_digest);
    for w in &graph_fp {
        h.update(&w.to_le_bytes());
    }
    h.update(&weight_ctx.0.to_le_bytes());
    h.update(&weight_ctx.1.to_le_bytes());
    h.update(&weight_ctx.2);
    h.update(output_tag.as_bytes());
    h.finish()
}

fn lineage_for_compute_output(key: &ReusableResultKey, output_idx: usize) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"strassen.lineage.compute/1:");
    for word in &key.graph_fingerprint.0 {
        h.update(&word.to_le_bytes());
    }
    h.update(&key.weight_source_id.to_le_bytes());
    h.update(&key.weight_revision.to_le_bytes());
    h.update(&key.adapter_digest);
    h.update(&(key.input_lineage_digests.len() as u64).to_le_bytes());
    for d in &key.input_lineage_digests {
        h.update(d);
    }
    h.update(&(output_idx as u64).to_le_bytes());
    h.finish()
}

fn lineage_for_zeros(desc: &TensorDesc) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"strassen.lineage.zeros/1:");
    h.update(&(desc.shape.len() as u64).to_le_bytes());
    for &d in &desc.shape {
        h.update(&(d as u64).to_le_bytes());
    }
    h.update(desc.dtype.as_str().as_bytes());
    h.update(&[desc.layout as u8]);
    h.finish()
}

struct StateDropGuard {
    slot_ids: Vec<u64>,
    state_drop_queue: Arc<Mutex<Vec<u64>>>,
}

impl Drop for StateDropGuard {
    fn drop(&mut self) {
        if let Ok(mut q) = self.state_drop_queue.lock() {
            q.extend_from_slice(&self.slot_ids);
        }
    }
}

/// Exclusive mutable versioned state handle owned by one writer (`&mut State<'r, S>`) (`cr-434` §6).
///
/// Defaults to a single [`Tensor<'r>`] and supports owned tuples/collections/records for atomic
/// coupled transitions (e.g. `(video, audio)`). Intentionally NOT `Clone` and NOT `Copy`.
pub struct State<'r, S = Tensor<'r>> {
    request_id: u64,
    request_nonce: u64,
    slot_ids: Vec<u64>,
    version: u64,
    current: S,
    drop_guard: Option<StateDropGuard>,
    _brand: Brand<'r>,
}

impl<S: std::fmt::Debug> std::fmt::Debug for State<'_, S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("State")
            .field("request_id", &self.request_id)
            .field("slot_ids", &self.slot_ids)
            .field("version", &self.version)
            .field("current", &self.current)
            .finish()
    }
}

impl<'r, S> State<'r, S> {
    #[inline]
    pub fn version(&self) -> u64 {
        self.version
    }

    /// Relinquish exclusive writer access, retire the writer state slot(s), and return the latest
    /// committed handles with zero copy.
    #[inline]
    pub fn finish(mut self) -> S {
        // Retire the writer slot(s) while transferring the live `Tensor<'r>` interest to the caller.
        let _ = self.drop_guard.take();
        self.current
    }
}

impl<'r, S: Clone> State<'r, S> {
    /// Take an explicit immutable snapshot of the current committed state handles with zero copy.
    ///
    /// The snapshot remains valid across subsequent [`Request::advance`] calls and releases its
    /// device backing as soon as all snapshot clones drop.
    #[inline]
    pub fn snapshot(&self) -> S {
        self.current.clone()
    }
}

impl<'r> State<'r, Tensor<'r>> {
    #[inline]
    pub fn desc(&self) -> &TensorDesc {
        self.current.desc()
    }
    #[inline]
    pub fn shape(&self) -> &[usize] {
        self.current.shape()
    }
    #[inline]
    pub fn dtype(&self) -> DType {
        self.current.dtype()
    }
    #[inline]
    pub fn layout(&self) -> Layout {
        self.current.layout()
    }
}

// ============================================================================
// Sealed Bindings<'r>, StateBindings<'r>, Conditioning<'r> (`API-REVISION` A1, A2, A5, A6)
// ============================================================================

/// Macro-support plumbing for `#[derive(Bindings)]` — not part of the stable public API.
#[doc(hidden)]
pub mod __bindings_private {
    use std::cell::RefCell;
    use std::collections::BTreeMap;
    use std::rc::Rc;

    use crate::author::net::{InputRecorder, Value};
    use crate::author::sampler::{Preds, ResolvedDynamicInput};
    use crate::exec::graph::ValId;

    pub trait Sealed {}

    /// Recursive container shape token used by [`super::Request::advance`] to reject variant or
    /// length rearrangements (e.g. `(Some(a), None) -> (None, Some(b))`) BEFORE execution
    /// (`AUDIT.md` P0-3).
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub enum BindingShape {
        Leaf,
        Unit,
        Option(Option<Box<BindingShape>>),
        Vec(Vec<BindingShape>),
        Tuple(Vec<BindingShape>),
        Guided(Box<BindingShape>, Box<BindingShape>),
    }

    /// Type-level ownership tag so `StateBindings<'r>` is implemented by one blanket impl for
    /// owned bindings only (with zero trivial-bound errors on `#[derive(Bindings)]` structs!).
    pub trait OwnershipKind {
        type And<Rhs: OwnershipKind>: OwnershipKind;
    }

    pub struct Owned;
    pub struct NotOwned;

    impl OwnershipKind for Owned {
        type And<Rhs: OwnershipKind> = Rhs;
    }

    impl OwnershipKind for NotOwned {
        type And<Rhs: OwnershipKind> = NotOwned;
    }

    /// Type-level conditioning dispatch tag separating plain bindings (`Pred = Value`) from
    /// [`crate::author::sampler::Guided`] (`Pred = Preds`) with zero coherence overlap.
    pub trait ConditioningKind: 'static {
        type Pred<'g>;
        fn into_preds<'g>(pred: Self::Pred<'g>) -> Preds<'g>
        where
            Self: 'g;
    }

    pub struct PlainKind;
    pub struct GuidedKind;

    impl ConditioningKind for PlainKind {
        type Pred<'g> = Value<'g>;
        #[inline]
        fn into_preds<'g>(pred: Value<'g>) -> Preds<'g>
        where
            Self: 'g,
        {
            Preds::cond_only(pred)
        }
    }

    impl ConditioningKind for GuidedKind {
        type Pred<'g> = Preds<'g>;
        #[inline]
        fn into_preds<'g>(pred: Preds<'g>) -> Preds<'g>
        where
            Self: 'g,
        {
            pred
        }
    }

    /// One flattened input slot collected from a [`super::Bindings`] container.
    pub enum BoundInput<'r> {
        Tensor(super::Tensor<'r>),
        ScalarF32(f32),
        ScalarI64(i64),
        TokensI32(Vec<i32>),
    }

    /// Cursor over recording-local input [`Value<'g>`]s during [`super::Bindings::bind_values`].
    pub struct BindContext<'g> {
        pub(crate) values: Vec<Value<'g>>,
        pub(crate) cursor: usize,
        pub(crate) recorder: Option<InputRecorder<'g>>,
        pub(crate) dynamic_sink: Option<Rc<RefCell<BTreeMap<ValId, ResolvedDynamicInput>>>>,
        pub(crate) next_step_ordinal: usize,
    }

    impl<'g> BindContext<'g> {
        #[inline]
        pub(crate) fn new(
            values: &[Value<'g>],
            recorder: Option<InputRecorder<'g>>,
            dynamic_sink: Option<Rc<RefCell<BTreeMap<ValId, ResolvedDynamicInput>>>>,
        ) -> Self {
            Self {
                values: values.to_vec(),
                cursor: 0,
                recorder,
                dynamic_sink,
                next_step_ordinal: 0,
            }
        }

        #[inline]
        pub fn next_value(&mut self) -> Value<'g> {
            let v = self.values[self.cursor];
            self.cursor += 1;
            v
        }

        #[inline]
        pub(crate) fn recorder(&self) -> Option<InputRecorder<'g>> {
            self.recorder
        }

        #[inline]
        pub(crate) fn dynamic_sink(
            &self,
        ) -> Option<Rc<RefCell<BTreeMap<ValId, ResolvedDynamicInput>>>> {
            self.dynamic_sink.as_ref().map(Rc::clone)
        }

        #[inline]
        pub(crate) fn next_step_ordinal(&mut self) -> usize {
            let n = self.next_step_ordinal;
            self.next_step_ordinal += 1;
            n
        }
    }
}

use __bindings_private::{
    BindContext, BindingShape, BoundInput, ConditioningKind, GuidedKind, NotOwned, Owned,
    OwnershipKind, PlainKind, Sealed,
};

/// Sealed mapping from request-scoped inputs (`Tensor<'r>`, `f32`, `i64`, `StepInfo`, `Guided<T>`,
/// tuples up to arity 8, `Option`, `Vec`, and `#[derive(Bindings)]` records) to recording-local
/// values (`API-REVISION` A1 & A6).
pub trait Bindings<'r>: Sealed {
    type Values<'g>;
    #[doc(hidden)]
    type Ownership: OwnershipKind;
    #[doc(hidden)]
    type Conditioning: ConditioningKind;

    #[doc(hidden)]
    fn is_owned_binding() -> bool {
        true
    }
    #[doc(hidden)]
    fn __guidance_spec(&self) -> Option<(Guidance, Interval)> {
        None
    }
    #[doc(hidden)]
    fn binding_shape(&self) -> BindingShape;
    #[doc(hidden)]
    fn values_shape<'g>(values: &Self::Values<'g>) -> BindingShape;
    #[doc(hidden)]
    fn __type_contains_guided() -> bool {
        false
    }
    #[doc(hidden)]
    fn contains_guided(&self) -> bool {
        Self::__type_contains_guided()
    }
    #[doc(hidden)]
    fn contains_nested_guided(&self) -> bool {
        self.contains_guided()
    }
    #[doc(hidden)]
    fn collect_inputs(&self, out: &mut Vec<BoundInput<'r>>);
    #[doc(hidden)]
    fn bind_values<'g>(&self, ctx: &mut BindContext<'g>) -> Self::Values<'g>;
    #[doc(hidden)]
    fn collect_values<'g>(values: Self::Values<'g>, out: &mut Vec<Value<'g>>);
    #[doc(hidden)]
    fn rebuild_from_tensors(
        &self,
        tensors: &[Tensor<'r>],
        cursor: &mut usize,
    ) -> AuthorResult<Self>
    where
        Self: Sized;
}

/// Sealed marker trait for owned mutable [`State<'r, S>`] containers (`API-REVISION` A5).
///
/// Implemented ONLY for owned [`Tensor<'r>`], `Option<S>`, `Vec<S>`, tuples up to arity 8 of
/// `StateBindings<'r>`, and `#[derive(Bindings)]` structs whose fields are all owned — NEVER `&T`,
/// `f32`, `i64`, `StepInfo`, or `Guided<T>`.
pub trait StateBindings<'r>: Bindings<'r> {}

impl<'r, T> StateBindings<'r> for T where T: Bindings<'r, Ownership = Owned> {}

/// Sealed conditioning trait for [`Request::sample`] (`API-REVISION` A2).
///
/// - Plain bindings yield `Pred<'g> = Value<'g>`.
/// - [`Guided<T>`] yields `Values<'g> = Branches<T::Values<'g>>` and `Pred<'g> = Preds<'g>`.
pub trait Conditioning<'r>: Bindings<'r> {
    type Pred<'g>;

    #[doc(hidden)]
    fn into_preds<'g>(pred: Self::Pred<'g>) -> Preds<'g>;
}

impl<'r, T> Conditioning<'r> for T
where
    T: Bindings<'r> + ?Sized,
{
    type Pred<'g> = <T::Conditioning as ConditioningKind>::Pred<'g>;

    #[inline]
    fn into_preds<'g>(pred: Self::Pred<'g>) -> Preds<'g> {
        <T::Conditioning as ConditioningKind>::into_preds(pred)
    }
}

impl Sealed for () {}
impl<'r> Bindings<'r> for () {
    type Values<'g> = ();
    type Ownership = NotOwned;
    type Conditioning = PlainKind;
    fn is_owned_binding() -> bool {
        false
    }
    fn binding_shape(&self) -> BindingShape {
        BindingShape::Unit
    }
    fn values_shape<'g>(_values: &()) -> BindingShape {
        BindingShape::Unit
    }
    fn collect_inputs(&self, _out: &mut Vec<BoundInput<'r>>) {}
    fn bind_values<'g>(&self, _ctx: &mut BindContext<'g>) {}
    fn collect_values<'g>(_values: (), _out: &mut Vec<Value<'g>>) {}
    fn rebuild_from_tensors(
        &self,
        _tensors: &[Tensor<'r>],
        _cursor: &mut usize,
    ) -> AuthorResult<Self> {
        Ok(())
    }
}

impl Sealed for SeqLayout {}
impl<'r> Bindings<'r> for SeqLayout {
    type Values<'g> = Seq<'g>;
    type Ownership = NotOwned;
    type Conditioning = PlainKind;
    fn is_owned_binding() -> bool {
        false
    }
    fn binding_shape(&self) -> BindingShape {
        BindingShape::Leaf
    }
    fn values_shape<'g>(_values: &Seq<'g>) -> BindingShape {
        BindingShape::Leaf
    }
    fn collect_inputs(&self, out: &mut Vec<BoundInput<'r>>) {
        out.push(BoundInput::ScalarI64(self.total_len() as i64));
        for seg in self.segments() {
            out.push(BoundInput::ScalarI64(seg.len as i64));
        }
    }
    fn bind_values<'g>(&self, ctx: &mut BindContext<'g>) -> Seq<'g> {
        let total_val = ctx.next_value();
        let mut seg_vals = Vec::with_capacity(self.segments().len());
        for _ in self.segments() {
            seg_vals.push(ctx.next_value());
        }
        let recorder = ctx
            .recorder()
            .expect("SeqLayout binding requires active Ops recording context");
        Seq::from_bound_layout(recorder, self, total_val, &seg_vals)
    }
    fn collect_values<'g>(_values: Seq<'g>, _out: &mut Vec<Value<'g>>) {}
    fn rebuild_from_tensors(
        &self,
        _tensors: &[Tensor<'r>],
        _cursor: &mut usize,
    ) -> AuthorResult<Self> {
        Err(AuthorError::InvalidOp {
            op: "State".into(),
            detail: "State requires owned Tensor bindings, not SeqLayout metadata".into(),
        })
    }
}

impl<'r> Sealed for Tensor<'r> {}
impl<'r> Bindings<'r> for Tensor<'r> {
    type Values<'g> = Value<'g>;
    type Ownership = Owned;
    type Conditioning = PlainKind;
    fn binding_shape(&self) -> BindingShape {
        BindingShape::Leaf
    }
    fn values_shape<'g>(_values: &Value<'g>) -> BindingShape {
        BindingShape::Leaf
    }
    fn collect_inputs(&self, out: &mut Vec<BoundInput<'r>>) {
        out.push(BoundInput::Tensor(self.clone()));
    }
    fn bind_values<'g>(&self, ctx: &mut BindContext<'g>) -> Value<'g> {
        ctx.next_value()
    }
    fn collect_values<'g>(values: Value<'g>, out: &mut Vec<Value<'g>>) {
        out.push(values);
    }
    fn rebuild_from_tensors(
        &self,
        tensors: &[Tensor<'r>],
        cursor: &mut usize,
    ) -> AuthorResult<Self> {
        let next = tensors
            .get(*cursor)
            .cloned()
            .ok_or_else(|| AuthorError::InvalidOp {
                op: "Bindings::rebuild_from_tensors".into(),
                detail: format!("missing tensor at index {}", *cursor),
            })?;
        *cursor += 1;
        Ok(next)
    }
}

impl Sealed for f32 {}
impl<'r> Bindings<'r> for f32 {
    type Values<'g> = Value<'g>;
    type Ownership = NotOwned;
    type Conditioning = PlainKind;
    fn is_owned_binding() -> bool {
        false
    }
    fn binding_shape(&self) -> BindingShape {
        BindingShape::Leaf
    }
    fn values_shape<'g>(_values: &Value<'g>) -> BindingShape {
        BindingShape::Leaf
    }
    fn collect_inputs(&self, out: &mut Vec<BoundInput<'r>>) {
        out.push(BoundInput::ScalarF32(*self));
    }
    fn bind_values<'g>(&self, ctx: &mut BindContext<'g>) -> Value<'g> {
        ctx.next_value()
    }
    fn collect_values<'g>(values: Value<'g>, out: &mut Vec<Value<'g>>) {
        out.push(values);
    }
    fn rebuild_from_tensors(
        &self,
        _tensors: &[Tensor<'r>],
        _cursor: &mut usize,
    ) -> AuthorResult<Self> {
        Err(AuthorError::InvalidOp {
            op: "State".into(),
            detail: "State requires owned Tensor bindings, not scalar f32 inputs".into(),
        })
    }
}

impl Sealed for i64 {}
impl<'r> Bindings<'r> for i64 {
    type Values<'g> = Value<'g>;
    type Ownership = NotOwned;
    type Conditioning = PlainKind;
    fn is_owned_binding() -> bool {
        false
    }
    fn binding_shape(&self) -> BindingShape {
        BindingShape::Leaf
    }
    fn values_shape<'g>(_values: &Value<'g>) -> BindingShape {
        BindingShape::Leaf
    }
    fn collect_inputs(&self, out: &mut Vec<BoundInput<'r>>) {
        out.push(BoundInput::ScalarI64(*self));
    }
    fn bind_values<'g>(&self, ctx: &mut BindContext<'g>) -> Value<'g> {
        ctx.next_value()
    }
    fn collect_values<'g>(values: Value<'g>, out: &mut Vec<Value<'g>>) {
        out.push(values);
    }
    fn rebuild_from_tensors(
        &self,
        _tensors: &[Tensor<'r>],
        _cursor: &mut usize,
    ) -> AuthorResult<Self> {
        Err(AuthorError::InvalidOp {
            op: "State".into(),
            detail: "State requires owned Tensor bindings, not scalar i64 inputs".into(),
        })
    }
}

impl Sealed for Tokens {}
impl<'r> Bindings<'r> for Tokens {
    type Values<'g> = Value<'g>;
    type Ownership = NotOwned;
    type Conditioning = PlainKind;
    fn is_owned_binding() -> bool {
        false
    }
    fn binding_shape(&self) -> BindingShape {
        BindingShape::Leaf
    }
    fn values_shape<'g>(_values: &Value<'g>) -> BindingShape {
        BindingShape::Leaf
    }
    fn collect_inputs(&self, out: &mut Vec<BoundInput<'r>>) {
        out.push(BoundInput::TokensI32(
            self.ids().iter().map(|&id| id as i32).collect(),
        ));
    }
    fn bind_values<'g>(&self, ctx: &mut BindContext<'g>) -> Value<'g> {
        ctx.next_value()
    }
    fn collect_values<'g>(values: Value<'g>, out: &mut Vec<Value<'g>>) {
        out.push(values);
    }
    fn rebuild_from_tensors(
        &self,
        _tensors: &[Tensor<'r>],
        _cursor: &mut usize,
    ) -> AuthorResult<Self> {
        Err(AuthorError::InvalidOp {
            op: "State".into(),
            detail: "State requires owned Tensor bindings, not Tokens data inputs".into(),
        })
    }
}

impl Sealed for StepInfo {}
impl<'r> Bindings<'r> for StepInfo {
    type Values<'g> = Step<'g>;
    type Ownership = NotOwned;
    type Conditioning = PlainKind;
    fn is_owned_binding() -> bool {
        false
    }
    fn binding_shape(&self) -> BindingShape {
        BindingShape::Leaf
    }
    fn values_shape<'g>(_values: &Step<'g>) -> BindingShape {
        BindingShape::Leaf
    }
    fn collect_inputs(&self, out: &mut Vec<BoundInput<'r>>) {
        out.push(BoundInput::ScalarF32(self.sigma()));
        out.push(BoundInput::ScalarF32(self.sigma_next()));
        out.push(BoundInput::ScalarF32(self.dt()));
        out.push(BoundInput::ScalarF32(self.timestep()));
    }
    fn bind_values<'g>(&self, ctx: &mut BindContext<'g>) -> Step<'g> {
        let sigma = ctx.next_value();
        let sigma_next = ctx.next_value();
        let dt = ctx.next_value();
        let timestep = ctx.next_value();
        let ordinal = ctx.next_step_ordinal();
        Step::from_bind_context(
            self.clone(),
            sigma,
            sigma_next,
            dt,
            timestep,
            ordinal,
            ctx.dynamic_sink(),
            ctx.recorder(),
        )
    }
    fn collect_values<'g>(values: Step<'g>, out: &mut Vec<Value<'g>>) {
        out.push(values.sigma());
        out.push(values.sigma_next());
        out.push(values.dt());
        out.push(values.timestep());
    }
    fn rebuild_from_tensors(
        &self,
        _tensors: &[Tensor<'r>],
        _cursor: &mut usize,
    ) -> AuthorResult<Self> {
        Err(AuthorError::InvalidOp {
            op: "State".into(),
            detail: "State requires owned Tensor bindings, not StepInfo data inputs".into(),
        })
    }
}

impl<'r, T: Bindings<'r> + ?Sized> Sealed for &T {}
impl<'r, T: Bindings<'r> + ?Sized> Bindings<'r> for &T {
    type Values<'g> = T::Values<'g>;
    type Ownership = NotOwned;
    type Conditioning = T::Conditioning;
    fn is_owned_binding() -> bool {
        false
    }
    fn __guidance_spec(&self) -> Option<(Guidance, Interval)> {
        (**self).__guidance_spec()
    }
    fn binding_shape(&self) -> BindingShape {
        (**self).binding_shape()
    }
    fn values_shape<'g>(values: &Self::Values<'g>) -> BindingShape {
        T::values_shape(values)
    }
    fn __type_contains_guided() -> bool {
        T::__type_contains_guided()
    }
    fn contains_guided(&self) -> bool {
        (**self).contains_guided()
    }
    fn contains_nested_guided(&self) -> bool {
        (**self).contains_nested_guided()
    }
    fn collect_inputs(&self, out: &mut Vec<BoundInput<'r>>) {
        (**self).collect_inputs(out);
    }
    fn bind_values<'g>(&self, ctx: &mut BindContext<'g>) -> Self::Values<'g> {
        (**self).bind_values(ctx)
    }
    fn collect_values<'g>(values: Self::Values<'g>, out: &mut Vec<Value<'g>>) {
        T::collect_values(values, out);
    }
    fn rebuild_from_tensors(
        &self,
        _tensors: &[Tensor<'r>],
        _cursor: &mut usize,
    ) -> AuthorResult<Self> {
        Err(AuthorError::InvalidOp {
            op: "State".into(),
            detail: "State requires owned Tensor bindings, not borrowed references".into(),
        })
    }
}

impl<'r, T: Bindings<'r>> Sealed for Option<T> {}
impl<'r, T: Bindings<'r>> Bindings<'r> for Option<T> {
    type Values<'g> = Option<T::Values<'g>>;
    type Ownership = T::Ownership;
    type Conditioning = PlainKind;
    fn is_owned_binding() -> bool {
        T::is_owned_binding()
    }
    fn binding_shape(&self) -> BindingShape {
        BindingShape::Option(self.as_ref().map(|v| Box::new(v.binding_shape())))
    }
    fn values_shape<'g>(values: &Self::Values<'g>) -> BindingShape {
        BindingShape::Option(values.as_ref().map(|v| Box::new(T::values_shape(v))))
    }
    fn __type_contains_guided() -> bool {
        T::__type_contains_guided()
    }
    fn collect_inputs(&self, out: &mut Vec<BoundInput<'r>>) {
        if let Some(inner) = self {
            inner.collect_inputs(out);
        }
    }
    fn bind_values<'g>(&self, ctx: &mut BindContext<'g>) -> Self::Values<'g> {
        self.as_ref().map(|inner| inner.bind_values(ctx))
    }
    fn collect_values<'g>(values: Self::Values<'g>, out: &mut Vec<Value<'g>>) {
        if let Some(inner) = values {
            T::collect_values(inner, out);
        }
    }
    fn rebuild_from_tensors(
        &self,
        tensors: &[Tensor<'r>],
        cursor: &mut usize,
    ) -> AuthorResult<Self> {
        match self {
            None => Ok(None),
            Some(inner) => Ok(Some(inner.rebuild_from_tensors(tensors, cursor)?)),
        }
    }
}

impl<'r, T: Bindings<'r>> Sealed for Vec<T> {}
impl<'r, T: Bindings<'r>> Bindings<'r> for Vec<T> {
    type Values<'g> = Vec<T::Values<'g>>;
    type Ownership = T::Ownership;
    type Conditioning = PlainKind;
    fn is_owned_binding() -> bool {
        T::is_owned_binding()
    }
    fn binding_shape(&self) -> BindingShape {
        BindingShape::Vec(self.iter().map(T::binding_shape).collect())
    }
    fn values_shape<'g>(values: &Self::Values<'g>) -> BindingShape {
        BindingShape::Vec(values.iter().map(T::values_shape).collect())
    }
    fn __type_contains_guided() -> bool {
        T::__type_contains_guided()
    }
    fn collect_inputs(&self, out: &mut Vec<BoundInput<'r>>) {
        for item in self {
            item.collect_inputs(out);
        }
    }
    fn bind_values<'g>(&self, ctx: &mut BindContext<'g>) -> Self::Values<'g> {
        self.iter().map(|item| item.bind_values(ctx)).collect()
    }
    fn collect_values<'g>(values: Self::Values<'g>, out: &mut Vec<Value<'g>>) {
        for item in values {
            T::collect_values(item, out);
        }
    }
    fn rebuild_from_tensors(
        &self,
        tensors: &[Tensor<'r>],
        cursor: &mut usize,
    ) -> AuthorResult<Self> {
        self.iter()
            .map(|item| item.rebuild_from_tensors(tensors, cursor))
            .collect()
    }
}

impl<'r, T: Bindings<'r, Conditioning = PlainKind>> Sealed for Guided<T> {}
impl<'r, T: Bindings<'r, Conditioning = PlainKind>> Bindings<'r> for Guided<T> {
    type Values<'g> = Branches<T::Values<'g>>;
    type Ownership = NotOwned;
    type Conditioning = GuidedKind;
    fn is_owned_binding() -> bool {
        false
    }
    fn __guidance_spec(&self) -> Option<(Guidance, Interval)> {
        Some((self.guidance, self.interval.clone()))
    }
    fn binding_shape(&self) -> BindingShape {
        BindingShape::Guided(
            Box::new(self.cond.binding_shape()),
            Box::new(self.uncond.binding_shape()),
        )
    }
    fn values_shape<'g>(values: &Self::Values<'g>) -> BindingShape {
        BindingShape::Guided(
            Box::new(T::values_shape(&values.cond)),
            Box::new(T::values_shape(&values.uncond)),
        )
    }
    fn __type_contains_guided() -> bool {
        true
    }
    fn contains_nested_guided(&self) -> bool {
        T::__type_contains_guided()
    }
    fn collect_inputs(&self, out: &mut Vec<BoundInput<'r>>) {
        self.cond.collect_inputs(out);
        self.uncond.collect_inputs(out);
    }
    fn bind_values<'g>(&self, ctx: &mut BindContext<'g>) -> Branches<T::Values<'g>> {
        Branches {
            cond: self.cond.bind_values(ctx),
            uncond: self.uncond.bind_values(ctx),
        }
    }
    fn collect_values<'g>(values: Branches<T::Values<'g>>, out: &mut Vec<Value<'g>>) {
        T::collect_values(values.cond, out);
        T::collect_values(values.uncond, out);
    }
    fn rebuild_from_tensors(
        &self,
        _tensors: &[Tensor<'r>],
        _cursor: &mut usize,
    ) -> AuthorResult<Self> {
        Err(AuthorError::InvalidOp {
            op: "State".into(),
            detail: "State cannot wrap Guided<T> conditioning".into(),
        })
    }
}

macro_rules! fold_ownership {
    ($T:ident) => {
        $T::Ownership
    };
    ($T:ident, $($Rest:ident),+) => {
        <$T::Ownership as OwnershipKind>::And<fold_ownership!($($Rest),+)>
    };
}

macro_rules! impl_bindings_tuple {
    ($(($idx:tt, $T:ident)),+) => {
        impl<'r, $($T: Bindings<'r>),+> Sealed for ($($T,)+) {}
        impl<'r, $($T: Bindings<'r>),+> Bindings<'r> for ($($T,)+) {
            type Values<'g> = ($($T::Values<'g>,)+);
            type Ownership = fold_ownership!($($T),+);
            type Conditioning = PlainKind;
            fn is_owned_binding() -> bool {
                $($T::is_owned_binding())&&+
            }
            fn binding_shape(&self) -> BindingShape {
                BindingShape::Tuple(vec![$(self.$idx.binding_shape()),+])
            }
            fn values_shape<'g>(values: &Self::Values<'g>) -> BindingShape {
                BindingShape::Tuple(vec![$($T::values_shape(&values.$idx)),+])
            }
            fn __type_contains_guided() -> bool {
                $($T::__type_contains_guided())||+
            }
            fn collect_inputs(&self, out: &mut Vec<BoundInput<'r>>) {
                $(self.$idx.collect_inputs(out);)+
            }
            fn bind_values<'g>(&self, ctx: &mut BindContext<'g>) -> Self::Values<'g> {
                ($(self.$idx.bind_values(ctx),)+)
            }
            fn collect_values<'g>(values: Self::Values<'g>, out: &mut Vec<Value<'g>>) {
                $($T::collect_values(values.$idx, out);)+
            }
            fn rebuild_from_tensors(
                &self,
                tensors: &[Tensor<'r>],
                cursor: &mut usize,
            ) -> AuthorResult<Self> {
                Ok(($(self.$idx.rebuild_from_tensors(tensors, cursor)?,)+))
            }
        }
    };
}

impl_bindings_tuple!((0, A), (1, B));
impl_bindings_tuple!((0, A), (1, B), (2, C));
impl_bindings_tuple!((0, A), (1, B), (2, C), (3, D));
impl_bindings_tuple!((0, A), (1, B), (2, C), (3, D), (4, E));
impl_bindings_tuple!((0, A), (1, B), (2, C), (3, D), (4, E), (5, F));
impl_bindings_tuple!((0, A), (1, B), (2, C), (3, D), (4, E), (5, F), (6, G));
impl_bindings_tuple!(
    (0, A),
    (1, B),
    (2, C),
    (3, D),
    (4, E),
    (5, F),
    (6, G),
    (7, H)
);
// ============================================================================
// Host Seam (`RequestHost`) & Branded `Request<'r>`
// ============================================================================

/// Decision returned by [`Request::check_yield_at_step`] at a natural step boundary (`cr-497`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum YieldCheck {
    /// Continue executing subsequent denoising steps.
    Continue,
    /// All gang ranks agreed in lockstep to stop after this step. Rank 0 should hand over its
    /// compact step checkpoint via [`Request::finish_paused`]; followers call
    /// `finish_paused(&[], next_step, total_steps)`.
    YieldNow,
}

/// Outcome of a resumable denoising loop ([`Request::sample_resumable`] /
/// [`Request::sample_streams_resumable`], `cr-497`).
#[derive(Debug)]
pub enum SampleOutcome<'r, T> {
    /// All remaining denoising steps completed cleanly.
    Completed(T),
    /// Cooperative step-boundary pause triggered before the final step; `state_tensors` holds the
    /// live post-step committed latent(s) (and sampler state, if any) ready for checkpointing.
    Paused {
        state_tensors: Vec<Tensor<'r>>,
        next_step: usize,
        total_steps: usize,
    },
}

/// Per-request / per-lane state swapped atomically in O(1) via [`RequestPool::swap_lane`]
/// when a cooperative worker interleaves concurrent requests on one [`SessionRequestHost`].
pub struct LaneState {
    pub request_id: Option<u64>,
    pub cancel_token: CancelToken,
    pub authority_scope: Option<String>,
    pub active_stream_item: usize,
    pub artifacts: Arc<Mutex<ArtifactStore>>,
    pub text_delta_tx: Option<std::sync::mpsc::Sender<TextDelta>>,
    pub output_meta: BTreeMap<String, serde_json::Value>,
    pub video_meta: BTreeMap<String, serde_json::Value>,
    pub model_override: Option<String>,
    pub warnings: Vec<serde_json::Value>,
    pub sidecars: Vec<SidecarArtifactSpec>,
    pub slot_config_overrides: BTreeMap<String, serde_json::Value>,
    pub host_resource_overrides: BTreeMap<String, Arc<dyn Any + Send + Sync>>,
    pub llm_stats: LlmRuntimeStats,
}

impl LaneState {
    /// Construct a fresh lane state bound to `cancel_token`.
    pub fn new(cancel_token: CancelToken) -> Self {
        Self {
            request_id: None,
            cancel_token,
            authority_scope: None,
            active_stream_item: 0,
            artifacts: Arc::new(Mutex::new(ArtifactStore::new())),
            text_delta_tx: None,
            output_meta: BTreeMap::new(),
            video_meta: BTreeMap::new(),
            model_override: None,
            warnings: Vec::new(),
            sidecars: Vec::new(),
            slot_config_overrides: BTreeMap::new(),
            host_resource_overrides: BTreeMap::new(),
            llm_stats: LlmRuntimeStats::default(),
        }
    }

    /// Normalize an optional authority / project scope by trimming whitespace and collapsing
    /// empty strings to `None`.
    pub fn normalize_authority_scope(scope: Option<String>) -> Option<String> {
        scope.and_then(|s| {
            let trimmed = s.trim();
            (!trimmed.is_empty()).then(|| trimmed.to_owned())
        })
    }
}

impl Default for LaneState {
    fn default() -> Self {
        Self::new(CancelToken::new())
    }
}

/// Host runtime seam backing [`Request<'r>`] (NEVER exported in `strassen::prelude`).
/// Declarative workload query passed to [`Request::attention_policy`] so the host resolves the
/// exact validated [`crate::adapter::AttentionPolicy`] from its hardware `SmArch`, active
/// [`crate::adapter::InferenceProfile`], and optional explicit [`crate::adapter::AttentionBackend`]
/// override without exposing raw hardware/policy getters on [`Request`].
#[derive(Debug, Clone, Copy)]
pub enum AttentionPolicyRequest {
    /// Standard workload + quantization lane lookup (`ModelWorkload::ImageDit`, `VaeOrDecoder`, etc.).
    Workload {
        workload: crate::adapter::ModelWorkload,
        quant_lane: crate::QuantLane,
        override_backend: Option<crate::adapter::AttentionBackend>,
    },
    /// Block-sparse workload lookup parameterized by a model's profile-dependent
    /// [`crate::adapter::SparseAttentionSchedule`].
    Sparse {
        schedule:
            fn(crate::adapter::InferenceProfile) -> crate::adapter::SparseAttentionSchedule,
        override_backend: Option<crate::adapter::AttentionBackend>,
    },
}

/// High-level execution memory phase hint passed to [`Request::memory_phase`] so the host manages
/// ephemeral scratch buffers, decode headroom relief, and row-striping policy without exposing
/// raw allocator/VRAM controls to models.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryPhase {
    /// Inspect current budget/free VRAM snapshot without releasing buffers.
    Inspect,
    /// Entering a DiT denoise phase with `(rows, ffn_dim)` to query planner FFN row striping.
    PreDenoise { rows: usize, ffn_dim: usize },
    /// Release finished ephemeral activation arenas while preserving warm pinned weights.
    ReleaseEphemera,
    /// Preparing for (or retrying after typed OOM in) tiled VAE decode, or [`Request::place_kv_cache`], with desired headroom.
    PreDecode {
        min_free_bytes: u64,
        aggressive: bool,
    },
    /// Whether steps from here on may go in parts of the picture's rows where they don't fit whole ([`crate::exec::parts`]).
    /// For a caller with nothing smaller of its own to try. One that has, such as a decoder with tiles, is refused and tries that.
    MayGoInParts(bool),
}

/// Host memory snapshot returned by [`Request::memory_phase`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MemorySnapshot {
    /// Configured effective VRAM budget in bytes (`0` when unbounded/CPU).
    pub vram_budget_bytes: u64,
    /// Live free GPU VRAM bytes bounded by active cap after applying the requested phase (`0` on CPU).
    pub free_vram_bytes: u64,
    /// Planner-recommended FFN row stripes (`>= 1`; computed for [`MemoryPhase::PreDenoise`], else `1`).
    pub ffn_row_stripes: usize,
}

/// The bytes there's room for beside a computation that has all its weights on the card.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RoomBeside {
    /// By the card's capacity: the same each time, and 0 if the computation alone is too large.
    pub on_card: u64,
    /// Of `on_card`, what is free now.
    pub now: u64,
    /// By the most that this machine may pin of its RAM: the same each time.
    pub in_ram: u64,
}

pub(crate) trait RequestHost {
    fn request_id(&self) -> u64;
    fn is_cancelled(&self) -> bool;
    fn cancel_token(&self) -> CancelToken;
    fn next_child_id(&mut self) -> u64;
    fn child_dispatcher(&self) -> Option<&dyn ChildDispatcher>;
    fn child_wait_permit(&self) -> Option<Arc<dyn ChildWaitPermit>>;
    fn wait_permit_error(&self) -> Option<AuthorError>;
    fn ensure_device_ready(&self) -> AuthorResult<()>;
    fn default_weight_slot(&self) -> &str;
    fn ulysses_rank(&self) -> UlyssesRankConfig;
    fn weight_resolver(&self) -> &dyn WeightResolver;
    /// The room there is beside `graph` with all its weights on the card. If the card could have `wanted` bytes as well, models that nobody
    /// uses at the moment leave for them, once. Nothing runs. A host that knows no card has room for everything.
    fn room_beside(&mut self, graph: &OpGraph, wanted: u64) -> AuthorResult<RoomBeside>;
    fn run_graph_handles(
        &mut self,
        graph: &OpGraph,
        input_handles: &[u64],
    ) -> AuthorResult<Vec<HandleRecord>>;
    /// Wait for previously enqueued device compute work (such as an async CUDA Graph replay)
    /// to complete before releasing per-step ephemerals, committing state, or emitting
    /// `on_progress`. No-op on CPU hosts.
    fn sync_compute(&mut self) -> AuthorResult<()>;
    /// Whether a tensor lies on the GPU, where kernels can read it.
    fn is_on_card(&self, handle_id: u64) -> bool;
    fn is_cuda_host(&self) -> bool;
    fn supports_device_argmax(&self) -> bool;
    /// Whether nobody else holds the handle's tensor, or [`Self::write_behind`] let its chat write there.
    fn is_handle_own(&self, handle_id: u64) -> bool;
    /// Asks to write the rows of the tokens from `from` on where they are, though saved chats have those before. Not if they
    /// have left the card: they're copied there instead.
    fn write_behind(&mut self, handle_id: u64, from: usize);
    /// Whether no other handle has this one's tensor. A cache may still keep it, but can do without the card.
    fn is_only_handle(&self, handle_id: u64) -> bool;
    fn is_handle_cuda_resident(&self, handle_id: u64) -> bool;
    /// What a round of drafts costs in undrafted steps, with a draft head's room beside the last step's weights and state,
    /// if it's `on_card` while nothing is copied. `None` if that can't pay.
    fn drafting_cost(&self, on_card: f64) -> Option<f64>;
    /// Whether the last step that [`Self::run_lm_graph`] refused for its weights' sake might fit by now.
    fn may_have_room_now(&self) -> bool;
    /// Whether the state of all running chats stayed on the device beside the last step of a language model.
    fn running_chats_fit(&self) -> bool;
    /// What one model and its conversation could have of the card at most, whatever holds it now.
    /// `None`: this host has none.
    fn model_ceiling_bytes(&self) -> Option<u64>;
    /// What a run of `graph` takes of the card beside its inputs: with every weight it reads there and
    /// those of the model's draft `head`, but only the fewest experts, and with as few weights at a
    /// time as it can run with.
    fn step_bytes(&self, graph: &OpGraph, head: Option<&OpGraph>) -> AuthorResult<(u64, u64)>;
    /// How many tokens a conversation can have here, by the model that reads it: worked out once.
    fn lm_rooms(&mut self) -> Option<&mut HashMap<crate::author::llm::LmRoomKey, usize>>;
    /// Returns `true` when `handle_id` has been spilled off-device to host RAM (on CUDA hosts,
    /// `!self.is_handle_cuda_resident(handle_id)`; on CPU hosts, `false` unless simulated).
    fn is_handle_host_spilled(&self, handle_id: u64) -> bool;
    /// Brings values back that had to leave the device, if there's room for all of these beside a language model's step.
    /// Each gets addresses for so many bytes.
    fn bring_back(&mut self, state: &[(u64, u64)]) -> AuthorResult<()>;
    /// If the device has no room for more state of the chat that keeps these, other chats' leaves before them.
    fn leave_last(&mut self, state: &[u64]);
    /// Runs one step of a language model: `graph.outputs[0]` comes back to the host if
    /// `first_to_host`, the rest stay on the device. `next` is how many tokens the step after it reads, and `ends_prompt`
    /// whether a prompt ends with this one or the next.
    fn run_lm_graph(
        &mut self,
        graph: &OpGraph,
        inputs: &[FastGraphInput<'_>],
        first_to_host: bool,
        ends_prompt: bool,
        allow_graph_capture: bool,
        next: Option<usize>,
        drafted: Drafted<'_>,
    ) -> AuthorResult<(Vec<u8>, Vec<HandleRecord>)>;
    /// Explicit authority / project scope isolating cross-request reusable KV prefixes.
    fn authority_scope(&self) -> Option<&str>;
    /// Current logical output item index (`0` for single output, `0..N` for prompt batches).
    fn active_stream_item(&self) -> usize;
    fn set_active_stream_item(&mut self, item: usize);
    /// Atomically swap all per-lane state (`request_id`, `cancel_token`, `authority_scope`,
    /// `active_stream_item`, `artifacts`, `text_delta_tx`, `output_meta`, per-lane slot-config
    /// and host-resource overrides, and `llm_stats`) in O(1) without cloning.
    fn swap_lane(&mut self, lane: &mut LaneState);
    fn forget_llm_prefix_scope(&mut self, project: &str) -> usize;
    /// Snapshot `(pinned_bytes_uploaded_total, pinned_weights_evicted_total, resident_pinned_bytes,
    /// cuda_graph_captures, cuda_graph_replays)` from the underlying execution backend.
    fn backend_residency_counters(&self) -> (u64, u64, u64, u64, u64);
    /// Which mixtures of the language model in `slot` keep only some experts on the card, and how many; `None` for all.
    fn expert_slots(&self, slot: &str) -> Option<SlotLayers>;
    /// What the expert slots were chosen for.
    fn expert_fit(&self, step: GraphFingerprint) -> ExpertFitted;
    /// Chooses the expert slots anew if `steps`, each with whether it is the draft head's, and `more` bytes of state don't
    /// fit beside them. True if they changed.
    fn fit_experts(&mut self, steps: &[(&OpGraph, bool)], more: u64) -> AuthorResult<bool>;
    /// Fewer expert slots, if a step failed with `err` for want of memory. False if there can't be fewer.
    fn fewer_expert_slots(&mut self, err: &AuthorError) -> bool;
    fn lookup_recorded_lm_graph(
        &self,
        key: &crate::author::llm::LmBucketKey,
    ) -> Option<Arc<crate::author::llm::RecordedLmGraph>>;
    fn insert_recorded_lm_graph(
        &mut self,
        key: crate::author::llm::LmBucketKey,
        graph: Arc<crate::author::llm::RecordedLmGraph>,
    );
    /// Zero-allocation warm CUDA Graph single-token decode fast path (`cr-445`), for steps that write
    /// every kept value in place.
    fn try_replay_warm_decode_graph(
        &mut self,
        fingerprint: GraphFingerprint,
        host_inputs: &[&[u8]],
        direct_handles: &[u64],
    ) -> AuthorResult<Option<Vec<u8>>>;
    /// Live streaming delta hook invoked immediately as each committed [`TextDelta`] is produced.
    fn emit_text_delta(&mut self, delta: &TextDelta);
    /// Returns `true` when a stateful host-supplied logit filter (e.g. `llguidance` JSON-Schema
    /// grammar) is installed, forcing lockstep full-vocab host logits rather than speculative
    /// verification or on-device greedy argmax.
    fn has_logit_filter(&self) -> bool;
    /// Optional host-supplied logit mask (e.g. token-level `llguidance` JSON-Schema grammar).
    fn apply_logit_filter(&mut self, logits: &mut [f32]) -> AuthorResult<()>;
    /// Advance optional host-supplied logit filter state after a token is committed.
    fn on_token_committed(&mut self, token_id: u32) -> AuthorResult<()>;
    /// Optional host fault-injection hook for proving atomic speculative rollback before
    /// publication/callbacks (`cr-445` / Codex P4.3).
    fn maybe_inject_speculative_repair_fault(&mut self, stage: &str) -> AuthorResult<()>;
    /// Optional host telemetry recording draft proposals and first-proposal logits for direct
    /// shifted-target oracle verification (`cr-445` / Codex P4.4).
    fn record_draft_proposal(
        &mut self,
        round: usize,
        proposals: &[u32],
        first_logits: Option<Vec<f32>>,
    );
    /// Whether the host requested capturing draft proposal logits (used by oracle parity tests).
    fn should_capture_draft_proposals(&self) -> bool;
    fn import_host_tensor(&mut self, tensor: HostTensor) -> AuthorResult<HandleRecord>;
    fn readback_handle(&mut self, handle_id: u64) -> AuthorResult<HostTensor>;
    fn release_handle(&mut self, handle_id: u64);
    fn create_noise(&mut self, spec: &NoiseSpec) -> AuthorResult<HandleRecord>;
    fn create_zeros(&mut self, desc: TensorDesc) -> AuthorResult<HandleRecord>;
    /// Zeros that [`Self::grow_handle`] can make `reserve` bytes long.
    fn create_zeros_to_grow(&mut self, desc: TensorDesc, reserve: u64) -> AuthorResult<HandleRecord>;
    /// `handle_id`'s tensor with more rows along `axis`, zeros, and nothing copied. That handle is
    /// gone then. `None` if it has to be a new tensor.
    fn grow_handle(
        &mut self,
        handle_id: u64,
        desc: &TensorDesc,
        axis: usize,
    ) -> AuthorResult<Option<HandleRecord>>;
    fn create_scalar_f32(&mut self, value: f32) -> AuthorResult<HandleRecord>;
    fn create_scalar_i64(&mut self, value: i64) -> AuthorResult<HandleRecord>;
    fn create_state(&mut self, initial_handle: u64) -> AuthorResult<(u64, u64, TensorDesc)>;
    fn state_handle(&self, state_id: u64, expected_version: u64) -> AuthorResult<u64>;
    fn commit_state(
        &mut self,
        state_id: u64,
        expected_version: u64,
        next_handle: u64,
    ) -> AuthorResult<u64>;
    fn commit_state_group(
        &mut self,
        updates: &[(u64, u64, u64)],
        optional_output: Option<u64>,
    ) -> AuthorResult<Vec<u64>>;
    fn abort_state(&mut self, state_id: u64, tentative_handles: &[u64]);
    fn abort_state_group(&mut self, state_ids: &[u64], tentative_handles: &[u64]);
    fn drop_state(&mut self, state_id: u64);
    fn in_place_write_slice(
        &mut self,
        state_id: u64,
        expected_version: u64,
        update_handle: u64,
        axis_starts: &[usize],
    ) -> AuthorResult<Option<SliceUndoRegion>>;
    fn restore_undo_region(&mut self, undo: SliceUndoRegion) -> AuthorResult<()>;
    fn write_slice_unpublished(
        &mut self,
        dst_handle: u64,
        src_handle: u64,
        axis_starts: &[usize],
        max_unaliased_refs: usize,
    ) -> AuthorResult<()>;
    fn copy_device_bytes(
        &mut self,
        dst_handle: u64,
        dst_offset: usize,
        src_handle: u64,
        src_offset: usize,
        len_bytes: usize,
    ) -> AuthorResult<()>;
    fn reclaim_dropped_handles(&mut self);
    fn drop_queue(&self) -> Arc<Mutex<Vec<u64>>>;
    fn state_drop_queue(&self) -> Arc<Mutex<Vec<u64>>>;
    fn kv_drop_queue(&self) -> Arc<Mutex<Vec<u64>>>;
    fn create_kv_cache(&mut self, cfg: KvCacheConfig) -> AuthorResult<u64>;
    fn kv_cache_write_layer(
        &mut self,
        cache_id: u64,
        layer: usize,
        k_handle: u64,
        v_handle: u64,
    ) -> AuthorResult<KvTier>;
    fn kv_cache_append_layer(
        &mut self,
        cache_id: u64,
        layer: usize,
        k_handle: u64,
        v_handle: u64,
        seq_axis: usize,
    ) -> AuthorResult<KvTier>;
    fn kv_cache_prefetch_layer(&mut self, cache_id: u64, layer: usize) -> AuthorResult<()>;
    fn kv_cache_read_layer(
        &mut self,
        cache_id: u64,
        layer: usize,
    ) -> AuthorResult<(HandleRecord, HandleRecord)>;
    fn kv_cache_clear_layer(&mut self, cache_id: u64, layer: usize) -> AuthorResult<()>;
    fn kv_cache_clear(&mut self, cache_id: u64) -> AuthorResult<()>;
    fn kv_cache_layer_info(
        &self,
        cache_id: u64,
        layer: usize,
    ) -> AuthorResult<Option<KvLayerInfo>>;
    fn kv_cache_stats(&self, cache_id: u64) -> AuthorResult<KvCacheStats>;
    fn destroy_kv_cache(&mut self, cache_id: u64);
    fn reusable_weight_context(&mut self) -> (u64, u64, [u8; 32]);
    fn lookup_reusable_handles(
        &mut self,
        key: &ReusableResultKey,
    ) -> AuthorResult<Option<Vec<HandleRecord>>>;
    fn reusable_commit_queue(&self) -> Option<Arc<Mutex<Vec<(ReusableResultKey, Vec<u64>)>>>>;
    fn flush_reusable_commits(&mut self);
    fn encode_text_role(
        &mut self,
        role: &str,
        spec: &TextEncode<'_>,
    ) -> AuthorResult<EncodedHostOutput>;
    fn encode_texts_role(
        &mut self,
        role: &str,
        specs: &[TextEncode<'_>],
    ) -> AuthorResult<Vec<EncodedHostOutput>>;
    fn slot_config_json(&self, role: &str) -> AuthorResult<serde_json::Value>;
    fn slot_configs_map(&self) -> Option<Cow<'_, BTreeMap<String, serde_json::Value>>>;
    fn has_text_encoder_role(&self, role: &str) -> bool;
    fn weights_revision(&self) -> (u64, u64);
    fn llm_prefix_lookup(
        &mut self,
        query: &LlmPrefixQuery,
    ) -> AuthorResult<Option<(usize, ModelState<HandleRecord>)>>;
    fn llm_prefix_store(
        &mut self,
        prefixes: Vec<(CachedPrefixEntry, ModelState<u64>)>,
    ) -> AuthorResult<()>;
    fn record_llm_stat(&mut self, event: LlmStatEvent);
    fn should_capture_prefill_logits(&self) -> bool;
    fn record_prefill_logits(&mut self, logits: Vec<f32>);
    fn slot_tokenizer(&self, role: &str) -> AuthorResult<Tokenizer>;
    fn has_role(&self, role: &str) -> bool;
    fn role_adapter_names(&self, role: &str) -> AuthorResult<Vec<String>>;
    fn artifact_store(&self) -> AuthorResult<Arc<Mutex<ArtifactStore>>>;
    fn on_stage(&mut self, stage: &str);
    fn on_progress(&mut self, step: usize, total: usize, message: &str);
    /// A step of a loop that can pause after it: the only steps a machine's scheduler counts, so the loop says it, not its author.
    fn on_step(&mut self, step: usize, total: usize, message: &str);
    /// See [`Request::count`].
    fn on_count(&mut self, done: usize, total: usize, unit: &str);
    fn maybe_yield_step(&mut self, step_idx: usize, total_steps: usize) -> AuthorResult<bool>;
    fn yield_gate(&self) -> Option<Arc<StepYieldGate>>;
    /// Optional host checkpoint bytes loaded from `Invoke.resume_checkpoint` (`cr-497`).
    fn resume_checkpoint(&self) -> Option<Arc<[u8]>>;
    /// Lock-free check whether a clean step-boundary pause was requested (`cr-497`).
    fn is_clean_yield_requested(&self) -> bool;
    fn preview_available(&self) -> bool;
    fn emit_preview(&mut self, artifact: &dyn Artifact) -> AuthorResult<()>;
    fn tap_enabled(&self) -> bool;
    fn emit_tap(&mut self, name: &str, tensor: &HostTensor) -> AuthorResult<()>;
    fn dense_attention(&self) -> DenseAttention;
    fn inference_profile(&self) -> crate::adapter::InferenceProfile;
    fn request_loras(&self) -> AuthorResult<Vec<(String, crate::author::AdapterOverlay)>>;
    fn swap_request_loras(
        &mut self,
        stack: Vec<(String, crate::author::AdapterOverlay)>,
    ) -> AuthorResult<Vec<(String, crate::author::AdapterOverlay)>>;
    fn set_output_meta(&mut self, key: &str, value: serde_json::Value);
    fn push_warning(&mut self, warning: serde_json::Value);
    fn record_encoded_video_meta(
        &mut self,
        video_meta: BTreeMap<String, serde_json::Value>,
        output_meta: BTreeMap<String, serde_json::Value>,
        model_override: Option<String>,
        sidecars: Vec<SidecarArtifactSpec>,
    );
    fn emit_tap_f32(&mut self, name: &str, step: Option<usize>, shape: Vec<usize>, values: &[f32]);
    fn resolve_attention_policy(
        &self,
        query: AttentionPolicyRequest,
    ) -> AuthorResult<crate::adapter::AttentionPolicy>;
    fn memory_phase(&mut self, phase: MemoryPhase) -> MemorySnapshot;
    fn work_dir(&self) -> Option<PathBuf>;
    fn host_resource_any(&self, key: &str) -> Option<Arc<dyn Any + Send + Sync>>;
    fn ulysses_broadcast_bytes(&mut self, rank0_payload: Option<&[u8]>) -> AuthorResult<Vec<u8>>;
    fn ulysses_gather_bytes_ragged(
        &mut self,
        local_payload: &[u8],
        rank_byte_counts: &[usize],
    ) -> AuthorResult<Option<Vec<u8>>>;
    fn ulysses_send_bytes(&mut self, dst_rank: usize, payload: &[u8]) -> AuthorResult<()>;
    fn ulysses_recv_bytes(&mut self, src_rank: usize, byte_len: usize) -> AuthorResult<Vec<u8>>;
}

/// Host-supplied lifetime-branded request capability (`cr-434` §4, `API-REVISION.md` A4–A19).
///
/// Ordinary model code receives `&mut Request<'_>` and NEVER constructs a session or accesses
/// `Engine`, `CudaExecBackend`, or `HardwareBudget`.
pub struct Request<'r> {
    host: SharedHost<'r>,
    request_id: u64,
    request_nonce: u64,
    drop_queue: Arc<Mutex<Vec<u64>>>,
    state_drop_queue: Arc<Mutex<Vec<u64>>>,
    resume_checkpoint: Option<Arc<[u8]>>,
    _brand: Brand<'r>,
}

/// Cooperative single-worker request pool sharing ONE [`SessionRequestHost`] (`AuthorSession`,
/// pinned weight table, shared VRAM budget, and `LlmPrefixCache`) across multiple concurrently
/// polled [`Request<'r>`] entrypoint tasks with ZERO `unsafe` and ZERO request-wide mutex.
pub struct RequestPool<'r> {
    host: SharedHost<'r>,
}

impl<'r> RequestPool<'r> {
    /// Mint a fresh lifetime-branded [`Request<'r>`] bound to this worker's shared host with a
    /// unique `request_nonce`.
    pub fn mint_request(&self, request_id: u64) -> Request<'r> {
        let request_nonce = NEXT_REQUEST_NONCE.fetch_add(1, Ordering::Relaxed);
        let (drop_queue, state_drop_queue, resume_checkpoint) = {
            let h = self.host.borrow();
            (h.drop_queue(), h.state_drop_queue(), h.resume_checkpoint())
        };
        Request {
            host: Rc::clone(&self.host),
            request_id,
            request_nonce,
            drop_queue,
            state_drop_queue,
            resume_checkpoint,
            _brand: PhantomData,
        }
    }

    /// Atomically swap all per-lane state with the shared host in O(1) without cloning.
    pub fn swap_lane(&self, lane: &mut LaneState) {
        self.host.borrow_mut().swap_lane(lane);
    }

    /// Snapshot `(pinned_bytes_uploaded_total, pinned_weights_evicted_total,
    /// resident_pinned_bytes, cuda_graph_captures, cuda_graph_replays)` from the host backend.
    pub fn backend_residency_counters(&self) -> (u64, u64, u64, u64, u64) {
        self.host.borrow().backend_residency_counters()
    }

    /// Whether the state of all running chats stayed on the device beside the last LM step.
    pub fn running_chats_fit(&self) -> bool {
        self.host.borrow().running_chats_fit()
    }

    /// Evict cached reusable LLM prefixes (and matching queued commits) scoped to `project`.
    pub fn forget_llm_prefix_scope(&self, project: &str) -> usize {
        self.host.borrow_mut().forget_llm_prefix_scope(project)
    }

    /// Drain queued dropped tensors, states, and KV caches after flushing pending reusable commits.
    pub fn reclaim_dropped_handles(&self) {
        self.host.borrow_mut().reclaim_dropped_handles();
    }
}

/// Run a cooperative worker-driven multi-request loop sharing ONE [`SessionRequestHost`] across
/// concurrently interleaved [`Request<'r>`] tasks (`DESIGN.md` / `LLM-REVIEW.md`).
pub fn with_request_pool<'h, 'a, R, F>(host: &'h mut SessionRequestHost<'a>, f: F) -> R
where
    F: for<'r> FnOnce(&RequestPool<'r>) -> R,
{
    let host: &'h mut (dyn RequestHost + 'h) = host;
    let pool = RequestPool {
        host: Rc::new(RefCell::new(host)),
    };
    let out = f(&pool);
    pool.host.borrow_mut().flush_reusable_commits();
    out
}

/// Canonical higher-ranked host constructor binding a [`SessionRequestHost`] to a fresh generative
/// [`Request<'r>`] brand (`review-5400-author.md` S12 — NEVER exported in `strassen::prelude`).
pub fn with_request<'h, 'a, R, F>(host: &'h mut SessionRequestHost<'a>, f: F) -> R
where
    F: for<'r> FnOnce(&mut Request<'r>) -> R,
{
    let host: &'h mut (dyn RequestHost + 'h) = host;
    let request_id = host.request_id();
    let request_nonce = NEXT_REQUEST_NONCE.fetch_add(1, Ordering::Relaxed);
    let drop_queue = host.drop_queue();
    let state_drop_queue = host.state_drop_queue();
    let resume_checkpoint = host.resume_checkpoint();
    let mut req = Request {
        host: Rc::new(RefCell::new(host)),
        request_id,
        request_nonce,
        drop_queue,
        state_drop_queue,
        resume_checkpoint,
        _brand: PhantomData,
    };
    let out = f(&mut req);
    req.host.borrow_mut().flush_reusable_commits();
    out
}

struct SampleRecordedCase {
    graph: OpGraph,
    facts: StepFactReads,
    auto_i64_inputs: BTreeMap<ValId, i64>,
    matched_index: Option<usize>,
    matched_regime: Option<u32>,
    matched_stream_active: Option<u64>,
    matched_guided: Option<bool>,
    matched_terminal: Option<bool>,
    matched_zero_init: Option<bool>,
    matched_apg_first: Option<bool>,
}

impl SampleRecordedCase {
    fn matches(&self, step: &StepInfo, guided: bool, is_terminal: bool, apg_first: bool) -> bool {
        if let Some(idx) = self.matched_index
            && idx != step.index()
        {
            return false;
        }
        if let Some(regime) = self.matched_regime
            && regime != step.regime()
        {
            return false;
        }
        if let Some(active) = self.matched_stream_active
            && (step.stream_active_mask() & self.facts.read_stream_active_mask) != active
        {
            return false;
        }
        if let Some(g) = self.matched_guided
            && g != guided
        {
            return false;
        }
        if let Some(term) = self.matched_terminal
            && term != is_terminal
        {
            return false;
        }
        if let Some(zi_steps) = self.facts.read_zero_init
            && let Some(zi_val) = self.matched_zero_init
        {
            let cur_zi = step.index() < (zi_steps as usize);
            if cur_zi != zi_val {
                return false;
            }
        }
        if let Some(first) = self.matched_apg_first
            && first != apg_first
        {
            return false;
        }
        true
    }
}

/// A one-call opt-in to cross-request lookup and publication (`cr-442`).
///
/// Selecting reuse before submission keeps independent `compute`/`compute_many` stages eager
/// and guarantees unmarked calls (including native `encode_text`) never hit or publish shared
/// cross-request cache entries.
#[must_use]
pub struct Reusable<'a, 'r>(&'a mut Request<'r>);

impl<'r> Reusable<'_, 'r> {
    pub fn compute<I, F>(self, inputs: &I, f: F) -> Pending<'r, Tensor<'r>>
    where
        I: Bindings<'r>,
        F: for<'g> FnOnce(&Ops<'g>, I::Values<'g>) -> AuthorResult<Value<'g>>,
    {
        self.0.submit_one(inputs, f, true)
    }

    pub fn compute_many<I, F>(self, inputs: &I, f: F) -> Pending<'r, Vec<Tensor<'r>>>
    where
        I: Bindings<'r>,
        F: for<'g> FnOnce(&Ops<'g>, I::Values<'g>) -> AuthorResult<Vec<Value<'g>>>,
    {
        Pending::ready(self.0.submit_many("Request::compute_many", inputs, f, true))
    }

    pub fn encode_text(self, role: &str, spec: &TextEncode<'_>) -> Pending<'r, Encoded<'r>> {
        self.0.submit_text(role, spec, true)
    }
}

/// Structured broadcast payload combining small JSON metadata `M`, validated [`HostTensor`]s
/// (preserving exact [`TensorDesc`] shape/dtype/layout), and optional raw byte blobs (e.g. `f64`
/// coordinate tables that have no [`DType`] variant).
#[derive(Debug, Clone)]
pub struct DistributedPlan<M> {
    pub meta: M,
    pub tensors: Vec<HostTensor>,
    pub blobs: Vec<Vec<u8>>,
}

impl<M> DistributedPlan<M> {
    #[inline]
    pub fn new(meta: M) -> Self {
        Self { meta, tensors: Vec::new(), blobs: Vec::new() }
    }

    #[inline]
    pub fn with_tensor(mut self, tensor: HostTensor) -> Self {
        self.tensors.push(tensor);
        self
    }

    #[inline]
    pub fn with_blob(mut self, blob: Vec<u8>) -> Self {
        self.blobs.push(blob);
        self
    }
}

/// Rank-0 preparation outcome in [`Distributed::leader_prepare_then_run`].
#[derive(Debug)]
pub enum LeaderPrep<M, L, Early = ()> {
    /// Broadcast `plan` to all ranks and execute the shared `run` path (`leader_local` stays on
    /// rank 0).
    Proceed { plan: DistributedPlan<M>, leader_local: L },
    /// Short-circuit cleanly (e.g. passthrough upscale): broadcasts a skip sentinel so followers
    /// exit immediately with [`DistributedRun::FollowerDone`]; rank 0 receives
    /// [`DistributedRun::Leader`]`(early)`.
    ShortCircuit(Early),
}

/// Outcome of [`Distributed::leader_prepare_then_run`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DistributedRun<Out> {
    Leader(Out),
    FollowerDone,
}

#[derive(Serialize, Deserialize)]
struct DistributedPlanWireHeader<M> {
    meta: M,
    tensor_descs: Vec<TensorDesc>,
    blob_count: usize,
}

#[derive(Serialize, Deserialize)]
enum LeaderPrepWire<M> {
    Proceed(M),
    ShortCircuit,
    LeaderPaused { next_step: usize, total_steps: usize },
    LeaderFailed(String),
}

#[inline]
fn dist_err(op: &str, detail: impl Into<String>) -> AuthorError {
    AuthorError::InvalidOp { op: format!("Distributed::{op}"), detail: detail.into() }
}

fn encode_distributed_plan<M: Serialize>(plan: &DistributedPlan<M>) -> AuthorResult<Vec<u8>> {
    let header = DistributedPlanWireHeader {
        meta: &plan.meta,
        tensor_descs: plan.tensors.iter().map(|t| t.desc().clone()).collect(),
        blob_count: plan.blobs.len(),
    };
    let header_json = serde_json::to_vec(&header)
        .map_err(|e| dist_err("broadcast_plan", format!("serialize plan header: {e}")))?;
    let header_len = u32::try_from(header_json.len())
        .map_err(|_| dist_err("broadcast_plan", format!("plan header {} B > u32::MAX", header_json.len())))?;

    let mut total_len = 4usize.checked_add(header_json.len())
        .ok_or_else(|| dist_err("broadcast_plan", "plan wire length overflow"))?;
    for slice_len in plan.tensors.iter().map(|t| t.bytes().len()).chain(plan.blobs.iter().map(Vec::len)) {
        total_len = total_len.checked_add(8).and_then(|n| n.checked_add(slice_len))
            .ok_or_else(|| dist_err("broadcast_plan", "plan wire length overflow"))?;
    }

    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&header_len.to_le_bytes());
    out.extend_from_slice(&header_json);
    for bytes in plan.tensors.iter().map(HostTensor::bytes).chain(plan.blobs.iter().map(Vec::as_slice)) {
        out.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(bytes);
    }
    Ok(out)
}

fn decode_distributed_plan<M: DeserializeOwned>(raw: &[u8]) -> AuthorResult<DistributedPlan<M>> {
    let take = |pos: &mut usize, len: usize| -> AuthorResult<&[u8]> {
        let end = pos.checked_add(len).filter(|&e| e <= raw.len()).ok_or_else(|| {
            dist_err("broadcast_plan", format!("truncated packet at {} (need {len} B, total {} B)", *pos, raw.len()))
        })?;
        let slice = &raw[*pos..end];
        *pos = end;
        Ok(slice)
    };
    let take_prefixed = |pos: &mut usize| -> AuthorResult<&[u8]> {
        let len_u64 = u64::from_le_bytes(take(pos, 8)?.try_into().expect("8 B len"));
        let len = usize::try_from(len_u64)
            .map_err(|_| dist_err("broadcast_plan", "payload length exceeds usize"))?;
        take(pos, len)
    };

    let mut pos = 0usize;
    let hdr_len = u32::from_le_bytes(take(&mut pos, 4)?.try_into().expect("4 B hdr len")) as usize;
    let header: DistributedPlanWireHeader<M> = serde_json::from_slice(take(&mut pos, hdr_len)?)
        .map_err(|e| dist_err("broadcast_plan", format!("deserialize plan header: {e}")))?;

    let max_items = (raw.len() - pos) / 8;
    if header.tensor_descs.len().checked_add(header.blob_count).is_none_or(|n| n > max_items) {
        return Err(dist_err(
            "broadcast_plan",
            format!(
                "header declares {} tensor(s) + {} blob(s) exceeding remaining {} B",
                header.tensor_descs.len(),
                header.blob_count,
                raw.len() - pos
            ),
        ));
    }

    let mut tensors = Vec::with_capacity(header.tensor_descs.len());
    for desc in header.tensor_descs {
        tensors.push(HostTensor::from_raw(desc, take_prefixed(&mut pos)?.to_vec())?);
    }
    let mut blobs = Vec::with_capacity(header.blob_count);
    for _ in 0..header.blob_count {
        blobs.push(take_prefixed(&mut pos)?.to_vec());
    }
    if pos != raw.len() {
        return Err(dist_err("broadcast_plan", format!("{} unexpected trailing byte(s)", raw.len() - pos)));
    }
    Ok(DistributedPlan { meta: header.meta, tensors, blobs })
}

/// Request-scoped distributed sequence-parallel handle returned by [`Request::distributed`].
#[must_use]
pub struct Distributed<'a, 'r>(&'a mut Request<'r>);

impl<'r> Distributed<'_, 'r> {
    /// Active Ulysses distributed rank configuration (`world_size == 1` on single GPU).
    #[inline]
    pub fn rank(&self) -> UlyssesRankConfig {
        self.0.host.borrow().ulysses_rank()
    }

    #[inline]
    pub fn is_distributed(&self) -> bool {
        self.rank().is_distributed()
    }

    #[inline]
    pub fn is_leader(&self) -> bool {
        self.rank().rank == 0
    }

    #[inline]
    pub fn is_follower(&self) -> bool {
        self.is_distributed() && self.rank().rank > 0
    }

    /// Broadcast an opaque host byte packet from rank 0 to all Ulysses ranks.
    pub fn broadcast_bytes(&mut self, rank0_payload: Option<&[u8]>) -> AuthorResult<Vec<u8>> {
        self.0.check_cancelled()?;
        self.0.host.borrow_mut().ulysses_broadcast_bytes(rank0_payload)
    }

    /// Gather ragged host byte slices from all Ulysses ranks onto rank 0.
    pub fn gather_bytes_ragged(
        &mut self,
        local_payload: &[u8],
        rank_byte_counts: &[usize],
    ) -> AuthorResult<Option<Vec<u8>>> {
        self.0.check_cancelled()?;
        self.0.host.borrow_mut().ulysses_gather_bytes_ragged(local_payload, rank_byte_counts)
    }

    /// Gather ragged per-rank `f32` row shards planned by [`UlyssesRowShardPlan`] onto rank 0.
    ///
    /// - Validates plan geometry, checked byte products, and local shard length on every rank and
    ///   confirms cross-rank agreement before advancing to the payload gather collective so a
    ///   single-rank validation failure never deadlocks peer ranks.
    /// - Empty ranks (`plan.local_row_count == 0`) must supply an empty `local_rows` slice and
    ///   transmit `0` bytes.
    /// - Single-GPU (`world_size <= 1`): zero collectives (`Ok(Some(full_rows))`).
    /// - Distributed (`world_size > 1`): `Ok(Some(full_rows))` on rank 0, `Ok(None)` on followers.
    pub fn gather_row_shards_f32(
        &mut self,
        plan: &UlyssesRowShardPlan,
        local_rows: &[f32],
        total_rows: usize,
        cols: usize,
    ) -> AuthorResult<Option<Vec<f32>>> {
        self.0.check_cancelled()?;
        let rank_cfg = self.rank();
        let local_validated: AuthorResult<(Vec<usize>, usize)> = (|| {
            if plan.rank_cfg != rank_cfg {
                return Err(dist_err(
                    "gather_row_shards_f32",
                    format!(
                        "plan rank_cfg {:?} disagrees with active distributed rank {:?}",
                        plan.rank_cfg, rank_cfg
                    ),
                ));
            }
            let (rank_byte_counts, expected_total_bytes) =
                plan.checked_rank_byte_counts(total_rows, cols)?;
            let expected_local_elems = plan.local_row_count.checked_mul(cols).ok_or_else(|| {
                AuthorError::Plan(crate::exec::kernels::PlanError::ArithmeticOverflow {
                    context: "gather_row_shards_f32 local_row_count * cols".into(),
                })
            })?;
            if local_rows.len() != expected_local_elems {
                return Err(dist_err(
                    "gather_row_shards_f32",
                    format!(
                        "rank {} local shard len {} != expected {} ({} rows * {} cols)",
                        rank_cfg.rank,
                        local_rows.len(),
                        expected_local_elems,
                        plan.local_row_count,
                        cols
                    ),
                ));
            }
            Ok((rank_byte_counts, expected_total_bytes))
        })();

        if !rank_cfg.is_distributed() {
            let _ = local_validated?;
            if total_rows == 0 || plan.local_runs.as_slice() == [(0, total_rows)] {
                return Ok(Some(local_rows.to_vec()));
            }
            let mut out = vec![0.0_f32; total_rows * cols];
            let mut cursor = 0usize;
            for &(start, len) in &plan.local_runs {
                let n = len * cols;
                out[start * cols..(start + len) * cols]
                    .copy_from_slice(&local_rows[cursor..cursor + n]);
                cursor += n;
            }
            return Ok(Some(out));
        }

        // All ranks confirm local validity and identical shard geometry before entering the
        // ragged payload collective.
        let mut preflight = [0u8; 33];
        if let Ok((ref rank_byte_counts, expected_total_bytes)) = local_validated {
            preflight[0] = 1;
            let mut h = Sha256::new();
            h.update(b"strassen.ulysses.row_shard_gather/1:");
            h.update(&(plan.global_seq as u64).to_le_bytes());
            h.update(&(total_rows as u64).to_le_bytes());
            h.update(&(cols as u64).to_le_bytes());
            h.update(&(expected_total_bytes as u64).to_le_bytes());
            h.update(&(rank_byte_counts.len() as u64).to_le_bytes());
            for &c in rank_byte_counts {
                h.update(&(c as u64).to_le_bytes());
            }
            for runs in &plan.all_rank_runs {
                h.update(&(runs.len() as u64).to_le_bytes());
                for &(start, len) in runs {
                    h.update(&(start as u64).to_le_bytes());
                    h.update(&(len as u64).to_le_bytes());
                }
            }
            preflight[1..].copy_from_slice(&h.finish());
        }
        let gathered_preflight =
            self.gather_bytes_ragged(&preflight, &vec![preflight.len(); rank_cfg.world_size])?;
        let agreed_byte = if rank_cfg.rank == 0 {
            let raw = gathered_preflight.as_deref().ok_or_else(|| {
                dist_err("gather_row_shards_f32", "rank 0 preflight gather returned None")
            })?;
            let expected_len = rank_cfg.world_size * preflight.len();
            if raw.len() != expected_len {
                return Err(dist_err(
                    "gather_row_shards_f32",
                    format!("preflight gathered {} B != expected {} B", raw.len(), expected_len),
                ));
            }
            let first_digest = &raw[1..preflight.len()];
            let all_ok_and_same = raw
                .chunks_exact(preflight.len())
                .all(|pkt| pkt[0] == 1 && &pkt[1..] == first_digest);
            Some([u8::from(all_ok_and_same)])
        } else {
            None
        };
        let agreed = self.broadcast_bytes(agreed_byte.as_ref().map(|b| b.as_slice()))?;
        if agreed.len() != 1 {
            return Err(dist_err(
                "gather_row_shards_f32",
                format!("preflight agreement broadcast len {} != 1", agreed.len()),
            ));
        }
        let (rank_byte_counts, expected_total_bytes) = match (local_validated, agreed[0] != 0) {
            (Ok(v), true) => v,
            (Err(local_err), _) => return Err(local_err),
            (Ok(_), false) => {
                return Err(dist_err(
                    "gather_row_shards_f32",
                    "peer rank failed row-shard validation or disagreed on shard plan before gather",
                ));
            }
        };

        let mut local_bytes = Vec::with_capacity(rank_byte_counts[rank_cfg.rank]);
        for &f in local_rows {
            local_bytes.extend_from_slice(&f.to_le_bytes());
        }
        let gathered = self.gather_bytes_ragged(&local_bytes, &rank_byte_counts)?;
        if rank_cfg.rank == 0 {
            let raw = gathered.as_deref().ok_or_else(|| {
                dist_err("gather_row_shards_f32", "rank 0 gather_bytes_ragged returned None")
            })?;
            if raw.len() != expected_total_bytes {
                return Err(dist_err(
                    "gather_row_shards_f32",
                    format!(
                        "rank 0 gathered {} B != expected {} B",
                        raw.len(),
                        expected_total_bytes
                    ),
                ));
            }
            let full = scatter_rank_shards_f32(raw, &plan.all_rank_runs, total_rows, cols)?;
            Ok(Some(full))
        } else {
            Ok(None)
        }
    }

    /// Logical AND of a per-rank boolean capability/readiness flag across the gang.
    /// Single-GPU (`world_size <= 1`): returns `local_ready` with zero collectives.
    pub fn all_true(&mut self, local_ready: bool) -> AuthorResult<bool> {
        self.0.check_cancelled()?;
        let rank_cfg = self.rank();
        if !rank_cfg.is_distributed() {
            return Ok(local_ready);
        }
        let gathered = self.gather_bytes_ragged(&[u8::from(local_ready)], &vec![1usize; rank_cfg.world_size])?;
        let agreed = if rank_cfg.rank == 0 {
            let flags = gathered.as_deref()
                .ok_or_else(|| dist_err("all_true", "rank 0 gather returned None"))?;
            if flags.len() != rank_cfg.world_size {
                return Err(dist_err("all_true", format!("gathered {} flag(s) != {}", flags.len(), rank_cfg.world_size)));
            }
            Some([u8::from(flags.iter().all(|&b| b != 0))])
        } else {
            None
        };
        let bcast = self.broadcast_bytes(agreed.as_ref().map(|b| b.as_slice()))?;
        if bcast.len() != 1 {
            return Err(dist_err("all_true", format!("broadcast readiness len {} != 1", bcast.len())));
        }
        Ok(bcast[0] != 0)
    }

    /// Broadcast validated [`HostTensor`]s from rank 0 to all ranks in one collective packet.
    /// Single-GPU (`world_size <= 1`): returns `rank0_tensors` by move with zero copy.
    pub fn broadcast_tensors(&mut self, rank0_tensors: Option<Vec<HostTensor>>) -> AuthorResult<Vec<HostTensor>> {
        self.0.check_cancelled()?;
        let rank_cfg = self.rank();
        if !rank_cfg.is_distributed() {
            return rank0_tensors.ok_or_else(|| dist_err("broadcast_tensors", "rank 0 must supply tensors"));
        }
        let plan = if rank_cfg.rank == 0 {
            let tensors = rank0_tensors.ok_or_else(|| dist_err("broadcast_tensors", "rank 0 must supply tensors"))?;
            Some(DistributedPlan { meta: (), tensors, blobs: Vec::new() })
        } else {
            None
        };
        Ok(self.broadcast_plan(plan)?.tensors)
    }

    /// Broadcast a [`DistributedPlan<M>`] (JSON meta + validated [`HostTensor`]s + raw blobs) in
    /// one single [`Self::broadcast_bytes`] collective.
    /// Single-GPU (`world_size <= 1`): zero serialization and zero copy.
    pub fn broadcast_plan<M: Serialize + DeserializeOwned>(
        &mut self,
        rank0_plan: Option<DistributedPlan<M>>,
    ) -> AuthorResult<DistributedPlan<M>> {
        self.0.check_cancelled()?;
        let rank_cfg = self.rank();
        if !rank_cfg.is_distributed() {
            return rank0_plan.ok_or_else(|| dist_err("broadcast_plan", "rank 0 must supply a plan"));
        }
        if rank_cfg.rank == 0 {
            let plan = rank0_plan.ok_or_else(|| dist_err("broadcast_plan", "rank 0 must supply a plan"))?;
            let encoded = encode_distributed_plan(&plan)?;
            let _ = self.broadcast_bytes(Some(&encoded))?;
            Ok(plan)
        } else {
            decode_distributed_plan(&self.broadcast_bytes(None)?)
        }
    }

    /// Broadcast one on-device [`Tensor<'r>`] from rank 0 to all ranks:
    /// - `world_size == 1`: returns `rank0_tensor` untouched on GPU (`0 B` D2H / `0 B` H2D).
    /// - `world_size > 1`: rank 0 reads back (optionally casting to `wire_dtype`, e.g. `Bf16`),
    ///   broadcasts via [`Self::broadcast_tensors`], and returns its original on-device
    ///   [`Tensor<'r>`] while followers import the received [`HostTensor`] onto their GPU.
    pub async fn broadcast_device_tensor(
        &mut self,
        rank0_tensor: Option<Tensor<'r>>,
        wire_dtype: Option<DType>,
    ) -> AuthorResult<Tensor<'r>> {
        self.0.check_cancelled()?;
        let rank_cfg = self.rank();
        if rank_cfg.rank == 0 || !rank_cfg.is_distributed() {
            let tensor = rank0_tensor
                .ok_or_else(|| dist_err("broadcast_device_tensor", "rank 0 must supply a tensor"))?;
            self.0.check_tensor("Distributed::broadcast_device_tensor", &tensor)?;
            if !rank_cfg.is_distributed() {
                return Ok(tensor);
            }
            let host = self.0.readback(&tensor).await?;
            let wire = match wire_dtype {
                Some(dt) if host.dtype() != dt => {
                    HostTensor::from_f32_as(&host.to_f32()?, host.shape().to_vec(), dt)?
                        .with_layout(host.layout())
                }
                _ => host,
            };
            let _ = self.broadcast_tensors(Some(vec![wire]))?;
            Ok(tensor)
        } else {
            let mut received = self.broadcast_tensors(None)?;
            if received.len() != 1 {
                return Err(dist_err("broadcast_device_tensor", format!("expected 1 tensor, got {}", received.len())));
            }
            self.0.import(received.pop().expect("len == 1")).await
        }
    }

    /// Unified rank-0-prepare -> broadcast -> all-rank-run orchestrator.
    ///
    /// - Only rank 0 invokes `prepare(req)`.
    /// - `LeaderPrep::ShortCircuit(early)` broadcasts a skip tag so followers exit cleanly without
    ///   entering `run`; `AuthorError::Paused` in `prepare` broadcasts `LeaderPaused` so followers
    ///   exit via `finish_paused(&[], next_step, total_steps)` without deadlocking NCCL; other
    ///   non-cancel leader `prepare` failures broadcast `LeaderFailed` so followers exit cleanly
    ///   with `AuthorError::Cancelled` (preserving rank 0's categorized error).
    /// - Cancellation (`AuthorError::Cancelled` / `ExecError::Cancelled` / `Error::Cancelled`)
    ///   propagates immediately with zero trailing NCCL calls.
    pub async fn leader_prepare_then_run<M, L, Out>(
        &mut self,
        prepare: impl AsyncFnOnce(&mut Request<'r>) -> AuthorResult<LeaderPrep<M, L, Out>>,
        run: impl AsyncFnOnce(&mut Request<'r>, DistributedPlan<M>, Option<L>) -> AuthorResult<Out>,
    ) -> AuthorResult<DistributedRun<Out>>
    where
        M: Serialize + DeserializeOwned,
    {
        self.0.check_cancelled()?;
        let rank_cfg = self.rank();
        if !rank_cfg.is_distributed() {
            return match prepare(&mut *self.0).await? {
                LeaderPrep::ShortCircuit(early) => Ok(DistributedRun::Leader(early)),
                LeaderPrep::Proceed { plan, leader_local } => {
                    Ok(DistributedRun::Leader(run(&mut *self.0, plan, Some(leader_local)).await?))
                }
            };
        }
        if rank_cfg.rank == 0 {
            match prepare(&mut *self.0).await {
                Ok(LeaderPrep::Proceed { plan, leader_local }) => {
                    let wire_plan = DistributedPlan {
                        meta: LeaderPrepWire::Proceed(plan.meta),
                        tensors: plan.tensors,
                        blobs: plan.blobs,
                    };
                    let encoded = match encode_distributed_plan(&wire_plan) {
                        Ok(bytes) => bytes,
                        Err(enc_err) => {
                            let _ = self.broadcast_plan(Some(DistributedPlan::new(
                                LeaderPrepWire::<M>::LeaderFailed(enc_err.to_string()),
                            )));
                            return Err(enc_err);
                        }
                    };
                    let _ = self.broadcast_bytes(Some(&encoded))?;
                    let LeaderPrepWire::Proceed(meta) = wire_plan.meta else { unreachable!() };
                    let plan = DistributedPlan { meta, tensors: wire_plan.tensors, blobs: wire_plan.blobs };
                    Ok(DistributedRun::Leader(run(&mut *self.0, plan, Some(leader_local)).await?))
                }
                Ok(LeaderPrep::ShortCircuit(early)) => {
                    let _ = self.broadcast_plan(Some(DistributedPlan::new(LeaderPrepWire::<M>::ShortCircuit)))?;
                    Ok(DistributedRun::Leader(early))
                }
                Err(
                    err @ (AuthorError::Cancelled
                    | AuthorError::Exec(crate::exec::ExecError::Cancelled)
                    | AuthorError::Strassen(crate::Error::Cancelled)),
                ) => Err(err),
                Err(err @ AuthorError::Paused { next_step, total_steps, .. }) => {
                    let _ = self.broadcast_plan(Some(DistributedPlan::new(
                        LeaderPrepWire::<M>::LeaderPaused { next_step, total_steps },
                    )));
                    Err(err)
                }
                Err(err) => {
                    let _ = self.broadcast_plan(Some(DistributedPlan::new(
                        LeaderPrepWire::<M>::LeaderFailed(err.to_string()),
                    )));
                    Err(err)
                }
            }
        } else {
            let received = self.broadcast_plan::<LeaderPrepWire<M>>(None)?;
            match received.meta {
                LeaderPrepWire::ShortCircuit => Ok(DistributedRun::FollowerDone),
                LeaderPrepWire::LeaderPaused { next_step, total_steps } => {
                    self.0.finish_paused(&[], next_step, total_steps)?;
                    Ok(DistributedRun::FollowerDone)
                }
                LeaderPrepWire::LeaderFailed(msg) => {
                    tracing::warn!(
                        rank = rank_cfg.rank,
                        "rank 0 preparation failed; exiting follower: {msg}"
                    );
                    Err(AuthorError::Cancelled)
                }
                LeaderPrepWire::Proceed(meta) => {
                    let plan = DistributedPlan { meta, tensors: received.tensors, blobs: received.blobs };
                    let _ = run(&mut *self.0, plan, None).await?;
                    Ok(DistributedRun::FollowerDone)
                }
            }
        }
    }

    /// Send host bytes directly to `dst_rank` via point-to-point `ncclSend` (chunked `<= 64 MiB`
    /// through reusable device + pinned host staging; zero non-participating rank sync).
    pub fn send_bytes(&mut self, dst_rank: usize, payload: &[u8]) -> AuthorResult<()> {
        self.0.check_cancelled()?;
        self.0.host.borrow_mut().ulysses_send_bytes(dst_rank, payload)
    }

    /// Receive `byte_len` host bytes directly from `src_rank` via point-to-point `ncclRecv`
    /// (chunked `<= 64 MiB` through reusable device + pinned host staging).
    pub fn recv_bytes(&mut self, src_rank: usize, byte_len: usize) -> AuthorResult<Vec<u8>> {
        self.0.check_cancelled()?;
        self.0
            .host
            .borrow_mut()
            .ulysses_recv_bytes(src_rank, byte_len)
    }
}

impl<'r> Request<'r> {
    /// Enable engine-owned cross-request result lookup & publication for ONE operation before
    /// submitting it (`cr-442`).
    pub fn reusable(&mut self) -> Reusable<'_, 'r> {
        Reusable(self)
    }
    #[inline]
    pub(crate) fn wrap_tensor_raw(
        request_id: u64,
        request_nonce: u64,
        drop_queue: &Arc<Mutex<Vec<u64>>>,
        (handle_id, backing_id, desc): HandleRecord,
        lineage_digest: Option<[u8; 32]>,
    ) -> Tensor<'r> {
        Tensor {
            request_id,
            request_nonce,
            handle_id,
            backing_id,
            lineage_digest,
            desc,
            drop_guard: Arc::new(TensorDropGuard {
                handle_id,
                drop_queue: Arc::clone(drop_queue),
            }),
            _brand: PhantomData,
        }
    }

    #[inline]
    fn wrap_tensor(&self, rec: HandleRecord, lineage_digest: Option<[u8; 32]>) -> Tensor<'r> {
        Self::wrap_tensor_raw(
            self.request_id,
            self.request_nonce,
            &self.drop_queue,
            rec,
            lineage_digest,
        )
    }

    fn check_tensor(&self, op: &str, t: &Tensor<'r>) -> AuthorResult<()> {
        if t.request_nonce != self.request_nonce || t.request_id != self.request_id {
            return Err(AuthorError::InvalidOp {
                op: op.into(),
                detail: "tensor handle belongs to a different request".into(),
            });
        }
        Ok(())
    }

    fn collect_bound_inputs<I: Bindings<'r>>(
        &self,
        op: &str,
        inputs: &I,
    ) -> AuthorResult<Vec<BoundInput<'r>>> {
        let mut items = Vec::new();
        inputs.collect_inputs(&mut items);
        for item in &items {
            if let BoundInput::Tensor(t) = item {
                self.check_tensor(op, t)?;
            }
        }
        Ok(items)
    }

    fn collect_owned_tensors<S: Bindings<'r>>(
        &self,
        op: &str,
        state_val: &S,
    ) -> AuthorResult<Vec<Tensor<'r>>> {
        let items = self.collect_bound_inputs(op, state_val)?;
        let mut tensors = Vec::with_capacity(items.len());
        for item in items {
            match item {
                BoundInput::Tensor(t) => tensors.push(t),
                BoundInput::ScalarF32(_) | BoundInput::ScalarI64(_) | BoundInput::TokensI32(_) => {
                    return Err(AuthorError::InvalidOp {
                        op: op.into(),
                        detail: "State requires owned Tensor bindings, not scalar or token data"
                            .into(),
                    });
                }
            }
        }
        Ok(tensors)
    }

    fn import_encoded_host_output(
        &mut self,
        output: EncodedHostOutput,
    ) -> AuthorResult<Encoded<'r>> {
        let cond_digest = output.meta.conditioning_digest;
        let hidden_lin = lineage_for_host_tensor(
            "encoded.hidden",
            &output.hidden,
            Some(cond_digest.as_slice()),
        );
        let hidden_rec = self.host.borrow_mut().import_host_tensor(output.hidden)?;
        let hidden = self.wrap_tensor(hidden_rec, Some(hidden_lin));
        let mut layers = Vec::with_capacity(output.layers.len());
        for (idx, layer) in output.layers.into_iter().enumerate() {
            let tag = format!("encoded.layer.{idx}");
            let layer_lin =
                lineage_for_host_tensor(&tag, &layer, Some(cond_digest.as_slice()));
            let layer_rec = self.host.borrow_mut().import_host_tensor(layer)?;
            layers.push(self.wrap_tensor(layer_rec, Some(layer_lin)));
        }
        let mask = match output.mask {
            Some(m) => {
                let lin = lineage_for_host_tensor(
                    "encoded.mask",
                    &m,
                    Some(cond_digest.as_slice()),
                );
                let rec = self.host.borrow_mut().import_host_tensor(m)?;
                Some(self.wrap_tensor(rec, Some(lin)))
            }
            None => None,
        };
        let pooled = match output.pooled {
            Some(p) => {
                let lin = lineage_for_host_tensor(
                    "encoded.pooled",
                    &p,
                    Some(cond_digest.as_slice()),
                );
                let rec = self.host.borrow_mut().import_host_tensor(p)?;
                Some(self.wrap_tensor(rec, Some(lin)))
            }
            None => None,
        };
        Ok(Encoded {
            hidden,
            layers,
            mask,
            pooled,
            meta: output.meta,
        })
    }

    fn bound_input_desc(item: &BoundInput<'r>) -> TensorDesc {
        match item {
            BoundInput::Tensor(t) => t.desc.clone(),
            BoundInput::ScalarF32(_) => TensorDesc::contiguous(Vec::new(), DType::F32),
            BoundInput::ScalarI64(_) => TensorDesc::contiguous(Vec::new(), DType::I64),
            BoundInput::TokensI32(ids) => TensorDesc::contiguous(vec![ids.len()], DType::I32),
        }
    }

    fn materialize_bound_handles(
        &mut self,
        items: &[BoundInput<'r>],
    ) -> AuthorResult<(Vec<u64>, Vec<u64>)> {
        materialize_bound_handles_raw(&self.host, items)
    }

    fn materialize_dynamic_inputs(
        &mut self,
        dynamic: &[ResolvedDynamicInput],
        handles: &mut Vec<u64>,
        ephemeral: &mut Vec<u64>,
    ) -> AuthorResult<()> {
        materialize_dynamic_inputs_raw(&self.host, dynamic, handles, ephemeral)
    }

    fn release_ephemeral(&mut self, ephemeral: &[u64]) {
        release_ephemeral_raw(&self.host, ephemeral);
    }

    /// Request-scoped dense attention for the recorded network.
    #[inline]
    pub fn dense_attention(&self) -> DenseAttention {
        self.host.borrow().dense_attention()
    }

    /// Active [`crate::adapter::InferenceProfile`] (`Exact`, `Quality`, `Fast`, `Aggressive`)
    /// configured on this request.
    #[inline]
    pub fn inference_profile(&self) -> crate::adapter::InferenceProfile {
        self.host.borrow().inference_profile()
    }

    /// Wait for previously enqueued device compute work (such as async CUDA Graph replays) to
    /// complete before measuring elapsed stage time, emitting step progress, or checking
    /// step-boundary pause/yield gates (`cr-497`, `cr-612`). No-op on CPU hosts.
    pub fn sync_compute(&mut self) -> AuthorResult<()> {
        self.check_cancelled()?;
        self.host.borrow_mut().sync_compute()
    }

    /// Query the encoded device byte footprint of weight `key` in `slot` (or the request's
    /// default weight slot when `slot` is `None`), returning `None` if absent.
    pub fn weight_bytes(&self, slot: Option<&str>, key: &str) -> Option<u64> {
        let h = self.host.borrow();
        let resolved_slot = slot.unwrap_or_else(|| h.default_weight_slot());
        h.weight_resolver()
            .resolve(resolved_slot, key)
            .ok()
            .map(|meta| meta.bytes)
    }

    /// Attach structured JSON output metadata to the active request receipt.
    pub fn set_output_meta(&mut self, key: impl AsRef<str>, value: serde_json::Value) {
        self.host.borrow_mut().set_output_meta(key.as_ref(), value);
    }

    /// Tells the person, in the run's record, what went otherwise than asked with `field`. The run goes on.
    pub fn warn(&mut self, field: &str, reason: impl Into<String>) {
        self.host.borrow_mut().push_warning(serde_json::json!({
            "field": field, "kind": "warn", "requested": "", "applied": "", "reason": reason.into(), "source": "handler",
        }));
    }

    /// Emit a complete pre-encoded container video (bytes, video/output receipt metadata, optional
    /// model override, and companion sidecars) in one atomic host call.
    pub fn emit_encoded_video(&mut self, output: EncodedVideoOutput) -> AuthorResult<Video> {
        self.check_cancelled()?;
        let video = {
            let store_arc = self.host.borrow().artifact_store()?;
            let mut store = store_arc.lock().unwrap_or_else(|e| e.into_inner());
            store.register_encoded_video(
                output.bytes,
                output.media_type,
                output.width,
                output.height,
                output.fps,
                output.frame_count,
                output.has_audio,
            )?
        };
        self.host.borrow_mut().record_encoded_video_meta(
            output.video_meta,
            output.output_meta,
            output.model_override,
            output.sidecars,
        );
        Ok(video)
    }

    /// Stage an in-memory multimodal host reference (`HostImage`, RGB8 video frames, or audio
    /// placeholder) into the host artifact store for [`Self::encode_text`].
    pub fn stage_media(&mut self, media: HostMedia) -> AuthorResult<crate::author::Media> {
        self.check_cancelled()?;
        let store_arc = self.host.borrow().artifact_store()?;
        let mut store = store_arc.lock().unwrap_or_else(|e| e.into_inner());
        match media {
            HostMedia::Image(img) => store.register_raw_image(img).map(crate::author::Media::Image),
            HostMedia::VideoRgb8 {
                width,
                height,
                source_fps,
                sample_fps,
                frames,
                frame_times,
                has_audio,
            } => {
                let video = store.register_video_rgb8_frames(
                    width, height, source_fps, frames, has_audio,
                )?;
                Ok(crate::author::Media::Video {
                    video,
                    fps: sample_fps,
                    frame_times,
                })
            }
            HostMedia::AudioPlaceholder {
                sample_rate,
                channels,
            } => store
                .register_audio_placeholder(sample_rate, channels)
                .map(crate::author::Media::Audio),
        }
    }

    /// Resolve the host-validated [`crate::adapter::AttentionPolicy`] for `query` using the host's
    /// active GPU `SmArch`, request [`crate::adapter::InferenceProfile`], and optional explicit
    /// backend pin.
    pub fn attention_policy(
        &self,
        query: AttentionPolicyRequest,
    ) -> AuthorResult<crate::adapter::AttentionPolicy> {
        self.host.borrow().resolve_attention_policy(query)
    }

    /// Transition or inspect the host's execution memory phase (ephemeral buffer release,
    /// pre-decode VRAM relief / OOM recovery, and FFN row-striping advice).
    pub fn memory_phase(&mut self, phase: MemoryPhase) -> MemorySnapshot {
        self.host.borrow_mut().memory_phase(phase)
    }

    /// Temporarily filter the active request LoRA stack for a sub-stage (for example Orbit's
    /// ORB360-free 5 s bridge shot), capturing the live stack directly from the session
    /// (preserving caller LoRAs without sharing `ResolvedRequestAdapters::loras`) and
    /// unconditionally restoring the exact previous stack before returning.
    pub async fn with_filtered_loras<T>(
        &mut self,
        mut keep: impl FnMut(&crate::adapter::LoraAdapter) -> bool,
        f: impl AsyncFnOnce(&mut Self) -> AuthorResult<T>,
    ) -> AuthorResult<T> {
        let current = self.host.borrow().request_loras()?;
        let mut changed = false;
        let mut filtered_stack = Vec::with_capacity(current.len());
        for (name, ov) in &current {
            let total = ov.loras.len();
            let kept: Vec<_> = ov
                .loras
                .adapters()
                .iter()
                .filter(|ad| keep(ad))
                .cloned()
                .collect();
            if kept.len() == total {
                filtered_stack.push((name.clone(), ov.clone()));
            } else {
                changed = true;
                if !kept.is_empty() {
                    let mut set = crate::adapter::LoraSet::empty();
                    for ad in kept {
                        set.push(ad);
                    }
                    filtered_stack.push((
                        name.clone(),
                        crate::author::AdapterOverlay {
                            loras: Arc::new(set),
                            slot: ov.slot.clone(),
                        },
                    ));
                }
            }
        }
        if !changed {
            return f(self).await;
        }
        let prev = self.host.borrow_mut().swap_request_loras(filtered_stack)?;
        let res = f(self).await;
        if let Err(restore_err) = self.host.borrow_mut().swap_request_loras(prev) {
            tracing::error!(
                error = %restore_err,
                "failed to restore previous request LoRA stack after scoped filter"
            );
            return match res {
                Err(err) => Err(err),
                Ok(_) => Err(restore_err),
            };
        }
        res
    }

    /// Look up a typed host-owned immutable session/request resource by key.
    pub fn host_resource<T: Any + Send + Sync + 'static>(&self, key: &str) -> Option<Arc<T>> {
        self.host
            .borrow()
            .host_resource_any(key)
            .and_then(|any| any.downcast::<T>().ok())
    }

    /// Look up the typed per-request state prepared once at the runtime boundary (`cr-455`),
    /// eliminating any JSON round-trip through `req.config`.
    pub fn prepared<T: Any + Send + Sync + 'static>(&self) -> Option<Arc<T>> {
        self.host_resource::<T>(PREPARED_STATE_RESOURCE_KEY)
    }

    /// Access distributed sequence-parallel collectives & rank metadata for this request.
    #[inline]
    pub fn distributed(&mut self) -> Distributed<'_, 'r> {
        Distributed(self)
    }

    /// Returns `true` when host activation tapping is enabled for this request.
    #[inline]
    pub fn tap_enabled(&self) -> bool {
        self.host.borrow().tap_enabled()
    }

    /// Emit a host-side F32 activation tap (no-op when `tap_enabled()` is `false`).
    pub fn tap_host_f32(&mut self, name: &str, step: Option<usize>, shape: Vec<usize>, values: &[f32]) {
        if self.host.borrow().tap_enabled() {
            self.host.borrow_mut().emit_tap_f32(name, step, shape, values);
        }
    }

    /// Look up an already-staged input media [`Image`] handle by artifact ID from the host
    /// artifact store (registered by the host before entering `#[entrypoint]`).
    pub fn staged_image(&self, id: &str) -> AuthorResult<Image> {
        self.check_cancelled()?;
        let store_arc = self.host.borrow().artifact_store()?;
        let store = store_arc.lock().unwrap_or_else(|e| e.into_inner());
        store.get_image_handle(id)
    }

    /// The call's input video `id`. Its frames are unpacked the first time.
    pub fn staged_video(&self, id: &str) -> AuthorResult<Video> {
        self.check_cancelled()?;
        let store = self.host.borrow().artifact_store()?;
        let store = || store.lock().unwrap_or_else(|e| e.into_inner());
        let packed = store().packed_video(id);
        match packed {
            Some(video) => {
                let video = video.unpack()?;
                store().register_unpacked_video(id, &video)
            }
            None => store().get_video_handle(id),
        }
    }

    /// Drops the frames of the call's input videos but `kept`, such as before the next question of many.
    pub fn release_staged_videos(&self, kept: &[&str]) -> AuthorResult<()> {
        let store = self.host.borrow().artifact_store()?;
        store.lock().unwrap_or_else(|e| e.into_inner()).release_staged_videos(kept);
        Ok(())
    }

    /// Set the active logical output item index (`0..N`) tagged onto emitted [`TextDelta::item`]
    /// events during `Request::generate` for multi-prompt batch calls.
    pub fn set_stream_item(&mut self, item: usize) {
        self.host.borrow_mut().set_active_stream_item(item);
    }

    pub fn check_cancelled(&self) -> AuthorResult<()> {
        let h = self.host.borrow();
        if h.is_cancelled() {
            return Err(AuthorError::Cancelled);
        }
        if let Some(err) = h.wait_permit_error() {
            return Err(err);
        }
        Ok(())
    }

    pub fn stage(&mut self, stage: &str) {
        self.host.borrow_mut().on_stage(stage);
    }

    pub fn progress(&mut self, step: usize, total: usize, message: &str) {
        self.host.borrow_mut().on_progress(step, total, message);
    }

    /// How far a stage is in something other than steps (`unit`: `slices`). It shows as that stage's share; the run's time left is
    /// never worked out from it.
    pub fn count(&mut self, done: usize, total: usize, unit: &str) {
        self.host.borrow_mut().on_count(done, total, unit);
    }

    /// Reports a step of a sampling loop. `can_pause`: the loop checks [`Self::check_yield_at_step`] after it. A machine's scheduler asks a run to pause
    /// only at such steps, so a loop that checks without saying so here is never asked.
    pub fn sampled(&mut self, step: usize, total: usize, message: &str, can_pause: bool) {
        let mut host = self.host.borrow_mut();
        if can_pause {
            host.on_step(step, total, message);
        } else {
            host.on_progress(step, total, message);
        }
    }

    /// Cooperative cancellation + optional Tier-2 [`StepYieldGate`] boundary check between steps.
    pub fn maybe_yield(&mut self, step_idx: usize, total_steps: usize) -> AuthorResult<bool> {
        self.check_cancelled()?;
        self.host
            .borrow_mut()
            .maybe_yield_step(step_idx, total_steps)
    }

    /// Clone this request's cooperative cancellation token.
    #[inline]
    pub fn cancel_token(&self) -> CancelToken {
        self.host.borrow().cancel_token()
    }

    /// Return the optional Tier-2 [`StepYieldGate`] coordinating step-boundary VRAM preemption on
    /// this request's host.
    #[inline]
    pub fn yield_gate(&self) -> Option<Arc<StepYieldGate>> {
        self.host.borrow().yield_gate()
    }

    /// Returns the compact step-boundary checkpoint bytes loaded from `Invoke.resume_checkpoint`,
    /// or `None` for a fresh invocation (`cr-497`).
    #[inline]
    pub fn resume_checkpoint(&self) -> Option<&[u8]> {
        self.resume_checkpoint.as_deref()
    }

    /// Coordinated step-boundary pause check (`cr-497`).
    ///
    /// - Checks cancellation first (`Err(AuthorError::Cancelled)` takes strict precedence).
    /// - Never pauses after the final step (`completed_step + 1 >= total_steps` always returns
    ///   `Ok(YieldCheck::Continue)`).
    /// - Single-GPU (`world_size <= 1`): one lock-free `AtomicBool::load(Ordering::Acquire)`.
    /// - Multi-GPU gang (`world_size > 1`): rank 0 reads its local `AtomicBool` into `[u8; 1]`
    ///   and broadcasts that 1 byte over the existing Ulysses NCCL comm so EVERY rank stops at
    ///   the exact same `completed_step` with zero skew.
    pub fn check_yield_at_step(
        &mut self,
        completed_step: usize,
        total_steps: usize,
    ) -> AuthorResult<YieldCheck> {
        self.check_cancelled()?;
        if completed_step.saturating_add(1) >= total_steps {
            return Ok(YieldCheck::Continue);
        }
        let rank_cfg = self.distributed().rank();
        if rank_cfg.world_size <= 1 {
            return if self.host.borrow().is_clean_yield_requested() {
                Ok(YieldCheck::YieldNow)
            } else {
                Ok(YieldCheck::Continue)
            };
        }
        let flag = [u8::from(self.host.borrow().is_clean_yield_requested())];
        let payload = (rank_cfg.rank == 0).then_some(flag.as_slice());
        let agreed = self.distributed().broadcast_bytes(payload)?;
        if agreed.first().copied().unwrap_or(0) != 0 {
            Ok(YieldCheck::YieldNow)
        } else {
            Ok(YieldCheck::Continue)
        }
    }

    /// Hands rank 0's step-boundary checkpoint to the host and exits cleanly with `Err(AuthorError::Paused { .. })` (`cr-497`).
    /// It never becomes a file. Followers pass `&[]`.
    pub fn finish_paused(
        &mut self,
        checkpoint: &[u8],
        next_step: usize,
        total_steps: usize,
    ) -> AuthorResult<()> {
        let state = (!checkpoint.is_empty()).then(|| checkpoint.into());
        Err(AuthorError::Paused { state, next_step, total_steps })
    }

    /// Opt-in named activation probe for `cozy-eval` parity (`review-5400-delta` §4 #10).
    ///
    /// Performs ZERO host readback when tapping is disabled on the host.
    pub fn tap(&mut self, name: &str, tensor: &Tensor<'r>) -> AuthorResult<()> {
        self.check_cancelled()?;
        self.check_tensor("Request::tap", tensor)?;
        if !self.host.borrow().tap_enabled() {
            return Ok(());
        }
        let host_tensor = {
            let mut h = self.host.borrow_mut();
            h.reclaim_dropped_handles();
            h.readback_handle(tensor.handle_id)?
        };
        self.host.borrow_mut().emit_tap(name, &host_tensor)
    }

    /// Whether the active host will accept preview artifacts (`review-5400-author.md` S10).
    #[inline]
    pub fn preview_available(&self) -> bool {
        self.host.borrow().preview_available()
    }

    /// Emit a provisional preview artifact. Returns [`AuthorError::Unsupported`] when previews
    /// are unavailable on this host instead of silently succeeding (`review-5400-author.md` S10).
    pub fn preview<A: Artifact>(&mut self, artifact: &A) -> AuthorResult<()> {
        self.check_cancelled()?;
        let mut h = self.host.borrow_mut();
        h.reclaim_dropped_handles();
        if !h.preview_available() {
            return Err(AuthorError::Unsupported {
                op: "Request::preview".into(),
                detail: "preview is not available on this host".into(),
            });
        }
        h.emit_preview(artifact)
    }

    /// Offer a lightweight preview recording paced by the host (`API-REVISION.md` A11).
    /// Performs zero recording, GPU compute, or readback when [`Self::preview_available`] is false.
    pub fn offer_preview<S, F>(&mut self, src: &S, f: F) -> AuthorResult<()>
    where
        S: Bindings<'r>,
        F: for<'g> FnOnce(&Ops<'g>, S::Values<'g>) -> AuthorResult<Value<'g>>,
    {
        self.check_cancelled()?;
        {
            let mut h = self.host.borrow_mut();
            h.reclaim_dropped_handles();
            if !h.preview_available() {
                return Ok(());
            }
        }
        let bound = self.collect_bound_inputs("Request::offer_preview", src)?;
        let names: Vec<String> = (0..bound.len()).map(|i| format!("in_{i}")).collect();
        let descs: Vec<(&str, TensorDesc)> = names
            .iter()
            .zip(&bound)
            .map(|(n, b)| (n.as_str(), Self::bound_input_desc(b)))
            .collect();
        let dynamic_sink = Rc::new(RefCell::new(BTreeMap::<ValId, ResolvedDynamicInput>::new()));
        let auto_i64 = RefCell::new(BTreeMap::<ValId, i64>::new());
        let graph = {
            let h = self.host.borrow();
            Ops::record_with_slot(
                h.default_weight_slot(),
                &descs,
                h.weight_resolver(),
                |ops, vals| {
                    let mut ctx = BindContext::new(
                        vals,
                        Some(ops.input_recorder()),
                        Some(Rc::clone(&dynamic_sink)),
                    );
                    let bound_vals = src.bind_values(&mut ctx);
                    let out = f(ops, bound_vals)?;
                    *auto_i64.borrow_mut() = ops.input_recorder().auto_i64_inputs();
                    Ok(out)
                },
            )?
        };
        let resolved_dynamic = collect_ordered_dynamic_inputs(
            "Request::offer_preview",
            &graph,
            descs.len(),
            &dynamic_sink.borrow(),
            &auto_i64.borrow(),
        )?;
        let (mut handles, mut ephemeral) = self.materialize_bound_handles(&bound)?;
        self.materialize_dynamic_inputs(&resolved_dynamic, &mut handles, &mut ephemeral)?;
        let outs_res = self.host.borrow_mut().run_graph_handles(&graph, &handles);
        self.release_ephemeral(&ephemeral);
        let outs = outs_res?;
        let first = outs
            .into_iter()
            .next()
            .ok_or_else(|| AuthorError::InvalidOp {
                op: "Request::offer_preview".into(),
                detail: "preview recording produced zero outputs".into(),
            })?;
        let host_tensor = {
            let mut h = self.host.borrow_mut();
            let rb = h.readback_handle(first.0);
            h.release_handle(first.0);
            rb?
        };
        let enc = ImageEncode::webp();
        let host_img = host_tensor_to_image(&host_tensor, &enc)?;
        let store_arc = self.host.borrow().artifact_store()?;
        let preview_img = {
            let mut store = store_arc.lock().unwrap_or_else(|e| e.into_inner());
            store.register_host_image(host_img, &enc)?
        };
        self.host.borrow_mut().emit_preview(&preview_img)
    }

    /// Generate a deterministic logical noise tensor using the package-declared generator,
    /// shape, dtype, key, and optional axis draw order (`API-REVISION.md` A4, `cr-444` Spec #2).
    pub fn noise(&mut self, spec: &NoiseSpec) -> AuthorResult<Tensor<'r>> {
        self.check_cancelled()?;
        let _ = spec.tensor_desc()?;
        let rec = {
            let mut h = self.host.borrow_mut();
            h.reclaim_dropped_handles();
            h.create_noise(spec)?
        };
        Ok(self.wrap_tensor(rec, Some(spec.lineage_digest())))
    }

    /// Allocate a zero-initialized tensor on device (used by [`Sampler::history`] and `tile_map`).
    pub(crate) fn zeros(&mut self, desc: TensorDesc) -> AuthorResult<Tensor<'r>> {
        self.check_cancelled()?;
        let lin = lineage_for_zeros(&desc);
        let rec = {
            let mut h = self.host.borrow_mut();
            h.reclaim_dropped_handles();
            h.create_zeros(desc)?
        };
        Ok(self.wrap_tensor(rec, Some(lin)))
    }

    /// Import a validated [`HostTensor`] onto the device (`API-REVISION.md` A7).
    pub fn import(&mut self, tensor: HostTensor) -> Pending<'r, Tensor<'r>> {
        let res = (|| {
            self.check_cancelled()?;
            let lin = lineage_for_host_tensor("import", &tensor, None);
            let rec = {
                let mut h = self.host.borrow_mut();
                h.reclaim_dropped_handles();
                h.import_host_tensor(tensor)?
            };
            Ok(self.wrap_tensor(rec, Some(lin)))
        })();
        Pending::ready(res)
    }

    /// Read back a device tensor to host memory (`API-REVISION.md` A7).
    pub fn readback(&mut self, tensor: &Tensor<'r>) -> Pending<'r, HostTensor> {
        let res = (|| {
            self.check_cancelled()?;
            self.check_tensor("Request::readback", tensor)?;
            let mut h = self.host.borrow_mut();
            h.reclaim_dropped_handles();
            h.readback_handle(tensor.handle_id)
        })();
        Pending::ready(res)
    }

    /// Read back multiple device tensors in one host sync batch (`API-REVISION.md` A7).
    pub fn readback_many(&mut self, tensors: &[&Tensor<'r>]) -> Pending<'r, Vec<HostTensor>> {
        let res = (|| {
            self.check_cancelled()?;
            for t in tensors {
                self.check_tensor("Request::readback_many", t)?;
            }
            let mut h = self.host.borrow_mut();
            h.reclaim_dropped_handles();
            let mut out = Vec::with_capacity(tensors.len());
            for t in tensors {
                out.push(h.readback_handle(t.handle_id)?);
            }
            Ok(out)
        })();
        Pending::ready(res)
    }

    /// Where a cache goes that the steps `f` read: on the card if there's room for all of it now, otherwise in RAM, and `None` if it's better
    /// to have none. The same model, inputs and machine always have one or never.
    pub fn place_kv_cache<F>(&mut self, inputs: &[(&str, TensorDesc)], needs: KvCacheNeeds, f: F) -> AuthorResult<Option<KvResidencyPolicy>>
    where
        F: for<'g> FnOnce(&Ops<'g>, &[Value<'g>]) -> AuthorResult<Value<'g>>,
    {
        let room = self.room_beside(inputs, needs.beside + needs.all(), f)?;
        let place = needs.place(room);
        let used = match place {
            Some(KvResidencyPolicy::ForceVram) => "used, on the card",
            Some(_) => "used, in RAM",
            None => "not used: there's too little room for it",
        };
        tracing::info!(?room, ?needs, "the K/V cache is {used}");
        Ok(place)
    }

    fn room_beside<F>(&mut self, inputs: &[(&str, TensorDesc)], wanted: u64, f: F) -> AuthorResult<RoomBeside>
    where
        F: for<'g> FnOnce(&Ops<'g>, &[Value<'g>]) -> AuthorResult<Value<'g>>,
    {
        let mut host = self.host.borrow_mut();
        let graph = Ops::record_with_slot(host.default_weight_slot(), inputs, host.weight_resolver(), f)?;
        host.room_beside(&graph, wanted)
    }

    /// Create a request-scoped 3-tier KV cache (`VRAM` → pinned `HostRamTier` → ephemeral
    /// `DiskTier`) backed by Strassen's `DeviceTensorStore` and `varena::PinnedHostBudget`
    /// (`cr-577`).
    ///
    /// All VRAM, pinned host RAM, and ephemeral disk scratch files are reclaimed automatically
    /// when the returned [`KvCache<'r>`] is dropped (including on error or panic unwind).
    pub fn create_kv_cache(&mut self, mut cfg: KvCacheConfig) -> AuthorResult<KvCache<'r>> {
        self.check_cancelled()?;
        cfg.staging_slots = cfg.staging_slots.max(2);
        let (cache_id, kv_drop_queue) = {
            let mut h = self.host.borrow_mut();
            h.reclaim_dropped_handles();
            if cfg.disk_dir.is_none() {
                cfg.disk_dir = h.work_dir();
            }
            let cid = h.create_kv_cache(cfg.clone())?;
            (cid, h.kv_drop_queue())
        };
        Ok(KvCache::new(
            Rc::clone(&self.host),
            self.request_id,
            self.request_nonce,
            cache_id,
            cfg,
            Arc::clone(&self.drop_queue),
            kv_drop_queue,
        ))
    }

    /// Read typed slot configuration validated at Load (`API-REVISION.md` A8).
    pub fn config<C: SlotConfig>(&self, role: &str) -> AuthorResult<C> {
        self.check_cancelled()?;
        let raw = self.host.borrow().slot_config_json(role)?;
        serde_json::from_value(raw).map_err(|e| AuthorError::InvalidOp {
            op: "Request::config".into(),
            detail: format!("slot '{role}' config decode failed: {e}"),
        })
    }

    /// Read the tokenizer bound to `role` (`API-REVISION.md` A8).
    pub fn tokenizer(&self, role: &str) -> AuthorResult<Tokenizer> {
        self.check_cancelled()?;
        self.host.borrow().slot_tokenizer(role)
    }

    /// Query whether optional/declared `role` is bound on this request (`API-REVISION.md` A8).
    #[inline]
    pub fn has_role(&self, role: &str) -> bool {
        self.host.borrow().has_role(role)
    }

    /// Build a verified per-calculation adapter subset for `ops.slot_with(role, &set)`
    /// (`API-REVISION.md` A9).
    pub fn adapter_set(&self, role: &str, names: &[&str]) -> AuthorResult<AdapterSet> {
        self.check_cancelled()?;
        let available = self.host.borrow().role_adapter_names(role)?;
        let mut selected = Vec::with_capacity(names.len());
        for &name in names {
            if !available.iter().any(|a| a == name) {
                return Err(AuthorError::InvalidOp {
                    op: "Request::adapter_set".into(),
                    detail: format!(
                        "adapter '{name}' is not declared/bound on role '{role}' (available: {available:?})"
                    ),
                });
            }
            selected.push(name.to_owned());
        }
        Ok(AdapterSet::new(role.to_owned(), selected))
    }

    /// Tokenize `text` with `role`'s bound tokenizer into checked [`Tokens`] (`f0fb08ccc` §4).
    ///
    /// `Tokens` implements [`Bindings`] (binding its token IDs as an `[n]` `I32` `Value<'g>`) so
    /// Ops-native encoders (CLIP, T5) consume it directly in `req.compute(&tokens, ...)`.
    pub fn tokenize(&self, role: &str, text: &str, opts: &TokenizeOpts) -> AuthorResult<Tokens> {
        self.check_cancelled()?;
        let tok = self.host.borrow().slot_tokenizer(role)?;
        let mut ids: Vec<u32> = if opts.add_special_tokens && opts.parse_special {
            tok.encode_with_options(
                text,
                EncodeOptions {
                    max_length: opts.max_tokens.or(opts.pad_to),
                    add_bos: true,
                    add_eos: true,
                    pad_to_max_length: opts.pad_to.is_some(),
                    truncate: opts.max_tokens.is_some(),
                },
            )
            .input_ids
        } else {
            let mut raw = tok.encode_with_special_parsing(text, opts.parse_special);
            if let Some(max_tok) = opts.max_tokens
                && raw.len() > max_tok
            {
                raw.truncate(max_tok);
            }
            if let Some(pad_to) = opts.pad_to
                && raw.len() < pad_to
            {
                raw.resize(pad_to, 0);
            }
            raw
        };
        if let Some(pad_to) = opts.pad_to
            && ids.len() < pad_to
        {
            ids.resize(pad_to, 0);
        }
        let n = ids.len();
        Ok(Tokens::from_parts(
            ids,
            Vec::new(),
            vec![TokenKind::Text; n],
            (0..n as i32).collect(),
            Vec::new(),
            Some(role.to_owned()),
            Some(tok.vocab_size()),
            None,
            String::new(),
            text.to_owned(),
            0,
        ))
    }

    /// Apply `role`'s chat template and tokenize ordered turns/media into checked [`Tokens`]
    /// (`f0fb08ccc` §4).
    pub fn template(
        &self,
        role: &str,
        model: &'static Lm,
        chat: &Chat<'_>,
    ) -> AuthorResult<Tokens> {
        self.check_cancelled()?;
        let (tok, cfg) = {
            let h = self.host.borrow();
            (h.slot_tokenizer(role)?, h.slot_config_json(role).ok())
        };
        render_chat_template(role, model, &tok, cfg.as_ref(), chat)
    }

    /// Open a request-scoped LLM KV [`Session<'r>`] bound to `role` (`f0fb08ccc` §4).
    pub fn session(&mut self, role: &str) -> Session<'r> {
        Session::new(role, self.request_id, self.request_nonce)
    }

    /// Execute lockstep or speculative native LLM generation over `s` using `model` and `opts`,
    /// returning an incremental [`Generating<'s, 'r>`] stream handle that borrows its arguments (NOT `req`)
    /// and yields committed [`TextDelta`]s as tokens are generated (`f0fb08ccc` §4).
    pub fn generate<'s>(
        &mut self,
        s: &'s mut Session<'r>,
        prompt: &'s Tokens,
        model: &'static Lm,
        opts: &'s GenerateOptions,
    ) -> Generating<'s, 'r> {
        if s.request_nonce != self.request_nonce || s.request_id != self.request_id {
            return Generating::ready(
                Err(AuthorError::InvalidOp {
                    op: "Request::generate".into(),
                    detail: "Session handle belongs to a different request".into(),
                }),
                Vec::new(),
            );
        }
        start_generate(
            Rc::clone(&self.host),
            self.request_id,
            self.request_nonce,
            Arc::clone(&self.drop_queue),
            s,
            prompt,
            model,
            opts,
        )
    }

    /// How long the conversation in `s`, which `model` just answered, can get on this machine and stay
    /// fast. Its `fits` is what the model can read, or less where the card would run out first, which
    /// isn't looked at before it's longer than 4,096 tokens. Counted is all the card could give it,
    /// since what other models and conversations hold makes room. A longer one is read too, up to the
    /// model's own length. Its `target` is as much, and 131,072 at most, as a longer one takes too long
    /// to read again.
    pub fn room(&mut self, s: &mut Session<'r>, model: &'static Lm) -> AuthorResult<Option<crate::author::llm::Room>> {
        let wrap = |rec, lineage| self.wrap_tensor(rec, lineage);
        let tokens = s.consumed();
        let fits = crate::author::llm::room_of(&mut **self.host.borrow_mut(), s, model, tokens, &wrap)?;
        Ok(fits.map(|fits| crate::author::llm::Room { fits, target: fits.min(crate::author::llm::LONGEST_CHAT) }))
    }

    /// Encode text + ordered multimodal media through `spec.model` bound to `role` under this
    /// request's grant (`f0fb08ccc` §4, `cr-445`).
    ///
    /// Runs `spec.model.forward` headlessly (`Pos::needs_logits() == false`) directly on device
    /// through the shared `AuthorSession` (`Engine` + `varena`) unless a host test-double
    /// `TextEncoderRole` override is explicitly bound on `role`.
    pub fn encode_text(&mut self, role: &str, spec: &TextEncode<'_>) -> Pending<'r, Encoded<'r>> {
        self.submit_text(role, spec, false)
    }

    fn submit_text(
        &mut self,
        role: &str,
        spec: &TextEncode<'_>,
        reusable: bool,
    ) -> Pending<'r, Encoded<'r>> {
        let res = (|| {
            self.check_cancelled()?;
            if role.trim().is_empty() {
                return Err(AuthorError::InvalidOp {
                    op: "Request::encode_text".into(),
                    detail: "text encoder role name must be non-empty".into(),
                });
            }
            let has_override = self.host.borrow().has_text_encoder_role(role);
            if has_override {
                let out = {
                    let mut h = self.host.borrow_mut();
                    h.reclaim_dropped_handles();
                    h.encode_text_role(role, spec)?
                };
                self.import_encoded_host_output(out)
            } else {
                let req_id = self.request_id;
                let req_nonce = self.request_nonce;
                let drop_queue = Arc::clone(&self.drop_queue);
                let mut h = self.host.borrow_mut();
                h.reclaim_dropped_handles();
                let (encoded, commit) = execute_encode_text(
                    &mut **h,
                    role,
                    spec,
                    reusable,
                    move |rec, lineage_digest| {
                        Self::wrap_tensor_raw(req_id, req_nonce, &drop_queue, rec, lineage_digest)
                    },
                )?;
                if reusable
                    && let Some(record) = commit
                    && let Some(q) = h.reusable_commit_queue()
                {
                    if let Ok(mut queue) = q.lock() {
                        queue.push(record);
                    }
                    h.flush_reusable_commits();
                }
                Ok(encoded)
            }
        })();
        Pending::ready(res)
    }

    /// Encode a batch of prompts in one text-encoder session window (`f0fb08ccc` §4).
    pub fn encode_texts(
        &mut self,
        role: &str,
        specs: &[TextEncode<'_>],
    ) -> Pending<'r, Vec<Encoded<'r>>> {
        let res = (|| {
            self.check_cancelled()?;
            if role.trim().is_empty() {
                return Err(AuthorError::InvalidOp {
                    op: "Request::encode_texts".into(),
                    detail: "text encoder role name must be non-empty".into(),
                });
            }
            let has_override = self.host.borrow().has_text_encoder_role(role);
            if has_override {
                let outs = {
                    let mut h = self.host.borrow_mut();
                    h.reclaim_dropped_handles();
                    h.encode_texts_role(role, specs)?
                };
                let mut encoded = Vec::with_capacity(outs.len());
                for out in outs {
                    encoded.push(self.import_encoded_host_output(out)?);
                }
                Ok(encoded)
            } else {
                let req_id = self.request_id;
                let req_nonce = self.request_nonce;
                let drop_queue = Arc::clone(&self.drop_queue);
                let mut h = self.host.borrow_mut();
                h.reclaim_dropped_handles();
                let mut encoded = Vec::with_capacity(specs.len());
                for spec in specs {
                    let (enc, _) =
                        execute_encode_text(&mut **h, role, spec, false, |rec, lineage_digest| {
                            Self::wrap_tensor_raw(
                                req_id,
                                req_nonce,
                                &drop_queue,
                                rec,
                                lineage_digest,
                            )
                        })?;
                    encoded.push(enc);
                }
                Ok(encoded)
            }
        })();
        Pending::ready(res)
    }

    /// Open an immutable [`Image`] handle into a host pixel view (`API-REVISION.md` A11).
    pub fn open_image(&mut self, image: &Image) -> Pending<'r, HostImage> {
        let res = (|| {
            self.check_cancelled()?;
            let store_arc = self.host.borrow().artifact_store()?;
            let store = store_arc.lock().unwrap_or_else(|e| e.into_inner());
            store.resolve_image(image)
        })();
        Pending::ready(res)
    }

    /// Import an immutable [`Image`] handle directly into a device [`Tensor<'r>`] obeying `px`
    /// (`API-REVISION.md` A11).
    pub fn import_image(&mut self, image: &Image, px: &PixelSpec) -> Pending<'r, Tensor<'r>> {
        let res = (|| {
            self.check_cancelled()?;
            self.host.borrow_mut().reclaim_dropped_handles();
            let host_img = {
                let store_arc = self.host.borrow().artifact_store()?;
                let store = store_arc.lock().unwrap_or_else(|e| e.into_inner());
                store.resolve_image(image)?
            };
            let host_tensor = host_img.to_host_tensor(px)?;
            let lin = lineage_for_host_tensor("import_image", &host_tensor, None);
            let rec = self.host.borrow_mut().import_host_tensor(host_tensor)?;
            Ok(self.wrap_tensor(rec, Some(lin)))
        })();
        Pending::ready(res)
    }

    /// Stage a pixel device [`Tensor<'r>`] as an immutable [`Image`] artifact handle
    /// (`API-REVISION.md` A11).
    pub fn image(&mut self, pixels: &Tensor<'r>, enc: &ImageEncode) -> Pending<'r, Image> {
        let res = (|| {
            self.check_cancelled()?;
            self.check_tensor("Request::image", pixels)?;
            let host_tensor = {
                let mut h = self.host.borrow_mut();
                h.reclaim_dropped_handles();
                h.readback_handle(pixels.handle_id)?
            };
            let host_img = host_tensor_to_image(&host_tensor, enc)?;
            let store_arc = self.host.borrow().artifact_store()?;
            let mut store = store_arc.lock().unwrap_or_else(|e| e.into_inner());
            store.register_host_image(host_img, enc)
        })();
        Pending::ready(res)
    }

    /// Stage a [`HostImage`] directly as an immutable [`Image`] artifact handle (`API-REVISION.md` A11).
    pub fn image_from_host(
        &mut self,
        host_image: HostImage,
        enc: &ImageEncode,
    ) -> Pending<'r, Image> {
        let res = (|| {
            self.check_cancelled()?;
            let store_arc = self.host.borrow().artifact_store()?;
            let mut store = store_arc.lock().unwrap_or_else(|e| e.into_inner());
            store.register_host_image(host_image, enc)
        })();
        Pending::ready(res)
    }

    /// Stage a preprocessed raw [`HostImage`] into the request's `ArtifactStore` with zero image
    /// codec compression and a deterministic pixel content digest (for feeding resized references
    /// into [`Self::encode_text`] while preserving `req.reusable()` cache hits and RAII cleanup).
    pub fn stage_host_image(&mut self, host_image: HostImage) -> AuthorResult<Image> {
        self.check_cancelled()?;
        let store_arc = self.host.borrow().artifact_store()?;
        let mut store = store_arc.lock().unwrap_or_else(|e| e.into_inner());
        store.register_raw_image(host_image)
    }

    /// Open a [`Video`] artifact handle into a windowed [`VideoReader<'r>`]
    /// (`API-REVISION.md` A11, `review-5400-delta` A13).
    pub fn open_video(&mut self, video: &Video) -> Pending<'r, VideoReader<'r>> {
        let res = (|| {
            self.check_cancelled()?;
            let store_arc = self.host.borrow().artifact_store()?;
            let store = store_arc.lock().unwrap_or_else(|e| e.into_inner());
            let (info, spool, audio, host_budget) = store.resolve_video(video)?;
            Ok(VideoReader::new(
                self.request_nonce,
                info,
                spool,
                audio,
                host_budget,
                Some(Rc::clone(&self.host)),
            ))
        })();
        Pending::ready(res)
    }

    /// Create a streaming [`VideoWriter<'r>`] backed by the host artifact store and charged
    /// against `varena::PinnedHostBudget` (`API-REVISION.md` A11, `review-5400-delta` A13).
    pub fn video_writer(&mut self, spec: &VideoSpec) -> AuthorResult<VideoWriter<'r>> {
        self.check_cancelled()?;
        if spec.width == 0 || spec.height == 0 || spec.fps.num == 0 || spec.fps.den == 0 {
            return Err(AuthorError::InvalidShape {
                op: "Request::video_writer".into(),
                detail: format!(
                    "invalid VideoSpec {:?} ({}x{})",
                    spec.fps, spec.width, spec.height
                ),
            });
        }
        let store = self.host.borrow().artifact_store()?;
        VideoWriter::new(
            self.request_nonce,
            spec.clone(),
            store,
            Some(Rc::clone(&self.host)),
        )
    }

    /// Append a device frame tensor to a [`VideoWriter<'r>`] (delegating cleanly to
    /// [`VideoWriter::append`]) (`API-REVISION.md` A11, `review-5400-delta` A13).
    pub fn video_append(
        &mut self,
        writer: &mut VideoWriter<'r>,
        frame: &Tensor<'r>,
    ) -> AuthorResult<()> {
        self.check_cancelled()?;
        self.check_tensor("Request::video_append", frame)?;
        if writer.request_nonce() != self.request_nonce {
            return Err(AuthorError::InvalidOp {
                op: "Request::video_append".into(),
                detail: "VideoWriter belongs to a different request".into(),
            });
        }
        writer.append(frame)
    }

    /// Stage a waveform [`Tensor<'r>`] as an immutable [`Audio`] artifact handle (`API-REVISION.md` A11).
    pub fn audio(&mut self, wave: &Tensor<'r>, spec: &AudioSpec) -> Pending<'r, Audio> {
        let res = (|| {
            self.check_cancelled()?;
            self.check_tensor("Request::audio", wave)?;
            let host_wave = {
                let mut h = self.host.borrow_mut();
                h.reclaim_dropped_handles();
                h.readback_handle(wave.handle_id)?
            };
            let store_arc = self.host.borrow().artifact_store()?;
            let mut store = store_arc.lock().unwrap_or_else(|e| e.into_inner());
            store.register_audio(spec, host_wave)
        })();
        Pending::ready(res)
    }

    /// Stage UTF-8 text as an immutable [`Text`] artifact handle (`API-REVISION.md` A11).
    pub fn text(&mut self, content: String) -> AuthorResult<Text> {
        self.check_cancelled()?;
        let store_arc = self.host.borrow().artifact_store()?;
        let mut store = store_arc.lock().unwrap_or_else(|e| e.into_inner());
        store.register_text(content)
    }

    /// Explicitly export a request [`Tensor<'r>`] into an immutable [`TensorArtifact`] tagged with
    /// a package-declared [`TensorSpace`] (`API-REVISION.md` A11, design §4).
    pub fn export(
        &mut self,
        tensor: &Tensor<'r>,
        space: &'static TensorSpace,
    ) -> Pending<'r, TensorArtifact> {
        let res = (|| {
            self.check_cancelled()?;
            self.check_tensor("Request::export", tensor)?;
            space.validate_desc("Request::export", tensor.desc())?;
            let host_tensor = {
                let mut h = self.host.borrow_mut();
                h.reclaim_dropped_handles();
                h.readback_handle(tensor.handle_id)?
            };
            let store_arc = self.host.borrow().artifact_store()?;
            let mut store = store_arc.lock().unwrap_or_else(|e| e.into_inner());
            store.register_tensor(space, host_tensor)
        })();
        Pending::ready(res)
    }

    /// Explicitly import a [`TensorArtifact`] back into a request [`Tensor<'r>`], validating exact
    /// [`TensorSpace`] tag, dtype, and rank (`API-REVISION.md` A11, design §4).
    pub fn import_artifact(
        &mut self,
        artifact: &TensorArtifact,
        space: &'static TensorSpace,
    ) -> Pending<'r, Tensor<'r>> {
        let res = (|| {
            self.check_cancelled()?;
            self.host.borrow_mut().reclaim_dropped_handles();
            let host_tensor = {
                let store_arc = self.host.borrow().artifact_store()?;
                let store = store_arc.lock().unwrap_or_else(|e| e.into_inner());
                store.resolve_tensor(artifact, space)?
            };
            let lin = lineage_for_host_tensor("import_artifact", &host_tensor, None);
            let rec = self.host.borrow_mut().import_host_tensor(host_tensor)?;
            Ok(self.wrap_tensor(rec, Some(lin)))
        })();
        Pending::ready(res)
    }

    /// Record synchronously and eagerly submit a single-output device computation
    /// (`API-REVISION.md` A7/A17, `cr-442`). Opt in to cross-request reuse before submission via
    /// `req.reusable().compute(...)`.
    pub fn compute<I, F>(&mut self, inputs: &I, f: F) -> Pending<'r, Tensor<'r>>
    where
        I: Bindings<'r>,
        F: for<'g> FnOnce(&Ops<'g>, I::Values<'g>) -> AuthorResult<Value<'g>>,
    {
        self.submit_one(inputs, f, false)
    }

    fn submit_one<I, F>(&mut self, inputs: &I, f: F, reusable: bool) -> Pending<'r, Tensor<'r>>
    where
        I: Bindings<'r>,
        F: for<'g> FnOnce(&Ops<'g>, I::Values<'g>) -> AuthorResult<Value<'g>>,
    {
        let outputs = self.submit_many(
            "Request::compute",
            inputs,
            |ops, v| Ok(vec![f(ops, v)?]),
            reusable,
        );
        Pending::ready(outputs.and_then(|outs| {
            outs.into_iter()
                .next()
                .ok_or_else(|| AuthorError::InvalidOp {
                    op: "Request::compute".into(),
                    detail: "recorded computation produced zero outputs".into(),
                })
        }))
    }

    /// Record synchronously and eagerly submit a multi-output device computation preserving
    /// aliases (`API-REVISION.md` A7/A17, `cr-442`). Opt in to cross-request reuse before
    /// submission via `req.reusable().compute_many(...)`.
    pub fn compute_many<I, F>(&mut self, inputs: &I, f: F) -> Pending<'r, Vec<Tensor<'r>>>
    where
        I: Bindings<'r>,
        F: for<'g> FnOnce(&Ops<'g>, I::Values<'g>) -> AuthorResult<Vec<Value<'g>>>,
    {
        Pending::ready(self.submit_many("Request::compute_many", inputs, f, false))
    }

    fn submit_many<I, F>(
        &mut self,
        op_name: &'static str,
        inputs: &I,
        f: F,
        reusable: bool,
    ) -> AuthorResult<Vec<Tensor<'r>>>
    where
        I: Bindings<'r>,
        F: for<'g> FnOnce(&Ops<'g>, I::Values<'g>) -> AuthorResult<Vec<Value<'g>>>,
    {
        self.check_cancelled()?;
        self.host.borrow_mut().reclaim_dropped_handles();
        let bound = self.collect_bound_inputs(op_name, inputs)?;
        let mut input_lineage: Option<Vec<[u8; 32]>> = bound
            .iter()
            .map(|b| match b {
                BoundInput::Tensor(t) => t.lineage_digest(),
                BoundInput::ScalarF32(v) => Some(lineage_for_scalar_f32(*v)),
                BoundInput::ScalarI64(v) => Some(lineage_for_scalar_i64(*v)),
                BoundInput::TokensI32(ids) => Some(lineage_for_tokens_i32(ids)),
            })
            .collect();
        if reusable && input_lineage.is_none() {
            return Err(AuthorError::MissingLineage {
                op: "Request::reusable".into(),
                detail: format!(
                    "{op_name} input lacks verifiable content lineage (mutable state outputs must be exported as artifacts before reuse)"
                ),
            });
        }
        let names: Vec<String> = (0..bound.len()).map(|i| format!("in_{i}")).collect();
        let descs: Vec<(&str, TensorDesc)> = names
            .iter()
            .zip(&bound)
            .map(|(n, b)| (n.as_str(), Self::bound_input_desc(b)))
            .collect();
        let dynamic_sink = Rc::new(RefCell::new(BTreeMap::<ValId, ResolvedDynamicInput>::new()));
        let auto_i64 = RefCell::new(BTreeMap::<ValId, i64>::new());
        let graph = {
            let h = self.host.borrow();
            let slot_configs = h.slot_configs_map();
            Ops::record_multi_with_context(
                h.default_weight_slot(),
                h.ulysses_rank(),
                &descs,
                h.weight_resolver(),
                slot_configs.as_deref(),
                |ops, vals| {
                    let mut ctx = BindContext::new(
                        vals,
                        Some(ops.input_recorder()),
                        Some(Rc::clone(&dynamic_sink)),
                    );
                    let bound_vals = inputs.bind_values(&mut ctx);
                    let outs = f(ops, bound_vals)?;
                    *auto_i64.borrow_mut() = ops.input_recorder().auto_i64_inputs();
                    Ok(outs)
                },
            )?
        };
        let graph = large_outputs_leave(graph);
        let resolved_dynamic = collect_ordered_dynamic_inputs(
            op_name,
            &graph,
            descs.len(),
            &dynamic_sink.borrow(),
            &auto_i64.borrow(),
        )?;
        if let Some(ref mut digests) = input_lineage {
            for item in &resolved_dynamic {
                digests.push(lineage_for_dynamic_input(item));
            }
        }
        let cache_key = input_lineage.map(|input_lineage_digests| {
            let (weight_source_id, weight_revision, adapter_digest) =
                self.host.borrow_mut().reusable_weight_context();
            ReusableResultKey {
                authority_scope: self.host.borrow().authority_scope().map(str::to_owned),
                graph_fingerprint: graph.fingerprint,
                input_lineage_digests,
                weight_source_id,
                weight_revision,
                adapter_digest,
            }
        });
        let hit = if reusable {
            let key = cache_key.as_ref().ok_or_else(|| AuthorError::MissingLineage {
                op: "Request::reusable".into(),
                detail: format!("{op_name} input lacks verifiable content lineage"),
            })?;
            self.host.borrow_mut().lookup_reusable_handles(key)?
        } else {
            None
        };
        let cache_hit = hit.is_some();
        let outs = if let Some(hit_outs) = hit {
            hit_outs
        } else {
            let (mut handles, mut ephemeral) = materialize_bound_handles_raw(&self.host, &bound)?;
            materialize_dynamic_inputs_raw(
                &self.host,
                &resolved_dynamic,
                &mut handles,
                &mut ephemeral,
            )?;
            let run_res = self.host.borrow_mut().run_graph_handles(&graph, &handles);
            release_ephemeral_raw(&self.host, &ephemeral);
            run_res?
        };
        let ts: Vec<Tensor<'r>> = outs
            .into_iter()
            .enumerate()
            .map(|(idx, rec)| {
                let out_lin = cache_key
                    .as_ref()
                    .map(|k| lineage_for_compute_output(k, idx));
                Self::wrap_tensor_raw(
                    self.request_id,
                    self.request_nonce,
                    &self.drop_queue,
                    rec,
                    out_lin,
                )
            })
            .collect();
        if reusable
            && !cache_hit
            && let Some(key) = cache_key
        {
            let commit_q = self.host.borrow().reusable_commit_queue();
            if let Some(q) = commit_q {
                let hids: Vec<u64> = ts.iter().map(|t| t.handle_id).collect();
                if let Ok(mut guard) = q.lock() {
                    guard.push((key, hids));
                }
                self.host.borrow_mut().flush_reusable_commits();
            }
        }
        Ok(ts)
    }

    /// Execute a declared deterministic ND [`TilePlan`] over `x` with declared [`Window`] blending
    /// (`API-REVISION.md` A12, `review-5400-delta` A15).
    ///
    /// - Runs 100% device-resident via `Ops` (`slice` + `expand` + `mul` + `add` + `write_slice`)
    ///   for arbitrary 1D/2D/3D/ND spatial tiles with **0 B readback**.
    /// - Geometry is fixed per request and never altered silently by memory pressure.
    pub fn tile_map<F>(
        &mut self,
        x: &Tensor<'r>,
        plan: &TilePlan,
        mut f: F,
    ) -> Pending<'r, Tensor<'r>>
    where
        F: for<'g> FnMut(&Ops<'g>, Value<'g>) -> AuthorResult<Value<'g>>,
    {
        let res = (|| {
            self.check_cancelled()?;
            self.host.borrow_mut().reclaim_dropped_handles();
            self.check_tensor("Request::tile_map", x)?;
            let out_spatial = plan.validate_nd(x.desc())?;
            let spatial_rank = out_spatial.len();
            let in_leading_rank = x.shape().len() - spatial_rank;

            fn slice_nd_ops<'g>(
                ops: &Ops<'g>,
                mut v: Value<'g>,
                leading_rank: usize,
                region: &Region,
            ) -> AuthorResult<Value<'g>> {
                for (a, (&start, &len)) in
                    region.origin.iter().zip(region.extent.iter()).enumerate()
                {
                    let ax = leading_rank + a;
                    let cur_shape = ops.shape(v)?;
                    if start != 0 || len != cur_shape[ax] {
                        v = ops.slice(v, ax, start, len)?;
                    }
                }
                Ok(v)
            }

            // Execute tile 0 purely on device to infer output leading dims / dtype / layout.
            let tile0 = &plan.tiles[0];
            let tile0_out = block_on(self.compute(x, |ops, xv| {
                let tin = slice_nd_ops(ops, xv, in_leading_rank, &tile0.src)?;
                f(ops, tin)
            }))?;
            let t0_shape = tile0_out.shape().to_vec();
            if t0_shape.len() < spatial_rank
                || t0_shape[t0_shape.len() - spatial_rank..] != tile0.dst.extent[..]
            {
                return Err(AuthorError::InvalidShape {
                    op: "Request::tile_map".into(),
                    detail: format!(
                        "tile[0] output shape {t0_shape:?} does not end with dst extent {:?}",
                        tile0.dst.extent
                    ),
                });
            }
            let out_leading_rank = t0_shape.len() - spatial_rank;
            let out_leading = t0_shape[..out_leading_rank].to_vec();
            let out_dtype = tile0_out.dtype();
            let out_layout = tile0_out.layout();
            let mut out_shape = out_leading.clone();
            out_shape.extend_from_slice(&out_spatial);

            let mut acc = self.zeros(TensorDesc::new(
                out_shape.clone(),
                DType::F32,
                out_layout,
            ))?;

            // Accumulate tile 0 into device accumulator.
            let total_tiles = plan.tiles.len();
            let win0_f32 = tile_window_nd_f32(
                &tile0.dst,
                &out_spatial,
                tile0.window,
            );
            let mut win0_shape = vec![1usize; out_leading_rank];
            win0_shape.extend_from_slice(&tile0.dst.extent);
            let win0_t = block_on(self.import(
                HostTensor::from_f32(&win0_f32, win0_shape)?.with_layout(out_layout),
            ))?;
            acc = block_on(self.compute(
                &(&acc, &tile0_out, &win0_t),
                |ops, (acc_v, to_v, w_v)| {
                    let to_f32 = if out_dtype == DType::F32 {
                        to_v
                    } else {
                        ops.cast(to_v, DType::F32)?
                    };
                    let w_exp = ops.expand(w_v, &t0_shape)?;
                    let weighted = ops.mul(to_f32, w_exp)?;
                    let cur_slice = slice_nd_ops(ops, acc_v, out_leading_rank, &tile0.dst)?;
                    let updated = ops.add(cur_slice, weighted)?;
                    let at: Vec<(usize, Index<'_>)> = tile0
                        .dst
                        .origin
                        .iter()
                        .enumerate()
                        .map(|(a, &orig)| (out_leading_rank + a, Index::Const(orig)))
                        .collect();
                    ops.write_slice(acc_v, &at, updated)
                },
            ))?;
            drop(tile0_out);
            drop(win0_t);
            self.host.borrow_mut().reclaim_dropped_handles();
            self.host.borrow_mut().on_progress(1, total_tiles, "");

            // Stream remaining tiles purely on device: slice -> f -> window -> accumulate.
            for (idx, tile) in plan.tiles.iter().enumerate().skip(1) {
                self.check_cancelled()?;
                let win_f32 = tile_window_nd_f32(
                    &tile.dst,
                    &out_spatial,
                    tile.window,
                );
                let mut win_shape = vec![1usize; out_leading_rank];
                win_shape.extend_from_slice(&tile.dst.extent);
                let win_t = block_on(self.import(
                    HostTensor::from_f32(&win_f32, win_shape)?.with_layout(out_layout),
                ))?;
                acc = block_on(self.compute(
                    &(x, &acc, &win_t),
                    |ops, (xv, acc_v, w_v)| {
                        let tin = slice_nd_ops(ops, xv, in_leading_rank, &tile.src)?;
                        let to_v = f(ops, tin)?;
                        let to_desc = ops.desc(to_v)?;
                        if to_desc.shape.len() != out_leading_rank + spatial_rank
                            || to_desc.shape[..out_leading_rank] != out_leading[..]
                            || to_desc.shape[out_leading_rank..] != tile.dst.extent[..]
                        {
                            return Err(AuthorError::InvalidShape {
                                op: "Request::tile_map".into(),
                                detail: format!(
                                    "tile[{idx}] output shape {:?} does not match expected leading {:?} and dst extent {:?}",
                                    to_desc.shape, out_leading, tile.dst.extent
                                ),
                            });
                        }
                        if to_desc.dtype != out_dtype {
                            return Err(AuthorError::InvalidOp {
                                op: "Request::tile_map".into(),
                                detail: format!(
                                    "tile[{idx}] output dtype {} != tile[0] dtype {out_dtype}",
                                    to_desc.dtype
                                ),
                            });
                        }
                        let to_f32 = if out_dtype == DType::F32 {
                            to_v
                        } else {
                            ops.cast(to_v, DType::F32)?
                        };
                        let w_exp = ops.expand(w_v, &to_desc.shape)?;
                        let weighted = ops.mul(to_f32, w_exp)?;
                        let cur_slice =
                            slice_nd_ops(ops, acc_v, out_leading_rank, &tile.dst)?;
                        let updated = ops.add(cur_slice, weighted)?;
                        let at: Vec<(usize, Index<'_>)> = tile
                            .dst
                            .origin
                            .iter()
                            .enumerate()
                            .map(|(a, &orig)| (out_leading_rank + a, Index::Const(orig)))
                            .collect();
                        ops.write_slice(acc_v, &at, updated)
                    },
                ))?;
                drop(win_t);
                self.host.borrow_mut().reclaim_dropped_handles();
                self.host.borrow_mut().on_progress(idx + 1, total_tiles, "");
            }

            // Normalize accumulated device tensor by inverse weight sum (0 B readback).
            let inv_f32 = tile_inv_weight_sum_nd_f32(&plan.tiles, &out_spatial);
            let mut inv_shape = vec![1usize; out_leading_rank];
            inv_shape.extend_from_slice(&out_spatial);
            let inv_t = block_on(self.import(
                HostTensor::from_f32(&inv_f32, inv_shape)?.with_layout(out_layout),
            ))?;
            block_on(self.compute(&(&acc, &inv_t), |ops, (acc_v, iv)| {
                let inv_exp = ops.expand(iv, &out_shape)?;
                let norm = ops.mul(acc_v, inv_exp)?;
                if out_dtype == DType::F32 {
                    Ok(norm)
                } else {
                    ops.cast(norm, out_dtype)
                }
            }))
        })();
        Pending::ready(res)
    }

    /// Initialize an exclusive transactional versioned [`State<'r, S>`] backed directly by
    /// `DeviceTensorStore` (`cr-434` §6 & §7, `API-REVISION` A5).
    ///
    /// Accepts ONLY owned [`StateBindings<'r>`] containers (borrowed `&T` is rejected at compile
    /// time AND validated at runtime before creating any state slot!).
    pub async fn state<S: StateBindings<'r>>(&mut self, initial: S) -> AuthorResult<State<'r, S>> {
        self.check_cancelled()?;
        self.host.borrow_mut().reclaim_dropped_handles();
        if !S::is_owned_binding() {
            return Err(AuthorError::InvalidOp {
                op: "State".into(),
                detail: "State requires owned Tensor bindings, not borrowed references".into(),
            });
        }
        let tensors = self.collect_owned_tensors("Request::state", &initial)?;
        let mut slot_ids = Vec::with_capacity(tensors.len());
        for t in &tensors {
            let state_res = self.host.borrow_mut().create_state(t.handle_id);
            match state_res {
                Ok((slot_id, _version, _desc)) => slot_ids.push(slot_id),
                Err(err) => {
                    let mut h = self.host.borrow_mut();
                    for sid in slot_ids {
                        h.drop_state(sid);
                    }
                    return Err(err);
                }
            }
        }
        let guard = StateDropGuard {
            slot_ids: slot_ids.clone(),
            state_drop_queue: Arc::clone(&self.state_drop_queue),
        };
        Ok(State {
            request_id: self.request_id,
            request_nonce: self.request_nonce,
            slot_ids,
            version: 0,
            current: initial,
            drop_guard: Some(guard),
            _brand: PhantomData,
        })
    }

    /// Detect direct top-level `OpKind::WriteSlice` state transitions on unaliased state slots so
    /// ring-buffer / KV-cache updates run IN PLACE with an undo backup sized ONLY to `update`
    /// (`API-REVISION` A5 / P13).
    fn try_in_place_write_slice_advance<S: StateBindings<'r>>(
        &mut self,
        state: &mut State<'r, S>,
        state_tensors: &[Tensor<'r>],
        old_handles: &[u64],
        bound_inputs: &[BoundInput<'r>],
        in_handles: &[u64],
        graph: &OpGraph,
    ) -> AuthorResult<Option<()>> {
        let state_count = state_tensors.len();
        if state_count == 0
            || graph.nodes.len() != state_count
            || graph.outputs.len() != state_count
        {
            return Ok(None);
        }
        // Only apply in-place when EVERY state tensor is uniquely owned by `state.current`
        // (strong_count == 2: one in `state.current`, one clone in `state_tensors`). If ANY
        // external snapshot/clone exists (`strong_count > 2`), fall back to copy-on-write!
        if state_tensors.iter().any(|t| t.interest_count() > 2) {
            return Ok(None);
        }
        // A7: Never mutate in place if two state slots alias the same backing OR if ANY
        // bound input tensor aliases a state slot's backing.
        let state_backing_ids: BTreeSet<u64> =
            state_tensors.iter().map(|t| t.backing_id()).collect();
        if state_backing_ids.len() != state_count {
            return Ok(None);
        }
        if bound_inputs.iter().any(|b| match b {
            BoundInput::Tensor(t) => state_backing_ids.contains(&t.backing_id()),
            BoundInput::ScalarF32(_) | BoundInput::ScalarI64(_) | BoundInput::TokensI32(_) => false,
        }) {
            return Ok(None);
        }

        // Map graph input ValIds to their position in `in_handles`.
        let mut val_to_in_idx = HashMap::with_capacity(graph.inputs.len());
        for (pos, &vid) in graph.inputs.iter().enumerate() {
            val_to_in_idx.insert(vid, pos);
        }

        struct DirectWritePlan {
            slot_idx: usize,
            update_handle: u64,
            axis_starts: Vec<usize>,
        }

        let mut plans = Vec::with_capacity(state_count);
        for i in 0..state_count {
            let out_val = graph.outputs[i];
            let Some(node) = graph
                .nodes
                .iter()
                .find(|n| n.outputs.first() == Some(&out_val))
            else {
                return Ok(None);
            };
            let OpKind::WriteSlice { axes, const_starts } = &node.op else {
                return Ok(None);
            };
            // Must write directly into state slot `i` (`graph.inputs[i]`).
            if node.inputs.first() != Some(&graph.inputs[i]) {
                return Ok(None);
            }
            let Some(&upd_in_pos) = node.inputs.get(1).and_then(|v| val_to_in_idx.get(v)) else {
                return Ok(None);
            };
            // A7: Coupled state-to-state write hazard! If ANY write_slice's update operand is
            // ALSO one of the state handles being mutated in this `advance` group (e.g.
            // `(write_slice(last, 0, new), write_slice(ring, i, last))`), decline in-place so
            // COW reads the pre-advance state identically regardless of slot order or snapshots.
            if upd_in_pos < state_count || old_handles.contains(&in_handles[upd_in_pos]) {
                return Ok(None);
            }
            let mut axis_starts = vec![0usize; state_tensors[i].shape().len()];
            let mut bound_cursor = 2usize;
            for (&ax, &st) in axes.iter().zip(const_starts.iter()) {
                let s = match st {
                    Some(v) => v,
                    None => {
                        let Some(&idx_in_pos) = node
                            .inputs
                            .get(bound_cursor)
                            .and_then(|v| val_to_in_idx.get(v))
                        else {
                            return Ok(None);
                        };
                        bound_cursor += 1;
                        if idx_in_pos < state_count
                            || idx_in_pos - state_count >= bound_inputs.len()
                        {
                            return Ok(None);
                        }
                        let BoundInput::ScalarI64(raw_i64) = bound_inputs[idx_in_pos - state_count]
                        else {
                            return Ok(None);
                        };
                        usize::try_from(raw_i64).map_err(|_| AuthorError::InvalidShape {
                            op: "Request::advance(write_slice)".into(),
                            detail: format!("negative write_slice index {raw_i64} on axis {ax}"),
                        })?
                    }
                };
                axis_starts[ax] = s;
            }
            plans.push(DirectWritePlan {
                slot_idx: i,
                update_handle: in_handles[upd_in_pos],
                axis_starts,
            });
        }

        // Pre-build the lineage-stripped replacement state BEFORE mutating any live slot so
        // publishing after commit is infallible and a rebuild error can never leave partial writes.
        let cleared_tensors: Vec<Tensor<'r>> = state_tensors
            .iter()
            .map(|t| {
                let mut c = t.clone();
                c.lineage_digest = None;
                c
            })
            .collect();
        let mut cursor = 0;
        let cleared_state = state
            .current
            .rebuild_from_tensors(&cleared_tensors, &mut cursor)?;
        drop(cleared_tensors);

        // Attempt EVERY undo in reverse order; if ANY restore fails, retire/cancel the entire
        // attempt and surface BOTH the original failure and the restore failure so no copy
        // fallback can ever read a partially restored source (`cr-447`, Codex #5423 item 4).
        let undo_writes = |undos: Vec<SliceUndoRegion>, cause: Option<&AuthorError>| {
            let mut host = self.host.borrow_mut();
            let mut first_failure = None;
            for region in undos.into_iter().rev() {
                if let Err(err) = host.restore_undo_region(region) {
                    first_failure.get_or_insert(err);
                }
            }
            if let Some(err) = first_failure {
                host.cancel_token().cancel();
                let original = cause.map_or_else(
                    || "in-place write declined".into(),
                    ToString::to_string,
                );
                return Err(AuthorError::InvalidOp {
                    op: "Request::advance(rollback)".into(),
                    detail: format!("{original}. Could not restore state: {err}"),
                });
            }
            Ok(())
        };

        // Apply every in-place slice write, collecting minimal SliceUndoRegions.
        let mut undos = Vec::with_capacity(plans.len());
        for plan in &plans {
            let sid = state.slot_ids[plan.slot_idx];
            let write_res = self.host.borrow_mut().in_place_write_slice(
                sid,
                state.version,
                plan.update_handle,
                &plan.axis_starts,
            );
            match write_res {
                Ok(Some(undo)) => undos.push(undo),
                Ok(None) => {
                    // Host declined in-place (e.g., aliased backing); restore EVERY prior undo.
                    // If any restore fails, `undo_writes` retires the attempt and returns `Err`
                    // (NEVER falling back to COW copy from a partially restored source!).
                    undo_writes(undos, None)?;
                    return Ok(None);
                }
                Err(err) => {
                    undo_writes(undos, Some(&err))?;
                    return Err(err);
                }
            }
        }

        // Atomically commit the group with the same handles (version bumps by +1).
        let updates: Vec<(u64, u64, u64)> = state
            .slot_ids
            .iter()
            .zip(old_handles.iter())
            .map(|(&sid, &hid)| (sid, state.version, hid))
            .collect();
        let commit_res = self.host.borrow_mut().commit_state_group(&updates, None);
        match commit_res {
            Ok(versions) => {
                // Infallible publish of pre-built lineage-stripped state.
                state.current = cleared_state;
                if let Some(&v) = versions.first() {
                    state.version = v;
                }
                // Drop `undos` cleanly now that commit succeeded.
                Ok(Some(()))
            }
            Err(err) => {
                undo_writes(undos, Some(&err))?;
                Err(err)
            }
        }
    }

    fn advance_inner<S, I, F>(
        &mut self,
        op_name: &str,
        state: &mut State<'r, S>,
        inputs: &I,
        has_extra_output: bool,
        step: F,
    ) -> AuthorResult<Option<Tensor<'r>>>
    where
        S: StateBindings<'r>,
        I: Bindings<'r>,
        F: for<'g> FnOnce(
            &Ops<'g>,
            S::Values<'g>,
            I::Values<'g>,
        ) -> AuthorResult<(S::Values<'g>, Option<Value<'g>>)>,
    {
        self.check_cancelled()?;
        self.host.borrow_mut().reclaim_dropped_handles();
        if !S::is_owned_binding() {
            return Err(AuthorError::InvalidOp {
                op: op_name.into(),
                detail: "State requires owned Tensor bindings, not borrowed references".into(),
            });
        }
        if state.request_nonce != self.request_nonce || state.request_id != self.request_id {
            return Err(AuthorError::InvalidOp {
                op: op_name.into(),
                detail: "state handle belongs to a different request".into(),
            });
        }
        let state_tensors = self.collect_owned_tensors(op_name, &state.current)?;
        if state_tensors.len() != state.slot_ids.len() {
            return Err(AuthorError::InvalidOp {
                op: op_name.into(),
                detail: "state slot count diverged from bindings".into(),
            });
        }
        let mut old_handles = Vec::with_capacity(state.slot_ids.len());
        {
            let h = self.host.borrow();
            for &slot_id in &state.slot_ids {
                old_handles.push(h.state_handle(slot_id, state.version)?);
            }
        }
        let bound_inputs = self.collect_bound_inputs(op_name, inputs)?;

        let state_count = state_tensors.len();
        let mut names = Vec::with_capacity(state_count + bound_inputs.len());
        for i in 0..state_count {
            names.push(format!("state_{i}"));
        }
        for i in 0..bound_inputs.len() {
            names.push(format!("in_{i}"));
        }
        let mut descs = Vec::with_capacity(names.len());
        for (i, t) in state_tensors.iter().enumerate() {
            descs.push((names[i].as_str(), t.desc.clone()));
        }
        for (i, b) in bound_inputs.iter().enumerate() {
            descs.push((names[state_count + i].as_str(), Self::bound_input_desc(b)));
        }

        let expected_shape = state.current.binding_shape();
        let dynamic_sink = Rc::new(RefCell::new(BTreeMap::<ValId, ResolvedDynamicInput>::new()));
        let auto_i64 = RefCell::new(BTreeMap::<ValId, i64>::new());
        let graph = {
            let h = self.host.borrow();
            let slot_configs = h.slot_configs_map();
            Ops::record_multi_with_context(
                h.default_weight_slot(),
                h.ulysses_rank(),
                &descs,
                h.weight_resolver(),
                slot_configs.as_deref(),
                |ops, vals| {
                    let mut ctx = BindContext::new(
                        vals,
                        Some(ops.input_recorder()),
                        Some(Rc::clone(&dynamic_sink)),
                    );
                    let state_vals = state.current.bind_values(&mut ctx);
                    let input_vals = inputs.bind_values(&mut ctx);
                    let (next_state_vals, extra_out) = step(ops, state_vals, input_vals)?;
                    let actual_shape = S::values_shape(&next_state_vals);
                    if actual_shape != expected_shape {
                        return Err(AuthorError::InvalidShape {
                            op: op_name.into(),
                            detail: format!(
                                "next state container shape {actual_shape:?} != committed state shape {expected_shape:?}"
                            ),
                        });
                    }
                    let mut out_vals =
                        Vec::with_capacity(state_count + usize::from(has_extra_output));
                    S::collect_values(next_state_vals, &mut out_vals);
                    if let Some(extra) = extra_out {
                        out_vals.push(extra);
                    }
                    *auto_i64.borrow_mut() = ops.input_recorder().auto_i64_inputs();
                    Ok(out_vals)
                },
            )?
        };

        let expected_outs = state_count + usize::from(has_extra_output);
        if graph.outputs.len() != expected_outs {
            return Err(AuthorError::InvalidOp {
                op: op_name.into(),
                detail: format!(
                    "expected {expected_outs} transition output(s), got {}",
                    graph.outputs.len()
                ),
            });
        }
        for (i, t) in state_tensors.iter().enumerate() {
            let next_desc =
                graph
                    .value_desc(graph.outputs[i])
                    .ok_or_else(|| AuthorError::InvalidOp {
                        op: op_name.into(),
                        detail: format!("missing descriptor for next state output {i}"),
                    })?;
            if *next_desc != t.desc {
                return Err(AuthorError::InvalidShape {
                    op: op_name.into(),
                    detail: format!(
                        "next state[{i}] descriptor {next_desc:?} != committed state {:?}",
                        t.desc
                    ),
                });
            }
        }

        let resolved_dynamic = collect_ordered_dynamic_inputs(
            op_name,
            &graph,
            descs.len(),
            &dynamic_sink.borrow(),
            &auto_i64.borrow(),
        )?;
        let (mut input_handles, mut ephemeral) = self.materialize_bound_handles(&bound_inputs)?;
        self.materialize_dynamic_inputs(&resolved_dynamic, &mut input_handles, &mut ephemeral)?;
        let mut in_handles = Vec::with_capacity(old_handles.len() + input_handles.len());
        in_handles.extend_from_slice(&old_handles);
        in_handles.extend_from_slice(&input_handles);
        let stay = self.inputs_in_place(&graph, state_count, &input_handles[..bound_inputs.len()]);
        let graph = if stay.is_empty() { graph } else { graph.with_in_place(stay).with_room_beside() };

        // Fast path: direct unaliased in-place `write_slice` state update with minimal undo region.
        if !has_extra_output {
            let in_place_res = self.try_in_place_write_slice_advance(
                state,
                &state_tensors,
                &old_handles,
                &bound_inputs,
                &in_handles,
                &graph,
            );
            match in_place_res {
                Ok(Some(())) => {
                    self.release_ephemeral(&ephemeral);
                    self.host.borrow_mut().reclaim_dropped_handles();
                    return Ok(None);
                }
                Ok(None) => {}
                Err(err) => {
                    self.release_ephemeral(&ephemeral);
                    self.host.borrow_mut().reclaim_dropped_handles();
                    return Err(err);
                }
            }
        }

        let run_res = self.host.borrow_mut().run_graph_handles(&graph, &in_handles);
        let outs = match run_res {
            Ok(outs) => {
                self.release_ephemeral(&ephemeral);
                outs
            }
            Err(err) => {
                self.release_ephemeral(&ephemeral);
                let mut h = self.host.borrow_mut();
                h.abort_state_group(&state.slot_ids, &[]);
                h.reclaim_dropped_handles();
                return Err(err);
            }
        };

        let tentative_ids: Vec<u64> = outs.iter().map(|r| r.0).collect();

        // Pre-wrap and pre-rebuild `S` BEFORE publishing ANY slot so a rebuild error can NEVER
        // leave the store mutated while the caller remains at the prior version (`cr-444` Spec #3).
        // Mutable state transitions do not automatically carry pure cross-request lineage.
        let next_tensors: Vec<Tensor<'r>> = outs[..state_count]
            .iter()
            .cloned()
            .map(|rec| self.wrap_tensor(rec, None))
            .collect();
        let mut cursor = 0;
        let rebuilt = match state
            .current
            .rebuild_from_tensors(&next_tensors, &mut cursor)
        {
            Ok(r) => r,
            Err(err) => {
                self.host
                    .borrow_mut()
                    .abort_state_group(&state.slot_ids, &tentative_ids);
                drop(next_tensors);
                self.host.borrow_mut().reclaim_dropped_handles();
                return Err(err);
            }
        };
        let extra = if has_extra_output {
            Some(self.wrap_tensor(outs[state_count].clone(), None))
        } else {
            None
        };

        // Publish ALL coupled slots + optional extra output in ONE atomic host commit!
        let updates: Vec<(u64, u64, u64)> = state
            .slot_ids
            .iter()
            .enumerate()
            .map(|(i, &slot_id)| (slot_id, state.version, outs[i].0))
            .collect();
        let opt_extra_hid = has_extra_output.then(|| outs[state_count].0);
        let commit_res = self
            .host
            .borrow_mut()
            .commit_state_group(&updates, opt_extra_hid);
        let new_versions = match commit_res {
            Ok(vs) => vs,
            Err(err) => {
                self.host
                    .borrow_mut()
                    .abort_state_group(&state.slot_ids, &tentative_ids);
                drop(rebuilt);
                drop(next_tensors);
                drop(extra);
                self.host.borrow_mut().reclaim_dropped_handles();
                return Err(err);
            }
        };

        // Infallible commit finalization: drop `state_tensors` + old `state.current` handles and
        // immediately reclaim superseded device tensors that have zero remaining clones!
        drop(state_tensors);
        drop(next_tensors);
        state.current = rebuilt;
        if let Some(&v) = new_versions.first() {
            state.version = v;
        }
        self.host.borrow_mut().reclaim_dropped_handles();

        Ok(extra)
    }

    /// Transactionally advance `state` returning `()` (`cr-434` §7, `API-REVISION` A5).
    /// Any recording, schema, or execution error rolls back all tentative handles (and restores
    /// any in-place slice undo regions) while preserving the prior committed version.
    pub async fn advance<S, I, F>(
        &mut self,
        state: &mut State<'r, S>,
        inputs: &I,
        step: F,
    ) -> AuthorResult<()>
    where
        S: StateBindings<'r>,
        I: Bindings<'r>,
        F: for<'g> FnOnce(&Ops<'g>, S::Values<'g>, I::Values<'g>) -> AuthorResult<S::Values<'g>>,
    {
        let _ = self.advance_inner("Request::advance", state, inputs, false, |ops, s, i| {
            Ok((step(ops, s, i)?, None))
        })?;
        Ok(())
    }

    /// Transactionally advance `state` and publish an additional immutable output `Tensor<'r>`
    /// at the same atomic commit point (`cr-434` §7, `API-REVISION` A5).
    pub async fn advance_with_output<S, I, F>(
        &mut self,
        state: &mut State<'r, S>,
        inputs: &I,
        step: F,
    ) -> AuthorResult<Tensor<'r>>
    where
        S: StateBindings<'r>,
        I: Bindings<'r>,
        F: for<'g> FnOnce(
            &Ops<'g>,
            S::Values<'g>,
            I::Values<'g>,
        ) -> AuthorResult<(S::Values<'g>, Value<'g>)>,
    {
        let out = self.advance_inner(
            "Request::advance_with_output",
            state,
            inputs,
            true,
            |ops, s, i| {
                let (next_s, extra) = step(ops, s, i)?;
                Ok((next_s, Some(extra)))
            },
        )?;
        out.ok_or_else(|| AuthorError::InvalidOp {
            op: "Request::advance_with_output".into(),
            detail: "missing extra output tensor".into(),
        })
    }

    /// Execute a denoising sampler loop strictly on device (`API-REVISION` A1–A3 & A7).
    ///
    /// - Unified single `sample` entry point handling BOTH plain conditioning (`C::Pred<'g> = Value<'g>`)
    ///   and [`Guided<T>`] joint conditioning (`C::Pred<'g> = Preds<'g>`, `C::Values<'g> = Branches<T::Values<'g>>`).
    /// - Binds ALL step scalars (`sigma`, `sigma_next`, `dt`, `timestep`, tables, guidance params,
    ///   multistep coefficients) as data inputs so changing schedule scalars causes **0 compiles
    ///   after Ready**!
    /// - Executes `Cfg`, `CfgZeroStar`, and `Apg` (including momentum & norm threshold) **100% on
    ///   device** with **0 B readback** and **0 host syncs**.
    /// - Commits latent + history + APG momentum atomically once per accepted logical update.
    pub fn sample<C, F>(
        &mut self,
        x: Tensor<'r>,
        sampler: &Sampler,
        cond: &C,
        predict: F,
    ) -> Pending<'r, Tensor<'r>>
    where
        C: Conditioning<'r>,
        F: for<'g> Fn(&Ops<'g>, Value<'g>, &Step<'g>, C::Values<'g>) -> AuthorResult<C::Pred<'g>>,
    {
        let res = self
            .sample_inner(x, 0, false, sampler, cond, predict)
            .and_then(|outcome| match outcome {
                SampleOutcome::Completed(t) => Ok(t),
                SampleOutcome::Paused { .. } => Err(AuthorError::InvalidOp {
                    op: "Request::sample".into(),
                    detail: "non-resumable sample unexpectedly paused".into(),
                }),
            });
        Pending::ready(res)
    }

    /// Resumable variant of [`Request::sample`] starting at `start_step` (`0..sampler.num_steps()`)
    /// and checking [`Request::check_yield_at_step`] after each step's handle reclamation (`cr-497`).
    ///
    /// On [`YieldCheck::YieldNow`], cleans up temporary writer slots and caches while keeping the
    /// committed `state_tensors` alive in [`SampleOutcome::Paused`].
    pub fn sample_resumable<C, F>(
        &mut self,
        x: Tensor<'r>,
        start_step: usize,
        sampler: &Sampler,
        cond: &C,
        predict: F,
    ) -> Pending<'r, SampleOutcome<'r, Tensor<'r>>>
    where
        C: Conditioning<'r>,
        F: for<'g> Fn(&Ops<'g>, Value<'g>, &Step<'g>, C::Values<'g>) -> AuthorResult<C::Pred<'g>>,
    {
        let res = self.sample_inner(x, start_step, true, sampler, cond, predict);
        Pending::ready(res)
    }

    fn sample_inner<C, F>(
        &mut self,
        initial: Tensor<'r>,
        start_step: usize,
        resumable: bool,
        sampler: &Sampler,
        cond: &C,
        predict: F,
    ) -> AuthorResult<SampleOutcome<'r, Tensor<'r>>>
    where
        C: Conditioning<'r>,
        F: for<'g> Fn(&Ops<'g>, Value<'g>, &Step<'g>, C::Values<'g>) -> AuthorResult<C::Pred<'g>>,
    {
        self.check_cancelled()?;
        self.host.borrow_mut().reclaim_dropped_handles();
        self.check_tensor("Request::sample", &initial)?;
        let total = sampler.num_steps();
        if total == 0 {
            return Err(AuthorError::InvalidOp {
                op: "Request::sample".into(),
                detail: "sampler has 0 steps".into(),
            });
        }
        if start_step > total {
            return Err(AuthorError::InvalidOp {
                op: "Request::sample_resumable".into(),
                detail: format!("start_step {start_step} exceeds total steps {total}"),
            });
        }
        if start_step == total {
            return Ok(SampleOutcome::Completed(initial));
        }
        if sampler.requires_noise() && sampler.noise_stream().is_none() {
            return Err(AuthorError::InvalidOp {
                op: "Request::sample".into(),
                detail: format!(
                    "stochastic sampler {:?} requires Sampler::with_noise(NoiseStream); refusing implicit seed 0",
                    sampler.kind()
                ),
            });
        }

        if cond.contains_nested_guided() {
            return Err(AuthorError::InvalidOp {
                op: "Request::sample".into(),
                detail: "Guided<T> conditioning must be top-level and cannot be nested inside Option, Vec, tuples, structs, or another Guided".into(),
            });
        }
        let guidance_spec = cond.__guidance_spec();
        if let Some((ref g, ref interval)) = guidance_spec {
            g.validate()?;
            interval.validate()?;
        }

        let hist_len = sampler.history_len();
        let has_apg_mom = matches!(
            guidance_spec,
            Some((Guidance::Apg { momentum, .. }, _)) if momentum != 0.0
        );
        if start_step > 0 && (hist_len > 0 || has_apg_mom) {
            return Err(AuthorError::Unsupported {
                op: "Request::sample_resumable".into(),
                detail: format!(
                    "cannot resume at start_step={start_step} with stateful sampler/guidance \
                     (history_len={hist_len}, apg_momentum={has_apg_mom})"
                ),
            });
        }

        let latent_desc = initial.desc.clone();
        let f32_desc = TensorDesc::new(latent_desc.shape.clone(), DType::F32, latent_desc.layout);

        let cond_bound = self.collect_bound_inputs("Request::sample", cond)?;
        let cond_descs: Vec<TensorDesc> = cond_bound.iter().map(Self::bound_input_desc).collect();
        let (cond_handles, cond_ephemeral) = self.materialize_bound_handles(&cond_bound)?;

        // Build coupled trajectory state: [latent, hist_0..hist_k, apg_mom?]
        let mut init_state_tensors = Vec::with_capacity(1 + hist_len + usize::from(has_apg_mom));
        init_state_tensors.push(initial);
        let init_hist = match sampler.history(self, &init_state_tensors[0]) {
            Ok(h) => h,
            Err(e) => {
                self.release_ephemeral(&cond_ephemeral);
                return Err(e);
            }
        };
        init_state_tensors.extend(init_hist);
        if has_apg_mom {
            match self.zeros(f32_desc.clone()) {
                Ok(z) => init_state_tensors.push(z),
                Err(e) => {
                    self.release_ephemeral(&cond_ephemeral);
                    return Err(e);
                }
            }
        }

        let mode = SingleStreamSampleMode {
            sampler,
            cond,
            predict,
            guidance_spec,
            hist_len,
            has_apg_mom,
            latent_desc,
            f32_desc,
        };
        self.run_sample_loop(
            &mode,
            init_state_tensors,
            start_step,
            resumable,
            cond_descs,
            cond_handles,
            cond_ephemeral,
        )
    }

    /// Execute a coupled multi-stream denoising loop strictly on device (`cr-475`).
    ///
    /// Generalizes [`Request::sample`] to `M >= 1` simultaneous latent streams (e.g. joint
    /// video + audio latents with independent per-stream Euler `dt` schedules and optional frozen
    /// auxiliary streams) while preserving:
    /// - Zero host readbacks and zero cross-stream pack/unpack copies between steps,
    /// - Regime-keyed recording cache (`Step::regime()`) and active-stream gating (`Step::stream_active(i)`),
    /// - VRAM-aware per-step tensor table pre-upload (`> 10 GiB`) or per-step streaming (`<= 10 GiB`),
    /// - Atomic multi-slot state commits, cancellation, progress, and `StepYieldGate` boundaries.
    pub fn sample_streams<C, F>(
        &mut self,
        streams: Vec<Tensor<'r>>,
        sampler: &MultiStreamSampler,
        cond: &C,
        predict: F,
    ) -> Pending<'r, Vec<Tensor<'r>>>
    where
        C: Bindings<'r>,
        F: for<'g> Fn(
            &Ops<'g>,
            &[Value<'g>],
            &Step<'g>,
            C::Values<'g>,
        ) -> AuthorResult<Vec<Option<Value<'g>>>>,
    {
        let res = self
            .sample_streams_inner(streams, false, sampler, cond, predict)
            .and_then(|outcome| match outcome {
                SampleOutcome::Completed(ts) => Ok(ts),
                SampleOutcome::Paused { .. } => Err(AuthorError::InvalidOp {
                    op: "Request::sample_streams".into(),
                    detail: "non-resumable sample_streams unexpectedly paused".into(),
                }),
            });
        Pending::ready(res)
    }

    /// Resumable variant of [`Request::sample_streams`] that checks [`Request::check_yield_at_step`]
    /// at each step boundary (`global_step`, `global_total` from [`MultiStreamSampler::with_step_window`])
    /// and returns [`SampleOutcome::Paused`] with all live stream tensors when a clean pause is
    /// requested (`cr-497`).
    pub fn sample_streams_resumable<C, F>(
        &mut self,
        streams: Vec<Tensor<'r>>,
        sampler: &MultiStreamSampler,
        cond: &C,
        predict: F,
    ) -> Pending<'r, SampleOutcome<'r, Vec<Tensor<'r>>>>
    where
        C: Bindings<'r>,
        F: for<'g> Fn(
            &Ops<'g>,
            &[Value<'g>],
            &Step<'g>,
            C::Values<'g>,
        ) -> AuthorResult<Vec<Option<Value<'g>>>>,
    {
        let res = self.sample_streams_inner(streams, true, sampler, cond, predict);
        Pending::ready(res)
    }

    fn sample_streams_inner<C, F>(
        &mut self,
        streams: Vec<Tensor<'r>>,
        resumable: bool,
        sampler: &MultiStreamSampler,
        cond: &C,
        predict: F,
    ) -> AuthorResult<SampleOutcome<'r, Vec<Tensor<'r>>>>
    where
        C: Bindings<'r>,
        F: for<'g> Fn(
            &Ops<'g>,
            &[Value<'g>],
            &Step<'g>,
            C::Values<'g>,
        ) -> AuthorResult<Vec<Option<Value<'g>>>>,
    {
        self.check_cancelled()?;
        self.host.borrow_mut().reclaim_dropped_handles();
        if streams.is_empty() || streams.len() != sampler.num_streams() {
            return Err(AuthorError::InvalidOp {
                op: "Request::sample_streams".into(),
                detail: format!(
                    "expected {} initial stream tensors, got {}",
                    sampler.num_streams(),
                    streams.len()
                ),
            });
        }
        for t in &streams {
            self.check_tensor("Request::sample_streams", t)?;
        }
        let base = sampler.base();
        if sampler.num_steps() == 0 {
            return Err(AuthorError::InvalidOp {
                op: "Request::sample_streams".into(),
                detail: "multi-stream sampler has 0 steps".into(),
            });
        }
        if base.requires_noise() && base.noise_stream().is_none() {
            return Err(AuthorError::InvalidOp {
                op: "Request::sample_streams".into(),
                detail: format!(
                    "stochastic sampler {:?} requires with_noise(NoiseStream); refusing implicit seed 0",
                    base.kind()
                ),
            });
        }

        let stream_descs: Vec<TensorDesc> = streams.iter().map(|t| t.desc.clone()).collect();
        let cond_bound = self.collect_bound_inputs("Request::sample_streams", cond)?;
        let cond_descs: Vec<TensorDesc> = cond_bound.iter().map(Self::bound_input_desc).collect();
        let (cond_handles, cond_ephemeral) = self.materialize_bound_handles(&cond_bound)?;

        let mode = MultiStreamSampleMode {
            sampler,
            cond,
            predict,
            stream_descs,
        };
        self.run_sample_loop(
            &mode,
            streams,
            0,
            resumable,
            cond_descs,
            cond_handles,
            cond_ephemeral,
        )
    }

    /// Which inputs a step can read where they lie, instead of from a copy in its working memory: those on the card, and
    /// those that only one block reads, which its plan brings there. `handles` are those of the inputs from `first` on,
    /// which it doesn't change. Asked before each step: between two, they can go to host memory.
    fn inputs_in_place(&self, graph: &OpGraph, first: usize, handles: &[u64]) -> BTreeSet<ValId> {
        let h = self.host.borrow();
        let read = graph.large_inputs_of_blocks();
        let steady = graph.inputs[first..].iter().copied().zip(handles.iter().copied());
        let mut steady: BTreeMap<ValId, u64> = steady.filter(|(val, _)| read.contains(val)).collect();
        let travel = if h.is_cuda_host() { graph.of_one_block(steady.keys().copied().collect()) } else { BTreeMap::new() };
        steady.retain(|val, &mut handle| travel.contains_key(val) || h.is_on_card(handle));
        held_once(graph, steady.into_keys().collect()).unwrap_or_default()
    }

    /// Unified device-resident sampling loop backing both [`Request::sample`] and
    /// [`Request::sample_streams`] (plus their resumable `cr-497` variants).
    #[allow(clippy::too_many_arguments)]
    fn run_sample_loop<M: SampleMode<'r>>(
        &mut self,
        mode: &M,
        init_state_tensors: Vec<Tensor<'r>>,
        start_step: usize,
        resumable: bool,
        cond_descs: Vec<TensorDesc>,
        cond_handles: Vec<u64>,
        cond_ephemeral: Vec<u64>,
    ) -> AuthorResult<SampleOutcome<'r, M::Output>> {
        let state_count = init_state_tensors.len();
        let mut state_slot_ids = Vec::with_capacity(state_count);
        for t in &init_state_tensors {
            let state_res = self.host.borrow_mut().create_state(t.handle_id);
            match state_res {
                Ok((sid, _, _)) => state_slot_ids.push(sid),
                Err(e) => {
                    let mut h = self.host.borrow_mut();
                    for sid in state_slot_ids {
                        h.drop_state(sid);
                    }
                    drop(h);
                    self.release_ephemeral(&cond_ephemeral);
                    return Err(e);
                }
            }
        }
        let mut cur_state_tensors = init_state_tensors;
        let mut state_version: u64 = 0;

        let mut scalar_cache: HashMap<u32, u64> = HashMap::new();
        let mut i64_cache: HashMap<i64, u64> = HashMap::new();
        let mut tensor_table_cache: HashMap<(String, usize), u64> = HashMap::new();
        let vram_budget = self.host.borrow_mut().memory_phase(MemoryPhase::Inspect).vram_budget_bytes;
        let preupload_tensor_tables = vram_budget == 0 || vram_budget > 10 * 1024 * 1024 * 1024;

        let base = mode.base_sampler();
        let guidance_spec = mode.guidance_spec();
        let has_apg_mom = mode.has_apg_mom();
        let steps = mode.build_steps();

        // Pre-upload all step scalars ONCE before step 0 so resident steps perform 0 B H2D.
        let mut pre_sigma_h = Vec::with_capacity(steps.len());
        let mut pre_sigma_next_h = Vec::with_capacity(steps.len());
        let mut pre_dt_h = Vec::with_capacity(steps.len());
        let mut pre_ts_h = Vec::with_capacity(steps.len());
        let mut pre_extra_h: Vec<Vec<u64>> = Vec::with_capacity(steps.len());
        let pre_res: AuthorResult<()> = (|| {
            for (step_pos, s) in steps.iter().enumerate() {
                pre_sigma_h.push(cached_scalar_f32(&self.host, &mut scalar_cache, s.sigma())?);
                pre_sigma_next_h.push(cached_scalar_f32(
                    &self.host,
                    &mut scalar_cache,
                    s.sigma_next(),
                )?);
                pre_dt_h.push(cached_scalar_f32(&self.host, &mut scalar_cache, s.dt())?);
                pre_ts_h.push(cached_scalar_f32(
                    &self.host,
                    &mut scalar_cache,
                    s.timestep(),
                )?);
                pre_extra_h.push(mode.preupload_extra_step_scalars(
                    &self.host,
                    &mut scalar_cache,
                    step_pos,
                )?);
            }
            Ok(())
        })();

        let mut recorded_cases: Vec<SampleRecordedCase> = Vec::new();
        let mut apg_seen_guided = has_apg_mom
            && steps[..start_step]
                .iter()
                .any(|s| guidance_spec.as_ref().is_some_and(|(_, interval)| interval.contains(s)));
        let mut paused_at: Option<(usize, usize)> = None;

        let mut loop_res: AuthorResult<()> = pre_res;
        if loop_res.is_ok() {
            loop_res = (|| -> AuthorResult<()> {
                let extra_scalars_len = mode.extra_step_scalars_len();
                let scalar_f32_desc = TensorDesc::contiguous(Vec::new(), DType::F32);
                for (step_pos, step_info) in steps.iter().enumerate().skip(start_step) {
                    self.check_cancelled()?;

                    let is_guided = guidance_spec
                        .as_ref()
                        .is_some_and(|(_, interval)| interval.contains(step_info));
                    let is_terminal = base.is_step_terminal(step_info);
                    let apg_first = has_apg_mom && is_guided && !apg_seen_guided;

                    let case_idx = if let Some(idx) = recorded_cases
                        .iter()
                        .position(|c| c.matches(step_info, is_guided, is_terminal, apg_first))
                    {
                        idx
                    } else {
                        let fixed = mode.fixed_input_descs(
                            state_count,
                            &scalar_f32_desc,
                            &cond_descs,
                        );
                        let descs: Vec<(&str, TensorDesc)> = fixed
                            .iter()
                            .map(|(n, d)| (n.as_str(), d.clone()))
                            .collect();

                        let mut captured_facts = StepFactReads::default();
                        let mut captured_auto_i64 = BTreeMap::<ValId, i64>::new();
                        let graph = {
                            let h = self.host.borrow();
                            let slot_configs = h.slot_configs_map();
                            Ops::record_multi_with_context(
                                h.default_weight_slot(),
                                h.ulysses_rank(),
                                &descs,
                                h.weight_resolver(),
                                slot_configs.as_deref(),
                                |ops, vals| {
                                    let (outs, facts, auto_i64) = mode.record_step_body(
                                        ops,
                                        vals,
                                        step_info,
                                        is_guided,
                                        is_terminal,
                                        apg_first,
                                        state_count,
                                    )?;
                                    captured_facts = facts;
                                    captured_auto_i64 = auto_i64;
                                    Ok(outs)
                                },
                            )?
                        };

                        mode.validate_outputs(&graph, state_count)?;

                        let matched_index = captured_facts.read_index.then_some(step_info.index());
                        let matched_regime =
                            captured_facts.read_regime.then_some(step_info.regime());
                        let matched_stream_active = (captured_facts.read_stream_active_mask != 0)
                            .then_some(
                                step_info.stream_active_mask()
                                    & captured_facts.read_stream_active_mask,
                            );
                        let matched_guided = captured_facts.read_guided.then_some(is_guided);
                        let matched_terminal = captured_facts.read_terminal.then_some(is_terminal);
                        let matched_zero_init = captured_facts
                            .read_zero_init
                            .map(|zi| step_info.index() < (zi as usize));
                        let matched_apg_first = has_apg_mom.then_some(apg_first);

                        let case = SampleRecordedCase {
                            graph,
                            facts: captured_facts,
                            auto_i64_inputs: captured_auto_i64,
                            matched_index,
                            matched_regime,
                            matched_stream_active,
                            matched_guided,
                            matched_terminal,
                            matched_zero_init,
                            matched_apg_first,
                        };

                        // Pre-upload any newly discovered auto_i64 and dynamic table/tensor rows
                        // ONLY for remaining steps that actually match this recorded case.
                        for &val in case.auto_i64_inputs.values() {
                            let _ = cached_scalar_i64(&self.host, &mut i64_cache, val)?;
                        }
                        let mut sim_apg_seen = apg_seen_guided;
                        let mut matching_steps: Vec<&StepInfo> = Vec::new();
                        for s in &steps[step_pos..] {
                            let s_guided = guidance_spec
                                .as_ref()
                                .is_some_and(|(_, interval)| interval.contains(s));
                            let s_terminal = base.is_step_terminal(s);
                            let s_apg_first = has_apg_mom && s_guided && !sim_apg_seen;
                            if has_apg_mom && s_guided {
                                sim_apg_seen = true;
                            }
                            if case.matches(s, s_guided, s_terminal, s_apg_first) {
                                matching_steps.push(s);
                            }
                        }
                        for dyn_in in &case.facts.dynamic_inputs {
                            match dyn_in {
                                DynamicStepInput::Table { name, .. } => {
                                    for s in &matching_steps {
                                        let val = resolve_sample_table(
                                            base,
                                            guidance_spec.as_ref().map(|(g, _)| *g),
                                            name,
                                            s.index(),
                                        )?;
                                        let _ =
                                            cached_scalar_f32(&self.host, &mut scalar_cache, val)?;
                                    }
                                }
                                DynamicStepInput::Tensor { name, .. } => {
                                    if preupload_tensor_tables {
                                        for s in &matching_steps {
                                            let key = (name.clone(), s.index());
                                            if !tensor_table_cache.contains_key(&key) {
                                                let ht = base
                                                    .resolve_tensor_table(name, s.index())?
                                                    .clone();
                                                let (hid, _, _) = self
                                                    .host
                                                    .borrow_mut()
                                                    .import_host_tensor(ht)?;
                                                tensor_table_cache.insert(key, hid);
                                            }
                                        }
                                    }
                                }
                                DynamicStepInput::Noise(_) => {}
                            }
                        }

                        recorded_cases.push(case);
                        recorded_cases.len() - 1
                    };

                    let first_cond = state_count + 4 + extra_scalars_len;
                    let case = &mut recorded_cases[case_idx];
                    let stay = self.inputs_in_place(&case.graph, first_cond, &cond_handles);
                    if stay != case.graph.in_place {
                        case.graph = case.graph.clone().with_in_place(stay).with_room_beside();
                    }
                    let case = &recorded_cases[case_idx];
                    let base_dynamic = first_cond + cond_handles.len();
                    let mut in_handles = Vec::with_capacity(case.graph.inputs.len());
                    {
                        let h = self.host.borrow();
                        for &sid in &state_slot_ids {
                            in_handles.push(h.state_handle(sid, state_version)?);
                        }
                    }
                    in_handles.push(pre_sigma_h[step_pos]);
                    in_handles.push(pre_sigma_next_h[step_pos]);
                    in_handles.push(pre_dt_h[step_pos]);
                    in_handles.push(pre_ts_h[step_pos]);
                    in_handles.extend_from_slice(&pre_extra_h[step_pos]);
                    in_handles.extend_from_slice(&cond_handles);

                    let dyn_by_val: HashMap<ValId, &DynamicStepInput> = case
                        .facts
                        .dynamic_inputs
                        .iter()
                        .map(|d| (d.val_id(), d))
                        .collect();
                    let mut step_ephemeral_handles = Vec::new();
                    let build_res: AuthorResult<()> = (|| {
                        for &vid in &case.graph.inputs[base_dynamic..] {
                            if let Some(&auto_v) = case.auto_i64_inputs.get(&vid) {
                                in_handles.push(cached_scalar_i64(
                                    &self.host,
                                    &mut i64_cache,
                                    auto_v,
                                )?);
                                continue;
                            }
                            let Some(&dyn_in) = dyn_by_val.get(&vid) else {
                                return Err(AuthorError::InvalidOp {
                                    op: mode.op_name().into(),
                                    detail: format!("unmatched dynamic sample graph input {vid:?}"),
                                });
                            };
                            match dyn_in {
                                DynamicStepInput::Table { name, .. } => {
                                    let val = resolve_sample_table(
                                        base,
                                        guidance_spec.as_ref().map(|(g, _)| *g),
                                        name,
                                        step_info.index(),
                                    )?;
                                    in_handles.push(cached_scalar_f32(
                                        &self.host,
                                        &mut scalar_cache,
                                        val,
                                    )?);
                                }
                                DynamicStepInput::Tensor { name, .. } => {
                                    let key = (name.clone(), step_info.index());
                                    let hid = if let Some(&existing) = tensor_table_cache.get(&key)
                                    {
                                        existing
                                    } else {
                                        let ht = base
                                            .resolve_tensor_table(name, step_info.index())?
                                            .clone();
                                        let (new_hid, _, _) =
                                            self.host.borrow_mut().import_host_tensor(ht)?;
                                        if preupload_tensor_tables {
                                            tensor_table_cache.insert(key, new_hid);
                                        } else {
                                            step_ephemeral_handles.push(new_hid);
                                        }
                                        new_hid
                                    };
                                    in_handles.push(hid);
                                }
                                DynamicStepInput::Noise(req) => {
                                    let noise_stream = base.noise_stream().ok_or_else(|| {
                                        AuthorError::InvalidOp {
                                            op: mode.op_name().into(),
                                            detail: "Step::noise requires with_noise(NoiseStream); refusing implicit seed 0".into(),
                                        }
                                    })?;
                                    let spec = noise_stream.step_spec(
                                        req.slot,
                                        step_info.schedule_index(),
                                        req.stage,
                                        &req.shape,
                                        req.dtype,
                                    );
                                    let (nhid, _, _) = self.host.borrow_mut().create_noise(&spec)?;
                                    step_ephemeral_handles.push(nhid);
                                    in_handles.push(nhid);
                                }
                            }
                        }
                        Ok(())
                    })();
                    if let Err(err) = build_res {
                        let mut h = self.host.borrow_mut();
                        for eh in step_ephemeral_handles {
                            h.release_handle(eh);
                        }
                        return Err(err);
                    }

                    let run_res = self
                        .host
                        .borrow_mut()
                        .run_graph_handles(&case.graph, &in_handles);
                    let outs = match run_res {
                        Ok(outs) => {
                            // Synchronize device compute completion per denoising step BEFORE
                            // releasing step ephemerals or emitting `on_progress` so resident
                            // CUDA Graph replays (e.g. MiniMax-H3 `nvfp4` fitting in 16 GiB
                            // VRAM without CPU-offload layer sync) report true per-step GPU
                            // completion and never trip `busy_without_progress_timeout`.
                            if let Err(err) = self.host.borrow_mut().sync_compute() {
                                let mut h = self.host.borrow_mut();
                                for eh in step_ephemeral_handles {
                                    h.release_handle(eh);
                                }
                                let tentative_ids: Vec<u64> = outs.iter().map(|r| r.0).collect();
                                h.abort_state_group(&state_slot_ids, &tentative_ids);
                                return Err(err);
                            }
                            let mut h = self.host.borrow_mut();
                            for eh in step_ephemeral_handles {
                                h.release_handle(eh);
                            }
                            outs
                        }
                        Err(err) => {
                            let mut h = self.host.borrow_mut();
                            for eh in step_ephemeral_handles {
                                h.release_handle(eh);
                            }
                            h.abort_state_group(&state_slot_ids, &[]);
                            return Err(err);
                        }
                    };

                    let tentative_ids: Vec<u64> = outs.iter().map(|r| r.0).collect();
                    let updates: Vec<(u64, u64, u64)> = state_slot_ids
                        .iter()
                        .enumerate()
                        .map(|(i, &sid)| (sid, state_version, outs[i].0))
                        .collect();
                    let commit_res = self.host.borrow_mut().commit_state_group(&updates, None);
                    let new_versions = match commit_res {
                        Ok(vs) => vs,
                        Err(err) => {
                            self.host
                                .borrow_mut()
                                .abort_state_group(&state_slot_ids, &tentative_ids);
                            return Err(err);
                        }
                    };

                    cur_state_tensors = outs
                        .into_iter()
                        .map(|rec| self.wrap_tensor(rec, None))
                        .collect();
                    state_version = new_versions[0];
                    if has_apg_mom && is_guided {
                        apg_seen_guided = true;
                    }
                    self.host.borrow_mut().reclaim_dropped_handles();

                    let global_step = base.global_step_index(step_pos);
                    let global_total = base.global_total_steps();
                    if let Some(stage) = base.progress_stage() {
                        self.sampled(global_step.saturating_add(1), global_total, stage, resumable);
                    }
                    if resumable
                        && self.check_yield_at_step(global_step, global_total)?
                            == YieldCheck::YieldNow
                    {
                        paused_at = Some((global_step.saturating_add(1), global_total));
                        break;
                    }
                    let _ = self
                        .host
                        .borrow_mut()
                        .maybe_yield_step(global_step, global_total)?;
                }
                Ok(())
            })();
        }

        // Retire temporary writer slots, cached scalars/tensor rows, and conditioning ephemerals
        // while keeping the committed state tensor(s) alive.
        {
            let mut h = self.host.borrow_mut();
            for sid in state_slot_ids {
                h.drop_state(sid);
            }
            for (_, hid) in scalar_cache {
                h.release_handle(hid);
            }
            for (_, hid) in i64_cache {
                h.release_handle(hid);
            }
            for (_, hid) in tensor_table_cache {
                h.release_handle(hid);
            }
        }
        self.release_ephemeral(&cond_ephemeral);

        if let Err(err) = loop_res {
            drop(cur_state_tensors);
            self.host.borrow_mut().reclaim_dropped_handles();
            return Err(err);
        }
        if let Some((next_step, total_steps)) = paused_at {
            self.host.borrow_mut().reclaim_dropped_handles();
            return Ok(SampleOutcome::Paused {
                state_tensors: cur_state_tensors,
                next_step,
                total_steps,
            });
        }

        let completed = mode.finish_completed(cur_state_tensors)?;
        self.host.borrow_mut().reclaim_dropped_handles();
        Ok(SampleOutcome::Completed(completed))
    }

    /// Eagerly submit a typed child operation onto the host [`ChildDispatcher`] (`cr-434` §8).
    /// Never accepts closures or request-scoped `Tensor<'r>`.
    pub fn spawn<I, O>(&mut self, op: Operation<I, O>, args: I) -> Child<'r, O>
    where
        O: DeserializeOwned + 'r,
    {
        let dispatcher_call_index = self
            .host
            .borrow()
            .child_dispatcher()
            .and_then(|d| d.next_call_index());
        let call_index =
            dispatcher_call_index.unwrap_or_else(|| self.host.borrow_mut().next_child_id());
        let h = self.host.borrow();
        let cancel_token = h.cancel_token();
        let wait_permit = h.child_wait_permit();
        let dispatcher = h.child_dispatcher();
        let child = spawn_via_dispatcher(call_index, op, args, &cancel_token, dispatcher, wait_permit);
        match h.artifact_store() {
            Ok(store) => child.attach_artifacts(&store),
            Err(_) => child,
        }
    }
}

trait SampleMode<'r> {
    type Output;

    fn op_name(&self) -> &'static str;
    fn base_sampler(&self) -> &Sampler;
    fn guidance_spec(&self) -> Option<(Guidance, Interval)>;
    fn has_apg_mom(&self) -> bool;
    fn build_steps(&self) -> Vec<StepInfo>;
    fn extra_step_scalars_len(&self) -> usize;
    fn preupload_extra_step_scalars(
        &self,
        host: &SharedHost<'_>,
        scalar_cache: &mut HashMap<u32, u64>,
        step_pos: usize,
    ) -> AuthorResult<Vec<u64>>;
    fn fixed_input_descs(
        &self,
        state_count: usize,
        scalar_f32_desc: &TensorDesc,
        cond_descs: &[TensorDesc],
    ) -> Vec<(String, TensorDesc)>;
    #[allow(clippy::too_many_arguments)]
    fn record_step_body<'g>(
        &self,
        ops: &Ops<'g>,
        vals: &[Value<'g>],
        step_info: &StepInfo,
        is_guided: bool,
        is_terminal: bool,
        apg_first: bool,
        state_count: usize,
    ) -> AuthorResult<(Vec<Value<'g>>, StepFactReads, BTreeMap<ValId, i64>)>;
    fn validate_outputs(&self, graph: &OpGraph, state_count: usize) -> AuthorResult<()>;
    fn finish_completed(&self, cur_state_tensors: Vec<Tensor<'r>>) -> AuthorResult<Self::Output>;
}

struct SingleStreamSampleMode<'m, C, F> {
    sampler: &'m Sampler,
    cond: &'m C,
    predict: F,
    guidance_spec: Option<(Guidance, Interval)>,
    hist_len: usize,
    has_apg_mom: bool,
    latent_desc: TensorDesc,
    f32_desc: TensorDesc,
}

impl<'r, 'm, C, F> SampleMode<'r> for SingleStreamSampleMode<'m, C, F>
where
    C: Conditioning<'r>,
    F: for<'g> Fn(&Ops<'g>, Value<'g>, &Step<'g>, C::Values<'g>) -> AuthorResult<C::Pred<'g>>,
{
    type Output = Tensor<'r>;

    fn op_name(&self) -> &'static str {
        "Request::sample"
    }

    fn base_sampler(&self) -> &Sampler {
        self.sampler
    }

    fn guidance_spec(&self) -> Option<(Guidance, Interval)> {
        self.guidance_spec.clone()
    }

    fn has_apg_mom(&self) -> bool {
        self.has_apg_mom
    }

    fn build_steps(&self) -> Vec<StepInfo> {
        self.sampler.steps().collect()
    }

    fn extra_step_scalars_len(&self) -> usize {
        0
    }

    fn preupload_extra_step_scalars(
        &self,
        _host: &SharedHost<'_>,
        _scalar_cache: &mut HashMap<u32, u64>,
        _step_pos: usize,
    ) -> AuthorResult<Vec<u64>> {
        Ok(Vec::new())
    }

    fn fixed_input_descs(
        &self,
        state_count: usize,
        scalar_f32_desc: &TensorDesc,
        cond_descs: &[TensorDesc],
    ) -> Vec<(String, TensorDesc)> {
        let mut out = Vec::with_capacity(state_count + 4 + cond_descs.len());
        out.push(("x".to_owned(), self.latent_desc.clone()));
        for hi in 0..self.hist_len {
            out.push((format!("hist_{hi}"), self.f32_desc.clone()));
        }
        if self.has_apg_mom {
            out.push(("apg_mom".to_owned(), self.f32_desc.clone()));
        }
        for name in ["sigma", "sigma_next", "dt", "timestep"] {
            out.push((name.to_owned(), scalar_f32_desc.clone()));
        }
        for (ci, cd) in cond_descs.iter().enumerate() {
            out.push((format!("cond_{ci}"), cd.clone()));
        }
        out
    }

    fn record_step_body<'g>(
        &self,
        ops: &Ops<'g>,
        vals: &[Value<'g>],
        step_info: &StepInfo,
        is_guided: bool,
        is_terminal: bool,
        apg_first: bool,
        state_count: usize,
    ) -> AuthorResult<(Vec<Value<'g>>, StepFactReads, BTreeMap<ValId, i64>)> {
        let base_step = state_count;
        let base_cond = base_step + 4;
        let x_val = vals[0];
        let hist_vals = &vals[1..1 + self.hist_len];
        let apg_in_val = self.has_apg_mom.then(|| vals[1 + self.hist_len]);
        let st = Step::for_sample_recording(
            step_info.clone(),
            vals[base_step],
            vals[base_step + 1],
            vals[base_step + 2],
            vals[base_step + 3],
            is_guided,
            is_terminal,
            ops.input_recorder(),
        );
        let guidance_for_rec = self.guidance_spec.as_ref().map(|(g, _)| *g);
        // APG momentum chains across multi-stage evaluations (e.g. Heun).
        let apg_cell = RefCell::new(if apg_first { None } else { apg_in_val });
        let (next_x, next_hist) = self.sampler.integrate_op(
            ops,
            &st,
            x_val,
            hist_vals,
            |stage_st, cur_x| {
                let mut stage_ctx = BindContext::new(
                    &vals[base_cond..],
                    Some(ops.input_recorder()),
                    None,
                );
                let stage_cond = self.cond.bind_values(&mut stage_ctx);
                let raw_pred = (self.predict)(ops, cur_x, stage_st, stage_cond)?;
                let preds = C::into_preds(raw_pred);
                let pred_val = match guidance_for_rec {
                    Some(g) => {
                        let prev_m = *apg_cell.borrow();
                        let (guided_v, next_m) = g.apply_op(ops, stage_st, preds, prev_m)?;
                        *apg_cell.borrow_mut() = next_m;
                        guided_v
                    }
                    None => {
                        if preds.uncond.is_some() {
                            return Err(AuthorError::InvalidOp {
                                op: "Request::sample".into(),
                                detail: "unguided conditioning returned an uncond prediction"
                                    .into(),
                            });
                        }
                        preds.cond
                    }
                };
                Ok(Prediction::from_kind(self.sampler.predicts(), pred_val))
            },
        )?;
        if next_hist.len() != self.hist_len {
            return Err(AuthorError::InvalidOp {
                op: "Request::sample".into(),
                detail: format!(
                    "sampler returned {} history tensors, expected {}",
                    next_hist.len(),
                    self.hist_len
                ),
            });
        }
        let facts = st.facts_snapshot();
        let auto_i64 = ops.input_recorder().auto_i64_inputs();
        let mut outs = Vec::with_capacity(state_count);
        outs.push(next_x);
        outs.extend(next_hist);
        if let Some(fallback_m) = apg_in_val {
            let final_m = apg_cell.into_inner().unwrap_or(fallback_m);
            outs.push(final_m);
        }
        Ok((outs, facts, auto_i64))
    }

    fn validate_outputs(&self, graph: &OpGraph, state_count: usize) -> AuthorResult<()> {
        if graph.outputs.len() != state_count {
            return Err(AuthorError::InvalidOp {
                op: "Request::sample".into(),
                detail: format!(
                    "sample graph produced {} outputs, expected {state_count}",
                    graph.outputs.len()
                ),
            });
        }
        let out0_desc = graph.value_desc(graph.outputs[0]).ok_or_else(|| AuthorError::InvalidOp {
            op: "Request::sample".into(),
            detail: "missing next latent descriptor".into(),
        })?;
        if *out0_desc != self.latent_desc {
            return Err(AuthorError::InvalidShape {
                op: "Request::sample".into(),
                detail: format!("sample output {out0_desc:?} != latent {:?}", self.latent_desc),
            });
        }
        Ok(())
    }

    fn finish_completed(&self, cur_state_tensors: Vec<Tensor<'r>>) -> AuthorResult<Self::Output> {
        cur_state_tensors
            .into_iter()
            .next()
            .ok_or_else(|| AuthorError::InvalidOp {
                op: "Request::sample".into(),
                detail: "missing final denoised latent".into(),
            })
    }
}

struct MultiStreamSampleMode<'m, C, F> {
    sampler: &'m MultiStreamSampler,
    cond: &'m C,
    predict: F,
    stream_descs: Vec<TensorDesc>,
}

impl<'r, 'm, C, F> SampleMode<'r> for MultiStreamSampleMode<'m, C, F>
where
    C: Bindings<'r>,
    F: for<'g> Fn(
        &Ops<'g>,
        &[Value<'g>],
        &Step<'g>,
        C::Values<'g>,
    ) -> AuthorResult<Vec<Option<Value<'g>>>>,
{
    type Output = Vec<Tensor<'r>>;

    fn op_name(&self) -> &'static str {
        "Request::sample_streams"
    }

    fn base_sampler(&self) -> &Sampler {
        self.sampler.base()
    }

    fn guidance_spec(&self) -> Option<(Guidance, Interval)> {
        None
    }

    fn has_apg_mom(&self) -> bool {
        false
    }

    fn build_steps(&self) -> Vec<StepInfo> {
        self.sampler
            .base()
            .steps()
            .enumerate()
            .map(|(i, s)| s.with_stream_active_mask(self.sampler.stream_active_mask(i)))
            .collect()
    }

    fn extra_step_scalars_len(&self) -> usize {
        self.stream_descs.len()
    }

    fn preupload_extra_step_scalars(
        &self,
        host: &SharedHost<'_>,
        scalar_cache: &mut HashMap<u32, u64>,
        step_pos: usize,
    ) -> AuthorResult<Vec<u64>> {
        let mut per_stream = Vec::with_capacity(self.stream_descs.len());
        for sched in self.sampler.stream_schedules() {
            let dt_k = sched.dt_at(step_pos)?;
            per_stream.push(cached_scalar_f32(host, scalar_cache, dt_k)?);
        }
        Ok(per_stream)
    }

    fn fixed_input_descs(
        &self,
        state_count: usize,
        scalar_f32_desc: &TensorDesc,
        cond_descs: &[TensorDesc],
    ) -> Vec<(String, TensorDesc)> {
        let mut out = Vec::with_capacity(state_count + 4 + state_count + cond_descs.len());
        for (k, sd) in self.stream_descs.iter().enumerate() {
            out.push((format!("x_{k}"), sd.clone()));
        }
        for name in ["sigma", "sigma_next", "dt", "timestep"] {
            out.push((name.to_owned(), scalar_f32_desc.clone()));
        }
        for k in 0..state_count {
            out.push((format!("stream_dt_{k}"), scalar_f32_desc.clone()));
        }
        for (ci, cd) in cond_descs.iter().enumerate() {
            out.push((format!("cond_{ci}"), cd.clone()));
        }
        out
    }

    fn record_step_body<'g>(
        &self,
        ops: &Ops<'g>,
        vals: &[Value<'g>],
        step_info: &StepInfo,
        _is_guided: bool,
        is_terminal: bool,
        _apg_first: bool,
        state_count: usize,
    ) -> AuthorResult<(Vec<Value<'g>>, StepFactReads, BTreeMap<ValId, i64>)> {
        let base_step = state_count;
        let base_stream_dt = base_step + 4;
        let base_cond = base_stream_dt + state_count;
        let cur_xs = &vals[0..state_count];
        let dt_vals = &vals[base_stream_dt..base_stream_dt + state_count];
        let st = Step::for_sample_recording(
            step_info.clone(),
            vals[base_step],
            vals[base_step + 1],
            vals[base_step + 2],
            vals[base_step + 3],
            false,
            is_terminal,
            ops.input_recorder(),
        );
        let mut cond_ctx = BindContext::new(&vals[base_cond..], Some(ops.input_recorder()), None);
        let cond_vals = self.cond.bind_values(&mut cond_ctx);
        let preds = (self.predict)(ops, cur_xs, &st, cond_vals)?;
        if preds.len() != state_count {
            return Err(AuthorError::InvalidOp {
                op: "Request::sample_streams".into(),
                detail: format!(
                    "predict returned {} stream predictions, expected {state_count}",
                    preds.len()
                ),
            });
        }
        let mut outs = Vec::with_capacity(state_count);
        for k in 0..state_count {
            outs.push(apply_stream_euler_update_op(
                ops, cur_xs[k], preds[k], dt_vals[k],
            )?);
        }
        let facts = st.facts_snapshot();
        let auto_i64 = ops.input_recorder().auto_i64_inputs();
        Ok((outs, facts, auto_i64))
    }

    fn validate_outputs(&self, graph: &OpGraph, state_count: usize) -> AuthorResult<()> {
        if graph.outputs.len() != state_count {
            return Err(AuthorError::InvalidOp {
                op: "Request::sample_streams".into(),
                detail: format!(
                    "sample_streams graph produced {} outputs, expected {state_count}",
                    graph.outputs.len()
                ),
            });
        }
        for (k, &out_vid) in graph.outputs.iter().enumerate() {
            let out_desc = graph.value_desc(out_vid).ok_or_else(|| AuthorError::InvalidOp {
                op: "Request::sample_streams".into(),
                detail: format!("missing output descriptor for stream {k}"),
            })?;
            if *out_desc != self.stream_descs[k] {
                return Err(AuthorError::InvalidShape {
                    op: "Request::sample_streams".into(),
                    detail: format!(
                        "stream {k} output {out_desc:?} != initial {:?}",
                        self.stream_descs[k]
                    ),
                });
            }
        }
        Ok(())
    }

    fn finish_completed(&self, cur_state_tensors: Vec<Tensor<'r>>) -> AuthorResult<Self::Output> {
        Ok(cur_state_tensors)
    }
}

fn collect_ordered_dynamic_inputs(
    op_name: &str,
    graph: &OpGraph,
    base_len: usize,
    dynamic_sink: &BTreeMap<ValId, ResolvedDynamicInput>,
    auto_i64: &BTreeMap<ValId, i64>,
) -> AuthorResult<Vec<ResolvedDynamicInput>> {
    let extra_ids = graph.inputs.get(base_len..).unwrap_or(&[]);
    let mut out = Vec::with_capacity(extra_ids.len());
    for &vid in extra_ids {
        if let Some(item) = dynamic_sink.get(&vid) {
            out.push(item.clone());
        } else if let Some(&v) = auto_i64.get(&vid) {
            out.push(ResolvedDynamicInput::ScalarI64(v));
        } else {
            return Err(AuthorError::InvalidOp {
                op: op_name.into(),
                detail: format!("unmatched dynamic graph input {vid:?}"),
            });
        }
    }
    Ok(out)
}

fn lineage_for_dynamic_input(item: &ResolvedDynamicInput) -> [u8; 32] {
    match item {
        ResolvedDynamicInput::ScalarF32(v) => lineage_for_scalar_f32(*v),
        ResolvedDynamicInput::ScalarI64(v) => lineage_for_scalar_i64(*v),
        ResolvedDynamicInput::Tensor(ht) => lineage_for_host_tensor("step_tensor", ht, None),
        ResolvedDynamicInput::Noise(spec) => spec.lineage_digest(),
    }
}

/// From so many bytes on it's worth the few milliseconds of launching a pass's kernels one by one, or of capturing a
/// step's graph anew for the next request, that its working memory doesn't hold a second copy of them.
const WORTH_HOLDING_ONCE: u64 = 512 << 20;

fn held_once(graph: &OpGraph, vals: BTreeSet<ValId>) -> Option<BTreeSet<ValId>> {
    let bytes = vals.iter().filter_map(|&val| graph.value_desc(val)?.byte_len().ok());
    (bytes.sum::<u64>() >= WORTH_HOLDING_ONCE).then_some(vals)
}

/// What a pass makes for later ones and is done with before it ends, such as each block's keys and values.
fn large_outputs_leave(graph: OpGraph) -> OpGraph {
    // No merged step makes an output of these.
    let own_step = |op: &OpKind| {
        matches!(op, OpKind::QkNormRope { .. } | OpKind::Reshape { .. } | OpKind::Slice { .. } | OpKind::Permute { .. })
    };
    let read: BTreeSet<ValId> = graph.nodes.iter().flat_map(|node| node.inputs.iter().copied()).collect();
    let made: BTreeSet<ValId> = graph
        .nodes
        .iter()
        .filter(|node| own_step(&node.op))
        .flat_map(|node| node.outputs.iter().copied())
        .filter(|val| read.contains(val) && graph.outputs.contains(val))
        .collect();
    match held_once(&graph, made) {
        Some(leaving) => graph.with_leaving(leaving).with_room_beside(),
        None => graph,
    }
}

fn materialize_bound_handles_raw<'r>(
    host: &SharedHost<'r>,
    items: &[BoundInput<'r>],
) -> AuthorResult<(Vec<u64>, Vec<u64>)> {
    let mut handles = Vec::with_capacity(items.len());
    let mut ephemeral = Vec::new();
    for item in items {
        match item {
            BoundInput::Tensor(t) => handles.push(t.handle_id),
            BoundInput::ScalarF32(v) => {
                let scalar_res = host.borrow_mut().create_scalar_f32(*v);
                match scalar_res {
                    Ok((hid, _, _)) => {
                        ephemeral.push(hid);
                        handles.push(hid);
                    }
                    Err(e) => {
                        release_ephemeral_raw(host, &ephemeral);
                        return Err(e);
                    }
                }
            }
            BoundInput::ScalarI64(v) => {
                let scalar_res = host.borrow_mut().create_scalar_i64(*v);
                match scalar_res {
                    Ok((hid, _, _)) => {
                        ephemeral.push(hid);
                        handles.push(hid);
                    }
                    Err(e) => {
                        release_ephemeral_raw(host, &ephemeral);
                        return Err(e);
                    }
                }
            }
            BoundInput::TokensI32(ids) => {
                let mut bytes = Vec::with_capacity(ids.len() * 4);
                for &id in ids {
                    bytes.extend_from_slice(&id.to_le_bytes());
                }
                let ht = match HostTensor::from_raw(
                    TensorDesc::contiguous(vec![ids.len()], DType::I32),
                    bytes,
                ) {
                    Ok(ht) => ht,
                    Err(e) => {
                        release_ephemeral_raw(host, &ephemeral);
                        return Err(e);
                    }
                };
                let imp_res = host.borrow_mut().import_host_tensor(ht);
                match imp_res {
                    Ok((hid, _, _)) => {
                        ephemeral.push(hid);
                        handles.push(hid);
                    }
                    Err(e) => {
                        release_ephemeral_raw(host, &ephemeral);
                        return Err(e);
                    }
                }
            }
        }
    }
    Ok((handles, ephemeral))
}

fn materialize_dynamic_inputs_raw<'r>(
    host: &SharedHost<'r>,
    dynamic: &[ResolvedDynamicInput],
    handles: &mut Vec<u64>,
    ephemeral: &mut Vec<u64>,
) -> AuthorResult<()> {
    for item in dynamic {
        let rec = match item {
            ResolvedDynamicInput::ScalarF32(v) => host.borrow_mut().create_scalar_f32(*v),
            ResolvedDynamicInput::ScalarI64(v) => host.borrow_mut().create_scalar_i64(*v),
            ResolvedDynamicInput::Tensor(ht) => host.borrow_mut().import_host_tensor(ht.clone()),
            ResolvedDynamicInput::Noise(spec) => host.borrow_mut().create_noise(spec),
        };
        match rec {
            Ok((hid, _, _)) => {
                ephemeral.push(hid);
                handles.push(hid);
            }
            Err(e) => {
                release_ephemeral_raw(host, ephemeral);
                ephemeral.clear();
                return Err(e);
            }
        }
    }
    Ok(())
}

fn release_ephemeral_raw<'r>(host: &SharedHost<'r>, ephemeral: &[u64]) {
    let mut h = host.borrow_mut();
    for &hid in ephemeral {
        h.release_handle(hid);
    }
}

fn cached_scalar_f32(
    host: &SharedHost<'_>,
    cache: &mut HashMap<u32, u64>,
    value: f32,
) -> AuthorResult<u64> {
    let bits = value.to_bits();
    if let Some(&hid) = cache.get(&bits) {
        return Ok(hid);
    }
    let (hid, _, _) = host.borrow_mut().create_scalar_f32(value)?;
    cache.insert(bits, hid);
    Ok(hid)
}

fn cached_scalar_i64(
    host: &SharedHost<'_>,
    cache: &mut HashMap<i64, u64>,
    value: i64,
) -> AuthorResult<u64> {
    if let Some(&hid) = cache.get(&value) {
        return Ok(hid);
    }
    let (hid, _, _) = host.borrow_mut().create_scalar_i64(value)?;
    cache.insert(value, hid);
    Ok(hid)
}

fn resolve_sample_table(
    sampler: &Sampler,
    guidance: Option<Guidance>,
    name: &str,
    step_index: usize,
) -> AuthorResult<f32> {
    match (name, guidance) {
        (
            "__guidance_scale",
            Some(
                Guidance::Cfg { scale }
                | Guidance::CfgZeroStar { scale, .. }
                | Guidance::Apg { scale, .. },
            ),
        ) => Ok(scale),
        (
            "__guidance_scale_minus_1",
            Some(
                Guidance::Cfg { scale }
                | Guidance::CfgZeroStar { scale, .. }
                | Guidance::Apg { scale, .. },
            ),
        ) => Ok(scale - 1.0),
        ("__apg_momentum", Some(Guidance::Apg { momentum, .. })) => Ok(momentum),
        ("__apg_norm_threshold", Some(Guidance::Apg { norm_threshold, .. })) => Ok(norm_threshold),
        _ => sampler.resolve_table_value(name, step_index),
    }
}

// ============================================================================
// SessionRequestHost
// ============================================================================

type StageFn<'a> = Box<dyn FnMut(&str) + 'a>;
type ProgressFn<'a> = Box<dyn FnMut(usize, usize, &str) + 'a>;
type PreviewSinkFn<'a> = Box<dyn FnMut(&dyn Artifact, &ArtifactStore) -> AuthorResult<()> + 'a>;
type TextDeltaFn<'a> = Box<dyn FnMut(&TextDelta) + 'a>;
type RelieveVramFn<'a> = Box<dyn FnMut(u64, bool) + 'a>;
type ReleaseEphemeraFn<'a> = Box<dyn FnMut() + 'a>;
#[cfg(any(test, feature = "test-hooks"))]
type MemoryPhaseObserverFn<'a> = Box<dyn FnMut(MemoryPhase) + 'a>;

/// Pluggable rank & host-byte collective transport attached to
/// [`SessionRequestHost::with_ulysses_transport`] (defaults to the underlying
/// `AuthorSession`'s `ProcessGroup` when unset).
pub trait UlyssesTransport {
    fn ulysses_rank(&self) -> UlyssesRankConfig;

    fn ulysses_broadcast_bytes(&mut self, rank0_payload: Option<&[u8]>) -> AuthorResult<Vec<u8>>;

    fn ulysses_gather_bytes_ragged(
        &mut self,
        local_payload: &[u8],
        rank_byte_counts: &[usize],
    ) -> AuthorResult<Option<Vec<u8>>> {
        if !self.ulysses_rank().is_distributed() {
            return Ok(Some(local_payload.to_vec()));
        }
        let _ = rank_byte_counts;
        Err(AuthorError::InvalidOp {
            op: "Distributed::gather_bytes_ragged".into(),
            detail: "ragged gather is not implemented on this UlyssesTransport".into(),
        })
    }

    fn ulysses_send_bytes(&mut self, dst_rank: usize, payload: &[u8]) -> AuthorResult<()> {
        Err(AuthorError::InvalidOp {
            op: "Distributed::send_bytes".into(),
            detail: format!(
                "point-to-point send to rank {dst_rank} ({} bytes) requires a distributed transport",
                payload.len()
            ),
        })
    }

    fn ulysses_recv_bytes(&mut self, src_rank: usize, byte_len: usize) -> AuthorResult<Vec<u8>> {
        Err(AuthorError::InvalidOp {
            op: "Distributed::recv_bytes".into(),
            detail: format!(
                "point-to-point recv from rank {src_rank} ({byte_len} bytes) requires a distributed transport"
            ),
        })
    }
}

/// Host-side per-step logit filter & state machine (e.g. `llguidance` constrained JSON Schema
/// decoding) attached to [`SessionRequestHost::with_logit_filter`] without coupling `strassen`
/// to external grammar crates (`cr-445`). It runs before the request's own [`Grammar`](crate::author::llm::Grammar), which picks
/// from what it leaves.
pub trait LlmLogitFilter {
    fn mask_logits(&mut self, logits: &mut [f32]) -> AuthorResult<()>;
    fn commit_token(&mut self, token_id: u32) -> AuthorResult<()>;
}

enum TextRoleSlot<'a> {
    Shared(Arc<dyn TextEncoderRole>),
    Scoped(Box<dyn TextEncoderRole + 'a>),
}

impl TextRoleSlot<'_> {
    fn as_role(&self) -> &dyn TextEncoderRole {
        match self {
            Self::Shared(arc) => arc.as_ref(),
            Self::Scoped(boxed) => boxed.as_ref(),
        }
    }
}

struct StateBinding {
    slot_id: StateSlotId,
    handle_id: u64,
    desc: TensorDesc,
}

/// Host-side execution seam backed directly by one worker-owned [`AuthorSession`],
/// [`crate::exec::DeviceTensorStore`] (`#5389`), [`ArtifactStore`] (`API-REVISION.md` A11),
/// role-bound [`TextEncoderRole`]s (`A10`), and [`ChildDispatcher`] (`#5390`).
pub struct SessionRequestHost<'a> {
    session: &'a mut AuthorSession,
    encoder_parent: Option<&'a mut AuthorSession>,
    resolver: Option<&'a dyn WeightResolver>,
    empty_resolver: MemoryWeightResolver,
    default_slot: String,
    lane: LaneState,
    child_dispatcher: Option<Arc<dyn ChildDispatcher>>,
    wait_permit: Option<Arc<dyn ChildWaitPermit>>,
    yield_gate: Option<Arc<StepYieldGate>>,
    /// Weights copied to the card in all, as of the last step of a sampler.
    weights_copied: u64,
    resume_checkpoint: Option<Arc<[u8]>>,
    text_roles: BTreeMap<String, TextRoleSlot<'a>>,
    slot_configs: BTreeMap<String, serde_json::Value>,
    tokenizers: BTreeMap<String, Tokenizer>,
    declared_roles: BTreeSet<String>,
    role_adapters: BTreeMap<String, Vec<String>>,
    next_id: u64,
    /// Tells its handles from other requests'.
    nonce: u64,
    handles: HashMap<u64, DeviceTensorId>,
    states: HashMap<u64, StateBinding>,
    kv_caches: HashMap<u64, TieredKvStore>,
    drop_queue: Arc<Mutex<Vec<u64>>>,
    state_drop_queue: Arc<Mutex<Vec<u64>>>,
    kv_drop_queue: Arc<Mutex<Vec<u64>>>,
    reusable_commit_queue: Arc<Mutex<Vec<(ReusableResultKey, Vec<u64>)>>>,
    run_io_history: Vec<(u64, u64)>,
    last_graph_output_backings: Vec<(u64, DeviceTensorId)>,
    transfer_totals: RequestTransferTotals,
    #[cfg(any(test, feature = "test-hooks"))]
    capture_prefill_logits: bool,
    #[cfg(any(test, feature = "test-hooks"))]
    last_prefill_logits: Option<Vec<f32>>,
    #[cfg(any(test, feature = "test-hooks"))]
    capture_draft_proposals: bool,
    #[cfg(any(test, feature = "test-hooks"))]
    draft_proposals_log: Vec<(usize, Vec<u32>, Option<Vec<f32>>)>,
    #[cfg(any(test, feature = "test-hooks"))]
    simulate_kv_host_spilled: bool,
    #[cfg(test)]
    saved_in_ram: bool,
    #[cfg(test)]
    card_bytes: Option<u64>,
    #[cfg(test)]
    free_gpu_override: Option<u64>,
    /// If set, all tensors count as on a GPU, but for the second run's: they went to host memory before it. How many inputs
    /// each run reads where they lie, and how many outputs leave the working memory early.
    #[cfg(test)]
    as_on_card: Option<Vec<(usize, usize)>>,
    #[cfg(any(test, feature = "test-hooks"))]
    speculative_repair_fault: Arc<Mutex<Option<&'static str>>>,
    #[cfg(any(test, feature = "test-hooks"))]
    fail_commit_slot: Arc<Mutex<Option<usize>>>,
    #[cfg(any(test, feature = "test-hooks"))]
    fail_in_place_write: Arc<Mutex<Option<(usize, bool)>>>,
    #[cfg(any(test, feature = "test-hooks"))]
    in_place_write_calls: usize,
    #[cfg(any(test, feature = "test-hooks"))]
    fail_restore_undo: Arc<Mutex<Option<usize>>>,
    #[cfg(any(test, feature = "test-hooks"))]
    restore_undo_calls: Arc<AtomicUsize>,
    #[cfg(test)]
    sync_compute_calls: Arc<AtomicUsize>,
    #[cfg(any(test, feature = "test-hooks"))]
    cancel_reusable_snapshot_after_readback: Option<usize>,
    stage_cb: Option<StageFn<'a>>,
    progress_cb: Option<ProgressFn<'a>>,
    step_cb: Option<ProgressFn<'a>>,
    count_cb: Option<ProgressFn<'a>>,
    preview_sink: Option<PreviewSinkFn<'a>>,
    text_delta_cb: Option<TextDeltaFn<'a>>,
    logit_filter: Option<Box<dyn LlmLogitFilter + 'a>>,
    tap_sink: Option<TapSink>,
    dense_attention: DenseAttention,
    inference_profile: crate::adapter::InferenceProfile,
    attention_backend: Option<crate::adapter::AttentionBackend>,
    work_dir: Option<PathBuf>,
    host_resources: BTreeMap<String, Arc<dyn Any + Send + Sync>>,
    relieve_vram_cb: Option<RelieveVramFn<'a>>,
    release_ephemera_cb: Option<ReleaseEphemeraFn<'a>>,
    ulysses_transport: Option<Box<dyn UlyssesTransport + 'a>>,
    #[cfg(any(test, feature = "test-hooks"))]
    memory_phase_observer: Option<MemoryPhaseObserverFn<'a>>,
    _pg_invoke_guard: Option<crate::engine::ProcessGroupInvokeGuard>,
}

impl<'a> SessionRequestHost<'a> {
    pub fn new(session: &'a mut AuthorSession) -> Self {
        let cancel_token = session.request_spec().cancel_token();
        let pg_invoke_guard = session
            .backend()
            .process_group()
            .map(|pg| pg.enter_invoke());
        let weights_copied = session.backend().stats().weights_copied();
        Self {
            session,
            encoder_parent: None,
            resolver: None,
            empty_resolver: MemoryWeightResolver::new(),
            default_slot: WeightSlot::DEFAULT.to_owned(),
            lane: LaneState::new(cancel_token),
            child_dispatcher: None,
            wait_permit: None,
            yield_gate: None,
            weights_copied,
            resume_checkpoint: None,
            text_roles: BTreeMap::new(),
            slot_configs: BTreeMap::new(),
            tokenizers: BTreeMap::new(),
            declared_roles: BTreeSet::new(),
            role_adapters: BTreeMap::new(),
            next_id: 1,
            nonce: NEXT_REQUEST_NONCE.fetch_add(1, Ordering::Relaxed),
            handles: HashMap::new(),
            states: HashMap::new(),
            kv_caches: HashMap::new(),
            drop_queue: Arc::new(Mutex::new(Vec::new())),
            state_drop_queue: Arc::new(Mutex::new(Vec::new())),
            kv_drop_queue: Arc::new(Mutex::new(Vec::new())),
            reusable_commit_queue: Arc::new(Mutex::new(Vec::new())),
            run_io_history: Vec::new(),
            last_graph_output_backings: Vec::new(),
            transfer_totals: RequestTransferTotals::default(),
            #[cfg(any(test, feature = "test-hooks"))]
            capture_prefill_logits: false,
            #[cfg(any(test, feature = "test-hooks"))]
            last_prefill_logits: None,
            #[cfg(any(test, feature = "test-hooks"))]
            capture_draft_proposals: false,
            #[cfg(any(test, feature = "test-hooks"))]
            draft_proposals_log: Vec::new(),
            #[cfg(any(test, feature = "test-hooks"))]
            simulate_kv_host_spilled: false,
            #[cfg(test)]
            saved_in_ram: false,
            #[cfg(test)]
            card_bytes: None,
            #[cfg(test)]
            free_gpu_override: None,
            #[cfg(test)]
            as_on_card: None,
            #[cfg(any(test, feature = "test-hooks"))]
            speculative_repair_fault: Arc::new(Mutex::new(None)),
            #[cfg(any(test, feature = "test-hooks"))]
            fail_commit_slot: Arc::new(Mutex::new(None)),
            #[cfg(any(test, feature = "test-hooks"))]
            fail_in_place_write: Arc::new(Mutex::new(None)),
            #[cfg(any(test, feature = "test-hooks"))]
            in_place_write_calls: 0,
            #[cfg(any(test, feature = "test-hooks"))]
            fail_restore_undo: Arc::new(Mutex::new(None)),
            #[cfg(any(test, feature = "test-hooks"))]
            restore_undo_calls: Arc::new(AtomicUsize::new(0)),
            #[cfg(test)]
            sync_compute_calls: Arc::new(AtomicUsize::new(0)),
            #[cfg(any(test, feature = "test-hooks"))]
            cancel_reusable_snapshot_after_readback: None,
            stage_cb: None,
            progress_cb: None,
            step_cb: None,
            count_cb: None,
            preview_sink: None,
            text_delta_cb: None,
            logit_filter: None,
            tap_sink: None,
            dense_attention: DenseAttention::default(),
            inference_profile: crate::adapter::InferenceProfile::Quality,
            attention_backend: None,
            work_dir: None,
            host_resources: BTreeMap::new(),
            relieve_vram_cb: None,
            release_ephemera_cb: None,
            ulysses_transport: None,
            #[cfg(any(test, feature = "test-hooks"))]
            memory_phase_observer: None,
            _pg_invoke_guard: pg_invoke_guard,
        }
    }

    pub fn with_resolver(mut self, resolver: &'a dyn WeightResolver) -> Self {
        self.resolver = Some(resolver);
        self
    }

    pub fn with_default_slot(mut self, slot: impl Into<String>) -> Self {
        self.default_slot = slot.into();
        self
    }

    pub fn with_artifact_store(mut self, store: Arc<Mutex<ArtifactStore>>) -> Self {
        self.lane.artifacts = store;
        self
    }

    pub fn with_text_role<E: TextEncoderRole + 'static>(
        mut self,
        role: impl Into<String>,
        encoder: E,
    ) -> Self {
        let role = role.into();
        self.declared_roles.insert(role.clone());
        self.text_roles
            .insert(role, TextRoleSlot::Shared(Arc::new(encoder)));
        self
    }

    pub fn with_text_role_arc(
        mut self,
        role: impl Into<String>,
        encoder: Arc<dyn TextEncoderRole>,
    ) -> Self {
        let role = role.into();
        self.declared_roles.insert(role.clone());
        self.text_roles.insert(role, TextRoleSlot::Shared(encoder));
        self
    }

    pub fn with_text_role_scoped<E: TextEncoderRole + 'a>(
        mut self,
        role: impl Into<String>,
        encoder: E,
    ) -> Self {
        let role = role.into();
        self.declared_roles.insert(role.clone());
        self.text_roles
            .insert(role, TextRoleSlot::Scoped(Box::new(encoder)));
        self
    }

    pub fn with_slot_config<T: Serialize>(
        mut self,
        role: impl Into<String>,
        cfg: &T,
    ) -> AuthorResult<Self> {
        let val = serde_json::to_value(cfg).map_err(|e| AuthorError::InvalidOp {
            op: "SessionRequestHost::with_slot_config".into(),
            detail: e.to_string(),
        })?;
        let role = role.into();
        self.declared_roles.insert(role.clone());
        self.slot_configs.insert(role, val);
        Ok(self)
    }

    pub fn with_slot_config_json(
        mut self,
        role: impl Into<String>,
        cfg: serde_json::Value,
    ) -> Self {
        let role = role.into();
        self.declared_roles.insert(role.clone());
        self.slot_configs.insert(role, cfg);
        self
    }

    pub fn with_tokenizer(mut self, role: impl Into<String>, tokenizer: Tokenizer) -> Self {
        let role = role.into();
        self.declared_roles.insert(role.clone());
        self.tokenizers.insert(role, tokenizer);
        self
    }

    /// Opt into capturing the F32 prefill next-token logits produced by `Request::generate` for
    /// offline parity/qualification dumps (disabled by default; `test-hooks` feature only).
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn with_capture_prefill_logits(mut self, capture: bool) -> Self {
        self.capture_prefill_logits = capture;
        self
    }

    /// Inspect the most recently captured prefill next-token logits (`[vocab_size]` F32).
    #[cfg(any(test, feature = "test-hooks"))]
    #[inline]
    pub fn last_prefill_logits(&self) -> Option<&[f32]> {
        self.last_prefill_logits.as_deref()
    }

    /// Clear any previously captured prefill next-token logits.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn clear_last_prefill_logits(&mut self) {
        self.last_prefill_logits = None;
    }

    pub fn with_declared_role(mut self, role: impl Into<String>) -> Self {
        self.declared_roles.insert(role.into());
        self
    }

    pub fn with_role_adapters(
        mut self,
        role: impl Into<String>,
        adapter_names: impl IntoIterator<Item = impl Into<String>>,
    ) -> Self {
        let role = role.into();
        self.declared_roles.insert(role.clone());
        self.role_adapters
            .insert(role, adapter_names.into_iter().map(Into::into).collect());
        self
    }

    pub fn with_child_dispatcher(mut self, dispatcher: Arc<dyn ChildDispatcher>) -> Self {
        self.child_dispatcher = Some(dispatcher);
        self
    }

    pub fn with_wait_permit(mut self, permit: Arc<dyn ChildWaitPermit>) -> Self {
        // Wrap in `SharedChildWaitPermit` so concurrent `join(c1, c2)` shares ONE underlying
        // release/reacquire cycle instead of failing with "already suspended" (`review-5400-delta` A2).
        self.wait_permit = Some(Arc::new(SharedChildWaitPermit::new(permit)));
        self
    }

    /// Override the `varena::PinnedHostBudget` enforced on streaming video writes/reads in this
    /// host's [`ArtifactStore`] (`review-5400-delta` A13).
    pub fn with_host_budget(self, budget: Arc<varena::PinnedHostBudget>) -> Self {
        if let Ok(mut store) = self.lane.artifacts.lock() {
            store.set_host_budget(budget);
        }
        self
    }

    /// Override the streaming video chunk flush threshold (bytes) on this host's [`ArtifactStore`].
    pub fn with_video_chunk_bytes(self, chunk_bytes: usize) -> Self {
        if let Ok(mut store) = self.lane.artifacts.lock() {
            store.set_video_chunk_bytes(chunk_bytes);
        }
        self
    }

    /// Install the validated dense attention selection for this request.
    pub fn with_dense_attention(mut self, selection: DenseAttention) -> Self {
        self.dense_attention = selection;
        self
    }

    /// Take structured output metadata recorded by the entrypoint via [`Request::set_output_meta`].
    pub fn take_output_meta(&mut self) -> BTreeMap<String, serde_json::Value> {
        std::mem::take(&mut self.lane.output_meta)
    }

    pub fn take_video_meta(&mut self) -> BTreeMap<String, serde_json::Value> {
        std::mem::take(&mut self.lane.video_meta)
    }

    pub fn take_model_override(&mut self) -> Option<String> {
        self.lane.model_override.take()
    }

    pub fn take_warnings(&mut self) -> Vec<serde_json::Value> {
        std::mem::take(&mut self.lane.warnings)
    }

    pub fn take_sidecars(&mut self) -> Vec<SidecarArtifactSpec> {
        std::mem::take(&mut self.lane.sidecars)
    }

    pub fn with_inference_profile(mut self, profile: crate::adapter::InferenceProfile) -> Self {
        self.inference_profile = profile;
        self
    }

    pub fn with_attention_backend(
        mut self,
        backend: Option<crate::adapter::AttentionBackend>,
    ) -> Self {
        self.attention_backend = backend;
        self
    }

    pub fn with_work_dir(mut self, dir: PathBuf) -> Self {
        self.work_dir = Some(dir);
        self
    }

    pub fn with_host_resource_any(
        mut self,
        key: impl Into<String>,
        res: Arc<dyn Any + Send + Sync>,
    ) -> Self {
        self.host_resources.insert(key.into(), res);
        self
    }

    #[cfg(test)]
    pub(crate) fn with_speculative_vram_headroom_bytes(mut self, bytes: Option<u64>) -> Self {
        self.free_gpu_override = bytes;
        self
    }

    /// What a [`KvCache`](crate::exec::kv_cache) may still take of the card.
    fn speculative_vram_headroom_bytes(&self) -> Option<u64> {
        #[cfg(test)]
        if self.free_gpu_override.is_some() {
            return self.free_gpu_override;
        }
        self.session.free_gpu_bytes()
    }
    pub fn with_relieve_vram_cb<F>(mut self, f: F) -> Self
    where
        F: FnMut(u64, bool) + 'a,
    {
        self.relieve_vram_cb = Some(Box::new(f));
        self
    }

    pub fn with_release_ephemera_cb<F>(mut self, f: F) -> Self
    where
        F: FnMut() + 'a,
    {
        self.release_ephemera_cb = Some(Box::new(f));
        self
    }

    /// Attach a custom [`UlyssesTransport`] for distributed rank and host-byte collectives
    /// (overrides the underlying `AuthorSession`'s `ProcessGroup` when set).
    pub fn with_ulysses_transport<T: UlyssesTransport + 'a>(mut self, transport: T) -> Self {
        self.ulysses_transport = Some(Box::new(transport));
        self
    }

    /// Observe every [`MemoryPhase`] passed to `Request::memory_phase` before execution
    /// (`test-hooks` feature only).
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn with_memory_phase_observer<F>(mut self, f: F) -> Self
    where
        F: FnMut(MemoryPhase) + 'a,
    {
        self.memory_phase_observer = Some(Box::new(f));
        self
    }

    /// Enable opt-in activation tapping for both in-graph [`Ops::tap`] and between-graph
    /// [`Request::tap`] (`review-5400-delta` §4 #10). When unset, neither performs host readback.
    pub fn with_tap_sink(mut self, sink: TapSink) -> Self {
        self.session.backend_mut().set_tap_sink(Some(Arc::clone(&sink)));
        self.tap_sink = Some(sink);
        self
    }

    /// Mint a host-only [`DispatchToken`] for sealed `OperationRegistry::dispatch` invocation.
    #[doc(hidden)]
    #[inline]
    pub fn dispatch_token(&self) -> DispatchToken {
        self.session.dispatch_token()
    }

    pub fn with_stage_cb<F>(mut self, f: F) -> Self
    where
        F: FnMut(&str) + 'a,
    {
        self.stage_cb = Some(Box::new(f));
        self
    }

    pub fn with_progress_cb<F>(mut self, f: F) -> Self
    where
        F: FnMut(usize, usize, &str) + 'a,
    {
        self.progress_cb = Some(Box::new(f));
        self
    }

    /// Hears a pausable loop's steps in place of the progress callback.
    pub fn with_step_cb<F>(mut self, f: F) -> Self
    where
        F: FnMut(usize, usize, &str) + 'a,
    {
        self.step_cb = Some(Box::new(f));
        self
    }

    pub fn with_count_cb<F>(mut self, f: F) -> Self
    where
        F: FnMut(usize, usize, &str) + 'a,
    {
        self.count_cb = Some(Box::new(f));
        self
    }

    pub fn with_yield_gate(mut self, gate: Arc<StepYieldGate>) -> Self {
        self.yield_gate = Some(gate);
        self
    }

    pub fn with_resume_checkpoint(mut self, bytes: impl Into<Arc<[u8]>>) -> Self {
        self.resume_checkpoint = Some(bytes.into());
        self
    }

    /// Enable previews on this host by attaching an explicit preview consumer callback.
    /// Without a preview sink, `req.preview_available()` returns `false` and `req.preview(&a)`
    /// refuses with [`AuthorError::Unsupported`].
    pub fn with_preview_sink<F>(mut self, f: F) -> Self
    where
        F: FnMut(&dyn Artifact, &ArtifactStore) -> AuthorResult<()> + 'a,
    {
        self.preview_sink = Some(Box::new(f));
        self
    }

    /// Attach an explicit project / authority scope isolating cross-request reusable LLM KV prefixes.
    pub fn with_authority_scope(mut self, scope: Option<String>) -> Self {
        self.lane.authority_scope = LaneState::normalize_authority_scope(scope);
        self
    }

    /// Attach a live streaming callback fired on every committed [`TextDelta`] during
    /// `Request::generate` (`Stream::Parts`).
    pub fn with_text_delta_cb<F>(mut self, f: F) -> Self
    where
        F: FnMut(&TextDelta) + 'a,
    {
        self.text_delta_cb = Some(Box::new(f));
        self
    }

    /// Attach a per-step constrained-decoding [`LlmLogitFilter`] (e.g. `llguidance` JSON Schema).
    pub fn with_logit_filter<F: LlmLogitFilter + 'a>(mut self, filter: F) -> Self {
        self.logit_filter = Some(Box::new(filter));
        self
    }

    /// Enable recording of speculative draft proposal rounds & first-proposal logits for direct
    /// shifted-target oracle conformance verification (`cr-445` / P4.4).
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn with_capture_draft_proposals(mut self) -> Self {
        self.capture_draft_proposals = true;
        self
    }

    /// Inspect recorded `(round_index, proposals, first_proposal_logits)` entries.
    #[cfg(any(test, feature = "test-hooks"))]
    #[inline]
    pub fn draft_proposals_log(&self) -> &[(usize, Vec<u32>, Option<Vec<f32>>)] {
        &self.draft_proposals_log
    }

    /// Clear recorded draft proposals log.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn clear_draft_proposals_log(&mut self) {
        self.draft_proposals_log.clear();
    }

    /// Inject a one-shot speculative failure at `stage` (`"recurrent_rollback"`, `"draft_repair"`,
    /// ...; any of them out of memory with `_oom` after it) to prove atomic rollback before publication/callbacks (`cr-445` / P4.3).
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn with_speculative_repair_fault(self, stage: &'static str) -> Self {
        if let Ok(mut guard) = self.speculative_repair_fault.lock() {
            *guard = Some(stage);
        }
        self
    }

    /// Shared handle for arming a one-shot speculative repair fault while `Request` borrows host.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn speculative_repair_fault_injector(&self) -> Arc<Mutex<Option<&'static str>>> {
        Arc::clone(&self.speculative_repair_fault)
    }

    /// Simulate host-spilled KV/recurrent handles on CPU hosts for deterministic
    /// `DraftPolicy::Auto` gating tests.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn with_simulated_kv_host_spill(mut self, spilled: bool) -> Self {
        self.simulate_kv_host_spilled = spilled;
        self
    }

    /// What saved chats keep, and a running one still shares, has left the card.
    #[cfg(test)]
    pub(crate) fn with_saved_in_ram(mut self, left: bool) -> Self {
        self.saved_in_ram = left;
        self
    }

    /// A card of `bytes`, on a host without one.
    #[cfg(test)]
    pub(crate) fn with_card_bytes(mut self, bytes: u64) -> Self {
        self.card_bytes = Some(bytes);
        self
    }

    /// Access the host-owned [`ArtifactStore`].
    #[inline]
    pub fn artifact_store(&self) -> &Arc<Mutex<ArtifactStore>> {
        &self.lane.artifacts
    }

    /// Inject a one-shot commit failure on member `slot_index` of the next coupled
    /// `commit_state_group` call to prove atomic rollback of earlier slots (`cr-444` Spec #3).
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn fail_next_commit_on_slot(&mut self, slot_index: usize) {
        if let Ok(mut slot) = self.fail_commit_slot.lock() {
            *slot = Some(slot_index);
        }
    }

    /// Return a shared handle that arms a one-shot commit failure on member `slot_index` even
    /// while a branded `Request<'r>` borrows this host (for rollback & undo-region tests).
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn fail_commit_injector(&self) -> Arc<Mutex<Option<usize>>> {
        Arc::clone(&self.fail_commit_slot)
    }

    /// Return a shared handle that arms a one-shot fault on the `call_idx`-th
    /// `in_place_write_slice` call (`return_err == false` simulates a host decline `Ok(None)`;
    /// `return_err == true` returns `Err(AuthorError::InvalidOp)`).
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn fail_in_place_write_injector(&self) -> Arc<Mutex<Option<(usize, bool)>>> {
        Arc::clone(&self.fail_in_place_write)
    }

    /// Return a shared handle that injects an error on the `undo_idx`-th `restore_undo_region`
    /// call (0-based across the host's lifetime) alongside the counter of attempted restores.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn fail_restore_undo_injector(&self) -> (Arc<Mutex<Option<usize>>>, Arc<AtomicUsize>) {
        (
            Arc::clone(&self.fail_restore_undo),
            Arc::clone(&self.restore_undo_calls),
        )
    }

    /// Deterministically cancel this host's `CancelToken` immediately after reading back unique
    /// output `readback_index` during `snapshot_reusable` (host test hook for cancellation proofs).
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn with_cancel_reusable_snapshot_after_readback(mut self, readback_index: usize) -> Self {
        self.cancel_reusable_snapshot_after_readback = Some(readback_index);
        self
    }

    /// Inspect the number of pending staged `.reusable()` commits queued on this host
    /// (`test-hooks` feature only).
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn reusable_commit_queue_len(&self) -> usize {
        self.reusable_commit_queue
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .len()
    }

    /// Inspect `(backing_id, DeviceTensorId)` pairs produced by the most recent graph execution
    /// (host/conformance telemetry only — keeps internal IDs off public `Tensor<'r>`).
    #[inline]
    pub fn last_graph_output_backings(&self) -> &[(u64, DeviceTensorId)] {
        &self.last_graph_output_backings
    }

    /// Borrow the underlying [`AuthorSession`] (host/conformance telemetry use only).
    #[inline]
    pub fn session(&self) -> &AuthorSession {
        self.session
    }

    /// Mutably borrow the underlying [`AuthorSession`] (host/conformance control use only).
    #[inline]
    pub fn session_mut(&mut self) -> &mut AuthorSession {
        self.session
    }

    /// Inspect `(host_to_device_input_bytes_last_run, device_to_host_output_bytes_last_run)`
    /// recorded after each graph execution on this host (host/conformance telemetry only).
    #[inline]
    pub fn run_io_history(&self) -> &[(u64, u64)] {
        &self.run_io_history
    }

    /// Clear recorded per-run host I/O telemetry (host/conformance telemetry only).
    #[inline]
    pub fn clear_run_io_history(&mut self) {
        self.run_io_history.clear();
    }

    /// Request-wide host transfer totals across imports, readbacks, scalar/noise uploads, and
    /// graph executions (`cr-444` Spec #4).
    #[inline]
    pub fn transfer_totals(&self) -> RequestTransferTotals {
        self.transfer_totals
    }

    /// Reset request-wide transfer counters (conformance/measurement helper).
    #[inline]
    pub fn clear_transfer_totals(&mut self) {
        self.transfer_totals = RequestTransferTotals::default();
    }

    /// Native LLM execution counters (recordings, reuses, in-place KV writes, COW detaches,
    /// bucket grows, and `.reusable()` prefix cache hits/misses — host telemetry only).
    #[inline]
    pub fn llm_stats(&self) -> LlmRuntimeStats {
        self.lane.llm_stats
    }

    /// Reset native LLM execution counters (conformance/measurement helper).
    #[inline]
    pub fn clear_llm_stats(&mut self) {
        self.lane.llm_stats = LlmRuntimeStats::default();
    }

    /// Unique non-marker kernel IDs executed on the underlying [`AuthorSession`].
    #[inline]
    pub fn executed_kernels(&self) -> &BTreeSet<String> {
        self.session.executed_kernels()
    }

    /// Clear recorded executed kernel IDs on the underlying [`AuthorSession`].
    pub fn clear_executed_kernels(&mut self) {
        self.session.clear_executed_kernels();
    }

    /// Peak planned VRAM observed across executed plans on the underlying [`AuthorSession`].
    #[inline]
    pub fn peak_plan_vram_bytes(&self) -> u64 {
        self.session.peak_plan_vram_bytes()
    }

    /// Clear peak planned VRAM telemetry on the underlying [`AuthorSession`].
    pub fn clear_peak_plan_vram_bytes(&mut self) {
        self.session.clear_peak_plan_vram_bytes();
    }

    /// Explicitly drain queued dropped [`Tensor<'r>`] and [`State<'r, S>`] handles right now.
    pub fn reclaim_dropped(&mut self) {
        <Self as RequestHost>::reclaim_dropped_handles(self);
    }

    /// Evict cached reusable LLM prefixes (and matching queued commits) scoped to `project`.
    pub fn forget_llm_prefix_scope(&mut self, project: &str) -> usize {
        <Self as RequestHost>::forget_llm_prefix_scope(self, project)
    }

    /// Borrow only while a separately mounted encoder runs on this worker.
    #[doc(hidden)]
    pub fn with_encoder_parent(
        mut self,
        parent: Option<&'a mut super::session::EncoderParent<'_>>,
    ) -> Self {
        self.encoder_parent = parent.map(|p| &mut *p.0);
        self
    }

    /// Preflight every handle before the first optional transfer. Handle equality includes
    /// store, generation, descriptor and visible length, unlike a bare device address.
    fn snapshot_reusable(&mut self, key: ReusableResultKey, hids: &[u64]) -> Option<()> {
        if self.lane.cancel_token.is_cancelled() {
            return None;
        }
        let mut seen = HashMap::new();
        let mut unique = Vec::new();
        let mut output_alias_indices = Vec::with_capacity(hids.len());
        let mut bytes = 0usize;
        for hid in hids {
            let dev = self.handles.get(hid)?;
            let index = match seen.entry(dev) {
                std::collections::hash_map::Entry::Occupied(entry) => *entry.get(),
                std::collections::hash_map::Entry::Vacant(entry) => {
                    self.session
                        .tensor_store()
                        .validate_handle(dev, None, None, "reusable snapshot")
                        .ok()?;
                    bytes = bytes.checked_add(usize::try_from(dev.byte_len()).ok()?)?;
                    let index = unique.len();
                    unique.push(dev);
                    entry.insert(index);
                    index
                }
            };
            output_alias_indices.push(index);
        }
        let totals = &mut self.transfer_totals;
        totals.memo_attempted_bytes = totals.memo_attempted_bytes.saturating_add(bytes as u64);
        totals.memo_duplicate_handles = totals
            .memo_duplicate_handles
            .saturating_add((hids.len() - unique.len()) as u64);
        let Some(reservation) = self.session.reserve_reusable_result(bytes) else {
            totals.memo_skipped_bytes = totals.memo_skipped_bytes.saturating_add(bytes as u64);
            return None;
        };
        totals.memo_admitted_bytes = totals.memo_admitted_bytes.saturating_add(bytes as u64);
        let charge = Arc::new(reservation);
        let mut unique_outputs = Vec::with_capacity(unique.len());
        for (_idx, dev) in unique.into_iter().enumerate() {
            if self.lane.cancel_token.is_cancelled() {
                return None;
            }
            let payload = self.session.readback_tensor(dev).ok()?;
            if self.session.tensor_store().is_cuda_device(dev) {
                totals.memo_d2h_bytes = totals.memo_d2h_bytes.saturating_add(dev.byte_len());
                totals.host_sync_count = totals.host_sync_count.saturating_add(1);
            }
            if payload.len() as u64 != dev.byte_len() {
                return None;
            }
            unique_outputs.push((dev.desc().clone(), Arc::new(payload)));
            #[cfg(any(test, feature = "test-hooks"))]
            if self.cancel_reusable_snapshot_after_readback == Some(_idx) {
                self.lane.cancel_token.cancel();
            }
        }
        if !self.lane.cancel_token.is_cancelled() {
            self.session.insert_reusable_result(
                key,
                ReusableCachedOutputs {
                    charge,
                    unique_outputs,
                    output_alias_indices,
                },
            );
        }
        Some(())
    }

    fn alloc_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        id
    }

    /// What `run` does with a cache. As long as the card has no room for it, others leave: idle scratch, then weights, those
    /// needed last first.
    fn with_kv_cache<T>(
        &mut self,
        cache_id: u64,
        op: &str,
        mut run: impl FnMut(&mut TieredKvStore, &mut KvExecContext<'_>) -> Result<T, ExecError>,
    ) -> AuthorResult<T> {
        loop {
            let headroom = self.speculative_vram_headroom_bytes();
            let cache = self.kv_caches.get_mut(&cache_id).ok_or_else(|| AuthorError::InvalidOp {
                op: op.into(),
                detail: format!("unknown kv cache {cache_id}"),
            })?;
            let (store, engine) = self.session.backend_mut().tensor_store_and_engine_mut();
            let done = run(cache, &mut KvExecContext::from_engine(store, engine, headroom));
            let lacking = match &done {
                Err(ExecError::OutOfMemory { requested_bytes, short, .. }) if short.memory == Memory::Gpu => *requested_bytes as usize,
                _ => return done.map_err(AuthorError::Exec),
            };
            let backend = self.session.backend_mut();
            let (weights, scratch) = (backend.resident_pinned_bytes(), backend.idle_scratch_bytes());
            backend.reclaim_idle_storage(lacking);
            let left = weights - backend.resident_pinned_bytes();
            if left > 0 {
                tracing::info!("{left} B of weights left the card, as {lacking} B for {op} had no room");
            } else if backend.idle_scratch_bytes() == scratch {
                return done.map_err(AuthorError::Exec);
            }
        }
    }

    fn register_device_handle(&mut self, dev_id: DeviceTensorId) -> HandleRecord {
        let handle_id = self.alloc_id();
        let backing_id = dev_id.id();
        let desc = dev_id.desc().clone();
        self.handles.insert(handle_id, dev_id);
        (handle_id, backing_id, desc)
    }

    fn lookup_device(&self, op: &str, handle_id: u64) -> AuthorResult<&DeviceTensorId> {
        self.handles
            .get(&handle_id)
            .ok_or_else(|| AuthorError::InvalidOp {
                op: op.into(),
                detail: format!("unknown or expired tensor handle {handle_id}"),
            })
    }
}

impl Drop for SessionRequestHost<'_> {
    fn drop(&mut self) {
        // Reacquire any lazily-suspended GPU grant before flushing or freeing GPU handles.
        let _ = <Self as RequestHost>::ensure_device_ready(self);
        // Persist any staged `.reusable()` entries BEFORE releasing handles (`A15`).
        <Self as RequestHost>::flush_reusable_commits(self);
        if self.tap_sink.is_some() {
            self.session.backend_mut().set_tap_sink(None);
        }
        <Self as RequestHost>::reclaim_dropped_handles(self);
        let kv_caches: Vec<TieredKvStore> = self.kv_caches.drain().map(|(_, c)| c).collect();
        for mut cache in kv_caches {
            let (store, _) = self.session.backend_mut().tensor_store_and_engine_mut();
            cache.release_all(store);
        }
        let state_slots: Vec<StateSlotId> = self
            .states
            .drain()
            .map(|(_, binding)| binding.slot_id)
            .collect();
        for slot_id in state_slots {
            let _ = self.session.drop_state(slot_id);
        }
        let dev_handles: Vec<DeviceTensorId> = self.handles.drain().map(|(_, h)| h).collect();
        for handle in dev_handles {
            let _ = self.session.release_tensor(&handle);
        }
    }
}

impl RequestHost for SessionRequestHost<'_> {
    fn request_id(&self) -> u64 {
        self.lane
            .request_id
            .unwrap_or_else(|| self.session.request_spec().request_id)
    }

    fn authority_scope(&self) -> Option<&str> {
        self.lane
            .authority_scope
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
    }

    fn active_stream_item(&self) -> usize {
        self.lane.active_stream_item
    }

    fn set_active_stream_item(&mut self, item: usize) {
        self.lane.active_stream_item = item;
    }

    fn swap_lane(&mut self, lane: &mut LaneState) {
        std::mem::swap(&mut self.lane, lane);
    }

    fn forget_llm_prefix_scope(&mut self, project: &str) -> usize {
        {
            let mut queue = self
                .reusable_commit_queue
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            queue.retain(|(key, _)| {
                !super::session::matches_project(key.authority_scope.as_deref(), project)
            });
        }
        self.session.forget_llm_prefix_scope(project)
    }

    fn backend_residency_counters(&self) -> (u64, u64, u64, u64, u64) {
        let stats = self.session.stats();
        let resident = self.session.backend().resident_pinned_bytes();
        (
            stats.pinned_bytes_uploaded_total,
            stats.pinned_weights_evicted_total,
            resident,
            stats.cuda_graph_captures,
            stats.cuda_graph_replays,
        )
    }

    fn is_cancelled(&self) -> bool {
        self.lane.cancel_token.is_cancelled()
    }

    fn cancel_token(&self) -> CancelToken {
        self.lane.cancel_token.clone()
    }

    fn next_child_id(&mut self) -> u64 {
        self.session.next_child_id()
    }

    fn child_dispatcher(&self) -> Option<&dyn ChildDispatcher> {
        self.child_dispatcher.as_deref()
    }

    fn child_wait_permit(&self) -> Option<Arc<dyn ChildWaitPermit>> {
        self.wait_permit.as_ref().map(Arc::clone)
    }

    fn wait_permit_error(&self) -> Option<AuthorError> {
        self.child_wait_permit()
            .as_deref()
            .and_then(ChildWaitPermit::reacquire_error)
    }

    fn ensure_device_ready(&self) -> AuthorResult<()> {
        if let Some(permit) = self.child_wait_permit() {
            permit.ensure_device_ready()?;
        }
        Ok(())
    }

    fn default_weight_slot(&self) -> &str {
        &self.default_slot
    }

    fn ulysses_rank(&self) -> UlyssesRankConfig {
        if let Some(t) = self.ulysses_transport.as_deref() {
            return t.ulysses_rank();
        }
        self.session.backend().ulysses_rank_config()
    }

    fn weight_resolver(&self) -> &dyn WeightResolver {
        if let Some(r) = self.resolver {
            r
        } else if let Some(store) = self.session.weights() {
            store.as_ref()
        } else {
            &self.empty_resolver
        }
    }

    fn request_loras(&self) -> AuthorResult<Vec<(String, crate::author::AdapterOverlay)>> {
        Ok(self.session.adapter_stack())
    }

    fn swap_request_loras(
        &mut self,
        stack: Vec<(String, crate::author::AdapterOverlay)>,
    ) -> AuthorResult<Vec<(String, crate::author::AdapterOverlay)>> {
        let prev = self.session.adapter_stack();
        if self.session.weights().is_some() {
            self.session.set_adapter_stack(stack)?;
        }
        Ok(prev)
    }

    fn drop_queue(&self) -> Arc<Mutex<Vec<u64>>> {
        Arc::clone(&self.drop_queue)
    }

    fn state_drop_queue(&self) -> Arc<Mutex<Vec<u64>>> {
        Arc::clone(&self.state_drop_queue)
    }

    fn kv_drop_queue(&self) -> Arc<Mutex<Vec<u64>>> {
        Arc::clone(&self.kv_drop_queue)
    }

    fn create_kv_cache(&mut self, cfg: KvCacheConfig) -> AuthorResult<u64> {
        self.ensure_device_ready()?;
        self.reclaim_dropped_handles();
        let store = TieredKvStore::new(cfg).map_err(AuthorError::Exec)?;
        let cache_id = store.cache_id();
        self.kv_caches.insert(cache_id, store);
        Ok(cache_id)
    }

    fn kv_cache_write_layer(
        &mut self,
        cache_id: u64,
        layer: usize,
        k_handle: u64,
        v_handle: u64,
    ) -> AuthorResult<KvTier> {
        self.ensure_device_ready()?;
        self.reclaim_dropped_handles();
        let k_dev = self
            .lookup_device("kv_cache_write_layer(k)", k_handle)?
            .clone();
        let v_dev = self
            .lookup_device("kv_cache_write_layer(v)", v_handle)?
            .clone();
        let headroom = self.speculative_vram_headroom_bytes();
        let cache = self
            .kv_caches
            .get_mut(&cache_id)
            .ok_or_else(|| AuthorError::InvalidOp {
                op: "kv_cache_write_layer".into(),
                detail: format!("unknown kv cache {cache_id}"),
            })?;
        let (store, engine) = self.session.backend_mut().tensor_store_and_engine_mut();
        let mut ctx = KvExecContext::from_engine(store, engine, headroom);
        cache
            .write_layer(&mut ctx, layer, &k_dev, &v_dev)
            .map_err(AuthorError::Exec)
    }

    fn kv_cache_append_layer(
        &mut self,
        cache_id: u64,
        layer: usize,
        k_handle: u64,
        v_handle: u64,
        seq_axis: usize,
    ) -> AuthorResult<KvTier> {
        self.ensure_device_ready()?;
        self.reclaim_dropped_handles();
        let k_dev = self
            .lookup_device("kv_cache_append_layer(k)", k_handle)?
            .clone();
        let v_dev = self
            .lookup_device("kv_cache_append_layer(v)", v_handle)?
            .clone();
        let headroom = self.speculative_vram_headroom_bytes();
        let cache = self
            .kv_caches
            .get_mut(&cache_id)
            .ok_or_else(|| AuthorError::InvalidOp {
                op: "kv_cache_append_layer".into(),
                detail: format!("unknown kv cache {cache_id}"),
            })?;
        let (store, engine) = self.session.backend_mut().tensor_store_and_engine_mut();
        let mut ctx = KvExecContext::from_engine(store, engine, headroom);
        cache
            .append_layer(&mut ctx, layer, &k_dev, &v_dev, seq_axis)
            .map_err(AuthorError::Exec)
    }

    fn kv_cache_prefetch_layer(&mut self, cache_id: u64, layer: usize) -> AuthorResult<()> {
        self.ensure_device_ready()?;
        self.reclaim_dropped_handles();
        let headroom = self.speculative_vram_headroom_bytes();
        let cache = self
            .kv_caches
            .get_mut(&cache_id)
            .ok_or_else(|| AuthorError::InvalidOp {
                op: "kv_cache_prefetch_layer".into(),
                detail: format!("unknown kv cache {cache_id}"),
            })?;
        let (store, engine) = self.session.backend_mut().tensor_store_and_engine_mut();
        let mut ctx = KvExecContext::from_engine(store, engine, headroom);
        cache
            .prefetch_layer(&mut ctx, layer)
            .map_err(AuthorError::Exec)
    }

    fn kv_cache_read_layer(
        &mut self,
        cache_id: u64,
        layer: usize,
    ) -> AuthorResult<(HandleRecord, HandleRecord)> {
        self.ensure_device_ready()?;
        self.reclaim_dropped_handles();
        let name = "kv_cache_read_layer";
        let read = match self.with_kv_cache(cache_id, name, |cache, ctx| cache.read_on_card(ctx, layer)) {
            Err(AuthorError::Exec(ExecError::OutOfMemory { .. })) => {
                self.with_kv_cache(cache_id, name, |cache, ctx| cache.read_layer(ctx, layer))
            }
            read => read,
        };
        let (k_dev, v_dev) = read?;
        let k_rec = self.register_device_handle(k_dev);
        let v_rec = self.register_device_handle(v_dev);
        Ok((k_rec, v_rec))
    }

    fn kv_cache_clear_layer(&mut self, cache_id: u64, layer: usize) -> AuthorResult<()> {
        self.reclaim_dropped_handles();
        let cache = self
            .kv_caches
            .get_mut(&cache_id)
            .ok_or_else(|| AuthorError::InvalidOp {
                op: "kv_cache_clear_layer".into(),
                detail: format!("unknown kv cache {cache_id}"),
            })?;
        let (store, _) = self.session.backend_mut().tensor_store_and_engine_mut();
        cache.clear_layer(store, layer).map_err(AuthorError::Exec)
    }

    fn kv_cache_clear(&mut self, cache_id: u64) -> AuthorResult<()> {
        self.reclaim_dropped_handles();
        let cache = self
            .kv_caches
            .get_mut(&cache_id)
            .ok_or_else(|| AuthorError::InvalidOp {
                op: "kv_cache_clear".into(),
                detail: format!("unknown kv cache {cache_id}"),
            })?;
        let (store, _) = self.session.backend_mut().tensor_store_and_engine_mut();
        cache.clear(store);
        Ok(())
    }

    fn kv_cache_layer_info(
        &self,
        cache_id: u64,
        layer: usize,
    ) -> AuthorResult<Option<KvLayerInfo>> {
        let cache = self
            .kv_caches
            .get(&cache_id)
            .ok_or_else(|| AuthorError::InvalidOp {
                op: "kv_cache_layer_info".into(),
                detail: format!("unknown kv cache {cache_id}"),
            })?;
        cache.layer_info(layer).map_err(AuthorError::Exec)
    }

    fn kv_cache_stats(&self, cache_id: u64) -> AuthorResult<KvCacheStats> {
        let cache = self
            .kv_caches
            .get(&cache_id)
            .ok_or_else(|| AuthorError::InvalidOp {
                op: "kv_cache_stats".into(),
                detail: format!("unknown kv cache {cache_id}"),
            })?;
        Ok(cache.stats())
    }

    fn destroy_kv_cache(&mut self, cache_id: u64) {
        if let Some(mut cache) = self.kv_caches.remove(&cache_id) {
            let (store, _) = self.session.backend_mut().tensor_store_and_engine_mut();
            cache.release_all(store);
        }
    }

    fn reclaim_dropped_handles(&mut self) {
        // A pending cache export can still own the last reference to a result.
        // Keep both queues intact during host-only activity on a parked parent.
        if self.wait_permit.as_ref().is_some_and(|p| p.suspended() || p.reacquire_error().is_some()) {
            return;
        }
        // Persist any staged `.reusable()` entries BEFORE releasing dropped handles (`A15`) so
        // `let y = req.reusable().compute(...).await?; drop(y);` still populates the cache.
        self.flush_reusable_commits();
        // Retire finished/dropped state writer slots first so their backing refcounts drop before
        // handle reclamation checks final release.
        let dropped_caches: Vec<u64> = self
            .kv_drop_queue
            .lock()
            .map(|mut q| std::mem::take(&mut *q))
            .unwrap_or_default();
        for cid in dropped_caches {
            self.destroy_kv_cache(cid);
        }
        let retired_states: Vec<u64> = self
            .state_drop_queue
            .lock()
            .map(|mut q| std::mem::take(&mut *q))
            .unwrap_or_default();
        for state_id in retired_states {
            if let Some(binding) = self.states.remove(&state_id) {
                let _ = self.session.drop_state(binding.slot_id);
            }
        }
        let dropped_handles: Vec<u64> = self
            .drop_queue
            .lock()
            .map(|mut q| std::mem::take(&mut *q))
            .unwrap_or_default();
        for hid in dropped_handles {
            if let Some(dev_id) = self.handles.remove(&hid) {
                let _ = self.session.release_tensor(&dev_id);
            }
        }
    }

    fn reusable_weight_context(&mut self) -> (u64, u64, [u8; 32]) {
        self.session.reusable_weight_context()
    }

    fn reusable_commit_queue(&self) -> Option<Arc<Mutex<Vec<(ReusableResultKey, Vec<u64>)>>>> {
        Some(Arc::clone(&self.reusable_commit_queue))
    }

    fn flush_reusable_commits(&mut self) {
        if self.wait_permit.as_ref().is_some_and(|p| p.suspended() || p.reacquire_error().is_some()) {
            return;
        }
        let pending: Vec<(ReusableResultKey, Vec<u64>)> = self
            .reusable_commit_queue
            .lock()
            .map(|mut q| std::mem::take(&mut *q))
            .unwrap_or_default();
        for (key, hids) in pending {
            if !hids.is_empty() && key.authority_scope.as_deref() == self.authority_scope() {
                let _ = self.snapshot_reusable(key, &hids);
            }
        }
    }

    fn lookup_reusable_handles(
        &mut self,
        key: &ReusableResultKey,
    ) -> AuthorResult<Option<Vec<HandleRecord>>> {
        self.ensure_device_ready()?;
        self.flush_reusable_commits();
        let Some(cached) = self.session.lookup_reusable_result(key) else {
            return Ok(None);
        };
        let mut unique_devs: Vec<DeviceTensorId> = Vec::with_capacity(cached.unique_outputs.len());
        for (desc, bytes) in &cached.unique_outputs {
            match self.session.import_tensor(desc.clone(), bytes) {
                Ok(dev_id) => {
                    if self.session.tensor_store().is_cuda_device(&dev_id) {
                        let totals = &mut self.transfer_totals;
                        totals.memo_h2d_bytes =
                            totals.memo_h2d_bytes.saturating_add(dev_id.byte_len());
                    }
                    unique_devs.push(dev_id);
                }
                Err(err) => {
                    for dev in unique_devs {
                        let _ = self.session.release_tensor(&dev);
                    }
                    return Err(err);
                }
            }
        }
        let mut seen_unique = vec![false; unique_devs.len()];
        let mut retained_extras: Vec<DeviceTensorId> = Vec::new();
        let mut ordered_devs: Vec<DeviceTensorId> =
            Vec::with_capacity(cached.output_alias_indices.len());
        for &u_idx in &cached.output_alias_indices {
            let dev_id = unique_devs[u_idx].clone();
            if seen_unique[u_idx] {
                if let Err(err) = self.session.retain_tensor(&dev_id) {
                    for d in retained_extras {
                        let _ = self.session.release_tensor(&d);
                    }
                    for d in unique_devs {
                        let _ = self.session.release_tensor(&d);
                    }
                    return Err(err);
                }
                retained_extras.push(dev_id.clone());
            } else {
                seen_unique[u_idx] = true;
            }
            ordered_devs.push(dev_id);
        }
        self.last_graph_output_backings.clear();
        let mut results = Vec::with_capacity(ordered_devs.len());
        for dev_id in ordered_devs {
            self.last_graph_output_backings
                .push((dev_id.id(), dev_id.clone()));
            results.push(self.register_device_handle(dev_id));
        }
        Ok(Some(results))
    }

    fn room_beside(&mut self, graph: &OpGraph, wanted: u64) -> AuthorResult<RoomBeside> {
        let (whole, missing) = self.session.whole_bytes(graph)?;
        let on_card = self.session.request_spec().hw_budget.effective_cap_bytes().saturating_sub(whole);
        let needed = missing.saturating_add(wanted);
        if on_card >= wanted && self.speculative_vram_headroom_bytes().is_none_or(|free| free < needed) {
            self.memory_phase(MemoryPhase::PreDecode { min_free_bytes: needed, aggressive: false });
        }
        let now = self.speculative_vram_headroom_bytes().map_or(on_card, |free| free.saturating_sub(missing).min(on_card));
        Ok(RoomBeside { on_card, now, in_ram: varena::most_pinned_host_bytes() })
    }

    fn run_graph_handles(
        &mut self,
        graph: &OpGraph,
        input_handles: &[u64],
    ) -> AuthorResult<Vec<HandleRecord>> {
        #[cfg(test)]
        let on_cpu = self.as_on_card.as_mut().map(|runs| {
            runs.push((graph.in_place.len(), graph.leaving.len()));
            assert_eq!(graph.beside, graph.clone().with_room_beside().beside, "plans leave room for both");
            // The CPU reads copies only.
            graph.clone().with_in_place(BTreeSet::new())
        });
        #[cfg(test)]
        let graph = on_cpu.as_ref().unwrap_or(graph);
        self.ensure_device_ready()?;
        self.reclaim_dropped_handles();
        self.session.backend_mut().yield_gate.clone_from(&self.yield_gate);
        if input_handles.len() != graph.inputs.len() {
            return Err(AuthorError::InvalidOp {
                op: "SessionRequestHost::run_graph_handles".into(),
                detail: format!(
                    "expected {} inputs, got {}",
                    graph.inputs.len(),
                    input_handles.len()
                ),
            });
        }
        let mut input_map: BTreeMap<ValId, ExecInput<'_>> = BTreeMap::new();
        for (&val_id, &hid) in graph.inputs.iter().zip(input_handles) {
            let dev_id = self.lookup_device("run_graph_handles", hid)?.clone();
            let input = match graph.in_place.contains(&val_id) {
                true => ExecInput::DeviceDirect(dev_id),
                false => ExecInput::Device(dev_id),
            };
            input_map.insert(val_id, input);
        }
        let mut output_bindings = BTreeMap::new();
        for out_val in graph.unique_outputs() {
            output_bindings.insert(out_val, ExecOutputBinding::Device);
        }

        let (bound_out, _) = self.session.execute_bound_with_parent(
            graph,
            &input_map,
            &output_bindings,
            true,
            None,
            Drafted::No,
            self.encoder_parent.as_deref_mut(),
        )?;
        let st = self.session.stats();
        let h2d = st.host_to_device_input_bytes_last_run;
        let d2h = st.device_to_host_output_bytes_last_run;
        self.run_io_history.push((h2d, d2h));
        self.transfer_totals.graph_h2d_bytes =
            self.transfer_totals.graph_h2d_bytes.saturating_add(h2d);
        self.transfer_totals.graph_d2h_bytes =
            self.transfer_totals.graph_d2h_bytes.saturating_add(d2h);

        self.last_graph_output_backings.clear();
        let mut results = Vec::with_capacity(bound_out.ordered_outputs.len());
        for item in bound_out.ordered_outputs {
            match item {
                BoundOutputValue::Device(dev_id) => {
                    self.last_graph_output_backings
                        .push((dev_id.id(), dev_id.clone()));
                    results.push(self.register_device_handle(dev_id));
                }
                BoundOutputValue::Host(_) => {
                    return Err(AuthorError::InvalidOp {
                        op: "SessionRequestHost::run_graph_handles".into(),
                        detail: "unexpected host output for Device output binding".into(),
                    });
                }
            }
        }
        Ok(results)
    }

    fn sync_compute(&mut self) -> AuthorResult<()> {
        #[cfg(test)]
        self.sync_compute_calls
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        self.session.backend().engine().sync_compute()?;
        Ok(())
    }

    fn is_on_card(&self, handle_id: u64) -> bool {
        #[cfg(test)]
        if let Some(runs) = &self.as_on_card {
            return runs.len() != 1;
        }
        self.lookup_device("is_on_card", handle_id).is_ok_and(|dev| self.session.tensor_store().is_cuda_device(dev))
    }

    fn is_cuda_host(&self) -> bool {
        self.session.target().is_cuda
    }

    fn supports_device_argmax(&self) -> bool {
        self.session.backend().engine().has_nan_safe_argmax_f32()
    }

    fn is_handle_own(&self, handle_id: u64) -> bool {
        let writer = (self.nonce, handle_id);
        self.handles.get(&handle_id).is_some_and(|dev| self.session.tensor_store().may_write(dev, writer, None))
    }

    fn write_behind(&mut self, handle_id: u64, from: usize) {
        let writer = (self.nonce, handle_id);
        let Some(dev) = self.handles.get(&handle_id) else { return };
        let store = self.session.tensor_store();
        // Asked for every tensor in every step, and mostly the answer is there already.
        if store.may_write(dev, writer, Some(from)) || !store.writes_behind(dev, writer) && self.is_handle_host_spilled(handle_id) {
            return;
        }
        self.session.backend_mut().write_behind(dev, writer, from);
    }

    fn is_only_handle(&self, handle_id: u64) -> bool {
        let Some(dev_id) = self.handles.get(&handle_id) else { return false };
        self.handles.values().filter(|other| other.id() == dev_id.id()).count() == 1
    }

    fn is_handle_cuda_resident(&self, handle_id: u64) -> bool {
        let Some(dev_id) = self.handles.get(&handle_id) else {
            return false;
        };
        self.session.tensor_store().is_cuda_device(dev_id)
    }

    fn drafting_cost(&self, on_card: f64) -> Option<f64> {
        self.session.drafting_cost(on_card)
    }

    fn model_ceiling_bytes(&self) -> Option<u64> {
        #[cfg(test)]
        if self.card_bytes.is_some() {
            return self.card_bytes;
        }
        self.session.backend().engine().model_ceiling_bytes()
    }

    fn step_bytes(&self, graph: &OpGraph, head: Option<&OpGraph>) -> AuthorResult<(u64, u64)> {
        self.session.step_bytes(graph, head)
    }

    fn lm_rooms(&mut self) -> Option<&mut HashMap<crate::author::llm::LmRoomKey, usize>> {
        Some(self.session.lm_rooms())
    }

    fn is_handle_host_spilled(&self, handle_id: u64) -> bool {
        #[cfg(any(test, feature = "test-hooks"))]
        if self.simulate_kv_host_spilled {
            return true;
        }
        #[cfg(test)]
        if self.saved_in_ram && self.handles.get(&handle_id).is_some_and(|dev| self.session.backend().tensor_store().is_saved(dev.id())) {
            return true;
        }
        self.session.target().is_cuda && !self.is_handle_cuda_resident(handle_id)
    }

    fn expert_slots(&self, slot: &str) -> Option<SlotLayers> {
        self.session.expert_slots(slot)
    }

    fn expert_fit(&self, step: GraphFingerprint) -> ExpertFitted {
        self.session.expert_fitted(step)
    }

    fn fewer_expert_slots(&mut self, err: &AuthorError) -> bool {
        self.session.fewer_expert_slots(err)
    }

    fn fit_experts(&mut self, steps: &[(&OpGraph, bool)], more: u64) -> AuthorResult<bool> {
        self.reclaim_dropped_handles();
        // What running chats keep; saved prefixes nobody reads have no handle, and leave the card before experts do.
        let mut live: Vec<_> = self.handles.values().map(|t| (t.id(), t.byte_len())).collect();
        live.sort_unstable();
        live.dedup();
        self.session.fit_experts(steps, live.iter().map(|&(_, bytes)| bytes).sum(), more)
    }

    fn lookup_recorded_lm_graph(
        &self,
        key: &crate::author::llm::LmBucketKey,
    ) -> Option<Arc<crate::author::llm::RecordedLmGraph>> {
        self.session.lookup_recorded_lm_graph(key)
    }

    fn insert_recorded_lm_graph(
        &mut self,
        key: crate::author::llm::LmBucketKey,
        graph: Arc<crate::author::llm::RecordedLmGraph>,
    ) {
        self.session.insert_recorded_lm_graph(key, graph);
    }

    fn may_have_room_now(&self) -> bool {
        self.session.may_have_room_now()
    }

    fn running_chats_fit(&self) -> bool {
        self.session.running_fit()
    }

    fn bring_back(&mut self, state: &[(u64, u64)]) -> AuthorResult<()> {
        let state = state.iter().filter_map(|(id, reserve)| Some((self.handles.get(id)?.clone(), *reserve)));
        self.session.bring_back(&state.collect::<Vec<_>>())
    }

    fn leave_last(&mut self, state: &[u64]) {
        self.session.backend_mut().leave_last(state.iter().filter_map(|id| self.handles.get(id)));
    }

    fn run_lm_graph(
        &mut self,
        graph: &OpGraph,
        inputs: &[FastGraphInput<'_>],
        first_to_host: bool,
        ends_prompt: bool,
        allow_graph_capture: bool,
        next: Option<usize>,
        drafted: Drafted<'_>,
    ) -> AuthorResult<(Vec<u8>, Vec<HandleRecord>)> {
        self.ensure_device_ready()?;
        self.session.ends_prompt = ends_prompt;
        self.reclaim_dropped_handles();
        if inputs.len() != graph.inputs.len() {
            return Err(AuthorError::InvalidOp {
                op: "SessionRequestHost::run_lm_graph".into(),
                detail: format!("expected {} inputs, got {}", graph.inputs.len(), inputs.len()),
            });
        }
        let mut input_map: BTreeMap<ValId, ExecInput<'_>> = BTreeMap::new();
        for (&val_id, inp) in graph.inputs.iter().zip(inputs) {
            let exec_in = match inp {
                FastGraphInput::Host(bytes) => ExecInput::Host(bytes),
                FastGraphInput::Device(hid) => {
                    ExecInput::Device(self.lookup_device("run_lm_graph", *hid)?.clone())
                }
                FastGraphInput::DeviceDirect(hid) => {
                    ExecInput::DeviceDirect(self.lookup_device("run_lm_graph", *hid)?.clone())
                }
            };
            input_map.insert(val_id, exec_in);
        }
        self.session.keep_running(self.handles.values().map(DeviceTensorId::id));
        let to_host = graph.outputs.first().filter(|_| first_to_host);
        let output_bindings = graph
            .unique_outputs()
            .into_iter()
            .map(|out| match to_host == Some(&out) {
                true => (out, ExecOutputBinding::Host),
                false => (out, ExecOutputBinding::Device),
            })
            .collect();
        let (bound_out, _) = self.session.execute_bound_with_parent(
            graph,
            &input_map,
            &output_bindings,
            allow_graph_capture,
            next,
            drafted,
            self.encoder_parent.as_deref_mut(),
        )?;
        self.session.expert_fit.steps += 1;
        let st = self.session.stats();
        let h2d = st.host_to_device_input_bytes_last_run;
        let d2h = st.device_to_host_output_bytes_last_run;
        self.run_io_history.push((h2d, d2h));
        self.transfer_totals.graph_h2d_bytes =
            self.transfer_totals.graph_h2d_bytes.saturating_add(h2d);
        self.transfer_totals.graph_d2h_bytes =
            self.transfer_totals.graph_d2h_bytes.saturating_add(d2h);
        if first_to_host {
            self.transfer_totals.host_sync_count =
                self.transfer_totals.host_sync_count.saturating_add(1);
        }

        self.last_graph_output_backings.clear();
        let mut on_host = Vec::new();
        let mut on_device = Vec::with_capacity(graph.outputs.len());
        for item in bound_out.ordered_outputs {
            match item {
                BoundOutputValue::Host(bytes) => on_host = bytes,
                BoundOutputValue::Device(dev_id) => {
                    self.last_graph_output_backings
                        .push((dev_id.id(), dev_id.clone()));
                    on_device.push(self.register_device_handle(dev_id));
                }
            }
        }
        Ok((on_host, on_device))
    }

    fn try_replay_warm_decode_graph(
        &mut self,
        fingerprint: GraphFingerprint,
        host_inputs: &[&[u8]],
        direct_handles: &[u64],
    ) -> AuthorResult<Option<Vec<u8>>> {
        self.ensure_device_ready()?;
        let mut dev_refs = Vec::with_capacity(direct_handles.len());
        for &hid in direct_handles {
            let Some(dev) = self.handles.get(&hid) else {
                return Ok(None);
            };
            dev_refs.push(dev);
        }
        let out = self.session.try_replay_warm_decode_graph(
            fingerprint,
            host_inputs,
            &dev_refs,
        )?;
        if out.is_some() {
            let st = self.session.stats();
            let h2d = st.host_to_device_input_bytes_last_run;
            let d2h = st.device_to_host_output_bytes_last_run;
            self.run_io_history.push((h2d, d2h));
            self.transfer_totals.graph_h2d_bytes =
                self.transfer_totals.graph_h2d_bytes.saturating_add(h2d);
            self.transfer_totals.graph_d2h_bytes =
                self.transfer_totals.graph_d2h_bytes.saturating_add(d2h);
            self.transfer_totals.host_sync_count =
                self.transfer_totals.host_sync_count.saturating_add(1);
        }
        Ok(out)
    }
    fn emit_text_delta(&mut self, delta: &TextDelta) {
        if let Some(tx) = self.lane.text_delta_tx.as_ref() {
            let _ = tx.send(delta.clone());
        }
        if let Some(cb) = self.text_delta_cb.as_mut() {
            cb(delta);
        }
    }

    fn has_logit_filter(&self) -> bool {
        self.logit_filter.is_some()
    }

    fn apply_logit_filter(&mut self, logits: &mut [f32]) -> AuthorResult<()> {
        if let Some(filter) = self.logit_filter.as_mut() {
            filter.mask_logits(logits)?;
        }
        Ok(())
    }

    fn on_token_committed(&mut self, token_id: u32) -> AuthorResult<()> {
        if let Some(filter) = self.logit_filter.as_mut() {
            filter.commit_token(token_id)?;
        }
        Ok(())
    }

    fn maybe_inject_speculative_repair_fault(&mut self, stage: &str) -> AuthorResult<()> {
        #[cfg(any(test, feature = "test-hooks"))]
        {
            let armed =
                |fault: &mut &str| *fault == stage || fault.strip_suffix("_oom") == Some(stage);
            if let Ok(mut guard) = self.speculative_repair_fault.lock()
                && let Some(fault) = guard.take_if(armed)
            {
                if fault.ends_with("_oom") {
                    return Err(AuthorError::ResourceExhausted(format!(
                        "injected refusal at stage '{stage}'"
                    )));
                }
                return Err(AuthorError::InvalidOp {
                    op: format!("speculative_repair({stage})"),
                    detail: format!("injected speculative repair failure at stage '{stage}'"),
                });
            }
        }
        #[cfg(not(any(test, feature = "test-hooks")))]
        let _ = stage;
        Ok(())
    }

    fn record_draft_proposal(
        &mut self,
        round: usize,
        proposals: &[u32],
        first_logits: Option<Vec<f32>>,
    ) {
        #[cfg(any(test, feature = "test-hooks"))]
        if self.capture_draft_proposals {
            self.draft_proposals_log
                .push((round, proposals.to_vec(), first_logits));
        }
        #[cfg(not(any(test, feature = "test-hooks")))]
        let _ = (round, proposals, first_logits);
    }

    fn should_capture_draft_proposals(&self) -> bool {
        #[cfg(any(test, feature = "test-hooks"))]
        {
            self.capture_draft_proposals
        }
        #[cfg(not(any(test, feature = "test-hooks")))]
        {
            false
        }
    }

    fn import_host_tensor(&mut self, tensor: HostTensor) -> AuthorResult<HandleRecord> {
        self.ensure_device_ready()?;
        self.reclaim_dropped_handles();
        let byte_len = tensor.bytes().len() as u64;
        let desc = tensor.desc().clone();
        let dev_id = self.session.import_tensor(desc, tensor.bytes())?;
        self.transfer_totals.import_bytes =
            self.transfer_totals.import_bytes.saturating_add(byte_len);
        Ok(self.register_device_handle(dev_id))
    }

    fn readback_handle(&mut self, handle_id: u64) -> AuthorResult<HostTensor> {
        self.ensure_device_ready()?;
        self.reclaim_dropped_handles();
        let dev_id = self.lookup_device("readback", handle_id)?.clone();
        let desc = dev_id.desc().clone();
        let bytes = self.session.readback_tensor(&dev_id)?;
        self.transfer_totals.readback_bytes = self
            .transfer_totals
            .readback_bytes
            .saturating_add(bytes.len() as u64);
        self.transfer_totals.host_sync_count =
            self.transfer_totals.host_sync_count.saturating_add(1);
        HostTensor::from_raw(desc, bytes)
    }

    fn release_handle(&mut self, handle_id: u64) {
        if let Some(dev_id) = self.handles.remove(&handle_id) {
            let _ = self.session.release_tensor(&dev_id);
        }
    }

    fn create_noise(&mut self, spec: &NoiseSpec) -> AuthorResult<HandleRecord> {
        self.ensure_device_ready()?;
        self.reclaim_dropped_handles();
        let (desc, bytes) = generate_noise_bytes(spec)?;
        let dev_id = self.session.import_tensor(desc, &bytes)?;
        self.transfer_totals.noise_upload_bytes = self
            .transfer_totals
            .noise_upload_bytes
            .saturating_add(bytes.len() as u64);
        Ok(self.register_device_handle(dev_id))
    }

    fn create_zeros(&mut self, desc: TensorDesc) -> AuthorResult<HandleRecord> {
        self.ensure_device_ready()?;
        self.reclaim_dropped_handles();
        let dev_id = self.session.alloc_zeroed_tensor(desc)?;
        Ok(self.register_device_handle(dev_id))
    }

    fn create_zeros_to_grow(&mut self, desc: TensorDesc, reserve: u64) -> AuthorResult<HandleRecord> {
        self.ensure_device_ready()?;
        self.reclaim_dropped_handles();
        let dev_id = self.session.alloc_zeroed_tensor_to_grow(desc, reserve)?;
        Ok(self.register_device_handle(dev_id))
    }

    fn grow_handle(
        &mut self,
        handle_id: u64,
        desc: &TensorDesc,
        axis: usize,
    ) -> AuthorResult<Option<HandleRecord>> {
        self.ensure_device_ready()?;
        let dev_id = self.lookup_device("grow_handle", handle_id)?.clone();
        let Some(grown) = self.session.grow_tensor(&dev_id, desc, axis)? else {
            return Ok(None);
        };
        let wrote_behind = self.session.tensor_store().writes_behind(&grown, (self.nonce, handle_id));
        self.handles.remove(&handle_id);
        let record = self.register_device_handle(grown.clone());
        if wrote_behind {
            self.session.backend_mut().writer_is_now(&grown, (self.nonce, record.0));
        }
        Ok(Some(record))
    }

    fn create_scalar_f32(&mut self, value: f32) -> AuthorResult<HandleRecord> {
        self.ensure_device_ready()?;
        self.reclaim_dropped_handles();
        let desc = TensorDesc::contiguous(Vec::new(), DType::F32);
        let dev_id = self.session.import_tensor(desc, &value.to_le_bytes())?;
        self.transfer_totals.scalar_upload_bytes =
            self.transfer_totals.scalar_upload_bytes.saturating_add(4);
        Ok(self.register_device_handle(dev_id))
    }

    fn create_scalar_i64(&mut self, value: i64) -> AuthorResult<HandleRecord> {
        self.ensure_device_ready()?;
        self.reclaim_dropped_handles();
        let desc = TensorDesc::contiguous(Vec::new(), DType::I64);
        let dev_id = self.session.import_tensor(desc, &value.to_le_bytes())?;
        self.transfer_totals.scalar_upload_bytes =
            self.transfer_totals.scalar_upload_bytes.saturating_add(8);
        Ok(self.register_device_handle(dev_id))
    }

    fn create_state(&mut self, initial_handle: u64) -> AuthorResult<(u64, u64, TensorDesc)> {
        self.ensure_device_ready()?;
        self.reclaim_dropped_handles();
        let dev_id = self.lookup_device("create_state", initial_handle)?.clone();
        let desc = dev_id.desc().clone();
        // Retain a dedicated reference owned by the StateSlot so external clones stay valid.
        self.session.retain_tensor(&dev_id)?;
        let slot_id = match self.session.create_state(dev_id.clone()) {
            Ok(id) => id,
            Err(err) => {
                let _ = self.session.release_tensor(&dev_id);
                return Err(err);
            }
        };
        let state_id = self.alloc_id();
        self.states.insert(
            state_id,
            StateBinding {
                slot_id,
                handle_id: initial_handle,
                desc: desc.clone(),
            },
        );
        Ok((state_id, 0, desc))
    }

    fn state_handle(&self, state_id: u64, expected_version: u64) -> AuthorResult<u64> {
        let binding = self
            .states
            .get(&state_id)
            .ok_or_else(|| AuthorError::InvalidOp {
                op: "state_handle".into(),
                detail: format!("unknown state {state_id}"),
            })?;
        let slot = self.session.state_slot(binding.slot_id)?;
        if slot.version != expected_version {
            return Err(AuthorError::InvalidOp {
                op: "state_handle".into(),
                detail: format!(
                    "stale state version {expected_version} != current {}",
                    slot.version
                ),
            });
        }
        Ok(binding.handle_id)
    }

    fn commit_state(
        &mut self,
        state_id: u64,
        expected_version: u64,
        next_handle: u64,
    ) -> AuthorResult<u64> {
        let versions =
            self.commit_state_group(&[(state_id, expected_version, next_handle)], None)?;
        Ok(versions[0])
    }

    fn commit_state_group(
        &mut self,
        updates: &[(u64, u64, u64)],
        optional_output: Option<u64>,
    ) -> AuthorResult<Vec<u64>> {
        self.ensure_device_ready()?;
        self.reclaim_dropped_handles();

        // Phase 1: prevalidate EVERY member + injectable failure seam BEFORE any retention/mutation!
        let mut store_updates = Vec::with_capacity(updates.len());
        for (i, &(state_id, expected_version, next_handle)) in updates.iter().enumerate() {
            if updates[..i]
                .iter()
                .any(|&(prev_sid, _, _)| prev_sid == state_id)
            {
                return Err(AuthorError::InvalidOp {
                    op: "commit_state_group".into(),
                    detail: format!("duplicate state id {state_id} in coupled commit"),
                });
            }
            #[cfg(any(test, feature = "test-hooks"))]
            {
                let injected = self
                    .fail_commit_slot
                    .lock()
                    .ok()
                    .and_then(|mut g| if *g == Some(i) { g.take() } else { None });
                if injected.is_some() {
                    return Err(AuthorError::InvalidOp {
                        op: "commit_state_group".into(),
                        detail: format!("injected commit failure on coupled state slot index {i}"),
                    });
                }
            }
            let next_dev = self
                .lookup_device("commit_state_group", next_handle)?
                .clone();
            let binding = self
                .states
                .get(&state_id)
                .ok_or_else(|| AuthorError::InvalidOp {
                    op: "commit_state_group".into(),
                    detail: format!("unknown state {state_id}"),
                })?;
            let slot = self.session.state_slot(binding.slot_id)?;
            if slot.version != expected_version {
                return Err(AuthorError::InvalidOp {
                    op: "commit_state_group".into(),
                    detail: format!(
                        "stale state version {expected_version} != current {} for state {state_id}",
                        slot.version
                    ),
                });
            }
            if *next_dev.desc() != binding.desc {
                return Err(AuthorError::InvalidShape {
                    op: "commit_state_group".into(),
                    detail: format!(
                        "next state[{i}] {:?} != committed {:?}",
                        next_dev.desc(),
                        binding.desc
                    ),
                });
            }
            store_updates.push((binding.slot_id, expected_version, next_dev));
        }
        let opt_out_dev = match optional_output {
            Some(hid) => Some(self.lookup_device("commit_state_group", hid)?.clone()),
            None => None,
        };

        // Phase 2: retain one StateSlot ref per member (rolling back on error).
        let mut retained = Vec::with_capacity(store_updates.len());
        for (_, _, dev_id) in &store_updates {
            if let Err(err) = self.session.retain_tensor(dev_id) {
                for r in retained {
                    let _ = self.session.release_tensor(&r);
                }
                return Err(err);
            }
            retained.push(dev_id.clone());
        }
        // Phase 3: ONE atomic group publication inside DeviceTensorStore!
        let committed = match self.session.commit_state_group(&store_updates, opt_out_dev) {
            Ok((slots, _)) => slots,
            Err(err) => {
                for r in retained {
                    let _ = self.session.release_tensor(&r);
                }
                return Err(err);
            }
        };

        // Phase 4: infallible host binding update.
        for &(state_id, _, next_handle) in updates {
            if let Some(binding) = self.states.get_mut(&state_id) {
                binding.handle_id = next_handle;
            }
        }
        Ok(committed.into_iter().map(|s| s.version).collect())
    }

    fn abort_state(&mut self, state_id: u64, tentative_handles: &[u64]) {
        self.abort_state_group(&[state_id], tentative_handles);
    }

    fn abort_state_group(&mut self, state_ids: &[u64], tentative_handles: &[u64]) {
        let mut tentative_devs = Vec::with_capacity(tentative_handles.len());
        for &hid in tentative_handles {
            if let Some(dev_id) = self.handles.remove(&hid) {
                tentative_devs.push(dev_id);
            }
        }
        if let Some(binding) = state_ids.first().and_then(|sid| self.states.get(sid)) {
            let _ = self.session.abort_state(binding.slot_id, &tentative_devs);
        } else {
            for dev_id in tentative_devs {
                let _ = self.session.release_tensor(&dev_id);
            }
        }
    }

    fn drop_state(&mut self, state_id: u64) {
        if let Some(binding) = self.states.remove(&state_id) {
            let _ = self.session.drop_state(binding.slot_id);
        }
    }

    fn in_place_write_slice(
        &mut self,
        state_id: u64,
        expected_version: u64,
        update_handle: u64,
        axis_starts: &[usize],
    ) -> AuthorResult<Option<SliceUndoRegion>> {
        self.ensure_device_ready()?;
        self.reclaim_dropped_handles();
        let update_dev = self
            .lookup_device("in_place_write_slice", update_handle)?
            .clone();
        let slot_id = self
            .states
            .get(&state_id)
            .ok_or_else(|| AuthorError::InvalidOp {
                op: "in_place_write_slice".into(),
                detail: format!("unknown state {state_id}"),
            })?
            .slot_id;
        #[cfg(any(test, feature = "test-hooks"))]
        {
            let call_idx = self.in_place_write_calls;
            self.in_place_write_calls = self.in_place_write_calls.saturating_add(1);
            let injected = self
                .fail_in_place_write
                .lock()
                .ok()
                .and_then(|mut g| match *g {
                    Some((target_idx, return_err)) if target_idx == call_idx => {
                        g.take();
                        Some(return_err)
                    }
                    _ => None,
                });
            if let Some(return_err) = injected {
                if return_err {
                    return Err(AuthorError::InvalidOp {
                        op: "in_place_write_slice".into(),
                        detail: format!("injected in-place write failure on slot call {call_idx}"),
                    });
                }
                return Ok(None);
            }
        }
        // Max unaliased refs in DeviceTensorStore = 2 (1 for `self.handles`, 1 for `StateSlot`).
        let result = self.session
            .in_place_write_slice(slot_id, expected_version, &update_dev, axis_starts, 2);
        // A partial write can lose the target before the caller receives its undo.
        // Invalidate the attempt here, including when called by native KV updates (`cr-447`).
        if matches!(
            &result,
            Err(AuthorError::Exec(crate::exec::ExecError::ValueLost { .. }))
        ) {
            self.lane.cancel_token.cancel();
        }
        result
    }

    fn restore_undo_region(&mut self, undo: SliceUndoRegion) -> AuthorResult<()> {
        self.ensure_device_ready()?;
        #[cfg(any(test, feature = "test-hooks"))]
        {
            let attempt_idx = self.restore_undo_calls.fetch_add(1, Ordering::AcqRel);
            let fail_injected = self.fail_restore_undo.lock().ok().is_some_and(|mut g| {
                if *g == Some(attempt_idx) {
                    g.take();
                    true
                } else {
                    false
                }
            });
            if fail_injected {
                self.lane.cancel_token.cancel();
                return Err(AuthorError::InvalidOp {
                    op: "restore_undo_region".into(),
                    detail: format!("injected undo restore failure on undo attempt {attempt_idx}"),
                });
            }
        }
        self.session
            .restore_undo_region(undo)
            .inspect_err(|_| self.lane.cancel_token.cancel())
    }

    fn write_slice_unpublished(
        &mut self,
        dst_handle: u64,
        src_handle: u64,
        axis_starts: &[usize],
        max_unaliased_refs: usize,
    ) -> AuthorResult<()> {
        self.ensure_device_ready()?;
        self.reclaim_dropped_handles();
        let dst_dev = self
            .lookup_device("write_slice_unpublished(dst)", dst_handle)?
            .clone();
        let src_dev = self
            .lookup_device("write_slice_unpublished(src)", src_handle)?
            .clone();
        self.session
            .write_slice_unpublished(&dst_dev, &src_dev, axis_starts, max_unaliased_refs)
    }

    fn copy_device_bytes(
        &mut self,
        dst_handle: u64,
        dst_offset: usize,
        src_handle: u64,
        src_offset: usize,
        len_bytes: usize,
    ) -> AuthorResult<()> {
        self.reclaim_dropped_handles();
        let dst_dev = self
            .lookup_device("copy_device_bytes(dst)", dst_handle)?
            .clone();
        let src_dev = self
            .lookup_device("copy_device_bytes(src)", src_handle)?
            .clone();
        self.session
            .copy_device_bytes(&dst_dev, dst_offset, &src_dev, src_offset, len_bytes)
    }

    fn encode_text_role(
        &mut self,
        role: &str,
        spec: &TextEncode<'_>,
    ) -> AuthorResult<EncodedHostOutput> {
        self.ensure_device_ready()?;
        self.reclaim_dropped_handles();
        let encoder = self
            .text_roles
            .get(role)
            .ok_or_else(|| AuthorError::UnknownSlot {
                slot: role.to_owned(),
            })?;
        let artifacts = self.lane.artifacts.lock().unwrap_or_else(|e| e.into_inner());
        encoder.as_role().encode_scoped(
            role,
            spec,
            &artifacts,
            Some(&mut super::session::EncoderParent(self.session)),
        )
    }

    fn encode_texts_role(
        &mut self,
        role: &str,
        specs: &[TextEncode<'_>],
    ) -> AuthorResult<Vec<EncodedHostOutput>> {
        self.ensure_device_ready()?;
        self.reclaim_dropped_handles();
        let encoder = self
            .text_roles
            .get(role)
            .ok_or_else(|| AuthorError::UnknownSlot {
                slot: role.to_owned(),
            })?;
        let artifacts = self.lane.artifacts.lock().unwrap_or_else(|e| e.into_inner());
        encoder.as_role().encode_batch_scoped(
            role,
            specs,
            &artifacts,
            Some(&mut super::session::EncoderParent(self.session)),
        )
    }

    fn slot_config_json(&self, role: &str) -> AuthorResult<serde_json::Value> {
        self.lane
            .slot_config_overrides
            .get(role)
            .or_else(|| self.slot_configs.get(role))
            .cloned()
            .ok_or_else(|| AuthorError::UnknownSlot {
                slot: role.to_owned(),
            })
    }

    fn slot_configs_map(&self) -> Option<Cow<'_, BTreeMap<String, serde_json::Value>>> {
        if self.lane.slot_config_overrides.is_empty() {
            Some(Cow::Borrowed(&self.slot_configs))
        } else {
            let mut merged = self.slot_configs.clone();
            for (k, v) in &self.lane.slot_config_overrides {
                merged.insert(k.clone(), v.clone());
            }
            Some(Cow::Owned(merged))
        }
    }

    fn has_text_encoder_role(&self, role: &str) -> bool {
        self.text_roles.contains_key(role)
    }

    fn weights_revision(&self) -> (u64, u64) {
        self.session.weights_revision_pair()
    }

    fn llm_prefix_lookup(
        &mut self,
        query: &LlmPrefixQuery,
    ) -> AuthorResult<Option<(usize, ModelState<HandleRecord>)>> {
        self.ensure_device_ready()?;
        self.reclaim_dropped_handles();
        let Some((matched, saved)) = self.session.lookup_llm_prefix(query) else {
            return Ok(None);
        };
        let mut held = Vec::new();
        let state = saved.map(|dev| -> AuthorResult<HandleRecord> {
            self.session.retain_tensor(dev)?;
            let rec = self.register_device_handle(dev.clone());
            held.push(rec.0);
            Ok(rec)
        });
        if state.is_err() {
            for id in held {
                self.release_handle(id);
            }
        }
        Ok(Some((matched, state?)))
    }

    fn llm_prefix_store(
        &mut self,
        mut prefixes: Vec<(CachedPrefixEntry, ModelState<u64>)>,
    ) -> AuthorResult<()> {
        self.ensure_device_ready()?;
        self.reclaim_dropped_handles();
        // Retain every value of every prefix before exposing the first one. A missing handle or
        // failed retain leaves both the old cache and its LRU intact.
        let mut retained = Vec::new();
        let staged = prefixes.iter_mut().try_for_each(|(entry, state)| {
            // Other conversations begin with the system turn too: they'd get the room of the one that wrote on behind it.
            let tokens = if entry.is_system { usize::MAX } else { entry.consumed };
            entry.state = state.map(|&handle| -> AuthorResult<DeviceTensorId> {
                let dev = self.lookup_device("llm_prefix_store", handle)?.clone();
                self.session.retain_saved(&dev, tokens)?;
                retained.push(dev.clone());
                Ok(dev)
            })?;
            Ok(())
        });
        if staged.is_err() {
            self.session.release_saved(&retained);
            return staged;
        }
        for (entry, _) in prefixes {
            self.session.store_llm_prefix(entry);
        }
        Ok(())
    }

    fn record_llm_stat(&mut self, event: LlmStatEvent) {
        let stats = &mut self.lane.llm_stats;
        match event {
            LlmStatEvent::GraphRecorded => {
                stats.graph_recordings = stats.graph_recordings.saturating_add(1);
            }
            LlmStatEvent::GraphReused => {
                stats.graph_reuses = stats.graph_reuses.saturating_add(1);
            }
            LlmStatEvent::InPlaceKvWrite => {
                stats.in_place_kv_writes = stats.in_place_kv_writes.saturating_add(1);
            }
            LlmStatEvent::CowKvWrite => {
                stats.cow_kv_writes = stats.cow_kv_writes.saturating_add(1);
            }
            LlmStatEvent::KvGrow => {
                stats.kv_grows = stats.kv_grows.saturating_add(1);
            }
            LlmStatEvent::PrefixCacheHit => {
                stats.prefix_cache_hits = stats.prefix_cache_hits.saturating_add(1);
            }
            LlmStatEvent::PrefixCacheMiss => {
                stats.prefix_cache_misses = stats.prefix_cache_misses.saturating_add(1);
            }
            LlmStatEvent::Timing {
                prefill_us,
                ttft_us,
                first_visible_text_us,
                decode_us,
                prefill_tokens,
                decode_steps,
            } => {
                stats.last_prefill_us = prefill_us;
                stats.last_ttft_us = ttft_us;
                stats.last_first_visible_text_us = first_visible_text_us;
                stats.last_decode_us = decode_us;
                stats.last_prefill_tokens = prefill_tokens;
                stats.last_decode_steps = decode_steps;
            }
        }
    }

    fn should_capture_prefill_logits(&self) -> bool {
        #[cfg(any(test, feature = "test-hooks"))]
        {
            self.capture_prefill_logits
        }
        #[cfg(not(any(test, feature = "test-hooks")))]
        {
            false
        }
    }

    fn record_prefill_logits(&mut self, logits: Vec<f32>) {
        #[cfg(any(test, feature = "test-hooks"))]
        {
            self.last_prefill_logits = Some(logits);
        }
        #[cfg(not(any(test, feature = "test-hooks")))]
        let _ = logits;
    }

    fn slot_tokenizer(&self, role: &str) -> AuthorResult<Tokenizer> {
        self.tokenizers
            .get(role)
            .cloned()
            .ok_or_else(|| AuthorError::UnknownSlot {
                slot: role.to_owned(),
            })
    }

    fn has_role(&self, role: &str) -> bool {
        self.declared_roles.contains(role)
            || self.text_roles.contains_key(role)
            || self.lane.slot_config_overrides.contains_key(role)
            || self.slot_configs.contains_key(role)
            || self.tokenizers.contains_key(role)
    }

    fn role_adapter_names(&self, role: &str) -> AuthorResult<Vec<String>> {
        self.role_adapters
            .get(role)
            .cloned()
            .ok_or_else(|| AuthorError::UnknownSlot {
                slot: role.to_owned(),
            })
    }

    fn artifact_store(&self) -> AuthorResult<Arc<Mutex<ArtifactStore>>> {
        Ok(Arc::clone(&self.lane.artifacts))
    }

    fn on_stage(&mut self, stage: &str) {
        if let Some(cb) = self.stage_cb.as_mut() {
            cb(stage);
        }
    }

    fn on_progress(&mut self, step: usize, total: usize, message: &str) {
        if let Some(cb) = self.progress_cb.as_mut() {
            cb(step, total, message);
        }
    }

    fn on_step(&mut self, step: usize, total: usize, message: &str) {
        let copied = self.session.backend().stats().weights_copied();
        let weights_mib = copied.saturating_sub(std::mem::replace(&mut self.weights_copied, copied)) >> 20;
        if weights_mib > 0 {
            tracing::info!(step, total, weights_mib, "weights were copied to the card since the last step");
        }
        if let Some(cb) = self.step_cb.as_mut().or(self.progress_cb.as_mut()) {
            cb(step, total, message);
        }
    }

    fn on_count(&mut self, done: usize, total: usize, unit: &str) {
        if let Some(cb) = self.count_cb.as_mut() {
            cb(done, total, unit);
        }
    }

    fn maybe_yield_step(&mut self, step_idx: usize, total_steps: usize) -> AuthorResult<bool> {
        if self.is_cancelled() {
            return Err(AuthorError::Cancelled);
        }
        if step_idx.saturating_add(1) >= total_steps {
            return Ok(false);
        }
        let Some(gate) = self.yield_gate.as_ref().cloned() else {
            return Ok(false);
        };
        let cancel_flag = self.lane.cancel_token.local_flag();
        let yielded = gate.maybe_yield_at_step_boundary_with(
            step_idx,
            Some(cancel_flag.as_ref()),
            self.session,
            |sess| {
                // Reclaim BOTH ephemeral arenas AND pinned weights + VMM/mempool VRAM back to
                // CUDA/NVML so cross-process interactive borrowers see real freed VRAM on 24 GiB
                // GPUs while live `Request` `DeviceBuf` tensors (`tensor_store`) stay intact and
                // pinned weights re-upload cleanly from warm host RAM on resume.
                let engine = Arc::clone(sess.backend().engine());
                let used_before = engine.mem_info().map_or(0, |(u, _)| u);
                let pinned_before = sess.backend().resident_pinned_bytes();
                let arena_before = sess.backend().allocated_arena_bytes() as u64;
                sess.drain_ephemeral();
                engine.trim_vram();
                let _ = engine.flush_pending_persistent_vram();
                let used_after = engine.mem_info().map_or(0, |(u, _)| u);
                let freed = used_before
                    .saturating_sub(used_after)
                    .max(pinned_before);
                tracing::info!(
                    step_idx,
                    pinned_before_mib = pinned_before >> 20,
                    arena_before_mib = arena_before >> 20,
                    used_before_mib = used_before >> 20,
                    used_after_mib = used_after >> 20,
                    freed_mib = freed >> 20,
                    "SessionRequestHost yielded VRAM at step boundary for interactive preemption"
                );
                Ok(freed)
            },
            |_| Ok(()),
        )?;
        if self.is_cancelled() {
            return Err(AuthorError::Cancelled);
        }
        Ok(yielded)
    }

    fn yield_gate(&self) -> Option<Arc<StepYieldGate>> {
        self.yield_gate.as_ref().map(Arc::clone)
    }

    fn resume_checkpoint(&self) -> Option<Arc<[u8]>> {
        self.resume_checkpoint.as_ref().map(Arc::clone)
    }

    fn is_clean_yield_requested(&self) -> bool {
        self.yield_gate()
            .is_some_and(|gate| gate.is_clean_yield_requested())
    }

    fn preview_available(&self) -> bool {
        self.preview_sink.is_some()
    }

    fn emit_preview(&mut self, artifact: &dyn Artifact) -> AuthorResult<()> {
        let Some(sink) = self.preview_sink.as_mut() else {
            return Err(AuthorError::Unsupported {
                op: "Request::preview".into(),
                detail: "preview is not available on this host".into(),
            });
        };
        let store = self.lane.artifacts.lock().unwrap_or_else(|e| e.into_inner());
        sink(artifact, &store)
    }

    fn tap_enabled(&self) -> bool {
        self.tap_sink.is_some()
    }

    fn emit_tap(&mut self, name: &str, tensor: &HostTensor) -> AuthorResult<()> {
        if let Some(sink) = self.tap_sink.as_ref() {
            sink(name, tensor.desc(), tensor.bytes());
        }
        Ok(())
    }

    fn emit_tap_f32(&mut self, name: &str, _step: Option<usize>, shape: Vec<usize>, values: &[f32]) {
        if let Some(sink) = self.tap_sink.as_ref()
            && let Ok(ht) = HostTensor::from_f32(values, shape)
        {
            sink(name, ht.desc(), ht.bytes());
        }
    }

    fn dense_attention(&self) -> DenseAttention {
        self.dense_attention.clone()
    }

    fn inference_profile(&self) -> crate::adapter::InferenceProfile {
        self.inference_profile
    }

    fn set_output_meta(&mut self, key: &str, value: serde_json::Value) {
        self.lane.output_meta.insert(key.to_owned(), value);
    }

    fn push_warning(&mut self, warning: serde_json::Value) {
        self.lane.warnings.push(warning);
    }

    fn record_encoded_video_meta(
        &mut self,
        video_meta: BTreeMap<String, serde_json::Value>,
        output_meta: BTreeMap<String, serde_json::Value>,
        model_override: Option<String>,
        sidecars: Vec<SidecarArtifactSpec>,
    ) {
        self.lane.video_meta.extend(video_meta);
        self.lane.output_meta.extend(output_meta);
        if let Some(model) = model_override {
            self.lane.model_override = Some(model);
        }
        self.lane.sidecars.extend(sidecars);
    }

    fn resolve_attention_policy(
        &self,
        query: AttentionPolicyRequest,
    ) -> AuthorResult<crate::adapter::AttentionPolicy> {
        let arch = self.session.backend().engine().arch();
        let profile = self.inference_profile;
        let (base, req_override) = match query {
            AttentionPolicyRequest::Workload {
                workload,
                quant_lane,
                override_backend,
            } => (
                crate::adapter::AttentionPolicy::from_table_for_lane(
                    workload, profile, arch, quant_lane,
                ),
                override_backend,
            ),
            AttentionPolicyRequest::Sparse {
                schedule,
                override_backend,
            } => (
                crate::adapter::AttentionPolicy::from_sparse_schedule(
                    schedule(profile),
                    profile,
                    arch,
                ),
                override_backend,
            ),
        };
        let effective_backend = self.attention_backend.or(req_override);
        match effective_backend {
            Some(b) => base
                .with_validated_backend(b, arch)
                .map_err(AuthorError::Strassen),
            None => Ok(base),
        }
    }

    fn memory_phase(&mut self, phase: MemoryPhase) -> MemorySnapshot {
        #[cfg(any(test, feature = "test-hooks"))]
        if let Some(cb) = self.memory_phase_observer.as_mut() {
            cb(phase);
        }
        let ffn_row_stripes = match phase {
            MemoryPhase::Inspect => 1,
            MemoryPhase::MayGoInParts(yes) => {
                self.session.may_go_in_parts = yes;
                1
            }
            MemoryPhase::PreDenoise { rows, ffn_dim } => crate::exec::recommend_ffn_row_stripes(
                &self.session.request_spec().hw_budget,
                rows,
                ffn_dim,
            ),
            MemoryPhase::ReleaseEphemera => {
                self.session.drain_ephemeral_keep_pinned();
                let _ = self.session.backend().engine().trim_device_graph_mempool();
                if let Some(cb) = self.release_ephemera_cb.as_mut() {
                    cb();
                }
                1
            }
            MemoryPhase::PreDecode {
                min_free_bytes,
                aggressive,
            } => {
                if aggressive {
                    self.session.drain_ephemeral();
                } else {
                    self.session.drain_ephemeral_keep_pinned();
                }
                let _ = self.session.backend().engine().trim_device_graph_mempool();
                if let Some(cb) = self.relieve_vram_cb.as_mut() {
                    cb(min_free_bytes, aggressive);
                }
                1
            }
        };
        let eng = self.session.backend().engine();
        let cap_from_eng = Some(eng.vram_budget_bytes()).filter(|&b| b > 0);
        let cap_from_hw = self
            .session
            .request_spec()
            .hw_budget
            .vram_cap_bytes
            .filter(|&b| b > 0);
        let vram_budget_bytes = match (cap_from_eng, cap_from_hw) {
            (Some(a), Some(b)) => a.min(b),
            (a, b) => a.or(b).unwrap_or(0),
        };
        let free_vram_bytes = eng.mem_info().map_or(0, |(used, total)| {
            let ceiling = if vram_budget_bytes > 0 {
                total.min(vram_budget_bytes)
            } else {
                total
            };
            ceiling.saturating_sub(used)
        });
        MemorySnapshot {
            vram_budget_bytes,
            free_vram_bytes,
            ffn_row_stripes,
        }
    }

    fn work_dir(&self) -> Option<PathBuf> {
        self.work_dir.clone()
    }

    fn host_resource_any(&self, key: &str) -> Option<Arc<dyn Any + Send + Sync>> {
        self.lane
            .host_resource_overrides
            .get(key)
            .or_else(|| self.host_resources.get(key))
            .cloned()
    }

    fn ulysses_broadcast_bytes(&mut self, rank0_payload: Option<&[u8]>) -> AuthorResult<Vec<u8>> {
        if let Some(t) = self.ulysses_transport.as_deref_mut() {
            return t.ulysses_broadcast_bytes(rank0_payload);
        }
        let Some(pg) = self.session.backend().process_group().cloned() else {
            return Ok(rank0_payload.unwrap_or(&[]).to_vec());
        };
        if !pg.is_distributed() {
            return Ok(rank0_payload.unwrap_or(&[]).to_vec());
        }
        let eng = Arc::clone(self.session.backend().engine());
        pg.broadcast_host_bytes(&eng, rank0_payload, 0)
            .map_err(AuthorError::Strassen)
    }

    fn ulysses_gather_bytes_ragged(
        &mut self,
        local_payload: &[u8],
        rank_byte_counts: &[usize],
    ) -> AuthorResult<Option<Vec<u8>>> {
        if let Some(t) = self.ulysses_transport.as_deref_mut() {
            return t.ulysses_gather_bytes_ragged(local_payload, rank_byte_counts);
        }
        let Some(pg) = self.session.backend().process_group().cloned() else {
            return Ok(Some(local_payload.to_vec()));
        };
        if !pg.is_distributed() {
            return Ok(Some(local_payload.to_vec()));
        }
        let eng = Arc::clone(self.session.backend().engine());
        pg.gather_host_bytes_ragged(&eng, local_payload, rank_byte_counts, 0)
            .map_err(AuthorError::Strassen)
    }

    fn ulysses_send_bytes(&mut self, dst_rank: usize, payload: &[u8]) -> AuthorResult<()> {
        if let Some(t) = self.ulysses_transport.as_deref_mut() {
            return t.ulysses_send_bytes(dst_rank, payload);
        }
        let Some(pg) = self.session.backend().process_group().cloned() else {
            return Err(AuthorError::InvalidOp {
                op: "Distributed::send_bytes".into(),
                detail: format!("cannot send {} bytes to rank {dst_rank} without distributed ProcessGroup", payload.len()),
            });
        };
        let eng = Arc::clone(self.session.backend().engine());
        pg.p2p_send_host_bytes(&eng, dst_rank, payload)
            .map_err(AuthorError::Strassen)
    }

    fn ulysses_recv_bytes(&mut self, src_rank: usize, byte_len: usize) -> AuthorResult<Vec<u8>> {
        if let Some(t) = self.ulysses_transport.as_deref_mut() {
            return t.ulysses_recv_bytes(src_rank, byte_len);
        }
        let Some(pg) = self.session.backend().process_group().cloned() else {
            return Err(AuthorError::InvalidOp {
                op: "Distributed::recv_bytes".into(),
                detail: format!("cannot recv {byte_len} bytes from rank {src_rank} without distributed ProcessGroup"),
            });
        };
        let eng = Arc::clone(self.session.backend().engine());
        pg.p2p_recv_host_bytes(&eng, src_rank, byte_len)
            .map_err(AuthorError::Strassen)
    }
}

#[cfg(test)]
mod step_sync_tests {
    use super::*;
    use crate::author::multi_stream::{MultiStreamSampler, StreamUpdateSchedule};
    use crate::author::pipeline::{OperationId, RequestSpec};
    use crate::author::sampler::{Grid, PredictionKind, SamplerKind};
    use crate::exec::HardwareBudget;

    fn test_session() -> AuthorSession {
        let engine = crate::Engine::cpu(crate::SmArch::Sm120);
        let spec = RequestSpec::new(
            1,
            OperationId::new("test", "step_sync"),
            HardwareBudget {
                usable_vram_bytes: 8 << 30,
                vram_cap_bytes: None,
                pcie_h2d_gbps: 25.0,
                steps: 4,
                block_compute_ms_hint: 1.0,
            },
        );
        AuthorSession::new(engine, spec)
    }

    #[test]
    fn room_is_made_once_and_only_where_all_of_it_fits() {
        let resolver = MemoryWeightResolver::new();
        // On a card of 8 GiB.
        let ask = |free: u64, wanted: u64| {
            let mut asked = Vec::new();
            let mut session = test_session();
            let mut host = SessionRequestHost::new(&mut session)
                .with_resolver(&resolver)
                .with_speculative_vram_headroom_bytes(Some(free))
                .with_relieve_vram_cb(|bytes, hard| asked.push((bytes, hard)));
            let x = TensorDesc::contiguous([512, 512], DType::F32);
            let room = with_request(&mut host, |req| req.room_beside(&[("x", x)], wanted, |ops, v| ops.add(v[0], v[0])));
            drop(host);
            (room.unwrap(), asked)
        };
        let (free, asked) = ask(8 << 30, 512 << 20);
        assert!(free.on_card > 512 << 20 && free.now == free.on_card && asked.is_empty(), "{free:?}, {asked:?}");
        let (full, asked) = ask(100 << 20, 512 << 20);
        assert_eq!((full.on_card, full.in_ram), (free.on_card, free.in_ram), "what is free now doesn't count");
        assert!(full.now < 100 << 20 && matches!(asked[..], [(bytes, false)] if bytes > 512 << 20), "{full:?}, {asked:?}");
        assert_eq!(ask(100 << 20, 8 << 30), (full, vec![]), "nothing leaves for what the card can't have");
    }

    #[test]
    fn only_the_weights_a_computation_reads_count_as_there() {
        let store = crate::author::CheckpointWeightStore::new();
        for key in ["steps.weight", "decoder.weight"] {
            store.insert_f32("model", key, [64, 64], &[1.0; 4096]).unwrap();
        }
        let mut session = test_session();
        session.backend_mut().set_retain_pinned_within_budget(true);
        session.rebind_weights(Arc::new(store));
        let mut asked = Vec::new();
        let mut host = SessionRequestHost::new(&mut session)
            .with_speculative_vram_headroom_bytes(Some(0))
            .with_relieve_vram_cb(|bytes, _| asked.push(bytes));
        with_request(&mut host, |req| {
            for key in ["steps", "decoder"] {
                let ask = |req: &mut Request<'_>| {
                    let x = TensorDesc::contiguous([1, 64], DType::F32);
                    assert!(req.room_beside(&[("x", x)], 0, |ops, v| ops.linear("steps", v[0], 64)).unwrap().on_card > 0);
                };
                ask(req);
                let x = block_on(req.import(HostTensor::from_f32(&[1.0; 64], [1, 64]).unwrap())).unwrap();
                block_on(req.compute(&x, |ops, v| ops.linear(key, v, 64))).unwrap();
                ask(req);
            }
        });
        drop(host);
        let [none, steps, still_steps, both] = asked[..] else { panic!("{asked:?}") };
        assert_eq!((none - steps, steps, both), (4 * 4096, still_steps, steps), "the decoder's weights aren't the steps'");
    }

    #[test]
    fn sample_and_sample_streams_sync_compute_before_each_step_progress() {
        let resolver = MemoryWeightResolver::new();
        let x0_data = HostTensor::from_f32(&[1.0, 2.0, 3.0, 4.0], vec![1, 4]).unwrap();

        // 1. Single-stream `Request::sample`: 4 steps -> `sync_compute` called strictly before
        //    each `on_progress(step, 4, "denoising")`.
        {
            let mut session = test_session();
            let mut host = SessionRequestHost::new(&mut session).with_resolver(&resolver);
            let syncs = Arc::clone(&host.sync_compute_calls);
            let observed: Arc<Mutex<Vec<(usize, usize, usize)>>> = Arc::new(Mutex::new(Vec::new()));
            let obs_cb = Arc::clone(&observed);
            let syncs_cb = Arc::clone(&syncs);
            host = host.with_progress_cb(move |step, total, stage| {
                if stage == "denoising" {
                    obs_cb
                        .lock()
                        .unwrap()
                        .push((step, total, syncs_cb.load(Ordering::SeqCst)));
                }
            });
            let sampler = Sampler::new(
                SamplerKind::Euler,
                Grid::Times {
                    t: vec![0.0, 0.25, 0.5, 0.75, 1.0],
                    increasing: true,
                },
                PredictionKind::Velocity,
            )
            .unwrap()
            .with_progress_stage(Some("denoising"));

            let out = with_request(&mut host, |req| -> AuthorResult<HostTensor> {
                let x0 = block_on(req.import(x0_data.clone()))?;
                let y = block_on(req.sample(x0, &sampler, &(), |_ops, x, _step, _cond| Ok(x)))?;
                block_on(req.readback(&y))
            })
            .expect("single-stream sample succeeds");
            assert_eq!(out.desc().shape, vec![1, 4]);
            assert_eq!(
                *observed.lock().unwrap(),
                vec![(1, 4, 1), (2, 4, 2), (3, 4, 3), (4, 4, 4)]
            );
            assert_eq!(syncs.load(Ordering::SeqCst), 4);
        }

        // 2. Multi-stream `Request::sample_streams`: 4 steps across 2 streams -> `sync_compute`
        //    called strictly once per step BEFORE each `on_progress(step, 4, "denoising")`.
        {
            let mut session = test_session();
            let mut host = SessionRequestHost::new(&mut session).with_resolver(&resolver);
            let syncs = Arc::clone(&host.sync_compute_calls);
            let observed: Arc<Mutex<Vec<(usize, usize, usize)>>> = Arc::new(Mutex::new(Vec::new()));
            let obs_cb = Arc::clone(&observed);
            let syncs_cb = Arc::clone(&syncs);
            host = host.with_progress_cb(move |step, total, stage| {
                if stage == "denoising" {
                    obs_cb
                        .lock()
                        .unwrap()
                        .push((step, total, syncs_cb.load(Ordering::SeqCst)));
                }
            });
            let s0 = StreamUpdateSchedule::from_dts(vec![0.25, 0.25, 0.25, 0.25]).unwrap();
            let s1 = StreamUpdateSchedule::from_dts(vec![0.1, 0.1, 0.1, 0.1]).unwrap();
            let base = Sampler::new(
                SamplerKind::Euler,
                Grid::Times {
                    t: vec![0.0, 0.25, 0.5, 0.75, 1.0],
                    increasing: true,
                },
                PredictionKind::Velocity,
            )
            .unwrap()
            .with_progress_stage(Some("denoising"));
            let ms = MultiStreamSampler::from_base(base, vec![s0, s1]).unwrap();

            let outs = with_request(&mut host, |req| -> AuthorResult<Vec<HostTensor>> {
                let a = block_on(req.import(x0_data.clone()))?;
                let b = block_on(req.import(x0_data.clone()))?;
                let ys = block_on(req.sample_streams(
                    vec![a, b],
                    &ms,
                    &(),
                    |_ops, xs, _step, _cond| Ok(vec![Some(xs[0]), Some(xs[1])]),
                ))?;
                Ok(vec![block_on(req.readback(&ys[0]))?, block_on(req.readback(&ys[1]))?])
            })
            .expect("multi-stream sample_streams succeeds");
            assert_eq!(outs.len(), 2);
            assert_eq!(
                *observed.lock().unwrap(),
                vec![(1, 4, 1), (2, 4, 2), (3, 4, 3), (4, 4, 4)]
            );
            assert_eq!(syncs.load(Ordering::SeqCst), 4);
        }
    }

    #[test]
    fn a_passs_large_outputs_leave_when_later_steps_read_them() {
        // Two of 256 MiB, and two of half that. The last output is small, and nothing reads it.
        for (row, left) in [(1 << 26, 2), (1 << 25, 0)] {
            let resolver = MemoryWeightResolver::new();
            let mut session = test_session();
            let mut host = SessionRequestHost::new(&mut session).with_resolver(&resolver);
            host.as_on_card = Some(Vec::new());
            with_request(&mut host, |req| {
                let x = req.zeros(TensorDesc::contiguous([1, row], DType::F32))?;
                block_on(req.compute_many(&x, |o, x| {
                    let key = o.reshape(x, [row, 1])?;
                    let value = o.reshape(key, [1, row])?;
                    Ok(vec![key, value, o.slice(value, 1, 0, 4)?])
                }))
                .map(|made| assert_eq!(made.len(), 3))
            })
            .unwrap();
            assert_eq!(host.as_on_card.take().unwrap(), [(0, left)]);
        }
    }

    #[test]
    fn a_steps_large_inputs_are_read_where_they_lie_while_theyre_on_the_card() {
        const STEPS: usize = 3;
        let base = || {
            let t = (0..=STEPS).map(|i| i as f32 / STEPS as f32).collect();
            Sampler::new(SamplerKind::Euler, Grid::Times { t, increasing: true }, PredictionKind::Velocity).unwrap()
        };
        // The first one is used up before the block, so it would only take room from it.
        fn sum<'g>(o: &Ops<'g>, x: Value<'g>, keys: &[Value<'g>]) -> AuthorResult<Value<'g>> {
            let add = |o: &Ops<'g>, x, key| o.add(x, o.slice(key, 1, 0, 4)?);
            let x = add(o, x, keys[0])?;
            o.block(0, "blocks", |o| keys[1..].iter().try_fold(x, |x, &key| add(o, x, key)))
        }
        // 256 MiB each, and half of that together with a small one.
        for (key, held) in [(1 << 26, 2), (1 << 25, 0)] {
            for way in ["sample", "sample_streams", "advance"] {
                let resolver = MemoryWeightResolver::new();
                let mut session = test_session();
                let mut host = SessionRequestHost::new(&mut session).with_resolver(&resolver);
                host.as_on_card = Some(Vec::new());
                with_request(&mut host, |req| {
                    let f32s = |n| TensorDesc::contiguous([1, n], DType::F32);
                    let x = req.zeros(f32s(4))?;
                    let keys = vec![req.zeros(f32s(1 << 20))?, req.zeros(f32s(key))?, req.zeros(f32s(key))?];
                    match way {
                        "sample" => {
                            block_on(req.sample(x, &base(), &keys, |o, x, _, keys| sum(o, x, &keys)))?;
                        }
                        "sample_streams" => {
                            let dts = || StreamUpdateSchedule::from_dts(vec![0.5; STEPS]).unwrap();
                            let sampler = MultiStreamSampler::from_base(base(), vec![dts(), dts()]).unwrap();
                            let xs = vec![x, req.zeros(f32s(4))?];
                            block_on(req.sample_streams(xs, &sampler, &keys, |o, xs, _, keys| {
                                Ok(vec![Some(sum(o, xs[0], &keys)?), Some(xs[1])])
                            }))?;
                        }
                        _ => {
                            let mut state = block_on(req.state(x))?;
                            for _ in 0..STEPS {
                                block_on(req.advance(&mut state, &keys, |o, x, keys| sum(o, x, &keys)))?;
                            }
                        }
                    }
                    AuthorResult::Ok(())
                })
                .unwrap();
                assert_eq!(host.as_on_card.take().unwrap(), [(held, 0), (0, 0), (held, 0)], "{way}");
            }
        }
    }
}

#[cfg(test)]
mod distributed_tests {
    use std::sync::Condvar;
    use std::time::Duration;

    use super::*;
    use crate::author::pipeline::{OperationId, RequestSpec};
    use crate::exec::HardwareBudget;

    struct MockGangBus {
        world_size: usize,
        broadcast_calls: AtomicUsize,
        gather_calls: AtomicUsize,
        broadcasts: Mutex<Vec<Vec<u8>>>,
        bcast_cv: Condvar,
        gathers: Mutex<Vec<Vec<Option<Vec<u8>>>>>,
        gather_cv: Condvar,
    }

    impl MockGangBus {
        fn new(world_size: usize) -> Arc<Self> {
            Arc::new(Self {
                world_size,
                broadcast_calls: AtomicUsize::new(0),
                gather_calls: AtomicUsize::new(0),
                broadcasts: Mutex::new(Vec::new()),
                bcast_cv: Condvar::new(),
                gathers: Mutex::new(Vec::new()),
                gather_cv: Condvar::new(),
            })
        }

        fn broadcast(&self, rank: usize, seq: usize, rank0_payload: Option<&[u8]>) -> AuthorResult<Vec<u8>> {
            self.broadcast_calls.fetch_add(1, Ordering::SeqCst);
            let mut slots = self.broadcasts.lock().unwrap();
            if rank == 0 {
                let bytes = rank0_payload.expect("rank 0 payload").to_vec();
                assert_eq!(slots.len(), seq);
                slots.push(bytes.clone());
                self.bcast_cv.notify_all();
                Ok(bytes)
            } else {
                assert!(rank0_payload.is_none());
                let (guard, timeout) = self
                    .bcast_cv
                    .wait_timeout_while(slots, Duration::from_secs(5), |s| s.len() <= seq)
                    .unwrap();
                assert!(!timeout.timed_out(), "rank {rank} timed out on broadcast seq {seq}");
                Ok(guard[seq].clone())
            }
        }

        fn gather_ragged(
            &self,
            rank: usize,
            seq: usize,
            local_payload: &[u8],
            rank_byte_counts: &[usize],
        ) -> AuthorResult<Option<Vec<u8>>> {
            self.gather_calls.fetch_add(1, Ordering::SeqCst);
            assert_eq!(rank_byte_counts.len(), self.world_size);
            assert_eq!(local_payload.len(), rank_byte_counts[rank]);
            let mut rounds = self.gathers.lock().unwrap();
            while rounds.len() <= seq {
                rounds.push(vec![None; self.world_size]);
            }
            rounds[seq][rank] = Some(local_payload.to_vec());
            self.gather_cv.notify_all();
            if rank == 0 {
                let (guard, timeout) = self
                    .gather_cv
                    .wait_timeout_while(rounds, Duration::from_secs(5), |r| r[seq].iter().any(Option::is_none))
                    .unwrap();
                assert!(!timeout.timed_out(), "rank 0 timed out on gather seq {seq}");
                let mut out = Vec::new();
                for (r, &expected) in rank_byte_counts.iter().enumerate() {
                    let piece = guard[seq][r].as_ref().expect("populated");
                    assert_eq!(piece.len(), expected);
                    out.extend_from_slice(piece);
                }
                Ok(Some(out))
            } else {
                Ok(None)
            }
        }
    }

    struct MockGangTransport {
        rank_cfg: UlyssesRankConfig,
        bus: Arc<MockGangBus>,
        bcast_seq: usize,
        gather_seq: usize,
    }

    impl MockGangTransport {
        fn new(rank: usize, world_size: usize, bus: Arc<MockGangBus>) -> Self {
            Self { rank_cfg: UlyssesRankConfig { rank, world_size }, bus, bcast_seq: 0, gather_seq: 0 }
        }
    }

    impl UlyssesTransport for MockGangTransport {
        fn ulysses_rank(&self) -> UlyssesRankConfig { self.rank_cfg }
        fn ulysses_broadcast_bytes(&mut self, rank0_payload: Option<&[u8]>) -> AuthorResult<Vec<u8>> {
            let seq = self.bcast_seq;
            self.bcast_seq += 1;
            self.bus.broadcast(self.rank_cfg.rank, seq, rank0_payload)
        }
        fn ulysses_gather_bytes_ragged(
            &mut self,
            local_payload: &[u8],
            rank_byte_counts: &[usize],
        ) -> AuthorResult<Option<Vec<u8>>> {
            let seq = self.gather_seq;
            self.gather_seq += 1;
            self.bus.gather_ragged(self.rank_cfg.rank, seq, local_payload, rank_byte_counts)
        }
    }

    fn make_session(req_id: u64) -> (AuthorSession, CancelToken) {
        let spec = RequestSpec::new(
            req_id,
            OperationId::new("test", "distributed"),
            HardwareBudget {
                usable_vram_bytes: 1 << 30,
                vram_cap_bytes: None,
                pcie_h2d_gbps: 25.0,
                steps: 4,
                block_compute_ms_hint: 1.0,
            },
        );
        let tok = spec.cancel_token();
        (AuthorSession::new(crate::Engine::cpu(crate::SmArch::Sm120), spec), tok)
    }

    fn run_gang<R: Send>(
        world_size: usize,
        f: impl Fn(usize, &mut Request<'_>) -> R + Sync,
    ) -> (Vec<R>, Arc<MockGangBus>) {
        let bus = MockGangBus::new(world_size);
        let results = std::thread::scope(|s| {
            let handles: Vec<_> = (0..world_size)
                .map(|rank| {
                    let bus = Arc::clone(&bus);
                    let f = &f;
                    s.spawn(move || {
                        let resolver = MemoryWeightResolver::new();
                        let (mut session, _) = make_session(100 + rank as u64);
                        let mut host = SessionRequestHost::new(&mut session)
                            .with_resolver(&resolver)
                            .with_ulysses_transport(MockGangTransport::new(rank, world_size, bus));
                        with_request(&mut host, |req| f(rank, req))
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        (results, bus)
    }

    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    struct SampleMeta {
        tag: String,
        steps: usize,
        flags: Vec<bool>,
    }

    #[test]
    fn single_gpu_zero_collective_and_zero_d2h_invariant() {
        let resolver = MemoryWeightResolver::new();
        let (mut session, _) = make_session(1);
        let bus = MockGangBus::new(1);
        let mut host = SessionRequestHost::new(&mut session)
            .with_resolver(&resolver)
            .with_ulysses_transport(MockGangTransport::new(0, 1, Arc::clone(&bus)));
        let ht = HostTensor::from_f32(&[1.5, -2.25, 3.75, 0.5], [2, 2]).unwrap();
        let expected_import_bytes = ht.byte_len() as u64;

        with_request(&mut host, |req| -> AuthorResult<()> {
            assert!(!req.distributed().is_distributed());
            assert!(req.distributed().is_leader());
            assert!(!req.distributed().is_follower());
            assert!(req.distributed().all_true(true)?);
            assert!(!req.distributed().all_true(false)?);

            let meta = SampleMeta { tag: "solo".into(), steps: 8, flags: vec![true, false] };
            assert_eq!(req.distributed().broadcast_tensors(Some(vec![ht.clone()]))?, vec![ht.clone()]);
            let plan = DistributedPlan::new(meta.clone()).with_tensor(ht.clone()).with_blob(vec![7, 8, 9]);
            let got = req.distributed().broadcast_plan(Some(plan))?;
            assert_eq!((got.meta, got.tensors, got.blobs), (meta, vec![ht.clone()], vec![vec![7, 8, 9]]));

            let dev = block_on(req.import(ht.clone()))?;
            let dev = block_on(req.distributed().broadcast_device_tensor(Some(dev), Some(DType::Bf16)))?;
            assert_eq!((dev.dtype(), dev.shape()), (DType::F32, [2, 2].as_slice()));

            let out = block_on(req.distributed().leader_prepare_then_run(
                async |_| Ok(LeaderPrep::Proceed { plan: DistributedPlan::new(42u32), leader_local: dev }),
                async |_, p, local| {
                    assert_eq!((p.meta, local.expect("local").dtype()), (42u32, DType::F32));
                    Ok("ran")
                },
            ))?;
            assert_eq!(out, DistributedRun::Leader("ran"));

            let short = block_on(req.distributed().leader_prepare_then_run(
                async |_| Ok(LeaderPrep::<u32, (), _>::ShortCircuit("skipped")),
                async |_, _, _| unreachable!("ShortCircuit must not call run"),
            ))?;
            assert_eq!(short, DistributedRun::Leader("skipped"));
            Ok(())
        })
        .unwrap();

        assert_eq!((bus.broadcast_calls.load(Ordering::SeqCst), bus.gather_calls.load(Ordering::SeqCst)), (0, 0));
        let totals = host.transfer_totals();
        assert_eq!(totals.total_d2h_bytes(), 0);
        assert_eq!(totals.total_h2d_bytes(), expected_import_bytes);
    }

    #[test]
    fn multi_rank_collectives_plan_device_tensor_and_corruption_rejection() {
        let meta = SampleMeta { tag: "gang-3".into(), steps: 12, flags: vec![true, true, false] };
        let t_f32 = HostTensor::from_f32(&[1.0, -2.5, 3.25, 4.0], [2, 2]).unwrap();
        let t_bf16 = HostTensor::from_f32_as(&[0.5, -1.0, 2.0, -4.0], [1, 2, 2], DType::Bf16)
            .unwrap()
            .with_layout(Layout::Nhwc);
        let t_empty = HostTensor::from_f32(&[], [0]).unwrap();
        let pos_blob: Vec<u8> = [1.25_f64, -3.5_f64, 42.0_f64].iter().flat_map(|v| v.to_le_bytes()).collect();
        let dev_src = HostTensor::from_f32(&[1.0, -0.5, 2.25, 3.5], [1, 4]).unwrap();

        let (res, _) = run_gang(3, |rank, req| -> AuthorResult<()> {
            assert!(req.distributed().is_distributed());
            assert_eq!((req.distributed().is_leader(), req.distributed().is_follower()), (rank == 0, rank > 0));
            assert!(req.distributed().all_true(true)?);
            assert!(!req.distributed().all_true(rank != 1)?);
            assert!(!req.distributed().all_true(rank != 0)?);

            let ts = req.distributed().broadcast_tensors(
                (rank == 0).then(|| vec![t_f32.clone(), t_bf16.clone(), t_empty.clone()]),
            )?;
            assert_eq!(ts, vec![t_f32.clone(), t_bf16.clone(), t_empty.clone()]);
            assert_eq!(ts[1].layout(), Layout::Nhwc);

            let p = req.distributed().broadcast_plan((rank == 0).then(|| {
                DistributedPlan::new(meta.clone())
                    .with_tensor(t_f32.clone())
                    .with_tensor(t_bf16.clone())
                    .with_blob(pos_blob.clone())
            }))?;
            assert_eq!((p.meta, p.tensors, p.blobs), (meta.clone(), vec![t_f32.clone(), t_bf16.clone()], vec![pos_blob.clone()]));

            let r0_dev = if rank == 0 { Some(block_on(req.import(dev_src.clone()))?) } else { None };
            let dev_out = block_on(req.distributed().broadcast_device_tensor(r0_dev, Some(DType::Bf16)))?;
            assert_eq!(dev_out.dtype(), if rank == 0 { DType::F32 } else { DType::Bf16 });
            assert_eq!(block_on(req.readback(&dev_out))?.to_f32()?, vec![1.0, -0.5, 2.25, 3.5]);
            Ok(())
        });
        for r in res {
            r.unwrap();
        }

        let valid = encode_distributed_plan(&DistributedPlan::new(meta).with_tensor(t_f32).with_blob(pos_blob)).unwrap();
        assert!(decode_distributed_plan::<SampleMeta>(&valid[..2]).is_err());
        assert!(decode_distributed_plan::<SampleMeta>(&valid[..valid.len() - 1]).is_err());
        let mut extra = valid.clone();
        extra.push(0xAA);
        assert!(decode_distributed_plan::<SampleMeta>(&extra).is_err());
        let hdr_len = u32::from_le_bytes(valid[..4].try_into().unwrap()) as usize;
        for bad_len in [4u64, u64::MAX] {
            let mut bad = valid.clone();
            bad[4 + hdr_len..4 + hdr_len + 8].copy_from_slice(&bad_len.to_le_bytes());
            assert!(decode_distributed_plan::<SampleMeta>(&bad).is_err());
        }
        // Forged header with huge `blob_count` must fail BEFORE `Vec::with_capacity` OOMs.
        let forged_hdr = format!(
            r#"{{"meta":{{"tag":"dos","steps":1,"flags":[]}},"tensor_descs":[],"blob_count":{}}}"#,
            usize::MAX
        );
        let mut forged = Vec::with_capacity(4 + forged_hdr.len());
        forged.extend_from_slice(&(forged_hdr.len() as u32).to_le_bytes());
        forged.extend_from_slice(forged_hdr.as_bytes());
        assert!(decode_distributed_plan::<SampleMeta>(&forged).is_err());
    }

    #[test]
    fn multi_rank_leader_prepare_then_run_all_outcomes() {
        // 1. Proceed
        let prep_calls = AtomicUsize::new(0);
        let run_calls = AtomicUsize::new(0);
        let (out, _) = run_gang(2, |_, req| {
            block_on(req.distributed().leader_prepare_then_run(
                async |_| {
                    prep_calls.fetch_add(1, Ordering::SeqCst);
                    Ok(LeaderPrep::Proceed {
                        plan: DistributedPlan::new("go".to_owned())
                            .with_tensor(HostTensor::from_f32(&[3.0, 4.0], [2]).unwrap()),
                        leader_local: 99usize,
                    })
                },
                async |req, plan, local| {
                    run_calls.fetch_add(1, Ordering::SeqCst);
                    assert_eq!((plan.meta.as_str(), plan.tensors[0].to_f32()?), ("go", vec![3.0, 4.0]));
                    assert_eq!(local, req.distributed().is_leader().then_some(99usize));
                    Ok(local.unwrap_or(0) + 1)
                },
            ))
        });
        assert_eq!((prep_calls.load(Ordering::SeqCst), run_calls.load(Ordering::SeqCst)), (1, 2));
        assert_eq!(out[0].as_ref().unwrap(), &DistributedRun::Leader(100));
        assert_eq!(out[1].as_ref().unwrap(), &DistributedRun::FollowerDone);

        // 2. ShortCircuit
        let sc_runs = AtomicUsize::new(0);
        let (out, _) = run_gang(2, |_, req| {
            block_on(req.distributed().leader_prepare_then_run(
                async |_| Ok(LeaderPrep::<String, (), _>::ShortCircuit("passthrough".to_owned())),
                async |_, _, _| { sc_runs.fetch_add(1, Ordering::SeqCst); Ok(String::new()) },
            ))
        });
        assert_eq!(sc_runs.load(Ordering::SeqCst), 0);
        assert_eq!(out[0].as_ref().unwrap(), &DistributedRun::Leader("passthrough".to_owned()));
        assert_eq!(out[1].as_ref().unwrap(), &DistributedRun::FollowerDone);

        // 3. LeaderFailed (unblocks followers cleanly with Cancelled, preserves rank-0 error type)
        let (out, _) = run_gang(2, |_, req| {
            block_on(req.distributed().leader_prepare_then_run(
                async |_| -> AuthorResult<LeaderPrep<String, (), ()>> {
                    Err(AuthorError::MissingWeight { slot: "upscaler".into(), key: "conv_in.weight".into() })
                },
                async |_, _, _| unreachable!("must not run"),
            ))
        });
        assert!(matches!(out[0], Err(AuthorError::MissingWeight { ref slot, .. }) if slot == "upscaler"));
        assert!(matches!(out[1], Err(AuthorError::Cancelled)));

        // 4. Paused inside shared run
        fn paused<T: std::fmt::Debug>(out: &AuthorResult<T>) -> (Option<Vec<u8>>, usize, usize) {
            match out {
                Err(AuthorError::Paused { state, next_step, total_steps }) => (state.as_ref().map(|s| s.bytes().to_vec()), *next_step, *total_steps),
                other => panic!("not paused: {other:?}"),
            }
        }
        let (out, _) = run_gang(2, |_, req| {
            block_on(req.distributed().leader_prepare_then_run(
                async |_| Ok(LeaderPrep::Proceed { plan: DistributedPlan::new(8usize), leader_local: () }),
                async |req, p, _| {
                    let bytes: &[u8] = if req.distributed().is_leader() { b"ckpt" } else { &[] };
                    req.finish_paused(bytes, 3, p.meta)
                },
            ))
        });
        assert_eq!((paused(&out[0]), paused(&out[1])), ((Some(b"ckpt".to_vec()), 3, 8), (None, 3, 8)));

        // 5a. Paused inside rank-0 prepare broadcasts LeaderPaused so followers exit cleanly
        let (out, _) = run_gang(2, |_, req| {
            block_on(req.distributed().leader_prepare_then_run(
                async |req| -> AuthorResult<LeaderPrep<u32, (), ()>> {
                    req.finish_paused(b"prep-ckpt", 1, 4)?;
                    unreachable!("finish_paused returns Err(Paused)")
                },
                async |_, _, _| unreachable!("must not run"),
            ))
        });
        assert_eq!((paused(&out[0]), paused(&out[1])), ((Some(b"prep-ckpt".to_vec()), 1, 4), (None, 1, 4)));

        // 5b. All cancellation variants inside rank-0 prepare emit ZERO trailing NCCL calls
        for kind in 0..3u8 {
            let bus = MockGangBus::new(2);
            let resolver = MemoryWeightResolver::new();
            let (mut session, tok) = make_session(240 + u64::from(kind));
            let mut host = SessionRequestHost::new(&mut session)
                .with_resolver(&resolver)
                .with_ulysses_transport(MockGangTransport::new(0, 2, Arc::clone(&bus)));
            let res = with_request(&mut host, |req| {
                block_on(req.distributed().leader_prepare_then_run(
                    async |_| -> AuthorResult<LeaderPrep<u32, (), ()>> {
                        match kind {
                            0 => {
                                tok.cancel();
                                Err(AuthorError::Cancelled)
                            }
                            1 => Err(AuthorError::Exec(crate::exec::ExecError::Cancelled)),
                            _ => Err(AuthorError::Strassen(crate::Error::Cancelled)),
                        }
                    },
                    async |_, _, _| unreachable!("must not run"),
                ))
            });
            assert!(matches!(
                res,
                Err(AuthorError::Cancelled
                    | AuthorError::Exec(crate::exec::ExecError::Cancelled)
                    | AuthorError::Strassen(crate::Error::Cancelled))
            ));
            assert_eq!((bus.broadcast_calls.load(Ordering::SeqCst), bus.gather_calls.load(Ordering::SeqCst)), (0, 0));
        }
    }

    #[test]
    fn gather_row_shards_f32_counterexample_multi_rank_empty_shards_and_error_agreement() {
        // 1. Single-GPU: zero collectives and exact validation.
        let global_seq = 137usize;
        let target_indices: Vec<usize> = (19..112).collect();
        let cols = 4usize;
        let mut orig: Vec<f32> = (0..target_indices.len() * cols)
            .map(|i| (i as f32) * 0.25 - 3.0)
            .collect();
        orig[3] = -0.0_f32;
        {
            let resolver = MemoryWeightResolver::new();
            let (mut session, _) = make_session(300);
            let bus = MockGangBus::new(1);
            let mut host = SessionRequestHost::new(&mut session)
                .with_resolver(&resolver)
                .with_ulysses_transport(MockGangTransport::new(0, 1, Arc::clone(&bus)));
            let plan = UlyssesRowShardPlan::build(global_seq, UlyssesRankConfig::single(), &target_indices);
            with_request(&mut host, |req| -> AuthorResult<()> {
                let got = req
                    .distributed()
                    .gather_row_shards_f32(&plan, &orig, target_indices.len(), cols)?
                    .expect("single rank returns Some");
                assert_eq!(
                    got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    orig.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                );
                assert!(req
                    .distributed()
                    .gather_row_shards_f32(&plan, &orig[..orig.len() - 1], target_indices.len(), cols)
                    .is_err());
                Ok(())
            })
            .unwrap();
            assert_eq!((bus.broadcast_calls.load(Ordering::SeqCst), bus.gather_calls.load(Ordering::SeqCst)), (0, 0));
        }

        // 2. Distributed counterexample (137 -> 69, target 19..112 -> 50 & 43 rows) + separate
        //    video/audio noncontiguous & empty-rank streams across world sizes 2, 4, 7, 8.
        let audio_indices = vec![20usize, 21, 22, 23, 24, 25];
        let video_indices = vec![2usize, 3, 18, 68, 69, 70, 12, 13, 130, 136];
        let orig_a: Vec<f32> = (0..audio_indices.len() * 3).map(|i| -(i as f32) - 0.5).collect();
        let orig_v: Vec<f32> = (0..video_indices.len() * 5).map(|i| (i as f32) * 1.5 + 0.125).collect();

        for ws in [2usize, 4, 7, 8] {
            let (results, _) = run_gang(ws, |rank, req| -> AuthorResult<(Option<Vec<f32>>, Option<Vec<f32>>, Option<Vec<f32>>)> {
                let rc = req.distributed().rank();
                let plan_ce = UlyssesRowShardPlan::build(global_seq, rc, &target_indices);
                if ws == 2 {
                    assert_eq!(plan_ce.rank_row_counts, vec![50, 43]);
                }
                let local_ce = if plan_ce.local_row_count > 0 {
                    plan_ce.gather_local_rows_f32(&orig, cols)
                } else {
                    Vec::new()
                };
                let g_ce = req
                    .distributed()
                    .gather_row_shards_f32(&plan_ce, &local_ce, target_indices.len(), cols)?;

                let plan_a = UlyssesRowShardPlan::build(global_seq, rc, &audio_indices);
                let local_a = if plan_a.local_row_count > 0 {
                    plan_a.gather_local_rows_f32(&orig_a, 3)
                } else {
                    Vec::new()
                };
                let g_a = req
                    .distributed()
                    .gather_row_shards_f32(&plan_a, &local_a, audio_indices.len(), 3)?;

                let plan_v = UlyssesRowShardPlan::build(global_seq, rc, &video_indices);
                let local_v = if plan_v.local_row_count > 0 {
                    plan_v.gather_local_rows_f32(&orig_v, 5)
                } else {
                    Vec::new()
                };
                let g_v = req
                    .distributed()
                    .gather_row_shards_f32(&plan_v, &local_v, video_indices.len(), 5)?;

                if rank > 0 {
                    assert!(g_ce.is_none() && g_a.is_none() && g_v.is_none());
                }
                Ok((g_ce, g_a, g_v))
            });
            let (r0_ce, r0_a, r0_v) = results[0].as_ref().unwrap();
            assert_eq!(
                r0_ce.as_ref().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                orig.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "ws={ws} counterexample roundtrip mismatch"
            );
            assert_eq!(r0_a.as_ref().unwrap(), &orig_a, "ws={ws} audio roundtrip mismatch");
            assert_eq!(r0_v.as_ref().unwrap(), &orig_v, "ws={ws} video roundtrip mismatch");
            for r in &results[1..] {
                assert_eq!(r.as_ref().unwrap(), &(None, None, None));
            }
        }

        // 3. Cross-rank error agreement: rank 1 passes wrong shard length -> ALL ranks return Err
        //    after the 1 preflight gather + 1 broadcast, NEVER entering the payload gather!
        let (bad_len_out, bad_len_bus) = run_gang(2, |rank, req| {
            let plan = UlyssesRowShardPlan::build(global_seq, req.distributed().rank(), &target_indices);
            let mut local = plan.gather_local_rows_f32(&orig, cols);
            if rank == 1 {
                local.pop();
            }
            req.distributed()
                .gather_row_shards_f32(&plan, &local, target_indices.len(), cols)
        });
        assert!(bad_len_out[0].is_err() && bad_len_out[1].is_err());
        // Only 1 preflight gather per rank (= 2 calls) + 1 broadcast per rank (= 2 calls), ZERO payload gather.
        assert_eq!(bad_len_bus.gather_calls.load(Ordering::SeqCst), 2);
        assert_eq!(bad_len_bus.broadcast_calls.load(Ordering::SeqCst), 2);

        // 4. Cross-rank error agreement: empty rank accidentally passes 1-row zero placeholder -> ALL ranks fail cleanly!
        let (empty_err_out, empty_err_bus) = run_gang(4, |rank, req| {
            let plan = UlyssesRowShardPlan::build(global_seq, req.distributed().rank(), &audio_indices);
            // Rank 3 has local_row_count == 0; passing gather_local_rows_f32 (placeholder len = 3) must fail!
            let local = if plan.local_row_count > 0 || rank == 3 {
                plan.gather_local_rows_f32(&orig_a, 3)
            } else {
                Vec::new()
            };
            req.distributed()
                .gather_row_shards_f32(&plan, &local, audio_indices.len(), 3)
        });
        assert!(empty_err_out.iter().all(Result::is_err));
        assert_eq!(empty_err_bus.gather_calls.load(Ordering::SeqCst), 4);
        assert_eq!(empty_err_bus.broadcast_calls.load(Ordering::SeqCst), 4);

        // 5. Cross-rank plan disagreement: rank 1 uses different target indices -> ALL ranks fail cleanly!
        let (disagree_out, disagree_bus) = run_gang(2, |rank, req| {
            let indices: Vec<usize> = if rank == 0 {
                (19..112).collect()
            } else {
                (20..113).collect()
            };
            let plan = UlyssesRowShardPlan::build(global_seq, req.distributed().rank(), &indices);
            let local = plan.gather_local_rows_f32(&orig, cols);
            req.distributed()
                .gather_row_shards_f32(&plan, &local, indices.len(), cols)
        });
        assert!(disagree_out[0].is_err() && disagree_out[1].is_err());
        assert_eq!(disagree_bus.gather_calls.load(Ordering::SeqCst), 2);
        assert_eq!(disagree_bus.broadcast_calls.load(Ordering::SeqCst), 2);
    }
}
