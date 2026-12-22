//! Narrow `cr-434` / `API-REVISION` lifetime-branded author facade (`Request<'r>`, `Pending<'r, T>`,
//! `Tensor<'r>`, `State<'r, S>`, sealed `Bindings<'r>` / `StateBindings<'r>` / `Conditioning<'r>`,
//! `Canvas`, `Image`, `EntrypointDescriptor`) backed directly by host-owned [`AuthorSession`],
//! [`crate::exec::DeviceTensorStore`] (`#5389`), canonical [`crate::author::child`] (`#5390`), and
//! canonical [`crate::author::sampler`] (`#5392`).
//!
//! Strictly `#![forbid(unsafe_code)]`. Exposes ZERO backend, `Engine`, `CudaExecBackend`, or
//! `HardwareBudget` controls to model authors.

#![forbid(unsafe_code)]

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::future::Future;
use std::marker::PhantomData;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::author::child::{
    CancelToken, Child, ChildDispatcher, ChildWaitPermit, Operation, spawn_via_dispatcher,
};
use crate::author::host_tensor::HostTensor;
use crate::author::net::{
    AuthorError, AuthorResult, MemoryWeightResolver, Ops, Value, WeightResolver, WeightSlot,
};
use crate::author::pipeline::encode_f32_slice;
use crate::author::sampler::{
    Branches, DynamicStepInput, Guidance, Guided, Interval, NoiseSpec, NoiseStream, Prediction,
    Preds, Rng, Sampler, Step, StepFactReads, StepInfo, fill_noise_f32,
};
use crate::author::session::AuthorSession;
use crate::exec::dma_stage::{StagePrefetchPolicy, StagePrefetchQueue};
use crate::exec::graph::{DType, Layout, OpGraph, OpKind, TensorDesc, ValId};
use crate::exec::tensor_store::{
    BoundOutputValue, DeviceTensorId, ExecInput, ExecOutputBinding, SliceUndoRegion, StateSlotId,
};
use crate::toolkit::noise::TorchCpuRng;

type Brand<'a> = PhantomData<fn(&'a ()) -> &'a ()>;

/// Resolved handle triple `(handle_id, backing_id, desc)` issued by a [`RequestHost`].
pub type HandleRecord = (u64, u64, TensorDesc);

/// Canonical prompt value in `strassen::prelude` (`cr-434` §1).
pub type Prompt = cozy_plugin_spec::PromptInput;
/// Canonical deterministic seed type (`cr-434` §1).
pub type Seed = u64;
/// Canonical denoising step count (`cr-434` §1).
pub type Steps = u32;

/// Request-wide host transfer accounting across imports, readbacks, scalar/noise uploads, and
/// graph executions (`cr-444` Spec #4). No transfer between graphs can hide from receipts.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RequestTransferTotals {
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
            .saturating_add(self.scalar_upload_bytes)
            .saturating_add(self.noise_upload_bytes)
            .saturating_add(self.graph_h2d_bytes)
    }

    #[inline]
    pub fn total_d2h_bytes(&self) -> u64 {
        self.readback_bytes.saturating_add(self.graph_d2h_bytes)
    }
}

/// Target image canvas dimensions `(width, height)` in pixels (`cr-434` §1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Canvas {
    pub width: u32,
    pub height: u32,
}

impl Canvas {
    #[inline]
    pub const fn new(width: u32, height: u32) -> Self {
        Self { width, height }
    }
}

impl From<[u32; 2]> for Canvas {
    #[inline]
    fn from([width, height]: [u32; 2]) -> Self {
        Self { width, height }
    }
}

impl From<(u32, u32)> for Canvas {
    #[inline]
    fn from((width, height): (u32, u32)) -> Self {
        Self { width, height }
    }
}

/// Immutable typed image artifact returned by `req.decode_image` and public entrypoints (`cr-434`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Image {
    width: u32,
    height: u32,
    media_type: String,
    bytes: Vec<u8>,
}

impl Image {
    pub fn from_rgb8(width: u32, height: u32, bytes: Vec<u8>) -> AuthorResult<Self> {
        let expected = (width as usize)
            .saturating_mul(height as usize)
            .saturating_mul(3);
        if width == 0 || height == 0 || bytes.len() != expected {
            return Err(AuthorError::InvalidShape {
                op: "Image::from_rgb8".into(),
                detail: format!(
                    "expected {expected} RGB8 bytes for {width}x{height}, got {}",
                    bytes.len()
                ),
            });
        }
        Ok(Self {
            width,
            height,
            media_type: "image/raw-rgb8".into(),
            bytes,
        })
    }

    pub fn from_encoded(
        media_type: impl Into<String>,
        width: u32,
        height: u32,
        bytes: Vec<u8>,
    ) -> Self {
        Self {
            width,
            height,
            media_type: media_type.into(),
            bytes,
        }
    }

    #[inline]
    pub fn width(&self) -> u32 {
        self.width
    }
    #[inline]
    pub fn height(&self) -> u32 {
        self.height
    }
    #[inline]
    pub fn media_type(&self) -> &str {
        &self.media_type
    }
    #[inline]
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }
    #[inline]
    pub fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }
}

/// Static descriptor emitted alongside each `#[entrypoint]` operation (`cr-434` §3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct EntrypointDescriptor {
    pub package: &'static str,
    pub name: &'static str,
    pub input_type: &'static str,
    pub output_type: &'static str,
}

impl EntrypointDescriptor {
    #[inline]
    pub const fn new(
        package: &'static str,
        name: &'static str,
        input_type: &'static str,
        output_type: &'static str,
    ) -> Self {
        Self {
            package,
            name,
            input_type,
            output_type,
        }
    }
}

/// Conversion into a validated latent [`TensorDesc`] for [`Request::noise`].
pub trait IntoNoiseSpec {
    fn into_noise_desc(self) -> AuthorResult<TensorDesc>;
}

impl IntoNoiseSpec for TensorDesc {
    fn into_noise_desc(self) -> AuthorResult<TensorDesc> {
        if self.numel()? == 0 {
            return Err(AuthorError::InvalidShape {
                op: "Request::noise".into(),
                detail: "noise extent must be non-empty".into(),
            });
        }
        Ok(self)
    }
}

impl IntoNoiseSpec for [u32; 2] {
    fn into_noise_desc(self) -> AuthorResult<TensorDesc> {
        let [w, h] = self;
        if w == 0 || h == 0 {
            return Err(AuthorError::InvalidShape {
                op: "Request::noise".into(),
                detail: format!("invalid canvas {w}x{h}"),
            });
        }
        Ok(TensorDesc::contiguous(
            vec![
                1,
                4,
                (h as usize).div_ceil(8).max(1),
                (w as usize).div_ceil(8).max(1),
            ],
            DType::F32,
        ))
    }
}

impl IntoNoiseSpec for Canvas {
    fn into_noise_desc(self) -> AuthorResult<TensorDesc> {
        [self.width, self.height].into_noise_desc()
    }
}

impl IntoNoiseSpec for [usize; 4] {
    fn into_noise_desc(self) -> AuthorResult<TensorDesc> {
        TensorDesc::contiguous(self.to_vec(), DType::F32).into_noise_desc()
    }
}

impl IntoNoiseSpec for Vec<usize> {
    fn into_noise_desc(self) -> AuthorResult<TensorDesc> {
        TensorDesc::contiguous(self, DType::F32).into_noise_desc()
    }
}

impl IntoNoiseSpec for (Vec<usize>, DType) {
    fn into_noise_desc(self) -> AuthorResult<TensorDesc> {
        TensorDesc::contiguous(self.0, self.1).into_noise_desc()
    }
}

/// Eager stage handle borrowing NO `&mut Request<'r>` (`API-REVISION` A7).
///
/// Implements [`Future`] (and thus `IntoFuture`) with `Output = AuthorResult<T>`. Dropping an
/// unawaited `Pending` cancels its stage interest.
#[must_use = "Pending stage handles should be awaited or explicitly dropped"]
pub struct Pending<'r, T> {
    outcome: Option<AuthorResult<T>>,
    reusable: bool,
    cancel_on_drop: Option<CancelToken>,
    _brand: Brand<'r>,
}

impl<'r, T> Pending<'r, T> {
    pub(crate) fn ready(outcome: AuthorResult<T>) -> Self {
        Self {
            outcome: Some(outcome),
            reusable: false,
            cancel_on_drop: None,
            _brand: PhantomData,
        }
    }

    /// Mark this stage result eligible for engine-owned cross-request reuse (`API-REVISION` A17).
    #[inline]
    pub fn reusable(mut self) -> Self {
        self.reusable = true;
        self
    }

    #[inline]
    pub fn is_reusable(&self) -> bool {
        self.reusable
    }
}

impl<T> Unpin for Pending<'_, T> {}

impl<'r, T> Future for Pending<'r, T> {
    type Output = AuthorResult<T>;

    fn poll(mut self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Self::Output> {
        self.cancel_on_drop = None;
        let out = self.outcome.take().unwrap_or_else(|| {
            Err(AuthorError::InvalidOp {
                op: "Pending::poll".into(),
                detail: "Pending handle polled after completion".into(),
            })
        });
        Poll::Ready(out)
    }
}

impl<T> Drop for Pending<'_, T> {
    fn drop(&mut self) {
        if self.outcome.is_some()
            && let Some(tok) = self.cancel_on_drop.take()
        {
            tok.cancel();
        }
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
/// pointers, raw bytes, or serialization. Dropping the final clone enqueues immediate device
/// reclamation on the owning host (`cr-444` Standards #2).
#[derive(Clone)]
pub struct Tensor<'r> {
    request_id: u64,
    handle_id: u64,
    backing_id: u64,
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
    pub fn handle_id(&self) -> u64 {
        self.handle_id
    }
    #[inline]
    pub fn backing_id(&self) -> u64 {
        self.backing_id
    }
    #[inline]
    pub(crate) fn interest_count(&self) -> usize {
        Arc::strong_count(&self.drop_guard)
    }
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
    use crate::author::net::{InputRecorder, Value};
    use crate::author::sampler::Preds;

    pub trait Sealed {}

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
    pub trait ConditioningKind {
        type Pred<'g>;
        fn into_preds<'g>(pred: Self::Pred<'g>) -> Preds<'g>;
    }

    pub struct PlainKind;
    pub struct GuidedKind;

    impl ConditioningKind for PlainKind {
        type Pred<'g> = Value<'g>;
        #[inline]
        fn into_preds<'g>(pred: Value<'g>) -> Preds<'g> {
            Preds::cond_only(pred)
        }
    }

    impl ConditioningKind for GuidedKind {
        type Pred<'g> = Preds<'g>;
        #[inline]
        fn into_preds<'g>(pred: Preds<'g>) -> Preds<'g> {
            pred
        }
    }

    /// One flattened input slot collected from a [`super::Bindings`] container.
    pub enum BoundInput<'r> {
        Tensor(super::Tensor<'r>),
        ScalarF32(f32),
        ScalarI64(i64),
    }

    /// Cursor over recording-local input [`Value<'g>`]s during [`super::Bindings::bind_values`].
    pub struct BindContext<'g> {
        pub(crate) values: &'g [Value<'g>],
        pub(crate) cursor: usize,
        pub(crate) recorder: Option<InputRecorder<'g>>,
    }

    impl<'g> BindContext<'g> {
        #[inline]
        pub(crate) fn new(values: &'g [Value<'g>], recorder: Option<InputRecorder<'g>>) -> Self {
            Self {
                values,
                cursor: 0,
                recorder,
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
    }
}

use __bindings_private::{
    BindContext, BoundInput, ConditioningKind, GuidedKind, NotOwned, Owned, OwnershipKind,
    PlainKind, Sealed,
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

impl<'r> Sealed for Tensor<'r> {}
impl<'r> Bindings<'r> for Tensor<'r> {
    type Values<'g> = Value<'g>;
    type Ownership = Owned;
    type Conditioning = PlainKind;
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

impl Sealed for StepInfo {}
impl<'r> Bindings<'r> for StepInfo {
    type Values<'g> = Step<'g>;
    type Ownership = NotOwned;
    type Conditioning = PlainKind;
    fn is_owned_binding() -> bool {
        false
    }
    fn collect_inputs(&self, out: &mut Vec<BoundInput<'r>>) {
        out.push(BoundInput::ScalarF32(self.sigma));
        out.push(BoundInput::ScalarF32(self.sigma_next));
        out.push(BoundInput::ScalarF32(self.dt()));
        out.push(BoundInput::ScalarF32(self.sigma));
    }
    fn bind_values<'g>(&self, ctx: &mut BindContext<'g>) -> Step<'g> {
        let sigma = ctx.next_value();
        let sigma_next = ctx.next_value();
        let dt = ctx.next_value();
        let timestep = ctx.next_value();
        Step::from_bind_context(*self, sigma, sigma_next, dt, timestep, ctx.recorder())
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

/// Host runtime seam backing [`Request<'r>`] (NEVER exported in `strassen::prelude`).
pub trait RequestHost {
    fn request_id(&self) -> u64;
    fn is_cancelled(&self) -> bool;
    fn cancel_token(&self) -> CancelToken;
    fn next_child_id(&mut self) -> u64;
    fn child_dispatcher(&self) -> Option<&dyn ChildDispatcher> {
        None
    }
    fn child_wait_permit(&self) -> Option<Arc<dyn ChildWaitPermit>> {
        None
    }
    fn default_weight_slot(&self) -> &str {
        WeightSlot::DEFAULT
    }
    fn weight_resolver(&self) -> &dyn WeightResolver;
    fn run_graph_handles(
        &mut self,
        graph: &OpGraph,
        input_handles: &[u64],
    ) -> AuthorResult<Vec<HandleRecord>>;
    fn import_host_tensor(&mut self, tensor: HostTensor) -> AuthorResult<HandleRecord>;
    fn readback_handle(&mut self, handle_id: u64) -> AuthorResult<HostTensor>;
    fn release_handle(&mut self, handle_id: u64);
    fn create_noise(&mut self, seed: u64, desc: TensorDesc) -> AuthorResult<HandleRecord>;
    fn create_noise_spec(&mut self, spec: &NoiseSpec) -> AuthorResult<HandleRecord> {
        let vals = fill_noise_f32(spec)?;
        let bytes = encode_f32_slice(&vals, spec.dtype)?;
        let desc = TensorDesc::contiguous(spec.shape.clone(), spec.dtype);
        let host = HostTensor::from_raw(desc, bytes)?;
        self.import_host_tensor(host)
    }
    fn create_zeros(&mut self, desc: TensorDesc) -> AuthorResult<HandleRecord> {
        let byte_len =
            usize::try_from(desc.byte_len()?).map_err(|_| AuthorError::InvalidShape {
                op: "create_zeros".into(),
                detail: "byte length overflows usize".into(),
            })?;
        let host = HostTensor::from_raw(desc, vec![0u8; byte_len])?;
        self.import_host_tensor(host)
    }
    fn create_scalar_f32(&mut self, value: f32) -> AuthorResult<HandleRecord>;
    fn create_scalar_i64(&mut self, value: i64) -> AuthorResult<HandleRecord> {
        let desc = TensorDesc::contiguous(Vec::new(), DType::I64);
        let host = HostTensor::from_raw(desc, value.to_le_bytes().to_vec())?;
        self.import_host_tensor(host)
    }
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
    ) -> AuthorResult<Vec<u64>> {
        let _ = optional_output;
        let mut versions = Vec::with_capacity(updates.len());
        for &(state_id, expected_version, next_handle) in updates {
            versions.push(self.commit_state(state_id, expected_version, next_handle)?);
        }
        Ok(versions)
    }
    fn abort_state(&mut self, state_id: u64, tentative_handles: &[u64]);
    fn abort_state_group(&mut self, state_ids: &[u64], tentative_handles: &[u64]) {
        if let Some((&first, _)) = state_ids.split_first() {
            self.abort_state(first, tentative_handles);
        } else {
            for &hid in tentative_handles {
                self.release_handle(hid);
            }
        }
    }
    fn drop_state(&mut self, _state_id: u64) {}
    fn in_place_write_slice(
        &mut self,
        _state_id: u64,
        _expected_version: u64,
        _update_handle: u64,
        _axis_starts: &[usize],
    ) -> AuthorResult<Option<SliceUndoRegion>> {
        Ok(None)
    }
    fn restore_undo_region(&mut self, _undo: SliceUndoRegion) -> AuthorResult<()> {
        Ok(())
    }
    fn reclaim_dropped_handles(&mut self) {}
    fn drop_queue(&self) -> Arc<Mutex<Vec<u64>>> {
        Arc::new(Mutex::new(Vec::new()))
    }
    fn state_drop_queue(&self) -> Arc<Mutex<Vec<u64>>> {
        Arc::new(Mutex::new(Vec::new()))
    }
    fn encode_text_hook(&mut self, _prompt: &Prompt) -> AuthorResult<HandleRecord> {
        Err(AuthorError::InvalidOp {
            op: "Request::encode_text".into(),
            detail: "no text encoder slot bound on host".into(),
        })
    }
    fn encode_image_hook(&mut self, _image: &Image) -> AuthorResult<HandleRecord> {
        Err(AuthorError::InvalidOp {
            op: "Request::encode_image".into(),
            detail: "no image encoder slot bound on host".into(),
        })
    }
    fn decode_image_hook(&mut self, _handle_id: u64) -> AuthorResult<Image> {
        Err(AuthorError::InvalidOp {
            op: "Request::decode_image".into(),
            detail: "no image decoder slot bound on host".into(),
        })
    }
    fn on_progress(&mut self, _step: usize, _total: usize, _message: &str) {}
    fn on_preview(&mut self, _label: &str, _bytes: &[u8]) -> AuthorResult<()> {
        Ok(())
    }
}

/// Host-supplied lifetime-branded request capability (`cr-434` §4).
///
/// Ordinary model code receives `&mut Request<'_>` and NEVER constructs a session or accesses
/// `Engine`, `CudaExecBackend`, or `HardwareBudget`.
pub struct Request<'r> {
    host: &'r mut (dyn RequestHost + 'r),
    request_id: u64,
    drop_queue: Arc<Mutex<Vec<u64>>>,
    state_drop_queue: Arc<Mutex<Vec<u64>>>,
    _brand: Brand<'r>,
}

/// Host-only constructor binding a [`RequestHost`] to a fresh [`Request<'r>`] (not in `prelude`).
pub fn make_request<'r>(host: &'r mut (dyn RequestHost + 'r)) -> Request<'r> {
    let request_id = host.request_id();
    let drop_queue = host.drop_queue();
    let state_drop_queue = host.state_drop_queue();
    Request {
        host,
        request_id,
        drop_queue,
        state_drop_queue,
        _brand: PhantomData,
    }
}

struct SampleRecordedCase {
    graph: OpGraph,
    facts: StepFactReads,
    matched_index: Option<usize>,
    matched_guided: Option<bool>,
    matched_terminal: Option<bool>,
    matched_zero_init: Option<bool>,
    matched_apg_first: Option<bool>,
}

impl SampleRecordedCase {
    fn matches(&self, step: &StepInfo, guided: bool, is_terminal: bool, apg_first: bool) -> bool {
        if let Some(idx) = self.matched_index
            && idx != step.index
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
            let cur_zi = step.index < (zi_steps as usize);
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

impl<'r> Request<'r> {
    #[inline]
    fn wrap_tensor(&self, (handle_id, backing_id, desc): HandleRecord) -> Tensor<'r> {
        Tensor {
            request_id: self.request_id,
            handle_id,
            backing_id,
            desc,
            drop_guard: Arc::new(TensorDropGuard {
                handle_id,
                drop_queue: Arc::clone(&self.drop_queue),
            }),
            _brand: PhantomData,
        }
    }

    fn check_tensor(&self, op: &str, t: &Tensor<'r>) -> AuthorResult<()> {
        if t.request_id != self.request_id {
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
                BoundInput::ScalarF32(_) | BoundInput::ScalarI64(_) => {
                    return Err(AuthorError::InvalidOp {
                        op: op.into(),
                        detail: "State requires owned Tensor bindings, not scalar data".into(),
                    });
                }
            }
        }
        Ok(tensors)
    }

    fn bound_input_desc(item: &BoundInput<'r>) -> TensorDesc {
        match item {
            BoundInput::Tensor(t) => t.desc.clone(),
            BoundInput::ScalarF32(_) => TensorDesc::contiguous(Vec::new(), DType::F32),
            BoundInput::ScalarI64(_) => TensorDesc::contiguous(Vec::new(), DType::I64),
        }
    }

    fn materialize_bound_handles(
        &mut self,
        items: &[BoundInput<'r>],
    ) -> AuthorResult<(Vec<u64>, Vec<u64>)> {
        let mut handles = Vec::with_capacity(items.len());
        let mut ephemeral = Vec::new();
        for item in items {
            match item {
                BoundInput::Tensor(t) => handles.push(t.handle_id),
                BoundInput::ScalarF32(v) => match self.host.create_scalar_f32(*v) {
                    Ok((hid, _, _)) => {
                        ephemeral.push(hid);
                        handles.push(hid);
                    }
                    Err(e) => {
                        for eh in ephemeral {
                            self.host.release_handle(eh);
                        }
                        return Err(e);
                    }
                },
                BoundInput::ScalarI64(v) => match self.host.create_scalar_i64(*v) {
                    Ok((hid, _, _)) => {
                        ephemeral.push(hid);
                        handles.push(hid);
                    }
                    Err(e) => {
                        for eh in ephemeral {
                            self.host.release_handle(eh);
                        }
                        return Err(e);
                    }
                },
            }
        }
        Ok((handles, ephemeral))
    }

    fn release_ephemeral(&mut self, ephemeral: &[u64]) {
        for &hid in ephemeral {
            self.host.release_handle(hid);
        }
    }

    pub fn check_cancelled(&self) -> AuthorResult<()> {
        if self.host.is_cancelled() {
            Err(AuthorError::Cancelled)
        } else {
            Ok(())
        }
    }

    pub fn progress(&mut self, step: usize, total: usize, message: &str) {
        self.host.on_progress(step, total, message);
    }

    pub fn preview(&mut self, label: &str, bytes: &[u8]) -> AuthorResult<()> {
        self.check_cancelled()?;
        self.host.on_preview(label, bytes)
    }

    pub fn noise<S: IntoNoiseSpec>(&mut self, seed: Seed, extent: S) -> AuthorResult<Tensor<'r>> {
        self.check_cancelled()?;
        self.host.reclaim_dropped_handles();
        let desc = extent.into_noise_desc()?;
        let rec = self.host.create_noise(seed, desc)?;
        Ok(self.wrap_tensor(rec))
    }

    /// Fill a deterministic tensor from a package-declared [`NoiseSpec`] (`API-REVISION` A4).
    pub fn noise_spec(&mut self, spec: &NoiseSpec) -> AuthorResult<Tensor<'r>> {
        self.check_cancelled()?;
        self.host.reclaim_dropped_handles();
        let rec = self.host.create_noise_spec(spec)?;
        Ok(self.wrap_tensor(rec))
    }

    /// Allocate a zero-initialized tensor on device (used by [`Sampler::history`]).
    pub(crate) fn zeros(&mut self, desc: TensorDesc) -> AuthorResult<Tensor<'r>> {
        self.check_cancelled()?;
        self.host.reclaim_dropped_handles();
        let rec = self.host.create_zeros(desc)?;
        Ok(self.wrap_tensor(rec))
    }

    pub fn import(&mut self, tensor: HostTensor) -> Pending<'r, Tensor<'r>> {
        let res = (|| {
            self.check_cancelled()?;
            self.host.reclaim_dropped_handles();
            let rec = self.host.import_host_tensor(tensor)?;
            Ok(self.wrap_tensor(rec))
        })();
        Pending::ready(res)
    }

    pub fn readback(&mut self, tensor: &Tensor<'r>) -> Pending<'r, HostTensor> {
        let res = (|| {
            self.check_cancelled()?;
            self.host.reclaim_dropped_handles();
            self.check_tensor("Request::readback", tensor)?;
            self.host.readback_handle(tensor.handle_id)
        })();
        Pending::ready(res)
    }

    /// Read back multiple device tensors in one explicit host sync batch (`API-REVISION` A7).
    pub fn readback_many(&mut self, tensors: &[&Tensor<'r>]) -> Pending<'r, Vec<HostTensor>> {
        let res = (|| {
            self.check_cancelled()?;
            self.host.reclaim_dropped_handles();
            for t in tensors {
                self.check_tensor("Request::readback_many", t)?;
            }
            let mut out = Vec::with_capacity(tensors.len());
            for t in tensors {
                out.push(self.host.readback_handle(t.handle_id)?);
            }
            Ok(out)
        })();
        Pending::ready(res)
    }

    pub async fn encode_text(&mut self, prompt: &Prompt) -> AuthorResult<Tensor<'r>> {
        self.check_cancelled()?;
        self.host.reclaim_dropped_handles();
        let rec = self.host.encode_text_hook(prompt)?;
        Ok(self.wrap_tensor(rec))
    }

    pub async fn encode_image(&mut self, image: &Image) -> AuthorResult<Tensor<'r>> {
        self.check_cancelled()?;
        self.host.reclaim_dropped_handles();
        let rec = self.host.encode_image_hook(image)?;
        Ok(self.wrap_tensor(rec))
    }

    pub async fn decode_image(&mut self, x: &Tensor<'r>) -> AuthorResult<Image> {
        self.check_cancelled()?;
        self.host.reclaim_dropped_handles();
        self.check_tensor("Request::decode_image", x)?;
        self.host.decode_image_hook(x.handle_id)
    }

    /// Record synchronously and submit a single-output stage, returning an eager [`Pending`]
    /// handle borrowing no `&mut Request` (`API-REVISION` A7).
    pub fn compute<I, F>(&mut self, inputs: &I, f: F) -> Pending<'r, Tensor<'r>>
    where
        I: Bindings<'r>,
        F: for<'g> FnOnce(&Ops<'g>, I::Values<'g>) -> AuthorResult<Value<'g>>,
    {
        let res = (|| {
            self.check_cancelled()?;
            self.host.reclaim_dropped_handles();
            let bound = self.collect_bound_inputs("Request::compute", inputs)?;
            let names: Vec<String> = (0..bound.len()).map(|i| format!("in_{i}")).collect();
            let descs: Vec<(&str, TensorDesc)> = names
                .iter()
                .zip(&bound)
                .map(|(n, b)| (n.as_str(), Self::bound_input_desc(b)))
                .collect();
            let graph = Ops::record_with_slot(
                self.host.default_weight_slot(),
                &descs,
                self.host.weight_resolver(),
                |ops, vals| {
                    let mut ctx = BindContext::new(vals, Some(ops.input_recorder()));
                    let bound_vals = inputs.bind_values(&mut ctx);
                    f(ops, bound_vals)
                },
            )?;
            let (handles, ephemeral) = self.materialize_bound_handles(&bound)?;
            let run_res = self.host.run_graph_handles(&graph, &handles);
            self.release_ephemeral(&ephemeral);
            let outs = run_res?;
            let first = outs
                .into_iter()
                .next()
                .ok_or_else(|| AuthorError::InvalidOp {
                    op: "Request::compute".into(),
                    detail: "recorded computation produced zero outputs".into(),
                })?;
            Ok(self.wrap_tensor(first))
        })();
        Pending::ready(res)
    }

    /// Record synchronously and submit a multi-output stage, preserving repeated aliases `[y, y]`
    /// (`API-REVISION` A7).
    pub fn compute_many<I, F>(&mut self, inputs: &I, f: F) -> Pending<'r, Vec<Tensor<'r>>>
    where
        I: Bindings<'r>,
        F: for<'g> FnOnce(&Ops<'g>, I::Values<'g>) -> AuthorResult<Vec<Value<'g>>>,
    {
        let res = (|| {
            self.check_cancelled()?;
            self.host.reclaim_dropped_handles();
            let bound = self.collect_bound_inputs("Request::compute_many", inputs)?;
            let names: Vec<String> = (0..bound.len()).map(|i| format!("in_{i}")).collect();
            let descs: Vec<(&str, TensorDesc)> = names
                .iter()
                .zip(&bound)
                .map(|(n, b)| (n.as_str(), Self::bound_input_desc(b)))
                .collect();
            let graph = Ops::record_multi_with_slot(
                self.host.default_weight_slot(),
                &descs,
                self.host.weight_resolver(),
                |ops, vals| {
                    let mut ctx = BindContext::new(vals, Some(ops.input_recorder()));
                    let bound_vals = inputs.bind_values(&mut ctx);
                    f(ops, bound_vals)
                },
            )?;
            let (handles, ephemeral) = self.materialize_bound_handles(&bound)?;
            let run_res = self.host.run_graph_handles(&graph, &handles);
            self.release_ephemeral(&ephemeral);
            let outs = run_res?;
            Ok(outs.into_iter().map(|rec| self.wrap_tensor(rec)).collect())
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
        self.host.reclaim_dropped_handles();
        if !S::is_owned_binding() {
            return Err(AuthorError::InvalidOp {
                op: "State".into(),
                detail: "State requires owned Tensor bindings, not borrowed references".into(),
            });
        }
        let tensors = self.collect_owned_tensors("Request::state", &initial)?;
        let mut slot_ids = Vec::with_capacity(tensors.len());
        for t in &tensors {
            match self.host.create_state(t.handle_id) {
                Ok((slot_id, _version, _desc)) => slot_ids.push(slot_id),
                Err(err) => {
                    for sid in slot_ids {
                        self.host.drop_state(sid);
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
                        if idx_in_pos < state_count {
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

        // Apply every in-place slice write, collecting minimal SliceUndoRegions.
        let mut undos = Vec::with_capacity(plans.len());
        for plan in &plans {
            let sid = state.slot_ids[plan.slot_idx];
            match self.host.in_place_write_slice(
                sid,
                state.version,
                plan.update_handle,
                &plan.axis_starts,
            ) {
                Ok(Some(undo)) => undos.push(undo),
                Ok(None) => {
                    // Host declined in-place (e.g., aliased backing); restore prior undos & COW.
                    for u in undos.into_iter().rev() {
                        let _ = self.host.restore_undo_region(u);
                    }
                    return Ok(None);
                }
                Err(err) => {
                    for u in undos.into_iter().rev() {
                        let _ = self.host.restore_undo_region(u);
                    }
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
        match self.host.commit_state_group(&updates, None) {
            Ok(versions) => {
                if let Some(&v) = versions.first() {
                    state.version = v;
                }
                // Drop `undos` cleanly now that commit succeeded.
                Ok(Some(()))
            }
            Err(err) => {
                // Restore EVERY written slice region from undo backup before returning Err!
                for u in undos.into_iter().rev() {
                    let _ = self.host.restore_undo_region(u);
                }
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
        self.host.reclaim_dropped_handles();
        if !S::is_owned_binding() {
            return Err(AuthorError::InvalidOp {
                op: op_name.into(),
                detail: "State requires owned Tensor bindings, not borrowed references".into(),
            });
        }
        if state.request_id != self.request_id {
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
        for &slot_id in &state.slot_ids {
            old_handles.push(self.host.state_handle(slot_id, state.version)?);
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

        let graph = Ops::record_multi_with_slot(
            self.host.default_weight_slot(),
            &descs,
            self.host.weight_resolver(),
            |ops, vals| {
                let mut ctx = BindContext::new(vals, Some(ops.input_recorder()));
                let state_vals = state.current.bind_values(&mut ctx);
                let input_vals = inputs.bind_values(&mut ctx);
                let (next_state_vals, extra_out) = step(ops, state_vals, input_vals)?;
                let mut out_vals = Vec::with_capacity(state_count + usize::from(has_extra_output));
                S::collect_values(next_state_vals, &mut out_vals);
                if let Some(extra) = extra_out {
                    out_vals.push(extra);
                }
                Ok(out_vals)
            },
        )?;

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

        let (input_handles, ephemeral) = self.materialize_bound_handles(&bound_inputs)?;
        let mut in_handles = Vec::with_capacity(old_handles.len() + input_handles.len());
        in_handles.extend_from_slice(&old_handles);
        in_handles.extend_from_slice(&input_handles);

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
                    self.host.reclaim_dropped_handles();
                    return Ok(None);
                }
                Ok(None) => {}
                Err(err) => {
                    self.release_ephemeral(&ephemeral);
                    self.host.reclaim_dropped_handles();
                    return Err(err);
                }
            }
        }

        let outs = match self.host.run_graph_handles(&graph, &in_handles) {
            Ok(outs) => {
                self.release_ephemeral(&ephemeral);
                outs
            }
            Err(err) => {
                self.release_ephemeral(&ephemeral);
                self.host.abort_state_group(&state.slot_ids, &[]);
                self.host.reclaim_dropped_handles();
                return Err(err);
            }
        };

        let tentative_ids: Vec<u64> = outs.iter().map(|r| r.0).collect();

        // Pre-wrap and pre-rebuild `S` BEFORE publishing ANY slot so a rebuild error can NEVER
        // leave the store mutated while the caller remains at the prior version (`cr-444` Spec #3).
        let next_tensors: Vec<Tensor<'r>> = outs[..state_count]
            .iter()
            .cloned()
            .map(|rec| self.wrap_tensor(rec))
            .collect();
        let mut cursor = 0;
        let rebuilt = match state
            .current
            .rebuild_from_tensors(&next_tensors, &mut cursor)
        {
            Ok(r) => r,
            Err(err) => {
                self.host.abort_state_group(&state.slot_ids, &tentative_ids);
                drop(next_tensors);
                self.host.reclaim_dropped_handles();
                return Err(err);
            }
        };
        let extra = if has_extra_output {
            Some(self.wrap_tensor(outs[state_count].clone()))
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
        let new_versions = match self.host.commit_state_group(&updates, opt_extra_hid) {
            Ok(vs) => vs,
            Err(err) => {
                self.host.abort_state_group(&state.slot_ids, &tentative_ids);
                drop(rebuilt);
                drop(next_tensors);
                drop(extra);
                self.host.reclaim_dropped_handles();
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
        self.host.reclaim_dropped_handles();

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
        let res = self.sample_inner(x, sampler, cond, predict);
        Pending::ready(res)
    }

    fn sample_inner<C, F>(
        &mut self,
        initial: Tensor<'r>,
        sampler: &Sampler,
        cond: &C,
        predict: F,
    ) -> AuthorResult<Tensor<'r>>
    where
        C: Conditioning<'r>,
        F: for<'g> Fn(&Ops<'g>, Value<'g>, &Step<'g>, C::Values<'g>) -> AuthorResult<C::Pred<'g>>,
    {
        self.check_cancelled()?;
        self.host.reclaim_dropped_handles();
        self.check_tensor("Request::sample", &initial)?;
        let total = sampler.num_steps();
        if total == 0 {
            return Err(AuthorError::InvalidOp {
                op: "Request::sample".into(),
                detail: "sampler has 0 steps".into(),
            });
        }

        let guidance_spec = cond.__guidance_spec();
        if let Some((ref g, ref interval)) = guidance_spec {
            g.validate()?;
            interval.validate()?;
        }

        let latent_desc = initial.desc.clone();
        let f32_desc = TensorDesc::new(latent_desc.shape.clone(), DType::F32, latent_desc.layout);
        let scalar_f32_desc = TensorDesc::contiguous(Vec::new(), DType::F32);

        let cond_bound = self.collect_bound_inputs("Request::sample", cond)?;
        let cond_descs: Vec<TensorDesc> = cond_bound.iter().map(Self::bound_input_desc).collect();
        let (cond_handles, cond_ephemeral) = self.materialize_bound_handles(&cond_bound)?;

        let hist_len = sampler.history_len();
        let has_apg_mom = matches!(
            guidance_spec,
            Some((Guidance::Apg { momentum, .. }, _)) if momentum != 0.0
        );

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
        let state_count = init_state_tensors.len();
        let mut state_slot_ids = Vec::with_capacity(state_count);
        for t in &init_state_tensors {
            match self.host.create_state(t.handle_id) {
                Ok((sid, _, _)) => state_slot_ids.push(sid),
                Err(e) => {
                    for sid in state_slot_ids {
                        self.host.drop_state(sid);
                    }
                    self.release_ephemeral(&cond_ephemeral);
                    return Err(e);
                }
            }
        }
        let mut cur_state_tensors = init_state_tensors;
        let mut state_version: u64 = 0;

        // Cache scalar F32 device handles by IEEE bit pattern across the sampling loop so every
        // distinct scalar uploads at most ONCE and all are freed cleanly on loop exit.
        let mut scalar_cache: HashMap<u32, u64> = HashMap::new();

        let steps: Vec<StepInfo> = sampler.steps().collect();
        // Pre-upload all step scalars ONCE before step 0 so resident steps perform 0 B H2D.
        let mut pre_sigma_h = Vec::with_capacity(steps.len());
        let mut pre_sigma_next_h = Vec::with_capacity(steps.len());
        let mut pre_dt_h = Vec::with_capacity(steps.len());
        let mut pre_ts_h = Vec::with_capacity(steps.len());
        let pre_res: AuthorResult<()> = (|| {
            for s in &steps {
                pre_sigma_h.push(cached_scalar_f32(self.host, &mut scalar_cache, s.sigma)?);
                pre_sigma_next_h.push(cached_scalar_f32(
                    self.host,
                    &mut scalar_cache,
                    s.sigma_next,
                )?);
                pre_dt_h.push(cached_scalar_f32(self.host, &mut scalar_cache, s.dt())?);
                pre_ts_h.push(cached_scalar_f32(
                    self.host,
                    &mut scalar_cache,
                    sampler.model_timestep_at(s.index),
                )?);
            }
            Ok(())
        })();

        let default_noise_stream = NoiseStream::new(Rng::TorchCpu, 0, 0);
        let noise_stream = sampler.noise_stream().unwrap_or(&default_noise_stream);

        let mut recorded_cases: Vec<SampleRecordedCase> = Vec::new();
        let mut apg_seen_guided = false;

        let mut loop_res: AuthorResult<()> = pre_res;
        if loop_res.is_ok() {
            loop_res = (|| -> AuthorResult<()> {
                for (step_pos, &step_info) in steps.iter().enumerate() {
                    self.check_cancelled()?;
                    self.host
                        .on_progress(step_info.index, step_info.total, "sampling");

                    let is_guided = guidance_spec
                        .as_ref()
                        .is_some_and(|(_, interval)| interval.contains(&step_info));
                    let is_terminal = sampler.is_step_terminal(&step_info);
                    let apg_first = has_apg_mom && is_guided && !apg_seen_guided;

                    // Reuse cached recorded graph if a previous case matches every read host fact!
                    let case_idx = if let Some(idx) = recorded_cases
                        .iter()
                        .position(|c| c.matches(&step_info, is_guided, is_terminal, apg_first))
                    {
                        idx
                    } else {
                        // Build fixed input descriptors:
                        // [x, hist_0..hist_k, apg_mom?, sigma, sigma_next, dt, timestep, cond...]
                        let mut names = Vec::with_capacity(state_count + 4 + cond_descs.len());
                        let mut descs = Vec::with_capacity(state_count + 4 + cond_descs.len());
                        names.push("x".to_owned());
                        for hi in 0..hist_len {
                            names.push(format!("hist_{hi}"));
                        }
                        if has_apg_mom {
                            names.push("apg_mom".to_owned());
                        }
                        names.push("sigma".to_owned());
                        names.push("sigma_next".to_owned());
                        names.push("dt".to_owned());
                        names.push("timestep".to_owned());
                        for ci in 0..cond_descs.len() {
                            names.push(format!("cond_{ci}"));
                        }

                        descs.push((names[0].as_str(), latent_desc.clone()));
                        for hi in 0..hist_len {
                            descs.push((names[1 + hi].as_str(), f32_desc.clone()));
                        }
                        if has_apg_mom {
                            descs.push((names[1 + hist_len].as_str(), f32_desc.clone()));
                        }
                        let base_step = state_count;
                        for k in 0..4 {
                            descs.push((names[base_step + k].as_str(), scalar_f32_desc.clone()));
                        }
                        let base_cond = base_step + 4;
                        for (ci, cd) in cond_descs.iter().enumerate() {
                            descs.push((names[base_cond + ci].as_str(), cd.clone()));
                        }

                        let mut captured_facts = StepFactReads::default();
                        let guidance_for_rec = guidance_spec.as_ref().map(|(g, _)| *g);
                        let graph = Ops::record_multi_with_slot(
                            self.host.default_weight_slot(),
                            &descs,
                            self.host.weight_resolver(),
                            |ops, vals| {
                                let x_val = vals[0];
                                let hist_vals = &vals[1..1 + hist_len];
                                let apg_in_val = has_apg_mom.then(|| vals[1 + hist_len]);
                                let st = Step::for_sample_recording(
                                    step_info,
                                    vals[base_step],
                                    vals[base_step + 1],
                                    vals[base_step + 2],
                                    vals[base_step + 3],
                                    is_guided,
                                    is_terminal,
                                    ops.input_recorder(),
                                );

                                // APG momentum chains across multi-stage evaluations (e.g. Heun).
                                let apg_cell =
                                    RefCell::new(if apg_first { None } else { apg_in_val });
                                let (next_x, next_hist) = sampler.integrate_op(
                                    ops,
                                    &st,
                                    x_val,
                                    hist_vals,
                                    |stage_st, cur_x| {
                                        let mut stage_ctx = BindContext::new(
                                            &vals[base_cond..],
                                            Some(ops.input_recorder()),
                                        );
                                        let stage_cond = cond.bind_values(&mut stage_ctx);
                                        let raw_pred = predict(ops, cur_x, stage_st, stage_cond)?;
                                        let preds = C::into_preds(raw_pred);
                                        let pred_val = match guidance_for_rec {
                                            Some(g) => {
                                                let prev_m = *apg_cell.borrow();
                                                let (guided_v, next_m) =
                                                    g.apply_op(ops, stage_st, preds, prev_m)?;
                                                *apg_cell.borrow_mut() = next_m;
                                                guided_v
                                            }
                                            None => {
                                                if preds.uncond.is_some() {
                                                    return Err(AuthorError::InvalidOp {
                                                        op: "Request::sample".into(),
                                                        detail: "unguided conditioning returned an uncond prediction".into(),
                                                    });
                                                }
                                                preds.cond
                                            }
                                        };
                                        Ok(Prediction::Velocity(pred_val))
                                    },
                                )?;

                                if next_hist.len() != hist_len {
                                    return Err(AuthorError::InvalidOp {
                                        op: "Request::sample".into(),
                                        detail: format!(
                                            "sampler returned {} history tensors, expected {hist_len}",
                                            next_hist.len()
                                        ),
                                    });
                                }

                                captured_facts = st.facts_snapshot();
                                let mut outs = Vec::with_capacity(state_count);
                                outs.push(next_x);
                                outs.extend(next_hist);
                                if let Some(fallback_m) = apg_in_val {
                                    let final_m = apg_cell.into_inner().unwrap_or(fallback_m);
                                    outs.push(final_m);
                                }
                                Ok(outs)
                            },
                        )?;

                        // Validate output descriptors match state slots.
                        if graph.outputs.len() != state_count {
                            return Err(AuthorError::InvalidOp {
                                op: "Request::sample".into(),
                                detail: format!(
                                    "sample graph produced {} outputs, expected {state_count}",
                                    graph.outputs.len()
                                ),
                            });
                        }
                        let out0_desc = graph.value_desc(graph.outputs[0]).ok_or_else(|| {
                            AuthorError::InvalidOp {
                                op: "Request::sample".into(),
                                detail: "missing next latent descriptor".into(),
                            }
                        })?;
                        if *out0_desc != latent_desc {
                            return Err(AuthorError::InvalidShape {
                                op: "Request::sample".into(),
                                detail: format!(
                                    "sample output {out0_desc:?} != latent {latent_desc:?}"
                                ),
                            });
                        }

                        // Pre-upload any newly discovered dynamic table scalars for remaining
                        // steps so subsequent steps remain 0 B H2D.
                        for dyn_in in &captured_facts.dynamic_inputs {
                            if let DynamicStepInput::Table { name } = dyn_in {
                                for s in &steps[step_pos..] {
                                    let val = resolve_sample_table(
                                        sampler,
                                        guidance_spec.as_ref().map(|(g, _)| *g),
                                        name,
                                        s.index,
                                    )?;
                                    let _ = cached_scalar_f32(self.host, &mut scalar_cache, val)?;
                                }
                            }
                        }

                        let matched_index = captured_facts.read_index.then_some(step_info.index);
                        let matched_guided = captured_facts.read_guided.then_some(is_guided);
                        let matched_terminal = captured_facts.read_terminal.then_some(is_terminal);
                        let matched_zero_init = captured_facts
                            .read_zero_init
                            .map(|zi| step_info.index < (zi as usize));
                        let matched_apg_first = has_apg_mom.then_some(apg_first);

                        recorded_cases.push(SampleRecordedCase {
                            graph,
                            facts: captured_facts,
                            matched_index,
                            matched_guided,
                            matched_terminal,
                            matched_zero_init,
                            matched_apg_first,
                        });
                        recorded_cases.len() - 1
                    };

                    let case = &recorded_cases[case_idx];
                    let mut in_handles = Vec::with_capacity(case.graph.inputs.len());
                    for &sid in &state_slot_ids {
                        in_handles.push(self.host.state_handle(sid, state_version)?);
                    }
                    in_handles.push(pre_sigma_h[step_pos]);
                    in_handles.push(pre_sigma_next_h[step_pos]);
                    in_handles.push(pre_dt_h[step_pos]);
                    in_handles.push(pre_ts_h[step_pos]);
                    in_handles.extend_from_slice(&cond_handles);

                    let mut step_noise_handles = Vec::new();
                    for dyn_in in &case.facts.dynamic_inputs {
                        match dyn_in {
                            DynamicStepInput::Table { name } => {
                                let val = resolve_sample_table(
                                    sampler,
                                    guidance_spec.as_ref().map(|(g, _)| *g),
                                    name,
                                    step_info.index,
                                )?;
                                in_handles.push(cached_scalar_f32(
                                    self.host,
                                    &mut scalar_cache,
                                    val,
                                )?);
                            }
                            DynamicStepInput::Noise(req) => {
                                let spec = noise_stream.step_spec(
                                    req.slot,
                                    step_info.schedule_index,
                                    req.stage,
                                    &req.shape,
                                    req.dtype,
                                );
                                match self.host.create_noise_spec(&spec) {
                                    Ok((nhid, _, _)) => {
                                        step_noise_handles.push(nhid);
                                        in_handles.push(nhid);
                                    }
                                    Err(e) => {
                                        for nh in step_noise_handles {
                                            self.host.release_handle(nh);
                                        }
                                        return Err(e);
                                    }
                                }
                            }
                        }
                    }

                    let outs = match self.host.run_graph_handles(&case.graph, &in_handles) {
                        Ok(outs) => {
                            for nh in step_noise_handles {
                                self.host.release_handle(nh);
                            }
                            outs
                        }
                        Err(err) => {
                            for nh in step_noise_handles {
                                self.host.release_handle(nh);
                            }
                            self.host.abort_state_group(&state_slot_ids, &[]);
                            return Err(err);
                        }
                    };

                    let tentative_ids: Vec<u64> = outs.iter().map(|r| r.0).collect();
                    let updates: Vec<(u64, u64, u64)> = state_slot_ids
                        .iter()
                        .enumerate()
                        .map(|(i, &sid)| (sid, state_version, outs[i].0))
                        .collect();
                    let new_versions = match self.host.commit_state_group(&updates, None) {
                        Ok(vs) => vs,
                        Err(err) => {
                            self.host.abort_state_group(&state_slot_ids, &tentative_ids);
                            return Err(err);
                        }
                    };

                    // Replace current handles and immediately reclaim superseded step tensors!
                    let next_state_tensors: Vec<Tensor<'r>> =
                        outs.into_iter().map(|rec| self.wrap_tensor(rec)).collect();
                    cur_state_tensors = next_state_tensors;
                    state_version = new_versions[0];
                    if has_apg_mom && is_guided {
                        apg_seen_guided = true;
                    }
                    self.host.reclaim_dropped_handles();
                }
                Ok(())
            })();
        }

        // Retire temporary writer slots, cached scalars, conditioning ephemerals, and history/APG
        // tensors while keeping the final committed latent alive!
        for sid in state_slot_ids {
            self.host.drop_state(sid);
        }
        for (_, hid) in scalar_cache {
            self.host.release_handle(hid);
        }
        self.release_ephemeral(&cond_ephemeral);

        let final_latent = cur_state_tensors.into_iter().next();
        self.host.reclaim_dropped_handles();

        loop_res?;
        final_latent.ok_or_else(|| AuthorError::InvalidOp {
            op: "Request::sample".into(),
            detail: "missing final denoised latent".into(),
        })
    }

    /// Eagerly submit a typed child operation onto the host [`ChildDispatcher`] (`cr-434` §8).
    /// Never accepts closures or request-scoped `Tensor<'r>`.
    pub fn spawn<I, O>(&mut self, op: Operation<I, O>, args: I) -> Child<'r, O>
    where
        I: Serialize,
        O: DeserializeOwned + 'r,
    {
        let call_index = self.host.next_child_id();
        let cancel_token = self.host.cancel_token();
        let wait_permit = self.host.child_wait_permit();
        let dispatcher = self.host.child_dispatcher();
        spawn_via_dispatcher(call_index, op, args, &cancel_token, dispatcher, wait_permit)
    }
}

fn cached_scalar_f32(
    host: &mut (dyn RequestHost + '_),
    cache: &mut HashMap<u32, u64>,
    value: f32,
) -> AuthorResult<u64> {
    let bits = value.to_bits();
    if let Some(&hid) = cache.get(&bits) {
        return Ok(hid);
    }
    let (hid, _, _) = host.create_scalar_f32(value)?;
    cache.insert(bits, hid);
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

type TextEncoderFn<'a> = Box<dyn FnMut(&Prompt) -> AuthorResult<HostTensor> + 'a>;
type ImageEncoderFn<'a> = Box<dyn FnMut(&Image) -> AuthorResult<HostTensor> + 'a>;
type ImageDecoderFn<'a> = Box<dyn FnMut(&HostTensor) -> AuthorResult<Image> + 'a>;
type ProgressFn<'a> = Box<dyn FnMut(usize, usize, &str) + 'a>;

struct StateBinding {
    slot_id: StateSlotId,
    handle_id: u64,
    desc: TensorDesc,
}

/// Host-side [`RequestHost`] backed directly by one worker-owned [`AuthorSession`],
/// [`crate::exec::DeviceTensorStore`] (`#5389`), and [`ChildDispatcher`] (`#5390`).
pub struct SessionRequestHost<'a> {
    session: &'a mut AuthorSession,
    resolver: Option<&'a dyn WeightResolver>,
    empty_resolver: MemoryWeightResolver,
    default_slot: String,
    cancel_token: CancelToken,
    child_dispatcher: Option<Arc<dyn ChildDispatcher>>,
    wait_permit: Option<Arc<dyn ChildWaitPermit>>,
    next_id: u64,
    handles: HashMap<u64, DeviceTensorId>,
    states: HashMap<u64, StateBinding>,
    drop_queue: Arc<Mutex<Vec<u64>>>,
    state_drop_queue: Arc<Mutex<Vec<u64>>>,
    run_io_history: Vec<(u64, u64)>,
    transfer_totals: RequestTransferTotals,
    fail_commit_slot: Arc<Mutex<Option<usize>>>,
    text_encoder: Option<TextEncoderFn<'a>>,
    image_encoder: Option<ImageEncoderFn<'a>>,
    image_decoder: Option<ImageDecoderFn<'a>>,
    progress_cb: Option<ProgressFn<'a>>,
    encode_prefetch: Option<(StagePrefetchQueue, StagePrefetchPolicy)>,
}

impl<'a> SessionRequestHost<'a> {
    pub fn new(session: &'a mut AuthorSession) -> Self {
        let cancel_token = CancelToken::from_flag(Arc::clone(&session.request_spec().cancel));
        Self {
            session,
            resolver: None,
            empty_resolver: MemoryWeightResolver::new(),
            default_slot: WeightSlot::DEFAULT.to_owned(),
            cancel_token,
            child_dispatcher: None,
            wait_permit: None,
            next_id: 1,
            handles: HashMap::new(),
            states: HashMap::new(),
            drop_queue: Arc::new(Mutex::new(Vec::new())),
            state_drop_queue: Arc::new(Mutex::new(Vec::new())),
            run_io_history: Vec::new(),
            transfer_totals: RequestTransferTotals::default(),
            fail_commit_slot: Arc::new(Mutex::new(None)),
            text_encoder: None,
            image_encoder: None,
            image_decoder: None,
            progress_cb: None,
            encode_prefetch: None,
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

    pub fn with_text_encoder<F>(mut self, f: F) -> Self
    where
        F: FnMut(&Prompt) -> AuthorResult<HostTensor> + 'a,
    {
        self.text_encoder = Some(Box::new(f));
        self
    }

    pub fn with_image_encoder<F>(mut self, f: F) -> Self
    where
        F: FnMut(&Image) -> AuthorResult<HostTensor> + 'a,
    {
        self.image_encoder = Some(Box::new(f));
        self
    }

    pub fn with_image_decoder<F>(mut self, f: F) -> Self
    where
        F: FnMut(&HostTensor) -> AuthorResult<Image> + 'a,
    {
        self.image_decoder = Some(Box::new(f));
        self
    }

    pub fn with_child_dispatcher(mut self, dispatcher: Arc<dyn ChildDispatcher>) -> Self {
        self.child_dispatcher = Some(dispatcher);
        self
    }

    pub fn with_wait_permit(mut self, permit: Arc<dyn ChildWaitPermit>) -> Self {
        self.wait_permit = Some(permit);
        self
    }

    pub fn with_progress_cb<F>(mut self, f: F) -> Self
    where
        F: FnMut(usize, usize, &str) + 'a,
    {
        self.progress_cb = Some(Box::new(f));
        self
    }

    /// Attach a [`StagePrefetchQueue`] drained onto `copy_stream` via `PinnedDmaRing` when
    /// `Request::encode_text` runs so upcoming DiT prefix weights overlap prompt encoding.
    pub fn with_prefetch_on_encode(
        mut self,
        queue: StagePrefetchQueue,
        policy: StagePrefetchPolicy,
    ) -> Self {
        self.encode_prefetch = Some((queue, policy));
        self
    }

    /// Inject a one-shot commit failure on member `slot_index` of the next coupled
    /// `commit_state_group` call to prove atomic rollback of earlier slots (`cr-444` Spec #3).
    #[doc(hidden)]
    pub fn fail_next_commit_on_slot(&mut self, slot_index: usize) {
        if let Ok(mut slot) = self.fail_commit_slot.lock() {
            *slot = Some(slot_index);
        }
    }

    /// Return a shared handle that arms a one-shot commit failure on member `slot_index` even
    /// while a branded `Request<'r>` borrows this host (for rollback & undo-region tests).
    #[doc(hidden)]
    pub fn fail_commit_injector(&self) -> Arc<Mutex<Option<usize>>> {
        Arc::clone(&self.fail_commit_slot)
    }

    /// Inspect the backing [`DeviceTensorId`] for a request handle (host/conformance use only).
    pub fn device_tensor_id(&self, handle_id: u64) -> Option<&DeviceTensorId> {
        self.handles.get(&handle_id)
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

    /// Explicitly drain queued dropped [`Tensor<'r>`] and [`State<'r, S>`] handles right now.
    pub fn reclaim_dropped(&mut self) {
        <Self as RequestHost>::reclaim_dropped_handles(self);
    }

    fn alloc_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        id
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
        <Self as RequestHost>::reclaim_dropped_handles(self);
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
        self.session.request_spec().request_id
    }

    fn is_cancelled(&self) -> bool {
        self.cancel_token.is_cancelled()
    }

    fn cancel_token(&self) -> CancelToken {
        self.cancel_token.clone()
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

    fn default_weight_slot(&self) -> &str {
        &self.default_slot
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

    fn drop_queue(&self) -> Arc<Mutex<Vec<u64>>> {
        Arc::clone(&self.drop_queue)
    }

    fn state_drop_queue(&self) -> Arc<Mutex<Vec<u64>>> {
        Arc::clone(&self.state_drop_queue)
    }

    fn reclaim_dropped_handles(&mut self) {
        // Retire finished/dropped state writer slots first so their backing refcounts drop before
        // handle reclamation checks final release.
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

    fn run_graph_handles(
        &mut self,
        graph: &OpGraph,
        input_handles: &[u64],
    ) -> AuthorResult<Vec<HandleRecord>> {
        self.reclaim_dropped_handles();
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
            input_map.insert(val_id, ExecInput::Device(dev_id));
        }
        let mut output_bindings = BTreeMap::new();
        for out_val in graph.unique_outputs() {
            output_bindings.insert(out_val, ExecOutputBinding::Device);
        }

        let (bound_out, _) =
            self.session
                .execute_graph_with_bindings(graph, &input_map, &output_bindings)?;
        let st = self.session.stats();
        let h2d = st.host_to_device_input_bytes_last_run;
        let d2h = st.device_to_host_output_bytes_last_run;
        self.run_io_history.push((h2d, d2h));
        self.transfer_totals.graph_h2d_bytes =
            self.transfer_totals.graph_h2d_bytes.saturating_add(h2d);
        self.transfer_totals.graph_d2h_bytes =
            self.transfer_totals.graph_d2h_bytes.saturating_add(d2h);

        let mut results = Vec::with_capacity(bound_out.ordered_outputs.len());
        for item in bound_out.ordered_outputs {
            match item {
                BoundOutputValue::Device(dev_id) => {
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

    fn import_host_tensor(&mut self, tensor: HostTensor) -> AuthorResult<HandleRecord> {
        self.reclaim_dropped_handles();
        let byte_len = tensor.bytes().len() as u64;
        let desc = tensor.desc().clone();
        let dev_id = self.session.import_tensor(desc, tensor.bytes())?;
        self.transfer_totals.import_bytes =
            self.transfer_totals.import_bytes.saturating_add(byte_len);
        Ok(self.register_device_handle(dev_id))
    }

    fn readback_handle(&mut self, handle_id: u64) -> AuthorResult<HostTensor> {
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

    fn create_noise(&mut self, seed: u64, desc: TensorDesc) -> AuthorResult<HandleRecord> {
        self.reclaim_dropped_handles();
        let numel = desc.numel()?;
        let vals = TorchCpuRng::manual_seed(seed).randn_f32(numel);
        let bytes = encode_f32_slice(&vals, desc.dtype)?;
        let dev_id = self.session.import_tensor(desc, &bytes)?;
        self.transfer_totals.noise_upload_bytes = self
            .transfer_totals
            .noise_upload_bytes
            .saturating_add(bytes.len() as u64);
        Ok(self.register_device_handle(dev_id))
    }

    fn create_noise_spec(&mut self, spec: &NoiseSpec) -> AuthorResult<HandleRecord> {
        self.reclaim_dropped_handles();
        let vals = fill_noise_f32(spec)?;
        let bytes = encode_f32_slice(&vals, spec.dtype)?;
        let desc = TensorDesc::contiguous(spec.shape.clone(), spec.dtype);
        let dev_id = self.session.import_tensor(desc, &bytes)?;
        self.transfer_totals.noise_upload_bytes = self
            .transfer_totals
            .noise_upload_bytes
            .saturating_add(bytes.len() as u64);
        Ok(self.register_device_handle(dev_id))
    }

    fn create_zeros(&mut self, desc: TensorDesc) -> AuthorResult<HandleRecord> {
        self.reclaim_dropped_handles();
        let byte_len =
            usize::try_from(desc.byte_len()?).map_err(|_| AuthorError::InvalidShape {
                op: "create_zeros".into(),
                detail: "byte length overflows usize".into(),
            })?;
        let zeros = vec![0u8; byte_len];
        let dev_id = self.session.import_tensor(desc, &zeros)?;
        self.transfer_totals.import_bytes = self
            .transfer_totals
            .import_bytes
            .saturating_add(byte_len as u64);
        Ok(self.register_device_handle(dev_id))
    }

    fn create_scalar_f32(&mut self, value: f32) -> AuthorResult<HandleRecord> {
        self.reclaim_dropped_handles();
        let desc = TensorDesc::contiguous(Vec::new(), DType::F32);
        let dev_id = self.session.import_tensor(desc, &value.to_le_bytes())?;
        self.transfer_totals.scalar_upload_bytes =
            self.transfer_totals.scalar_upload_bytes.saturating_add(4);
        Ok(self.register_device_handle(dev_id))
    }

    fn create_scalar_i64(&mut self, value: i64) -> AuthorResult<HandleRecord> {
        self.reclaim_dropped_handles();
        let desc = TensorDesc::contiguous(Vec::new(), DType::I64);
        let dev_id = self.session.import_tensor(desc, &value.to_le_bytes())?;
        self.transfer_totals.scalar_upload_bytes =
            self.transfer_totals.scalar_upload_bytes.saturating_add(8);
        Ok(self.register_device_handle(dev_id))
    }

    fn create_state(&mut self, initial_handle: u64) -> AuthorResult<(u64, u64, TensorDesc)> {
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
            Ok(slots) => slots,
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
        // Max unaliased refs in DeviceTensorStore = 2 (1 for `self.handles`, 1 for `StateSlot`).
        self.session
            .in_place_write_slice(slot_id, expected_version, &update_dev, axis_starts, 2)
    }

    fn restore_undo_region(&mut self, undo: SliceUndoRegion) -> AuthorResult<()> {
        self.session.restore_undo_region(undo)
    }

    fn encode_text_hook(&mut self, prompt: &Prompt) -> AuthorResult<HandleRecord> {
        self.reclaim_dropped_handles();
        if self.text_encoder.is_none() {
            return Err(AuthorError::InvalidOp {
                op: "Request::encode_text".into(),
                detail: "no text encoder slot bound on SessionRequestHost".into(),
            });
        }
        if let Some((ref mut queue, policy)) = self.encode_prefetch
            && !queue.is_empty()
        {
            let cancel = Arc::clone(&self.session.request_spec().cancel);
            let _ = self.session.backend_mut().prefetch_pinned_weights(
                queue,
                policy,
                Some(cancel.as_ref()),
            );
        }
        let f = self.text_encoder.as_mut().expect("checked above");
        let tensor = f(prompt)?;
        self.import_host_tensor(tensor)
    }

    fn encode_image_hook(&mut self, image: &Image) -> AuthorResult<HandleRecord> {
        self.reclaim_dropped_handles();
        let f = self
            .image_encoder
            .as_mut()
            .ok_or_else(|| AuthorError::InvalidOp {
                op: "Request::encode_image".into(),
                detail: "no image encoder slot bound on SessionRequestHost".into(),
            })?;
        let tensor = f(image)?;
        self.import_host_tensor(tensor)
    }

    fn decode_image_hook(&mut self, handle_id: u64) -> AuthorResult<Image> {
        let tensor = self.readback_handle(handle_id)?;
        let f = self
            .image_decoder
            .as_mut()
            .ok_or_else(|| AuthorError::InvalidOp {
                op: "Request::decode_image".into(),
                detail: "no image decoder slot bound on SessionRequestHost".into(),
            })?;
        f(&tensor)
    }

    fn on_progress(&mut self, step: usize, total: usize, message: &str) {
        if let Some(cb) = self.progress_cb.as_mut() {
            cb(step, total, message);
        }
    }
}
