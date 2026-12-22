//! Narrow `cr-434` lifetime-branded author facade (`Request<'r>`, `Tensor<'r>`, `State<'r, S>`,
//! sealed `Bindings<'r>`, `Canvas`, `Image`, `EntrypointDescriptor`) backed directly by
//! host-owned [`AuthorSession`], [`crate::exec::DeviceTensorStore`] (`#5389`), canonical
//! [`crate::author::child`] (`#5390`), and canonical [`crate::author::sampler`] (`#5392`).
//!
//! Strictly `#![forbid(unsafe_code)]`. Exposes ZERO backend, `Engine`, `CudaExecBackend`, or
//! `HardwareBudget` controls to model authors.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, HashMap};
use std::marker::PhantomData;
use std::sync::Arc;

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::author::child::{
    CancelToken, Child, ChildDispatcher, ChildWaitPermit, Operation, spawn_via_dispatcher,
};
use crate::author::host_tensor::HostTensor;
use crate::author::net::{
    AuthorError, AuthorResult, MemoryWeightResolver, Ops, Value, WeightResolver, WeightSlot,
};
use crate::author::pipeline::{ComputeHost, encode_f32_slice};
use crate::author::sampler::{
    ApgState, Guidance, Sampler, SamplerKind, StepBranch, StepInfo, UniPcDeviceState,
    apply_guidance_f32,
};
use crate::author::session::AuthorSession;
use crate::exec::dma_stage::{StagePrefetchPolicy, StagePrefetchQueue};
use crate::exec::graph::{DType, Layout, OpGraph, TensorDesc, ValId};
use crate::exec::tensor_store::{
    BoundOutputValue, DeviceTensorId, ExecInput, ExecOutputBinding, StateSlotId,
};
use crate::toolkit::noise::TorchCpuRng;
use crate::StepYieldGate;

type Brand<'a> = PhantomData<fn(&'a ()) -> &'a ()>;

/// Resolved handle triple `(handle_id, backing_id, desc)` issued by a [`RequestHost`].
pub type HandleRecord = (u64, u64, TensorDesc);

/// Canonical prompt value in `strassen::prelude` (`cr-434` §1).
pub type Prompt = cozy_plugin_spec::PromptInput;
/// Canonical deterministic seed type (`cr-434` §1).
pub type Seed = u64;
/// Canonical denoising step count (`cr-434` §1).
pub type Steps = u32;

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

/// Immutable, request-branded logical tensor handle surviving across forwards (`cr-434` §6).
///
/// Cheap `Clone`, invariant in `'r`, exposes NO device pointers, raw bytes, or serialization.
#[derive(Debug, Clone)]
pub struct Tensor<'r> {
    request_id: u64,
    handle_id: u64,
    backing_id: u64,
    desc: TensorDesc,
    _brand: Brand<'r>,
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
}

/// Exclusive mutable versioned state handle owned by one writer (`&mut State<'r, S>`) (`cr-434` §6).
///
/// Defaults to a single [`Tensor<'r>`] and supports tuples/collections of handles for atomic
/// coupled transitions (e.g. `(video, audio)`). Intentionally NOT `Clone` and NOT `Copy`.
#[derive(Debug)]
pub struct State<'r, S = Tensor<'r>> {
    request_id: u64,
    slot_ids: Vec<u64>,
    version: u64,
    current: S,
    _brand: Brand<'r>,
}

impl<'r, S> State<'r, S> {
    #[inline]
    pub fn version(&self) -> u64 {
        self.version
    }

    /// Borrow the latest committed handle(s) for read-only inspection or [`Request::compute`] inputs.
    #[inline]
    pub fn current(&self) -> &S {
        &self.current
    }

    /// Relinquish exclusive writer access and return the latest committed handles with zero copy.
    #[inline]
    pub fn finish(self) -> S {
        self.current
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

#[allow(unreachable_pub)]
mod sealed {
    pub trait Sealed {}
}

/// Sealed mapping from request-scoped [`Tensor<'r>`] containers to recording-local [`Value<'g>`]s.
pub trait Bindings<'r>: sealed::Sealed {
    type Values<'g>;
    #[doc(hidden)]
    fn collect_tensors(&self, out: &mut Vec<Tensor<'r>>);
    #[doc(hidden)]
    fn bind_values<'g>(&self, values: &[Value<'g>], cursor: &mut usize) -> Self::Values<'g>;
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

impl sealed::Sealed for () {}
impl<'r> Bindings<'r> for () {
    type Values<'g> = ();
    fn collect_tensors(&self, _out: &mut Vec<Tensor<'r>>) {}
    fn bind_values<'g>(&self, _values: &[Value<'g>], _cursor: &mut usize) {}
    fn collect_values<'g>(_values: (), _out: &mut Vec<Value<'g>>) {}
    fn rebuild_from_tensors(
        &self,
        _tensors: &[Tensor<'r>],
        _cursor: &mut usize,
    ) -> AuthorResult<Self> {
        Ok(())
    }
}

impl<'r> sealed::Sealed for Tensor<'r> {}
impl<'r> Bindings<'r> for Tensor<'r> {
    type Values<'g> = Value<'g>;
    fn collect_tensors(&self, out: &mut Vec<Tensor<'r>>) {
        out.push(self.clone());
    }
    fn bind_values<'g>(&self, values: &[Value<'g>], cursor: &mut usize) -> Value<'g> {
        let v = values[*cursor];
        *cursor += 1;
        v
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

impl<'r, T: Bindings<'r> + ?Sized> sealed::Sealed for &T {}
impl<'r, T: Bindings<'r> + ?Sized> Bindings<'r> for &T {
    type Values<'g> = T::Values<'g>;
    fn collect_tensors(&self, out: &mut Vec<Tensor<'r>>) {
        (**self).collect_tensors(out);
    }
    fn bind_values<'g>(&self, values: &[Value<'g>], cursor: &mut usize) -> Self::Values<'g> {
        (**self).bind_values(values, cursor)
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

impl<'r, T: Bindings<'r>> sealed::Sealed for Option<T> {}
impl<'r, T: Bindings<'r>> Bindings<'r> for Option<T> {
    type Values<'g> = Option<T::Values<'g>>;
    fn collect_tensors(&self, out: &mut Vec<Tensor<'r>>) {
        if let Some(inner) = self {
            inner.collect_tensors(out);
        }
    }
    fn bind_values<'g>(&self, values: &[Value<'g>], cursor: &mut usize) -> Self::Values<'g> {
        self.as_ref().map(|inner| inner.bind_values(values, cursor))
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

impl<'r, T: Bindings<'r>> sealed::Sealed for Vec<T> {}
impl<'r, T: Bindings<'r>> Bindings<'r> for Vec<T> {
    type Values<'g> = Vec<T::Values<'g>>;
    fn collect_tensors(&self, out: &mut Vec<Tensor<'r>>) {
        for item in self {
            item.collect_tensors(out);
        }
    }
    fn bind_values<'g>(&self, values: &[Value<'g>], cursor: &mut usize) -> Self::Values<'g> {
        self.iter()
            .map(|item| item.bind_values(values, cursor))
            .collect()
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

macro_rules! impl_bindings_tuple {
    ($(($idx:tt, $T:ident)),+) => {
        impl<'r, $($T: Bindings<'r>),+> sealed::Sealed for ($($T,)+) {}
        impl<'r, $($T: Bindings<'r>),+> Bindings<'r> for ($($T,)+) {
            type Values<'g> = ($($T::Values<'g>,)+);
            fn collect_tensors(&self, out: &mut Vec<Tensor<'r>>) { $(self.$idx.collect_tensors(out);)+ }
            fn bind_values<'g>(&self, values: &[Value<'g>], cursor: &mut usize) -> Self::Values<'g> {
                ($(self.$idx.bind_values(values, cursor),)+)
            }
            fn collect_values<'g>(values: Self::Values<'g>, out: &mut Vec<Value<'g>>) {
                $($T::collect_values(values.$idx, out);)+
            }
            fn rebuild_from_tensors(&self, tensors: &[Tensor<'r>], cursor: &mut usize) -> AuthorResult<Self> {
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
impl_bindings_tuple!((0, A), (1, B), (2, C), (3, D), (4, E), (5, F), (6, G), (7, H));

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
    fn create_scalar_f32(&mut self, value: f32) -> AuthorResult<HandleRecord>;
    fn create_state(&mut self, initial_handle: u64) -> AuthorResult<(u64, u64, TensorDesc)>;
    fn state_handle(&self, state_id: u64, expected_version: u64) -> AuthorResult<u64>;
    fn commit_state(
        &mut self,
        state_id: u64,
        expected_version: u64,
        next_handle: u64,
    ) -> AuthorResult<u64>;
    fn abort_state(&mut self, state_id: u64, tentative_handles: &[u64]);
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
    fn on_stage(&mut self, _stage: &str) {}
    fn on_progress(&mut self, _step: usize, _total: usize, _message: &str) {}
    fn on_preview(&mut self, _label: &str, _bytes: &[u8]) -> AuthorResult<()> {
        Ok(())
    }
    fn maybe_yield_step(&mut self, _step_idx: usize, _total_steps: usize) -> AuthorResult<bool> {
        Ok(false)
    }
}

/// Host-supplied lifetime-branded request capability (`cr-434` §4).
///
/// Ordinary model code receives `&mut Request<'_>` and NEVER constructs a session or accesses
/// `Engine`, `CudaExecBackend`, or `HardwareBudget`.
pub struct Request<'r> {
    host: &'r mut (dyn RequestHost + 'r),
    request_id: u64,
    _brand: Brand<'r>,
}

/// Host-only constructor binding a [`RequestHost`] to a fresh [`Request<'r>`] (not in `prelude`).
pub fn make_request<'r>(host: &'r mut (dyn RequestHost + 'r)) -> Request<'r> {
    let request_id = host.request_id();
    Request {
        host,
        request_id,
        _brand: PhantomData,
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

    fn collect_checked<I: Bindings<'r>>(
        &self,
        op: &str,
        inputs: &I,
    ) -> AuthorResult<Vec<Tensor<'r>>> {
        let mut tensors = Vec::new();
        inputs.collect_tensors(&mut tensors);
        for t in &tensors {
            self.check_tensor(op, t)?;
        }
        Ok(tensors)
    }

    pub fn check_cancelled(&self) -> AuthorResult<()> {
        if self.host.is_cancelled() {
            Err(AuthorError::Cancelled)
        } else {
            Ok(())
        }
    }

    pub fn stage(&mut self, stage: &str) {
        self.host.on_stage(stage);
    }

    pub fn progress(&mut self, step: usize, total: usize, message: &str) {
        self.host.on_progress(step, total, message);
    }

    pub fn preview(&mut self, label: &str, bytes: &[u8]) -> AuthorResult<()> {
        self.check_cancelled()?;
        self.host.on_preview(label, bytes)
    }

    /// Cooperative cancellation + optional Tier-2 [`StepYieldGate`] boundary check between steps.
    pub fn maybe_yield(&mut self, step_idx: usize, total_steps: usize) -> AuthorResult<bool> {
        self.check_cancelled()?;
        self.host.maybe_yield_step(step_idx, total_steps)
    }

    /// Eagerly release an ephemeral device-resident [`Tensor<'r>`] back to the runtime store.
    pub fn release(&mut self, tensor: Tensor<'r>) {
        if tensor.request_id == self.request_id {
            self.host.release_handle(tensor.handle_id);
        }
    }

    pub fn noise<S: IntoNoiseSpec>(&mut self, seed: Seed, extent: S) -> AuthorResult<Tensor<'r>> {
        self.check_cancelled()?;
        let desc = extent.into_noise_desc()?;
        let rec = self.host.create_noise(seed, desc)?;
        Ok(self.wrap_tensor(rec))
    }

    pub async fn import(&mut self, tensor: HostTensor) -> AuthorResult<Tensor<'r>> {
        self.check_cancelled()?;
        let rec = self.host.import_host_tensor(tensor)?;
        Ok(self.wrap_tensor(rec))
    }

    pub async fn readback(&mut self, tensor: &Tensor<'r>) -> AuthorResult<HostTensor> {
        self.check_cancelled()?;
        self.check_tensor("Request::readback", tensor)?;
        self.host.readback_handle(tensor.handle_id)
    }

    pub async fn encode_text(&mut self, prompt: &Prompt) -> AuthorResult<Tensor<'r>> {
        self.check_cancelled()?;
        let rec = self.host.encode_text_hook(prompt)?;
        Ok(self.wrap_tensor(rec))
    }

    pub async fn encode_image(&mut self, image: &Image) -> AuthorResult<Tensor<'r>> {
        self.check_cancelled()?;
        let rec = self.host.encode_image_hook(image)?;
        Ok(self.wrap_tensor(rec))
    }

    pub async fn decode_image(&mut self, x: &Tensor<'r>) -> AuthorResult<Image> {
        self.check_cancelled()?;
        self.check_tensor("Request::decode_image", x)?;
        self.host.decode_image_hook(x.handle_id)
    }

    pub async fn compute<I, F>(&mut self, inputs: &I, f: F) -> AuthorResult<Tensor<'r>>
    where
        I: Bindings<'r>,
        F: for<'g> FnOnce(&Ops<'g>, I::Values<'g>) -> AuthorResult<Value<'g>>,
    {
        self.check_cancelled()?;
        let tensors = self.collect_checked("Request::compute", inputs)?;
        let names: Vec<String> = (0..tensors.len()).map(|i| format!("in_{i}")).collect();
        let descs: Vec<(&str, TensorDesc)> = names
            .iter()
            .zip(&tensors)
            .map(|(n, t)| (n.as_str(), t.desc.clone()))
            .collect();
        let graph = Ops::record_with_slot(
            self.host.default_weight_slot(),
            &descs,
            self.host.weight_resolver(),
            |ops, vals| {
                let mut cursor = 0;
                let bound = inputs.bind_values(vals, &mut cursor);
                f(ops, bound)
            },
        )?;
        let handles: Vec<u64> = tensors.iter().map(|t| t.handle_id).collect();
        let outs = self.host.run_graph_handles(&graph, &handles)?;
        let first = outs
            .into_iter()
            .next()
            .ok_or_else(|| AuthorError::InvalidOp {
                op: "Request::compute".into(),
                detail: "recorded computation produced zero outputs".into(),
            })?;
        Ok(self.wrap_tensor(first))
    }

    pub async fn compute_many<I, F>(&mut self, inputs: &I, f: F) -> AuthorResult<Vec<Tensor<'r>>>
    where
        I: Bindings<'r>,
        F: for<'g> FnOnce(&Ops<'g>, I::Values<'g>) -> AuthorResult<Vec<Value<'g>>>,
    {
        self.check_cancelled()?;
        let tensors = self.collect_checked("Request::compute_many", inputs)?;
        let names: Vec<String> = (0..tensors.len()).map(|i| format!("in_{i}")).collect();
        let descs: Vec<(&str, TensorDesc)> = names
            .iter()
            .zip(&tensors)
            .map(|(n, t)| (n.as_str(), t.desc.clone()))
            .collect();
        let graph = Ops::record_multi_with_slot(
            self.host.default_weight_slot(),
            &descs,
            self.host.weight_resolver(),
            |ops, vals| {
                let mut cursor = 0;
                let bound = inputs.bind_values(vals, &mut cursor);
                f(ops, bound)
            },
        )?;
        let handles: Vec<u64> = tensors.iter().map(|t| t.handle_id).collect();
        let outs = self.host.run_graph_handles(&graph, &handles)?;
        Ok(outs.into_iter().map(|rec| self.wrap_tensor(rec)).collect())
    }

    /// Initialize an exclusive transactional versioned [`State<'r, S>`] backed directly by
    /// `DeviceTensorStore` (`cr-434` §6 & §7).
    pub async fn state<S: Bindings<'r>>(&mut self, initial: S) -> AuthorResult<State<'r, S>> {
        self.check_cancelled()?;
        let tensors = self.collect_checked("Request::state", &initial)?;
        let mut slot_ids = Vec::with_capacity(tensors.len());
        for t in &tensors {
            let (slot_id, _version, _desc) = self.host.create_state(t.handle_id)?;
            slot_ids.push(slot_id);
        }
        Ok(State {
            request_id: self.request_id,
            slot_ids,
            version: 0,
            current: initial,
            _brand: PhantomData,
        })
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
        S: Bindings<'r>,
        I: Bindings<'r>,
        F: for<'g> FnOnce(
            &Ops<'g>,
            S::Values<'g>,
            I::Values<'g>,
        ) -> AuthorResult<(S::Values<'g>, Option<Value<'g>>)>,
    {
        self.check_cancelled()?;
        if state.request_id != self.request_id {
            return Err(AuthorError::InvalidOp {
                op: op_name.into(),
                detail: "state handle belongs to a different request".into(),
            });
        }
        let state_tensors = self.collect_checked(op_name, &state.current)?;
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
        let input_tensors = self.collect_checked(op_name, inputs)?;

        let state_count = state_tensors.len();
        let mut names = Vec::with_capacity(state_count + input_tensors.len());
        for i in 0..state_count {
            names.push(format!("state_{i}"));
        }
        for i in 0..input_tensors.len() {
            names.push(format!("in_{i}"));
        }
        let mut descs = Vec::with_capacity(names.len());
        for (i, t) in state_tensors.iter().enumerate() {
            descs.push((names[i].as_str(), t.desc.clone()));
        }
        for (i, t) in input_tensors.iter().enumerate() {
            descs.push((names[state_count + i].as_str(), t.desc.clone()));
        }

        let graph = Ops::record_multi_with_slot(
            self.host.default_weight_slot(),
            &descs,
            self.host.weight_resolver(),
            |ops, vals| {
                let mut cursor = 0;
                let state_vals = state.current.bind_values(vals, &mut cursor);
                let input_vals = inputs.bind_values(vals, &mut cursor);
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

        let mut in_handles = Vec::with_capacity(old_handles.len() + input_tensors.len());
        in_handles.extend(old_handles);
        in_handles.extend(input_tensors.iter().map(|t| t.handle_id));

        let outs = match self.host.run_graph_handles(&graph, &in_handles) {
            Ok(outs) => outs,
            Err(err) => {
                for &slot_id in &state.slot_ids {
                    self.host.abort_state(slot_id, &[]);
                }
                return Err(err);
            }
        };

        let tentative_ids: Vec<u64> = outs.iter().map(|r| r.0).collect();
        let mut new_version = state.version;
        for (i, &slot_id) in state.slot_ids.iter().enumerate() {
            match self.host.commit_state(slot_id, state.version, outs[i].0) {
                Ok(v) => new_version = v,
                Err(err) => {
                    for &sid in &state.slot_ids {
                        self.host.abort_state(sid, &tentative_ids);
                    }
                    return Err(err);
                }
            }
        }

        let next_tensors: Vec<Tensor<'r>> = outs[..state_count]
            .iter()
            .cloned()
            .map(|rec| self.wrap_tensor(rec))
            .collect();
        let mut cursor = 0;
        let rebuilt = state
            .current
            .rebuild_from_tensors(&next_tensors, &mut cursor)?;
        state.current = rebuilt;
        state.version = new_version;

        let extra = if has_extra_output {
            Some(self.wrap_tensor(outs[state_count].clone()))
        } else {
            None
        };
        Ok(extra)
    }

    /// Transactionally advance `state` returning `()` (`cr-434` §7, `signatures.rs`).
    /// Any recording, schema, or execution error rolls back all tentative handles and preserves
    /// the prior committed version.
    pub async fn advance<S, I, F>(
        &mut self,
        state: &mut State<'r, S>,
        inputs: &I,
        step: F,
    ) -> AuthorResult<()>
    where
        S: Bindings<'r>,
        I: Bindings<'r>,
        F: for<'g> FnOnce(&Ops<'g>, S::Values<'g>, I::Values<'g>) -> AuthorResult<S::Values<'g>>,
    {
        let _ = self.advance_inner("Request::advance", state, inputs, false, |ops, s, i| {
            Ok((step(ops, s, i)?, None))
        })?;
        Ok(())
    }

    /// Transactionally advance `state` and publish an additional immutable output `Tensor<'r>`
    /// at the same commit point (`cr-434` §7, `signatures.rs`).
    pub async fn advance_with_output<S, I, F>(
        &mut self,
        state: &mut State<'r, S>,
        inputs: &I,
        step: F,
    ) -> AuthorResult<Tensor<'r>>
    where
        S: Bindings<'r>,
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

    /// Execute a denoising sampler loop on-device (`FlowEuler`, `FlowHeun`, `DpmSolver2M`,
    /// `UniPc`) backed directly by `DeviceTensorStore` + `StateSlot`, achieving **0 B H2D** and
    /// **0 B D2H** across every resident step (`cr-434` §7).
    pub async fn sample<I, F>(
        &mut self,
        initial: Tensor<'r>,
        sampler: Sampler,
        cond: &I,
        predict: F,
    ) -> AuthorResult<Tensor<'r>>
    where
        I: Bindings<'r>,
        F: for<'g> Fn(&Ops<'g>, Value<'g>, Value<'g>, I::Values<'g>) -> AuthorResult<Value<'g>>,
    {
        self.sample_inner(initial, sampler, cond, None, predict)
            .await
    }

    /// Execute a denoising sampler loop with explicit unconditional conditioning for guided
    /// sampling (guiding BOTH Heun slopes when `sampler.kind == SamplerKind::FlowHeun`, per
    /// `cr-434` §7).
    pub async fn sample_cfg<I, F>(
        &mut self,
        initial: Tensor<'r>,
        sampler: Sampler,
        cond: &I,
        uncond: &I,
        predict: F,
    ) -> AuthorResult<Tensor<'r>>
    where
        I: Bindings<'r>,
        F: for<'g> Fn(&Ops<'g>, Value<'g>, Value<'g>, I::Values<'g>) -> AuthorResult<Value<'g>>,
    {
        self.sample_inner(initial, sampler, cond, Some(uncond), predict)
            .await
    }

    fn record_predictor<I, F>(
        &self,
        latent_desc: &TensorDesc,
        cond: &I,
        cond_tensors: &[Tensor<'r>],
        predict: &F,
    ) -> AuthorResult<OpGraph>
    where
        I: Bindings<'r>,
        F: for<'g> Fn(&Ops<'g>, Value<'g>, Value<'g>, I::Values<'g>) -> AuthorResult<Value<'g>>,
    {
        let mut names = Vec::with_capacity(2 + cond_tensors.len());
        names.push("x".to_owned());
        names.push("time".to_owned());
        for i in 0..cond_tensors.len() {
            names.push(format!("cond_{i}"));
        }
        let mut descs = Vec::with_capacity(names.len());
        descs.push((names[0].as_str(), latent_desc.clone()));
        descs.push((
            names[1].as_str(),
            TensorDesc::contiguous(vec![1], DType::F32),
        ));
        for (i, t) in cond_tensors.iter().enumerate() {
            descs.push((names[i + 2].as_str(), t.desc.clone()));
        }
        let graph = Ops::record_with_slot(
            self.host.default_weight_slot(),
            &descs,
            self.host.weight_resolver(),
            |ops, vals| {
                let mut cursor = 2;
                let bound = cond.bind_values(vals, &mut cursor);
                predict(ops, vals[0], vals[1], bound)
            },
        )?;
        let out_desc = graph
            .outputs
            .first()
            .and_then(|id| graph.value_desc(*id))
            .ok_or_else(|| AuthorError::InvalidOp {
                op: "Request::sample".into(),
                detail: "predictor produced no output".into(),
            })?;
        if *out_desc != *latent_desc {
            return Err(AuthorError::InvalidShape {
                op: "Request::sample".into(),
                detail: format!("predictor output {out_desc:?} != latent {latent_desc:?}"),
            });
        }
        Ok(graph)
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_guided_on_device(
        &mut self,
        sampler: &Sampler,
        latent_desc: &TensorDesc,
        cond_graph: &OpGraph,
        cond_handles: &[u64],
        uncond: Option<(&OpGraph, &[u64])>,
        x_handle: u64,
        sigma_handle: u64,
        step: StepInfo,
        apg_state: &mut ApgState,
    ) -> AuthorResult<HandleRecord> {
        let mut in_c = Vec::with_capacity(2 + cond_handles.len());
        in_c.push(x_handle);
        in_c.push(sigma_handle);
        in_c.extend_from_slice(cond_handles);
        let v_c = self.host.run_graph_handles(cond_graph, &in_c)?[0].clone();

        if !sampler.guidance.requires_uncond() {
            return Ok(v_c);
        }
        if sampler.guidance.is_zero_init_step(step.index) {
            let g = Ops::record(
                &[("c", latent_desc.clone())],
                &MemoryWeightResolver::new(),
                |ops, vals| sampler.apply_guidance_op(ops, vals[0], None, step),
            )?;
            let out = self.host.run_graph_handles(&g, &[v_c.0])?[0].clone();
            self.host.release_handle(v_c.0);
            return Ok(out);
        }

        let (u_graph, u_handles) = uncond.ok_or_else(|| AuthorError::InvalidOp {
            op: "Request::sample".into(),
            detail: "guided sampling requires Request::sample_cfg with unconditional bindings"
                .into(),
        })?;
        let mut in_u = Vec::with_capacity(2 + u_handles.len());
        in_u.push(x_handle);
        in_u.push(sigma_handle);
        in_u.extend_from_slice(u_handles);
        let v_u = self.host.run_graph_handles(u_graph, &in_u)?[0].clone();

        match sampler.guidance {
            Guidance::None => {
                self.host.release_handle(v_u.0);
                Ok(v_c)
            }
            Guidance::Cfg { .. } => {
                let g = Ops::record(
                    &[("c", latent_desc.clone()), ("u", latent_desc.clone())],
                    &MemoryWeightResolver::new(),
                    |ops, vals| sampler.apply_guidance_op(ops, vals[0], Some(vals[1]), step),
                )?;
                let out = self.host.run_graph_handles(&g, &[v_c.0, v_u.0])?[0].clone();
                self.host.release_handle(v_c.0);
                self.host.release_handle(v_u.0);
                Ok(out)
            }
            Guidance::CfgZeroStar { .. } | Guidance::Apg { .. } => {
                let c_host = self.host.readback_handle(v_c.0)?;
                let u_host = self.host.readback_handle(v_u.0)?;
                let guided_f32 = apply_guidance_f32(
                    sampler.guidance,
                    &c_host.to_f32()?,
                    Some(&u_host.to_f32()?),
                    step.index,
                    Some(apg_state),
                )?;
                self.host.release_handle(v_c.0);
                self.host.release_handle(v_u.0);
                let guided = HostTensor::from_f32_as(
                    &guided_f32,
                    latent_desc.shape.clone(),
                    latent_desc.dtype,
                )?
                .with_layout(latent_desc.layout);
                self.host.import_host_tensor(guided)
            }
        }
    }

    fn run_step_op(
        &mut self,
        sampler: &Sampler,
        latent_desc: &TensorDesc,
        x_handle: u64,
        v_handle: u64,
        step: StepInfo,
    ) -> AuthorResult<HandleRecord> {
        let g = Ops::record(
            &[("x", latent_desc.clone()), ("v", latent_desc.clone())],
            &MemoryWeightResolver::new(),
            |ops, vals| sampler.step_op(ops, vals[0], vals[1], step),
        )?;
        Ok(self.host.run_graph_handles(&g, &[x_handle, v_handle])?[0].clone())
    }

    fn run_heun_correct_op(
        &mut self,
        sampler: &Sampler,
        latent_desc: &TensorDesc,
        x_handle: u64,
        v1_handle: u64,
        v2_handle: u64,
        step: StepInfo,
    ) -> AuthorResult<HandleRecord> {
        let g = Ops::record(
            &[
                ("x", latent_desc.clone()),
                ("v1", latent_desc.clone()),
                ("v2", latent_desc.clone()),
            ],
            &MemoryWeightResolver::new(),
            |ops, vals| sampler.heun_correct_op(ops, vals[0], vals[1], vals[2], step),
        )?;
        Ok(self
            .host
            .run_graph_handles(&g, &[x_handle, v1_handle, v2_handle])?[0]
            .clone())
    }

    fn run_dpm_2m_op(
        &mut self,
        sampler: &Sampler,
        latent_desc: &TensorDesc,
        x_handle: u64,
        v_handle: u64,
        prev_x0: Option<(u64, f32)>,
        step: StepInfo,
    ) -> AuthorResult<(HandleRecord, HandleRecord)> {
        let f32_desc = TensorDesc::new(latent_desc.shape.clone(), DType::F32, latent_desc.layout);
        let (descs, handles): (Vec<(&str, TensorDesc)>, Vec<u64>) = match prev_x0 {
            Some((p_hid, _)) => (
                vec![
                    ("x", latent_desc.clone()),
                    ("v", latent_desc.clone()),
                    ("prev_x0", f32_desc),
                ],
                vec![x_handle, v_handle, p_hid],
            ),
            None => (
                vec![("x", latent_desc.clone()), ("v", latent_desc.clone())],
                vec![x_handle, v_handle],
            ),
        };
        let prev_sigma = prev_x0.map(|(_, s)| s);
        let g = Ops::record_multi(&descs, &MemoryWeightResolver::new(), |ops, vals| {
            let prev = prev_sigma.map(|s| (vals[2], s));
            let (next_x, cur_x0) = sampler.dpm_2m_step_op(ops, vals[0], vals[1], prev, step)?;
            Ok(vec![next_x, cur_x0])
        })?;
        let outs = self.host.run_graph_handles(&g, &handles)?;
        Ok((outs[0].clone(), outs[1].clone()))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_unipc_op(
        &mut self,
        sampler: &Sampler,
        latent_desc: &TensorDesc,
        x_handle: u64,
        v_handle: u64,
        prev_outputs: &[(u64, f32)],
        last_latent: Option<u64>,
        last_order: usize,
        step: StepInfo,
    ) -> AuthorResult<(HandleRecord, HandleRecord, HandleRecord, usize)> {
        let f32_desc = TensorDesc::new(latent_desc.shape.clone(), DType::F32, latent_desc.layout);
        let mut names = vec!["x".to_owned(), "v".to_owned()];
        let mut handles = vec![x_handle, v_handle];
        for (i, &(hid, _)) in prev_outputs.iter().enumerate() {
            names.push(format!("prev_{i}"));
            handles.push(hid);
        }
        let has_last = last_latent.is_some();
        if let Some(l_hid) = last_latent {
            names.push("last_lat".to_owned());
            handles.push(l_hid);
        }
        let mut descs = Vec::with_capacity(names.len());
        descs.push((names[0].as_str(), latent_desc.clone()));
        descs.push((names[1].as_str(), latent_desc.clone()));
        for name in &names[2..] {
            descs.push((name.as_str(), f32_desc.clone()));
        }
        let prev_sigmas: Vec<f32> = prev_outputs.iter().map(|&(_, s)| s).collect();
        let mut new_order = last_order;
        let g = Ops::record_multi(&descs, &MemoryWeightResolver::new(), |ops, vals| {
            let mut st = UniPcDeviceState {
                prev_outputs: prev_sigmas
                    .iter()
                    .enumerate()
                    .map(|(i, &s)| (vals[2 + i], s))
                    .collect(),
                last_latent: has_last.then(|| vals[2 + prev_sigmas.len()]),
                last_order,
            };
            let next_x = sampler.unipc_step_op(ops, vals[0], vals[1], &mut st, step)?;
            new_order = st.last_order;
            let cur_x0 = st.prev_outputs.last().expect("pushed x0").0;
            let cur_lat = st.last_latent.expect("updated last_latent");
            Ok(vec![next_x, cur_x0, cur_lat])
        })?;
        let outs = self.host.run_graph_handles(&g, &handles)?;
        Ok((outs[0].clone(), outs[1].clone(), outs[2].clone(), new_order))
    }

    async fn sample_inner<I, F>(
        &mut self,
        initial: Tensor<'r>,
        sampler: Sampler,
        cond: &I,
        uncond: Option<&I>,
        predict: F,
    ) -> AuthorResult<Tensor<'r>>
    where
        I: Bindings<'r>,
        F: for<'g> Fn(&Ops<'g>, Value<'g>, Value<'g>, I::Values<'g>) -> AuthorResult<Value<'g>>,
    {
        self.check_cancelled()?;
        self.check_tensor("Request::sample", &initial)?;
        sampler.guidance.validate()?;
        let total = sampler.num_steps();
        if total == 0 {
            return Err(AuthorError::InvalidOp {
                op: "Request::sample".into(),
                detail: "sampler has 0 steps".into(),
            });
        }
        let latent_desc = initial.desc.clone();
        let initial_handle = initial.handle_id;
        let cond_tensors = self.collect_checked("Request::sample", cond)?;
        let cond_graph = self.record_predictor(&latent_desc, cond, &cond_tensors, &predict)?;
        let cond_handles: Vec<u64> = cond_tensors.iter().map(|t| t.handle_id).collect();

        let uncond_pair = match (sampler.guidance.requires_uncond(), uncond) {
            (true, Some(u)) => {
                let u_tensors = self.collect_checked("Request::sample_cfg", u)?;
                let same_descs = u_tensors.len() == cond_tensors.len()
                    && u_tensors
                        .iter()
                        .zip(&cond_tensors)
                        .all(|(a, b)| a.desc == b.desc);
                let u_graph = if same_descs {
                    cond_graph.clone()
                } else {
                    self.record_predictor(&latent_desc, u, &u_tensors, &predict)?
                };
                let u_handles: Vec<u64> = u_tensors.iter().map(|t| t.handle_id).collect();
                Some((u_graph, u_handles))
            }
            (true, None) => {
                return Err(AuthorError::InvalidOp {
                    op: "Request::sample".into(),
                    detail:
                        "guided sampling requires Request::sample_cfg with unconditional bindings"
                            .into(),
                });
            }
            (false, _) => None,
        };

        // Pre-import all sigma scalars ONCE before step 0 so resident steps perform 0 B H2D.
        let mut sigma_handles = Vec::with_capacity(sampler.sigmas.len());
        for &sigma in &sampler.sigmas {
            sigma_handles.push(self.host.create_scalar_f32(sigma)?.0);
        }

        let mut state = self.state(initial).await?;
        let slot_id = state.slot_ids[0];
        let mut apg_state = ApgState::default();
        let mut dpm_prev: Option<(u64, f32)> = None;
        let mut unipc_prev: Vec<(u64, f32)> = Vec::new();
        let mut unipc_last_lat: Option<u64> = None;
        let mut unipc_last_order: usize = 0;

        let loop_res: AuthorResult<()> = (|| {
            for index in 0..total {
                self.check_cancelled()?;
                let sigma = sampler.sigmas[index];
                let sigma_next = sampler.sigmas[index + 1];
                let step = StepInfo {
                    index,
                    total,
                    sigma,
                    sigma_next,
                    dt: sigma_next - sigma,
                    branch: StepBranch::Single,
                };
                self.host.on_progress(step.index, step.total, "sampling");

                let cur_handle = self.host.state_handle(slot_id, state.version)?;
                let uncond_ref = uncond_pair.as_ref().map(|(g, h)| (g, h.as_slice()));

                let v1 = self.eval_guided_on_device(
                    &sampler,
                    &latent_desc,
                    &cond_graph,
                    &cond_handles,
                    uncond_ref,
                    cur_handle,
                    sigma_handles[index],
                    step,
                    &mut apg_state,
                )?;

                let next_rec = match sampler.kind {
                    SamplerKind::FlowEuler => {
                        let next = self.run_step_op(&sampler, &latent_desc, cur_handle, v1.0, step);
                        self.host.release_handle(v1.0);
                        next?
                    }
                    SamplerKind::FlowHeun => {
                        if step.sigma_next <= 0.0 {
                            let next =
                                self.run_step_op(&sampler, &latent_desc, cur_handle, v1.0, step);
                            self.host.release_handle(v1.0);
                            next?
                        } else {
                            let x_euler = match self.run_step_op(
                                &sampler,
                                &latent_desc,
                                cur_handle,
                                v1.0,
                                step,
                            ) {
                                Ok(r) => r,
                                Err(e) => {
                                    self.host.release_handle(v1.0);
                                    return Err(e);
                                }
                            };
                            let v2 = match self.eval_guided_on_device(
                                &sampler,
                                &latent_desc,
                                &cond_graph,
                                &cond_handles,
                                uncond_ref,
                                x_euler.0,
                                sigma_handles[index + 1],
                                step,
                                &mut apg_state,
                            ) {
                                Ok(r) => r,
                                Err(e) => {
                                    self.host.release_handle(x_euler.0);
                                    self.host.release_handle(v1.0);
                                    return Err(e);
                                }
                            };
                            self.host.release_handle(x_euler.0);
                            let next = self.run_heun_correct_op(
                                &sampler,
                                &latent_desc,
                                cur_handle,
                                v1.0,
                                v2.0,
                                step,
                            );
                            self.host.release_handle(v1.0);
                            self.host.release_handle(v2.0);
                            next?
                        }
                    }
                    SamplerKind::DpmSolver2M { .. } => {
                        let res = self.run_dpm_2m_op(
                            &sampler,
                            &latent_desc,
                            cur_handle,
                            v1.0,
                            dpm_prev,
                            step,
                        );
                        self.host.release_handle(v1.0);
                        let (next, cur_x0) = res?;
                        if let Some((old_x0, _)) = dpm_prev.replace((cur_x0.0, step.sigma)) {
                            self.host.release_handle(old_x0);
                        }
                        next
                    }
                    SamplerKind::UniPc { .. } => {
                        let res = self.run_unipc_op(
                            &sampler,
                            &latent_desc,
                            cur_handle,
                            v1.0,
                            &unipc_prev,
                            unipc_last_lat,
                            unipc_last_order,
                            step,
                        );
                        self.host.release_handle(v1.0);
                        let (next, cur_x0, cur_lat, next_ord) = res?;
                        if unipc_prev.len() >= 2 {
                            let (evicted, _) = unipc_prev.remove(0);
                            self.host.release_handle(evicted);
                        }
                        unipc_prev.push((cur_x0.0, step.sigma));
                        if let Some(old_lat) = unipc_last_lat.replace(cur_lat.0) {
                            self.host.release_handle(old_lat);
                        }
                        unipc_last_order = next_ord;
                        next
                    }
                };

                let new_ver = match self.host.commit_state(slot_id, state.version, next_rec.0) {
                    Ok(v) => v,
                    Err(e) => {
                        self.host.abort_state(slot_id, &[next_rec.0]);
                        return Err(e);
                    }
                };
                if cur_handle != initial_handle {
                    self.host.release_handle(cur_handle);
                }
                state.version = new_ver;
                state.current = self.wrap_tensor(next_rec);
            }
            Ok(())
        })();

        for hid in sigma_handles {
            self.host.release_handle(hid);
        }
        if let Some((hid, _)) = dpm_prev.take() {
            self.host.release_handle(hid);
        }
        for (hid, _) in unipc_prev.drain(..) {
            self.host.release_handle(hid);
        }
        if let Some(hid) = unipc_last_lat.take() {
            self.host.release_handle(hid);
        }

        loop_res?;
        Ok(state.finish())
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

type TextEncoderFn<'a> = Box<dyn FnMut(&Prompt) -> AuthorResult<HostTensor> + 'a>;
type ImageEncoderFn<'a> = Box<dyn FnMut(&Image) -> AuthorResult<HostTensor> + 'a>;
type ImageDecoderFn<'a> = Box<dyn FnMut(&HostTensor) -> AuthorResult<Image> + 'a>;
type StageFn<'a> = Box<dyn FnMut(&str) + 'a>;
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
    yield_gate: Option<Arc<StepYieldGate>>,
    next_id: u64,
    handles: HashMap<u64, DeviceTensorId>,
    states: HashMap<u64, StateBinding>,
    run_io_history: Vec<(u64, u64)>,
    text_encoder: Option<TextEncoderFn<'a>>,
    image_encoder: Option<ImageEncoderFn<'a>>,
    image_decoder: Option<ImageDecoderFn<'a>>,
    stage_cb: Option<StageFn<'a>>,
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
            yield_gate: None,
            next_id: 1,
            handles: HashMap::new(),
            states: HashMap::new(),
            run_io_history: Vec::new(),
            text_encoder: None,
            image_encoder: None,
            image_decoder: None,
            stage_cb: None,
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

    pub fn with_yield_gate(mut self, gate: Arc<StepYieldGate>) -> Self {
        self.yield_gate = Some(gate);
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

    fn run_graph_handles(
        &mut self,
        graph: &OpGraph,
        input_handles: &[u64],
    ) -> AuthorResult<Vec<HandleRecord>> {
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
        self.run_io_history.push((
            st.host_to_device_input_bytes_last_run,
            st.device_to_host_output_bytes_last_run,
        ));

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
        let desc = tensor.desc().clone();
        let dev_id = self.session.import_tensor(desc, tensor.bytes())?;
        Ok(self.register_device_handle(dev_id))
    }

    fn readback_handle(&mut self, handle_id: u64) -> AuthorResult<HostTensor> {
        let dev_id = self.lookup_device("readback", handle_id)?.clone();
        let desc = dev_id.desc().clone();
        let bytes = self.session.readback_tensor(&dev_id)?;
        HostTensor::from_raw(desc, bytes)
    }

    fn release_handle(&mut self, handle_id: u64) {
        if let Some(dev_id) = self.handles.remove(&handle_id) {
            let _ = self.session.release_tensor(&dev_id);
        }
    }

    fn create_noise(&mut self, seed: u64, desc: TensorDesc) -> AuthorResult<HandleRecord> {
        let numel = desc.numel()?;
        let vals = TorchCpuRng::manual_seed(seed).randn_f32(numel);
        let bytes = encode_f32_slice(&vals, desc.dtype)?;
        let dev_id = self.session.import_tensor(desc, &bytes)?;
        Ok(self.register_device_handle(dev_id))
    }

    fn create_scalar_f32(&mut self, value: f32) -> AuthorResult<HandleRecord> {
        let desc = TensorDesc::contiguous(vec![1], DType::F32);
        let dev_id = self.session.import_tensor(desc, &value.to_le_bytes())?;
        Ok(self.register_device_handle(dev_id))
    }

    fn create_state(&mut self, initial_handle: u64) -> AuthorResult<(u64, u64, TensorDesc)> {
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
        let next_dev = self.lookup_device("commit_state", next_handle)?.clone();
        let (slot_id, expected_desc) = {
            let binding = self
                .states
                .get(&state_id)
                .ok_or_else(|| AuthorError::InvalidOp {
                    op: "commit_state".into(),
                    detail: format!("unknown state {state_id}"),
                })?;
            (binding.slot_id, binding.desc.clone())
        };
        let slot = self.session.state_slot(slot_id)?;
        if slot.version != expected_version {
            return Err(AuthorError::InvalidOp {
                op: "commit_state".into(),
                detail: format!(
                    "stale state version {expected_version} != current {}",
                    slot.version
                ),
            });
        }
        if *next_dev.desc() != expected_desc {
            return Err(AuthorError::InvalidShape {
                op: "commit_state".into(),
                detail: format!(
                    "next state {:?} != committed {expected_desc:?}",
                    next_dev.desc()
                ),
            });
        }
        self.session.retain_tensor(&next_dev)?;
        let updated = match self.session.commit_state(slot_id, next_dev.clone()) {
            Ok(slot) => slot,
            Err(err) => {
                let _ = self.session.abort_state(slot_id, &[next_dev]);
                return Err(err);
            }
        };
        if let Some(binding) = self.states.get_mut(&state_id) {
            binding.handle_id = next_handle;
        }
        Ok(updated.version)
    }

    fn abort_state(&mut self, state_id: u64, tentative_handles: &[u64]) {
        let mut tentative_devs = Vec::with_capacity(tentative_handles.len());
        for &hid in tentative_handles {
            if let Some(dev_id) = self.handles.remove(&hid) {
                tentative_devs.push(dev_id);
            }
        }
        if let Some(binding) = self.states.get(&state_id) {
            let _ = self.session.abort_state(binding.slot_id, &tentative_devs);
        } else {
            for dev_id in tentative_devs {
                let _ = self.session.release_tensor(&dev_id);
            }
        }
    }

    fn encode_text_hook(&mut self, prompt: &Prompt) -> AuthorResult<HandleRecord> {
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
            let _ = self
                .session
                .backend_mut()
                .prefetch_pinned_weights(queue, policy, Some(cancel.as_ref()));
        }
        let f = self.text_encoder.as_mut().expect("checked above");
        let tensor = f(prompt)?;
        self.import_host_tensor(tensor)
    }

    fn encode_image_hook(&mut self, image: &Image) -> AuthorResult<HandleRecord> {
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
        let cancel = Arc::clone(&self.session.request_spec().cancel);
        let yielded = gate.maybe_yield_at_step_boundary_with(
            step_idx,
            Some(cancel.as_ref()),
            self.session,
            |sess| {
                sess.drain_ephemeral_keep_pinned();
                Ok(0)
            },
            |_| Ok(()),
        )?;
        if self.is_cancelled() {
            return Err(AuthorError::Cancelled);
        }
        Ok(yielded)
    }
}
