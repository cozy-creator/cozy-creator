//! Narrow `cr-434` lifetime-branded author facade (`Request<'r>`, `Tensor<'r>`, `State<'r>`,
//! sealed `Bindings<'r>`, `Sampler`/`StepInfo`, `Operation<I, O>`, `Child<'r, O>`, `Children<'r, O>`)
//! backed by host-owned [`AuthorSession`] via [`RequestHost`].
//!
//! Strictly `#![forbid(unsafe_code)]`. Exposes ZERO backend, `Engine`, `CudaExecBackend`, or
//! `HardwareBudget` controls to model authors.

#![forbid(unsafe_code)]

use std::any::Any;
use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::future::{Future, IntoFuture};
use std::hash::{Hash, Hasher};
use std::marker::PhantomData;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::task::Poll;

use serde::{Deserialize, Serialize};

use crate::author::host_tensor::HostTensor;
use crate::author::net::{AuthorError, AuthorResult, MemoryWeightResolver, Net, Value, WeightResolver, WeightSlot};
use crate::author::pipeline::{CfgMode, ComputeHost, OperationId, decode_f32_slice, encode_f32_slice};
use crate::author::session::AuthorSession;
use crate::exec::graph::{DType, Layout, OpGraph, TensorDesc, ValId};
use crate::toolkit::diffusion::{TimestepSchedule, truncate_schedule_for_denoise};
use crate::toolkit::noise::TorchCpuRng;

type Brand<'a> = PhantomData<fn(&'a ()) -> &'a ()>;
type ChildFuture<'r, O> = Pin<Box<dyn Future<Output = AuthorResult<O>> + 'r>>;

/// Erased child completion future produced by [`RequestHost::spawn_erased`].
pub type ErasedChildFuture = Pin<Box<dyn Future<Output = AuthorResult<Box<dyn Any + Send>>> + 'static>>;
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
    #[inline] pub const fn new(width: u32, height: u32) -> Self { Self { width, height } }
}

impl From<[u32; 2]> for Canvas {
    #[inline] fn from([width, height]: [u32; 2]) -> Self { Self { width, height } }
}

impl From<(u32, u32)> for Canvas {
    #[inline] fn from((width, height): (u32, u32)) -> Self { Self { width, height } }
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
        let expected = (width as usize).saturating_mul(height as usize).saturating_mul(3);
        if width == 0 || height == 0 || bytes.len() != expected {
            return Err(AuthorError::InvalidShape {
                op: "Image::from_rgb8".into(),
                detail: format!("expected {expected} RGB8 bytes for {width}x{height}, got {}", bytes.len()),
            });
        }
        Ok(Self { width, height, media_type: "image/raw-rgb8".into(), bytes })
    }

    pub fn from_encoded(media_type: impl Into<String>, width: u32, height: u32, bytes: Vec<u8>) -> Self {
        Self { width, height, media_type: media_type.into(), bytes }
    }

    #[inline] pub fn width(&self) -> u32 { self.width }
    #[inline] pub fn height(&self) -> u32 { self.height }
    #[inline] pub fn media_type(&self) -> &str { &self.media_type }
    #[inline] pub fn bytes(&self) -> &[u8] { &self.bytes }
    #[inline] pub fn into_bytes(self) -> Vec<u8> { self.bytes }
}

/// Conversion into a validated latent [`TensorDesc`] for [`Request::noise`].
pub trait IntoNoiseSpec {
    fn into_noise_desc(self) -> AuthorResult<TensorDesc>;
}

impl IntoNoiseSpec for TensorDesc {
    fn into_noise_desc(self) -> AuthorResult<TensorDesc> {
        if self.numel()? == 0 {
            return Err(AuthorError::InvalidShape { op: "Request::noise".into(), detail: "noise extent must be non-empty".into() });
        }
        Ok(self)
    }
}

impl IntoNoiseSpec for [u32; 2] {
    fn into_noise_desc(self) -> AuthorResult<TensorDesc> {
        let [w, h] = self;
        if w == 0 || h == 0 {
            return Err(AuthorError::InvalidShape { op: "Request::noise".into(), detail: format!("invalid canvas {w}x{h}") });
        }
        Ok(TensorDesc::contiguous(vec![1, 4, (h as usize).div_ceil(8).max(1), (w as usize).div_ceil(8).max(1)], DType::F32))
    }
}

impl IntoNoiseSpec for Canvas {
    fn into_noise_desc(self) -> AuthorResult<TensorDesc> { [self.width, self.height].into_noise_desc() }
}

impl IntoNoiseSpec for [usize; 4] {
    fn into_noise_desc(self) -> AuthorResult<TensorDesc> { TensorDesc::contiguous(self.to_vec(), DType::F32).into_noise_desc() }
}

impl IntoNoiseSpec for Vec<usize> {
    fn into_noise_desc(self) -> AuthorResult<TensorDesc> { TensorDesc::contiguous(self, DType::F32).into_noise_desc() }
}

impl IntoNoiseSpec for (Vec<usize>, DType) {
    fn into_noise_desc(self) -> AuthorResult<TensorDesc> { TensorDesc::contiguous(self.0, self.1).into_noise_desc() }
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
    #[inline] pub fn desc(&self) -> &TensorDesc { &self.desc }
    #[inline] pub fn shape(&self) -> &[usize] { &self.desc.shape }
    #[inline] pub fn dtype(&self) -> DType { self.desc.dtype }
    #[inline] pub fn layout(&self) -> Layout { self.desc.layout }
    #[inline] pub fn handle_id(&self) -> u64 { self.handle_id }
    #[inline] pub fn backing_id(&self) -> u64 { self.backing_id }
}

/// Exclusive mutable versioned state handle owned by one writer (`&mut State<'r>`) (`cr-434` §6).
///
/// Intentionally NOT `Clone` and NOT `Copy`.
#[derive(Debug)]
pub struct State<'r> {
    request_id: u64,
    state_id: u64,
    version: u64,
    desc: TensorDesc,
    _brand: Brand<'r>,
}

impl<'r> State<'r> {
    #[inline] pub fn version(&self) -> u64 { self.version }
    #[inline] pub fn desc(&self) -> &TensorDesc { &self.desc }
    #[inline] pub fn shape(&self) -> &[usize] { &self.desc.shape }
    #[inline] pub fn dtype(&self) -> DType { self.desc.dtype }
    #[inline] pub fn layout(&self) -> Layout { self.desc.layout }
}

#[allow(unreachable_pub)]
mod sealed {
    pub trait Sealed {}
}

/// Sealed mapping from request-scoped [`Tensor<'r>`] containers to recording-local [`Value<'g>`]s.
pub trait Bindings<'r>: sealed::Sealed {
    type Values<'g>;
    #[doc(hidden)] fn collect_tensors(&self, out: &mut Vec<Tensor<'r>>);
    #[doc(hidden)] fn bind_values<'g>(&self, values: &[Value<'g>], cursor: &mut usize) -> Self::Values<'g>;
}

impl sealed::Sealed for () {}
impl<'r> Bindings<'r> for () {
    type Values<'g> = ();
    fn collect_tensors(&self, _out: &mut Vec<Tensor<'r>>) {}
    fn bind_values<'g>(&self, _values: &[Value<'g>], _cursor: &mut usize) {}
}

impl<'r> sealed::Sealed for Tensor<'r> {}
impl<'r> Bindings<'r> for Tensor<'r> {
    type Values<'g> = Value<'g>;
    fn collect_tensors(&self, out: &mut Vec<Tensor<'r>>) { out.push(self.clone()); }
    fn bind_values<'g>(&self, values: &[Value<'g>], cursor: &mut usize) -> Value<'g> {
        let v = values[*cursor];
        *cursor += 1;
        v
    }
}

impl<'r, T: Bindings<'r> + ?Sized> sealed::Sealed for &T {}
impl<'r, T: Bindings<'r> + ?Sized> Bindings<'r> for &T {
    type Values<'g> = T::Values<'g>;
    fn collect_tensors(&self, out: &mut Vec<Tensor<'r>>) { (**self).collect_tensors(out); }
    fn bind_values<'g>(&self, values: &[Value<'g>], cursor: &mut usize) -> Self::Values<'g> { (**self).bind_values(values, cursor) }
}

impl<'r, T: Bindings<'r>> sealed::Sealed for Option<T> {}
impl<'r, T: Bindings<'r>> Bindings<'r> for Option<T> {
    type Values<'g> = Option<T::Values<'g>>;
    fn collect_tensors(&self, out: &mut Vec<Tensor<'r>>) { if let Some(inner) = self { inner.collect_tensors(out); } }
    fn bind_values<'g>(&self, values: &[Value<'g>], cursor: &mut usize) -> Self::Values<'g> {
        self.as_ref().map(|inner| inner.bind_values(values, cursor))
    }
}

impl<'r, T: Bindings<'r>> sealed::Sealed for Vec<T> {}
impl<'r, T: Bindings<'r>> Bindings<'r> for Vec<T> {
    type Values<'g> = Vec<T::Values<'g>>;
    fn collect_tensors(&self, out: &mut Vec<Tensor<'r>>) { for item in self { item.collect_tensors(out); } }
    fn bind_values<'g>(&self, values: &[Value<'g>], cursor: &mut usize) -> Self::Values<'g> {
        self.iter().map(|item| item.bind_values(values, cursor)).collect()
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
        }
    };
}

impl_bindings_tuple!((0, A), (1, B));
impl_bindings_tuple!((0, A), (1, B), (2, C));
impl_bindings_tuple!((0, A), (1, B), (2, C), (3, D));

/// Denoising integration rule (`cr-428` — always `Sampler`, never `Scheduler`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SamplerKind {
    FlowEuler,
    Heun,
}

/// Evaluation branch context for extensible on-device stepping loops (`cr-434` §7).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SamplerBranch {
    Primary,
    Conditional,
    Unconditional,
    HeunCorrector,
}

/// Immutable per-step grid metadata exposed by [`Sampler::steps`] (`cr-434` §7).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StepInfo {
    pub index: usize,
    pub total: usize,
    pub sigma: f64,
    pub sigma_next: f64,
    pub branch: SamplerBranch,
}

impl StepInfo {
    #[inline] pub fn dt(&self) -> f64 { self.sigma_next - self.sigma }
}

/// Reusable denoising sampler rule and sigma grid (`cr-428`, `cr-434` §7).
#[derive(Debug, Clone, PartialEq)]
pub struct Sampler {
    kind: SamplerKind,
    sigmas: Vec<f64>,
    cfg: CfgMode,
}

impl Sampler {
    pub fn flow_euler(steps: Steps) -> AuthorResult<Self> {
        if steps == 0 {
            return Err(AuthorError::InvalidOp { op: "Sampler::flow_euler".into(), detail: "steps must be >= 1".into() });
        }
        Ok(Self { kind: SamplerKind::FlowEuler, sigmas: TimestepSchedule::linear(steps as usize).into_sigmas(), cfg: CfgMode::Disabled })
    }

    pub fn shifted_flow_euler(steps: Steps, shift: f64) -> AuthorResult<Self> {
        if steps == 0 || !shift.is_finite() || shift <= 0.0 {
            return Err(AuthorError::InvalidOp { op: "Sampler::shifted_flow_euler".into(), detail: format!("invalid steps={steps} shift={shift}") });
        }
        Ok(Self { kind: SamplerKind::FlowEuler, sigmas: TimestepSchedule::shifted_rational(steps as usize, shift).into_sigmas(), cfg: CfgMode::Disabled })
    }

    pub fn heun(steps: Steps) -> AuthorResult<Self> {
        if steps == 0 {
            return Err(AuthorError::InvalidOp { op: "Sampler::heun".into(), detail: "steps must be >= 1".into() });
        }
        Ok(Self { kind: SamplerKind::Heun, sigmas: TimestepSchedule::linear(steps as usize).into_sigmas(), cfg: CfgMode::Disabled })
    }

    pub fn from_sigmas(kind: SamplerKind, sigmas: Vec<f64>) -> AuthorResult<Self> {
        if sigmas.len() < 2 || sigmas.iter().any(|s| !s.is_finite()) {
            return Err(AuthorError::InvalidOp { op: "Sampler::from_sigmas".into(), detail: "sigmas must have >= 2 finite values".into() });
        }
        Ok(Self { kind, sigmas, cfg: CfgMode::Disabled })
    }

    #[inline] pub fn with_cfg(mut self, cfg: CfgMode) -> Self { self.cfg = cfg; self }

    pub fn with_denoise(mut self, denoise: f64) -> AuthorResult<Self> {
        self.sigmas = truncate_schedule_for_denoise(&self.sigmas, denoise)?;
        Ok(self)
    }

    #[inline] pub fn kind(&self) -> SamplerKind { self.kind }
    #[inline] pub fn sigmas(&self) -> &[f64] { &self.sigmas }
    #[inline] pub fn cfg(&self) -> CfgMode { self.cfg }
    #[inline] pub fn num_steps(&self) -> usize { self.sigmas.len().saturating_sub(1) }

    /// Iterate step metadata for extensible `for step in sampler.steps()` loops over [`Request::advance`].
    pub fn steps(&self) -> Vec<StepInfo> {
        let total = self.num_steps();
        (0..total)
            .map(|index| StepInfo { index, total, sigma: self.sigmas[index], sigma_next: self.sigmas[index + 1], branch: SamplerBranch::Primary })
            .collect()
    }

    /// Pure on-device FlowMatch Euler step `latent + (sigma_next - sigma) * pred` recorded into `net`.
    pub fn step_op<'g>(&self, net: &Net<'g>, latent: Value<'g>, pred: Value<'g>, step: StepInfo) -> AuthorResult<Value<'g>> {
        let delta = net.scale(pred, step.dt() as f32)?;
        net.add(latent, delta)
    }

    /// Pure on-device Heun trapezoid corrector `latent + 0.5 * dt * (pred_1 + pred_2)` recorded into `net`.
    pub fn heun_correct_op<'g>(&self, net: &Net<'g>, latent: Value<'g>, pred_1: Value<'g>, pred_2: Value<'g>, step: StepInfo) -> AuthorResult<Value<'g>> {
        let sum = net.add(pred_1, pred_2)?;
        let delta = net.scale(sum, (0.5 * step.dt()) as f32)?;
        net.add(latent, delta)
    }

    /// Pure on-device CFG blend `v_uncond + scale * (v_cond - v_uncond)` recorded into `net`.
    pub fn cfg_blend_op<'g>(&self, net: &Net<'g>, v_cond: Value<'g>, v_uncond: Value<'g>, scale: f32) -> AuthorResult<Value<'g>> {
        let diff = net.subtract(v_cond, v_uncond)?;
        let scaled = net.scale(diff, scale)?;
        net.add(v_uncond, scaled)
    }
}

/// Typed operation constant emitted by `#[entrypoint]` (`cr-434` §3 & §8).
pub struct Operation<I, O> {
    package: &'static str,
    name: &'static str,
    _sig: PhantomData<fn(I) -> O>,
}

impl<I, O> Operation<I, O> {
    #[inline] pub const fn new(package: &'static str, name: &'static str) -> Self { Self { package, name, _sig: PhantomData } }
    #[inline] pub const fn package(self) -> &'static str { self.package }
    #[inline] pub const fn name(self) -> &'static str { self.name }
    #[inline] pub fn id(self) -> OperationId { OperationId::new(self.package, self.name) }
}

impl<I, O> Clone for Operation<I, O> { #[inline] fn clone(&self) -> Self { *self } }
impl<I, O> Copy for Operation<I, O> {}
impl<I, O> PartialEq for Operation<I, O> { #[inline] fn eq(&self, o: &Self) -> bool { self.package == o.package && self.name == o.name } }
impl<I, O> Eq for Operation<I, O> {}
impl<I, O> Hash for Operation<I, O> { fn hash<H: Hasher>(&self, s: &mut H) { self.package.hash(s); self.name.hash(s); } }
impl<I, O> fmt::Debug for Operation<I, O> { fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { write!(f, "Operation({}::{})", self.package, self.name) } }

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
    pub const fn new(package: &'static str, name: &'static str, input_type: &'static str, output_type: &'static str) -> Self {
        Self { package, name, input_type, output_type }
    }
}

/// Eagerly submitted, single-consumer child handle tied to parent request `'r` (`cr-434` §8).
#[must_use = "child operations must be awaited or explicitly cancelled"]
pub struct Child<'r, O> {
    child_id: u64,
    cancel: Arc<AtomicBool>,
    fut: Option<ChildFuture<'r, O>>,
    _brand: Brand<'r>,
}

impl<'r, O> Child<'r, O> {
    #[inline] pub fn id(&self) -> u64 { self.child_id }
    /// Cancel only this child subtree (idempotent; never cancels parent or siblings).
    #[inline] pub fn cancel(&self) { self.cancel.store(true, Ordering::Release); }
    #[inline] pub fn is_cancelled(&self) -> bool { self.cancel.load(Ordering::Acquire) }
}

impl<'r, O: 'r> IntoFuture for Child<'r, O> {
    type Output = AuthorResult<O>;
    type IntoFuture = ChildFuture<'r, O>;

    fn into_future(mut self) -> Self::IntoFuture {
        self.fut.take().unwrap_or_else(|| Box::pin(async { Err(AuthorError::Cancelled) }))
    }
}

impl<O> Drop for Child<'_, O> {
    fn drop(&mut self) {
        if self.fut.is_some() {
            self.cancel.store(true, Ordering::Release);
        }
    }
}

struct ChildSlot<'r, O> {
    cancel: Arc<AtomicBool>,
    fut: ChildFuture<'r, O>,
}

/// Stable-slot collection of same-output child handles supporting out-of-order completion (`cr-434` §8).
pub struct Children<'r, O> {
    slots: Vec<Option<ChildSlot<'r, O>>>,
}

impl<'r, O: 'r> Children<'r, O> {
    pub fn new() -> Self { Self { slots: Vec::new() } }
    #[inline] pub fn len(&self) -> usize { self.slots.len() }
    #[inline] pub fn is_empty(&self) -> bool { self.slots.is_empty() }
    #[inline] pub fn remaining(&self) -> usize { self.slots.iter().filter(|s| s.is_some()).count() }

    pub fn push(&mut self, mut child: Child<'r, O>) -> usize {
        let idx = self.slots.len();
        let fut = child.fut.take().unwrap_or_else(|| Box::pin(async { Err(AuthorError::Cancelled) }));
        self.slots.push(Some(ChildSlot { cancel: Arc::clone(&child.cancel), fut }));
        idx
    }

    pub fn cancel_slot(&mut self, slot: usize) {
        if let Some(entry) = self.slots.get_mut(slot).and_then(Option::take) {
            entry.cancel.store(true, Ordering::Release);
        }
    }

    pub fn cancel_all(&mut self) {
        for slot in &mut self.slots {
            if let Some(entry) = slot.take() {
                entry.cancel.store(true, Ordering::Release);
            }
        }
    }

    /// Yield the next completed `(slot, AuthorResult<O>)` in insertion-slot order, or `None` when drained.
    pub async fn next_completed(&mut self) -> Option<(usize, AuthorResult<O>)> {
        core::future::poll_fn(|cx| {
            let mut any_pending = false;
            for (idx, slot) in self.slots.iter_mut().enumerate() {
                if let Some(entry) = slot.as_mut() {
                    if let Poll::Ready(outcome) = entry.fut.as_mut().poll(cx) {
                        *slot = None;
                        return Poll::Ready(Some((idx, outcome)));
                    }
                    any_pending = true;
                }
            }
            if any_pending { Poll::Pending } else { Poll::Ready(None) }
        })
        .await
    }
}

impl<'r, O: 'r> Default for Children<'r, O> { fn default() -> Self { Self::new() } }

impl<'r, O: 'r, const N: usize> From<[Child<'r, O>; N]> for Children<'r, O> {
    fn from(items: [Child<'r, O>; N]) -> Self {
        let mut group = Self { slots: Vec::with_capacity(N) };
        for child in items { group.push(child); }
        group
    }
}

impl<'r, O: 'r> From<Vec<Child<'r, O>>> for Children<'r, O> {
    fn from(items: Vec<Child<'r, O>>) -> Self {
        let mut group = Self { slots: Vec::with_capacity(items.len()) };
        for child in items { group.push(child); }
        group
    }
}

impl<O> Drop for Children<'_, O> {
    fn drop(&mut self) {
        for slot in &mut self.slots {
            if let Some(entry) = slot.take() {
                entry.cancel.store(true, Ordering::Release);
            }
        }
    }
}

/// Host runtime seam backing [`Request<'r>`] (NEVER exported in `strassen::prelude`).
pub trait RequestHost {
    fn request_id(&self) -> u64;
    fn is_cancelled(&self) -> bool;
    fn default_weight_slot(&self) -> &str { WeightSlot::DEFAULT }
    fn weight_resolver(&self) -> &dyn WeightResolver;
    fn run_graph_handles(&mut self, graph: &OpGraph, input_handles: &[u64]) -> AuthorResult<Vec<HandleRecord>>;
    fn import_host_tensor(&mut self, tensor: HostTensor) -> AuthorResult<HandleRecord>;
    fn readback_handle(&mut self, handle_id: u64) -> AuthorResult<HostTensor>;
    fn create_noise(&mut self, seed: u64, desc: TensorDesc) -> AuthorResult<HandleRecord>;
    fn create_scalar_f32(&mut self, value: f32) -> AuthorResult<HandleRecord>;
    fn create_state(&mut self, initial_handle: u64) -> AuthorResult<(u64, u64, TensorDesc)>;
    fn state_handle(&self, state_id: u64, expected_version: u64) -> AuthorResult<u64>;
    fn commit_state(&mut self, state_id: u64, expected_version: u64, next_handle: u64) -> AuthorResult<u64>;
    fn apply_euler_step(&mut self, latent_handle: u64, pred_handle: u64, dt: f64) -> AuthorResult<HandleRecord>;
    fn apply_heun_correct(&mut self, latent_handle: u64, v1_handle: u64, v2_handle: u64, dt: f64) -> AuthorResult<HandleRecord>;
    fn apply_cfg_blend(&mut self, cond_handle: u64, uncond_handle: u64, scale: f64) -> AuthorResult<HandleRecord>;
    fn encode_text_hook(&mut self, _prompt: &Prompt) -> AuthorResult<HandleRecord> {
        Err(AuthorError::InvalidOp { op: "Request::encode_text".into(), detail: "no text encoder slot bound on host".into() })
    }
    fn encode_image_hook(&mut self, _image: &Image) -> AuthorResult<HandleRecord> {
        Err(AuthorError::InvalidOp { op: "Request::encode_image".into(), detail: "no image encoder slot bound on host".into() })
    }
    fn decode_image_hook(&mut self, _handle_id: u64) -> AuthorResult<Image> {
        Err(AuthorError::InvalidOp { op: "Request::decode_image".into(), detail: "no image decoder slot bound on host".into() })
    }
    fn spawn_erased(&mut self, op_pkg: &'static str, op_name: &'static str, _args: Box<dyn Any + Send>, _cancel: Arc<AtomicBool>) -> (u64, ErasedChildFuture) {
        (0, Box::pin(async move {
            Err(AuthorError::InvalidOp { op: format!("spawn({op_pkg}::{op_name})"), detail: "no child dispatcher bound on host".into() })
        }))
    }
    fn on_progress(&mut self, _step: usize, _total: usize, _message: &str) {}
    fn on_preview(&mut self, _label: &str, _bytes: &[u8]) -> AuthorResult<()> { Ok(()) }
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
    Request { host, request_id, _brand: PhantomData }
}

impl<'r> Request<'r> {
    #[inline]
    fn wrap_tensor(&self, (handle_id, backing_id, desc): HandleRecord) -> Tensor<'r> {
        Tensor { request_id: self.request_id, handle_id, backing_id, desc, _brand: PhantomData }
    }

    fn check_tensor(&self, op: &str, t: &Tensor<'r>) -> AuthorResult<()> {
        if t.request_id != self.request_id {
            return Err(AuthorError::InvalidOp { op: op.into(), detail: "tensor handle belongs to a different request".into() });
        }
        Ok(())
    }

    fn collect_checked<I: Bindings<'r>>(&self, op: &str, inputs: &I) -> AuthorResult<Vec<Tensor<'r>>> {
        let mut tensors = Vec::new();
        inputs.collect_tensors(&mut tensors);
        for t in &tensors { self.check_tensor(op, t)?; }
        Ok(tensors)
    }

    pub fn check_cancelled(&self) -> AuthorResult<()> {
        if self.host.is_cancelled() { Err(AuthorError::Cancelled) } else { Ok(()) }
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
        F: for<'g> FnOnce(&Net<'g>, I::Values<'g>) -> AuthorResult<Value<'g>>,
    {
        self.check_cancelled()?;
        let tensors = self.collect_checked("Request::compute", inputs)?;
        let names: Vec<String> = (0..tensors.len()).map(|i| format!("in_{i}")).collect();
        let descs: Vec<(&str, TensorDesc)> = names.iter().zip(&tensors).map(|(n, t)| (n.as_str(), t.desc.clone())).collect();
        let graph = Net::record_with_slot(self.host.default_weight_slot(), &descs, self.host.weight_resolver(), |net, vals| {
            let mut cursor = 0;
            let bound = inputs.bind_values(vals, &mut cursor);
            f(net, bound)
        })?;
        let handles: Vec<u64> = tensors.iter().map(|t| t.handle_id).collect();
        let outs = self.host.run_graph_handles(&graph, &handles)?;
        let first = outs.into_iter().next().ok_or_else(|| AuthorError::InvalidOp {
            op: "Request::compute".into(),
            detail: "recorded computation produced zero outputs".into(),
        })?;
        Ok(self.wrap_tensor(first))
    }

    pub async fn compute_many<I, F>(&mut self, inputs: &I, f: F) -> AuthorResult<Vec<Tensor<'r>>>
    where
        I: Bindings<'r>,
        F: for<'g> FnOnce(&Net<'g>, I::Values<'g>) -> AuthorResult<Vec<Value<'g>>>,
    {
        self.check_cancelled()?;
        let tensors = self.collect_checked("Request::compute_many", inputs)?;
        let names: Vec<String> = (0..tensors.len()).map(|i| format!("in_{i}")).collect();
        let descs: Vec<(&str, TensorDesc)> = names.iter().zip(&tensors).map(|(n, t)| (n.as_str(), t.desc.clone())).collect();
        let graph = Net::record_multi_with_slot(self.host.default_weight_slot(), &descs, self.host.weight_resolver(), |net, vals| {
            let mut cursor = 0;
            let bound = inputs.bind_values(vals, &mut cursor);
            f(net, bound)
        })?;
        let handles: Vec<u64> = tensors.iter().map(|t| t.handle_id).collect();
        let outs = self.host.run_graph_handles(&graph, &handles)?;
        Ok(outs.into_iter().map(|rec| self.wrap_tensor(rec)).collect())
    }

    pub async fn state(&mut self, initial: Tensor<'r>) -> AuthorResult<State<'r>> {
        self.check_cancelled()?;
        self.check_tensor("Request::state", &initial)?;
        let (state_id, version, desc) = self.host.create_state(initial.handle_id)?;
        Ok(State { request_id: self.request_id, state_id, version, desc, _brand: PhantomData })
    }

    /// Transactionally advance `state`: any recording, schema, or execution error leaves `state` at
    /// its prior committed version (`cr-434` §7).
    pub async fn advance<I, F>(&mut self, state: &mut State<'r>, inputs: &I, step: F) -> AuthorResult<Tensor<'r>>
    where
        I: Bindings<'r>,
        F: for<'g> FnOnce(&Net<'g>, Value<'g>, I::Values<'g>) -> AuthorResult<(Value<'g>, Value<'g>)>,
    {
        self.check_cancelled()?;
        if state.request_id != self.request_id {
            return Err(AuthorError::InvalidOp { op: "Request::advance".into(), detail: "state handle belongs to a different request".into() });
        }
        let old_handle = self.host.state_handle(state.state_id, state.version)?;
        let tensors = self.collect_checked("Request::advance", inputs)?;
        let mut names = Vec::with_capacity(1 + tensors.len());
        names.push("state".to_owned());
        for i in 0..tensors.len() { names.push(format!("in_{i}")); }
        let mut descs = Vec::with_capacity(names.len());
        descs.push((names[0].as_str(), state.desc.clone()));
        for (i, t) in tensors.iter().enumerate() { descs.push((names[i + 1].as_str(), t.desc.clone())); }

        let graph = Net::record_multi_with_slot(self.host.default_weight_slot(), &descs, self.host.weight_resolver(), |net, vals| {
            let mut cursor = 1;
            let bound = inputs.bind_values(vals, &mut cursor);
            let (next_state, out) = step(net, vals[0], bound)?;
            Ok(vec![next_state, out])
        })?;
        let next_desc = graph.outputs.first().and_then(|id| graph.value_desc(*id)).ok_or_else(|| {
            AuthorError::InvalidOp { op: "Request::advance".into(), detail: "step produced no next state".into() }
        })?;
        if *next_desc != state.desc {
            return Err(AuthorError::InvalidShape {
                op: "Request::advance".into(),
                detail: format!("next state descriptor {next_desc:?} != committed state {:?}", state.desc),
            });
        }
        let mut handles = Vec::with_capacity(1 + tensors.len());
        handles.push(old_handle);
        handles.extend(tensors.iter().map(|t| t.handle_id));
        let outs = self.host.run_graph_handles(&graph, &handles)?;
        let new_version = self.host.commit_state(state.state_id, state.version, outs[0].0)?;
        state.version = new_version;
        Ok(self.wrap_tensor(outs[1].clone()))
    }

    /// Execute a denoising sampler loop (`FlowEuler` or `Heun`), keeping latent and conditioning
    /// handles inside the host without per-step host readbacks or per-step async task churn.
    pub async fn sample<I, F>(&mut self, initial: Tensor<'r>, sampler: Sampler, cond: &I, predict: F) -> AuthorResult<Tensor<'r>>
    where
        I: Bindings<'r>,
        F: for<'g> Fn(&Net<'g>, Value<'g>, Value<'g>, I::Values<'g>) -> AuthorResult<Value<'g>>,
    {
        self.sample_inner(initial, sampler, cond, None, predict)
    }

    /// Execute a denoising sampler loop with explicit unconditional conditioning for sequential CFG
    /// (guiding BOTH Heun slopes when `sampler.kind() == SamplerKind::Heun`, per `cr-434` §7).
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
        F: for<'g> Fn(&Net<'g>, Value<'g>, Value<'g>, I::Values<'g>) -> AuthorResult<Value<'g>>,
    {
        self.sample_inner(initial, sampler, cond, Some(uncond), predict)
    }

    fn record_predictor<I, F>(&self, latent_desc: &TensorDesc, cond: &I, cond_tensors: &[Tensor<'r>], predict: &F) -> AuthorResult<OpGraph>
    where
        I: Bindings<'r>,
        F: for<'g> Fn(&Net<'g>, Value<'g>, Value<'g>, I::Values<'g>) -> AuthorResult<Value<'g>>,
    {
        let mut names = Vec::with_capacity(2 + cond_tensors.len());
        names.push("x".to_owned());
        names.push("time".to_owned());
        for i in 0..cond_tensors.len() { names.push(format!("cond_{i}")); }
        let mut descs = Vec::with_capacity(names.len());
        descs.push((names[0].as_str(), latent_desc.clone()));
        descs.push((names[1].as_str(), TensorDesc::contiguous(vec![1], DType::F32)));
        for (i, t) in cond_tensors.iter().enumerate() { descs.push((names[i + 2].as_str(), t.desc.clone())); }
        let graph = Net::record_with_slot(self.host.default_weight_slot(), &descs, self.host.weight_resolver(), |net, vals| {
            let mut cursor = 2;
            let bound = cond.bind_values(vals, &mut cursor);
            predict(net, vals[0], vals[1], bound)
        })?;
        let out_desc = graph.outputs.first().and_then(|id| graph.value_desc(*id)).ok_or_else(|| {
            AuthorError::InvalidOp { op: "Request::sample".into(), detail: "predictor produced no output".into() }
        })?;
        if *out_desc != *latent_desc {
            return Err(AuthorError::InvalidShape {
                op: "Request::sample".into(),
                detail: format!("predictor output {out_desc:?} != latent {latent_desc:?}"),
            });
        }
        Ok(graph)
    }

    fn eval_guided_step(
        &mut self,
        cond_graph: &OpGraph,
        cond_handles: &[u64],
        cfg_pair: Option<(f64, &OpGraph, &[u64])>,
        x_handle: u64,
        sigma: f64,
    ) -> AuthorResult<u64> {
        let t_rec = self.host.create_scalar_f32(sigma as f32)?;
        let mut in_c = Vec::with_capacity(2 + cond_handles.len());
        in_c.push(x_handle);
        in_c.push(t_rec.0);
        in_c.extend_from_slice(cond_handles);
        let v_c = self.host.run_graph_handles(cond_graph, &in_c)?[0].0;
        if let Some((scale, u_graph, u_handles)) = cfg_pair {
            let mut in_u = Vec::with_capacity(2 + u_handles.len());
            in_u.push(x_handle);
            in_u.push(t_rec.0);
            in_u.extend_from_slice(u_handles);
            let v_u = self.host.run_graph_handles(u_graph, &in_u)?[0].0;
            Ok(self.host.apply_cfg_blend(v_c, v_u, scale)?.0)
        } else {
            Ok(v_c)
        }
    }

    fn sample_inner<I, F>(
        &mut self,
        initial: Tensor<'r>,
        sampler: Sampler,
        cond: &I,
        uncond: Option<&I>,
        predict: F,
    ) -> AuthorResult<Tensor<'r>>
    where
        I: Bindings<'r>,
        F: for<'g> Fn(&Net<'g>, Value<'g>, Value<'g>, I::Values<'g>) -> AuthorResult<Value<'g>>,
    {
        self.check_cancelled()?;
        self.check_tensor("Request::sample", &initial)?;
        if sampler.num_steps() == 0 {
            return Err(AuthorError::InvalidOp { op: "Request::sample".into(), detail: "sampler has 0 steps".into() });
        }
        let cond_tensors = self.collect_checked("Request::sample", cond)?;
        let cond_graph = self.record_predictor(&initial.desc, cond, &cond_tensors, &predict)?;
        let cond_handles: Vec<u64> = cond_tensors.iter().map(|t| t.handle_id).collect();

        let cfg_pair = match (sampler.cfg(), uncond) {
            (CfgMode::Sequential { guidance_scale }, Some(u)) => {
                let u_tensors = self.collect_checked("Request::sample_cfg", u)?;
                let same_descs = u_tensors.len() == cond_tensors.len()
                    && u_tensors.iter().zip(&cond_tensors).all(|(a, b)| a.desc == b.desc);
                let u_graph = if same_descs {
                    cond_graph.clone()
                } else {
                    self.record_predictor(&initial.desc, u, &u_tensors, &predict)?
                };
                let u_handles: Vec<u64> = u_tensors.iter().map(|t| t.handle_id).collect();
                Some((f64::from(guidance_scale), u_graph, u_handles))
            }
            (CfgMode::Sequential { .. }, None) => {
                return Err(AuthorError::InvalidOp {
                    op: "Request::sample".into(),
                    detail: "CfgMode::Sequential requires Request::sample_cfg with unconditional bindings".into(),
                });
            }
            (CfgMode::Disabled, _) => None,
        };

        let mut cur = (initial.handle_id, initial.backing_id, initial.desc.clone());
        for step in sampler.steps() {
            self.check_cancelled()?;
            self.host.on_progress(step.index, step.total, "sampling");
            let cfg_ref = cfg_pair.as_ref().map(|(s, g, h)| (*s, g, h.as_slice()));
            let v1 = self.eval_guided_step(&cond_graph, &cond_handles, cfg_ref, cur.0, step.sigma)?;
            cur = match sampler.kind() {
                SamplerKind::FlowEuler => self.host.apply_euler_step(cur.0, v1, step.dt())?,
                SamplerKind::Heun => {
                    if step.sigma_next.abs() <= 1e-12 {
                        self.host.apply_euler_step(cur.0, v1, step.dt())?
                    } else {
                        let x_euler = self.host.apply_euler_step(cur.0, v1, step.dt())?;
                        let v2 = self.eval_guided_step(&cond_graph, &cond_handles, cfg_ref, x_euler.0, step.sigma_next)?;
                        self.host.apply_heun_correct(cur.0, v1, v2, step.dt())?
                    }
                }
            };
        }
        Ok(self.wrap_tensor(cur))
    }

    /// Eagerly submit a typed child operation (`cr-434` §8). Never accepts closures or `Tensor<'r>`.
    pub fn spawn<I: 'static + Send, O: 'static + Send>(&mut self, op: Operation<I, O>, args: I) -> Child<'r, O> {
        let child_cancel = Arc::new(AtomicBool::new(false));
        let (child_id, raw_fut) = self.host.spawn_erased(op.package(), op.name(), Box::new(args), Arc::clone(&child_cancel));
        let cancel_chk = Arc::clone(&child_cancel);
        let fut: ChildFuture<'r, O> = Box::pin(async move {
            if cancel_chk.load(Ordering::Acquire) { return Err(AuthorError::Cancelled); }
            let boxed = raw_fut.await?;
            if cancel_chk.load(Ordering::Acquire) { return Err(AuthorError::Cancelled); }
            boxed.downcast::<O>().map(|v| *v).map_err(|_| AuthorError::InvalidOp {
                op: format!("spawn({}::{})", op.package(), op.name()),
                detail: format!("child output type mismatch (expected {})", core::any::type_name::<O>()),
            })
        });
        Child { child_id, cancel: child_cancel, fut: Some(fut), _brand: PhantomData }
    }
}

type TextEncoderFn<'a> = Box<dyn FnMut(&Prompt) -> AuthorResult<HostTensor> + 'a>;
type ImageEncoderFn<'a> = Box<dyn FnMut(&Image) -> AuthorResult<HostTensor> + 'a>;
type ImageDecoderFn<'a> = Box<dyn FnMut(&HostTensor) -> AuthorResult<Image> + 'a>;
type ChildSpawnerFn<'a> = Box<dyn FnMut(&'static str, &'static str, Box<dyn Any + Send>, Arc<AtomicBool>) -> ErasedChildFuture + 'a>;

struct StateRecord {
    version: u64,
    handle_id: u64,
    desc: TensorDesc,
}

/// Host-side [`RequestHost`] backed by one worker-owned [`AuthorSession`] (zero duplicate caches).
pub struct SessionRequestHost<'a> {
    session: &'a mut AuthorSession,
    resolver: Option<&'a dyn WeightResolver>,
    empty_resolver: MemoryWeightResolver,
    default_slot: String,
    next_id: u64,
    backings: HashMap<u64, (TensorDesc, Arc<[u8]>)>,
    handles: HashMap<u64, u64>,
    states: HashMap<u64, StateRecord>,
    text_encoder: Option<TextEncoderFn<'a>>,
    image_encoder: Option<ImageEncoderFn<'a>>,
    image_decoder: Option<ImageDecoderFn<'a>>,
    spawner: Option<ChildSpawnerFn<'a>>,
}

impl<'a> SessionRequestHost<'a> {
    pub fn new(session: &'a mut AuthorSession) -> Self {
        Self {
            session,
            resolver: None,
            empty_resolver: MemoryWeightResolver::new(),
            default_slot: WeightSlot::DEFAULT.to_owned(),
            next_id: 1,
            backings: HashMap::new(),
            handles: HashMap::new(),
            states: HashMap::new(),
            text_encoder: None,
            image_encoder: None,
            image_decoder: None,
            spawner: None,
        }
    }

    pub fn with_resolver(mut self, resolver: &'a dyn WeightResolver) -> Self { self.resolver = Some(resolver); self }
    pub fn with_default_slot(mut self, slot: impl Into<String>) -> Self { self.default_slot = slot.into(); self }
    pub fn with_text_encoder<F>(mut self, f: F) -> Self where F: FnMut(&Prompt) -> AuthorResult<HostTensor> + 'a { self.text_encoder = Some(Box::new(f)); self }
    pub fn with_image_encoder<F>(mut self, f: F) -> Self where F: FnMut(&Image) -> AuthorResult<HostTensor> + 'a { self.image_encoder = Some(Box::new(f)); self }
    pub fn with_image_decoder<F>(mut self, f: F) -> Self where F: FnMut(&HostTensor) -> AuthorResult<Image> + 'a { self.image_decoder = Some(Box::new(f)); self }
    pub fn with_spawner<F>(mut self, f: F) -> Self where F: FnMut(&'static str, &'static str, Box<dyn Any + Send>, Arc<AtomicBool>) -> ErasedChildFuture + 'a { self.spawner = Some(Box::new(f)); self }

    fn alloc_id(&mut self) -> u64 { let id = self.next_id; self.next_id = self.next_id.saturating_add(1); id }

    fn insert_backing(&mut self, desc: TensorDesc, bytes: Vec<u8>) -> HandleRecord {
        let backing_id = self.alloc_id();
        let handle_id = self.alloc_id();
        self.backings.insert(backing_id, (desc.clone(), Arc::from(bytes)));
        self.handles.insert(handle_id, backing_id);
        (handle_id, backing_id, desc)
    }

    fn lookup(&self, op: &str, handle_id: u64) -> AuthorResult<&(TensorDesc, Arc<[u8]>)> {
        let backing_id = self.handles.get(&handle_id).copied().ok_or_else(|| AuthorError::InvalidOp {
            op: op.into(),
            detail: format!("unknown or expired tensor handle {handle_id}"),
        })?;
        self.backings.get(&backing_id).ok_or_else(|| AuthorError::InvalidOp {
            op: op.into(),
            detail: format!("missing backing {backing_id} for handle {handle_id}"),
        })
    }
}

impl RequestHost for SessionRequestHost<'_> {
    fn request_id(&self) -> u64 { self.session.request_spec().request_id }
    fn is_cancelled(&self) -> bool { self.session.request_spec().cancel.load(Ordering::Acquire) }
    fn default_weight_slot(&self) -> &str { &self.default_slot }

    fn weight_resolver(&self) -> &dyn WeightResolver {
        if let Some(r) = self.resolver {
            r
        } else if let Some(store) = self.session.weights() {
            store.as_ref()
        } else {
            &self.empty_resolver
        }
    }

    fn run_graph_handles(&mut self, graph: &OpGraph, input_handles: &[u64]) -> AuthorResult<Vec<HandleRecord>> {
        if input_handles.len() != graph.inputs.len() {
            return Err(AuthorError::InvalidOp {
                op: "SessionRequestHost::run_graph_handles".into(),
                detail: format!("expected {} inputs, got {}", graph.inputs.len(), input_handles.len()),
            });
        }
        let mut input_map = BTreeMap::new();
        for (&val_id, &hid) in graph.inputs.iter().zip(input_handles) {
            let (_, bytes) = self.lookup("run_graph_handles", hid)?;
            input_map.insert(val_id, bytes.to_vec());
        }
        let (exec_out, _) = self.session.execute_graph(graph, &input_map)?;
        // Allocate ONE physical backing per unique ValId so repeated outputs `[y, y]` alias cleanly.
        let mut val_backings: HashMap<ValId, (u64, TensorDesc)> = HashMap::new();
        let mut results = Vec::with_capacity(graph.outputs.len());
        for &out_id in &graph.outputs {
            let (backing_id, desc) = if let Some(existing) = val_backings.get(&out_id) {
                existing.clone()
            } else {
                let desc = graph.value_desc(out_id).ok_or_else(|| AuthorError::InvalidOp {
                    op: "run_graph_handles".into(),
                    detail: format!("missing desc for output {out_id}"),
                })?.clone();
                let raw = exec_out.outputs.get(&out_id).ok_or_else(|| AuthorError::InvalidOp {
                    op: "run_graph_handles".into(),
                    detail: format!("missing output bytes for {out_id}"),
                })?.clone();
                let backing_id = self.alloc_id();
                self.backings.insert(backing_id, (desc.clone(), Arc::from(raw)));
                val_backings.insert(out_id, (backing_id, desc.clone()));
                (backing_id, desc)
            };
            let handle_id = self.alloc_id();
            self.handles.insert(handle_id, backing_id);
            results.push((handle_id, backing_id, desc));
        }
        Ok(results)
    }

    fn import_host_tensor(&mut self, tensor: HostTensor) -> AuthorResult<HandleRecord> {
        let desc = tensor.desc().clone();
        Ok(self.insert_backing(desc, tensor.into_bytes()))
    }

    fn readback_handle(&mut self, handle_id: u64) -> AuthorResult<HostTensor> {
        let (desc, bytes) = self.lookup("readback", handle_id)?;
        HostTensor::from_raw(desc.clone(), bytes.to_vec())
    }

    fn create_noise(&mut self, seed: u64, desc: TensorDesc) -> AuthorResult<HandleRecord> {
        let numel = desc.numel()?;
        let vals = TorchCpuRng::manual_seed(seed).randn_f32(numel);
        let bytes = encode_f32_slice(&vals, desc.dtype)?;
        Ok(self.insert_backing(desc, bytes))
    }

    fn create_scalar_f32(&mut self, value: f32) -> AuthorResult<HandleRecord> {
        let desc = TensorDesc::contiguous(vec![1], DType::F32);
        Ok(self.insert_backing(desc, value.to_le_bytes().to_vec()))
    }

    fn create_state(&mut self, initial_handle: u64) -> AuthorResult<(u64, u64, TensorDesc)> {
        let desc = self.lookup("create_state", initial_handle)?.0.clone();
        let state_id = self.alloc_id();
        self.states.insert(state_id, StateRecord { version: 0, handle_id: initial_handle, desc: desc.clone() });
        Ok((state_id, 0, desc))
    }

    fn state_handle(&self, state_id: u64, expected_version: u64) -> AuthorResult<u64> {
        let rec = self.states.get(&state_id).ok_or_else(|| AuthorError::InvalidOp {
            op: "state_handle".into(),
            detail: format!("unknown state {state_id}"),
        })?;
        if rec.version != expected_version {
            return Err(AuthorError::InvalidOp {
                op: "state_handle".into(),
                detail: format!("stale state version {expected_version} != current {}", rec.version),
            });
        }
        Ok(rec.handle_id)
    }

    fn commit_state(&mut self, state_id: u64, expected_version: u64, next_handle: u64) -> AuthorResult<u64> {
        let next_desc = self.lookup("commit_state", next_handle)?.0.clone();
        let rec = self.states.get_mut(&state_id).ok_or_else(|| AuthorError::InvalidOp {
            op: "commit_state".into(),
            detail: format!("unknown state {state_id}"),
        })?;
        if rec.version != expected_version {
            return Err(AuthorError::InvalidOp {
                op: "commit_state".into(),
                detail: format!("stale state version {expected_version} != current {}", rec.version),
            });
        }
        if next_desc != rec.desc {
            return Err(AuthorError::InvalidShape {
                op: "commit_state".into(),
                detail: format!("next state {next_desc:?} != committed {:?}", rec.desc),
            });
        }
        rec.version = rec.version.saturating_add(1);
        rec.handle_id = next_handle;
        Ok(rec.version)
    }

    fn apply_euler_step(&mut self, latent_handle: u64, pred_handle: u64, dt: f64) -> AuthorResult<HandleRecord> {
        let (desc, x_bytes) = self.lookup("apply_euler_step", latent_handle)?;
        let (p_desc, p_bytes) = self.lookup("apply_euler_step", pred_handle)?;
        let (desc, x, p) = (desc.clone(), decode_f32_slice(x_bytes, desc.dtype)?, decode_f32_slice(p_bytes, p_desc.dtype)?);
        let next: Vec<f32> = x.iter().zip(&p).map(|(&xv, &pv)| (f64::from(xv) + dt * f64::from(pv)) as f32).collect();
        let bytes = encode_f32_slice(&next, desc.dtype)?;
        Ok(self.insert_backing(desc, bytes))
    }

    fn apply_heun_correct(&mut self, latent_handle: u64, v1_handle: u64, v2_handle: u64, dt: f64) -> AuthorResult<HandleRecord> {
        let (desc, x_bytes) = self.lookup("apply_heun_correct", latent_handle)?;
        let (d1, b1) = self.lookup("apply_heun_correct", v1_handle)?;
        let (d2, b2) = self.lookup("apply_heun_correct", v2_handle)?;
        let (desc, x, v1, v2) = (desc.clone(), decode_f32_slice(x_bytes, desc.dtype)?, decode_f32_slice(b1, d1.dtype)?, decode_f32_slice(b2, d2.dtype)?);
        let half_dt = 0.5 * dt;
        let next: Vec<f32> = x.iter().zip(&v1).zip(&v2)
            .map(|((&xv, &a), &b)| (f64::from(xv) + half_dt * (f64::from(a) + f64::from(b))) as f32)
            .collect();
        let bytes = encode_f32_slice(&next, desc.dtype)?;
        Ok(self.insert_backing(desc, bytes))
    }

    fn apply_cfg_blend(&mut self, cond_handle: u64, uncond_handle: u64, scale: f64) -> AuthorResult<HandleRecord> {
        let (desc, c_bytes) = self.lookup("apply_cfg_blend", cond_handle)?;
        let (u_desc, u_bytes) = self.lookup("apply_cfg_blend", uncond_handle)?;
        let (desc, c, u) = (desc.clone(), decode_f32_slice(c_bytes, desc.dtype)?, decode_f32_slice(u_bytes, u_desc.dtype)?);
        let out: Vec<f32> = c.iter().zip(&u)
            .map(|(&cv, &uv)| (f64::from(uv) + scale * (f64::from(cv) - f64::from(uv))) as f32)
            .collect();
        let bytes = encode_f32_slice(&out, desc.dtype)?;
        Ok(self.insert_backing(desc, bytes))
    }

    fn encode_text_hook(&mut self, prompt: &Prompt) -> AuthorResult<HandleRecord> {
        let f = self.text_encoder.as_mut().ok_or_else(|| AuthorError::InvalidOp {
            op: "Request::encode_text".into(),
            detail: "no text encoder slot bound on SessionRequestHost".into(),
        })?;
        let tensor = f(prompt)?;
        self.import_host_tensor(tensor)
    }

    fn encode_image_hook(&mut self, image: &Image) -> AuthorResult<HandleRecord> {
        let f = self.image_encoder.as_mut().ok_or_else(|| AuthorError::InvalidOp {
            op: "Request::encode_image".into(),
            detail: "no image encoder slot bound on SessionRequestHost".into(),
        })?;
        let tensor = f(image)?;
        self.import_host_tensor(tensor)
    }

    fn decode_image_hook(&mut self, handle_id: u64) -> AuthorResult<Image> {
        let tensor = self.readback_handle(handle_id)?;
        let f = self.image_decoder.as_mut().ok_or_else(|| AuthorError::InvalidOp {
            op: "Request::decode_image".into(),
            detail: "no image decoder slot bound on SessionRequestHost".into(),
        })?;
        f(&tensor)
    }

    fn spawn_erased(&mut self, op_pkg: &'static str, op_name: &'static str, args: Box<dyn Any + Send>, cancel: Arc<AtomicBool>) -> (u64, ErasedChildFuture) {
        if self.is_cancelled() {
            cancel.store(true, Ordering::Release);
            return (0, Box::pin(async { Err(AuthorError::Cancelled) }));
        }
        let child_id = self.session.next_child_id();
        let fut = match self.spawner.as_mut() {
            Some(spawner) => spawner(op_pkg, op_name, args, cancel),
            None => Box::pin(async move {
                Err(AuthorError::InvalidOp {
                    op: format!("spawn({op_pkg}::{op_name})"),
                    detail: "no child dispatcher bound on SessionRequestHost".into(),
                })
            }),
        };
        (child_id, fut)
    }
}
