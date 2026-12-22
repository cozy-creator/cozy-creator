//! Narrow `cr-434` model-author prelude (`strassen::prelude`).
//!
//! Ordinary model packages import `use strassen::prelude::*;` and NEVER touch `Engine`,
//! `CudaExecBackend`, `PlanLadder`, `HardwareBudget`, or raw CUDA/VMM internals.
//!
//! # Compile-Fail Author Boundary Proofs (`cr-434` §2, §6, §11; `22ad3025f:signatures.rs`)
//!
//! 1. `wrong_request` — cannot pass a [`Tensor`] from request `'b` into [`Request`] `'a`:
//! ```compile_fail
//! use strassen::prelude::*;
//! async fn bad<'a, 'b>(r: &mut Request<'a>, x: Tensor<'b>) -> Result<Image> {
//!     r.decode_image(&x).await
//! }
//! ```
//!
//! 2. `escaped_value` — recording-local [`Value`] cannot escape to `'static`:
//! ```compile_fail
//! use strassen::prelude::*;
//! fn bad<'g>(x: Value<'g>) -> Value<'static> { x }
//! ```
//!
//! 3. `foreign_value` — cannot mix [`Value`] from recording `'b` into [`Ops`] `'a`:
//! ```compile_fail
//! use strassen::prelude::*;
//! fn bad<'a, 'b>(ops: &Ops<'a>, x: Value<'b>) -> Result<Value<'a>> {
//!     ops.linear("bad", x, 1)
//! }
//! ```
//!
//! 4. `escaped_tensor` — request-local [`Tensor`] cannot escape to `'static`:
//! ```compile_fail
//! use strassen::prelude::*;
//! fn bad<'r>(x: Tensor<'r>) -> Tensor<'static> { x }
//! ```
//!
//! 5. `child_tensor` — cannot pass request-scoped [`Tensor`] into [`Request::spawn`]:
//! ```compile_fail
//! use strassen::prelude::*;
//! const UPSCALE: Operation<Image, Image> = Operation::new("test", "upscale");
//! fn bad<'r>(r: &mut Request<'r>, x: Tensor<'r>) {
//!     let _child = r.spawn(UPSCALE, x);
//! }
//! ```
//!
//! 6. `child_closure` — [`Request::spawn`] rejects arbitrary closures:
//! ```compile_fail
//! use strassen::prelude::*;
//! fn bad(r: &mut Request<'_>) {
//!     let _child = r.spawn(|_| (), ());
//! }
//! ```
//!
//! 7. `clone_state` — mutable versioned [`State`] is NOT `Clone`:
//! ```compile_fail
//! use strassen::prelude::*;
//! fn bad<'r>(s: State<'r>) -> State<'r> { s.clone() }
//! ```
//!
//! 8. `raw_backend` — [`Request`] exposes no mutable backend or device handles:
//! ```compile_fail
//! use strassen::prelude::*;
//! fn bad(r: &mut Request<'_>) { r.backend_mut(); }
//! ```
//!
//! 9. `record_spawn` — synchronous math recorder [`Ops`] cannot spawn child operations:
//! ```compile_fail
//! use strassen::prelude::*;
//! const GENERATE: Operation<(), Image> = Operation::new("test", "generate");
//! fn bad(ops: &Ops<'_>) {
//!     let _child = ops.spawn(GENERATE, ());
//! }
//! ```
//!
//! 10. `partial_step` — coupled `State<'r, (Tensor<'r>, Tensor<'r>)>` rejects partial transition:
//! ```compile_fail
//! use strassen::prelude::*;
//! async fn bad<'r>(req: &mut Request<'r>, a: Tensor<'r>, b: Tensor<'r>, c: Tensor<'r>) -> Result<()> {
//!     let mut s = req.state((a, b)).await?;
//!     req.advance(&mut s, &c, |_, (v, _), _| Ok(v)).await
//! }
//! ```
//!
//! 11. `borrowed_state` — [`Request::state`] rejects borrowed `&Tensor<'r>` (`cr-444` Spec #3, `API-REVISION` A5):
//! ```compile_fail
//! use strassen::prelude::*;
//! async fn bad<'r>(req: &mut Request<'r>, x: Tensor<'r>) -> Result<()> {
//!     let _s = req.state(&x).await?;
//!     Ok(())
//! }
//! ```

#![forbid(unsafe_code)]

pub use cozy_inputs_derive::{Bindings, ModelInputs, entrypoint};

pub use crate::author::child::{CancelToken, Child, Children, Operation};
pub use crate::author::facade::{
    Bindings, Canvas, Conditioning, EntrypointDescriptor, Image, IntoNoiseSpec, Pending, Prompt,
    Request, Seed, State, StateBindings, Steps, Tensor,
};
pub use crate::author::host_tensor::HostTensor;
pub use crate::author::net::{AuthorError, AuthorResult, Index, Ops, Value, WeightSlot};
pub use crate::author::rope::{NdRope, NdRopeTables, NtkByParts, RopeAxisSpec, RopeLayout};
pub use crate::author::sampler::{
    Branches, Grid, Guidance, Guided, Interval, NoiseKey, NoiseSpec, NoiseStream, Prediction,
    Preds, Rng, Sampler, SamplerKind, Step, StepInfo, Truncation,
};
pub use crate::exec::graph::{DType, GateMode, Layout, NormKind, TensorDesc};

/// Author-facing result alias matching [`Ops`] and [`Request`] (`cr-434`).
pub type Result<T> = AuthorResult<T>;
