//! Narrow `cr-434` model-author prelude (`strassen::prelude`).
//!
//! Ordinary model packages import `use strassen::prelude::*;` and NEVER touch `Engine`,
//! `CudaExecBackend`, `PlanLadder`, `HardwareBudget`, or raw CUDA/VMM internals.
//!
//! # Compile-Fail Author Boundary Proofs (`cr-434` §2, §6, §11; `signatures.rs`)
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
//! 3. `foreign_value` — cannot mix [`Value`] from recording `'b` into [`Net`] `'a`:
//! ```compile_fail
//! use strassen::prelude::*;
//! fn bad<'a, 'b>(net: &Net<'a>, x: Value<'b>) -> Result<Value<'a>> {
//!     net.linear("bad", x, 1)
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
//! 9. `record_spawn` — synchronous math recorder [`Net`] cannot spawn child operations:
//! ```compile_fail
//! use strassen::prelude::*;
//! const GENERATE: Operation<(), Image> = Operation::new("test", "generate");
//! fn bad(g: &Net<'_>) {
//!     let _child = g.spawn(GENERATE, ());
//! }
//! ```

#![forbid(unsafe_code)]

pub use cozy_inputs_derive::{ModelInputs, entrypoint};

pub use crate::author::facade::{
    Bindings, Canvas, Child, Children, EntrypointDescriptor, Image, IntoNoiseSpec, Operation,
    Prompt, Request, Sampler, SamplerBranch, SamplerKind, Seed, State, StepInfo, Steps, Tensor,
};
pub use crate::author::host_tensor::{HostTensor, NdRopeTables};
pub use crate::author::net::{AuthorError, AuthorResult, Net, Value, WeightSlot};
pub use crate::author::pipeline::CfgMode;
pub use crate::exec::graph::{DType, Layout, TensorDesc};

/// Author-facing result alias matching [`Net`] and [`Request`] (`cr-434`).
pub type Result<T> = AuthorResult<T>;
