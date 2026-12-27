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

use std::cell::RefCell;
use std::marker::PhantomData;
use std::rc::Rc;
use std::sync::atomic::AtomicU64;

use serde::{Deserialize, Serialize};

use crate::author::registry::OperationDescriptor;
use crate::exec::graph::TensorDesc;

mod bindings;
mod distributed;
mod host;
mod request;
mod sample;
mod session_host;
mod state;
#[cfg(test)]
mod tests;

pub use bindings::{Bindings, Conditioning, StateBindings};
#[doc(hidden)]
pub use bindings::__bindings_private;
pub use distributed::{Distributed, DistributedPlan, DistributedRun, LeaderPrep};
pub use host::{
    AttentionPolicyRequest, LaneState, LlmLogitFilter, MemoryPhase, MemorySnapshot, RoomBeside,
    SampleOutcome, UlyssesTransport, YieldCheck,
};
pub(crate) use host::RequestHost;
pub use request::{Request, RequestPool, Reusable, with_request, with_request_pool};
pub use session_host::SessionRequestHost;
pub use state::{State, Tensor};
pub(crate) use state::{lineage_for_host_tensor, lineage_for_llm_encoded};

#[cfg(test)]
#[allow(unused_imports)]
use crate::author::child::CancelToken;
#[cfg(test)]
#[allow(unused_imports)]
use crate::author::host_tensor::HostTensor;
#[cfg(test)]
#[allow(unused_imports)]
use crate::author::needs::SlotConfig;
#[cfg(test)]
#[allow(unused_imports)]
use crate::author::net::{AuthorError, AuthorResult, MemoryWeightResolver, Value};
#[cfg(test)]
#[allow(unused_imports)]
use crate::author::ops::Ops;
#[cfg(test)]
#[allow(unused_imports)]
use crate::author::pending::block_on;
#[cfg(test)]
#[allow(unused_imports)]
use crate::author::sampler::{Guidance, Guided, Interval, Prediction, Sampler};
#[cfg(test)]
#[allow(unused_imports)]
use crate::author::session::AuthorSession;
#[cfg(test)]
#[allow(unused_imports)]
use crate::exec::graph::{DType, Layout, TensorDesc as _TestTensorDesc};
#[cfg(test)]
#[allow(unused_imports)]
use crate::exec::ulysses::{UlyssesRankConfig, UlyssesRowShardPlan};
#[cfg(test)]
#[allow(unused_imports)]
use serde::{Deserialize as _TestDeserialize, Serialize as _TestSerialize};
#[cfg(test)]
#[allow(unused_imports)]
use std::sync::atomic::{AtomicUsize, Ordering};
#[cfg(test)]
#[allow(unused_imports)]
use std::sync::{Arc, Mutex};
#[cfg(test)]
#[allow(unused_imports)]
use distributed::{decode_distributed_plan, encode_distributed_plan};

type Brand<'a> = PhantomData<fn(&'a ()) -> &'a ()>;

/// Interior-mutable request-scoped host handle shared between [`Request<'r>`], [`KvCache<'r>`],
/// and [`Generating<'r>`] so request-branded handles can interact with the host without holding a
/// Rust `&mut Request<'r>` borrow.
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
pub use crate::author::media::Image;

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
