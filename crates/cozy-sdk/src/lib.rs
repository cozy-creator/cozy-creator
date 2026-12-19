//! Dual-target Rust workflow SDK for Cozy Creator (`cr-405`).
//!
//! Write a workflow once against [`CozyCtx`] and run it either:
//! 1. **Natively** over HTTP/2 (`reqwest` + `tokio`) against Calcifer / Engine, OR
//! 2. **Sandboxed on Engine** compiled to `wasm32-wasip2` targeting `cozy:workflow@0.2.0`
//!    (`crates/cozy-wasm-host/wit/cozy.wit`) at 0ms hop latency.
//!
//! ## Host-Owned Lifecycle Invariant (`cr-405` / Codex #28)
//! [`ScopedArtifact`] RAII drop releases intermediate remote leases early on scope exit, `?`
//! error returns, and panic unwinds. The host (Engine / Calcifer) always owns final cleanup on
//! crashes, cancellations, timeouts, and Wasm traps.

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]

pub mod artifact;
pub mod ctx;
pub mod error;
#[path = "models.gen.rs"]
pub mod models;
#[cfg(not(target_arch = "wasm32"))]
pub mod native;
pub mod types;
#[cfg(target_arch = "wasm32")]
pub mod wasm;

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;

#[cfg(not(target_arch = "wasm32"))]
pub use artifact::ArtifactBackend;
pub use artifact::ScopedArtifact;
pub use ctx::{CallOutput, CozyCtx, LlmClient};
#[cfg(not(target_arch = "wasm32"))]
pub use ctx::{LaunchWorkflowOptions, WorkflowsClient};
pub use error::CozyError;
#[cfg(not(target_arch = "wasm32"))]
pub use native::ClientConfig;
pub use types::{
    ArtifactRef, CallSpec, LlmRequest, LlmResponse, LogLevel, MAX_WORKFLOW_WASM_BYTES, MediaInput,
    MediaOr, ModelRequest, PromptInput, PromptReference, RewriteRequest, RewriteResponse,
    STAGED_INPUT_PREFIX, WASM_MAGIC, WIT_MEDIA_CONTRACT, WIT_PLUGIN_CONTRACT,
    WIT_WORKFLOW_CONTRACT, WorkflowEvent, WorkflowEventKind, WorkflowList, WorkflowOutput,
    WorkflowRequest, WorkflowState, WorkflowStatus, normalize_target, parse_json_payload,
    parse_typed_json, validate_memo_key, validate_wasm_bytes,
};
