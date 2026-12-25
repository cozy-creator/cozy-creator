//! Dual-target Rust workflow SDK for Cozy Creator (`cr-405`).
//!
//! A workflow can run natively over HTTP/2 against Calcifer or as a WebAssembly
//! component on Engine. The sandbox provides the Cozy workflow interface in
//! `crates/cozy-wasm-host/wit/cozy.wit`. It has no WASI imports. For example,
//! build a core module and wrap it with the component metadata emitted by
//! the SDK. From the workspace root with wasm-tools installed,
//!
//! ```sh
//! rustup target add wasm32-unknown-unknown
//! cargo build --locked -p cast-video-workflow --target wasm32-unknown-unknown
//! wasm-tools component new target/wasm32-unknown-unknown/debug/cast_video_workflow.wasm -o cast-video.wasm
//! ```
//!
//! See `examples/cast-video-workflow/README.md` for inputs and a preview invocation.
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
