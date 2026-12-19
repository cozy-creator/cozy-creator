//! Shared wire contract for detached sandboxed `.wasm` workflows (`WORKFLOWS_V1`).
//!
//! Owner decision (2026-12-15): Cozy strictly supports two execution paths:
//! 1. Local scripts in any language talking to Cozy over HTTP/2, OR
//! 2. Compiled sandboxed `.wasm` binaries sent to a machine for detached execution.
//!
//! Raw `.py`/`.sh` host `exec` is never accepted on `/v1/workflows`.
use std::collections::BTreeMap;
use std::fmt;

use base64::Engine as _;
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};

/// Maximum permitted `.wasm` workflow binary size (32 MiB decoded).
pub const MAX_WORKFLOW_WASM_BYTES: usize = 32 * 1024 * 1024;
/// Standard WebAssembly binary magic header (`\0asm`).
pub const WASM_MAGIC: &[u8; 4] = b"\0asm";

/// Prefix for a file already uploaded to Calcifer. Calcifer transfers its bytes
/// to the selected machine and replaces the prefix with `artifact:` before launch.
pub const STAGED_INPUT_PREFIX: &str = "staged:";

/// Request body for `POST /v1/workflows` (Engine and Calcifer).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct WorkflowRequest {
    /// Optional caller-supplied workflow ID (`1..=128` ASCII `[A-Za-z0-9_-]`); server generates
    /// `wf-<uuid>` when empty.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub id: String,
    /// Optional human-readable label (for example `"upscale-pipeline.wasm"`).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub name: String,
    /// Standard base64-encoded `.wasm` component binary (must begin with `\0asm`, max 32 MiB).
    pub wasm_base64: String,
    /// Optional expected lowercase 64-hex SHA-256 of the decoded `.wasm` bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wasm_sha256: Option<String>,
    /// Named JSON parameters exposed to the guest via `run(params-json)` and `params-json()`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub params: BTreeMap<String, serde_json::Value>,
    /// Named input asset references or staged digests exposed via `get-input(name)` -> `option<artifact>`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub inputs: BTreeMap<String, String>,
    /// Optional wall-clock execution limit in seconds (clamped by Engine).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_s: Option<u64>,
    /// Optional target machine name (interpreted by Calcifer proxy; ignored by Engine directly).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub machine: Option<String>,
}

/// Lifecycle state of a detached `.wasm` workflow.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkflowStatus {
    #[default]
    Running,
    Succeeded,
    Failed,
    Canceled,
    #[serde(other)]
    Unknown,
}

impl WorkflowStatus {
    /// Canonical wire spelling of this status.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::Succeeded => "succeeded",
            Self::Failed => "failed",
            Self::Canceled => "canceled",
            Self::Unknown => "unknown",
        }
    }

    /// Whether the workflow has finished and will emit no further state transitions.
    pub fn is_terminal(self) -> bool {
        matches!(self, Self::Succeeded | Self::Failed | Self::Canceled)
    }
}

impl fmt::Display for WorkflowStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// One named output emitted by a workflow via `emit-output(name, artifact-ref)`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkflowOutput {
    pub name: String,
    pub artifact_ref: String,
}

/// Snapshot of a detached `.wasm` workflow (`POST /v1/workflows`, `GET /v1/workflows`,
/// `GET /v1/workflows/{id}`, `DELETE /v1/workflows/{id}`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct WorkflowState {
    pub id: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub name: String,
    pub status: WorkflowStatus,
    pub wasm_sha256: String,
    pub started_at_ms: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finished_at_ms: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_code: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_message: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub outputs: Vec<WorkflowOutput>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub child_runs: Vec<String>,
    #[serde(default)]
    pub fuel_consumed: u64,
    /// Target machine name annotated by Calcifer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub machine: Option<String>,
}

/// Response for `GET /v1/workflows`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct WorkflowList {
    #[serde(default)]
    pub workflows: Vec<WorkflowState>,
}

/// One RAM-only SSE event emitted by `GET /v1/workflows/{id}` (`Accept: text/event-stream`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WorkflowEvent {
    pub seq: u64,
    pub at_ms: i64,
    #[serde(flatten)]
    pub kind: WorkflowEventKind,
}

/// Event payload variants carried by [`WorkflowEvent`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum WorkflowEventKind {
    Status {
        state: WorkflowState,
    },
    Log {
        level: String,
        message: String,
    },
    Progress {
        stage: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        fraction: Option<f32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        detail: Option<String>,
    },
    Step {
        target: String,
        run_id: String,
        status: String,
    },
    Output {
        name: String,
        artifact_ref: String,
    },
    Done {
        state: WorkflowState,
    },
}

/// Validate raw `.wasm` binary bytes (size bounds, `\0asm` magic header, and optional SHA-256).
///
/// Explicitly rejects non-WebAssembly payloads such as raw `.py` or `.sh` scripts.
pub fn validate_wasm_workflow_bytes(
    bytes: &[u8],
    expected_sha256: Option<&str>,
) -> Result<String, (&'static str, String)> {
    if bytes.len() < 8 {
        return Err((
            "wasm_module_invalid",
            "workflow payload is smaller than the 8-byte WebAssembly header; only compiled .wasm modules are accepted".into(),
        ));
    }
    if bytes.len() > MAX_WORKFLOW_WASM_BYTES {
        return Err((
            "wasm_module_invalid",
            format!(
                "workflow .wasm size {} bytes exceeds {} MiB limit",
                bytes.len(),
                MAX_WORKFLOW_WASM_BYTES / (1024 * 1024)
            ),
        ));
    }
    if &bytes[..4] != WASM_MAGIC {
        return Err((
            "wasm_module_invalid",
            "missing WebAssembly magic header (\\0asm): only compiled sandboxed .wasm workflows are accepted (raw .py/.sh scripts are refused)".into(),
        ));
    }
    let actual = hex::encode(Sha256::digest(bytes));
    if let Some(expected) = expected_sha256 {
        let trimmed = expected.trim();
        let normalized = trimmed
            .strip_prefix("sha256:")
            .unwrap_or(trimmed)
            .to_ascii_lowercase();
        if normalized.len() != 64 || !normalized.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err((
                "wasm_module_invalid",
                format!("invalid expected wasm_sha256 digest: {expected:?}"),
            ));
        }
        if actual != normalized {
            return Err((
                "wasm_sha256_mismatch",
                format!("workflow .wasm SHA-256 mismatch: expected {normalized}, got {actual}"),
            ));
        }
    }
    Ok(actual)
}

/// Decode base64 `.wasm` bytes from a [`WorkflowRequest`] and validate magic, size, and SHA-256.
pub fn decode_workflow_wasm(
    wasm_base64: &str,
    expected_sha256: Option<&str>,
) -> Result<(Vec<u8>, String), (&'static str, String)> {
    let trimmed = wasm_base64.trim();
    if trimmed.is_empty() {
        return Err((
            "wasm_module_invalid",
            "wasm_base64 must not be empty; only compiled .wasm workflows are accepted".into(),
        ));
    }
    // Reject absurdly oversized base64 strings before allocating the decoded buffer.
    let max_b64_len = MAX_WORKFLOW_WASM_BYTES / 3 * 4 + 16;
    if trimmed.len() > max_b64_len {
        return Err((
            "wasm_module_invalid",
            format!(
                "encoded wasm_base64 exceeds {} MiB decoded limit",
                MAX_WORKFLOW_WASM_BYTES / (1024 * 1024)
            ),
        ));
    }
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(trimmed)
        .map_err(|e| {
            (
                "wasm_module_invalid",
                format!("invalid wasm_base64 encoding: {e}"),
            )
        })?;
    let sha256 = validate_wasm_workflow_bytes(&bytes, expected_sha256)?;
    Ok((bytes, sha256))
}

/// Validate a caller-supplied workflow ID (`1..=128` ASCII `[A-Za-z0-9_-]`).
pub fn validate_workflow_id(id: &str) -> Result<(), (&'static str, String)> {
    if id.is_empty() || id.len() > 128 {
        return Err((
            "invalid_workflow_id",
            "workflow id must be 1..=128 ASCII characters".into(),
        ));
    }
    if !id
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
    {
        return Err((
            "invalid_workflow_id",
            format!("workflow id {id:?} may contain only ASCII letters, digits, '-' and '_'"),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_raw_python_and_shell_scripts_and_accepts_wasm_magic() {
        let py = b"#!/usr/bin/env python3\nprint('hello')\n";
        let (code, msg) = validate_wasm_workflow_bytes(py, None).unwrap_err();
        assert_eq!(code, "wasm_module_invalid");
        assert!(msg.contains("\\0asm"));

        let sh = b"#!/bin/sh\necho nope\n";
        let (code, _) = validate_wasm_workflow_bytes(sh, None).unwrap_err();
        assert_eq!(code, "wasm_module_invalid");

        let tiny = b"\0asm";
        let (code, _) = validate_wasm_workflow_bytes(tiny, None).unwrap_err();
        assert_eq!(code, "wasm_module_invalid");

        let wasm = b"\0asm\x01\x00\x00\x00";
        let sha = validate_wasm_workflow_bytes(wasm, None).unwrap();
        assert_eq!(sha.len(), 64);
        assert_eq!(
            validate_wasm_workflow_bytes(wasm, Some(&format!("sha256:{sha}"))).unwrap(),
            sha
        );

        let wrong = "0".repeat(64);
        let (code, _) = validate_wasm_workflow_bytes(wasm, Some(&wrong)).unwrap_err();
        assert_eq!(code, "wasm_sha256_mismatch");
    }

    #[test]
    fn workflow_event_and_state_round_trip() {
        let state = WorkflowState {
            id: "wf-123".into(),
            name: "demo.wasm".into(),
            status: WorkflowStatus::Succeeded,
            wasm_sha256: "a".repeat(64),
            started_at_ms: 1000,
            finished_at_ms: Some(2000),
            result: Some(r#"{"ok":true}"#.into()),
            outputs: vec![WorkflowOutput {
                name: "final".into(),
                artifact_ref: "attempt:r1/image/0".into(),
            }],
            child_runs: vec!["wf-123-step-1".into()],
            fuel_consumed: 42,
            ..Default::default()
        };
        let ev = WorkflowEvent {
            seq: 3,
            at_ms: 2000,
            kind: WorkflowEventKind::Done {
                state: state.clone(),
            },
        };
        let wire = serde_json::to_value(&ev).unwrap();
        assert_eq!(wire["event"], "done");
        assert_eq!(wire["seq"], 3);
        let decoded: WorkflowEvent = serde_json::from_value(wire).unwrap();
        assert_eq!(decoded, ev);
        assert!(state.status.is_terminal());
    }
}
