//! Structured error types for `cozy-sdk`.

use serde_json::Value;
use thiserror::Error;

/// Unified error type returned across both native HTTP/2 and `wasm32-unknown-unknown` targets.
#[derive(Debug, Error)]
pub enum CozyError {
    /// Structured error returned across the `cozy:workflow@0.2.0` WIT boundary.
    #[error("[{code}] {message}")]
    Host {
        code: String,
        message: String,
        retryable: bool,
    },

    /// Non-2xx HTTP error response from Calcifer / Engine.
    #[error("HTTP {status} ({}): {message}", code.as_deref().unwrap_or("http_error"))]
    Http {
        status: u16,
        kind: Option<String>,
        code: Option<String>,
        message: String,
        remedy: Option<String>,
    },

    /// Authentication or authorization refusal (401 / 403).
    #[error("authentication error (HTTP {status}): {message}")]
    Auth {
        status: u16,
        code: Option<String>,
        message: String,
    },

    /// Calcifer or Engine is unreachable, restarting, or temporarily unavailable.
    #[error("[{code}] {message}")]
    Unavailable {
        code: String,
        message: String,
        retryable: bool,
    },

    /// A submitted run settled in a terminal `failed` or `canceled` state.
    #[error("run {run_id} {} [{code}]: {message}", if *canceled { "canceled" } else { "failed" })]
    RunFailed {
        run_id: String,
        code: String,
        message: String,
        canceled: bool,
    },

    /// Caller-side input, target, or response validation failure.
    #[error("[{code}] {message}")]
    Validation { code: String, message: String },

    /// JSON serialization or deserialization failure.
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),

    /// Local filesystem or transport I/O error.
    #[error("io error: {0}")]
    Io(String),
}

impl CozyError {
    /// Construct a validation error.
    pub fn validation(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self::Validation {
            code: code.into(),
            message: message.into(),
        }
    }

    /// Construct a host error matching `cozy:workflow/host@0.2.0.error`.
    pub fn host(code: impl Into<String>, message: impl Into<String>, retryable: bool) -> Self {
        Self::Host {
            code: code.into(),
            message: message.into(),
            retryable,
        }
    }

    /// Construct an unavailability error.
    pub fn unavailable(
        code: impl Into<String>,
        message: impl Into<String>,
        retryable: bool,
    ) -> Self {
        Self::Unavailable {
            code: code.into(),
            message: message.into(),
            retryable,
        }
    }

    /// Machine-readable error code for structured diagnostics and WIT boundary mapping.
    pub fn code(&self) -> &str {
        match self {
            Self::Host { code, .. }
            | Self::Unavailable { code, .. }
            | Self::RunFailed { code, .. }
            | Self::Validation { code, .. } => code.as_str(),
            Self::Http { code, .. } | Self::Auth { code, .. } => {
                code.as_deref().unwrap_or("http_error")
            }
            Self::Json(_) => "json_error",
            Self::Io(_) => "io_error",
        }
    }

    /// Whether the error represents a transient condition safe to retry.
    pub fn is_retryable(&self) -> bool {
        match self {
            Self::Host { retryable, .. } | Self::Unavailable { retryable, .. } => *retryable,
            Self::Http { status, .. } => matches!(*status, 408 | 429 | 502 | 503 | 504),
            Self::Auth { .. }
            | Self::RunFailed { .. }
            | Self::Validation { .. }
            | Self::Json(_)
            | Self::Io(_) => false,
        }
    }

    /// Decode a Calcifer/Engine HTTP error envelope into a typed [`CozyError`].
    pub(crate) fn from_http_response(status: u16, body: &str, fallback: &str) -> Self {
        let mut kind: Option<String> = None;
        let mut code: Option<String> = None;
        let mut message = fallback.to_owned();
        let mut remedy: Option<String> = None;

        if !body.trim().is_empty()
            && let Ok(parsed) = serde_json::from_str::<Value>(body)
            && let Some(obj) = parsed.as_object()
        {
            let payload = obj
                .get("error")
                .and_then(Value::as_object)
                .unwrap_or(obj);
            if let Some(k) = payload.get("kind").and_then(Value::as_str).filter(|s| !s.is_empty()) {
                kind = Some(k.to_owned());
            }
            if let Some(c) = payload.get("code").and_then(Value::as_str).filter(|s| !s.is_empty()) {
                code = Some(c.to_owned());
            }
            if let Some(m) = payload
                .get("message")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                message = m.to_owned();
            }
            if let Some(r) = payload
                .get("remedy")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                remedy = Some(r.to_owned());
            }
        }

        if matches!(status, 401 | 403)
            || matches!(kind.as_deref(), Some("credential" | "forbidden"))
        {
            return Self::Auth {
                status,
                code,
                message,
            };
        }
        if matches!(status, 429 | 502 | 503 | 504)
            || matches!(kind.as_deref(), Some("unavailable" | "capacity"))
        {
            return Self::Unavailable {
                code: code.unwrap_or_else(|| format!("http_{status}")),
                message,
                retryable: true,
            };
        }
        Self::Http {
            status,
            kind,
            code,
            message,
            remedy,
        }
    }
}
