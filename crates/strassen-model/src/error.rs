//! Typed error surface for `strassen-model` plugins and runtime execution.

#![forbid(unsafe_code)]

use thiserror::Error;

/// Unified error type returned by package runs and model execution helpers.
#[derive(Debug, Error)]
pub enum ModelError {
    #[error("input schema error: {0}")]
    Schema(#[from] cozy_plugin_spec::SchemaError),
    #[error("strassen execution error: {0}")]
    Strassen(strassen::Error),
    #[error("media error: {0}")]
    Media(#[from] strassen_media::MediaError),
    #[error("text encoder error: {0}")]
    TextEncoder(String),
    #[error(transparent)]
    LlmUnavailable(#[from] cozy_plugin_spec::LlmUnavailable),
    #[error("weight loading error: {0}")]
    Weights(String),
    #[error("parity oracle mismatch: {0}")]
    OracleMismatch(String),
    #[error("execution cancelled")]
    Cancelled,
    #[error("execution paused at step {next_step}/{total_steps}")]
    Paused {
        state: Option<strassen::prelude::PausedState>,
        next_step: usize,
        total_steps: usize,
    },
    #[error("invalid model input: {0}")]
    InvalidInput(String),
    #[error("model execution error: {0}")]
    Execution(String),
}

impl From<strassen::Error> for ModelError {
    fn from(err: strassen::Error) -> Self {
        match err {
            strassen::Error::Cancelled => Self::Cancelled,
            other => Self::Strassen(other),
        }
    }
}

/// Crate-wide result alias for `strassen-model`.
pub type Result<T> = std::result::Result<T, ModelError>;

/// Convert a `strassen-media` (or displayable media) error into an [`strassen::prelude::AuthorError`].
#[inline]
pub fn media_err(err: impl std::fmt::Display) -> strassen::prelude::AuthorError {
    strassen::prelude::AuthorError::Strassen(strassen::Error::Media(err.to_string()))
}

#[doc(hidden)]
#[inline]
pub fn __config_err(msg: String) -> strassen::Error {
    strassen::Error::Config(msg)
}

/// Return `Err(strassen::Error::Config(...))` when `$cond` is false.
#[macro_export]
macro_rules! ensure_cfg {
    ($cond:expr, $($arg:tt)+) => {
        if !($cond) {
            return Err($crate::__config_err(format!($($arg)+)));
        }
    };
}
