//! Typed schema, wire deserialization, validation, and staged-media resolution errors.

use thiserror::Error;

use crate::types::MediaKind;

/// A request needs an LLM or LLM text encoder architecture that is not yet implemented in the
/// native Strassen LLM runtime (cr-445). Raised before any GPU rental or GPU work; never skip
/// the requested model or silently fall back.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
#[error("model architecture is not yet supported by the native Strassen LLM runtime (currently supported: Qwen3, Qwen3-VL, Qwen3.5; see cr-445)")]
pub struct LlmUnavailable;

impl LlmUnavailable {
    /// Stable refusal code on the wire (`Outcome::code`, `api::error::Error::code`).
    pub const CODE: &'static str = "llm_unavailable";
}

/// Error produced when deserializing, validating, or resolving a model's typed inputs.
#[derive(Clone, Debug, PartialEq, Error)]
pub enum SchemaError {
    #[error("entrypoint `{entrypoint}` expects a JSON object request payload")]
    ExpectedObject { entrypoint: &'static str },

    #[error("entrypoint `{entrypoint}` received unknown field `{field}`")]
    UnknownField {
        entrypoint: &'static str,
        field: String,
    },

    #[error("entrypoint `{entrypoint}` field `{field}` is retired: {reason}")]
    RetiredField {
        entrypoint: &'static str,
        field: String,
        reason: String,
    },

    #[error("entrypoint `{entrypoint}` is missing required field `{field}`")]
    MissingField {
        entrypoint: &'static str,
        field: &'static str,
    },

    #[error(
        "entrypoint `{entrypoint}` received duplicate values for field `{field}` (canonical name and alias cannot both be set)"
    )]
    DuplicateField {
        entrypoint: &'static str,
        field: String,
    },

    #[error("field `{field}` has invalid type or value: {message}")]
    InvalidType { field: String, message: String },

    #[error("field `{field}` must be a finite number (got {value})")]
    NonFiniteNumber { field: String, value: f64 },

    #[error("field `{field}` value {value} is out of range [{min}, {max}]")]
    OutOfRangeF64 {
        field: String,
        value: f64,
        min: f64,
        max: f64,
    },

    #[error("field `{field}` value {value} is out of range [{min}, {max}]")]
    OutOfRangeI64 {
        field: String,
        value: i64,
        min: i64,
        max: i64,
    },

    #[error("field `{field}` value {value:?} is not one of the allowed choices: {choices:?}")]
    InvalidChoiceStr {
        field: String,
        value: String,
        choices: &'static [&'static str],
    },

    #[error("field `{field}` value {value} is not one of the allowed choices: {choices:?}")]
    InvalidChoiceI64 {
        field: String,
        value: i64,
        choices: &'static [i64],
    },

    #[error("field `{field}` has {count} items, exceeding maximum of {max_items}")]
    TooManyItems {
        field: String,
        count: usize,
        max_items: usize,
    },

    #[error("field `{field}` has invalid staged media reference {value:?}: {reason}")]
    InvalidStagedMediaRef {
        field: String,
        value: String,
        reason: String,
    },

    #[error("field `{field}` references unknown staged {expected_kind:?} media `{id}`")]
    UnresolvedStagedMedia {
        field: String,
        id: String,
        expected_kind: MediaKind,
    },

    #[error("field `{field}` staged media `{id}` has kind {actual:?}, expected {expected:?}")]
    StagedMediaKindMismatch {
        field: String,
        id: String,
        expected: MediaKind,
        actual: MediaKind,
    },

    #[error("invalid aspect ratio {value:?}: {reason}")]
    InvalidAspectRatio { value: String, reason: String },

    #[error("invalid canvas configuration: {reason}")]
    InvalidCanvas { reason: String },

    #[error("field `{field}` validation failed: {message}")]
    Custom { field: String, message: String },
}
