//! The one typed refusal every cozy surface renders: Calcifer's HTTP refusals (`{"error": …}`),
//! the CLI's `--json` output and its exit code. A run that ends failed is an answer, not a
//! refusal. `kind` is the class a program branches on;
//! `code` is the stable specific name (`idempotency_conflict`, `machine_not_found`).
pub use cozy_plugin_spec::LlmUnavailable;
use serde::{Deserialize, Serialize};

/// Process exit codes shared by the CLI and documented for scripts and agents.
///
/// - `0` ([`OK`]): success.
/// - `1` ([`INTERNAL`]): internal error, or a run that ended failed/canceled.
/// - `2` ([`USAGE`]): usage or validation error (`Kind::Usage`, `Kind::Validation`).
/// - `3` ([`UNFOLLOWED`]): caller detached/interrupted while live work continues.
/// - `4` ([`NOT_FOUND`]): requested resource does not exist (`Kind::NotFound`).
/// - `5` ([`CREDENTIAL`]): missing/invalid credential or forbidden (`Kind::Credential`, `Kind::Forbidden`).
/// - `6` ([`CONFLICT`]): conflict, concurrent writer, or idempotency collision (`Kind::Conflict`).
/// - `7` ([`UNAVAILABLE`]): transient unavailability or capacity exhaustion (`Kind::Unavailable`, `Kind::Capacity`).
pub mod exit_code {
    pub const OK: i32 = 0;
    pub const INTERNAL: i32 = 1;
    pub const USAGE: i32 = 2;
    pub const UNFOLLOWED: i32 = 3;
    pub const NOT_FOUND: i32 = 4;
    pub const CREDENTIAL: i32 = 5;
    pub const CONFLICT: i32 = 6;
    pub const UNAVAILABLE: i32 = 7;
}

/// A refusal's class: what a program branches on; it sets the HTTP status and exit code.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS), ts(rename = "ErrorKind"))]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    /// A bad invocation: unknown flag, malformed `key=value`, malformed target.
    Usage,
    /// A typed payload, schema or bounds refusal.
    Validation,
    NotFound,
    /// A missing or refused credential; the remedy names it.
    Credential,
    /// The caller may not do this here (a foreign Host/Origin or a non-loopback peer).
    Forbidden,
    /// A concurrent writer, an existing target, an idempotency key reused for another ask.
    Conflict,
    /// Not enough memory, disk or GPUs anywhere the ask may go.
    Capacity,
    /// Calcifer, a machine or the Hub is unreachable.
    Unavailable,
    /// A bug, never a user condition. And a class that this Cozy doesn't know, as a newer one says it.
    #[serde(other)]
    Internal,
}

/// A typed refusal's payload: its class, stable code and message, with an optional remedy and next commands.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS), ts(rename = "ErrorBody"))]
pub struct ErrorInner {
    pub kind: Kind,
    pub code: String,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remedy: Option<String>,
    /// Commands to try next; at most two.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub next: Vec<String>,
    /// The originating component's own stable code (a machine's or the Hub's), when not ours.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cause: Option<String>,
    /// How long the one refusing said to wait before asking again, in seconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retry_after_s: Option<u64>,
    /// The originating component's own details of its refusal, verbatim (a Hub's `metadata`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata: Option<serde_json::Value>,
    /// A peer's status where the kind's would misname it: its 429 (asked too soon) is `Unavailable` but answers 429.
    /// Never in the body.
    #[serde(skip)]
    pub status: Option<u16>,
}

/// A typed refusal: boxed to keep `Result<T, Error>` stack frames small (8 bytes on 64-bit targets)
/// while preserving flat JSON wire format and field access via `Deref<Target = ErrorInner>`.
#[derive(Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(transparent)]
pub struct Error(Box<ErrorInner>);

impl std::fmt::Debug for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(&*self.0, f)
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.0.code, self.0.message)
    }
}

impl std::error::Error for Error {}

impl std::ops::Deref for Error {
    type Target = ErrorInner;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl std::ops::DerefMut for Error {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl Error {
    /// Boxes an [`ErrorInner`] payload.
    pub fn from_inner(inner: ErrorInner) -> Self {
        Self(Box::new(inner))
    }

    /// Unboxes this error's payload so callers can move owned fields without cloning.
    pub fn into_inner(self) -> ErrorInner {
        *self.0
    }

    /// Consumes the error and returns its human-readable message without cloning.
    pub fn into_message(self) -> String {
        self.0.message
    }

    /// Consumes the error and returns its stable code without cloning.
    pub fn into_code(self) -> String {
        self.0.code
    }
}

#[cfg(feature = "ts")]
impl ts_rs::TS for Error {
    type WithoutGenerics = <ErrorInner as ts_rs::TS>::WithoutGenerics;
    type OptionInnerType = <ErrorInner as ts_rs::TS>::OptionInnerType;

    fn name(cfg: &ts_rs::Config) -> String {
        <ErrorInner as ts_rs::TS>::name(cfg)
    }
    fn inline(cfg: &ts_rs::Config) -> String {
        <ErrorInner as ts_rs::TS>::inline(cfg)
    }
    fn inline_flattened(cfg: &ts_rs::Config) -> String {
        <ErrorInner as ts_rs::TS>::inline_flattened(cfg)
    }
    fn decl(cfg: &ts_rs::Config) -> String {
        <ErrorInner as ts_rs::TS>::decl(cfg)
    }
    fn decl_concrete(cfg: &ts_rs::Config) -> String {
        <ErrorInner as ts_rs::TS>::decl_concrete(cfg)
    }
    fn ident(cfg: &ts_rs::Config) -> String {
        <ErrorInner as ts_rs::TS>::ident(cfg)
    }
    fn docs() -> Option<String> {
        Some("/**\n * A typed refusal: its class, stable code and message, with an optional remedy and next commands.\n */\n".to_owned())
    }
    fn output_path() -> Option<std::path::PathBuf> {
        <ErrorInner as ts_rs::TS>::output_path()
    }
    fn visit_dependencies(v: &mut impl ts_rs::TypeVisitor)
    where
        Self: 'static,
    {
        <ErrorInner as ts_rs::TS>::visit_dependencies(v);
    }
    fn visit_generics(v: &mut impl ts_rs::TypeVisitor)
    where
        Self: 'static,
    {
        <ErrorInner as ts_rs::TS>::visit_generics(v);
    }
}

/// Calcifer's refusal while it stops (a restart): the ask was not carried out, or goes on under its key, so it is sent
/// again to the next Calcifer.
pub const STOPPING: &str = "calcifer_stopping";

/// The HTTP body of a refusal.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Envelope {
    pub error: Error,
}

impl Error {
    /// A refusal with no remedy, next commands, cause, wait or metadata.
    pub fn new(kind: Kind, code: impl Into<String>, message: impl Into<String>) -> Self {
        Self(Box::new(ErrorInner {
            kind,
            code: code.into(),
            message: message.into(),
            remedy: None,
            next: vec![],
            cause: None,
            retry_after_s: None,
            metadata: None,
            status: None,
        }))
    }

    /// A refusal of a typed payload, its schema or its bounds.
    pub fn validation(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self::new(Kind::Validation, code, message)
    }
    /// A refusal naming something that does not exist.
    pub fn not_found(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self::new(Kind::NotFound, code, message)
    }
    /// A refusal for a missing or refused credential.
    pub fn credential(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self::new(Kind::Credential, code, message)
    }
    /// A refusal for a caller that may not do this here.
    pub fn forbidden(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self::new(Kind::Forbidden, code, message)
    }
    /// A refusal for a concurrent writer, an existing target or a reused idempotency key.
    pub fn conflict(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self::new(Kind::Conflict, code, message)
    }
    /// A refusal for too little memory, disk or GPUs anywhere the ask may go.
    pub fn capacity(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self::new(Kind::Capacity, code, message)
    }
    /// A refusal because Calcifer, a machine or the Hub is unreachable.
    pub fn unavailable(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self::new(Kind::Unavailable, code, message)
    }
    /// A refusal from a bug, never a user condition.
    pub fn internal(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self::new(Kind::Internal, code, message)
    }

    /// The HTTP status it answers with: a peer's 429 as it was, else its kind's.
    pub fn http_status(&self) -> u16 {
        self.status.unwrap_or_else(|| self.kind.http_status())
    }

    /// The wait after this refusal: the stated one, else `otherwise`.
    pub fn wait_or(&self, otherwise: std::time::Duration) -> std::time::Duration {
        self.retry_after_s.map_or(otherwise, std::time::Duration::from_secs)
    }

    pub fn remedy(mut self, remedy: impl Into<String>) -> Self {
        self.remedy = Some(remedy.into());
        self
    }

    pub fn next(mut self, command: impl Into<String>) -> Self {
        if self.next.len() < 2 {
            self.next.push(command.into());
        }
        self
    }

    pub fn cause(mut self, code: impl Into<String>) -> Self {
        self.cause = Some(code.into());
        self
    }

    pub fn with_message(mut self, message: impl Into<String>) -> Self {
        self.message = message.into();
        self
    }

    pub fn with_remedy(mut self, remedy: Option<String>) -> Self {
        self.remedy = remedy;
        self
    }

    pub fn with_next(mut self, next: Vec<String>) -> Self {
        self.next = next;
        self
    }

    pub fn with_retry_after_s(mut self, retry_after_s: Option<u64>) -> Self {
        self.retry_after_s = retry_after_s;
        self
    }

    pub fn with_metadata(mut self, metadata: Option<serde_json::Value>) -> Self {
        self.metadata = metadata;
        self
    }

    pub fn with_status(mut self, status: Option<u16>) -> Self {
        self.status = status;
        self
    }

    /// Whether asking again may be answered: a machine or the Hub gave no answer, a slow one, or failed on its side, or another
    /// program holds a project's file (`file_held`, which the page waits out too). Any other refusal is final.
    pub fn transient(&self) -> bool {
        matches!(self.code.as_str(), "machine_unreachable" | "hub_unreachable" | "hub_slow" | "file_held")
            || (self.kind == Kind::Unavailable && self.cause.as_ref() == Some(&self.code))
    }

    /// The process exit code, deterministically mapped from [`Kind`] (`0`–`7`; `0` is success and
    /// `3` is reserved for detached/unfollowed live operations):
    /// - `1`: [`Kind::Internal`]
    /// - `2`: [`Kind::Usage`], [`Kind::Validation`]
    /// - `4`: [`Kind::NotFound`]
    /// - `5`: [`Kind::Credential`], [`Kind::Forbidden`]
    /// - `6`: [`Kind::Conflict`]
    /// - `7`: [`Kind::Unavailable`], [`Kind::Capacity`]
    pub fn exit_code(&self) -> i32 {
        self.kind.exit_code()
    }
}

impl Kind {
    /// Deterministic CLI exit code (`1`–`7`, reserving `0` for ok and `3` for detached/unfollowed).
    pub const fn exit_code(self) -> i32 {
        match self {
            Kind::Internal => exit_code::INTERNAL,
            Kind::Usage | Kind::Validation => exit_code::USAGE,
            Kind::NotFound => exit_code::NOT_FOUND,
            Kind::Credential | Kind::Forbidden => exit_code::CREDENTIAL,
            Kind::Conflict => exit_code::CONFLICT,
            Kind::Unavailable | Kind::Capacity => exit_code::UNAVAILABLE,
        }
    }

    pub fn http_status(self) -> u16 {
        match self {
            Kind::Usage | Kind::Validation => 400,
            Kind::Credential => 401,
            Kind::Forbidden => 403,
            Kind::NotFound => 404,
            Kind::Conflict => 409,
            Kind::Capacity => 507,
            Kind::Unavailable => 503,
            Kind::Internal => 500,
        }
    }

    /// What a peer's (the Hub's) HTTP refusal names. A timeout, rate limit or server failure is
    /// `Unavailable`: asking again may be answered.
    pub fn of_http(status: u16) -> Kind {
        match status {
            401 => Kind::Credential,
            403 => Kind::Forbidden,
            404 => Kind::NotFound,
            402 | 409 | 410 => Kind::Conflict,
            408 | 429 => Kind::Unavailable,
            // Never answered, however often it's asked: not implemented, an HTTP version it doesn't speak.
            400..=499 | 501 | 505 => Kind::Validation,
            507 => Kind::Capacity,
            _ => Kind::Unavailable,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_is_boxed_to_pointer_size() {
        assert_eq!(std::mem::size_of::<Error>(), std::mem::size_of::<usize>());
    }

    #[test]
    fn error_json_wire_format_is_flat_and_roundtrips() {
        let original = Error::unavailable("rate_limited", "try later")
            .remedy("wait a moment")
            .next("cozy doctor")
            .cause("upstream_429")
            .with_retry_after_s(Some(12));
        let json = serde_json::to_value(Envelope { error: original.clone() }).unwrap();
        assert_eq!(json["error"]["kind"], "unavailable");
        assert_eq!(json["error"]["code"], "rate_limited");
        assert_eq!(json["error"]["message"], "try later");
        assert_eq!(json["error"]["remedy"], "wait a moment");
        assert_eq!(json["error"]["next"], serde_json::json!(["cozy doctor"]));
        assert_eq!(json["error"]["cause"], "upstream_429");
        assert_eq!(json["error"]["retry_after_s"], 12);
        let decoded: Envelope = serde_json::from_value(json).unwrap();
        assert_eq!(decoded.error, original);
        assert_eq!(decoded.error.to_string(), "rate_limited: try later");
    }

    #[test]
    fn exit_codes_map_deterministically_by_kind_and_reserve_zero_and_three() {
        let cases = [
            (Kind::Internal, exit_code::INTERNAL, 1),
            (Kind::Usage, exit_code::USAGE, 2),
            (Kind::Validation, exit_code::USAGE, 2),
            (Kind::NotFound, exit_code::NOT_FOUND, 4),
            (Kind::Credential, exit_code::CREDENTIAL, 5),
            (Kind::Forbidden, exit_code::CREDENTIAL, 5),
            (Kind::Conflict, exit_code::CONFLICT, 6),
            (Kind::Capacity, exit_code::UNAVAILABLE, 7),
            (Kind::Unavailable, exit_code::UNAVAILABLE, 7),
        ];
        for (kind, expected_const, expected_num) in cases {
            assert_eq!(expected_const, expected_num);
            assert_eq!(kind.exit_code(), expected_num);
            assert_eq!(Error::new(kind, "test", "msg").exit_code(), expected_num);
            assert_ne!(kind.exit_code(), exit_code::OK);
            assert_ne!(kind.exit_code(), exit_code::UNFOLLOWED);
        }
    }
}
