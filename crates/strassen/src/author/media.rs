//! Immutable typed media & tensor artifact handles, bounded outputs, host media views,
//! streaming video handles, `Prompt`/`Enhance`, and host-side `ArtifactStore`
//! (`API-REVISION.md` A11, A18, A19; `cr-444` Spec #2; `review-5400-author.md` S9).
//!
//! Public artifacts are compact immutable handles (`artifact_id`, `media_type`, typed dims,
//! SHA-256 `content_digest`, optional `byte_grant`) — NEVER raw pixel `Vec<u8>` embedded in JSON.
//! Strictly `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::marker::PhantomData;
use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use cozy_plugin_spec::{InputFieldSchema, MediaKind, SchemaError, StagedInputs};
use cozytensors::sha256::{Sha256, digest as sha256_digest, hex as sha256_hex};
use serde::{Deserialize, Deserializer, Serialize};
use varena::{PinnedHostBudget, PinnedHostReservation, global_pinned_host_budget};

use crate::author::facade::{SharedHost, Tensor};
use crate::author::host_tensor::HostTensor;
use crate::author::net::{AuthorError, AuthorResult};
use crate::author::pending::Pending;
use crate::ShortAt;
use crate::exec::executor::ExecError;
use crate::exec::graph::{DType, Layout, TensorDesc};

type Brand<'r> = PhantomData<fn(&'r ()) -> &'r ()>;

/// Default streaming video chunk flush threshold (64 MiB) keeping host RAM bounded across long
/// video writes (`review-5400-delta` A13).
pub const DEFAULT_VIDEO_CHUNK_BYTES: usize = 64 * 1024 * 1024;

static NEXT_VIDEO_SPOOL_SEQ: AtomicU64 = AtomicU64::new(1);

/// Serde adapter encoding SHA-256 `content_digest: [u8; 32]` as a 64-character lowercase hex
/// string (never a 32-element JSON number array) (`review-5400-delta` A14).
mod serde_hex_digest {
    use cozytensors::sha256::hex as sha256_hex;
    use serde::{Deserializer, Serializer, de};

    pub(super) fn serialize<S: Serializer>(digest: &[u8; 32], s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&sha256_hex(digest))
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<[u8; 32], D::Error> {
        struct DigestVisitor;
        impl<'de> de::Visitor<'de> for DigestVisitor {
            type Value = [u8; 32];

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str(
                    "a 64-character hex SHA-256 string (optionally prefixed with 'sha256:')",
                )
            }

            fn visit_str<E: de::Error>(self, v: &str) -> Result<[u8; 32], E> {
                let hex = v.strip_prefix("sha256:").unwrap_or(v);
                if hex.len() != 64 {
                    return Err(E::invalid_length(hex.len(), &"64 hex chars"));
                }
                let mut out = [0u8; 32];
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).map_err(|_| {
                        E::custom(format!("invalid hex in content_digest at byte {i}"))
                    })?;
                }
                Ok(out)
            }
        }
        d.deserialize_str(DigestVisitor)
    }
}

// ============================================================================
// Canvas, Bounded<T, N>, ErrorInfo, Outcome<T>
// ============================================================================

/// Target image canvas dimensions `(width, height)` in pixels (`cr-434` §1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Canvas {
    pub width: u32,
    pub height: u32,
}

impl Canvas {
    #[inline]
    pub const fn new(width: u32, height: u32) -> Self {
        Self { width, height }
    }
}

impl From<[u32; 2]> for Canvas {
    #[inline]
    fn from([width, height]: [u32; 2]) -> Self {
        Self { width, height }
    }
}

impl From<(u32, u32)> for Canvas {
    #[inline]
    fn from((width, height): (u32, u32)) -> Self {
        Self { width, height }
    }
}

impl InputFieldSchema for Canvas {
    fn field_type_json() -> serde_json::Value {
        serde_json::json!({
            "name": "Canvas",
            "fields": [
                { "name": "width", "type": "uint" },
                { "name": "height", "type": "uint" }
            ]
        })
    }

    fn parse_wire_field(field: &str, value: serde_json::Value) -> Result<Self, SchemaError> {
        let c: Self = serde_json::from_value(value).map_err(|e| SchemaError::InvalidType {
            field: field.to_owned(),
            message: e.to_string(),
        })?;
        c.validate_field(field)?;
        Ok(c)
    }

    fn validate_field(&self, field: &str) -> Result<(), SchemaError> {
        if self.width == 0 || self.height == 0 {
            return Err(SchemaError::Custom {
                field: field.to_owned(),
                message: format!(
                    "canvas {}x{} must have positive width and height",
                    self.width, self.height
                ),
            });
        }
        Ok(())
    }
}

/// Bounded-length collection enforced at construction and wire deserialization (`API-REVISION.md` A11).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize)]
#[serde(transparent)]
pub struct Bounded<T, const N: usize>(pub Vec<T>);

impl<T, const N: usize> Default for Bounded<T, N> {
    fn default() -> Self {
        Self(Vec::new())
    }
}

impl<T, const N: usize> Bounded<T, N> {
    /// Construct a bounded collection, rejecting lengths exceeding `N`.
    pub fn new(items: Vec<T>) -> AuthorResult<Self> {
        if items.len() > N {
            return Err(AuthorError::InvalidOp {
                op: "Bounded::new".into(),
                detail: format!("length {} exceeds bound {N}", items.len()),
            });
        }
        Ok(Self(items))
    }

    #[inline]
    pub const fn empty() -> Self {
        Self(Vec::new())
    }

    /// Push one item if `len() < N`, else return a typed error.
    pub fn push(&mut self, item: T) -> AuthorResult<()> {
        if self.0.len() >= N {
            return Err(AuthorError::InvalidOp {
                op: "Bounded::push".into(),
                detail: format!("push exceeds bound {N}"),
            });
        }
        self.0.push(item);
        Ok(())
    }

    #[inline]
    pub fn as_slice(&self) -> &[T] {
        &self.0
    }

    #[inline]
    pub fn into_vec(self) -> Vec<T> {
        self.0
    }

    #[inline]
    pub const fn max_len() -> usize {
        N
    }
}

impl<T, const N: usize> Deref for Bounded<T, N> {
    type Target = [T];

    #[inline]
    fn deref(&self) -> &[T] {
        &self.0
    }
}

impl<T, const N: usize> IntoIterator for Bounded<T, N> {
    type Item = T;
    type IntoIter = std::vec::IntoIter<T>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.into_iter()
    }
}

impl<'a, T, const N: usize> IntoIterator for &'a Bounded<T, N> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.iter()
    }
}

impl<'de, T: Deserialize<'de>, const N: usize> Deserialize<'de> for Bounded<T, N> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let items = Vec::<T>::deserialize(deserializer)?;
        if items.len() > N {
            return Err(serde::de::Error::custom(format!(
                "bounded list length {} exceeds max {N}",
                items.len()
            )));
        }
        Ok(Self(items))
    }
}

impl<T: InputFieldSchema, const N: usize> InputFieldSchema for Bounded<T, N> {
    fn field_type_json() -> serde_json::Value {
        serde_json::json!({
            "list": T::field_type_json(),
            "max_items": N
        })
    }

    fn is_list() -> bool {
        true
    }

    fn media_kind() -> Option<MediaKind> {
        T::media_kind()
    }

    fn parse_wire_field(field: &str, value: serde_json::Value) -> Result<Self, SchemaError> {
        let items = Vec::<T>::parse_wire_field(field, value)?;
        if items.len() > N {
            return Err(SchemaError::TooManyItems {
                field: field.to_owned(),
                count: items.len(),
                max_items: N,
            });
        }
        Ok(Self(items))
    }

    fn validate_field(&self, field: &str) -> Result<(), SchemaError> {
        if self.0.len() > N {
            return Err(SchemaError::TooManyItems {
                field: field.to_owned(),
                count: self.0.len(),
                max_items: N,
            });
        }
        for (i, item) in self.0.iter().enumerate() {
            item.validate_field(&format!("{field}[{i}]"))?;
        }
        Ok(())
    }

    fn resolve_staged_field(
        &mut self,
        field: &str,
        allowed_kinds: &[MediaKind],
        staged: &StagedInputs,
    ) -> Result<(), SchemaError> {
        for (i, item) in self.0.iter_mut().enumerate() {
            item.resolve_staged_field(&format!("{field}[{i}]"), allowed_kinds, staged)?;
        }
        Ok(())
    }

    fn check_max_items_field(&self, field: &str, max_items: usize) -> Result<(), SchemaError> {
        if self.0.len() > max_items {
            return Err(SchemaError::TooManyItems {
                field: field.to_owned(),
                count: self.0.len(),
                max_items,
            });
        }
        Ok(())
    }
}

/// Bounded serializable error description carried inside [`Outcome::Failed`] (`API-REVISION.md` A11/A19).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ErrorInfo {
    pub code: String,
    pub message: String,
}

impl ErrorInfo {
    pub fn new(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            code: code.into(),
            message: message.into(),
        }
    }
}

impl From<&AuthorError> for ErrorInfo {
    fn from(err: &AuthorError) -> Self {
        let code = match err {
            AuthorError::MissingWeight { .. } => "missing_weight",
            AuthorError::UnknownSlot { .. } => "unknown_slot",
            AuthorError::WeightShapeMismatch { .. } => "weight_shape_mismatch",
            AuthorError::InvalidShape { .. } => "invalid_shape",
            AuthorError::InvalidOp { .. } => "invalid_op",
            AuthorError::Unsupported { .. } => "unsupported",
            AuthorError::SchemaMismatch { .. } => "schema_mismatch",
            AuthorError::AmbiguousSlot { .. } => "ambiguous_slot",
            AuthorError::MissingLineage { .. } => "missing_lineage",
            AuthorError::Graph(_) => "graph_error",
            AuthorError::Plan(_) => "plan_error",
            AuthorError::Check(_) => "schedule_check_error",
            AuthorError::Exec(_) => "exec_error",
            AuthorError::Cancelled => "cancelled",
            AuthorError::Paused { .. } => "paused",
            AuthorError::ChildCancelled { .. } => "child_cancelled",
            AuthorError::ContextLengthExceeded { .. } => "context_length_exceeded",
            AuthorError::ResourceExhausted(_) => "resource_exhausted",
            AuthorError::ChildQueueFull { .. } => "child_queue_full",
            AuthorError::ChildDispatch { code, .. } => code.as_str(),
            AuthorError::ChildSerialization(_) => "child_serialization",
            AuthorError::Strassen(_) => "strassen_error",
        };
        Self {
            code: code.to_owned(),
            message: err.to_string(),
        }
    }
}

impl From<AuthorError> for ErrorInfo {
    fn from(err: AuthorError) -> Self {
        Self::from(&err)
    }
}

/// Explicit partial-result outcome carried in typed workflow outputs (`API-REVISION.md` A11 & A19).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum Outcome<T> {
    Ok(T),
    Failed(ErrorInfo),
    Canceled,
}

impl<T> Outcome<T> {
    #[inline]
    pub fn is_ok(&self) -> bool {
        matches!(self, Self::Ok(_))
    }

    #[inline]
    pub fn is_failed(&self) -> bool {
        matches!(self, Self::Failed(_))
    }

    #[inline]
    pub fn is_canceled(&self) -> bool {
        matches!(self, Self::Canceled)
    }

    pub fn into_result(self) -> AuthorResult<T> {
        match self {
            Self::Ok(v) => Ok(v),
            Self::Canceled => Err(AuthorError::Cancelled),
            Self::Failed(info) => Err(AuthorError::ChildDispatch {
                code: info.code,
                detail: info.message,
            }),
        }
    }
}

impl<T> From<AuthorResult<T>> for Outcome<T> {
    fn from(res: AuthorResult<T>) -> Self {
        match res {
            Ok(v) => Self::Ok(v),
            Err(AuthorError::Cancelled | AuthorError::ChildCancelled { .. }) => Self::Canceled,
            Err(err) => Self::Failed(ErrorInfo::from(err)),
        }
    }
}

// ============================================================================
// Immutable Typed Artifact Handles (`Image`, `Mask`, `Video`, `Audio`, `Text`, `TensorArtifact`)
// ============================================================================

/// High-level artifact modality carried by an [`Artifact`] handle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArtifactKind {
    Image,
    Mask,
    Video,
    Audio,
    Text,
    Tensor,
    Adapter,
    Structured,
}

/// Common immutable artifact reference metadata (`API-REVISION.md` A9 & A11).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ArtifactRef {
    pub artifact_id: String,
    pub media_type: String,
    #[serde(with = "serde_hex_digest")]
    pub content_digest: [u8; 32],
    pub byte_len: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub byte_grant: Option<String>,
}

impl ArtifactRef {
    pub fn new(
        artifact_id: impl Into<String>,
        media_type: impl Into<String>,
        content_digest: [u8; 32],
        byte_len: u64,
        byte_grant: Option<String>,
    ) -> AuthorResult<Self> {
        let artifact_id = artifact_id.into();
        validate_artifact_id("ArtifactRef", &artifact_id)?;
        Ok(Self {
            artifact_id,
            media_type: media_type.into(),
            content_digest,
            byte_len,
            byte_grant,
        })
    }
}

/// Common read-only capability shared by all typed immutable artifact handles (`API-REVISION.md` A11).
pub trait Artifact {
    fn artifact_id(&self) -> &str;
    fn media_type(&self) -> &str;
    fn content_digest(&self) -> [u8; 32];
    fn byte_len(&self) -> u64;
    fn byte_grant(&self) -> Option<&str>;
    fn artifact_kind(&self) -> ArtifactKind;
}

pub(crate) fn validate_artifact_id(op: &str, id: &str) -> AuthorResult<()> {
    let trimmed = id.trim();
    if trimmed.is_empty() {
        return Err(AuthorError::InvalidOp {
            op: op.into(),
            detail: "artifact_id must be non-empty".into(),
        });
    }
    if trimmed.starts_with("data:")
        || trimmed.contains("://")
        || trimmed.contains('/')
        || trimmed.contains('\\')
        || trimmed.contains("..")
    {
        return Err(AuthorError::InvalidOp {
            op: op.into(),
            detail: format!(
                "artifact_id {trimmed:?} must be an immutable handle id, never a data URI, URL, or filesystem path"
            ),
        });
    }
    Ok(())
}

/// Immutable typed image artifact handle (`API-REVISION.md` A11, `review-5400-author.md` S9).
///
/// Carries only handle metadata (`artifact_id`, `media_type`, `width`, `height`, SHA-256
/// `content_digest`, `byte_len`, optional `byte_grant`). Raw pixel bytes live exclusively in the
/// host [`ArtifactStore`] and are NEVER serialized inline into JSON `child_call` frames.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Image {
    artifact_id: String,
    media_type: String,
    width: u32,
    height: u32,
    #[serde(with = "serde_hex_digest")]
    content_digest: [u8; 32],
    byte_len: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    byte_grant: Option<String>,
}

impl Image {
    /// Construct a validated immutable [`Image`] handle (host/store/wire use).
    pub fn from_handle(
        artifact_id: impl Into<String>,
        media_type: impl Into<String>,
        width: u32,
        height: u32,
        content_digest: [u8; 32],
        byte_len: u64,
        byte_grant: Option<String>,
    ) -> AuthorResult<Self> {
        let artifact_id = artifact_id.into();
        validate_artifact_id("Image::from_handle", &artifact_id)?;
        if width == 0 || height == 0 {
            return Err(AuthorError::InvalidShape {
                op: "Image::from_handle".into(),
                detail: format!("invalid image dimensions {width}x{height}"),
            });
        }
        Ok(Self {
            artifact_id,
            media_type: media_type.into(),
            width,
            height,
            content_digest,
            byte_len,
            byte_grant,
        })
    }

    #[inline]
    pub fn artifact_id(&self) -> &str {
        &self.artifact_id
    }
    #[inline]
    pub fn media_type(&self) -> &str {
        &self.media_type
    }
    #[inline]
    pub fn width(&self) -> u32 {
        self.width
    }
    #[inline]
    pub fn height(&self) -> u32 {
        self.height
    }
    #[inline]
    pub fn size(&self) -> [u32; 2] {
        [self.width, self.height]
    }
    #[inline]
    pub fn content_digest(&self) -> [u8; 32] {
        self.content_digest
    }
    /// Digest reference for a staged source or an Engine-granted child output.
    /// A locally created image must be returned by its producing call before
    /// Engine can grant it to another child.
    pub fn staged_ref(&self) -> String {
        format!("sha256:{}", sha256_hex(&self.content_digest))
    }
    #[inline]
    pub fn byte_len(&self) -> u64 {
        self.byte_len
    }
    #[inline]
    pub fn byte_grant(&self) -> Option<&str> {
        self.byte_grant.as_deref()
    }
    pub fn as_artifact_ref(&self) -> ArtifactRef {
        ArtifactRef {
            artifact_id: self.artifact_id.clone(),
            media_type: self.media_type.clone(),
            content_digest: self.content_digest,
            byte_len: self.byte_len,
            byte_grant: self.byte_grant.clone(),
        }
    }
}

impl Artifact for Image {
    fn artifact_id(&self) -> &str {
        &self.artifact_id
    }
    fn media_type(&self) -> &str {
        &self.media_type
    }
    fn content_digest(&self) -> [u8; 32] {
        self.content_digest
    }
    fn byte_len(&self) -> u64 {
        self.byte_len
    }
    fn byte_grant(&self) -> Option<&str> {
        self.byte_grant.as_deref()
    }
    fn artifact_kind(&self) -> ArtifactKind {
        ArtifactKind::Image
    }
}

impl InputFieldSchema for Image {
    fn field_type_json() -> serde_json::Value {
        serde_json::json!({ "asset": "image" })
    }
    fn media_kind() -> Option<MediaKind> {
        Some(MediaKind::Image)
    }
    fn parse_wire_field(field: &str, value: serde_json::Value) -> Result<Self, SchemaError> {
        let img: Self = serde_json::from_value(value).map_err(|e| SchemaError::InvalidType {
            field: field.to_owned(),
            message: e.to_string(),
        })?;
        img.validate_field(field)?;
        Ok(img)
    }
    fn validate_field(&self, field: &str) -> Result<(), SchemaError> {
        validate_artifact_id(field, &self.artifact_id).map_err(|e| SchemaError::Custom {
            field: field.to_owned(),
            message: e.to_string(),
        })?;
        if self.width == 0 || self.height == 0 {
            return Err(SchemaError::Custom {
                field: field.to_owned(),
                message: format!("invalid image dimensions {}x{}", self.width, self.height),
            });
        }
        Ok(())
    }
}

/// Bounded list of up to 16 immutable [`Image`] artifact handles (`API-REVISION.md` A11).
pub type Images = Bounded<Image, 16>;

/// Immutable single-channel mask artifact handle (`API-REVISION.md` A11).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Mask {
    artifact_id: String,
    media_type: String,
    width: u32,
    height: u32,
    #[serde(with = "serde_hex_digest")]
    content_digest: [u8; 32],
    byte_len: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    byte_grant: Option<String>,
}

impl Mask {
    pub fn from_handle(
        artifact_id: impl Into<String>,
        media_type: impl Into<String>,
        width: u32,
        height: u32,
        content_digest: [u8; 32],
        byte_len: u64,
        byte_grant: Option<String>,
    ) -> AuthorResult<Self> {
        let artifact_id = artifact_id.into();
        validate_artifact_id("Mask::from_handle", &artifact_id)?;
        if width == 0 || height == 0 {
            return Err(AuthorError::InvalidShape {
                op: "Mask::from_handle".into(),
                detail: format!("invalid mask dimensions {width}x{height}"),
            });
        }
        Ok(Self {
            artifact_id,
            media_type: media_type.into(),
            width,
            height,
            content_digest,
            byte_len,
            byte_grant,
        })
    }

    #[inline]
    pub fn width(&self) -> u32 {
        self.width
    }
    #[inline]
    pub fn height(&self) -> u32 {
        self.height
    }
}

impl Artifact for Mask {
    fn artifact_id(&self) -> &str {
        &self.artifact_id
    }
    fn media_type(&self) -> &str {
        &self.media_type
    }
    fn content_digest(&self) -> [u8; 32] {
        self.content_digest
    }
    fn byte_len(&self) -> u64 {
        self.byte_len
    }
    fn byte_grant(&self) -> Option<&str> {
        self.byte_grant.as_deref()
    }
    fn artifact_kind(&self) -> ArtifactKind {
        ArtifactKind::Mask
    }
}

impl InputFieldSchema for Mask {
    fn field_type_json() -> serde_json::Value {
        serde_json::json!({ "asset": "mask" })
    }
    fn media_kind() -> Option<MediaKind> {
        Some(MediaKind::Image)
    }
    fn parse_wire_field(field: &str, value: serde_json::Value) -> Result<Self, SchemaError> {
        let m: Self = serde_json::from_value(value).map_err(|e| SchemaError::InvalidType {
            field: field.to_owned(),
            message: e.to_string(),
        })?;
        m.validate_field(field)?;
        Ok(m)
    }
    fn validate_field(&self, field: &str) -> Result<(), SchemaError> {
        validate_artifact_id(field, &self.artifact_id).map_err(|e| SchemaError::Custom {
            field: field.to_owned(),
            message: e.to_string(),
        })
    }
}

/// Exact rational frame rate (`num / den`, `den > 0`) for zero-drift A/V clocks (`API-REVISION.md` A11).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RationalFps {
    pub num: u32,
    pub den: u32,
}

impl RationalFps {
    pub const fn new(num: u32, den: u32) -> Self {
        Self { num, den }
    }
    pub fn as_f64(self) -> f64 {
        f64::from(self.num) / f64::from(self.den.max(1))
    }
}

/// Immutable typed video artifact handle (`API-REVISION.md` A11).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Video {
    artifact_id: String,
    media_type: String,
    width: u32,
    height: u32,
    fps: RationalFps,
    frame_count: u32,
    duration_ms: u64,
    has_audio: bool,
    #[serde(with = "serde_hex_digest")]
    content_digest: [u8; 32],
    byte_len: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    byte_grant: Option<String>,
    /// Optional explicit per-frame timestamps in microseconds (`len == frame_count` when present),
    /// preserving real clip timing when frames were pre-sampled (`cr-445`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    frame_times_us: Vec<u64>,
}

impl Video {
    /// Sentinel `artifact_id` returned by Ulysses follower ranks (`rank > 0`) in pure
    /// `#[entrypoint] -> Result<Video>` operations so the host emits zero video bytes and reports
    /// `FollowerCompleted`.
    pub const FOLLOWER_NOOP_ID: &'static str = "__follower_noop__";

    /// Construct the zero-byte Ulysses follower sentinel [`Video`] handle.
    pub fn follower_noop() -> Self {
        Self {
            artifact_id: Self::FOLLOWER_NOOP_ID.to_owned(),
            media_type: "video/mp4".to_owned(),
            width: 0,
            height: 0,
            fps: RationalFps::new(1, 1),
            frame_count: 0,
            duration_ms: 0,
            has_audio: false,
            content_digest: [0u8; 32],
            byte_len: 0,
            byte_grant: None,
            frame_times_us: Vec::new(),
        }
    }

    /// Returns `true` if this handle is the zero-byte Ulysses follower sentinel.
    #[inline]
    pub fn is_follower_noop(&self) -> bool {
        self.artifact_id == Self::FOLLOWER_NOOP_ID
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_handle(
        artifact_id: impl Into<String>,
        media_type: impl Into<String>,
        width: u32,
        height: u32,
        fps: RationalFps,
        frame_count: u32,
        duration_ms: u64,
        has_audio: bool,
        content_digest: [u8; 32],
        byte_len: u64,
        byte_grant: Option<String>,
    ) -> AuthorResult<Self> {
        let artifact_id = artifact_id.into();
        validate_artifact_id("Video::from_handle", &artifact_id)?;
        if width == 0 || height == 0 || fps.num == 0 || fps.den == 0 {
            return Err(AuthorError::InvalidShape {
                op: "Video::from_handle".into(),
                detail: format!(
                    "invalid video geometry {width}x{height} fps={}/{}",
                    fps.num, fps.den
                ),
            });
        }
        Ok(Self {
            artifact_id,
            media_type: media_type.into(),
            width,
            height,
            fps,
            frame_count,
            duration_ms,
            has_audio,
            content_digest,
            byte_len,
            byte_grant,
            frame_times_us: Vec::new(),
        })
    }

    /// Attach explicit per-frame timestamps in seconds (must be empty or match `frame_count`).
    pub fn with_frame_times_secs(mut self, times_secs: &[f64]) -> AuthorResult<Self> {
        if !times_secs.is_empty() && times_secs.len() != self.frame_count as usize {
            return Err(AuthorError::InvalidOp {
                op: "Video::with_frame_times_secs".into(),
                detail: format!(
                    "frame_times len {} != frame_count {}",
                    times_secs.len(),
                    self.frame_count
                ),
            });
        }
        let mut us = Vec::with_capacity(times_secs.len());
        for (i, &t) in times_secs.iter().enumerate() {
            if !t.is_finite() || t < 0.0 {
                return Err(AuthorError::InvalidOp {
                    op: "Video::with_frame_times_secs".into(),
                    detail: format!("non-finite or negative frame_times[{i}]={t}"),
                });
            }
            us.push((t * 1_000_000.0).round() as u64);
        }
        if let Some(&last_us) = us.last() {
            self.duration_ms = self.duration_ms.max(last_us / 1000);
        }
        self.frame_times_us = us;
        Ok(self)
    }

    /// Explicit per-frame timestamps in seconds when attached (empty for uniform `fps` clips).
    pub fn frame_times_secs(&self) -> Vec<f64> {
        self.frame_times_us
            .iter()
            .map(|&us| (us as f64) * 1e-6)
            .collect()
    }

    #[inline]
    pub fn width(&self) -> u32 {
        self.width
    }
    #[inline]
    pub fn height(&self) -> u32 {
        self.height
    }
    #[inline]
    pub fn fps(&self) -> RationalFps {
        self.fps
    }
    #[inline]
    pub fn frame_count(&self) -> u32 {
        self.frame_count
    }
    #[inline]
    pub fn duration_ms(&self) -> u64 {
        self.duration_ms
    }
    #[inline]
    pub fn has_audio(&self) -> bool {
        self.has_audio
    }
}

impl Artifact for Video {
    fn artifact_id(&self) -> &str {
        &self.artifact_id
    }
    fn media_type(&self) -> &str {
        &self.media_type
    }
    fn content_digest(&self) -> [u8; 32] {
        self.content_digest
    }
    fn byte_len(&self) -> u64 {
        self.byte_len
    }
    fn byte_grant(&self) -> Option<&str> {
        self.byte_grant.as_deref()
    }
    fn artifact_kind(&self) -> ArtifactKind {
        ArtifactKind::Video
    }
}

impl InputFieldSchema for Video {
    fn field_type_json() -> serde_json::Value {
        serde_json::json!({ "asset": "video" })
    }
    fn media_kind() -> Option<MediaKind> {
        Some(MediaKind::Video)
    }
    fn parse_wire_field(field: &str, value: serde_json::Value) -> Result<Self, SchemaError> {
        let v: Self = serde_json::from_value(value).map_err(|e| SchemaError::InvalidType {
            field: field.to_owned(),
            message: e.to_string(),
        })?;
        v.validate_field(field)?;
        Ok(v)
    }
    fn validate_field(&self, field: &str) -> Result<(), SchemaError> {
        validate_artifact_id(field, &self.artifact_id).map_err(|e| SchemaError::Custom {
            field: field.to_owned(),
            message: e.to_string(),
        })
    }
}

/// Immutable typed audio artifact handle (`API-REVISION.md` A11).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Audio {
    artifact_id: String,
    media_type: String,
    sample_rate: u32,
    channels: u16,
    duration_ms: u64,
    #[serde(with = "serde_hex_digest")]
    content_digest: [u8; 32],
    byte_len: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    byte_grant: Option<String>,
}

impl Audio {
    #[allow(clippy::too_many_arguments)]
    pub fn from_handle(
        artifact_id: impl Into<String>,
        media_type: impl Into<String>,
        sample_rate: u32,
        channels: u16,
        duration_ms: u64,
        content_digest: [u8; 32],
        byte_len: u64,
        byte_grant: Option<String>,
    ) -> AuthorResult<Self> {
        let artifact_id = artifact_id.into();
        validate_artifact_id("Audio::from_handle", &artifact_id)?;
        if sample_rate == 0 || channels == 0 {
            return Err(AuthorError::InvalidShape {
                op: "Audio::from_handle".into(),
                detail: format!("invalid audio params rate={sample_rate} channels={channels}"),
            });
        }
        Ok(Self {
            artifact_id,
            media_type: media_type.into(),
            sample_rate,
            channels,
            duration_ms,
            content_digest,
            byte_len,
            byte_grant,
        })
    }

    #[inline]
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }
    #[inline]
    pub fn channels(&self) -> u16 {
        self.channels
    }
    #[inline]
    pub fn duration_ms(&self) -> u64 {
        self.duration_ms
    }
}

impl Artifact for Audio {
    fn artifact_id(&self) -> &str {
        &self.artifact_id
    }
    fn media_type(&self) -> &str {
        &self.media_type
    }
    fn content_digest(&self) -> [u8; 32] {
        self.content_digest
    }
    fn byte_len(&self) -> u64 {
        self.byte_len
    }
    fn byte_grant(&self) -> Option<&str> {
        self.byte_grant.as_deref()
    }
    fn artifact_kind(&self) -> ArtifactKind {
        ArtifactKind::Audio
    }
}

impl InputFieldSchema for Audio {
    fn field_type_json() -> serde_json::Value {
        serde_json::json!({ "asset": "audio" })
    }
    fn media_kind() -> Option<MediaKind> {
        Some(MediaKind::Audio)
    }
    fn parse_wire_field(field: &str, value: serde_json::Value) -> Result<Self, SchemaError> {
        let a: Self = serde_json::from_value(value).map_err(|e| SchemaError::InvalidType {
            field: field.to_owned(),
            message: e.to_string(),
        })?;
        a.validate_field(field)?;
        Ok(a)
    }
    fn validate_field(&self, field: &str) -> Result<(), SchemaError> {
        validate_artifact_id(field, &self.artifact_id).map_err(|e| SchemaError::Custom {
            field: field.to_owned(),
            message: e.to_string(),
        })
    }
}

/// Immutable text artifact handle (`API-REVISION.md` A11).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Text {
    artifact_id: String,
    media_type: String,
    char_len: usize,
    #[serde(with = "serde_hex_digest")]
    content_digest: [u8; 32],
    byte_len: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    byte_grant: Option<String>,
}

impl Text {
    pub fn from_handle(
        artifact_id: impl Into<String>,
        media_type: impl Into<String>,
        char_len: usize,
        content_digest: [u8; 32],
        byte_len: u64,
        byte_grant: Option<String>,
    ) -> AuthorResult<Self> {
        let artifact_id = artifact_id.into();
        validate_artifact_id("Text::from_handle", &artifact_id)?;
        Ok(Self {
            artifact_id,
            media_type: media_type.into(),
            char_len,
            content_digest,
            byte_len,
            byte_grant,
        })
    }

    #[inline]
    pub fn char_len(&self) -> usize {
        self.char_len
    }
}

impl Artifact for Text {
    fn artifact_id(&self) -> &str {
        &self.artifact_id
    }
    fn media_type(&self) -> &str {
        &self.media_type
    }
    fn content_digest(&self) -> [u8; 32] {
        self.content_digest
    }
    fn byte_len(&self) -> u64 {
        self.byte_len
    }
    fn byte_grant(&self) -> Option<&str> {
        self.byte_grant.as_deref()
    }
    fn artifact_kind(&self) -> ArtifactKind {
        ArtifactKind::Text
    }
}

impl InputFieldSchema for Text {
    fn field_type_json() -> serde_json::Value {
        serde_json::json!({ "asset": "text" })
    }
    fn parse_wire_field(field: &str, value: serde_json::Value) -> Result<Self, SchemaError> {
        let t: Self = serde_json::from_value(value).map_err(|e| SchemaError::InvalidType {
            field: field.to_owned(),
            message: e.to_string(),
        })?;
        t.validate_field(field)?;
        Ok(t)
    }
    fn validate_field(&self, field: &str) -> Result<(), SchemaError> {
        validate_artifact_id(field, &self.artifact_id).map_err(|e| SchemaError::Custom {
            field: field.to_owned(),
            message: e.to_string(),
        })
    }
}

/// Package-declared semantic tensor artifact space validated on `export`, `import_artifact`, and
/// child calls (e.g. `TensorSpace::new("minimax-h3/video-latent@1", DType::Bf16, 5)`)
/// (`API-REVISION.md` A11).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TensorSpace {
    pub tag: &'static str,
    pub dtype: DType,
    pub rank: usize,
}

impl TensorSpace {
    #[inline]
    pub const fn new(tag: &'static str, dtype: DType, rank: usize) -> Self {
        Self { tag, dtype, rank }
    }

    /// Validate that `desc` conforms to this declared tensor space.
    pub fn validate_desc(&self, op: &str, desc: &TensorDesc) -> AuthorResult<()> {
        if desc.dtype != self.dtype {
            return Err(AuthorError::InvalidOp {
                op: op.into(),
                detail: format!(
                    "tensor space '{}' expects dtype {}, got {}",
                    self.tag, self.dtype, desc.dtype
                ),
            });
        }
        if desc.shape.len() != self.rank {
            return Err(AuthorError::InvalidShape {
                op: op.into(),
                detail: format!(
                    "tensor space '{}' expects rank {}, got shape {:?}",
                    self.tag, self.rank, desc.shape
                ),
            });
        }
        Ok(())
    }
}

/// Immutable typed tensor artifact handle (`API-REVISION.md` A11, `cr-434` §4).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TensorArtifact {
    artifact_id: String,
    space_tag: String,
    desc: TensorDesc,
    #[serde(with = "serde_hex_digest")]
    content_digest: [u8; 32],
    byte_len: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    byte_grant: Option<String>,
}

impl TensorArtifact {
    pub fn from_handle(
        artifact_id: impl Into<String>,
        space_tag: impl Into<String>,
        desc: TensorDesc,
        content_digest: [u8; 32],
        byte_len: u64,
        byte_grant: Option<String>,
    ) -> AuthorResult<Self> {
        let artifact_id = artifact_id.into();
        validate_artifact_id("TensorArtifact::from_handle", &artifact_id)?;
        Ok(Self {
            artifact_id,
            space_tag: space_tag.into(),
            desc,
            content_digest,
            byte_len,
            byte_grant,
        })
    }

    #[inline]
    pub fn space_tag(&self) -> &str {
        &self.space_tag
    }
    #[inline]
    pub fn desc(&self) -> &TensorDesc {
        &self.desc
    }
    #[inline]
    pub fn shape(&self) -> &[usize] {
        &self.desc.shape
    }
    #[inline]
    pub fn dtype(&self) -> DType {
        self.desc.dtype
    }
}

impl Artifact for TensorArtifact {
    fn artifact_id(&self) -> &str {
        &self.artifact_id
    }
    fn media_type(&self) -> &str {
        "application/vnd.cozy.tensor"
    }
    fn content_digest(&self) -> [u8; 32] {
        self.content_digest
    }
    fn byte_len(&self) -> u64 {
        self.byte_len
    }
    fn byte_grant(&self) -> Option<&str> {
        self.byte_grant.as_deref()
    }
    fn artifact_kind(&self) -> ArtifactKind {
        ArtifactKind::Tensor
    }
}

impl InputFieldSchema for TensorArtifact {
    fn field_type_json() -> serde_json::Value {
        serde_json::json!({ "asset": "tensor" })
    }
    fn parse_wire_field(field: &str, value: serde_json::Value) -> Result<Self, SchemaError> {
        let t: Self = serde_json::from_value(value).map_err(|e| SchemaError::InvalidType {
            field: field.to_owned(),
            message: e.to_string(),
        })?;
        t.validate_field(field)?;
        Ok(t)
    }
    fn validate_field(&self, field: &str) -> Result<(), SchemaError> {
        validate_artifact_id(field, &self.artifact_id).map_err(|e| SchemaError::Custom {
            field: field.to_owned(),
            message: e.to_string(),
        })
    }
}

// ============================================================================
// Host Image Views, Pixel Specs, Image Encode, Video/Audio Streaming Specs
// ============================================================================

/// Pixel layout of a decoded host-side [`HostImage`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HostPixelFormat {
    Rgb8,
    Rgba8,
    Mask8,
    RgbF32,
    RgbaF32,
}

impl HostPixelFormat {
    pub const fn bytes_per_pixel(self) -> usize {
        match self {
            Self::Mask8 => 1,
            Self::Rgb8 => 3,
            Self::Rgba8 => 4,
            Self::RgbF32 => 12,
            Self::RgbaF32 => 16,
        }
    }
}

/// Decoded CPU image view returned by `req.open_image` and accepted by `req.image_from_host`
/// (`API-REVISION.md` A11).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostImage {
    width: u32,
    height: u32,
    format: HostPixelFormat,
    bytes: Vec<u8>,
}

impl HostImage {
    pub fn new(
        width: u32,
        height: u32,
        format: HostPixelFormat,
        bytes: Vec<u8>,
    ) -> AuthorResult<Self> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(format.bytes_per_pixel()))
            .ok_or_else(|| AuthorError::InvalidShape {
                op: "HostImage::new".into(),
                detail: "image byte size overflow".into(),
            })?;
        if width == 0 || height == 0 || bytes.len() != expected {
            return Err(AuthorError::InvalidShape {
                op: "HostImage::new".into(),
                detail: format!(
                    "expected {expected} bytes for {width}x{height} {format:?}, got {}",
                    bytes.len()
                ),
            });
        }
        Ok(Self {
            width,
            height,
            format,
            bytes,
        })
    }

    pub fn from_rgb8(width: u32, height: u32, bytes: Vec<u8>) -> AuthorResult<Self> {
        Self::new(width, height, HostPixelFormat::Rgb8, bytes)
    }

    pub fn from_rgba8(width: u32, height: u32, bytes: Vec<u8>) -> AuthorResult<Self> {
        Self::new(width, height, HostPixelFormat::Rgba8, bytes)
    }

    pub fn from_mask8(width: u32, height: u32, bytes: Vec<u8>) -> AuthorResult<Self> {
        Self::new(width, height, HostPixelFormat::Mask8, bytes)
    }

    #[inline]
    pub fn width(&self) -> u32 {
        self.width
    }
    #[inline]
    pub fn height(&self) -> u32 {
        self.height
    }
    #[inline]
    pub fn size(&self) -> [u32; 2] {
        [self.width, self.height]
    }
    #[inline]
    pub fn format(&self) -> HostPixelFormat {
        self.format
    }
    #[inline]
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }
    #[inline]
    pub fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }

    /// Split into `(rgb8, optional_alpha8)` without lossy conversion.
    pub fn split_alpha(&self) -> AuthorResult<(Self, Option<Vec<u8>>)> {
        let pixels = (self.width as usize) * (self.height as usize);
        match self.format {
            HostPixelFormat::Rgb8 => Ok((self.clone(), None)),
            HostPixelFormat::Rgba8 => {
                let mut rgb = Vec::with_capacity(pixels * 3);
                let mut alpha = Vec::with_capacity(pixels);
                for px in self.bytes.chunks_exact(4) {
                    rgb.extend_from_slice(&px[..3]);
                    alpha.push(px[3]);
                }
                Ok((Self::from_rgb8(self.width, self.height, rgb)?, Some(alpha)))
            }
            HostPixelFormat::Mask8 => {
                let mut rgb = Vec::with_capacity(pixels * 3);
                for &v in &self.bytes {
                    rgb.extend_from_slice(&[v, v, v]);
                }
                Ok((Self::from_rgb8(self.width, self.height, rgb)?, None))
            }
            other => Err(AuthorError::Unsupported {
                op: "HostImage::split_alpha".into(),
                detail: format!("split_alpha unsupported for {other:?}"),
            }),
        }
    }

    /// Convert into interleaved RGB8 bytes (compositing straight alpha over white when present).
    pub fn to_rgb8(&self) -> AuthorResult<Vec<u8>> {
        let pixels = (self.width as usize) * (self.height as usize);
        match self.format {
            HostPixelFormat::Rgb8 => Ok(self.bytes.clone()),
            HostPixelFormat::Rgba8 => Ok(strassen_media::image::composite_rgba8_over_white(
                &self.bytes,
            )),
            HostPixelFormat::Mask8 => {
                let mut rgb = Vec::with_capacity(pixels * 3);
                for &v in &self.bytes {
                    rgb.extend_from_slice(&[v, v, v]);
                }
                Ok(rgb)
            }
            HostPixelFormat::RgbF32 => {
                let mut rgb = Vec::with_capacity(pixels * 3);
                for c in self.bytes.chunks_exact(4) {
                    let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    rgb.push((v.clamp(0.0, 1.0) * 255.0).round() as u8);
                }
                Ok(rgb)
            }
            HostPixelFormat::RgbaF32 => {
                let mut rgb = Vec::with_capacity(pixels * 3);
                for px in self.bytes.chunks_exact(16) {
                    let a = f32::from_le_bytes([px[12], px[13], px[14], px[15]]).clamp(0.0, 1.0);
                    for ch in 0..3 {
                        let c = &px[ch * 4..(ch + 1) * 4];
                        let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]).clamp(0.0, 1.0);
                        let blended = v * a + (1.0 - a);
                        rgb.push((blended.clamp(0.0, 1.0) * 255.0).round() as u8);
                    }
                }
                Ok(rgb)
            }
        }
    }

    /// Convert this [`HostImage`] into tightly packed interleaved RGBA8 bytes (`width * height * 4`).
    pub fn to_rgba8(&self) -> AuthorResult<Vec<u8>> {
        let pixels = (self.width as usize) * (self.height as usize);
        match self.format {
            HostPixelFormat::Rgba8 => Ok(self.bytes.clone()),
            HostPixelFormat::Rgb8 => {
                let mut rgba = Vec::with_capacity(pixels * 4);
                for px in self.bytes.chunks_exact(3) {
                    rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
                }
                Ok(rgba)
            }
            HostPixelFormat::Mask8 => {
                let mut rgba = Vec::with_capacity(pixels * 4);
                for &v in &self.bytes {
                    rgba.extend_from_slice(&[v, v, v, 255]);
                }
                Ok(rgba)
            }
            HostPixelFormat::RgbF32 => {
                let mut rgba = Vec::with_capacity(pixels * 4);
                for px in self.bytes.chunks_exact(12) {
                    for ch in 0..3 {
                        let c = &px[ch * 4..(ch + 1) * 4];
                        let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                        rgba.push((v.clamp(0.0, 1.0) * 255.0).round() as u8);
                    }
                    rgba.push(255);
                }
                Ok(rgba)
            }
            HostPixelFormat::RgbaF32 => {
                let mut rgba = Vec::with_capacity(pixels * 4);
                for c in self.bytes.chunks_exact(4) {
                    let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    rgba.push((v.clamp(0.0, 1.0) * 255.0).round() as u8);
                }
                Ok(rgba)
            }
        }
    }

    /// Convert this [`HostImage`] into a device-importable [`HostTensor`] obeying `px`.
    pub fn to_host_tensor(&self, px: &PixelSpec) -> AuthorResult<HostTensor> {
        let w = self.width as usize;
        let h = self.height as usize;
        let hw = w * h;
        let out_channels = match (self.format, px.alpha) {
            (HostPixelFormat::Mask8, _) => 1usize,
            (HostPixelFormat::Rgba8 | HostPixelFormat::RgbaF32, AlphaMode::Keep) => 4usize,
            _ => 3usize,
        };
        let scale = |unit_01: f32| -> f32 {
            match px.range {
                PixelRange::ZeroToOne => unit_01,
                PixelRange::NegOneToOne => unit_01 * 2.0 - 1.0,
                PixelRange::ZeroTo255 => unit_01 * 255.0,
            }
        };

        let mut hwc = Vec::with_capacity(hw * out_channels);
        match self.format {
            HostPixelFormat::Rgb8 => {
                for px_bytes in self.bytes.chunks_exact(3) {
                    for &b in px_bytes {
                        hwc.push(scale(f32::from(b) / 255.0));
                    }
                }
            }
            HostPixelFormat::Rgba8 => {
                for px_bytes in self.bytes.chunks_exact(4) {
                    let a = f32::from(px_bytes[3]) / 255.0;
                    for &b in &px_bytes[..3] {
                        let c = f32::from(b) / 255.0;
                        let blended = match px.alpha {
                            AlphaMode::CompositeWhite => c * a + (1.0 - a),
                            AlphaMode::CompositeBlack => c * a,
                            AlphaMode::Drop | AlphaMode::Keep => c,
                        };
                        hwc.push(scale(blended));
                    }
                    if out_channels == 4 {
                        hwc.push(scale(a));
                    }
                }
            }
            HostPixelFormat::Mask8 => {
                for &b in &self.bytes {
                    hwc.push(scale(f32::from(b) / 255.0));
                }
            }
            HostPixelFormat::RgbF32 => {
                for c in self.bytes.chunks_exact(4) {
                    let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    hwc.push(scale(v));
                }
            }
            HostPixelFormat::RgbaF32 => {
                for px_bytes in self.bytes.chunks_exact(16) {
                    let mut vals = [0.0f32; 4];
                    for ch in 0..4 {
                        let c = &px_bytes[ch * 4..(ch + 1) * 4];
                        vals[ch] = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    }
                    let a = vals[3];
                    for ch in 0..3 {
                        let blended = match px.alpha {
                            AlphaMode::CompositeWhite => vals[ch] * a + (1.0 - a),
                            AlphaMode::CompositeBlack => vals[ch] * a,
                            AlphaMode::Drop | AlphaMode::Keep => vals[ch],
                        };
                        hwc.push(scale(blended));
                    }
                    if out_channels == 4 {
                        hwc.push(scale(a));
                    }
                }
            }
        }

        match px.layout {
            Layout::Nhwc => {
                let t = HostTensor::from_f32_as(&hwc, [1, h, w, out_channels], px.dtype)?;
                Ok(t.with_layout(Layout::Nhwc))
            }
            _ => {
                let mut chw = vec![0.0_f32; out_channels * hw];
                for y in 0..h {
                    for x in 0..w {
                        let pix = y * w + x;
                        for c in 0..out_channels {
                            chw[c * hw + pix] = hwc[pix * out_channels + c];
                        }
                    }
                }
                let t = HostTensor::from_f32_as(&chw, [1, out_channels, h, w], px.dtype)?;
                Ok(t.with_layout(Layout::Nchw))
            }
        }
    }
}

/// Numeric range convention for image pixel tensors (`API-REVISION.md` A11).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PixelRange {
    ZeroToOne,
    #[default]
    NegOneToOne,
    ZeroTo255,
}

/// Alpha handling policy when importing images into tensors (`API-REVISION.md` A11).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AlphaMode {
    #[default]
    Drop,
    Keep,
    CompositeWhite,
    CompositeBlack,
}

/// Pixel conversion specification passed to `req.import_image(&img, &spec)` (`API-REVISION.md` A11).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PixelSpec {
    pub layout: Layout,
    pub dtype: DType,
    pub range: PixelRange,
    pub alpha: AlphaMode,
}

impl PixelSpec {
    pub const fn nchw_f32_neg1_1() -> Self {
        Self {
            layout: Layout::Nchw,
            dtype: DType::F32,
            range: PixelRange::NegOneToOne,
            alpha: AlphaMode::Drop,
        }
    }

    pub const fn nchw_bf16_neg1_1() -> Self {
        Self {
            layout: Layout::Nchw,
            dtype: DType::Bf16,
            range: PixelRange::NegOneToOne,
            alpha: AlphaMode::Drop,
        }
    }

    pub const fn nchw_f32_zero_one() -> Self {
        Self {
            layout: Layout::Nchw,
            dtype: DType::F32,
            range: PixelRange::ZeroToOne,
            alpha: AlphaMode::Drop,
        }
    }

    pub const fn with_alpha(mut self, alpha: AlphaMode) -> Self {
        self.alpha = alpha;
        self
    }
}

/// Channel layout encoded by `req.image` / `req.image_from_host` (`API-REVISION.md` A11).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ImageChannels {
    Rgb,
    #[default]
    Rgba,
    Mask,
}

/// Output image container codec (`API-REVISION.md` A11).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ImageCodec {
    #[default]
    Webp,
    Png,
    Jpeg,
}

impl ImageCodec {
    pub const fn media_type(self) -> &'static str {
        match self {
            Self::Webp => "image/webp",
            Self::Png => "image/png",
            Self::Jpeg => "image/jpeg",
        }
    }
}

/// Encoding parameters passed to `req.image(&pixels, &enc)` and `req.image_from_host` (`API-REVISION.md` A11).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ImageEncode {
    pub channels: ImageChannels,
    pub codec: ImageCodec,
    pub range: PixelRange,
}

impl ImageEncode {
    /// Default lossless RGBA WebP (`ImageChannels::Rgba`, `[-1, 1]` tensor range).
    pub const fn webp() -> Self {
        Self {
            channels: ImageChannels::Rgba,
            codec: ImageCodec::Webp,
            range: PixelRange::NegOneToOne,
        }
    }

    pub const fn rgba_webp() -> Self {
        Self::webp()
    }

    /// Explicit 3-channel RGB WebP (no alpha channel).
    pub const fn rgb_webp() -> Self {
        Self {
            channels: ImageChannels::Rgb,
            codec: ImageCodec::Webp,
            range: PixelRange::NegOneToOne,
        }
    }

    /// Default 4-channel RGBA PNG (`ImageChannels::Rgba`, `[-1, 1]` tensor range).
    pub const fn png() -> Self {
        Self {
            channels: ImageChannels::Rgba,
            codec: ImageCodec::Png,
            range: PixelRange::NegOneToOne,
        }
    }

    pub const fn rgba_png() -> Self {
        Self {
            channels: ImageChannels::Rgba,
            codec: ImageCodec::Png,
            range: PixelRange::ZeroToOne,
        }
    }

    /// Explicit 3-channel RGB PNG (no alpha channel).
    pub const fn rgb_png() -> Self {
        Self {
            channels: ImageChannels::Rgb,
            codec: ImageCodec::Png,
            range: PixelRange::NegOneToOne,
        }
    }

    pub const fn mask_png() -> Self {
        Self {
            channels: ImageChannels::Mask,
            codec: ImageCodec::Png,
            range: PixelRange::ZeroToOne,
        }
    }

    pub const fn with_range(mut self, range: PixelRange) -> Self {
        self.range = range;
        self
    }
}

/// Probed metadata of an opened video stream (`API-REVISION.md` A11).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct VideoInfo {
    pub width: u32,
    pub height: u32,
    pub fps: RationalFps,
    pub frame_count: u32,
    pub duration_ms: u64,
    pub has_audio: bool,
}

/// Output video container specification passed to `req.video_writer(&spec)` (`API-REVISION.md` A11).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VideoSpec {
    pub width: u32,
    pub height: u32,
    pub fps: RationalFps,
    pub media_type: String,
    pub pixel_range: PixelRange,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio: Option<Audio>,
}

impl VideoSpec {
    pub fn mp4(width: u32, height: u32, fps: RationalFps) -> Self {
        Self {
            width,
            height,
            fps,
            media_type: "video/mp4".into(),
            pixel_range: PixelRange::NegOneToOne,
            audio: None,
        }
    }

    pub fn with_audio(mut self, audio: Audio) -> Self {
        self.audio = Some(audio);
        self
    }
}

/// Output audio encoding specification passed to `req.audio(&wave, &spec)` (`API-REVISION.md` A11).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AudioSpec {
    pub sample_rate: u32,
    pub channels: u16,
    pub media_type: String,
}

impl AudioSpec {
    pub fn wav(sample_rate: u32, channels: u16) -> Self {
        Self {
            sample_rate,
            channels,
            media_type: "audio/wav".into(),
        }
    }
}

#[derive(Debug, Clone)]
struct VideoFrameEntry {
    offset: u64,
    byte_len: usize,
    desc: TensorDesc,
}

#[derive(Debug)]
enum Frames {
    /// Of a call without a folder.
    Memory(Vec<u8>),
    /// In the call's own folder, so a long video never has all its frames in host RAM.
    File(PathBuf),
}

/// The frames behind [`VideoReader`] and [`VideoWriter`], one after the other.
#[derive(Debug)]
pub(crate) struct VideoSpool {
    frames: Frames,
    entries: Vec<VideoFrameEntry>,
    total_bytes: u64,
    /// The host budget's share of frames a call wrote and that stay in memory.
    reserved: Vec<PinnedHostReservation>,
}

impl Drop for VideoSpool {
    fn drop(&mut self) {
        if let Frames::File(path) = &self.frames {
            let _ = std::fs::remove_file(path);
        }
    }
}

impl VideoSpool {
    /// An empty one, in `folder` or, with none, in memory.
    fn new(folder: Option<&Path>) -> AuthorResult<Self> {
        let frames = match folder {
            None => Frames::Memory(Vec::new()),
            Some(folder) => {
                let path = folder.join(format!("video-{}-{}.frames", std::process::id(), NEXT_VIDEO_SPOOL_SEQ.fetch_add(1, Ordering::Relaxed)));
                File::create_new(&path).map_err(|e| Self::failed("create", e))?;
                Frames::File(path)
            }
        };
        Ok(Self { frames, entries: Vec::new(), total_bytes: 0, reserved: Vec::new() })
    }

    fn failed(what: &str, error: std::io::Error) -> AuthorError {
        AuthorError::InvalidOp {
            op: "VideoSpool".into(),
            detail: format!("failed to {what} the video's frames: {error}"),
        }
    }

    fn push(&mut self, frames: &[HostTensor]) -> AuthorResult<()> {
        let mut file;
        let out: &mut dyn Write = match &mut self.frames {
            Frames::Memory(held) => {
                held.reserve(frames.iter().map(HostTensor::byte_len).sum());
                held
            }
            Frames::File(path) => {
                file = OpenOptions::new().append(true).open(path).map_err(|e| Self::failed("open", e))?;
                &mut file
            }
        };
        for frame in frames {
            out.write_all(frame.bytes()).map_err(|e| Self::failed("write", e))?;
            self.entries.push(VideoFrameEntry {
                offset: self.total_bytes,
                byte_len: frame.byte_len(),
                desc: frame.desc().clone(),
            });
            self.total_bytes += frame.byte_len() as u64;
        }
        Ok(())
    }

    /// What of it is in host RAM.
    fn host_bytes(&self) -> usize {
        match &self.frames {
            Frames::Memory(held) => held.len(),
            Frames::File(_) => 0,
        }
    }

    fn read(&self, offset: u64, bytes: usize) -> AuthorResult<Vec<u8>> {
        match &self.frames {
            Frames::Memory(held) => Ok(held[offset as usize..][..bytes].to_vec()),
            Frames::File(path) => {
                let mut read = vec![0u8; bytes];
                let mut file = File::open(path).map_err(|e| Self::failed("open", e))?;
                file.seek(SeekFrom::Start(offset)).and_then(|_| file.read_exact(&mut read)).map_err(|e| Self::failed("read", e))?;
                Ok(read)
            }
        }
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    pub(crate) fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    pub(crate) fn window_byte_len(&self, range: std::ops::Range<usize>) -> AuthorResult<usize> {
        if range.start > range.end || range.end > self.entries.len() {
            return Err(AuthorError::InvalidShape {
                op: "VideoReader::frames".into(),
                detail: format!(
                    "frame range {:?} out of bounds for {} frames",
                    range,
                    self.entries.len()
                ),
            });
        }
        let mut total = 0usize;
        for entry in &self.entries[range] {
            total = total
                .checked_add(entry.byte_len)
                .ok_or_else(|| AuthorError::InvalidShape {
                    op: "VideoReader::frames".into(),
                    detail: "video window byte size overflow".into(),
                })?;
        }
        Ok(total)
    }

    pub(crate) fn read_frame(&self, index: usize) -> AuthorResult<HostTensor> {
        let entry = self
            .entries
            .get(index)
            .ok_or_else(|| AuthorError::InvalidShape {
                op: "VideoReader::frame".into(),
                detail: format!(
                    "frame index {index} out of bounds for {} frames",
                    self.entries.len()
                ),
            })?;
        let buf = self.read(entry.offset, entry.byte_len)?;
        HostTensor::from_raw(entry.desc.clone(), buf)
    }

    pub(crate) fn read_window(
        &self,
        range: std::ops::Range<usize>,
    ) -> AuthorResult<Vec<HostTensor>> {
        if range.start > range.end || range.end > self.entries.len() {
            return Err(AuthorError::InvalidShape {
                op: "VideoReader::frames_window".into(),
                detail: format!(
                    "frame range {:?} out of bounds for {} frames",
                    range,
                    self.entries.len()
                ),
            });
        }
        range.map(|index| self.read_frame(index)).collect()
    }

    /// Read ONLY `range` into a single contiguous stacked [`HostTensor`] (`review-5400-delta` A13).
    pub(crate) fn read_window_stacked(
        &self,
        range: std::ops::Range<usize>,
    ) -> AuthorResult<HostTensor> {
        let total_bytes = self.window_byte_len(range.clone())?;
        if range.is_empty() {
            return Err(AuthorError::InvalidShape {
                op: "VideoReader::frames".into(),
                detail: "frame range must be non-empty".into(),
            });
        }
        let first_desc = &self.entries[range.start].desc;
        for entry in &self.entries[range.clone()] {
            if entry.desc != *first_desc {
                return Err(AuthorError::InvalidShape {
                    op: "VideoReader::frames".into(),
                    detail: format!(
                        "heterogeneous frame descriptors in video window: {:?} vs {:?}",
                        first_desc, entry.desc
                    ),
                });
            }
        }
        let t = range.len();
        let (stacked_shape, stacked_layout) = match first_desc.shape.as_slice() {
            [1, c, h, w] => (vec![t, *c, *h, *w], Layout::Nchw),
            [c, h, w] => (vec![t, *c, *h, *w], Layout::Nchw),
            other => {
                let mut s = Vec::with_capacity(other.len() + 1);
                s.push(t);
                s.extend_from_slice(other);
                (s, Layout::Contiguous)
            }
        };
        let buf = self.read(self.entries[range.start].offset, total_bytes)?;
        HostTensor::from_raw(
            TensorDesc::new(stacked_shape, first_desc.dtype, stacked_layout),
            buf,
        )
    }
}

/// Windowed host video reader returned by `req.open_video(&video)` (`API-REVISION.md` A11,
/// `review-5400-delta` A13).
///
/// Backed by an indexed [`VideoSpool`]; [`Self::frames`] reads ONLY the requested window on demand under `varena::PinnedHostBudget`.
/// Borrows NO `&mut Request<'r>` so callers can read frame windows alongside `req.advance` /
/// `req.compute` calls.
pub struct VideoReader<'r> {
    request_nonce: u64,
    info: VideoInfo,
    spool: Arc<VideoSpool>,
    audio: Option<Audio>,
    host_budget: Arc<PinnedHostBudget>,
    host: Option<SharedHost<'r>>,
    _brand: Brand<'r>,
}

impl<'r> VideoReader<'r> {
    pub(crate) fn new(
        request_nonce: u64,
        info: VideoInfo,
        spool: Arc<VideoSpool>,
        audio: Option<Audio>,
        host_budget: Arc<PinnedHostBudget>,
        host: Option<SharedHost<'r>>,
    ) -> Self {
        Self {
            request_nonce,
            info,
            spool,
            audio,
            host_budget,
            host,
            _brand: PhantomData,
        }
    }

    #[inline]
    pub fn info(&self) -> &VideoInfo {
        &self.info
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.spool.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.spool.is_empty()
    }

    #[inline]
    pub fn audio(&self) -> Option<&Audio> {
        self.audio.as_ref()
    }

    /// Read one host frame by index on demand without loading the full clip into memory.
    pub fn frame(&self, index: usize) -> AuthorResult<HostTensor> {
        self.spool.read_frame(index)
    }

    /// Read a contiguous frame window `[range.start..range.end]` as host frames on demand.
    pub fn frames_window(&self, range: std::ops::Range<usize>) -> AuthorResult<Vec<HostTensor>> {
        self.spool.read_window(range)
    }

    /// Read ONLY `range` on demand under `varena::PinnedHostBudget` and upload the
    /// stacked window tensor `[T, C, H, W]` onto the request's compute device
    /// (`review-5400-delta` A13).
    pub fn frames(&mut self, range: std::ops::Range<usize>) -> Pending<'r, Tensor<'r>> {
        let res = (|| {
            let host = self.host.as_ref().ok_or_else(|| AuthorError::InvalidOp {
                op: "VideoReader::frames".into(),
                detail: "VideoReader was opened without a RequestHost; use frames_window for host access".into(),
            })?;
            let window_bytes = self.spool.window_byte_len(range.clone())?;
            let _resv = self.host_budget.try_reserve(window_bytes).ok_or_else(|| {
                ExecError::out_of_ram(ShortAt::Frames, format!("VideoReader::frames({range:?})"), window_bytes, &self.host_budget)
            })?;
            let stacked = self.spool.read_window_stacked(range)?;
            let lin = crate::author::facade::lineage_for_host_tensor(
                "video.frames",
                &stacked,
                None,
            );
            let (rec, req_id, drop_queue) = {
                let mut h = host.borrow_mut();
                h.reclaim_dropped_handles();
                let rec = h.import_host_tensor(stacked)?;
                let req_id = h.request_id();
                let dq = h.drop_queue();
                (rec, req_id, dq)
            };
            Ok(Tensor::from_handle_record(
                rec,
                req_id,
                self.request_nonce,
                drop_queue,
                Some(lin),
            ))
        })();
        Pending::ready(res)
    }
}

struct VideoWriterInner {
    spec: VideoSpec,
    host_budget: Arc<PinnedHostBudget>,
    chunk_flush_bytes: usize,
    chunk_frames: Vec<HostTensor>,
    chunk_reservations: Vec<PinnedHostReservation>,
    buffered_bytes: usize,
    /// Taken by `finish`.
    spool: Option<VideoSpool>,
    hasher: Sha256,
    frame_count: u32,
    audio: Option<Audio>,
    finished: bool,
}

impl VideoWriterInner {
    fn flush_chunk(&mut self) -> AuthorResult<()> {
        let frames = std::mem::take(&mut self.chunk_frames);
        let reservations = std::mem::take(&mut self.chunk_reservations);
        self.buffered_bytes = 0;
        if let Some(spool) = self.spool.as_mut().filter(|_| !frames.is_empty()) {
            spool.push(&frames)?;
            if matches!(spool.frames, Frames::Memory(_)) {
                spool.reserved.extend(reservations);
            }
        }
        Ok(())
    }
}

/// Streaming video writer returned by `req.video_writer(&spec)` (`API-REVISION.md` A11,
/// `review-5400-delta` A13).
///
/// Charges buffered frame bytes against `varena::PinnedHostBudget`, flushes bounded chunks to a
/// [`VideoSpool`] in the call's folder (rejecting with [`ExecError::OutOfMemory`] if the budget
/// is exceeded; without a folder every frame stays in memory and counts), and borrows NO `&mut Request<'r>` so callers can call `writer.append(&frame)?`
/// between `req.compute` stages.
pub struct VideoWriter<'r> {
    request_nonce: u64,
    inner: Arc<Mutex<VideoWriterInner>>,
    store: Arc<Mutex<ArtifactStore>>,
    host: Option<SharedHost<'r>>,
    _brand: Brand<'r>,
}

impl<'r> VideoWriter<'r> {
    pub(crate) fn new(
        request_nonce: u64,
        spec: VideoSpec,
        store: Arc<Mutex<ArtifactStore>>,
        host: Option<SharedHost<'r>>,
    ) -> AuthorResult<Self> {
        let (host_budget, chunk_flush_bytes, spool) = {
            let s = store.lock().unwrap_or_else(|e| e.into_inner());
            (Arc::clone(&s.host_budget), s.video_chunk_bytes, VideoSpool::new(s.folder.as_deref())?)
        };
        let audio = spec.audio.clone();
        let mut hasher = Sha256::new();
        hasher.update(spec.media_type.as_bytes());
        hasher.update(&spec.width.to_le_bytes());
        hasher.update(&spec.height.to_le_bytes());
        Ok(Self {
            request_nonce,
            inner: Arc::new(Mutex::new(VideoWriterInner {
                spec,
                host_budget,
                chunk_flush_bytes: chunk_flush_bytes.max(1),
                chunk_frames: Vec::new(),
                chunk_reservations: Vec::new(),
                buffered_bytes: 0,
                spool: Some(spool),
                hasher,
                frame_count: 0,
                audio,
                finished: false,
            })),
            store,
            host,
            _brand: PhantomData,
        })
    }

    #[inline]
    pub(crate) fn request_nonce(&self) -> u64 {
        self.request_nonce
    }

    /// Currently buffered (unflushed) host bytes held by this writer against `PinnedHostBudget`.
    #[inline]
    pub fn buffered_bytes(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .buffered_bytes
    }

    /// Attach or replace the muxed/passthrough audio track before `finish()`.
    pub fn audio(&mut self, audio: Audio) -> AuthorResult<()> {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if g.finished {
            return Err(AuthorError::InvalidOp {
                op: "VideoWriter::audio".into(),
                detail: "cannot attach audio after VideoWriter::finish".into(),
            });
        }
        g.audio = Some(audio);
        Ok(())
    }

    /// Append a device [`Tensor<'r>`] frame directly without borrowing `&mut Request<'r>`
    /// (`review-5400-delta` A13).
    pub fn append(&mut self, frame: &Tensor<'r>) -> AuthorResult<()> {
        if frame.request_nonce() != self.request_nonce {
            return Err(AuthorError::InvalidOp {
                op: "VideoWriter::append".into(),
                detail: "frame tensor belongs to a different request".into(),
            });
        }
        let host = self.host.as_ref().ok_or_else(|| AuthorError::InvalidOp {
            op: "VideoWriter::append".into(),
            detail:
                "VideoWriter was created without a RequestHost; use append_host for host frames"
                    .into(),
        })?;
        let host_frame = {
            let mut h = host.borrow_mut();
            h.reclaim_dropped_handles();
            h.readback_handle(frame.handle_id())?
        };
        self.append_host(host_frame)
    }

    /// Append a host frame tensor directly, charging `varena::PinnedHostBudget` and flushing
    /// bounded chunks to the call's folder so host RAM never grows unboundedly (`review-5400-delta` A13).
    pub fn append_host(&mut self, frame: HostTensor) -> AuthorResult<()> {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if g.finished {
            return Err(AuthorError::InvalidOp {
                op: "VideoWriter::append_host".into(),
                detail: "cannot append frames after VideoWriter::finish".into(),
            });
        }
        let frame_bytes = frame.byte_len();
        let resv = match g.host_budget.try_reserve(frame_bytes) {
            Some(r) => r,
            None => {
                if !g.chunk_frames.is_empty() {
                    g.flush_chunk()?;
                }
                g.host_budget.try_reserve(frame_bytes).ok_or_else(|| {
                    ExecError::out_of_ram(ShortAt::Frames, "VideoWriter::append_host", frame_bytes, &g.host_budget)
                })?
            }
        };
        g.hasher.update(frame.bytes());
        g.frame_count = g
            .frame_count
            .checked_add(1)
            .ok_or_else(|| AuthorError::InvalidShape {
                op: "VideoWriter::append_host".into(),
                detail: "video frame count overflow".into(),
            })?;
        g.buffered_bytes = g.buffered_bytes.saturating_add(frame_bytes);
        g.chunk_frames.push(frame);
        g.chunk_reservations.push(resv);
        if g.buffered_bytes >= g.chunk_flush_bytes {
            g.flush_chunk()?;
        }
        Ok(())
    }

    /// Finalize the streamed video into an immutable [`Video`] artifact handle stored in the host
    /// artifact store (flushing any trailing buffered chunk and releasing all host reservations).
    pub fn finish(self) -> Pending<'r, Video> {
        let res = (|| {
            let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if g.finished {
                return Err(AuthorError::InvalidOp {
                    op: "VideoWriter::finish".into(),
                    detail: "VideoWriter already finished".into(),
                });
            }
            g.flush_chunk()?;
            g.finished = true;
            let spool = g.spool.take().expect("taken only here, once");
            let audio = g.audio.take();
            let spec = g.spec.clone();
            if let Some(ref a) = audio {
                g.hasher.update(&a.content_digest());
            }
            let digest = std::mem::replace(&mut g.hasher, Sha256::new()).finish();
            drop(g);
            let mut store = self.store.lock().unwrap_or_else(|e| e.into_inner());
            store.register_video_spool(&spec, spool, digest, audio)
        })();
        Pending::ready(res)
    }
}

// ============================================================================
// Prompt & Enhance (`API-REVISION.md` A18)
// ============================================================================

/// Unique call identifier linking a resolved prompt enhancement to its child call (`API-REVISION.md` A18).
pub type CallId = u64;

/// Prompt enhancement policy / resolution state (`API-REVISION.md` A18).
///
/// Note: `#[entrypoint(enhance = ...)]` is purely optional descriptive metadata (`5187cc69d`);
/// no implicit call-service enhancement runs automatically. Workflows that want prompt enhancement
/// invoke an enhancer explicitly via `req.call(...)` and stamp [`Enhance::Resolved`].
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum Enhance {
    /// Caller permits explicit prompt enhancement by the workflow (zero implicit server magic).
    #[default]
    Auto,
    /// Disable prompt enhancement; pass `Prompt::text` verbatim.
    Off,
    /// Already enhanced by an ancestor call or Calcifer speculative pre-pass.
    Resolved {
        text: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        negative_prompt: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        canvas: Option<Canvas>,
        lineage: CallId,
    },
}

/// Structured prompt input carrying text, ordered immutable [`Image`] references, and
/// [`Enhance`] policy (`API-REVISION.md` A18).
///
/// Accepts either a plain JSON string (`"a red fox"`) or a structured object
/// (`{"text": "a red fox", "references": [...], "enhance": ...}`) on the wire.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize)]
pub struct Prompt {
    pub text: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub references: Vec<Image>,
    #[serde(default)]
    pub enhance: Enhance,
}

impl<'de> Deserialize<'de> for Prompt {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct PromptStructured {
            #[serde(default)]
            text: String,
            #[serde(default)]
            references: Vec<Image>,
            #[serde(default)]
            enhance: Enhance,
        }
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum PromptWire {
            Text(String),
            Structured(PromptStructured),
        }
        match PromptWire::deserialize(deserializer)? {
            PromptWire::Text(text) => Ok(Self::from_text(text)),
            PromptWire::Structured(s) => Ok(Self {
                text: s.text,
                references: s.references,
                enhance: s.enhance,
            }),
        }
    }
}

impl Prompt {
    /// Construct a text-only prompt with `Enhance::Auto`.
    pub fn from_text(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            references: Vec::new(),
            enhance: Enhance::Auto,
        }
    }

    pub fn with_references(mut self, references: Vec<Image>) -> Self {
        self.references = references;
        self
    }

    pub fn with_enhance(mut self, enhance: Enhance) -> Self {
        self.enhance = enhance;
        self
    }

    /// Mark this prompt as already resolved by an enhancer child call so downstream children skip
    /// re-running their own enhancer.
    pub fn resolved(
        mut self,
        text: impl Into<String>,
        canvas: Option<Canvas>,
        lineage: CallId,
    ) -> Self {
        self.enhance = Enhance::Resolved {
            text: text.into(),
            negative_prompt: None,
            canvas,
            lineage,
        };
        self
    }

    /// Optional negative prompt emitted by an enhancer (`Enhance::Resolved`), if any.
    #[inline]
    pub fn negative_prompt_hint(&self) -> Option<&str> {
        match &self.enhance {
            Enhance::Resolved {
                negative_prompt, ..
            } => negative_prompt.as_deref(),
            Enhance::Auto | Enhance::Off => None,
        }
    }

    /// Effective prompt text (resolved enhanced text when [`Enhance::Resolved`], else raw `text`).
    #[inline]
    pub fn effective(&self) -> &str {
        match &self.enhance {
            Enhance::Resolved { text, .. } => text.as_str(),
            Enhance::Auto | Enhance::Off => self.text.as_str(),
        }
    }

    /// Optional canvas dimension hint emitted by an enhancer (`Enhance::Resolved`), if any.
    #[inline]
    pub fn canvas_hint(&self) -> Option<Canvas> {
        match &self.enhance {
            Enhance::Resolved { canvas, .. } => *canvas,
            Enhance::Auto | Enhance::Off => None,
        }
    }
}

impl InputFieldSchema for Prompt {
    fn field_type_json() -> serde_json::Value {
        serde_json::json!({
            "prompt": {
                "kinds": ["image"],
                "enhance": true
            }
        })
    }

    fn is_prompt() -> bool {
        true
    }

    fn media_kind() -> Option<MediaKind> {
        Some(MediaKind::Image)
    }

    fn parse_wire_field(field: &str, value: serde_json::Value) -> Result<Self, SchemaError> {
        match value {
            serde_json::Value::String(text) => Ok(Self::from_text(text)),
            serde_json::Value::Object(_) => {
                let p: Self =
                    serde_json::from_value(value).map_err(|e| SchemaError::InvalidType {
                        field: field.to_owned(),
                        message: e.to_string(),
                    })?;
                p.validate_field(field)?;
                Ok(p)
            }
            other => Err(SchemaError::InvalidType {
                field: field.to_owned(),
                message: format!("expected prompt string or object, got {other}"),
            }),
        }
    }

    fn validate_field(&self, field: &str) -> Result<(), SchemaError> {
        for (i, img) in self.references.iter().enumerate() {
            img.validate_field(&format!("{field}.references[{i}]"))?;
        }
        Ok(())
    }

    fn check_max_items_field(&self, field: &str, max_items: usize) -> Result<(), SchemaError> {
        if self.references.len() > max_items {
            return Err(SchemaError::TooManyItems {
                field: field.to_owned(),
                count: self.references.len(),
                max_items,
            });
        }
        Ok(())
    }
}

/// Sidecar binary artifact (e.g. `AVContext` v3 `.safetensors`) emitted alongside a primary
/// `#[entrypoint]` output artifact.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SidecarArtifactSpec {
    pub output_id: String,
    pub ref_name: String,
    pub spool_filename: String,
    pub kind: String,
    pub media_type: String,
    pub bytes: Vec<u8>,
    pub extra_fields: BTreeMap<String, serde_json::Value>,
}

/// Host-side in-memory multimodal reference payload staged via [`crate::author::Request::stage_media`]
/// into a [`crate::author::Media`] handle for multimodal [`crate::author::Request::encode_text`].
#[derive(Debug, Clone)]
pub enum HostMedia {
    /// Raw in-memory host image (`RGB8`/`RGBA8`).
    Image(HostImage),
    /// Decoded RGB8 video frames with source/sample FPS and per-frame timestamps (seconds).
    VideoRgb8 {
        width: u32,
        height: u32,
        source_fps: RationalFps,
        sample_fps: f32,
        frames: Vec<Vec<u8>>,
        frame_times: Vec<f64>,
        has_audio: bool,
    },
    /// Lightweight audio reference placeholder marker (sample rate + channel count).
    AudioPlaceholder {
        sample_rate: u32,
        channels: u16,
    },
}

/// Complete pre-encoded video output bundle emitted via [`crate::author::Request::emit_encoded_video`],
/// consolidating encoded container bytes, video/output receipt metadata, optional active variant
/// override, and companion binary sidecars (e.g. `AVContext` v3 `.safetensors`) in one call.
#[derive(Debug, Clone)]
pub struct EncodedVideoOutput {
    pub bytes: Vec<u8>,
    pub media_type: String,
    pub width: u32,
    pub height: u32,
    pub fps: RationalFps,
    pub frame_count: u32,
    pub has_audio: bool,
    pub video_meta: BTreeMap<String, serde_json::Value>,
    pub output_meta: BTreeMap<String, serde_json::Value>,
    pub model_override: Option<String>,
    pub sidecars: Vec<SidecarArtifactSpec>,
}

// ============================================================================
// Host-Side Immutable Artifact Store (NEVER exported in `strassen::prelude`)
// ============================================================================

#[derive(Debug, Clone)]
enum StoredPayload {
    GrantedImage {
        grant: Box<super::child::ChildByteGrant>,
        encoded: OnceLock<Vec<u8>>,
    },
    Image {
        host: HostImage,
        encoded: Vec<u8>,
    },
    Tensor(HostTensor),
    Video {
        info: VideoInfo,
        spool: Arc<VideoSpool>,
        audio: Option<Audio>,
        frame_times_secs: Vec<f64>,
    },
    EncodedVideo {
        bytes: Vec<u8>,
        width: u32,
        height: u32,
        fps: RationalFps,
        frame_count: u32,
        has_audio: bool,
    },
    VideoRgb8Frames {
        width: u32,
        height: u32,
        fps: RationalFps,
        frames: Vec<Vec<u8>>,
        has_audio: bool,
    },
    Audio(HostTensor),
    Text(String),
}

#[derive(Debug, Clone)]
struct StoredEntry {
    media_type: String,
    content_digest: [u8; 32],
    byte_grant: String,
    payload: StoredPayload,
}

static NEXT_ARTIFACT_SEQ: AtomicU64 = AtomicU64::new(1);

/// Host-side immutable artifact store backing [`crate::author::facade::SessionRequestHost`] and
/// `HostAuthorSession` (NEVER exported in `strassen::prelude`).
///
/// Owns raw media and tensor artifact bytes behind content-addressed handles and byte grants so
/// public entrypoints and child calls carry only lightweight immutable handles.
#[derive(Debug)]
pub struct ArtifactStore {
    entries: BTreeMap<String, StoredEntry>,
    host_budget: Arc<PinnedHostBudget>,
    video_chunk_bytes: usize,
    /// The call's own, for the frames of its videos. Without one they stay in memory.
    folder: Option<PathBuf>,
    staged_videos: BTreeMap<String, Arc<dyn StagedVideo>>,
}

/// An input video of a call that isn't unpacked yet.
pub trait StagedVideo: std::fmt::Debug + Send + Sync {
    fn unpack(&self) -> AuthorResult<UnpackedVideo>;
}

pub struct UnpackedVideo {
    pub spec: VideoSpec,
    pub frames: Vec<HostTensor>,
    pub frame_times_secs: Vec<f64>,
}

impl Default for ArtifactStore {
    fn default() -> Self {
        Self {
            entries: BTreeMap::new(),
            host_budget: Arc::clone(global_pinned_host_budget()),
            video_chunk_bytes: DEFAULT_VIDEO_CHUNK_BYTES,
            folder: None,
            staged_videos: BTreeMap::new(),
        }
    }
}

impl ArtifactStore {
    pub fn new() -> Self {
        Self::default()
    }

    /// Override the `varena::PinnedHostBudget` enforced on streaming video writes and reads.
    pub fn with_host_budget(mut self, host_budget: Arc<PinnedHostBudget>) -> Self {
        self.host_budget = host_budget;
        self
    }

    /// Override the streaming video chunk flush threshold (bytes buffered before flushing to spool).
    pub fn with_video_chunk_bytes(mut self, chunk_bytes: usize) -> Self {
        self.video_chunk_bytes = chunk_bytes.max(1);
        self
    }

    /// Update the `varena::PinnedHostBudget` on an existing store.
    pub fn set_host_budget(&mut self, host_budget: Arc<PinnedHostBudget>) {
        self.host_budget = host_budget;
    }

    /// Update the streaming video chunk flush threshold on an existing store.
    pub fn set_video_chunk_bytes(&mut self, chunk_bytes: usize) {
        self.video_chunk_bytes = chunk_bytes.max(1);
    }

    /// The folder of the call that starts now, or none.
    pub fn set_folder(&mut self, folder: Option<PathBuf>) {
        self.folder = folder;
    }

    /// Access the active `varena::PinnedHostBudget`.
    #[inline]
    pub fn host_budget(&self) -> &Arc<PinnedHostBudget> {
        &self.host_budget
    }

    /// Snapshot all currently registered artifact IDs (used by host RAII cleanup guards).
    pub fn snapshot_ids(&self) -> std::collections::BTreeSet<String> {
        self.entries.keys().chain(self.staged_videos.keys()).cloned().collect()
    }

    /// Total heap bytes currently retained across all stored artifacts.
    pub fn retained_bytes(&self) -> usize {
        self.entries
            .values()
            .map(|e| match &e.payload {
                StoredPayload::Image { host, encoded } => host.bytes().len() + encoded.len(),
                StoredPayload::GrantedImage { grant, encoded } => grant
                    .as_bytes()
                    .map_or_else(|| encoded.get().map_or(0, Vec::len), <[u8]>::len),
                StoredPayload::Tensor(t) | StoredPayload::Audio(t) => t.bytes().len(),
                StoredPayload::Text(s) => s.len(),
                StoredPayload::EncodedVideo { bytes, .. } => bytes.len(),
                StoredPayload::VideoRgb8Frames { frames, .. } => {
                    frames.iter().map(Vec::len).sum()
                }
                StoredPayload::Video { spool, .. } => spool.host_bytes(),
            })
            .fold(0usize, usize::saturating_add)
    }

    /// Remove and drop a request-scoped artifact by ID, freeing its raw & encoded host bytes or video spool immediately.
    pub fn remove(&mut self, artifact_id: &str) -> bool {
        self.staged_videos.remove(artifact_id).is_some() | self.entries.remove(artifact_id).is_some()
    }

    /// Register a raw in-memory [`HostImage`] without codec compression (fast path for
    /// preprocessed reference images passed into `encode_text` with deterministic content digest).
    pub fn register_raw_image(&mut self, host: HostImage) -> AuthorResult<Image> {
        let (w, h) = (host.width(), host.height());
        let mut h_sha = Sha256::new();
        h_sha.update(b"strassen.raw_image/1:");
        h_sha.update(&w.to_le_bytes());
        h_sha.update(&h.to_le_bytes());
        h_sha.update(&[host.format() as u8]);
        h_sha.update(host.bytes());
        let digest = h_sha.finish();
        let byte_len = host.bytes().len() as u64;
        let (id, grant) = Self::next_id("img", &digest);
        self.entries.insert(
            id.clone(),
            StoredEntry {
                media_type: "image/raw".into(),
                content_digest: digest,
                byte_grant: grant.clone(),
                payload: StoredPayload::Image {
                    host,
                    encoded: Vec::new(),
                },
            },
        );
        Image::from_handle(id, "image/raw", w, h, digest, byte_len, Some(grant))
    }

    /// Register a host-staged input image under an explicit `artifact_id` without re-encoding.
    pub fn register_staged_image_with_id(
        &mut self,
        artifact_id: impl Into<String>,
        media_type: impl Into<String>,
        host: HostImage,
        raw_bytes: Vec<u8>,
    ) -> AuthorResult<Image> {
        let id = artifact_id.into();
        validate_artifact_id("ArtifactStore::register_staged_image_with_id", &id)?;
        let media_type = media_type.into();
        let (w, h) = (host.width(), host.height());
        let digest = if raw_bytes.is_empty() {
            sha256_digest(host.bytes())
        } else {
            sha256_digest(&raw_bytes)
        };
        let byte_len = if raw_bytes.is_empty() {
            host.bytes().len() as u64
        } else {
            raw_bytes.len() as u64
        };
        let grant = format!("grant:staged:{id}");
        self.entries.insert(
            id.clone(),
            StoredEntry {
                media_type: media_type.clone(),
                content_digest: digest,
                byte_grant: grant.clone(),
                payload: StoredPayload::Image {
                    host,
                    encoded: raw_bytes,
                },
            },
        );
        Image::from_handle(id, media_type, w, h, digest, byte_len, Some(grant))
    }

    /// Register an already-decoded staged image under an explicit `artifact_id` reusing Engine's
    /// precomputed SHA-256 digest (when present) without re-reading raw file bytes from disk (`cr-455`).
    pub fn register_staged_image_with_digest(
        &mut self,
        artifact_id: impl Into<String>,
        media_type: impl Into<String>,
        host: HostImage,
        precomputed_digest: Option<[u8; 32]>,
    ) -> AuthorResult<Image> {
        let id = artifact_id.into();
        validate_artifact_id("ArtifactStore::register_staged_image_with_digest", &id)?;
        let media_type = media_type.into();
        let (w, h) = (host.width(), host.height());
        let digest = precomputed_digest.unwrap_or_else(|| sha256_digest(host.bytes()));
        let byte_len = host.bytes().len() as u64;
        let grant = format!("grant:staged:{id}");
        self.entries.insert(
            id.clone(),
            StoredEntry {
                media_type: media_type.clone(),
                content_digest: digest,
                byte_grant: grant.clone(),
                payload: StoredPayload::Image {
                    host,
                    encoded: Vec::new(),
                },
            },
        );
        Image::from_handle(id, media_type, w, h, digest, byte_len, Some(grant))
    }

    /// Look up a registered image artifact by ID and reconstruct its immutable [`Image`] handle.
    pub fn get_image_handle(&self, artifact_id: &str) -> AuthorResult<Image> {
        let entry = self
            .entries
            .get(artifact_id)
            .ok_or_else(|| AuthorError::InvalidOp {
                op: "ArtifactStore::get_image_handle".into(),
                detail: format!("unknown staged image artifact '{artifact_id}'"),
            })?;
        let StoredPayload::Image { host, encoded } = &entry.payload else {
            return Err(AuthorError::InvalidOp {
                op: "ArtifactStore::get_image_handle".into(),
                detail: format!("artifact '{artifact_id}' is not an image"),
            });
        };
        let byte_len = if encoded.is_empty() {
            host.bytes().len() as u64
        } else {
            encoded.len() as u64
        };
        Image::from_handle(
            artifact_id.to_owned(),
            entry.media_type.clone(),
            host.width(),
            host.height(),
            entry.content_digest,
            byte_len,
            Some(entry.byte_grant.clone()),
        )
    }
    fn next_id(prefix: &str, digest: &[u8; 32]) -> (String, String) {
        let seq = NEXT_ARTIFACT_SEQ.fetch_add(1, Ordering::Relaxed);
        let short = &sha256_hex(digest)[..16];
        let id = format!("{prefix}-{seq}-{short}");
        let grant = format!("grant:{prefix}:{seq}:{short}");
        (id, grant)
    }

    /// Register raw interleaved RGBA8 pixels as an immutable [`Image`] handle (RGBA PNG).
    pub fn register_image_rgba8(
        &mut self,
        width: u32,
        height: u32,
        rgba8: Vec<u8>,
    ) -> AuthorResult<Image> {
        let host = HostImage::from_rgba8(width, height, rgba8)?;
        let encoded =
            strassen_media::image::encode_png_rgba(host.bytes(), width, height).map_err(|e| {
                AuthorError::InvalidOp {
                    op: "ArtifactStore::register_image_rgba8".into(),
                    detail: e.to_string(),
                }
            })?;
        let digest = sha256_digest(&encoded);
        let byte_len = encoded.len() as u64;
        let (id, grant) = Self::next_id("img", &digest);
        self.entries.insert(
            id.clone(),
            StoredEntry {
                media_type: "image/png".into(),
                content_digest: digest,
                byte_grant: grant.clone(),
                payload: StoredPayload::Image { host, encoded },
            },
        );
        Image::from_handle(
            id,
            "image/png",
            width,
            height,
            digest,
            byte_len,
            Some(grant),
        )
    }

    /// Register raw interleaved RGB8 pixels as an immutable [`Image`] handle (promoted to opaque
    /// RGBA8 PNG so every registered image uses RGBA by default).
    pub fn register_image_rgb8(
        &mut self,
        width: u32,
        height: u32,
        rgb8: Vec<u8>,
    ) -> AuthorResult<Image> {
        let host = HostImage::from_rgb8(width, height, rgb8)?;
        let rgba8 = host.to_rgba8()?;
        self.register_image_rgba8(width, height, rgba8)
    }

    /// Register a [`HostImage`] encoded according to `enc` as an immutable [`Image`] handle.
    pub fn register_host_image(
        &mut self,
        host: HostImage,
        enc: &ImageEncode,
    ) -> AuthorResult<Image> {
        let (w, h) = (host.width(), host.height());
        let host = if enc.channels == ImageChannels::Rgba
            && matches!(enc.codec, ImageCodec::Png | ImageCodec::Webp)
            && host.format() != HostPixelFormat::Rgba8
        {
            HostImage::from_rgba8(w, h, host.to_rgba8()?)?
        } else {
            host
        };
        let encoded = encode_host_image(&host, enc)?;
        let media_type = enc.codec.media_type().to_owned();
        let digest = sha256_digest(&encoded);
        let byte_len = encoded.len() as u64;
        let (id, grant) = Self::next_id("img", &digest);
        self.entries.insert(
            id.clone(),
            StoredEntry {
                media_type: media_type.clone(),
                content_digest: digest,
                byte_grant: grant.clone(),
                payload: StoredPayload::Image { host, encoded },
            },
        );
        Image::from_handle(id, media_type, w, h, digest, byte_len, Some(grant))
    }

    /// Register an already-encoded image blob alongside its dimensions (for host/test fixtures).
    pub fn register_encoded_image(
        &mut self,
        media_type: impl Into<String>,
        width: u32,
        height: u32,
        encoded: Vec<u8>,
    ) -> AuthorResult<Image> {
        if width == 0 || height == 0 {
            return Err(AuthorError::InvalidShape {
                op: "ArtifactStore::register_encoded_image".into(),
                detail: format!("invalid image dimensions {width}x{height}"),
            });
        }
        let media_type = media_type.into();
        let digest = sha256_digest(&encoded);
        let byte_len = encoded.len() as u64;
        let (id, grant) = Self::next_id("img", &digest);
        let host = if media_type == "image/webp" {
            match strassen_media::image::decode_webp_lossless_rgba(&encoded) {
                Ok((rgba, dw, dh)) => HostImage::from_rgba8(dw, dh, rgba)?,
                Err(_) => HostImage::from_rgba8(
                    width,
                    height,
                    vec![0u8; (width as usize) * (height as usize) * 4],
                )?,
            }
        } else if encoded.len() == (width as usize) * (height as usize) * 4 {
            HostImage::from_rgba8(width, height, encoded.clone())?
        } else if encoded.len() == (width as usize) * (height as usize) * 3 {
            HostImage::from_rgb8(width, height, encoded.clone())?
        } else {
            HostImage::from_rgba8(
                width,
                height,
                vec![0u8; (width as usize) * (height as usize) * 4],
            )?
        };
        self.entries.insert(
            id.clone(),
            StoredEntry {
                media_type: media_type.clone(),
                content_digest: digest,
                byte_grant: grant.clone(),
                payload: StoredPayload::Image { host, encoded },
            },
        );
        Image::from_handle(id, media_type, width, height, digest, byte_len, Some(grant))
    }

    /// Register an exported [`HostTensor`] tagged with `space` as an immutable [`TensorArtifact`].
    pub fn register_tensor(
        &mut self,
        space: &TensorSpace,
        tensor: HostTensor,
    ) -> AuthorResult<TensorArtifact> {
        space.validate_desc("ArtifactStore::register_tensor", tensor.desc())?;
        let mut h = Sha256::new();
        h.update(space.tag.as_bytes());
        h.update(tensor.bytes());
        let digest = h.finish();
        let byte_len = tensor.byte_len() as u64;
        let desc = tensor.desc().clone();
        let (id, grant) = Self::next_id("tensor", &digest);
        self.entries.insert(
            id.clone(),
            StoredEntry {
                media_type: "application/vnd.cozy.tensor".into(),
                content_digest: digest,
                byte_grant: grant.clone(),
                payload: StoredPayload::Tensor(tensor),
            },
        );
        TensorArtifact::from_handle(id, space.tag, desc, digest, byte_len, Some(grant))
    }

    fn register_video_spool_with_id(
        &mut self,
        explicit_id: Option<String>,
        spec: &VideoSpec,
        spool: VideoSpool,
        digest: [u8; 32],
        audio: Option<Audio>,
        frame_times_secs: Vec<f64>,
    ) -> AuthorResult<Video> {
        let frame_count = spool.len() as u32;
        let byte_len = spool.total_bytes();
        let duration_ms = if spec.fps.num > 0 {
            (u64::from(frame_count) * u64::from(spec.fps.den) * 1000) / u64::from(spec.fps.num)
        } else {
            0
        };
        let info = VideoInfo {
            width: spec.width,
            height: spec.height,
            fps: spec.fps,
            frame_count,
            duration_ms,
            has_audio: audio.is_some(),
        };
        let (id, grant) = match explicit_id {
            Some(id) => {
                validate_artifact_id("ArtifactStore::register_video", &id)?;
                let grant = format!("grant:staged:{id}");
                (id, grant)
            }
            None => Self::next_id("vid", &digest),
        };
        self.entries.insert(
            id.clone(),
            StoredEntry {
                media_type: spec.media_type.clone(),
                content_digest: digest,
                byte_grant: grant.clone(),
                payload: StoredPayload::Video {
                    info,
                    spool: Arc::new(spool),
                    audio: audio.clone(),
                    frame_times_secs: frame_times_secs.clone(),
                },
            },
        );
        let video = Video::from_handle(
            id,
            spec.media_type.clone(),
            spec.width,
            spec.height,
            spec.fps,
            frame_count,
            duration_ms,
            audio.is_some(),
            digest,
            byte_len,
            Some(grant),
        )?;
        if frame_times_secs.is_empty() {
            Ok(video)
        } else {
            video.with_frame_times_secs(&frame_times_secs)
        }
    }

    fn register_video_spool(
        &mut self,
        spec: &VideoSpec,
        spool: VideoSpool,
        digest: [u8; 32],
        audio: Option<Audio>,
    ) -> AuthorResult<Video> {
        self.register_video_spool_with_id(None, spec, spool, digest, audio, Vec::new())
    }

    /// Register streamed video frames + optional audio as an immutable [`Video`] artifact.
    pub fn register_video(
        &mut self,
        spec: &VideoSpec,
        frames: Vec<HostTensor>,
        audio: Option<Audio>,
    ) -> AuthorResult<Video> {
        self.register_video_with_timestamps(spec, frames, &[], audio)
    }

    /// Register streamed video frames + explicit per-frame timestamps (seconds) + optional audio
    /// as an immutable [`Video`] artifact (`cr-445`), folding timestamps into the
    /// content digest so clips with different timing never collide in multimodal prefix caches.
    pub fn register_video_with_timestamps(
        &mut self,
        spec: &VideoSpec,
        frames: Vec<HostTensor>,
        frame_times_secs: &[f64],
        audio: Option<Audio>,
    ) -> AuthorResult<Video> {
        self.register_host_frames(None, spec, &frames, frame_times_secs, audio)
    }

    fn register_host_frames(
        &mut self,
        artifact_id: Option<String>,
        spec: &VideoSpec,
        frames: &[HostTensor],
        frame_times_secs: &[f64],
        audio: Option<Audio>,
    ) -> AuthorResult<Video> {
        let refused = |detail| AuthorError::InvalidOp { op: "ArtifactStore::register_video".into(), detail };
        if !frame_times_secs.is_empty() && frame_times_secs.len() != frames.len() {
            return Err(refused(format!("frame_times len {} != frames len {}", frame_times_secs.len(), frames.len())));
        }
        let mut h = Sha256::new();
        h.update(spec.media_type.as_bytes());
        h.update(&spec.width.to_le_bytes());
        h.update(&spec.height.to_le_bytes());
        h.update(&spec.fps.num.to_le_bytes());
        h.update(&spec.fps.den.to_le_bytes());
        for (i, &t) in frame_times_secs.iter().enumerate() {
            if !t.is_finite() || t < 0.0 {
                return Err(refused(format!("non-finite or negative frame_times[{i}]={t}")));
            }
            h.update(&((t * 1_000_000.0).round() as u64).to_le_bytes());
        }
        frames.iter().for_each(|frame| h.update(frame.bytes()));
        if let Some(ref a) = audio {
            h.update(&a.content_digest());
        }
        let mut spool = VideoSpool::new(self.folder.as_deref())?;
        spool.push(frames)?;
        self.register_video_spool_with_id(artifact_id, spec, spool, h.finish(), audio, frame_times_secs.to_vec())
    }

    /// An input video of the call, unpacked when [`crate::author::Request::staged_video`] asks for it.
    pub fn stage_video(&mut self, artifact_id: impl Into<String>, video: Arc<dyn StagedVideo>) -> AuthorResult<()> {
        let id = artifact_id.into();
        validate_artifact_id("ArtifactStore::stage_video", &id)?;
        self.entries.remove(&id);
        self.staged_videos.insert(id, video);
        Ok(())
    }

    /// The staged video `artifact_id`, unless its frames are here.
    pub(crate) fn packed_video(&self, artifact_id: &str) -> Option<Arc<dyn StagedVideo>> {
        self.staged_videos.get(artifact_id).filter(|_| !self.entries.contains_key(artifact_id)).cloned()
    }

    pub(crate) fn register_unpacked_video(&mut self, artifact_id: &str, video: &UnpackedVideo) -> AuthorResult<Video> {
        self.register_host_frames(Some(artifact_id.to_owned()), &video.spec, &video.frames, &video.frame_times_secs, None)
    }

    /// Drops the frames of all staged videos but `kept`. One that is asked for again is unpacked again.
    pub(crate) fn release_staged_videos(&mut self, kept: &[&str]) {
        let staged = &self.staged_videos;
        self.entries.retain(|id, _| kept.contains(&id.as_str()) || !staged.contains_key(id));
    }

    /// Look up a registered video artifact by ID and reconstruct its immutable [`Video`] handle
    /// including preserved per-frame timestamps.
    pub fn get_video_handle(&self, artifact_id: &str) -> AuthorResult<Video> {
        let entry = self
            .entries
            .get(artifact_id)
            .ok_or_else(|| AuthorError::InvalidOp {
                op: "ArtifactStore::get_video_handle".into(),
                detail: format!("unknown staged video artifact '{artifact_id}'"),
            })?;
        let StoredPayload::Video {
            info,
            spool,
            frame_times_secs,
            ..
        } = &entry.payload
        else {
            return Err(AuthorError::InvalidOp {
                op: "ArtifactStore::get_video_handle".into(),
                detail: format!("artifact '{artifact_id}' is not a video"),
            });
        };
        let video = Video::from_handle(
            artifact_id.to_owned(),
            entry.media_type.clone(),
            info.width,
            info.height,
            info.fps,
            info.frame_count,
            info.duration_ms,
            info.has_audio,
            entry.content_digest,
            spool.total_bytes(),
            Some(entry.byte_grant.clone()),
        )?;
        if frame_times_secs.is_empty() {
            Ok(video)
        } else {
            video.with_frame_times_secs(frame_times_secs)
        }
    }

    /// Register pre-encoded container video bytes (e.g. BT.709 H.264+AAC MP4) as an immutable
    /// [`Video`] artifact handle ready for `#[entrypoint]` return and host spool emission.
    #[allow(clippy::too_many_arguments)]
    pub fn register_encoded_video(
        &mut self,
        bytes: Vec<u8>,
        media_type: impl Into<String>,
        width: u32,
        height: u32,
        fps: RationalFps,
        frame_count: u32,
        has_audio: bool,
    ) -> AuthorResult<Video> {
        let media_type = media_type.into();
        let digest = sha256_digest(&bytes);
        let byte_len = bytes.len() as u64;
        let duration_ms = if fps.num > 0 {
            ((u64::from(frame_count) * u64::from(fps.den)) * 1000) / u64::from(fps.num)
        } else {
            0
        };
        let (id, grant) = Self::next_id("vid", &digest);
        self.entries.insert(
            id.clone(),
            StoredEntry {
                media_type: media_type.clone(),
                content_digest: digest,
                byte_grant: grant.clone(),
                payload: StoredPayload::EncodedVideo {
                    bytes,
                    width,
                    height,
                    fps,
                    frame_count,
                    has_audio,
                },
            },
        );
        Video::from_handle(
            id,
            media_type,
            width,
            height,
            fps,
            frame_count,
            duration_ms,
            has_audio,
            digest,
            byte_len,
            Some(grant),
        )
    }

    /// Register RGB8 reference video frames for multimodal conditioning (`Media::Video`).
    pub fn register_video_rgb8_frames(
        &mut self,
        width: u32,
        height: u32,
        fps: RationalFps,
        frames: Vec<Vec<u8>>,
        has_audio: bool,
    ) -> AuthorResult<Video> {
        let frame_count = frames.len() as u32;
        let mut h = Sha256::new();
        h.update(b"video_rgb8_frames");
        h.update(&width.to_le_bytes());
        h.update(&height.to_le_bytes());
        let mut total_bytes = 0u64;
        for f in &frames {
            h.update(f);
            total_bytes = total_bytes.saturating_add(f.len() as u64);
        }
        let digest = h.finish();
        let duration_ms = if fps.num > 0 {
            ((u64::from(frame_count) * u64::from(fps.den)) * 1000) / u64::from(fps.num)
        } else {
            0
        };
        let (id, grant) = Self::next_id("vidf", &digest);
        self.entries.insert(
            id.clone(),
            StoredEntry {
                media_type: "video/x-raw-rgb8".to_owned(),
                content_digest: digest,
                byte_grant: grant.clone(),
                payload: StoredPayload::VideoRgb8Frames {
                    width,
                    height,
                    fps,
                    frames,
                    has_audio,
                },
            },
        );
        Video::from_handle(
            id,
            "video/x-raw-rgb8",
            width,
            height,
            fps,
            frame_count,
            duration_ms,
            has_audio,
            digest,
            total_bytes,
            Some(grant),
        )
    }

    /// Register a lightweight audio reference marker handle (`Media::Audio`) for multimodal prompts.
    pub fn register_audio_placeholder(
        &mut self,
        sample_rate: u32,
        channels: u16,
    ) -> AuthorResult<Audio> {
        let ch = channels.max(1);
        let spec = AudioSpec::wav(sample_rate.max(1), ch);
        let zeros = vec![0.0_f32; usize::from(ch)];
        let wave = HostTensor::from_f32(&zeros, [1, usize::from(ch)])?;
        self.register_audio(&spec, wave)
    }

    /// Register a waveform [`HostTensor`] as an immutable [`Audio`] artifact.
    pub fn register_audio(&mut self, spec: &AudioSpec, wave: HostTensor) -> AuthorResult<Audio> {
        let numel = wave.numel()?;
        let channels = usize::from(spec.channels.max(1));
        let samples_per_channel = numel / channels;
        let duration_ms = if spec.sample_rate > 0 {
            ((samples_per_channel as u64) * 1000) / u64::from(spec.sample_rate)
        } else {
            0
        };
        let digest = sha256_digest(wave.bytes());
        let byte_len = wave.byte_len() as u64;
        let (id, grant) = Self::next_id("aud", &digest);
        self.entries.insert(
            id.clone(),
            StoredEntry {
                media_type: spec.media_type.clone(),
                content_digest: digest,
                byte_grant: grant.clone(),
                payload: StoredPayload::Audio(wave),
            },
        );
        Audio::from_handle(
            id,
            spec.media_type.clone(),
            spec.sample_rate,
            spec.channels,
            duration_ms,
            digest,
            byte_len,
            Some(grant),
        )
    }

    /// Register UTF-8 text as an immutable [`Text`] artifact handle.
    pub fn register_text(&mut self, text: String) -> AuthorResult<Text> {
        let char_len = text.chars().count();
        let byte_len = text.len() as u64;
        let digest = sha256_digest(text.as_bytes());
        let (id, grant) = Self::next_id("txt", &digest);
        self.entries.insert(
            id.clone(),
            StoredEntry {
                media_type: "text/plain; charset=utf-8".into(),
                content_digest: digest,
                byte_grant: grant.clone(),
                payload: StoredPayload::Text(text),
            },
        );
        Text::from_handle(
            id,
            "text/plain; charset=utf-8",
            char_len,
            digest,
            byte_len,
            Some(grant),
        )
    }

    fn verify_entry<'a>(
        &'a self,
        op: &str,
        artifact: &dyn Artifact,
    ) -> AuthorResult<&'a StoredEntry> {
        let entry =
            self.entries
                .get(artifact.artifact_id())
                .ok_or_else(|| AuthorError::InvalidOp {
                    op: op.into(),
                    detail: format!("unknown artifact handle '{}'", artifact.artifact_id()),
                })?;
        if entry.content_digest != artifact.content_digest() {
            return Err(AuthorError::InvalidOp {
                op: op.into(),
                detail: format!(
                    "artifact '{}' content digest mismatch (tampered or stale handle)",
                    artifact.artifact_id()
                ),
            });
        }
        if let Some(grant) = artifact.byte_grant()
            && grant != entry.byte_grant
        {
            return Err(AuthorError::InvalidOp {
                op: op.into(),
                detail: format!("artifact '{}' byte grant mismatch", artifact.artifact_id()),
            });
        }
        let _ = &entry.media_type;
        Ok(entry)
    }

    /// Record only Engine-granted images. Result JSON supplies a typed handle,
    /// never the file path or authority to open it. Passing an image to another
    /// child by digest does not read or duplicate its pixels in the parent.
    pub(super) fn adopt_child_images(
        &mut self,
        json: &str,
        grants: Vec<super::child::ChildByteGrant>,
    ) -> AuthorResult<()> {
        if !grants.iter().any(|g| g.media_type.starts_with("image/")) {
            return Ok(());
        }
        let root: serde_json::Value = serde_json::from_str(json)
            .map_err(|e| AuthorError::ChildSerialization(e.to_string()))?;
        for grant in grants.into_iter().filter(|g| g.media_type.starts_with("image/")) {
            let leaf = grant.output_id.split('.').filter(|s| !s.is_empty()).try_fold(&root, |value, part| {
                if value.is_array() { value.get(part.parse::<usize>().ok()?) } else { value.get(part) }
            });
            let Some(leaf) = leaf.filter(|v| v.get("artifact_id").is_some()) else { continue };
            let image: Image = serde_json::from_value(leaf.clone())
                .map_err(|e| AuthorError::ChildSerialization(e.to_string()))?;
            validate_artifact_id("child image", image.artifact_id())?;
            if image.staged_ref() != grant.digest || image.byte_len() != grant.length
                || image.media_type() != grant.media_type
                || (!grant.blob_id.is_empty() && grant.blob_id != grant.digest)
                || (grant.local.is_empty() && grant.bytes.is_none())
                || grant.length > strassen_media::MAX_IMAGE_FILE_BYTES
            {
                return Err(AuthorError::ChildSerialization("child image does not match byte grant".into()));
            }
            if self.entries.contains_key(image.artifact_id()) {
                self.verify_entry("child image", &image)?;
                continue;
            }
            self.entries.insert(image.artifact_id, StoredEntry {
                media_type: image.media_type,
                content_digest: image.content_digest,
                byte_grant: image.byte_grant.unwrap_or_else(|| grant.digest.clone()),
                payload: StoredPayload::GrantedImage { grant: Box::new(grant), encoded: OnceLock::new() },
            });
        }
        Ok(())
    }

    /// Resolve a verified [`Image`] artifact into its [`HostImage`].
    pub fn resolve_image(&self, image: &Image) -> AuthorResult<HostImage> {
        let entry = self.verify_entry("ArtifactStore::resolve_image", image)?;
        match &entry.payload {
            StoredPayload::Image { host, .. } => Ok(host.clone()),
            StoredPayload::GrantedImage { .. } => {
                let bytes = self.resolve_image_encoded_bytes(image)?;
                let decoded = match entry.media_type.as_str() {
                    "image/png" => strassen_media::image::try_decode_png(bytes, true),
                    "image/webp" => strassen_media::decode_webp_lossless_rgba(bytes)
                        .ok().map(|(data, w, h)| (w, h, data)),
                    _ => None,
                };
                let (w, h, pixels) = decoded.ok_or_else(|| AuthorError::InvalidOp {
                    op: "open_image".into(),
                    detail: "expected a valid PNG or lossless WebP child image".into(),
                })?;
                HostImage::from_rgba8(w, h, pixels)
            }
            _ => Err(AuthorError::InvalidOp {
                op: "ArtifactStore::resolve_image".into(),
                detail: format!("artifact '{}' is not an image", image.artifact_id()),
            }),
        }
    }

    /// Resolve raw encoded container bytes of a verified [`Image`] artifact.
    pub fn resolve_image_encoded_bytes(&self, image: &Image) -> AuthorResult<&[u8]> {
        let entry = self.verify_entry("ArtifactStore::resolve_image_encoded_bytes", image)?;
        match &entry.payload {
            StoredPayload::Image { encoded, .. } => Ok(encoded.as_slice()),
            StoredPayload::GrantedImage { grant, encoded } => {
                let invalid = || AuthorError::InvalidOp {
                    op: "child image".into(), detail: "invalid or unavailable image grant".into(),
                };
                if grant.length > strassen_media::MAX_IMAGE_FILE_BYTES
                    || grant.length != image.byte_len() || grant.media_type != image.media_type()
                {
                    return Err(invalid());
                }
                // Inline bytes and shared slabs are already pinned by the grant.
                // A spilled file is opened once and bounded by its declared size.
                let bytes = if let Some(bytes) = grant.as_bytes() {
                    if bytes.len() as u64 != grant.length || sha256_digest(bytes) != entry.content_digest {
                        return Err(invalid());
                    }
                    bytes
                } else if let Some(bytes) = encoded.get() {
                    bytes.as_slice()
                } else {
                    let file = File::open(&grant.local).map_err(|_| invalid())?;
                    let meta = file.metadata().map_err(|_| invalid())?;
                    if !meta.is_file() || meta.len() != grant.length {
                        return Err(invalid());
                    }
                    let mut bytes = Vec::new();
                    file.take(grant.length + 1).read_to_end(&mut bytes).map_err(|_| invalid())?;
                    if bytes.len() as u64 != grant.length || sha256_digest(&bytes) != entry.content_digest {
                        return Err(invalid());
                    }
                    encoded.get_or_init(|| bytes).as_slice()
                };
                let info = strassen_media::probe_bytes(bytes).ok_or_else(invalid)?;
                if image.size() != [info.width, info.height] {
                    return Err(invalid());
                }
                strassen_media::check_pixel_limit(info.width, info.height, "child image").map_err(|_| invalid())?;
                Ok(bytes)
            }
            _ => Err(AuthorError::InvalidOp {
                op: "ArtifactStore::resolve_image_encoded_bytes".into(),
                detail: format!("artifact '{}' is not an image", image.artifact_id()),
            }),
        }
    }

    /// Resolve a verified [`TensorArtifact`] checking exact [`TensorSpace`] match.
    pub fn resolve_tensor(
        &self,
        artifact: &TensorArtifact,
        space: &TensorSpace,
    ) -> AuthorResult<HostTensor> {
        if artifact.space_tag() != space.tag {
            return Err(AuthorError::InvalidOp {
                op: "ArtifactStore::resolve_tensor".into(),
                detail: format!(
                    "tensor artifact space '{}' != expected '{}'",
                    artifact.space_tag(),
                    space.tag
                ),
            });
        }
        space.validate_desc("ArtifactStore::resolve_tensor", artifact.desc())?;
        let entry = self.verify_entry("ArtifactStore::resolve_tensor", artifact)?;
        match &entry.payload {
            StoredPayload::Tensor(t) => Ok(t.clone()),
            _ => Err(AuthorError::InvalidOp {
                op: "ArtifactStore::resolve_tensor".into(),
                detail: format!("artifact '{}' is not a tensor", artifact.artifact_id()),
            }),
        }
    }

    /// Resolve raw encoded container bytes of a verified [`Video`] artifact registered via
    /// [`Self::register_encoded_video`].
    pub fn resolve_video_encoded_bytes(&self, video: &Video) -> AuthorResult<&[u8]> {
        let entry = self.verify_entry("ArtifactStore::resolve_video_encoded_bytes", video)?;
        match &entry.payload {
            StoredPayload::EncodedVideo { bytes, .. } => Ok(bytes.as_slice()),
            _ => Err(AuthorError::InvalidOp {
                op: "ArtifactStore::resolve_video_encoded_bytes".into(),
                detail: format!(
                    "artifact '{}' does not carry encoded video container bytes",
                    video.artifact_id()
                ),
            }),
        }
    }

    /// Resolve RGB8 video frames registered via [`Self::register_video_rgb8_frames`] for multimodal
    /// `Media::Video` conditioning.
    pub fn resolve_video_rgb8_frames(
        &self,
        video: &Video,
    ) -> AuthorResult<(u32, u32, RationalFps, Vec<Vec<u8>>, bool)> {
        let entry = self.verify_entry("ArtifactStore::resolve_video_rgb8_frames", video)?;
        match &entry.payload {
            StoredPayload::VideoRgb8Frames {
                width,
                height,
                fps,
                frames,
                has_audio,
            } => Ok((*width, *height, *fps, frames.clone(), *has_audio)),
            _ => Err(AuthorError::InvalidOp {
                op: "ArtifactStore::resolve_video_rgb8_frames".into(),
                detail: format!(
                    "artifact '{}' does not carry RGB8 reference video frames",
                    video.artifact_id()
                ),
            }),
        }
    }

    /// Resolve a verified [`Video`] artifact into `(VideoInfo, spool, optional_audio, host_budget)`.
    pub(crate) fn resolve_video(
        &self,
        video: &Video,
    ) -> AuthorResult<(
        VideoInfo,
        Arc<VideoSpool>,
        Option<Audio>,
        Arc<PinnedHostBudget>,
    )> {
        let entry = self.verify_entry("ArtifactStore::resolve_video", video)?;
        match &entry.payload {
            StoredPayload::Video { info, spool, audio, .. } => Ok((
                info.clone(),
                Arc::clone(spool),
                audio.clone(),
                Arc::clone(&self.host_budget),
            )),
            _ => Err(AuthorError::InvalidOp {
                op: "ArtifactStore::resolve_video".into(),
                detail: format!("artifact '{}' is not a video", video.artifact_id()),
            }),
        }
    }

    /// Resolve a verified [`Text`] artifact into its UTF-8 string contents.
    pub fn resolve_text(&self, text: &Text) -> AuthorResult<String> {
        let entry = self.verify_entry("ArtifactStore::resolve_text", text)?;
        match &entry.payload {
            StoredPayload::Text(s) => Ok(s.clone()),
            _ => Err(AuthorError::InvalidOp {
                op: "ArtifactStore::resolve_text".into(),
                detail: format!("artifact '{}' is not text", text.artifact_id()),
            }),
        }
    }

    /// Resolve a verified [`Audio`] artifact into its host waveform tensor.
    pub fn resolve_audio(&self, audio: &Audio) -> AuthorResult<HostTensor> {
        let entry = self.verify_entry("ArtifactStore::resolve_audio", audio)?;
        match &entry.payload {
            StoredPayload::Audio(wave) => Ok(wave.clone()),
            _ => Err(AuthorError::InvalidOp {
                op: "ArtifactStore::resolve_audio".into(),
                detail: format!("artifact '{}' is not audio", audio.artifact_id()),
            }),
        }
    }

    /// Resolve a verified image-capable [`Artifact`] into `(width, height, rgb8)` for host preview
    /// delivery (`Request::preview` / `Request::offer_preview`).
    pub fn resolve_preview_rgb8(
        &self,
        artifact: &dyn Artifact,
    ) -> AuthorResult<(u32, u32, Vec<u8>)> {
        let entry = self.verify_entry("ArtifactStore::resolve_preview_rgb8", artifact)?;
        match &entry.payload {
            StoredPayload::Image { host, .. } => {
                let rgb = host.to_rgb8()?;
                Ok((host.width(), host.height(), rgb))
            }
            _ => Err(AuthorError::Unsupported {
                op: "Request::preview".into(),
                detail: format!(
                    "artifact '{}' (kind {:?}) cannot be rendered as an RGB8 preview frame",
                    artifact.artifact_id(),
                    artifact.artifact_kind()
                ),
            }),
        }
    }

    /// Number of stored artifacts in this store.
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Convert a pixel [`HostTensor`] (`[1, C, H, W]` or `[C, H, W]`) to a [`HostImage`] per `enc`.
pub(crate) fn host_tensor_to_image(
    tensor: &HostTensor,
    enc: &ImageEncode,
) -> AuthorResult<HostImage> {
    let (c, h, w) = match tensor.shape() {
        [1, c, h, w] => (*c, *h, *w),
        [c, h, w] => (*c, *h, *w),
        other => {
            return Err(AuthorError::InvalidShape {
                op: "Request::image".into(),
                detail: format!("expected [1, C, H, W] or [C, H, W] pixel tensor, got {other:?}"),
            });
        }
    };
    let out_c = match enc.channels {
        ImageChannels::Rgb => {
            if c != 3 {
                return Err(AuthorError::InvalidShape {
                    op: "Request::image".into(),
                    detail: format!("ImageEncode Rgb expects 3 channels, got {c}"),
                });
            }
            3
        }
        ImageChannels::Rgba => {
            if c != 3 && c != 4 {
                return Err(AuthorError::InvalidShape {
                    op: "Request::image".into(),
                    detail: format!("ImageEncode Rgba expects 3 or 4 channels, got {c}"),
                });
            }
            4
        }
        ImageChannels::Mask => {
            if c != 1 {
                return Err(AuthorError::InvalidShape {
                    op: "Request::image".into(),
                    detail: format!("ImageEncode Mask expects 1 channel, got {c}"),
                });
            }
            1
        }
    };
    let vals = tensor.to_f32()?;
    let hw = h * w;
    let to_u8 = |v: f32| -> u8 {
        if !v.is_finite() {
            return 0;
        }
        let unit = match enc.range {
            PixelRange::ZeroToOne => v,
            PixelRange::NegOneToOne => v * 0.5 + 0.5,
            PixelRange::ZeroTo255 => v / 255.0,
        };
        (unit.clamp(0.0, 1.0) * 255.0).round() as u8
    };
    let mut out = Vec::with_capacity(hw * out_c);
    for y in 0..h {
        for x in 0..w {
            let pix = y * w + x;
            for ch in 0..c {
                out.push(to_u8(vals[ch * hw + pix]));
            }
            if out_c == 4 && c == 3 {
                out.push(255);
            }
        }
    }
    let fmt = match enc.channels {
        ImageChannels::Rgb => HostPixelFormat::Rgb8,
        ImageChannels::Rgba => HostPixelFormat::Rgba8,
        ImageChannels::Mask => HostPixelFormat::Mask8,
    };
    HostImage::new(w as u32, h as u32, fmt, out)
}

fn encode_host_image(host: &HostImage, enc: &ImageEncode) -> AuthorResult<Vec<u8>> {
    let (w, h) = (host.width(), host.height());
    match (enc.codec, enc.channels) {
        (ImageCodec::Png, ImageChannels::Rgba) => {
            let owned;
            let rgba = if host.format() == HostPixelFormat::Rgba8 {
                host.bytes()
            } else {
                owned = host.to_rgba8()?;
                &owned
            };
            strassen_media::image::encode_png_rgba(rgba, w, h).map_err(|e| {
                AuthorError::InvalidOp {
                    op: "encode_host_image".into(),
                    detail: e.to_string(),
                }
            })
        }
        (ImageCodec::Webp, ImageChannels::Rgba) => {
            let owned;
            let rgba = if host.format() == HostPixelFormat::Rgba8 {
                host.bytes()
            } else {
                owned = host.to_rgba8()?;
                &owned
            };
            strassen_media::image::encode_webp_rgba(rgba, w, h).map_err(|e| {
                AuthorError::InvalidOp {
                    op: "encode_host_image".into(),
                    detail: e.to_string(),
                }
            })
        }
        (ImageCodec::Webp, _) => {
            let rgb = host.to_rgb8()?;
            strassen_media::image::encode_webp_rgb(&rgb, w, h).map_err(|e| AuthorError::InvalidOp {
                op: "encode_host_image".into(),
                detail: e.to_string(),
            })
        }
        (ImageCodec::Png, _) => {
            let rgb = host.to_rgb8()?;
            strassen_media::image::encode_png_rgb(&rgb, w, h).map_err(|e| AuthorError::InvalidOp {
                op: "encode_host_image".into(),
                detail: e.to_string(),
            })
        }
        (ImageCodec::Jpeg, _) => Err(AuthorError::Unsupported {
            op: "encode_host_image".into(),
            detail: "JPEG image encoding is not supported (use ImageCodec::Png or ImageCodec::Webp)"
                .into(),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Memory;
    use crate::author::pending::block_on;

    #[test]
    fn child_images_require_verified_grants_and_keep_shared_bytes() {
        use crate::author::child::{ChildByteGrant, ChildGrantBytes};
        let mut child = ArtifactStore::new();
        let image = child.register_image_rgba8(1, 1, vec![1, 2, 3, 255]).unwrap();
        let json = serde_json::json!({"face": image}).to_string();
        let bytes = child.resolve_image_encoded_bytes(&image).unwrap().to_vec();
        let grant = ChildByteGrant {
            output_id: "face".into(),
            kind: "image".into(),
            digest: image.staged_ref(),
            blob_id: image.staged_ref(),
            media_type: "image/png".into(),
            length: image.byte_len(),
            content_bytes: image.byte_len(),
            bytes: Some(ChildGrantBytes::from_vec(bytes)),
            local: String::new(),
        };
        let mut parent = ArtifactStore::new();
        parent.adopt_child_images(&json, vec![]).unwrap();
        assert!(parent.resolve_image(&image).is_err());
        let mut wrong = grant.clone();
        wrong.length += 1;
        assert!(parent.adopt_child_images(&json, vec![wrong]).is_err());
        let mut corrupt = grant.clone();
        corrupt.bytes = Some(ChildGrantBytes::from_vec(vec![0; image.byte_len() as usize]));
        let mut broken = ArtifactStore::new();
        broken.adopt_child_images(&json, vec![corrupt]).unwrap();
        assert!(broken.resolve_image(&image).is_err());
        parent.adopt_child_images(&json, vec![grant.clone()]).unwrap();
        assert!(std::ptr::eq(
            parent.resolve_image_encoded_bytes(&image).unwrap(),
            grant.as_bytes().unwrap(),
        ));
        assert_eq!(parent.resolve_image(&image).unwrap().bytes(), &[1, 2, 3, 255]);
    }

    #[test]
    fn artifact_handles_serialize_content_digest_as_64_lowercase_hex_string() {
        let digest = [0x0au8; 32];
        let expected_hex = sha256_hex(&digest);
        assert_eq!(expected_hex.len(), 64);

        let img = Image::from_handle(
            "img-hex-1",
            "image/png",
            16,
            12,
            digest,
            123,
            Some("grant:img:1".into()),
        )
        .unwrap();
        let img_json = serde_json::to_value(&img).unwrap();
        assert_eq!(img_json["content_digest"], expected_hex);
        assert_eq!(serde_json::from_value::<Image>(img_json).unwrap(), img);

        let vid = Video::from_handle(
            "vid-hex-1",
            "video/mp4",
            32,
            24,
            RationalFps::new(24, 1),
            10,
            416,
            false,
            digest,
            4096,
            None,
        )
        .unwrap();
        let vid_json = serde_json::to_value(&vid).unwrap();
        assert_eq!(vid_json["content_digest"], expected_hex);
        assert_eq!(serde_json::from_value::<Video>(vid_json).unwrap(), vid);

        let aud = Audio::from_handle(
            "aud-hex-1",
            "audio/wav",
            48_000,
            2,
            1000,
            digest,
            96_000,
            None,
        )
        .unwrap();
        let aud_json = serde_json::to_value(&aud).unwrap();
        assert_eq!(aud_json["content_digest"], expected_hex);
        assert_eq!(serde_json::from_value::<Audio>(aud_json).unwrap(), aud);

        let mask = Mask::from_handle("mask-hex-1", "image/png", 8, 8, digest, 64, None).unwrap();
        let mask_json = serde_json::to_value(&mask).unwrap();
        assert_eq!(mask_json["content_digest"], expected_hex);
        assert_eq!(serde_json::from_value::<Mask>(mask_json).unwrap(), mask);

        let ta = TensorArtifact::from_handle(
            "ten-hex-1",
            "test/latent@1",
            TensorDesc::contiguous(vec![1, 4], DType::F32),
            digest,
            16,
            None,
        )
        .unwrap();
        let ta_json = serde_json::to_value(&ta).unwrap();
        assert_eq!(ta_json["content_digest"], expected_hex);
        assert_eq!(
            serde_json::from_value::<TensorArtifact>(ta_json).unwrap(),
            ta
        );
    }

    #[test]
    fn video_writer_enforces_pinned_host_budget_and_streams_chunks_to_the_calls_folder() {
        let folder = tempfile::tempdir().unwrap();
        let files = || std::fs::read_dir(folder.path()).unwrap().count();
        let budget = PinnedHostBudget::with_limit(256);
        let store = Arc::new(Mutex::new(
            ArtifactStore::new()
                .with_host_budget(Arc::clone(&budget))
                .with_video_chunk_bytes(128),
        ));
        store.lock().unwrap().set_folder(Some(folder.path().into()));
        let spec = VideoSpec::mp4(2, 2, RationalFps::new(24, 1));

        // 1. A single frame exceeding the budget (1024 B > 256 B) is out of RAM.
        let mut w_oom = VideoWriter::new(1, spec.clone(), Arc::clone(&store), None).unwrap();
        let huge = HostTensor::from_f32(&vec![1.0_f32; 256], [1, 4, 8, 8]).unwrap();
        let err = w_oom
            .append_host(huge)
            .expect_err("a frame past the budget");
        let short = err.out_of_memory().unwrap().short;
        assert_eq!((short.memory, short.at, short.asked, short.limit), (Memory::Ram, ShortAt::Frames, Some(1024), Some(256)));
        assert!(err.is_oom());
        drop(w_oom);
        assert_eq!((budget.used_bytes(), files()), (0, 0));

        // 2. Streaming 10 x 64 B frames (640 B > 256 B budget) succeeds via bounded chunk flushes.
        let mut w = VideoWriter::new(1, spec.clone(), Arc::clone(&store), None).unwrap();
        for i in 0..10usize {
            // [1, 4, 2, 2] F32 = 16 * 4 = 64 bytes per frame.
            let frame = HostTensor::from_f32(&vec![(i + 1) as f32; 16], [1, 4, 2, 2]).unwrap();
            w.append_host(frame).unwrap();
            assert!(
                budget.used_bytes() <= 128,
                "buffered host bytes {} must stay bounded by chunk threshold",
                budget.used_bytes()
            );
        }
        let video = block_on(w.finish()).unwrap();
        assert_eq!(video.frame_count(), 10);
        assert_eq!(
            budget.used_bytes(),
            0,
            "finish() must release all host budget"
        );

        // 3. On-demand spool reads recover exact frames without holding full clip in RAM.
        let (info, spool, audio, hb) = store.lock().unwrap().resolve_video(&video).unwrap();
        let reader = VideoReader::new(1, info, spool, audio, hb, None);
        assert_eq!(reader.len(), 10);
        let f7 = reader.frame(7).unwrap().to_f32().unwrap();
        assert_eq!(f7, vec![8.0_f32; 16]);
        let win = reader.frames_window(2..5).unwrap();
        assert_eq!(win.len(), 3);
        assert_eq!(win[0].to_f32().unwrap(), vec![3.0_f32; 16]);
        assert_eq!(win[2].to_f32().unwrap(), vec![5.0_f32; 16]);
        assert_eq!(files(), 1);
        drop(reader);
        store.lock().unwrap().remove(video.artifact_id());
        assert_eq!(files(), 0, "the file goes with the video");

        // 4. A call without a folder keeps its frames in memory, where they count until the video goes.
        store.lock().unwrap().set_folder(None);
        let mut w = VideoWriter::new(1, spec, Arc::clone(&store), None).unwrap();
        let frame = |i: usize| HostTensor::from_f32(&vec![i as f32; 16], [1, 4, 2, 2]).unwrap();
        (0..4).for_each(|i| w.append_host(frame(i)).unwrap());
        assert!(w.append_host(frame(4)).is_err_and(|err| err.out_of_memory().is_some()));
        let video = block_on(w.finish()).unwrap();
        assert_eq!(budget.used_bytes(), 256);
        let (_, spool, ..) = store.lock().unwrap().resolve_video(&video).unwrap();
        assert_eq!(spool.read_frame(3).unwrap().to_f32().unwrap(), vec![3.0_f32; 16]);
        drop(spool);
        store.lock().unwrap().remove(video.artifact_id());
        assert_eq!((budget.used_bytes(), files()), (0, 0));
    }

    #[test]
    fn image_encode_defaults_to_rgba_promotes_opaque_tensors_and_composites_rgb8_over_white() {
        assert_eq!(ImageChannels::default(), ImageChannels::Rgba);
        assert_eq!(ImageEncode::webp().channels, ImageChannels::Rgba);
        assert_eq!(ImageEncode::png().channels, ImageChannels::Rgba);
        assert_eq!(ImageEncode::rgb_webp().channels, ImageChannels::Rgb);
        assert_eq!(ImageEncode::rgb_png().channels, ImageChannels::Rgb);

        // 3-channel opaque tensor under default RGBA ImageEncode promotes cleanly to A = 255.
        let t3 = HostTensor::from_f32(&[1.0, -1.0, 0.0, 0.0, -1.0, 1.0], [1, 3, 1, 2]).unwrap();
        let h3 = host_tensor_to_image(&t3, &ImageEncode::webp()).unwrap();
        assert_eq!(h3.format(), HostPixelFormat::Rgba8);
        assert_eq!(h3.bytes(), &[255, 128, 0, 255, 0, 128, 255, 255]);

        // 4-channel transparent tensor preserves exact alpha through WebP & PNG encoding.
        let t4 = HostTensor::from_f32(
            &[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.5],
            [1, 4, 1, 2],
        )
        .unwrap();
        let h4 = host_tensor_to_image(&t4, &ImageEncode::webp().with_range(PixelRange::ZeroToOne))
            .unwrap();
        assert_eq!(h4.format(), HostPixelFormat::Rgba8);
        assert_eq!(h4.bytes(), &[255, 0, 0, 0, 0, 0, 255, 128]);

        let mut store = ArtifactStore::new();
        let webp_img = store
            .register_host_image(h4.clone(), &ImageEncode::webp())
            .unwrap();
        let webp_bytes = store.resolve_image_encoded_bytes(&webp_img).unwrap();
        let hdr = strassen_media::image::decode_webp_lossless_header(webp_bytes).unwrap();
        assert!(hdr.alpha_is_used);
        let (dec_rgba, dw, dh) = strassen_media::image::decode_webp_lossless_rgba(webp_bytes).unwrap();
        assert_eq!((dw, dh), (2, 1));
        assert_eq!(dec_rgba, h4.bytes());

        let png_img = store
            .register_host_image(h4.clone(), &ImageEncode::png())
            .unwrap();
        let png_bytes = store.resolve_image_encoded_bytes(&png_img).unwrap();
        assert_eq!(png_bytes[25], 6, "default PNG must write RGBA (color_type=6)");

        // Explicit rgb_png() writes 3-channel RGB PNG (color_type=2) composited over white.
        let rgb_png_img = store
            .register_host_image(h4.clone(), &ImageEncode::rgb_png())
            .unwrap();
        assert_eq!(store.resolve_image_encoded_bytes(&rgb_png_img).unwrap()[25], 2);

        // `register_image_rgba8` and `register_image_rgb8` both store RGBA8 + RGBA PNG.
        let reg_rgba = store
            .register_image_rgba8(2, 1, vec![255, 0, 0, 255, 0, 255, 0, 0])
            .unwrap();
        assert_eq!(store.resolve_image_encoded_bytes(&reg_rgba).unwrap()[25], 6);
        let opened_rgba = store.resolve_image(&reg_rgba).unwrap();
        assert_eq!(opened_rgba.format(), HostPixelFormat::Rgba8);
        assert_eq!(opened_rgba.bytes(), &[255, 0, 0, 255, 0, 255, 0, 0]);
        // `to_rgb8()` composites straight alpha over white (never leaks hidden green under A=0!).
        assert_eq!(opened_rgba.to_rgb8().unwrap(), vec![255, 0, 0, 255, 255, 255]);

        let reg_rgb = store
            .register_image_rgb8(1, 1, vec![10, 20, 30])
            .unwrap();
        assert_eq!(store.resolve_image_encoded_bytes(&reg_rgb).unwrap()[25], 6);
        let opened_rgb = store.resolve_image(&reg_rgb).unwrap();
        assert_eq!(opened_rgb.format(), HostPixelFormat::Rgba8);
        assert_eq!(opened_rgb.bytes(), &[10, 20, 30, 255]);
    }

    #[test]
    fn public_author_image_encode_rejects_jpeg_and_verifies_png_webp_ranges_and_nonfinite() {
        use crate::author::facade::{SessionRequestHost, with_request};
        use crate::author::{AuthorSession, OperationId, RequestSpec};
        use crate::exec::HardwareBudget;
        use crate::{Engine, SmArch};

        let store = Arc::new(Mutex::new(ArtifactStore::new()));
        let budget = HardwareBudget {
            usable_vram_bytes: 64 << 20,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 1.0,
        };
        let mut session = AuthorSession::new(
            Engine::cpu(SmArch::Sm120),
            RequestSpec::new(1, OperationId::new("test", "encode"), budget),
        );
        let mut host = SessionRequestHost::new(&mut session).with_artifact_store(Arc::clone(&store));

        // Known 3x1 RGBA image with distinct channel order and transparent / half-transparent / opaque alpha.
        let rgba_pixels = vec![
            17u8, 134, 241, 128, // half-transparent -> white composite (136, 194, 248)
            255, 0, 127, 0,      // fully transparent -> white composite (255, 255, 255)
            10, 200, 50, 255,    // opaque -> exact (10, 200, 50)
        ];
        let known_host = HostImage::from_rgba8(3, 1, rgba_pixels.clone()).unwrap();

        with_request(&mut host, |req| {
            // 1. JPEG must fail loudly BEFORE registering any artifact (both image_from_host and image).
            for channels in [ImageChannels::Rgb, ImageChannels::Rgba] {
                let jpeg_enc = ImageEncode {
                    channels,
                    codec: ImageCodec::Jpeg,
                    range: PixelRange::ZeroToOne,
                };
                let err = block_on(req.image_from_host(known_host.clone(), &jpeg_enc))
                    .expect_err("ImageCodec::Jpeg must be rejected instead of tagging PNG as image/jpeg");
                assert!(
                    matches!(err, AuthorError::Unsupported { ref op, .. } if op == "encode_host_image"),
                    "expected AuthorError::Unsupported from encode_host_image, got {err:?}"
                );
            }
            let dev_rgb = block_on(
                req.import(HostTensor::from_f32(&[0.0; 12], [1, 3, 2, 2]).unwrap()),
            )
            .unwrap();
            let err = block_on(req.image(
                &dev_rgb,
                &ImageEncode {
                    channels: ImageChannels::Rgb,
                    codec: ImageCodec::Jpeg,
                    range: PixelRange::ZeroToOne,
                },
            ))
            .expect_err("req.image with ImageCodec::Jpeg must be rejected");
            assert!(
                matches!(err, AuthorError::Unsupported { ref op, .. } if op == "encode_host_image")
            );
            assert!(
                store.lock().unwrap().is_empty(),
                "rejected JPEG encode must register zero artifacts"
            );

            // 2. PNG RGBA & lossless WebP RGBA preserve exact dimensions, MIME, channel order, and alpha.
            let png_rgba =
                block_on(req.image_from_host(known_host.clone(), &ImageEncode::png())).unwrap();
            assert_eq!((png_rgba.media_type(), png_rgba.size()), ("image/png", [3, 1]));
            let webp_rgba =
                block_on(req.image_from_host(known_host.clone(), &ImageEncode::webp())).unwrap();
            assert_eq!(
                (webp_rgba.media_type(), webp_rgba.size()),
                ("image/webp", [3, 1])
            );

            // 3. PNG RGB & WebP RGB composite straight alpha over white with exact half-transparent rounding.
            let png_rgb =
                block_on(req.image_from_host(known_host.clone(), &ImageEncode::rgb_png())).unwrap();
            assert_eq!((png_rgb.media_type(), png_rgb.size()), ("image/png", [3, 1]));
            let webp_rgb =
                block_on(req.image_from_host(known_host, &ImageEncode::rgb_webp())).unwrap();
            assert_eq!(
                (webp_rgb.media_type(), webp_rgb.size()),
                ("image/webp", [3, 1])
            );

            let expected_rgb = vec![136u8, 194, 248, 255, 255, 255, 10, 200, 50];
            let expected_rgb_as_rgba =
                vec![136u8, 194, 248, 255, 255, 255, 255, 255, 10, 200, 50, 255];
            {
                let guard = store.lock().unwrap();
                let png_bytes = guard.resolve_image_encoded_bytes(&png_rgba).unwrap();
                assert_eq!(png_bytes[25], 6);
                assert_eq!(
                    strassen_media::image::try_decode_png(png_bytes, true),
                    Some((3, 1, rgba_pixels.clone()))
                );
                let webp_bytes = guard.resolve_image_encoded_bytes(&webp_rgba).unwrap();
                assert!(
                    strassen_media::image::decode_webp_lossless_header(webp_bytes)
                        .unwrap()
                        .alpha_is_used
                );
                assert_eq!(
                    strassen_media::image::decode_webp_lossless_rgba(webp_bytes).unwrap(),
                    (rgba_pixels, 3, 1)
                );
                let png_rgb_bytes = guard.resolve_image_encoded_bytes(&png_rgb).unwrap();
                assert_eq!(png_rgb_bytes[25], 2);
                assert_eq!(
                    strassen_media::image::try_decode_png(png_rgb_bytes, false),
                    Some((3, 1, expected_rgb))
                );
                let webp_rgb_bytes = guard.resolve_image_encoded_bytes(&webp_rgb).unwrap();
                assert_eq!(
                    strassen_media::image::decode_webp_lossless_rgba(webp_rgb_bytes).unwrap(),
                    (expected_rgb_as_rgba, 3, 1)
                );
            }

            // 4. Range conversion (ZeroToOne, NegOneToOne, ZeroTo255) and non-finite -> 0 via req.image.
            let nonfinite = HostTensor::from_f32(
                &[
                    f32::NAN, 0.5,         // R plane
                    f32::INFINITY, 1.5,    // G plane
                    f32::NEG_INFINITY, -0.5, // B plane
                ],
                [1, 3, 1, 2],
            )
            .unwrap();
            let h_01 = host_tensor_to_image(
                &nonfinite,
                &ImageEncode::rgb_png().with_range(PixelRange::ZeroToOne),
            )
            .unwrap();
            assert_eq!(h_01.bytes(), &[0, 0, 0, 128, 255, 0]);
            let h_neg = host_tensor_to_image(
                &nonfinite,
                &ImageEncode::rgb_png().with_range(PixelRange::NegOneToOne),
            )
            .unwrap();
            assert_eq!(h_neg.bytes(), &[0, 0, 0, 191, 255, 64]);

            let t_255 =
                HostTensor::from_f32(&[12.0, 300.0, 34.0, -5.0, 56.0, 128.0], [1, 3, 1, 2])
                    .unwrap();
            let dev_255 = block_on(req.import(t_255)).unwrap();
            let img_255 = block_on(req.image(
                &dev_255,
                &ImageEncode::webp().with_range(PixelRange::ZeroTo255),
            ))
            .unwrap();
            let guard = store.lock().unwrap();
            let bytes_255 = guard.resolve_image_encoded_bytes(&img_255).unwrap();
            assert_eq!(
                strassen_media::image::decode_webp_lossless_rgba(bytes_255).unwrap(),
                (vec![12, 34, 56, 255, 255, 0, 128, 255], 2, 1)
            );
        });
    }
}
