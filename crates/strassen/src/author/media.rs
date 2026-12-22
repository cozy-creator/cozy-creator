//! Immutable typed media & tensor artifact handles, bounded outputs, host media views,
//! streaming video handles, `Prompt`/`Enhance`, and host-side `ArtifactStore`
//! (`API-REVISION.md` A11, A18, A19; `cr-444` Spec #2; `review-5400-author.md` S9).
//!
//! Public artifacts are compact immutable handles (`artifact_id`, `media_type`, typed dims,
//! SHA-256 `content_digest`, optional `byte_grant`) — NEVER raw pixel `Vec<u8>` embedded in JSON.
//! Strictly `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::marker::PhantomData;
use std::ops::Deref;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use cozy_plugin_spec::{InputFieldSchema, MediaKind, SchemaError, StagedInputs};
use cozytensors::sha256::{Sha256, digest as sha256_digest, hex as sha256_hex};
use serde::{Deserialize, Deserializer, Serialize};

use crate::author::host_tensor::HostTensor;
use crate::author::net::{AuthorError, AuthorResult};
use crate::author::pending::Pending;
use crate::exec::graph::{DType, Layout, TensorDesc};

type Brand<'r> = PhantomData<fn(&'r ()) -> &'r ()>;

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
            AuthorError::ChildCancelled { .. } => "child_cancelled",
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
    content_digest: [u8; 32],
    byte_len: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    byte_grant: Option<String>,
}

impl Video {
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

    /// Convert into interleaved RGB8 bytes (compositing alpha over white if needed).
    pub fn to_rgb8(&self) -> AuthorResult<Vec<u8>> {
        let pixels = (self.width as usize) * (self.height as usize);
        match self.format {
            HostPixelFormat::Rgb8 => Ok(self.bytes.clone()),
            HostPixelFormat::Rgba8 => {
                let mut rgb = Vec::with_capacity(pixels * 3);
                for px in self.bytes.chunks_exact(4) {
                    rgb.extend_from_slice(&px[..3]);
                }
                Ok(rgb)
            }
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
                    for ch in 0..3 {
                        let c = &px[ch * 4..(ch + 1) * 4];
                        let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                        rgb.push((v.clamp(0.0, 1.0) * 255.0).round() as u8);
                    }
                }
                Ok(rgb)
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
}

/// Channel layout encoded by `req.image` / `req.image_from_host` (`API-REVISION.md` A11).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ImageChannels {
    #[default]
    Rgb,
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
    pub const fn webp() -> Self {
        Self {
            channels: ImageChannels::Rgb,
            codec: ImageCodec::Webp,
            range: PixelRange::NegOneToOne,
        }
    }

    pub const fn png() -> Self {
        Self {
            channels: ImageChannels::Rgb,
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

/// Windowed host video reader returned by `req.open_video(&video)` (`API-REVISION.md` A11).
///
/// Borrows NO `&mut Request<'r>` so callers can read frame windows alongside `req.advance` /
/// `req.compute` calls.
pub struct VideoReader<'r> {
    info: VideoInfo,
    frames: Arc<Vec<HostTensor>>,
    audio: Option<Audio>,
    _brand: Brand<'r>,
}

impl<'r> VideoReader<'r> {
    pub(crate) fn new(info: VideoInfo, frames: Arc<Vec<HostTensor>>, audio: Option<Audio>) -> Self {
        Self {
            info,
            frames,
            audio,
            _brand: PhantomData,
        }
    }

    #[inline]
    pub fn info(&self) -> &VideoInfo {
        &self.info
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.frames.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    #[inline]
    pub fn audio(&self) -> Option<&Audio> {
        self.audio.as_ref()
    }

    /// Read one host frame by index without decoding the full clip into memory.
    pub fn frame(&self, index: usize) -> AuthorResult<HostTensor> {
        self.frames
            .get(index)
            .cloned()
            .ok_or_else(|| AuthorError::InvalidShape {
                op: "VideoReader::frame".into(),
                detail: format!(
                    "frame index {index} out of bounds for {} frames",
                    self.frames.len()
                ),
            })
    }

    /// Read a contiguous frame window `[range.start..range.end]` as host frames.
    pub fn frames_window(&self, range: std::ops::Range<usize>) -> AuthorResult<Vec<HostTensor>> {
        if range.start > range.end || range.end > self.frames.len() {
            return Err(AuthorError::InvalidShape {
                op: "VideoReader::frames_window".into(),
                detail: format!(
                    "frame range {:?} out of bounds for {} frames",
                    range,
                    self.frames.len()
                ),
            });
        }
        Ok(self.frames[range].to_vec())
    }
}

struct VideoWriterInner {
    spec: VideoSpec,
    frames: Vec<HostTensor>,
    audio: Option<Audio>,
    finished: bool,
}

/// Streaming video writer returned by `req.video_writer(&spec)` (`API-REVISION.md` A11).
///
/// Borrows NO `&mut Request<'r>`; frames can be appended from `Request::video_append` or host
/// buffers while the GPU runs, then finalized into an immutable [`Video`] artifact via `finish()`.
pub struct VideoWriter<'r> {
    request_nonce: u64,
    inner: Arc<Mutex<VideoWriterInner>>,
    store: Arc<Mutex<ArtifactStore>>,
    _brand: Brand<'r>,
}

impl<'r> VideoWriter<'r> {
    pub(crate) fn new(
        request_nonce: u64,
        spec: VideoSpec,
        store: Arc<Mutex<ArtifactStore>>,
    ) -> Self {
        let audio = spec.audio.clone();
        Self {
            request_nonce,
            inner: Arc::new(Mutex::new(VideoWriterInner {
                spec,
                frames: Vec::new(),
                audio,
                finished: false,
            })),
            store,
            _brand: PhantomData,
        }
    }

    #[inline]
    pub(crate) fn request_nonce(&self) -> u64 {
        self.request_nonce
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

    /// Append a host frame tensor directly.
    pub fn append_host(&mut self, frame: HostTensor) -> AuthorResult<()> {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if g.finished {
            return Err(AuthorError::InvalidOp {
                op: "VideoWriter::append_host".into(),
                detail: "cannot append frames after VideoWriter::finish".into(),
            });
        }
        g.frames.push(frame);
        Ok(())
    }

    /// Finalize the streamed video into an immutable [`Video`] artifact handle stored in the host
    /// artifact store.
    pub fn finish(self) -> Pending<'r, Video> {
        let res = (|| {
            let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if g.finished {
                return Err(AuthorError::InvalidOp {
                    op: "VideoWriter::finish".into(),
                    detail: "VideoWriter already finished".into(),
                });
            }
            g.finished = true;
            let frames = std::mem::take(&mut g.frames);
            let audio = g.audio.take();
            let spec = g.spec.clone();
            drop(g);
            let mut store = self.store.lock().unwrap_or_else(|e| e.into_inner());
            store.register_video(&spec, frames, audio)
        })();
        Pending::ready(res)
    }
}

// ============================================================================
// Prompt & Enhance (`API-REVISION.md` A18)
// ============================================================================

/// Unique call identifier linking a resolved prompt enhancement to its child call (`API-REVISION.md` A18).
pub type CallId = u64;

/// Prompt enhancement policy / resolution state (`API-REVISION.md` A18, `f0fb08ccc` §4).
///
/// The call service applies no implicit enhancement: `Enhance::Auto` is resolved explicitly
/// inside the package's own entrypoint (or skipped gracefully when no enhancer is installed).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum Enhance {
    /// Run the package's declared prompt enhancement inside the entrypoint when installed.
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

// ============================================================================
// Host-Side Immutable Artifact Store (NEVER exported in `strassen::prelude`)
// ============================================================================

#[derive(Debug, Clone)]
enum StoredPayload {
    Image {
        host: HostImage,
        encoded: Vec<u8>,
    },
    Tensor(HostTensor),
    Video {
        info: VideoInfo,
        frames: Arc<Vec<HostTensor>>,
        audio: Option<Audio>,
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
#[derive(Debug, Default)]
pub struct ArtifactStore {
    entries: BTreeMap<String, StoredEntry>,
}

impl ArtifactStore {
    pub fn new() -> Self {
        Self::default()
    }

    fn next_id(prefix: &str, digest: &[u8; 32]) -> (String, String) {
        let seq = NEXT_ARTIFACT_SEQ.fetch_add(1, Ordering::Relaxed);
        let short = &sha256_hex(digest)[..16];
        let id = format!("{prefix}-{seq}-{short}");
        let grant = format!("grant:{prefix}:{seq}:{short}");
        (id, grant)
    }

    /// Register raw interleaved RGB8 pixels as an immutable [`Image`] handle.
    pub fn register_image_rgb8(
        &mut self,
        width: u32,
        height: u32,
        rgb8: Vec<u8>,
    ) -> AuthorResult<Image> {
        let host = HostImage::from_rgb8(width, height, rgb8)?;
        let encoded =
            strassen_media::image::encode_png_rgb(host.bytes(), width, height).map_err(|e| {
                AuthorError::InvalidOp {
                    op: "ArtifactStore::register_image_rgb8".into(),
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

    /// Register a [`HostImage`] encoded according to `enc` as an immutable [`Image`] handle.
    pub fn register_host_image(
        &mut self,
        host: HostImage,
        enc: &ImageEncode,
    ) -> AuthorResult<Image> {
        let (w, h) = (host.width(), host.height());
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
                Err(_) => HostImage::from_rgb8(
                    width,
                    height,
                    vec![0u8; (width as usize) * (height as usize) * 3],
                )?,
            }
        } else if encoded.len() == (width as usize) * (height as usize) * 3 {
            HostImage::from_rgb8(width, height, encoded.clone())?
        } else if encoded.len() == (width as usize) * (height as usize) * 4 {
            HostImage::from_rgba8(width, height, encoded.clone())?
        } else {
            HostImage::from_rgb8(
                width,
                height,
                vec![0u8; (width as usize) * (height as usize) * 3],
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

    /// Register streamed video frames + optional audio as an immutable [`Video`] artifact.
    pub fn register_video(
        &mut self,
        spec: &VideoSpec,
        frames: Vec<HostTensor>,
        audio: Option<Audio>,
    ) -> AuthorResult<Video> {
        let mut h = Sha256::new();
        h.update(spec.media_type.as_bytes());
        h.update(&spec.width.to_le_bytes());
        h.update(&spec.height.to_le_bytes());
        let mut byte_len = 0u64;
        for f in &frames {
            h.update(f.bytes());
            byte_len = byte_len.saturating_add(f.byte_len() as u64);
        }
        if let Some(ref a) = audio {
            h.update(&a.content_digest());
        }
        let digest = h.finish();
        let frame_count = frames.len() as u32;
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
        let (id, grant) = Self::next_id("vid", &digest);
        self.entries.insert(
            id.clone(),
            StoredEntry {
                media_type: spec.media_type.clone(),
                content_digest: digest,
                byte_grant: grant.clone(),
                payload: StoredPayload::Video {
                    info,
                    frames: Arc::new(frames),
                    audio: audio.clone(),
                },
            },
        );
        Video::from_handle(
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
        )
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

    /// Resolve a verified [`Image`] artifact into its [`HostImage`].
    pub fn resolve_image(&self, image: &Image) -> AuthorResult<HostImage> {
        let entry = self.verify_entry("ArtifactStore::resolve_image", image)?;
        match &entry.payload {
            StoredPayload::Image { host, .. } => Ok(host.clone()),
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

    /// Resolve a verified [`Video`] artifact into `(VideoInfo, frames, optional_audio)`.
    pub fn resolve_video(
        &self,
        video: &Video,
    ) -> AuthorResult<(VideoInfo, Arc<Vec<HostTensor>>, Option<Audio>)> {
        let entry = self.verify_entry("ArtifactStore::resolve_video", video)?;
        match &entry.payload {
            StoredPayload::Video {
                info,
                frames,
                audio,
            } => Ok((info.clone(), Arc::clone(frames), audio.clone())),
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
    let expected_c = match enc.channels {
        ImageChannels::Rgb => 3,
        ImageChannels::Rgba => 4,
        ImageChannels::Mask => 1,
    };
    if c != expected_c {
        return Err(AuthorError::InvalidShape {
            op: "Request::image".into(),
            detail: format!(
                "ImageEncode {:?} expects {expected_c} channel(s), got {c}",
                enc.channels
            ),
        });
    }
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
    let mut out = Vec::with_capacity(hw * c);
    for y in 0..h {
        for x in 0..w {
            let pix = y * w + x;
            for ch in 0..c {
                out.push(to_u8(vals[ch * hw + pix]));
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
            let rgba = match host.format() {
                HostPixelFormat::Rgba8 => host.bytes().to_vec(),
                _ => {
                    let rgb = host.to_rgb8()?;
                    strassen_media::image::rgb8_to_rgba8(&rgb)
                }
            };
            strassen_media::image::encode_png_rgba(&rgba, w, h).map_err(|e| {
                AuthorError::InvalidOp {
                    op: "encode_host_image".into(),
                    detail: e.to_string(),
                }
            })
        }
        (ImageCodec::Webp, ImageChannels::Rgba) => {
            let rgba = match host.format() {
                HostPixelFormat::Rgba8 => host.bytes().to_vec(),
                _ => {
                    let rgb = host.to_rgb8()?;
                    strassen_media::image::rgb8_to_rgba8(&rgb)
                }
            };
            strassen_media::image::encode_webp_rgba(&rgba, w, h).map_err(|e| {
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
        (ImageCodec::Png | ImageCodec::Jpeg, _) => {
            let rgb = host.to_rgb8()?;
            strassen_media::image::encode_png_rgb(&rgb, w, h).map_err(|e| AuthorError::InvalidOp {
                op: "encode_host_image".into(),
                detail: e.to_string(),
            })
        }
    }
}
