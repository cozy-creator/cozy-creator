//! Wire input value types shared across Cozy Strassen model crates.

use std::cell::Cell;
use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};

thread_local! {
    static DEFER_UNSTAGEABLE_MEDIA: Cell<bool> = const { Cell::new(false) };
}

fn is_deferring_unstageable_media() -> bool {
    DEFER_UNSTAGEABLE_MEDIA.with(Cell::get)
}

/// Scoped runtime-boundary guard allowing unstageable raw filesystem paths (e.g. `/etc/passwd`)
/// to parse into a marked [`StagedMedia`] during `PrepareRequest` so `Invoke` refuses them with
/// `SchemaError::UnresolvedStagedMedia` (`cr-359` `input_not_staged`) — without placeholder JSON
/// surgery and without relaxing strict rejection of `data:` URIs, control chars, or malformed refs.
pub fn with_deferred_unstageable_media<R>(f: impl FnOnce() -> R) -> R {
    struct ResetGuard(bool);
    impl Drop for ResetGuard {
        fn drop(&mut self) {
            DEFER_UNSTAGEABLE_MEDIA.with(|c| c.set(self.0));
        }
    }
    let prev = DEFER_UNSTAGEABLE_MEDIA.with(|c| {
        let old = c.get();
        c.set(true);
        old
    });
    let _guard = ResetGuard(prev);
    f()
}

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::error::SchemaError;
use crate::spec::{
    CanvasPolicy, DefaultValue, FieldConstraint, FieldType, FieldWire, InputFieldSpec,
};
use crate::traits::FlattenInputs;

/// Kind of media carried by a staged input reference.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MediaKind {
    Image,
    Video,
    Audio,
}

impl MediaKind {
    /// Canonical lowercase wire name (`"image"`, `"video"`, or `"audio"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Image => "image",
            Self::Video => "video",
            Self::Audio => "audio",
        }
    }
}

/// Resolved metadata for a staged media asset looked up from [`StagedInputs`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ResolvedStagedMedia {
    pub id: String,
    pub kind: MediaKind,
    pub media_type: String,
    pub byte_len: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<PathBuf>,
}

impl ResolvedStagedMedia {
    /// Construct a file-backed [`ResolvedStagedMedia`] from a staged local path.
    pub fn from_path(id: impl Into<String>, kind: MediaKind, path: PathBuf) -> Self {
        let byte_len = std::fs::metadata(&path).map_or(0, |m| m.len());
        let media_type = match kind {
            MediaKind::Image => "application/octet-stream",
            MediaKind::Video => "video/mp4",
            MediaKind::Audio => "audio/wav",
        }
        .to_owned();
        Self {
            id: id.into(),
            kind,
            media_type,
            byte_len,
            sha256: None,
            width: None,
            height: None,
            duration_s: None,
            path: Some(path),
        }
    }

    /// Borrow the staged local filesystem path, if attached.
    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }
}

/// Lookup table of pre-staged media assets available for a single request execution.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StagedInputs {
    entries: BTreeMap<String, ResolvedStagedMedia>,
}

impl StagedInputs {
    /// Create an empty staged-media lookup map.
    pub fn new() -> Self {
        Self::default()
    }

    /// Insert a resolved staged media asset keyed by its canonical `id`.
    pub fn insert(&mut self, item: ResolvedStagedMedia) -> Option<ResolvedStagedMedia> {
        self.entries.insert(item.id.clone(), item)
    }

    /// Builder-style helper for inserting one staged media asset.
    pub fn with(mut self, item: ResolvedStagedMedia) -> Self {
        self.insert(item);
        self
    }

    /// Look up a staged media asset by its reference `id`.
    pub fn get(&self, id: &str) -> Option<&ResolvedStagedMedia> {
        self.entries.get(id)
    }

    /// Whether a staged media asset with `id` is registered.
    pub fn contains(&self, id: &str) -> bool {
        self.entries.contains_key(id)
    }

    /// Number of staged media assets in this lookup map.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether no staged media assets are registered.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Iterate over all `(id, ResolvedStagedMedia)` pairs in canonical key order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &ResolvedStagedMedia)> {
        self.entries.iter().map(|(k, v)| (k.as_str(), v))
    }
}

/// Typed staged media reference for `Image`, `Video`, or `Audio` inputs.
///
/// Rejects `data:` URIs, remote/file URLs, raw filesystem paths, and path traversal sequences
/// on both deserialization and staged resolution.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct StagedMedia {
    id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    kind: Option<MediaKind>,
    #[serde(skip)]
    resolved: Option<ResolvedStagedMedia>,
    /// Set ONLY inside [`with_deferred_unstageable_media`] when a raw worker path was deferred
    /// from `PrepareRequest` to `Invoke` so [`Self::resolve`] refuses it deterministically with
    /// `UnresolvedStagedMedia` even against a poisoned [`StagedInputs`].
    #[serde(skip)]
    unstageable_field: Option<String>,
}

fn parse_staged_media_id_or_defer(
    field: &str,
    id: String,
    kind: Option<MediaKind>,
) -> Result<StagedMedia, SchemaError> {
    match validate_staged_media_id(field, &id) {
        Ok(()) => Ok(StagedMedia {
            id,
            kind,
            resolved: None,
            unstageable_field: None,
        }),
        Err(SchemaError::InvalidStagedMediaRef {
            field: f,
            value: raw,
            ..
        }) if is_deferring_unstageable_media()
            && !raw.is_empty()
            && raw.trim() == raw
            && !raw.bytes().any(|b| b.is_ascii_control())
            && !raw.to_ascii_lowercase().starts_with("data:") =>
        {
            Ok(StagedMedia {
                id: raw,
                kind,
                resolved: None,
                unstageable_field: Some(f),
            })
        }
        Err(e) => Err(e),
    }
}

impl StagedMedia {
    /// Construct a validated staged media reference from its canonical staged ID.
    pub fn new(id: impl Into<String>) -> Result<Self, SchemaError> {
        let id = id.into();
        validate_staged_media_id("staged_media", &id)?;
        Ok(Self {
            id,
            kind: None,
            resolved: None,
            unstageable_field: None,
        })
    }

    /// Construct a validated staged media reference with an explicit declared [`MediaKind`].
    pub fn with_kind(id: impl Into<String>, kind: MediaKind) -> Result<Self, SchemaError> {
        let id = id.into();
        validate_staged_media_id("staged_media", &id)?;
        Ok(Self {
            id,
            kind: Some(kind),
            resolved: None,
            unstageable_field: None,
        })
    }

    /// Parse a wire JSON value (either a string `"<id>"` or object `{"id": "<id>", "kind"?: ...}`)
    /// into a validated [`StagedMedia`], preserving exact [`SchemaError`] variants.
    pub fn from_wire_value(field: &str, value: serde_json::Value) -> Result<Self, SchemaError> {
        match value {
            serde_json::Value::String(id) => parse_staged_media_id_or_defer(field, id, None),
            serde_json::Value::Object(mut obj) => {
                let id_val = obj
                    .remove("id")
                    .or_else(|| obj.remove("file"))
                    .or_else(|| obj.remove("asset"))
                    .ok_or_else(|| SchemaError::InvalidType {
                        field: field.to_owned(),
                        message:
                            "staged media object must contain string field `id`, `file`, or `asset`"
                                .to_owned(),
                    })?;
                let id = id_val
                    .as_str()
                    .ok_or_else(|| SchemaError::InvalidType {
                        field: field.to_owned(),
                        message: "staged media reference must be a string".to_owned(),
                    })?
                    .to_owned();
                let kind_val = obj.remove("kind").or_else(|| obj.remove("type"));
                let kind = match kind_val {
                    None | Some(serde_json::Value::Null) => None,
                    Some(v) => Some(serde_json::from_value::<MediaKind>(v).map_err(|e| {
                        SchemaError::InvalidType {
                            field: field.to_owned(),
                            message: format!("invalid staged media `kind`: {e}"),
                        }
                    })?),
                };
                // Accept optional Calcifer Media envelope metadata keys without silently ignoring
                // arbitrary unknown keys.
                obj.remove("description");
                obj.remove("latents");
                obj.remove("own");
                obj.remove("metadata");
                if let Some((unknown, _)) = obj.into_iter().next() {
                    return Err(SchemaError::InvalidType {
                        field: field.to_owned(),
                        message: format!("unexpected key `{unknown}` in staged media object"),
                    });
                }
                parse_staged_media_id_or_defer(field, id, kind)
            }
            other => Err(SchemaError::InvalidType {
                field: field.to_owned(),
                message: format!(
                    "expected staged media reference string or object, got {}",
                    json_type_name(&other)
                ),
            }),
        }
    }

    /// The canonical staged media identifier.
    pub fn id(&self) -> &str {
        &self.id
    }

    /// Declared or resolved [`MediaKind`], if known.
    pub fn kind(&self) -> Option<MediaKind> {
        self.kind
    }

    /// Resolved staged media metadata after [`Self::resolve`] succeeds.
    pub fn resolved(&self) -> Option<&ResolvedStagedMedia> {
        self.resolved.as_ref()
    }

    /// Whether this reference has been resolved against [`StagedInputs`].
    pub fn is_resolved(&self) -> bool {
        self.resolved.is_some()
    }

    /// Whether this reference carried a deferred unstageable raw path (`cr-359`).
    pub fn is_unstageable(&self) -> bool {
        self.unstageable_field.is_some()
    }

    /// Re-validate that the reference ID is safe (not a `data:` URI or filesystem path).
    pub fn validate_ref(&self, field: &str) -> Result<(), SchemaError> {
        if self.unstageable_field.is_some() && is_deferring_unstageable_media() {
            return Ok(());
        }
        validate_staged_media_id(field, &self.id)
    }

    /// Resolve this reference against `staged`, enforcing `expected_kind` and ref safety.
    pub fn resolve(
        &mut self,
        field: &str,
        expected_kind: MediaKind,
        staged: &StagedInputs,
    ) -> Result<(), SchemaError> {
        if let Some(ref orig_field) = self.unstageable_field {
            return Err(SchemaError::UnresolvedStagedMedia {
                field: orig_field.clone(),
                id: self.id.clone(),
                expected_kind: self.kind.unwrap_or(expected_kind),
            });
        }
        self.validate_ref(field)?;
        if let Some(declared) = self.kind
            && declared != expected_kind
        {
            return Err(SchemaError::StagedMediaKindMismatch {
                field: field.to_owned(),
                id: self.id.clone(),
                expected: expected_kind,
                actual: declared,
            });
        }
        let Some(entry) = staged.get(&self.id) else {
            return Err(SchemaError::UnresolvedStagedMedia {
                field: field.to_owned(),
                id: self.id.clone(),
                expected_kind,
            });
        };
        if entry.kind != expected_kind {
            return Err(SchemaError::StagedMediaKindMismatch {
                field: field.to_owned(),
                id: self.id.clone(),
                expected: expected_kind,
                actual: entry.kind,
            });
        }
        self.kind = Some(entry.kind);
        self.resolved = Some(entry.clone());
        Ok(())
    }

    /// Resolve this reference against `staged`, enforcing that its kind is one of `allowed_kinds`.
    pub fn resolve_any_of(
        &mut self,
        field: &str,
        allowed_kinds: &[MediaKind],
        staged: &StagedInputs,
    ) -> Result<(), SchemaError> {
        let fallback_expected = allowed_kinds.first().copied().unwrap_or(MediaKind::Image);
        if let Some(ref orig_field) = self.unstageable_field {
            return Err(SchemaError::UnresolvedStagedMedia {
                field: orig_field.clone(),
                id: self.id.clone(),
                expected_kind: self.kind.unwrap_or(fallback_expected),
            });
        }
        self.validate_ref(field)?;
        let Some(entry) = staged.get(&self.id) else {
            return Err(SchemaError::UnresolvedStagedMedia {
                field: field.to_owned(),
                id: self.id.clone(),
                expected_kind: self.kind.unwrap_or(fallback_expected),
            });
        };
        if let Some(declared) = self.kind
            && declared != entry.kind
        {
            return Err(SchemaError::StagedMediaKindMismatch {
                field: field.to_owned(),
                id: self.id.clone(),
                expected: declared,
                actual: entry.kind,
            });
        }
        if !allowed_kinds.contains(&entry.kind) {
            return Err(SchemaError::StagedMediaKindMismatch {
                field: field.to_owned(),
                id: self.id.clone(),
                expected: fallback_expected,
                actual: entry.kind,
            });
        }
        self.kind = Some(entry.kind);
        self.resolved = Some(entry.clone());
        Ok(())
    }
}

impl<'de> Deserialize<'de> for StagedMedia {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = serde_json::Value::deserialize(deserializer)?;
        Self::from_wire_value("staged_media", value).map_err(serde::de::Error::custom)
    }
}

/// Validate that `raw` is a safe staged media reference ID — never a `data:` URI, URL, raw
/// filesystem path, or path-traversal string.
pub(crate) fn validate_staged_media_id(field: &str, raw: &str) -> Result<(), SchemaError> {
    let err = |reason: &str| SchemaError::InvalidStagedMediaRef {
        field: field.to_owned(),
        value: raw.to_owned(),
        reason: reason.to_owned(),
    };

    if raw.is_empty() || raw.trim() != raw {
        return Err(err(
            "staged media reference must be non-empty without surrounding whitespace",
        ));
    }
    if raw.len() > 256 {
        return Err(err("staged media reference exceeds 256 bytes"));
    }
    if raw.bytes().any(|b| b == 0 || b.is_ascii_control()) {
        return Err(err(
            "staged media reference must not contain control characters",
        ));
    }

    let lower = raw.to_ascii_lowercase();
    if lower.starts_with("data:") {
        return Err(err(
            "inline `data:` URIs are forbidden; stage the media first and pass its reference id",
        ));
    }
    if lower.starts_with("file:") {
        return Err(err(
            "`file:` URIs and raw filesystem paths are forbidden; pass a staged media reference id",
        ));
    }
    if lower.starts_with("http://")
        || lower.starts_with("https://")
        || lower.starts_with("ftp://")
        || lower.starts_with("blob:")
    {
        return Err(err(
            "remote or blob URLs are forbidden; stage the media first and pass its reference id",
        ));
    }
    if raw.contains("..") {
        return Err(err(
            "path traversal (`..`) is forbidden in staged media references",
        ));
    }
    if raw.contains('/') || raw.contains('\\') || raw.starts_with('.') || raw.starts_with('~') {
        return Err(err(
            "raw filesystem paths are forbidden; pass a staged media reference id",
        ));
    }
    if raw.starts_with(':') || raw.ends_with(':') {
        return Err(err("staged media reference must not start or end with `:`"));
    }
    // Reject Windows drive-letter style prefixes like `C:foo`.
    if let Some((prefix, _)) = raw.split_once(':')
        && prefix.len() == 1
        && prefix.as_bytes()[0].is_ascii_alphabetic()
    {
        return Err(err(
            "raw filesystem paths (drive letters) are forbidden; pass a staged media reference id",
        ));
    }
    if !raw
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b':'))
    {
        return Err(err(
            "staged media reference may contain only ASCII alphanumeric characters, `-`, `_`, `.`, and `:`",
        ));
    }
    Ok(())
}

/// Validated aspect ratio string (e.g. `"16:9"`, `"1:1"`, `"2.39:1"`).
#[derive(Clone, Debug, PartialEq)]
pub struct AspectRatio {
    raw: String,
    width: f64,
    height: f64,
}

impl AspectRatio {
    /// Parse a `"W:H"` aspect ratio string (positive finite numerator and denominator).
    pub fn parse(raw: &str) -> Result<Self, SchemaError> {
        let trimmed = raw.trim();
        let Some((w_str, h_str)) = trimmed.split_once(':') else {
            return Err(SchemaError::InvalidAspectRatio {
                value: raw.to_owned(),
                reason: "expected `W:H` format (for example `16:9`)".to_owned(),
            });
        };
        if h_str.contains(':') {
            return Err(SchemaError::InvalidAspectRatio {
                value: raw.to_owned(),
                reason: "expected a single `:` separator".to_owned(),
            });
        }
        let width: f64 = w_str
            .trim()
            .parse()
            .map_err(|_| SchemaError::InvalidAspectRatio {
                value: raw.to_owned(),
                reason: format!("invalid width component {w_str:?}"),
            })?;
        let height: f64 = h_str
            .trim()
            .parse()
            .map_err(|_| SchemaError::InvalidAspectRatio {
                value: raw.to_owned(),
                reason: format!("invalid height component {h_str:?}"),
            })?;
        if !width.is_finite() || !height.is_finite() || width <= 0.0 || height <= 0.0 {
            return Err(SchemaError::InvalidAspectRatio {
                value: raw.to_owned(),
                reason: "width and height must be finite positive numbers".to_owned(),
            });
        }
        Ok(Self {
            raw: trimmed.to_owned(),
            width,
            height,
        })
    }

    /// Canonical string representation (`"16:9"`).
    pub fn as_str(&self) -> &str {
        &self.raw
    }

    /// Numeric width-to-height ratio (`width / height`).
    pub fn ratio(&self) -> f64 {
        self.width / self.height
    }

    /// Parsed width component.
    pub fn width_part(&self) -> f64 {
        self.width
    }

    /// Parsed height component.
    pub fn height_part(&self) -> f64 {
        self.height
    }
}

impl fmt::Display for AspectRatio {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.raw)
    }
}

impl Serialize for AspectRatio {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.raw)
    }
}

impl<'de> Deserialize<'de> for AspectRatio {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        Self::parse(&s).map_err(serde::de::Error::custom)
    }
}

/// Output image encoding format.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ImageFormat {
    #[default]
    Png,
    Webp,
    Jpeg,
}

impl ImageFormat {
    /// Canonical lowercase wire string (`"png"`, `"webp"`, `"jpeg"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Png => "png",
            Self::Webp => "webp",
            Self::Jpeg => "jpeg",
        }
    }

    /// MIME media type (`"image/png"`, `"image/webp"`, `"image/jpeg"`).
    pub const fn media_type(self) -> &'static str {
        match self {
            Self::Png => "image/png",
            Self::Webp => "image/webp",
            Self::Jpeg => "image/jpeg",
        }
    }

    /// Parse a wire format string (`"png"`, `"webp"`, `"jpeg"` / `"jpg"`, or MIME type).
    pub fn parse(raw: &str) -> Result<Self, SchemaError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "webp" | "image/webp" => Ok(Self::Webp),
            "png" | "image/png" => Ok(Self::Png),
            "jpeg" | "jpg" | "image/jpeg" => Ok(Self::Jpeg),
            other => Err(SchemaError::Custom {
                field: "output_format".to_owned(),
                message: format!(
                    "unsupported output_format {other:?} (expected `webp`, `png`, or `jpeg`)"
                ),
            }),
        }
    }
}

/// Normalized `[0, 1]` crop/outpaint rectangle for localized in-place editing (`<edit:name>`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EditFrame {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
    /// Workflow (1) Pure Outpainting flag (Owner decision 2026-12-25 / `cr-584`):
    /// when `true` on a single-image outpaint, strictly preserve the source overlap interior and
    /// only extend outpaint margins. Defaults to `false` (Workflow (2): edit freely across the
    /// expanded canvas with zero interior locking).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub preserve_interior: bool,
}

impl EditFrame {
    #[inline]
    pub const fn to_rect(&self) -> [f64; 4] {
        [self.x, self.y, self.w, self.h]
    }
}

/// Reusable canvas sizing input struct (`width`, `height`, `aspect_ratio`, `megapixels`).
///
/// Can be embedded directly with `#[cozy(flatten)]` inside any `#[derive(ModelInputs)]` struct.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CanvasInput {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aspect_ratio: Option<AspectRatio>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub megapixels: Option<f64>,
}

impl CanvasInput {
    /// Resolve concrete `(width, height)` pixel dimensions obeying `policy` (`grid`, `min_side`,
    /// `max_side`, `max_mp`, `default_mp`).
    pub fn resolve(&self, policy: &CanvasPolicy) -> Result<(u32, u32), SchemaError> {
        if policy.grid == 0
            || policy.min_side == 0
            || policy.max_side < policy.min_side
            || !policy.max_mp.is_finite()
            || policy.max_mp <= 0.0
            || !policy.default_mp.is_finite()
            || policy.default_mp <= 0.0
        {
            return Err(SchemaError::InvalidCanvas {
                reason: "invalid CanvasPolicy".to_owned(),
            });
        }

        if let Some(mp) = self.megapixels
            && (!mp.is_finite() || mp <= 0.0 || mp > policy.max_mp)
        {
            return Err(SchemaError::InvalidCanvas {
                reason: format!("megapixels ({mp}) must be in (0, {}]", policy.max_mp),
            });
        }

        match (self.width, self.height) {
            (Some(w), Some(h)) => {
                if w < policy.min_side
                    || w > policy.max_side
                    || h < policy.min_side
                    || h > policy.max_side
                {
                    return Err(SchemaError::InvalidCanvas {
                        reason: format!(
                            "dimensions {w}x{h} outside allowed side range {}..={}",
                            policy.min_side, policy.max_side
                        ),
                    });
                }
                let mp = (f64::from(w) * f64::from(h)) / 1_000_000.0;
                if mp > policy.max_mp {
                    return Err(SchemaError::InvalidCanvas {
                        reason: format!(
                            "dimensions {w}x{h} ({mp:.2} MP) exceed max_mp ({})",
                            policy.max_mp
                        ),
                    });
                }
                let snapped_w = snap_to_grid(w, policy.grid, policy.min_side, policy.max_side);
                let snapped_h = snap_to_grid(h, policy.grid, policy.min_side, policy.max_side);
                Ok((snapped_w, snapped_h))
            }
            (Some(_), None) | (None, Some(_)) => Err(SchemaError::InvalidCanvas {
                reason: "width and height must either both be set or both be omitted".to_owned(),
            }),
            (None, None) => {
                let ratio = self.aspect_ratio.as_ref().map_or(1.0, AspectRatio::ratio);
                let target_mp = self
                    .megapixels
                    .unwrap_or(policy.default_mp)
                    .min(policy.max_mp);
                let area = target_mp * 1_000_000.0;
                let raw_w = (area * ratio).sqrt().round().max(1.0) as u32;
                let raw_h = (area / ratio).sqrt().round().max(1.0) as u32;
                let mut w = snap_to_grid(raw_w, policy.grid, policy.min_side, policy.max_side);
                let mut h = snap_to_grid(raw_h, policy.grid, policy.min_side, policy.max_side);
                let max_pixels = policy.max_mp * 1_000_000.0;
                while f64::from(w) * f64::from(h) > max_pixels {
                    if w >= h && w >= policy.min_side + policy.grid {
                        w -= policy.grid;
                    } else if h >= policy.min_side + policy.grid {
                        h -= policy.grid;
                    } else {
                        break;
                    }
                }
                Ok((w, h))
            }
        }
    }
}

fn snap_to_grid(value: u32, grid: u32, min_side: u32, max_side: u32) -> u32 {
    let clamped = value.clamp(min_side, max_side);
    let rem = clamped % grid;
    let rounded = if rem * 2 >= grid {
        clamped.saturating_add(grid - rem)
    } else {
        clamped - rem
    };
    let min_aligned = min_side.div_ceil(grid).saturating_mul(grid);
    let max_aligned = (max_side / grid).saturating_mul(grid).max(min_aligned);
    rounded.clamp(min_aligned, max_aligned)
}

const CANVAS_INPUT_FIELDS: &[InputFieldSpec] = &[
    InputFieldSpec {
        name: "width",
        aliases: &[],
        doc: "Explicit output width in pixels (must be paired with height).",
        ty: FieldType::U64,
        required: false,
        wire: FieldWire::Optional,
        default: Some(DefaultValue::Null),
        constraints: &[FieldConstraint::RangeI64 { min: 1, max: 16384 }],
        advanced: false,
        prose: false,
        hidden: false,
        inferable: false,
        type_json: None,
        extra_json: None,
        choice_options: &[],
    },
    InputFieldSpec {
        name: "height",
        aliases: &[],
        doc: "Explicit output height in pixels (must be paired with width).",
        ty: FieldType::U64,
        required: false,
        wire: FieldWire::Optional,
        default: Some(DefaultValue::Null),
        constraints: &[FieldConstraint::RangeI64 { min: 1, max: 16384 }],
        advanced: false,
        prose: false,
        hidden: false,
        inferable: false,
        type_json: None,
        extra_json: None,
        choice_options: &[],
    },
    InputFieldSpec {
        name: "aspect_ratio",
        aliases: &[],
        doc: "Target aspect ratio (`W:H`, e.g. `16:9`).",
        ty: FieldType::AspectRatio,
        required: false,
        wire: FieldWire::Optional,
        default: Some(DefaultValue::Null),
        constraints: &[],
        advanced: false,
        prose: false,
        hidden: false,
        inferable: false,
        type_json: None,
        extra_json: None,
        choice_options: &[],
    },
    InputFieldSpec {
        name: "megapixels",
        aliases: &[],
        doc: "Target pixel budget in megapixels.",
        ty: FieldType::F64,
        required: false,
        wire: FieldWire::Optional,
        default: Some(DefaultValue::Null),
        constraints: &[],
        advanced: false,
        prose: false,
        hidden: false,
        inferable: false,
        type_json: None,
        extra_json: None,
        choice_options: &[],
    },
];

impl FlattenInputs for CanvasInput {
    const FLATTENED_FIELDS: &'static [InputFieldSpec] = CANVAS_INPUT_FIELDS;

    fn take_from_wire_map(
        _entrypoint: &'static str,
        map: &mut serde_json::Map<String, serde_json::Value>,
    ) -> Result<Self, SchemaError> {
        let width =
            match map.remove("width") {
                None | Some(serde_json::Value::Null) => None,
                Some(v) => Some(serde_json::from_value::<u32>(v).map_err(|e| {
                    SchemaError::InvalidType {
                        field: "width".to_owned(),
                        message: e.to_string(),
                    }
                })?),
            };
        let height =
            match map.remove("height") {
                None | Some(serde_json::Value::Null) => None,
                Some(v) => Some(serde_json::from_value::<u32>(v).map_err(|e| {
                    SchemaError::InvalidType {
                        field: "height".to_owned(),
                        message: e.to_string(),
                    }
                })?),
            };
        let aspect_ratio = match map.remove("aspect_ratio") {
            None | Some(serde_json::Value::Null) => None,
            Some(serde_json::Value::String(s)) => Some(AspectRatio::parse(&s)?),
            Some(other) => {
                return Err(SchemaError::InvalidType {
                    field: "aspect_ratio".to_owned(),
                    message: format!(
                        "expected aspect ratio string, got {}",
                        json_type_name(&other)
                    ),
                });
            }
        };
        let megapixels =
            match map.remove("megapixels") {
                None | Some(serde_json::Value::Null) => None,
                Some(v) => Some(serde_json::from_value::<f64>(v).map_err(|e| {
                    SchemaError::InvalidType {
                        field: "megapixels".to_owned(),
                        message: e.to_string(),
                    }
                })?),
            };

        Ok(Self {
            width,
            height,
            aspect_ratio,
            megapixels,
        })
    }

    fn write_to_wire_map(
        &self,
        map: &mut serde_json::Map<String, serde_json::Value>,
    ) -> Result<(), SchemaError> {
        if let Some(w) = self.width {
            map.insert("width".into(), serde_json::json!(w));
        }
        if let Some(h) = self.height {
            map.insert("height".into(), serde_json::json!(h));
        }
        if let Some(ref ar) = self.aspect_ratio {
            map.insert(
                "aspect_ratio".into(),
                serde_json::Value::String(ar.as_str().to_owned()),
            );
        }
        if let Some(mp) = self.megapixels {
            map.insert("megapixels".into(), serde_json::json!(mp));
        }
        Ok(())
    }

    fn validate_flattened(&self) -> Result<(), SchemaError> {
        if let Some(w) = self.width
            && (w == 0 || w > 16384)
        {
            return Err(SchemaError::OutOfRangeI64 {
                field: "width".to_owned(),
                value: i64::from(w),
                min: 1,
                max: 16384,
            });
        }
        if let Some(h) = self.height
            && (h == 0 || h > 16384)
        {
            return Err(SchemaError::OutOfRangeI64 {
                field: "height".to_owned(),
                value: i64::from(h),
                min: 1,
                max: 16384,
            });
        }
        if self.width.is_some() ^ self.height.is_some() {
            return Err(SchemaError::InvalidCanvas {
                reason: "width and height must either both be set or both be omitted".to_owned(),
            });
        }
        if let Some(mp) = self.megapixels {
            if !mp.is_finite() {
                return Err(SchemaError::NonFiniteNumber {
                    field: "megapixels".to_owned(),
                    value: mp,
                });
            }
            if mp <= 0.0 {
                return Err(SchemaError::InvalidCanvas {
                    reason: format!("megapixels ({mp}) must be > 0"),
                });
            }
        }
        Ok(())
    }

    fn resolve_staged_flattened(&mut self, _staged: &StagedInputs) -> Result<(), SchemaError> {
        Ok(())
    }
}

fn is_false(v: &bool) -> bool {
    !*v
}

/// Which of a Character's sheets a reference is: whose, and `face` or `body`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CharacterSheet {
    pub character_id: String,
    pub sheet: String,
    /// The model is to get this Character's two sheets as one picture. Whoever writes the prompt says so, as its words depend on it.
    #[serde(default, skip_serializing_if = "is_false")]
    pub joined: bool,
}

/// One staged media reference bound inside a [`PromptInput`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PromptReference {
    pub name: String,
    pub media: StagedMedia,
    /// `reference`; `edit`: the picture or video to change; `returns`: of the take that's going on, whoever it shows comes back into it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(rename = "box", default, skip_serializing_if = "Option::is_none")]
    pub placement_box: Option<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub asset_type: Option<String>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub use_audio: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub voice_owner: Option<String>,
    #[serde(rename = "metadata", default, skip_serializing_if = "Option::is_none")]
    pub character_sheet: Option<CharacterSheet>,
    /// Of a sound that the take being gone on from has already: the second of that take at which it began. It's heard on from there.
    /// Without it, a sound begins with the new part.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub began_s: Option<f64>,
}

/// Structured prompt input: prompt text plus optional ordered staged media references.
///
/// Accepts either a plain JSON string (`"a red fox"`) or a strict JSON object
/// (`{"text": "a red fox", "references": [...]}`) on the wire.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct PromptInput {
    pub text: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub references: Vec<PromptReference>,
}

impl PromptInput {
    /// Construct a text-only prompt with no media references.
    pub fn from_text(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            references: Vec::new(),
        }
    }

    /// Parse a wire JSON value (string or object) into a [`PromptInput`], preserving typed
    /// [`SchemaError`] diagnostics for invalid staged media references.
    pub fn from_wire_value(field: &str, value: serde_json::Value) -> Result<Self, SchemaError> {
        match value {
            serde_json::Value::String(text) => Ok(Self {
                text,
                references: Vec::new(),
            }),
            serde_json::Value::Object(mut obj) => {
                let text = match obj.remove("text") {
                    None => String::new(),
                    Some(serde_json::Value::String(s)) => s,
                    Some(other) => {
                        return Err(SchemaError::InvalidType {
                            field: field.to_owned(),
                            message: format!(
                                "prompt `text` must be a string, got {}",
                                json_type_name(&other)
                            ),
                        });
                    }
                };
                let references = match obj.remove("references") {
                    None | Some(serde_json::Value::Null) => Vec::new(),
                    Some(serde_json::Value::Array(items)) => {
                        let mut refs = Vec::with_capacity(items.len());
                        for (idx, item) in items.into_iter().enumerate() {
                            let ref_field = format!("{field}.references[{idx}]");
                            let placeholder_key = format!("{field}.references.{idx}.file");
                            if let serde_json::Value::String(ref s) = item {
                                if s.trim().is_empty() {
                                    continue;
                                }
                                let media = StagedMedia::from_wire_value(&ref_field, item)?;
                                refs.push(PromptReference {
                                    name: format!("image_{}", idx + 1),
                                    media,
                                    role: None,
                                    description: None,
                                    placement_box: None,
                                    asset_type: None,
                                    use_audio: false,
                                    voice_owner: None,
                                    character_sheet: None,
                                    began_s: None,
                                });
                                continue;
                            }
                            let serde_json::Value::Object(r_obj) = item else {
                                return Err(SchemaError::InvalidType {
                                    field: ref_field,
                                    message: "prompt reference must be a JSON object or staged id"
                                        .to_owned(),
                                });
                            };
                            if let Some(parsed) = parse_prompt_reference_obj(
                                r_obj,
                                &ref_field,
                                None,
                                format!("image_{}", idx + 1),
                                placeholder_key,
                            )? {
                                refs.push(parsed);
                            }
                        }
                        refs
                    }
                    Some(serde_json::Value::Object(items)) => {
                        let mut refs = Vec::with_capacity(items.len());
                        for (key, item) in items {
                            if item.is_null() {
                                continue;
                            }
                            let ref_field = format!("{field}.references.{key}");
                            let placeholder_key = format!("{field}.references.{key}.file");
                            match item {
                                serde_json::Value::String(ref s) if s.trim().is_empty() => continue,
                                serde_json::Value::String(_) => {
                                    let media = StagedMedia::from_wire_value(&ref_field, item)?;
                                    refs.push(PromptReference {
                                        name: key,
                                        media,
                                        role: None,
                                        description: None,
                                        placement_box: None,
                                        asset_type: None,
                                        use_audio: false,
                                        voice_owner: None,
                                        character_sheet: None,
                                        began_s: None,
                                    });
                                }
                                serde_json::Value::Object(r_obj) => {
                                    if let Some(parsed) = parse_prompt_reference_obj(
                                        r_obj,
                                        &ref_field,
                                        Some(key.clone()),
                                        key,
                                        placeholder_key,
                                    )? {
                                        refs.push(parsed);
                                    }
                                }
                                other => {
                                    return Err(SchemaError::InvalidType {
                                        field: ref_field,
                                        message: format!(
                                            "prompt reference must be a JSON object or staged id, got {}",
                                            json_type_name(&other)
                                        ),
                                    });
                                }
                            }
                        }
                        refs
                    }
                    Some(other) => {
                        return Err(SchemaError::InvalidType {
                            field: field.to_owned(),
                            message: format!(
                                "prompt `references` must be an array or object, got {}",
                                json_type_name(&other)
                            ),
                        });
                    }
                };
                if let Some((unknown, _)) = obj.into_iter().next() {
                    return Err(SchemaError::InvalidType {
                        field: field.to_owned(),
                        message: format!("unexpected key `{unknown}` in prompt object"),
                    });
                }
                Ok(Self { text, references })
            }
            other => Err(SchemaError::InvalidType {
                field: field.to_owned(),
                message: format!(
                    "expected prompt string or object, got {}",
                    json_type_name(&other)
                ),
            }),
        }
    }

    /// Re-validate every staged media reference attached to this prompt.
    pub fn validate_refs(&self, field: &str) -> Result<(), SchemaError> {
        for (idx, r) in self.references.iter().enumerate() {
            r.media
                .validate_ref(&format!("{field}.references[{idx}]"))?;
        }
        Ok(())
    }

    /// Resolve every attached prompt reference against `staged`, enforcing `allowed_kinds`.
    pub fn resolve_staged(
        &mut self,
        field: &str,
        allowed_kinds: &[MediaKind],
        staged: &StagedInputs,
    ) -> Result<(), SchemaError> {
        for (idx, r) in self.references.iter_mut().enumerate() {
            r.media
                .resolve_any_of(&format!("{field}.references[{idx}]"), allowed_kinds, staged)?;
        }
        Ok(())
    }
}

impl<'de> Deserialize<'de> for PromptInput {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = serde_json::Value::deserialize(deserializer)?;
        Self::from_wire_value("prompt", value).map_err(serde::de::Error::custom)
    }
}

pub(crate) fn json_type_name(v: &serde_json::Value) -> &'static str {
    match v {
        serde_json::Value::Null => "null",
        serde_json::Value::Bool(_) => "bool",
        serde_json::Value::Number(_) => "number",
        serde_json::Value::String(_) => "string",
        serde_json::Value::Array(_) => "array",
        serde_json::Value::Object(_) => "object",
    }
}

fn parse_prompt_reference_obj(
    mut r_obj: serde_json::Map<String, serde_json::Value>,
    ref_field: &str,
    map_key: Option<String>,
    default_name: String,
    placeholder_key: String,
) -> Result<Option<PromptReference>, SchemaError> {
    let explicit_kind = match r_obj.remove("type").or_else(|| r_obj.remove("kind")) {
        None | Some(serde_json::Value::Null) => None,
        Some(serde_json::Value::String(s)) => {
            let norm = serde_json::Value::String(s.trim().to_ascii_lowercase());
            Some(serde_json::from_value::<MediaKind>(norm).map_err(|e| {
                SchemaError::InvalidType {
                    field: ref_field.to_owned(),
                    message: format!("invalid prompt reference `type`: {e}"),
                }
            })?)
        }
        Some(v) => Some(serde_json::from_value::<MediaKind>(v).map_err(|e| {
            SchemaError::InvalidType {
                field: ref_field.to_owned(),
                message: format!("invalid prompt reference `type`: {e}"),
            }
        })?),
    };
    let name = match r_obj
        .remove("name")
        .or_else(|| r_obj.remove("key"))
        .or_else(|| r_obj.remove("id"))
        .or_else(|| r_obj.remove("label"))
    {
        Some(serde_json::Value::String(s)) if !s.trim().is_empty() => s,
        Some(_) => {
            return Err(SchemaError::InvalidType {
                field: ref_field.to_owned(),
                message: "prompt reference `name`/`key` must be a non-empty string".to_owned(),
            });
        }
        None => map_key.unwrap_or(default_name),
    };
    let media_val = r_obj
        .remove("media")
        .or_else(|| r_obj.remove("file"))
        .or_else(|| r_obj.remove("asset"))
        .or_else(|| r_obj.remove("ref"))
        .or_else(|| r_obj.remove("image"));
    let mut media = match media_val {
        Some(serde_json::Value::Null) | None => StagedMedia::new(placeholder_key)?,
        Some(val) => StagedMedia::from_wire_value(ref_field, val)?,
    };
    if let Some(kind) = explicit_kind {
        if let Some(existing) = media.kind
            && existing != kind
        {
            return Err(SchemaError::StagedMediaKindMismatch {
                field: ref_field.to_owned(),
                id: media.id.clone(),
                expected: kind,
                actual: existing,
            });
        }
        media.kind = Some(kind);
    }
    let role = match r_obj.remove("role") {
        None | Some(serde_json::Value::Null) => None,
        Some(serde_json::Value::String(s)) => Some(s),
        Some(other) => {
            return Err(SchemaError::InvalidType {
                field: ref_field.to_owned(),
                message: format!(
                    "prompt reference `role` must be a string, got {}",
                    json_type_name(&other)
                ),
            });
        }
    };
    let description = match r_obj.remove("description") {
        None | Some(serde_json::Value::Null) => None,
        Some(serde_json::Value::String(s)) => Some(s),
        Some(other) => {
            return Err(SchemaError::InvalidType {
                field: ref_field.to_owned(),
                message: format!(
                    "prompt reference `description` must be a string, got {}",
                    json_type_name(&other)
                ),
            });
        }
    };
    let placement_box = match r_obj.remove("box") {
        None | Some(serde_json::Value::Null) => None,
        Some(serde_json::Value::Array(vals)) => {
            let mut coords = Vec::with_capacity(vals.len());
            for (i, item) in vals.into_iter().enumerate() {
                let f = item.as_f64().ok_or_else(|| SchemaError::InvalidType {
                    field: format!("{ref_field}.box[{i}]"),
                    message: "box coordinate must be a finite number".to_owned(),
                })?;
                if !f.is_finite() {
                    return Err(SchemaError::NonFiniteNumber {
                        field: format!("{ref_field}.box[{i}]"),
                        value: f,
                    });
                }
                coords.push(f);
            }
            Some(coords)
        }
        Some(other) => {
            return Err(SchemaError::InvalidType {
                field: format!("{ref_field}.box"),
                message: format!("expected box coordinate array, got {}", json_type_name(&other)),
            });
        }
    };
    let mut asset_type = match r_obj.remove("asset_type") {
        None | Some(serde_json::Value::Null) => None,
        Some(serde_json::Value::String(s)) => Some(s),
        Some(other) => {
            return Err(SchemaError::InvalidType {
                field: ref_field.to_owned(),
                message: format!(
                    "prompt reference `asset_type` must be a string, got {}",
                    json_type_name(&other)
                ),
            });
        }
    };
    let use_audio = match r_obj.remove("use_audio") {
        None | Some(serde_json::Value::Null) => false,
        Some(serde_json::Value::Bool(b)) => b,
        Some(other) => {
            return Err(SchemaError::InvalidType {
                field: ref_field.to_owned(),
                message: format!(
                    "prompt reference `use_audio` must be a boolean, got {}",
                    json_type_name(&other)
                ),
            });
        }
    };
    let voice_owner = match r_obj.remove("voice_owner") {
        None | Some(serde_json::Value::Null) => None,
        Some(serde_json::Value::String(s)) => {
            let trimmed = s.trim();
            (!trimmed.is_empty()).then(|| trimmed.to_owned())
        }
        Some(other) => {
            return Err(SchemaError::InvalidType {
                field: ref_field.to_owned(),
                message: format!(
                    "prompt reference `voice_owner` must be a string, got {}",
                    json_type_name(&other)
                ),
            });
        }
    };
    let mut character_sheet = None;
    let began_s = match r_obj.remove("began_s") {
        None | Some(serde_json::Value::Null) => None,
        Some(value) => Some(value.as_f64().filter(|second| second.is_finite()).ok_or_else(|| SchemaError::InvalidType {
            field: ref_field.to_owned(),
            message: "prompt reference `began_s` must be a number of seconds".to_owned(),
        })?),
    };
    match r_obj.remove("metadata") {
        None | Some(serde_json::Value::Null) => {}
        Some(serde_json::Value::Object(meta)) => {
            if let (Some(serde_json::Value::String(character_id)), Some(serde_json::Value::String(sheet))) = (meta.get("character_id"), meta.get("sheet")) {
                let joined = meta.get("joined") == Some(&serde_json::Value::Bool(true));
                character_sheet = Some(CharacterSheet { character_id: character_id.clone(), sheet: sheet.clone(), joined });
            }
            if asset_type.is_none()
                && let Some(serde_json::Value::String(s)) = meta.get("asset_type")
            {
                asset_type = Some(s.clone());
            }
        }
        Some(other) => {
            return Err(SchemaError::InvalidType {
                field: ref_field.to_owned(),
                message: format!(
                    "prompt reference `metadata` must be an object, got {}",
                    json_type_name(&other)
                ),
            });
        }
    }
    if let Some((unknown, _)) = r_obj.into_iter().next() {
        return Err(SchemaError::InvalidType {
            field: ref_field.to_owned(),
            message: format!("unexpected key `{unknown}` in prompt reference"),
        });
    }
    Ok(Some(PromptReference {
        name,
        media,
        role,
        description,
        placement_box,
        asset_type,
        use_audio,
        voice_owner,
        character_sheet,
        began_s,
    }))
}
