//! Shared pure-Rust media encoding/decoding & IPC progress callback helpers across
//! `cozy-runtime` Tier-1 model handlers (`qwen-image-2`, `ltx-2-5`, `minimax-h3-image`,
//! `orbit`, `upscale-dat2`, `birefnet`).

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use serde_json::Value;
use strassen::engine::Engine;
use strassen::model::RunCallbacks;
use strassen::{Error, Result};

use crate::llm_client::{SharedLlmClientCache, decode_base64};
use crate::server::send_progress_frame;

/// Strictly parse a `"sha256:<64-lowercase-hex>"` TensorFS digest reference.
///
/// Returns the bare 64-character lowercase hex digest on success, or `None` for any malformed
/// input (wrong prefix, wrong length, uppercase, non-hex, or path traversal characters).
pub fn parse_sha256_digest(raw: &str) -> Option<&str> {
    let hex = raw.trim().strip_prefix("sha256:")?;
    if hex.len() == 64 && hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        Some(hex)
    } else {
        None
    }
}

/// Compute `<store_root>/blobs/<d[0..2]>/<d[2..4]>/<d>` for a validated 64-char lowercase hex digest.
pub fn tensorfs_blob_path(store_root: &Path, hex_digest: &str) -> PathBuf {
    store_root
        .join("blobs")
        .join(&hex_digest[0..2])
        .join(&hex_digest[2..4])
        .join(hex_digest)
}

/// Internal key carrying the active TensorFS store root inside an `inputs_map` so
/// `resolve_inputs(&input_paths)` can resolve `"sha256:<64-hex>"` blob refs without needing
/// global state or changing every app's `resolve_inputs` signature. Contains NUL so it can never
/// collide with any JSON field path or OS path key.
pub const TENSORFS_ROOT_INPUT_KEY: &str = "\0cozy_tensorfs_root";

/// Build the `inputs_map` passed to `resolve_inputs` from Engine's `Invoke.inputs` plus an
/// optional active TensorFS store root (`Invoke.store` or `Start.root`).
///
/// Indexes every staged [`executor_api::InputFile`] by:
/// - its field key (e.g. `"image"`, `"video.file"`, `"prompt.references.0.file"`),
/// - its full digest (e.g. `"sha256:<64-hex>"`), and
/// - its bare 64-char hex digest when valid.
///
/// Never allows caller-controlled keys to overwrite [`TENSORFS_ROOT_INPUT_KEY`].
pub fn build_invoke_input_paths(
    inputs: &BTreeMap<String, executor_api::InputFile>,
    tensorfs_root: Option<&Path>,
) -> BTreeMap<String, PathBuf> {
    let mut map = BTreeMap::new();
    for (field, file) in inputs {
        if field != TENSORFS_ROOT_INPUT_KEY {
            map.insert(field.clone(), file.local.clone());
        }
        let digest = file.digest.trim();
        if !digest.is_empty() && digest != TENSORFS_ROOT_INPUT_KEY {
            map.insert(digest.to_owned(), file.local.clone());
            if let Some(hex) = parse_sha256_digest(digest) {
                map.insert(hex.to_owned(), file.local.clone());
            }
        }
    }
    if let Some(root) = tensorfs_root {
        map.insert(TENSORFS_ROOT_INPUT_KEY.to_owned(), root.to_path_buf());
    }
    map
}

/// Resolve a media input path (uploaded file field key, `"sha256:<64-hex>"` TensorFS blob ref,
/// or filesystem path) against Engine's `Invoke.inputs` map and the active TensorFS store root.
///
/// Lookup order:
/// 1. Exact key match in `inputs_map` (field path like `"image"` or `"video.file"`, or digest key
///    `"sha256:<64-hex>"`), strictly rejecting [`TENSORFS_ROOT_INPUT_KEY`].
/// 2. Bare 64-hex digest match in `inputs_map` when `path` is `"sha256:<64-hex>"`.
/// 3. TensorFS blob path `<root>/blobs/<d[0..2]>/<d[2..4]>/<d>` using `tensorfs_root`, or
///    `TENSORFS_ROOT_INPUT_KEY` in `inputs_map`, or (when NOT in `PrepareRequest` where
///    `inputs_map` is `Some(empty)`) `TENSORFS_HOME` / `COZY_TENSORFS_ROOT`.
/// 4. Original `path` unchanged.
pub fn resolve_media_input_path(
    path: &Path,
    inputs_map: Option<&BTreeMap<String, PathBuf>>,
    tensorfs_root: Option<&Path>,
) -> PathBuf {
    resolve_media_input_path_with_env(path, inputs_map, tensorfs_root, || {
        for env_key in ["TENSORFS_HOME", "COZY_TENSORFS_ROOT"] {
            if let Some(root) = std::env::var_os(env_key).filter(|v| !v.is_empty()) {
                return Some(PathBuf::from(root));
            }
        }
        None
    })
}

fn resolve_media_input_path_with_env(
    path: &Path,
    inputs_map: Option<&BTreeMap<String, PathBuf>>,
    tensorfs_root: Option<&Path>,
    env_root: impl FnOnce() -> Option<PathBuf>,
) -> PathBuf {
    let Some(raw) = path.to_str() else {
        return path.to_path_buf();
    };
    let trimmed = raw.trim();
    if let Some(map) = inputs_map {
        if trimmed != TENSORFS_ROOT_INPUT_KEY {
            if let Some(mapped) = map.get(trimmed) {
                return mapped.clone();
            }
        }
        if let Some(hex) = parse_sha256_digest(trimmed) {
            if let Some(mapped) = map.get(hex) {
                return mapped.clone();
            }
        }
    }
    if let Some(hex) = parse_sha256_digest(trimmed) {
        if let Some(root) = tensorfs_root
            .or_else(|| inputs_map.and_then(|m| m.get(TENSORFS_ROOT_INPUT_KEY).map(PathBuf::as_path)))
        {
            return tensorfs_blob_path(root, hex);
        }
        // During `PrepareRequest`, callers pass `Some(&BTreeMap::new())` before `Invoke.inputs`
        // arrives. Preserve `"sha256:<64-hex>"` rather than prematurely rewriting via host env
        // vars so `Invoke`'s verified staged spool path in `Invoke.inputs` takes precedence.
        let is_prepare_phase = inputs_map.is_some_and(BTreeMap::is_empty);
        if !is_prepare_phase {
            if let Some(root) = env_root() {
                return tensorfs_blob_path(&root, hex);
            }
        }
    }
    path.to_path_buf()
}

/// Semantic role of a prompt-referenced image (`<name>` = `Reference`, `<edit:name>` = `Edit`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ReferenceRole {
    #[default]
    Reference,
    Edit,
}

/// Parse an optional `"role"` field (`"reference"` | `"ref"` | `"edit"`) on a JSON reference entry.
/// Bare strings and objects without `"role"` default to [`ReferenceRole::Reference`].
pub fn parse_reference_role_field(item: &Value) -> std::result::Result<ReferenceRole, String> {
    let Some(obj) = item.as_object() else {
        return Ok(ReferenceRole::Reference);
    };
    parse_reference_role_map(obj)
}

fn parse_reference_role_map(
    obj: &serde_json::Map<String, Value>,
) -> std::result::Result<ReferenceRole, String> {
    match obj.get("role") {
        None | Some(Value::Null) => Ok(ReferenceRole::Reference),
        Some(Value::String(s)) => match s.trim().to_ascii_lowercase().as_str() {
            "" | "reference" | "ref" => Ok(ReferenceRole::Reference),
            "edit" => Ok(ReferenceRole::Edit),
            other => Err(format!(
                "unsupported reference `role` {other:?} (expected `reference` or `edit`)"
            )),
        },
        Some(_) => Err("reference `role` must be a string (`reference` or `edit`)".to_owned()),
    }
}

/// Record a single `"role": "edit"` index in a reference list, failing loudly if a second
/// reference also specifies `"role": "edit"`.
pub fn record_edit_reference_index(
    slot: &mut Option<usize>,
    idx: usize,
    role: ReferenceRole,
) -> std::result::Result<(), String> {
    if role == ReferenceRole::Edit {
        if slot.is_some() {
            return Err(
                "only one image reference may have `role: \"edit\"` per run; use plain `<name>` for additional references"
                    .to_owned(),
            );
        }
        *slot = Some(idx);
    }
    Ok(())
}

/// Extracted text and image references from a Calcifer `prompt` or `instructions` field.
#[derive(Debug, Clone, Default)]
pub struct ExtractedPrompt {
    pub text: String,
    pub field_prefix: String,
    pub image_references: Vec<(String, ImageInputSource)>,
    /// Semantic role of each entry in `image_references` (same length & order).
    pub reference_roles: Vec<ReferenceRole>,
    /// Index in `image_references` of the single `<edit:name>` target (`role == "edit"`), if any.
    pub edit_reference_index: Option<usize>,
    /// Optional per-reference text descriptions (`reference.description`), keyed by reference key.
    pub reference_descriptions: BTreeMap<String, String>,
}

impl ExtractedPrompt {
    /// When `edit_reference_index == Some(idx)` and `idx > 0`, move `image_references[idx]` and
    /// `reference_roles[idx]` to index `0` and set `edit_reference_index = Some(0)` BEFORE
    /// downstream mention rewriting (`reference_descriptions` is keyed by reference key, so keys
    /// stay synced automatically).
    ///
    /// Returns `true` when an edit target is present (at index `0` after promotion).
    pub fn promote_edit_to_front(&mut self) -> bool {
        let Some(idx) = self.edit_reference_index else {
            return false;
        };
        if idx > 0 && idx < self.image_references.len() {
            let entry = self.image_references.remove(idx);
            self.image_references.insert(0, entry);
            if idx < self.reference_roles.len() {
                let role = self.reference_roles.remove(idx);
                self.reference_roles.insert(0, role);
            }
            self.edit_reference_index = Some(0);
        }
        true
    }

    /// Returns `true` when an image reference has `role == ReferenceRole::Edit`.
    pub fn has_edit_target(&self) -> bool {
        self.edit_reference_index.is_some()
    }
}

/// Extract text from a single prompt-like JSON value: accepts `null` (empty), a plain string, or
/// Calcifer's structured `{"text": "...", "references": [...]}` object. Rejects other JSON types.
pub fn extract_prompt_value_text(
    val: &Value,
    field_name: &str,
) -> std::result::Result<String, String> {
    match val {
        Value::Null => Ok(String::new()),
        Value::String(s) => Ok(s.clone()),
        Value::Object(map) => match map.get("text") {
            None | Some(Value::Null) => Ok(String::new()),
            Some(Value::String(s)) => Ok(s.clone()),
            Some(_) => Err(format!("`{field_name}.text` must be a string")),
        },
        _ => Err(format!(
            "`{field_name}` must be a string or `{{\"text\": ...}}` object"
        )),
    }
}

/// Universally extract prompt text and structured image references from `obj["prompt"]` or
/// `obj["instructions"]`.
///
/// Accepts:
/// - Plain string: `"a cat"`
/// - Calcifer structured object: `{"text": "a cat", "references": [...]}` (array or object form)
/// - Absent / `null`: empty text, no references
///
/// Rejects invalid non-string / non-object values cleanly.
pub fn extract_prompt_and_references(
    obj: &serde_json::Map<String, Value>,
    inputs_map: &BTreeMap<String, PathBuf>,
) -> std::result::Result<ExtractedPrompt, String> {
    let (field_prefix, val) = if let Some(v) = obj.get("prompt").filter(|v| !v.is_null()) {
        ("prompt", v)
    } else if let Some(v) = obj.get("instructions").filter(|v| !v.is_null()) {
        ("instructions", v)
    } else {
        return Ok(ExtractedPrompt {
            text: String::new(),
            field_prefix: "prompt".to_owned(),
            image_references: Vec::new(),
            reference_roles: Vec::new(),
            edit_reference_index: None,
            reference_descriptions: BTreeMap::new(),
        });
    };

    let text = extract_prompt_value_text(val, field_prefix)?;
    let mut image_references = Vec::new();
    let mut reference_roles = Vec::new();
    let mut edit_reference_index = None;
    let mut reference_descriptions = BTreeMap::new();

    let has_image_locator = |m: &serde_json::Map<String, Value>| -> bool {
        [
            "path",
            "asset_ref",
            "sha256",
            "digest",
            "rgb_base64",
            "rgba_base64",
            "base64",
            "image_base64",
            "data_uri",
            "url",
        ]
        .iter()
        .any(|k| m.get(*k).is_some_and(|v| !v.is_null()))
    };

    if let Some(p_obj) = val.as_object()
        && let Some(refs_val) = p_obj.get("references").filter(|v| !v.is_null())
    {
        match refs_val {
            Value::Array(arr) => {
                for (i, item) in arr.iter().enumerate() {
                    let placeholder_key = format!("{field_prefix}.references.{i}.file");
                    if let Some(s) = item.as_str() {
                        if !s.trim().is_empty() {
                            let src = ImageInputSource::from_json(item, inputs_map, &placeholder_key)?;
                            image_references.push((format!("image_{}", i + 1), src));
                            reference_roles.push(ReferenceRole::Reference);
                        }
                        continue;
                    }
                    let Some(item_obj) = item.as_object() else {
                        continue;
                    };
                    if let Some(ty) = item_obj.get("type").and_then(Value::as_str)
                        && !ty.eq_ignore_ascii_case("image")
                    {
                        continue;
                    }
                    let role = parse_reference_role_map(item_obj)?;
                    let key = item_obj
                        .get("key")
                        .or_else(|| item_obj.get("name"))
                        .or_else(|| item_obj.get("id"))
                        .and_then(Value::as_str)
                        .map(str::to_owned)
                        .unwrap_or_else(|| format!("image_{}", i + 1));
                    if let Some(desc) = item_obj.get("description").and_then(Value::as_str) {
                        reference_descriptions.insert(key.clone(), desc.to_owned());
                    }
                    let source = if let Some(file_val) = item_obj
                        .get("file")
                        .or_else(|| item_obj.get("image"))
                        .filter(|v| !v.is_null())
                    {
                        ImageInputSource::from_json(file_val, inputs_map, &placeholder_key)?
                    } else if has_image_locator(item_obj) {
                        ImageInputSource::from_json(item, inputs_map, &placeholder_key)?
                    } else if let Some(mapped) = inputs_map.get(&placeholder_key) {
                        ImageInputSource::Path(mapped.clone())
                    } else {
                        ImageInputSource::Path(PathBuf::from(placeholder_key))
                    };
                    let idx = image_references.len();
                    record_edit_reference_index(&mut edit_reference_index, idx, role)?;
                    image_references.push((key, source));
                    reference_roles.push(role);
                }
            }
            Value::Object(refs_obj) => {
                for (key, item) in refs_obj {
                    if item.is_null() {
                        continue;
                    }
                    let placeholder_key = format!("{field_prefix}.references.{key}.file");
                    let (role, source) = if let Some(item_obj) = item.as_object() {
                        if let Some(ty) = item_obj.get("type").and_then(Value::as_str)
                            && !ty.eq_ignore_ascii_case("image")
                        {
                            continue;
                        }
                        let role = parse_reference_role_map(item_obj)?;
                        if let Some(desc) = item_obj.get("description").and_then(Value::as_str) {
                            reference_descriptions.insert(key.clone(), desc.to_owned());
                        }
                        let src = if let Some(file_val) = item_obj
                            .get("file")
                            .or_else(|| item_obj.get("image"))
                            .filter(|v| !v.is_null())
                        {
                            ImageInputSource::from_json(file_val, inputs_map, &placeholder_key)?
                        } else if has_image_locator(item_obj) {
                            ImageInputSource::from_json(item, inputs_map, &placeholder_key)?
                        } else if let Some(mapped) = inputs_map.get(&placeholder_key) {
                            ImageInputSource::Path(mapped.clone())
                        } else {
                            ImageInputSource::Path(PathBuf::from(placeholder_key))
                        };
                        (role, src)
                    } else {
                        (
                            ReferenceRole::Reference,
                            ImageInputSource::from_json(item, inputs_map, &placeholder_key)?,
                        )
                    };
                    let idx = image_references.len();
                    record_edit_reference_index(&mut edit_reference_index, idx, role)?;
                    image_references.push((key.clone(), source));
                    reference_roles.push(role);
                }
            }
            _ => {
                return Err(format!(
                    "`{field_prefix}.references` must be a JSON array or object"
                ));
            }
        }
    }

    Ok(ExtractedPrompt {
        text,
        field_prefix: field_prefix.to_owned(),
        image_references,
        reference_roles,
        edit_reference_index,
        reference_descriptions,
    })
}

/// Output image container format requested by a client payload (defaults to lossless WebP).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ImageFormat {
    Png,
    #[default]
    Webp,
}

impl ImageFormat {
    pub fn parse(raw: &str) -> std::result::Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "webp" | "image/webp" => Ok(Self::Webp),
            "png" | "image/png" => Ok(Self::Png),
            other => Err(format!(
                "unsupported `output_format` {other:?} (expected `webp` or `png`)"
            )),
        }
    }

    pub const fn media_type(self) -> &'static str {
        match self {
            Self::Png => "image/png",
            Self::Webp => "image/webp",
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Png => "png",
            Self::Webp => "webp",
        }
    }
}

/// Image input source supporting TensorD `Invoke.inputs` paths, inline RGB24, inline RGBA32,
/// and base64 / data-URI encoded image files (PNG/JPEG/WebP/PPM).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ImageInputSource {
    Path(PathBuf),
    InlineRgb {
        width: u32,
        height: u32,
        rgb: Vec<u8>,
    },
    InlineRgba {
        width: u32,
        height: u32,
        rgba: Vec<u8>,
    },
    InlineEncoded(Vec<u8>),
}

impl ImageInputSource {
    /// Parse an image input from a JSON string (file path, `Invoke.inputs` key, or
    /// `data:image/...;base64,...` data URI) or object (`path`, `asset_ref`, `rgb_base64`,
    /// `rgba_base64`, `base64`, `image_base64`, `data_uri`, or `url`).
    pub fn from_json(
        val: &Value,
        inputs_map: &BTreeMap<String, PathBuf>,
        field_name: &str,
    ) -> std::result::Result<Self, String> {
        if let Some(s) = val.as_str() {
            if s.trim().is_empty() {
                return Err(format!("`{field_name}` path must not be empty"));
            }
            if let Some(encoded) = try_decode_image_data_uri(s, field_name)? {
                return Ok(Self::InlineEncoded(encoded));
            }
            let resolved = resolve_media_input_path(Path::new(s), Some(inputs_map), None);
            return Ok(Self::Path(resolved));
        }
        let obj = val.as_object().ok_or_else(|| {
            format!("`{field_name}` must be a path string or JSON object")
        })?;
        if let Some(b64) = obj.get("rgba_base64").and_then(Value::as_str) {
            let width = parse_dim(obj, "width", field_name)?;
            let height = parse_dim(obj, "height", field_name)?;
            let rgba = decode_base64(b64)
                .map_err(|e| format!("invalid `{field_name}.rgba_base64`: {e}"))?;
            let expected = (width as usize) * (height as usize) * 4;
            if rgba.len() != expected {
                return Err(format!(
                    "`{field_name}` rgba_base64 bytes ({}) != {width}x{height}x4 ({expected})",
                    rgba.len()
                ));
            }
            return Ok(Self::InlineRgba {
                width,
                height,
                rgba,
            });
        }
        if let Some(b64) = obj.get("rgb_base64").and_then(Value::as_str) {
            let width = parse_dim(obj, "width", field_name)?;
            let height = parse_dim(obj, "height", field_name)?;
            let rgb = decode_base64(b64)
                .map_err(|e| format!("invalid `{field_name}.rgb_base64`: {e}"))?;
            let expected = (width as usize) * (height as usize) * 3;
            if rgb.len() != expected {
                return Err(format!(
                    "`{field_name}` rgb_base64 bytes ({}) != {width}x{height}x3 ({expected})",
                    rgb.len()
                ));
            }
            return Ok(Self::InlineRgb { width, height, rgb });
        }
        if let Some(raw_b64) = obj
            .get("base64")
            .or_else(|| obj.get("image_base64"))
            .or_else(|| obj.get("data_uri"))
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
        {
            let bytes = if let Some(decoded) = try_decode_image_data_uri(raw_b64, field_name)? {
                decoded
            } else {
                decode_base64(raw_b64)
                    .map_err(|e| format!("invalid `{field_name}` base64 payload: {e}"))?
            };
            if bytes.is_empty() {
                return Err(format!("`{field_name}` base64 payload is empty"));
            }
            return Ok(Self::InlineEncoded(bytes));
        }
        if let Some(url) = obj.get("url").and_then(Value::as_str)
            && let Some(decoded) = try_decode_image_data_uri(url, field_name)?
        {
            return Ok(Self::InlineEncoded(decoded));
        }
        let path_str = obj
            .get("path")
            .or_else(|| obj.get("asset_ref"))
            .or_else(|| obj.get("sha256"))
            .or_else(|| obj.get("digest"))
            .or_else(|| obj.get("file"))
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| {
                format!(
                    "`{field_name}` object requires `path`, `asset_ref`, `sha256`, `digest`, `file`, `rgb_base64`, `rgba_base64`, `base64`, or `data_uri`"
                )
            })?;
        if let Some(decoded) = try_decode_image_data_uri(path_str, field_name)? {
            return Ok(Self::InlineEncoded(decoded));
        }
        let resolved = resolve_media_input_path(Path::new(path_str), Some(inputs_map), None);
        Ok(Self::Path(resolved))
    }

    /// Resolve an asset reference or `sha256:<64-hex>` path against Engine's `Invoke.inputs`
    /// map and TensorFS store root.
    pub fn resolve_inputs(&mut self, inputs_map: &BTreeMap<String, PathBuf>) {
        if let Self::Path(p) = self {
            *p = resolve_media_input_path(p, Some(inputs_map), None);
        }
    }

    /// Decode to `(width, height, rgba8)` bytes.
    pub fn decode_rgba(&self) -> Result<(u32, u32, Vec<u8>)> {
        match self {
            Self::InlineRgba {
                width,
                height,
                rgba,
            } => Ok((*width, *height, rgba.clone())),
            Self::InlineRgb { width, height, rgb } => {
                let mut rgba = Vec::with_capacity((rgb.len() / 3) * 4);
                for px in rgb.as_chunks::<3>().0 {
                    rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
                }
                Ok((*width, *height, rgba))
            }
            Self::InlineEncoded(bytes) => decode_encoded_bytes_rgba(bytes),
            Self::Path(path) => decode_file_rgba(path),
        }
    }

    /// Decode to `(width, height, rgb8)` bytes (dropping alpha if present).
    pub fn decode_rgb(&self) -> Result<(u32, u32, Vec<u8>)> {
        match self {
            Self::InlineRgb { width, height, rgb } => Ok((*width, *height, rgb.clone())),
            Self::InlineRgba {
                width,
                height,
                rgba,
            } => {
                let mut rgb = Vec::with_capacity((rgba.len() / 4) * 3);
                for px in rgba.as_chunks::<4>().0 {
                    rgb.extend_from_slice(&px[..3]);
                }
                Ok((*width, *height, rgb))
            }
            Self::InlineEncoded(bytes) => decode_encoded_bytes_rgb(bytes),
            Self::Path(path) => decode_file_rgb(path),
        }
    }
}

fn try_decode_image_data_uri(
    raw: &str,
    field_name: &str,
) -> std::result::Result<Option<Vec<u8>>, String> {
    let trimmed = raw.trim();
    if !trimmed.starts_with("data:image/") {
        return Ok(None);
    }
    let Some((header, body)) = trimmed.split_once(',') else {
        return Err(format!("`{field_name}` data URI missing ',' delimiter"));
    };
    if !header.to_ascii_lowercase().ends_with(";base64") {
        return Err(format!(
            "`{field_name}` data URI must use `;base64` encoding"
        ));
    }
    let bytes = decode_base64(body)
        .map_err(|e| format!("invalid `{field_name}` data URI base64 payload: {e}"))?;
    if bytes.is_empty() {
        return Err(format!("`{field_name}` data URI payload is empty"));
    }
    Ok(Some(bytes))
}

fn decode_encoded_bytes_with_temp<F>(bytes: &[u8], decode_fn: F) -> Result<(u32, u32, Vec<u8>)>
where
    F: FnOnce(&Path) -> Result<(u32, u32, Vec<u8>)>,
{
    use std::io::Write as _;
    use std::sync::atomic::AtomicU64;
    use std::time::{SystemTime, UNIX_EPOCH};

    struct TempFileGuard(PathBuf);
    impl Drop for TempFileGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    let ext = if bytes.starts_with(&[137, 80, 78, 71, 13, 10, 26, 10]) {
        "png"
    } else if bytes.starts_with(&[0xff, 0xd8, 0xff]) {
        "jpg"
    } else if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        "webp"
    } else {
        "img"
    };

    let pid = std::process::id();
    let dir = std::env::temp_dir();
    let mut created: Option<(TempFileGuard, std::fs::File)> = None;
    for _ in 0..64 {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0u128, |d| d.as_nanos());
        let candidate = dir.join(format!("cozy_runtime_inline_img_{pid}_{nanos:x}_{seq}.{ext}"));
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            opts.mode(0o600);
        }
        match opts.open(&candidate) {
            Ok(file) => {
                created = Some((TempFileGuard(candidate), file));
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(Error::Media(format!(
                    "failed to stage inline image buffer for decoding: {e}"
                )));
            }
        }
    }
    let (guard, mut file) = created.ok_or_else(|| {
        Error::Media("failed to allocate unique temp file for inline image decoding".into())
    })?;
    file.write_all(bytes).map_err(|e| {
        Error::Media(format!(
            "failed to write inline image buffer for decoding: {e}"
        ))
    })?;
    file.flush().map_err(|e| {
        Error::Media(format!(
            "failed to flush inline image buffer for decoding: {e}"
        ))
    })?;
    drop(file);
    decode_fn(&guard.0)
}

fn decode_encoded_bytes_rgb(bytes: &[u8]) -> Result<(u32, u32, Vec<u8>)> {
    if let Some(ppm) = strassen_media::image::try_decode_ppm_p6(bytes) {
        return Ok(ppm);
    }
    if bytes.len() >= 12
        && &bytes[0..4] == b"RIFF"
        && &bytes[8..12] == b"WEBP"
        && let Ok((rgba, w, h)) = strassen_media::image::decode_webp_lossless_rgba(bytes)
    {
        let mut rgb = Vec::with_capacity((rgba.len() / 4) * 3);
        for px in rgba.as_chunks::<4>().0 {
            rgb.extend_from_slice(&px[..3]);
        }
        return Ok((w, h, rgb));
    }
    decode_encoded_bytes_with_temp(bytes, decode_file_rgb)
}

fn decode_encoded_bytes_rgba(bytes: &[u8]) -> Result<(u32, u32, Vec<u8>)> {
    if bytes.len() >= 12
        && &bytes[0..4] == b"RIFF"
        && &bytes[8..12] == b"WEBP"
        && let Ok((rgba, w, h)) = strassen_media::image::decode_webp_lossless_rgba(bytes)
    {
        return Ok((w, h, rgba));
    }
    if let Some((w, h, rgb)) = strassen_media::image::try_decode_ppm_p6(bytes) {
        let mut rgba = Vec::with_capacity((rgb.len() / 3) * 4);
        for px in rgb.as_chunks::<3>().0 {
            rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
        }
        return Ok((w, h, rgba));
    }
    decode_encoded_bytes_with_temp(bytes, decode_file_rgba)
}

fn parse_dim(
    obj: &serde_json::Map<String, Value>,
    key: &str,
    field_name: &str,
) -> std::result::Result<u32, String> {
    let v = obj
        .get(key)
        .and_then(Value::as_u64)
        .and_then(|n| u32::try_from(n).ok())
        .filter(|&n| n > 0)
        .ok_or_else(|| format!("inline `{field_name}` requires positive integer `{key}`"))?;
    Ok(v)
}

fn precheck_image_input_file(original: &Path, resolved: &Path, kind: &str) -> Result<()> {
    match std::fs::symlink_metadata(resolved) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(Error::Media(format!(
                    "refusing to read symlinked {kind} image input: {}",
                    resolved.display()
                )));
            }
            if meta.is_dir() {
                return Err(Error::Media(format!(
                    "input {kind} image path is a directory, not a file: {}",
                    resolved.display()
                )));
            }
            if meta.len() == 0 {
                return Err(Error::Media(format!(
                    "input {kind} image file is empty (0 bytes): {}",
                    resolved.display()
                )));
            }
            // Verify the file can actually be opened for reading before invoking ffmpeg so
            // permission errors are never masked as format/ffmpeg failures.
            if let Err(err) = std::fs::File::open(resolved) {
                return Err(match err.kind() {
                    std::io::ErrorKind::NotFound => Error::Media(format!(
                        "input {kind} image file not found: {}",
                        resolved.display()
                    )),
                    std::io::ErrorKind::PermissionDenied => Error::Media(format!(
                        "input {kind} image file is not readable (permission denied): {}",
                        resolved.display()
                    )),
                    _ => Error::Media(format!(
                        "input {kind} image file {} is unreadable: {err}",
                        resolved.display()
                    )),
                });
            }
            Ok(())
        }
        Err(err) => match err.kind() {
            std::io::ErrorKind::NotFound => {
                let sha_hint = original
                    .to_str()
                    .and_then(parse_sha256_digest)
                    .map(|hex| {
                        format!(
                            " (TensorFS input blob {hex} was not staged or downloaded locally)"
                        )
                    })
                    .unwrap_or_default();
                Err(Error::Media(format!(
                    "input {kind} image file not found: {}{sha_hint}",
                    resolved.display()
                )))
            }
            std::io::ErrorKind::PermissionDenied => Err(Error::Media(format!(
                "input {kind} image file is not readable (permission denied): {}",
                resolved.display()
            ))),
            _ => Err(Error::Media(format!(
                "cannot access input {kind} image file {}: {err}",
                resolved.display()
            ))),
        },
    }
}

fn classify_media_decode_error(resolved: &Path, kind: &str, err_text: &str) -> Error {
    let lower = err_text.to_ascii_lowercase();
    if lower.contains("failed to invoke ffmpeg")
        && (lower.contains("no such file or directory")
            || lower.contains("not found")
            || lower.contains("cannot find the file"))
    {
        return Error::Media(format!(
            "cannot decode {kind} image {}: `ffmpeg` executable was not found in PATH \
             (install ffmpeg to decode PNG/JPEG/WebP inputs)",
            resolved.display()
        ));
    }
    if lower.contains("invalid data found")
        || lower.contains("could not find codec")
        || lower.contains("unknown format")
        || lower.contains("invalid pam")
        || lower.contains("decode failed")
    {
        return Error::Media(format!(
            "unsupported or corrupted {kind} image format in {}: {err_text}",
            resolved.display()
        ));
    }
    Error::Media(format!(
        "failed to decode {kind} image {}: {err_text}",
        resolved.display()
    ))
}

fn decode_file_rgba(path: &Path) -> Result<(u32, u32, Vec<u8>)> {
    let resolved = resolve_media_input_path(path, None, None);
    precheck_image_input_file(path, &resolved, "RGBA")?;
    strassen_media::image::decode_image_file_rgba(&resolved)
        .map_err(|e| classify_media_decode_error(&resolved, "RGBA", &e.to_string()))
}

fn decode_file_rgb(path: &Path) -> Result<(u32, u32, Vec<u8>)> {
    let resolved = resolve_media_input_path(path, None, None);
    precheck_image_input_file(path, &resolved, "RGB")?;
    strassen_media::image::decode_image_file_rgb(&resolved)
        .map_err(|e| classify_media_decode_error(&resolved, "RGB", &e.to_string()))
}

/// Pure-Rust 8-bit RGBA PNG encoder (`color_type = 6`, zlib IDAT, IEEE-802.3 CRC32).
pub fn encode_png_rgba(rgba: &[u8], width: u32, height: u32) -> Result<Vec<u8>> {
    strassen_media::image::encode_png_rgba(rgba, width, height)
        .map_err(|e| Error::Media(format!("PNG RGBA encode failed: {e}")))
}

/// Encode RGB8 pixels in the requested [`ImageFormat`] (`png` or lossless `webp`).
pub fn encode_rgb_with_format(
    rgb: &[u8],
    width: u32,
    height: u32,
    format: ImageFormat,
) -> Result<Vec<u8>> {
    match format {
        ImageFormat::Png => strassen_media::image::encode_png_rgb(rgb, width, height)
            .map_err(|e| Error::Media(format!("PNG RGB encode failed: {e}"))),
        ImageFormat::Webp => strassen_media::image::encode_webp_rgb(rgb, width, height)
            .map_err(|e| Error::Media(format!("WebP RGB encode failed: {e}"))),
    }
}

/// Encode uniform RGBA8 pixels (`width * height * 4` bytes) in the requested [`ImageFormat`]
/// (`png` or lossless `webp`):
/// - Keeps opaque encoding compact (`color_type = 2` RGB PNG / `alpha_is_used = false` WebP) when
///   every pixel has `alpha == 255`.
/// - Preserves full 8-bit alpha (`color_type = 6` RGBA PNG / `alpha_is_used = true` WebP) whenever
///   any pixel has `alpha < 255`.
pub fn encode_rgba_with_format(
    rgba: &[u8],
    width: u32,
    height: u32,
    format: ImageFormat,
) -> Result<Vec<u8>> {
    match format {
        ImageFormat::Png => strassen_media::image::encode_png_rgba_auto(rgba, width, height)
            .map_err(|e| Error::Media(format!("PNG RGBA encode failed: {e}"))),
        ImageFormat::Webp => strassen_media::image::encode_webp_rgba(rgba, width, height)
            .map_err(|e| Error::Media(format!("WebP RGBA encode failed: {e}"))),
    }
}

/// Encode a uniform [`strassen_media::image::RgbaImage`] in the requested [`ImageFormat`].
pub fn encode_uniform_rgba(
    image: &strassen_media::image::RgbaImage,
    format: ImageFormat,
) -> Result<Vec<u8>> {
    encode_rgba_with_format(&image.data, image.width as u32, image.height as u32, format)
}

/// Run an RGB8 pixel post-processor (`f`) over a uniform RGBA8 buffer while preserving every
/// pixel's exact 8-bit alpha value (`0..=255`).
pub fn apply_rgb_postprocess_to_rgba8<F>(mut rgba: Vec<u8>, f: F) -> Result<Vec<u8>>
where
    F: FnOnce(Vec<u8>) -> Result<Vec<u8>>,
{
    if !rgba.len().is_multiple_of(4) {
        return Err(Error::Media(format!(
            "RGBA8 buffer length {} is not a multiple of 4",
            rgba.len()
        )));
    }
    let pixels = rgba.len() / 4;
    let rgb = strassen_media::image::rgba8_to_rgb8(&rgba);
    let processed = f(rgb)?;
    let expected_rgb = pixels
        .checked_mul(3)
        .ok_or_else(|| Error::Media("RGBA8 post-process byte count overflow".into()))?;
    if processed.len() != expected_rgb {
        return Err(Error::Media(format!(
            "RGB post-processor returned {} bytes, expected {expected_rgb}",
            processed.len()
        )));
    }
    for (dst, src) in rgba
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(processed.as_chunks::<3>().0)
    {
        dst[0] = src[0];
        dst[1] = src[1];
        dst[2] = src[2];
    }
    Ok(rgba)
}

/// Apply shared smart non-fighting RGB8 pixel preservation (`qwen_image_2::preserve_unchanged_rgb8`)
/// strictly when an `<edit:name>` target image (`edit_source.is_some()`) is present.
///
/// When `edit_source` is `None` (pure T2I, plain `<name>` references, or `upscale`), returns
/// `output_rgb` untouched with zero overhead.
pub fn maybe_preserve_edit_rgb8(
    edit_source: Option<&qwen_image_2::SourceImage>,
    output_rgb: Vec<u8>,
    width: u32,
    height: u32,
    model_label: &str,
) -> Result<Vec<u8>> {
    let Some(source) = edit_source else {
        return Ok(output_rgb);
    };
    let cfg = qwen_image_2::KeepUnchangedConfig::default();
    let (preserved, kept) = qwen_image_2::preserve_unchanged_rgb8(
        source,
        &output_rgb,
        width as usize,
        height as usize,
        &cfg,
    )
    .map_err(|e| Error::Media(format!("{model_label} edit pixel preservation failed: {e}")))?;
    tracing::info!(
        model = model_label,
        width,
        height,
        kept_fraction = kept.fraction,
        scale = kept.scale,
        shift_x = kept.shift.0,
        shift_y = kept.shift.1,
        skipped = kept.skipped.as_deref(),
        "edit_preserve post-processing complete"
    );
    Ok(preserved)
}

/// Blend `preserved_rgb` (inside original overlap, `mask == 0`) with freshly generated
/// `generated_rgb` (in outpaint margins, `mask == 255`) so pixel preservation never overwrites
/// newly outpainted margins with synthetic edge fill.
pub fn blend_outpaint_mask_rgb8(
    preserved_rgb: &[u8],
    generated_rgb: &[u8],
    outpaint_mask: &[u8],
) -> Result<Vec<u8>> {
    let expected = outpaint_mask
        .len()
        .checked_mul(3)
        .ok_or_else(|| Error::Media("outpaint mask RGB byte length overflow".into()))?;
    if preserved_rgb.len() != expected || generated_rgb.len() != expected {
        return Err(Error::Media(format!(
            "outpaint mask length ({} pixels -> {expected} RGB bytes) does not match buffers ({} / {})",
            outpaint_mask.len(),
            preserved_rgb.len(),
            generated_rgb.len()
        )));
    }
    let mut out = Vec::with_capacity(expected);
    for (idx, &m) in outpaint_mask.iter().enumerate() {
        let base = idx * 3;
        if m == 0 {
            out.extend_from_slice(&preserved_rgb[base..base + 3]);
        } else if m == 255 {
            out.extend_from_slice(&generated_rgb[base..base + 3]);
        } else {
            let keep = u16::from(255 - m);
            let gen_w = u16::from(m);
            for c in 0..3 {
                let blended = (keep * u16::from(preserved_rgb[base + c])
                    + gen_w * u16::from(generated_rgb[base + c])
                    + 127)
                    / 255;
                out.push(blended as u8);
            }
        }
    }
    Ok(out)
}

/// Apply shared smart non-fighting RGB8 pixel preservation scoped strictly to the original overlap
/// when `outpaint_mask` (`0` = keep original overlap, `255` = outpaint margin) is present.
pub fn maybe_preserve_edit_rgb8_masked(
    edit_source: Option<&qwen_image_2::SourceImage>,
    outpaint_mask: Option<&[u8]>,
    output_rgb: Vec<u8>,
    width: u32,
    height: u32,
    model_label: &str,
) -> Result<Vec<u8>> {
    let Some(mask) = outpaint_mask else {
        return maybe_preserve_edit_rgb8(edit_source, output_rgb, width, height, model_label);
    };
    if edit_source.is_none() {
        return Ok(output_rgb);
    }
    let generated_rgb = output_rgb.clone();
    let preserved = maybe_preserve_edit_rgb8(edit_source, output_rgb, width, height, model_label)?;
    blend_outpaint_mask_rgb8(&preserved, &generated_rgb, mask)
}

/// Uniform RGBA8 wrapper around [`maybe_preserve_edit_rgb8_masked`]: returns `output_rgba`
/// untouched with zero overhead when `edit_source` is `None`, and preserves exact 8-bit alpha
/// when edit preservation runs.
pub fn maybe_preserve_edit_rgba8_masked(
    edit_source: Option<&qwen_image_2::SourceImage>,
    outpaint_mask: Option<&[u8]>,
    output_rgba: Vec<u8>,
    width: u32,
    height: u32,
    model_label: &str,
) -> Result<Vec<u8>> {
    if edit_source.is_none() {
        return Ok(output_rgba);
    }
    apply_rgb_postprocess_to_rgba8(output_rgba, |rgb| {
        maybe_preserve_edit_rgb8_masked(edit_source, outpaint_mask, rgb, width, height, model_label)
    })
}

/// Uniform RGBA8 wrapper around [`maybe_preserve_edit_rgb8`].
pub fn maybe_preserve_edit_rgba8(
    edit_source: Option<&qwen_image_2::SourceImage>,
    output_rgba: Vec<u8>,
    width: u32,
    height: u32,
    model_label: &str,
) -> Result<Vec<u8>> {
    maybe_preserve_edit_rgba8_masked(edit_source, None, output_rgba, width, height, model_label)
}

/// Returns `true` when `err` represents GPU VRAM exhaustion (`Error::OutOfMemory` or a CUDA
/// OOM string wrapped in a driver/kernel error).
pub(crate) fn is_vram_oom_error(err: &Error) -> bool {
    if matches!(err, Error::OutOfMemory(_)) {
        return true;
    }
    let msg = err.to_string().to_ascii_lowercase();
    msg.contains("cuda_error_out_of_memory") || msg.contains("out of memory")
}

/// Query live free VRAM bytes `(total - used)` on `engine` when available (`Some`), or `None`.
#[inline]
pub(crate) fn query_engine_free_vram(engine: &Engine) -> Option<u64> {
    engine
        .mem_info()
        .map(|(used, total)| total.saturating_sub(used))
}

/// Stage 1 non-evicting GPU ephemera trim prior to VAE decode: releases scratch slabs,
/// CUDA Graph mempool, and completed/idle `varena` working slabs while preserving ALL resident
/// DiT VMM weight pages, captured `StepGraph`s (`graph_scratch_generation`), and warm
/// `cozy-llama` text encoders.
pub(crate) fn release_engine_ephemera_only(engine: &Engine) {
    engine.release_ephemeral_buffers();
    let _ = engine.trim_device_graph_mempool();
    #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
    {
        let dev = engine.device_ordinal();
        if dev >= 0 {
            let _ = strassen::internal::alloc::trim_working(dev);
        }
    }
    #[cfg(not(all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
    engine.reclaim_driver_room();
}

/// Staged pre-VAE-decode / OOM-retry VRAM reclaim that avoids evicting warm `cozy-llama` TEs
/// unless releasing DiT ephemera (Stage 1) and cuDNN scratch + DiT VMM weight pages (Stage 2)
/// still leaves free VRAM below `min_free_bytes` (or `force_llm == true`).
pub(crate) fn reclaim_vram_for_vae_decode(
    engine: &Engine,
    min_free_bytes: u64,
    llm_cache: Option<&SharedLlmClientCache>,
    force_llm: bool,
) {
    release_engine_ephemera_only(engine);
    if !force_llm
        && let Some(free) = query_engine_free_vram(engine)
        && free >= min_free_bytes
    {
        return;
    }

    let _ = engine.release_cudnn_scratch();
    let _ = engine.reclaim_own_vmm_weights();
    #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
    {
        let dev = engine.device_ordinal();
        if dev >= 0 {
            let _ = strassen::internal::alloc::reclaim_idle(dev, true);
            if !force_llm
                && let Some(free) = query_engine_free_vram(engine)
                && free >= min_free_bytes
            {
                return;
            }
            if let Some(cache) = llm_cache {
                let threshold = if force_llm {
                    0
                } else {
                    crate::llm_client::SOFT_UNLOAD_RESIDUAL_LIMIT_BYTES
                };
                let _ = cache.reclaim_idle_if_above(dev, threshold, force_llm);
            }
        }
    }
    #[cfg(not(all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
    {
        engine.reclaim_driver_room();
        let _ = (force_llm, llm_cache);
    }
}

/// Execute a VAE decode closure with a pre-decode free-VRAM guard (`< min_free_bytes` triggers soft
/// reclaim before allocating decode scratch) and a single aggressive-reclaim retry (`is_retry = true`)
/// on [`is_vram_oom_error`].
pub(crate) fn decode_with_vram_guard_and_retry<T>(
    model_label: &str,
    min_free_bytes: u64,
    query_free: impl Fn() -> Option<u64>,
    mut reclaim: impl FnMut(bool),
    mut decode: impl FnMut(bool) -> Result<T>,
) -> Result<T> {
    if let Some(free) = query_free()
        && free < min_free_bytes
    {
        tracing::info!(
            model = model_label,
            free_mib = free >> 20,
            min_free_mib = min_free_bytes >> 20,
            "pre-VAE-decode VRAM guard: free VRAM below threshold, reclaiming idle headroom"
        );
        reclaim(false);
    }
    match decode(false) {
        Ok(val) => Ok(val),
        Err(err) if is_vram_oom_error(&err) => {
            tracing::warn!(
                model = model_label,
                error = %err,
                "VAE decode hit OOM; aggressively reclaiming idle VRAM + cozy-llama and retrying once"
            );
            reclaim(true);
            decode(true)
        }
        Err(err) => Err(err),
    }
}

/// Bridge `strassen::model::RunCallbacks` to TensorD `Event::Progress` IPC frames + cooperative
/// cancellation.
pub(crate) struct IpcStepCallbacks<'a, W: Write + Send> {
    request_id: String,
    stage: &'static str,
    step_offset: u64,
    total_override: Option<u64>,
    cancel: Arc<AtomicBool>,
    writer: &'a mut W,
    last_step_at: Instant,
    io_error: Option<std::io::Error>,
}

impl<'a, W: Write + Send> IpcStepCallbacks<'a, W> {
    pub(crate) fn new(
        request_id: impl Into<String>,
        stage: &'static str,
        step_offset: u64,
        total_override: Option<u64>,
        cancel: Arc<AtomicBool>,
        writer: &'a mut W,
    ) -> Self {
        Self {
            request_id: request_id.into(),
            stage,
            step_offset,
            total_override,
            cancel,
            writer,
            last_step_at: Instant::now(),
            io_error: None,
        }
    }

    pub(crate) fn take_io_error(&mut self) -> Option<std::io::Error> {
        self.io_error.take()
    }
}

impl<W: Write + Send> RunCallbacks for IpcStepCallbacks<'_, W> {
    fn on_progress(&mut self, step: usize, total_steps: usize, _sigma: f64) {
        if self.io_error.is_some() || self.cancel.load(Ordering::Acquire) {
            return;
        }
        let step_ms = self.last_step_at.elapsed().as_secs_f64() * 1000.0;
        self.last_step_at = Instant::now();
        let pos = self.step_offset + (step as u64);
        let total = self.total_override.unwrap_or(total_steps.max(1) as u64);
        if let Err(err) = send_progress_frame(
            self.writer,
            &self.request_id,
            self.stage,
            pos,
            total,
            step_ms,
            pos,
        ) {
            self.io_error = Some(err);
            self.cancel.store(true, Ordering::Release);
        }
    }

    fn cancel_token(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.cancel)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_valid_rgba_png_and_decodes_inline_sources() {
        let rgba = vec![255, 0, 0, 255, 0, 255, 0, 128, 0, 0, 255, 0, 255, 255, 255, 255];
        let png = encode_png_rgba(&rgba, 2, 2).unwrap();
        assert_eq!(&png[..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        assert_eq!(&png[12..16], b"IHDR");
        assert_eq!(png[25], 6); // RGBA color type

        let webp = encode_rgba_with_format(&rgba, 2, 2, ImageFormat::Webp).unwrap();
        let (decoded, w, h) = sdxl::png::decode_webp_lossless_rgba(&webp).unwrap();
        assert_eq!((w, h), (2, 2));
        assert_eq!(decoded, rgba);

        // Uniform RGBA encoder emits compact RGB PNG/opaque WebP when all pixels have A=255,
        // and preserves full 8-bit alpha whenever any pixel has A<255.
        let png_alpha = encode_rgba_with_format(&rgba, 2, 2, ImageFormat::Png).unwrap();
        assert_eq!(png_alpha[25], 6);
        let opaque_rgba = vec![10, 20, 30, 255, 40, 50, 60, 255];
        let png_opaque = encode_rgba_with_format(&opaque_rgba, 2, 1, ImageFormat::Png).unwrap();
        assert_eq!(png_opaque[25], 2);
        let webp_opaque = encode_rgba_with_format(&opaque_rgba, 2, 1, ImageFormat::Webp).unwrap();
        let webp_hdr = strassen_media::image::decode_webp_lossless_header(&webp_opaque).unwrap();
        assert!(!webp_hdr.alpha_is_used);
        let post = apply_rgb_postprocess_to_rgba8(rgba.clone(), |mut rgb| {
            rgb[0] = 77;
            Ok(rgb)
        })
        .unwrap();
        assert_eq!(post[0], 77);
        assert_eq!(post[3], 255);
        assert_eq!(post[7], 128);
        assert_eq!(post[11], 0);

        // Universal lossless WebP default + explicit PNG opt-in.
        assert_eq!(ImageFormat::default(), ImageFormat::Webp);
        assert_eq!(ImageFormat::parse("").unwrap(), ImageFormat::Webp);
        assert_eq!(ImageFormat::parse("webp").unwrap(), ImageFormat::Webp);
        assert_eq!(ImageFormat::parse("image/webp").unwrap(), ImageFormat::Webp);
        assert_eq!(ImageFormat::parse("png").unwrap(), ImageFormat::Png);
        assert_eq!(ImageFormat::parse("image/png").unwrap(), ImageFormat::Png);
        assert!(ImageFormat::parse("bmp").is_err());

        // Inline RGB -> RGBA round-trip.
        let src = ImageInputSource::InlineRgb {
            width: 2,
            height: 1,
            rgb: vec![10, 20, 30, 40, 50, 60],
        };
        let (dw, dh, drgba) = src.decode_rgba().unwrap();
        assert_eq!((dw, dh), (2, 1));
        assert_eq!(drgba, vec![10, 20, 30, 255, 40, 50, 60, 255]);
    }

    #[test]
    fn resolves_calcifer_sha256_inputs_via_invoke_inputs_and_tensorfs_store_without_traversal() {
        let dir = tempfile::tempdir().unwrap();
        let digest_hex = "1fee14ffdc1355d48c00110db8c3049e8a29e5bc7c6faf1fea0e7d504ecc807a";
        let digest_ref = format!("sha256:{digest_hex}");
        let staged_path = dir.path().join("spool/inputs/000-image");
        std::fs::create_dir_all(staged_path.parent().unwrap()).unwrap();

        // 1. Staged `Invoke.inputs` keyed by field `"image"` with `digest: "sha256:..."`
        //    must resolve a payload value `"sha256:..."` to the verified spool file.
        let mut invoke_inputs = BTreeMap::new();
        invoke_inputs.insert(
            "image".into(),
            executor_api::InputFile {
                local: staged_path.clone(),
                media_type: "image/png".into(),
                digest: digest_ref.clone(),
                length: 2526238,
                order: 0,
            },
        );
        let input_paths = build_invoke_input_paths(&invoke_inputs, Some(dir.path()));
        let mut img_src = ImageInputSource::from_json(
            &serde_json::json!(digest_ref),
            &BTreeMap::new(),
            "image",
        )
        .unwrap();
        img_src.resolve_inputs(&input_paths);
        assert_eq!(img_src, ImageInputSource::Path(staged_path));

        // 2. Without `Invoke.inputs`, `"sha256:<64-hex>"` resolves directly into the TensorFS
        //    blob store `<root>/blobs/<d[0..2]>/<d[2..4]>/<d>`.
        let tfs_root = dir.path().join("tensorfs");
        let blob_path = tensorfs_blob_path(&tfs_root, digest_hex);
        std::fs::create_dir_all(blob_path.parent().unwrap()).unwrap();
        // Use binary PPM P6 so `decode_image_file_rgb` decodes in pure Rust without requiring
        // `ffmpeg` on macOS CI runners while exercising the exact blob-resolution + decode path.
        let ppm: &[u8] = b"P6\n1 1\n255\n\x0c\x22\x38";
        std::fs::write(&blob_path, ppm).unwrap();

        let root_only_paths = build_invoke_input_paths(&BTreeMap::new(), Some(&tfs_root));
        let mut blob_src = ImageInputSource::from_json(
            &serde_json::json!({ "sha256": digest_ref }),
            &BTreeMap::new(),
            "image",
        )
        .unwrap();
        blob_src.resolve_inputs(&root_only_paths);
        assert_eq!(blob_src, ImageInputSource::Path(blob_path));
        let (w, h, rgb) = blob_src.decode_rgb().unwrap();
        assert_eq!((w, h), (1, 1));
        assert_eq!(rgb, vec![12, 34, 56]);

        // 3. Strict validation: path traversal, uppercase hex, or wrong length must NEVER parse as
        //    a TensorFS digest.
        for bad in [
            "sha256:../etc/passwd",
            "sha256:1FEE14ffdc1355d48c00110db8c3049e8a29e5bc7c6faf1fea0e7d504ecc807a",
            "sha256:1fee14",
            "sha256:zzzz14ffdc1355d48c00110db8c3049e8a29e5bc7c6faf1fea0e7d504ecc807a",
        ] {
            assert!(
                parse_sha256_digest(bad).is_none(),
                "malformed digest {bad:?} must be rejected"
            );
            assert_eq!(
                resolve_media_input_path(Path::new(bad), None, Some(&tfs_root)),
                PathBuf::from(bad)
            );
        }

        // 4. PrepareRequest phase (`Some(empty_map)`) MUST NOT eagerly resolve `"sha256:<64-hex>"`
        //    via `TENSORFS_HOME` env vars so `Invoke`'s staged spool copy always wins at invoke time.
        let empty = BTreeMap::new();
        let prep_resolved = resolve_media_input_path_with_env(
            Path::new(&digest_ref),
            Some(&empty),
            None,
            || Some(tfs_root.clone()),
        );
        assert_eq!(
            prep_resolved,
            PathBuf::from(&digest_ref),
            "PrepareRequest with empty inputs_map must preserve sha256 ref even when TENSORFS_HOME is set"
        );
        let mut prepared_src = ImageInputSource::from_json(
            &serde_json::json!(digest_ref),
            &empty,
            "image",
        )
        .unwrap();
        assert_eq!(prepared_src, ImageInputSource::Path(PathBuf::from(&digest_ref)));
        prepared_src.resolve_inputs(&input_paths);
        assert_eq!(
            prepared_src,
            ImageInputSource::Path(dir.path().join("spool/inputs/000-image")),
            "Invoke resolve_inputs must select staged spool path over host TENSORFS_HOME"
        );
        // Meanwhile direct decode (`inputs_map == None`) DOES use the env fallback.
        let decode_resolved = resolve_media_input_path_with_env(
            Path::new(&digest_ref),
            None,
            None,
            || Some(tfs_root.clone()),
        );
        assert_eq!(decode_resolved, tensorfs_blob_path(&tfs_root, digest_hex));

        // 5. Security: caller-controlled `TENSORFS_ROOT_INPUT_KEY` sentinel must never resolve to
        //    or leak the host TensorFS root path, nor overwrite it via `Invoke.inputs`.
        let mut poisoned_inputs = BTreeMap::new();
        poisoned_inputs.insert(
            TENSORFS_ROOT_INPUT_KEY.to_owned(),
            executor_api::InputFile {
                local: PathBuf::from("/attacker/override"),
                media_type: "image/png".into(),
                digest: TENSORFS_ROOT_INPUT_KEY.to_owned(),
                length: 1,
                order: 0,
            },
        );
        let guarded_paths = build_invoke_input_paths(&poisoned_inputs, Some(&tfs_root));
        assert_eq!(
            guarded_paths.get(TENSORFS_ROOT_INPUT_KEY),
            Some(&tfs_root),
            "trusted tensorfs_root must not be overwritten by poisoned Invoke.inputs"
        );
        assert_eq!(
            resolve_media_input_path(Path::new(TENSORFS_ROOT_INPUT_KEY), Some(&guarded_paths), None),
            PathBuf::from(TENSORFS_ROOT_INPUT_KEY),
            "sentinel key in payload must never resolve to host TensorFS root"
        );
        let mut sentinel_src = ImageInputSource::from_json(
            &serde_json::json!(TENSORFS_ROOT_INPUT_KEY),
            &guarded_paths,
            "image",
        )
        .unwrap();
        sentinel_src.resolve_inputs(&guarded_paths);
        assert_eq!(sentinel_src, ImageInputSource::Path(PathBuf::from(TENSORFS_ROOT_INPUT_KEY)));
    }

    #[test]
    fn extract_prompt_and_references_handles_string_and_calcifer_structured_objects() {
        let digest = format!("sha256:{}", "a".repeat(64));
        let mut inputs = BTreeMap::new();
        inputs.insert(digest.clone(), PathBuf::from("/spool/ref0.png"));

        // Structured Calcifer `prompt` with image reference.
        let structured = serde_json::json!({
            "prompt": {
                "text": "a red fox in fresh snow",
                "references": [
                    { "key": "fox", "type": "image", "file": digest }
                ]
            }
        });
        let extracted = extract_prompt_and_references(structured.as_object().unwrap(), &inputs)
            .expect("structured prompt must parse");
        assert_eq!(extracted.text, "a red fox in fresh snow");
        assert_eq!(extracted.image_references.len(), 1);
        assert_eq!(extracted.image_references[0].0, "fox");
        assert_eq!(
            extracted.image_references[0].1,
            ImageInputSource::Path(PathBuf::from("/spool/ref0.png"))
        );

        // Structured `instructions` fallback (e.g. `_/qwen-image-2/image`).
        let instr = serde_json::json!({
            "instructions": { "text": "pottery studio", "references": [] }
        });
        let ext_instr = extract_prompt_and_references(instr.as_object().unwrap(), &inputs)
            .expect("structured instructions must parse");
        assert_eq!(ext_instr.text, "pottery studio");
        assert!(ext_instr.image_references.is_empty());

        // Plain string prompt still works.
        let plain = serde_json::json!({ "prompt": "plain string" });
        assert_eq!(
            extract_prompt_and_references(plain.as_object().unwrap(), &inputs)
                .unwrap()
                .text,
            "plain string"
        );

        // Non-string / non-object prompt is rejected cleanly.
        for bad in [
            serde_json::json!({ "prompt": 12345 }),
            serde_json::json!({ "prompt": ["list"] }),
            serde_json::json!({ "prompt": { "text": 99 } }),
        ] {
            assert!(
                extract_prompt_and_references(bad.as_object().unwrap(), &inputs).is_err(),
                "invalid prompt {bad} must fail"
            );
        }
    }

    #[test]
    fn media_decode_errors_distinguish_missing_file_empty_dir_ffmpeg_and_format() {
        let dir = tempfile::tempdir().unwrap();

        // 1. Missing file must report Error::Media (never Error::Config / "invalid configuration").
        let missing = dir.path().join("does-not-exist.png");
        let err = ImageInputSource::Path(missing.clone()).decode_rgb().unwrap_err();
        assert!(matches!(err, Error::Media(_)), "expected Error::Media, got: {err:?}");
        let msg = err.to_string();
        assert!(msg.contains("not found"), "{msg}");
        assert!(!msg.contains("invalid configuration"), "{msg}");

        // 2. Directory passed instead of file.
        let dir_err = ImageInputSource::Path(dir.path().to_path_buf())
            .decode_rgba()
            .unwrap_err();
        assert!(matches!(dir_err, Error::Media(_)), "{dir_err:?}");
        assert!(dir_err.to_string().contains("directory"), "{dir_err}");

        // 3. Empty (0-byte) file.
        let empty = dir.path().join("empty.png");
        std::fs::write(&empty, b"").unwrap();
        let empty_err = ImageInputSource::Path(empty).decode_rgb().unwrap_err();
        assert!(matches!(empty_err, Error::Media(_)), "{empty_err:?}");
        assert!(empty_err.to_string().contains("empty"), "{empty_err}");

        // 4. Missing ffmpeg vs unsupported format classification.
        let sample = dir.path().join("photo.png");
        let no_ffmpeg = classify_media_decode_error(
            &sample,
            "RGB",
            "failed to invoke ffmpeg image decode: No such file or directory (os error 2)",
        );
        assert!(matches!(no_ffmpeg, Error::Media(_)), "{no_ffmpeg:?}");
        assert!(no_ffmpeg.to_string().contains("ffmpeg"), "{no_ffmpeg}");
        assert!(no_ffmpeg.to_string().contains("PATH"), "{no_ffmpeg}");

        let bad_fmt = classify_media_decode_error(
            &sample,
            "RGB",
            "ffmpeg rgb24 decode failed for photo.png: Invalid data found when processing input",
        );
        assert!(matches!(bad_fmt, Error::Media(_)), "{bad_fmt:?}");
        assert!(
            bad_fmt.to_string().contains("unsupported or corrupted"),
            "{bad_fmt}"
        );
    }

    #[test]
    fn extract_prompt_parses_edit_role_promotes_to_front_and_rejects_multiple_edits() {
        let inputs = BTreeMap::new();

        // 1. Array form: `role: "edit"` at index 1 promotes to index 0 while preserving roles & descriptions.
        let arr_payload = serde_json::json!({
            "prompt": {
                "text": "put <hat> on <scene>",
                "references": [
                    { "key": "hat", "type": "image", "file": "/tmp/hat.png", "role": "reference", "description": "red velvet top hat" },
                    { "key": "scene", "type": "image", "file": "/tmp/scene.png", "role": "edit", "description": "rainy street" }
                ]
            }
        });
        let mut ext = extract_prompt_and_references(arr_payload.as_object().unwrap(), &inputs).unwrap();
        assert_eq!(ext.edit_reference_index, Some(1));
        assert_eq!(ext.reference_roles, vec![ReferenceRole::Reference, ReferenceRole::Edit]);
        assert!(ext.promote_edit_to_front());
        assert_eq!(ext.edit_reference_index, Some(0));
        assert_eq!(ext.image_references[0].0, "scene");
        assert_eq!(ext.image_references[1].0, "hat");
        assert_eq!(ext.reference_roles, vec![ReferenceRole::Edit, ReferenceRole::Reference]);
        assert_eq!(ext.reference_descriptions.get("hat").map(String::as_str), Some("red velvet top hat"));
        assert_eq!(ext.reference_descriptions.get("scene").map(String::as_str), Some("rainy street"));

        // 2. Object form: `role: "edit"` is parsed and promoted cleanly.
        let obj_payload = serde_json::json!({
            "instructions": {
                "text": "edit <b_scene> using <a_ref>",
                "references": {
                    "a_ref": { "type": "image", "file": "/tmp/ref.png" },
                    "b_scene": { "type": "image", "file": "/tmp/scene.png", "role": "edit" }
                }
            }
        });
        let mut ext_obj = extract_prompt_and_references(obj_payload.as_object().unwrap(), &inputs).unwrap();
        assert_eq!(ext_obj.edit_reference_index, Some(1));
        assert!(ext_obj.promote_edit_to_front());
        assert_eq!(ext_obj.edit_reference_index, Some(0));
        assert_eq!(ext_obj.image_references[0].0, "b_scene");
        assert_eq!(ext_obj.reference_roles[0], ReferenceRole::Edit);

        // 3. Plain `<name>` references default to ReferenceRole::Reference and `promote_edit_to_front` returns false.
        let ref_only = serde_json::json!({
            "prompt": {
                "text": "draw <hero>",
                "references": [{ "key": "hero", "type": "image", "file": "/tmp/hero.png" }]
            }
        });
        let mut ext_ref = extract_prompt_and_references(ref_only.as_object().unwrap(), &inputs).unwrap();
        assert_eq!(ext_ref.edit_reference_index, None);
        assert!(!ext_ref.promote_edit_to_front());
        assert_eq!(ext_ref.reference_roles, vec![ReferenceRole::Reference]);

        // 4. More than one `role: "edit"` fails loudly!
        let dup_edit = serde_json::json!({
            "prompt": {
                "text": "edit <a> and <b>",
                "references": [
                    { "key": "a", "type": "image", "file": "/tmp/a.png", "role": "edit" },
                    { "key": "b", "type": "image", "file": "/tmp/b.png", "role": "edit" }
                ]
            }
        });
        assert!(extract_prompt_and_references(dup_edit.as_object().unwrap(), &inputs).is_err());

        // 5. `maybe_preserve_edit_rgb8` returns output untouched when `edit_source == None`.
        let raw = vec![10u8, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120];
        let untouched = maybe_preserve_edit_rgb8(None, raw.clone(), 2, 2, "test").unwrap();
        assert_eq!(untouched, raw);

        // 6. `blend_outpaint_mask_rgb8` keeps `preserved` at mask=0, `generated` at mask=255,
        //    and blends smoothly at intermediate feather values.
        let preserved = vec![10u8, 20, 30, 100, 100, 100, 200, 200, 200];
        let generated = vec![250u8, 240, 230, 0, 0, 0, 50, 60, 70];
        let mask = vec![0u8, 128u8, 255u8];
        let blended = blend_outpaint_mask_rgb8(&preserved, &generated, &mask).unwrap();
        assert_eq!(&blended[0..3], &[10, 20, 30]);
        assert!((i16::from(blended[3]) - 50).abs() <= 1);
        assert_eq!(&blended[6..9], &[50, 60, 70]);
        assert!(blend_outpaint_mask_rgb8(&preserved, &generated, &[0u8, 255u8]).is_err());

        // 7. `maybe_preserve_edit_rgb8_masked` returns output untouched when `edit_source == None`.
        let untouched_masked = maybe_preserve_edit_rgb8_masked(
            None,
            Some(&[0u8, 255, 255, 0]),
            raw.clone(),
            2,
            2,
            "test",
        )
        .unwrap();
        assert_eq!(untouched_masked, raw);

        // 8. `is_vram_oom_error` and `decode_with_vram_guard_and_retry` handle soft guard + OOM retry.
        assert!(is_vram_oom_error(&Error::OutOfMemory("oom".into())));
        assert!(is_vram_oom_error(&Error::Kernel(
            "cuMemAlloc_v2 failed: CUDA_ERROR_OUT_OF_MEMORY".into()
        )));
        assert!(!is_vram_oom_error(&Error::Kernel("bad tensor shape".into())));

        let mut reclaims = Vec::new();
        let mut retry_flags = Vec::new();
        let res = decode_with_vram_guard_and_retry(
            "test-model",
            4 * 1024,
            || Some(8 * 1024),
            |force| reclaims.push(force),
            |is_retry| {
                retry_flags.push(is_retry);
                if !is_retry {
                    Err(Error::Kernel("out of memory".into()))
                } else {
                    Ok("recovered")
                }
            },
        )
        .unwrap();
        assert_eq!(res, "recovered");
        assert_eq!(reclaims, vec![true]);
        assert_eq!(retry_flags, vec![false, true]);
    }
}
