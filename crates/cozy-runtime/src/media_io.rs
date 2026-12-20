//! Shared pure-Rust media encoding/decoding & IPC progress callback helpers across
//! `cozy-runtime` Tier-1 model handlers (`qwen-image-2`, `ltx-2-5`, `minimax-h3-image`,
//! `orbit`, `upscale-dat2`, `birefnet`).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde_json::Value;
use strassen::engine::Engine;
use strassen::{Error, Result};

use crate::llm_client::SharedLlmClientCache;

pub use executor_api::{
    INPUT_NOT_STAGED_CODE, StagedInputError, StagedInputs, parse_sha256_digest,
};

pub(crate) fn parse_staged_ref_str<'a>(
    val: &'a Value,
    field_name: &str,
) -> std::result::Result<&'a str, String> {
    let raw = match val {
        Value::String(s) => s.trim(),
        Value::Object(obj) => obj
            .get("file")
            .or_else(|| obj.get("asset"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                format!(
                    "`{field_name}` must be a staged input reference string or `{{\"file\": ...}}` / `{{\"asset\": ...}}` object"
                )
            })?,
        _ => {
            return Err(format!(
                "`{field_name}` must be a staged input reference string or `{{\"file\": ...}}` / `{{\"asset\": ...}}` object"
            ));
        }
    };
    if raw.is_empty() {
        return Err(format!("`{field_name}` must not be empty"));
    }
    if raw.starts_with("data:") {
        return Err(format!(
            "`{field_name}` inline data URIs are not supported; pass a staged input reference"
        ));
    }
    Ok(raw)
}

/// Semantic role of a prompt-referenced image (`<name>` = `Reference`, `<edit:name>` = `Edit`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ReferenceRole {
    #[default]
    Reference,
    Edit,
}

impl ReferenceRole {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Reference => "reference",
            Self::Edit => "edit",
        }
    }
}

/// A picture as it reached the model: the digest of the bytes decoded and its role.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BoundReference {
    pub digest: String,
    pub role: ReferenceRole,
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

/// Extracted text and image references from a Calcifer `prompt` field.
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

/// Universally extract prompt text and structured image references from `obj["prompt"]`.
///
/// Accepts:
/// - Plain string: `"a cat"`
/// - Calcifer structured object: `{"text": "a cat", "references": [...]}` (array or object form)
/// - Absent / `null`: empty text, no references
///
/// Rejects retired `instructions` and invalid non-string / non-object values cleanly.
pub fn extract_prompt_and_references(
    obj: &serde_json::Map<String, Value>,
    staged: &StagedInputs,
) -> std::result::Result<ExtractedPrompt, String> {
    if obj.contains_key("instructions") {
        return Err("The `instructions` field is retired; use `prompt` instead.".to_owned());
    }
    let (field_prefix, val) = if let Some(v) = obj.get("prompt").filter(|v| !v.is_null()) {
        ("prompt", v)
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

    if let Some(p_obj) = val.as_object()
        && let Some(refs_val) = p_obj.get("references").filter(|v| !v.is_null())
    {
        match refs_val {
            Value::Array(arr) => {
                for (i, item) in arr.iter().enumerate() {
                    let placeholder_key = format!("{field_prefix}.references.{i}.file");
                    if let Some(s) = item.as_str() {
                        if !s.trim().is_empty() {
                            let src = ImageInputSource::from_json(item, staged, &placeholder_key)?;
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
                        if file_val.as_str().is_some_and(|s| s.trim().is_empty()) {
                            continue;
                        }
                        ImageInputSource::from_json(file_val, staged, &placeholder_key)?
                    } else if let Some(mapped) = staged.get(&placeholder_key) {
                        ImageInputSource::Staged(mapped.to_path_buf())
                    } else if !staged.is_empty() {
                        return Err(StagedInputError::new(&placeholder_key, &placeholder_key).to_string());
                    } else {
                        ImageInputSource::Ref {
                            field: placeholder_key.clone(),
                            value: placeholder_key,
                        }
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
                            if file_val.as_str().is_some_and(|s| s.trim().is_empty()) {
                                continue;
                            }
                            ImageInputSource::from_json(file_val, staged, &placeholder_key)?
                        } else if let Some(mapped) = staged.get(&placeholder_key) {
                            ImageInputSource::Staged(mapped.to_path_buf())
                        } else if !staged.is_empty() {
                            return Err(StagedInputError::new(&placeholder_key, &placeholder_key).to_string());
                        } else {
                            ImageInputSource::Ref {
                                field: placeholder_key.clone(),
                                value: placeholder_key,
                            }
                        };
                        (role, src)
                    } else {
                        (
                            ReferenceRole::Reference,
                            ImageInputSource::from_json(item, staged, &placeholder_key)?,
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

/// Image input source bound strictly through Engine's staged `Invoke.inputs` (`StagedInputs`).
///
/// Untrusted request text only constructs [`Self::Ref`]; opening or decoding requires resolving
/// against [`StagedInputs`] into [`Self::Staged`]. Inline pixel buffers (`InlineRgb`, `InlineRgba`)
/// are constructible only in Rust by internal callers/tests, never parsed from request JSON.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ImageInputSource {
    /// Unresolved input reference parsed during `PrepareRequest`; never opened as a raw path.
    Ref { field: String, value: String },
    /// Verified read-only staged file path resolved through [`StagedInputs`].
    Staged(PathBuf),
    /// Internal-only in-memory RGB24 buffer (never parsed from request JSON).
    InlineRgb {
        width: u32,
        height: u32,
        rgb: Vec<u8>,
    },
    /// Internal-only in-memory RGBA32 buffer (never parsed from request JSON).
    InlineRgba {
        width: u32,
        height: u32,
        rgba: Vec<u8>,
    },
}

impl ImageInputSource {
    /// Parse an image input reference from a JSON string (staged field key or `sha256:` digest)
    /// or a Calcifer `{"file": ...}` / `{"asset": ...}` object.
    ///
    /// Never accepts inline base64, data URIs, or raw filesystem fallbacks.
    pub fn from_json(
        val: &Value,
        staged: &StagedInputs,
        field_name: &str,
    ) -> std::result::Result<Self, String> {
        let reference = parse_staged_ref_str(val, field_name)?;
        if let Some(path) = staged.get(reference) {
            return Ok(Self::Staged(path.to_path_buf()));
        }
        if !staged.is_empty() {
            return Err(StagedInputError::new(field_name, reference).to_string());
        }
        Ok(Self::Ref {
            field: field_name.to_owned(),
            value: reference.to_owned(),
        })
    }

    /// Resolve an unresolved [`Self::Ref`] against Engine's staged [`StagedInputs`], returning
    /// `Err(StagedInputError)` (`input_not_staged`) if the reference was not sent with this run.
    pub fn resolve_inputs(
        &mut self,
        staged: &StagedInputs,
    ) -> std::result::Result<(), StagedInputError> {
        if let Self::Ref { field, value } = self {
            let path = staged.resolve(field, value)?;
            *self = Self::Staged(path);
        }
        Ok(())
    }

    /// Lightweight header-only dimension probe returning displayed `(width, height)` without
    /// decoding full pixels (`cr-357`).
    pub fn probe_dimensions(&self) -> Option<(u32, u32)> {
        match self {
            Self::InlineRgb { width, height, .. } | Self::InlineRgba { width, height, .. } => {
                (*width > 0 && *height > 0).then_some((*width, *height))
            }
            Self::Staged(path) => strassen_media::probe_file(path).map(|h| (h.width, h.height)),
            Self::Ref { .. } => None,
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
                Ok((*width, *height, strassen_media::image::rgb8_to_rgba8(rgb)))
            }
            Self::Staged(path) => decode_file_rgba(path),
            Self::Ref { field, value } => {
                Err(Error::Config(StagedInputError::new(field, value).to_string()))
            }
        }
    }

    /// Decode to `(width, height, rgb8)` bytes, compositing straight-alpha transparency over
    /// white `(255, 255, 255)`.
    pub fn decode_rgb(&self) -> Result<(u32, u32, Vec<u8>)> {
        match self {
            Self::InlineRgb { width, height, rgb } => Ok((*width, *height, rgb.clone())),
            Self::InlineRgba {
                width,
                height,
                rgba,
            } => Ok((
                *width,
                *height,
                strassen_media::image::composite_rgba8_over_white(rgba),
            )),
            Self::Staged(path) => decode_file_rgb(path),
            Self::Ref { field, value } => {
                Err(Error::Config(StagedInputError::new(field, value).to_string()))
            }
        }
    }

    /// `sha256:<hex>` of the bytes this source decodes from: the staged file, or inline pixels.
    pub fn digest(&self) -> Result<String> {
        let hex = match self {
            Self::Staged(path) => {
                precheck_image_input_file(path, path, "reference")?;
                let bytes = std::fs::read(path).map_err(|e| {
                    Error::Media(format!("read image input {}: {e}", path.display()))
                })?;
                tensorfs::sha256::hex_digest(&bytes)
            }
            Self::InlineRgb { rgb, .. } => tensorfs::sha256::hex_digest(rgb),
            Self::InlineRgba { rgba, .. } => tensorfs::sha256::hex_digest(rgba),
            Self::Ref { field, value } => {
                return Err(Error::Config(StagedInputError::new(field, value).to_string()));
            }
        };
        Ok(format!("sha256:{hex}"))
    }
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
    precheck_image_input_file(path, path, "RGBA")?;
    strassen_media::image::decode_image_file_rgba(path)
        .map_err(|e| classify_media_decode_error(path, "RGBA", &e.to_string()))
}

fn decode_file_rgb(path: &Path) -> Result<(u32, u32, Vec<u8>)> {
    precheck_image_input_file(path, path, "RGB")?;
    strassen_media::image::decode_image_file_rgb(path)
        .map_err(|e| classify_media_decode_error(path, "RGB", &e.to_string()))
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
    let _ = crate::gpu_residency::trim_gpu_fast(engine.device_ordinal());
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
            if min_free_bytes > 0 {
                let _ = crate::gpu_residency::ensure_free_vram(dev, min_free_bytes);
            } else if force_llm {
                let _ = crate::gpu_residency::reclaim_device_vram(dev);
            }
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
        let _ = (force_llm, llm_cache);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_image_formats_and_decodes_inline_sources() {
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

        // Inline RGBA preserves exact alpha on `decode_rgba()` and composites straight-alpha
        // transparency over white `(255, 255, 255)` on `decode_rgb()` (matching `Staged`).
        let rgba_src = ImageInputSource::InlineRgba {
            width: 2,
            height: 2,
            rgba: vec![
                0, 0, 0, 0,
                17, 134, 241, 255,
                100, 0, 200, 128,
                20, 40, 60, 0,
            ],
        };
        let (_, _, raw_rgba) = rgba_src.decode_rgba().unwrap();
        assert_eq!(
            raw_rgba,
            vec![0, 0, 0, 0, 17, 134, 241, 255, 100, 0, 200, 128, 20, 40, 60, 0]
        );
        let (rw, rh, comp_rgb) = rgba_src.decode_rgb().unwrap();
        assert_eq!((rw, rh), (2, 2));
        assert_eq!(
            comp_rgb,
            vec![255, 255, 255, 17, 134, 241, 177, 127, 227, 255, 255, 255]
        );
    }

    #[test]
    fn resolves_staged_inputs_strictly_and_refuses_raw_paths_and_unstaged_blobs() {
        let dir = tempfile::tempdir().unwrap();
        let digest_hex = "1fee14ffdc1355d48c00110db8c3049e8a29e5bc7c6faf1fea0e7d504ecc807a";
        let digest_ref = format!("sha256:{digest_hex}");
        let staged_path = dir.path().join("spool/inputs/000-image");
        std::fs::create_dir_all(staged_path.parent().unwrap()).unwrap();
        let ppm: &[u8] = b"P6\n1 1\n255\n\x0c\x22\x38";
        std::fs::write(&staged_path, ppm).unwrap();

        // Real file on disk outside `Invoke.inputs` that must NEVER be opened.
        let secret_file = dir.path().join("secret.ppm");
        std::fs::write(&secret_file, ppm).unwrap();

        // 1. Staged `Invoke.inputs` keyed by field `"image"` with `digest: "sha256:..."`
        //    resolves `"sha256:..."` cleanly and decodes the staged file.
        let mut invoke_inputs = BTreeMap::new();
        invoke_inputs.insert(
            "image".into(),
            executor_api::InputFile {
                local: staged_path.clone(),
                media_type: "image/x-portable-pixmap".into(),
                digest: digest_ref.clone(),
                length: ppm.len() as u64,
                order: 0,
            },
        );
        let staged = StagedInputs::from_invoke(&invoke_inputs);
        let mut img_src = ImageInputSource::from_json(
            &serde_json::json!(digest_ref),
            &StagedInputs::empty(),
            "image",
        )
        .unwrap();
        assert!(matches!(img_src, ImageInputSource::Ref { .. }));
        // Decoding an unresolved Ref refuses with `input_not_staged` without opening anything.
        let unres_err = img_src.decode_rgb().unwrap_err();
        assert!(unres_err.to_string().contains("input_not_staged"), "{unres_err}");

        img_src.resolve_inputs(&staged).unwrap();
        assert_eq!(img_src, ImageInputSource::Staged(staged_path));
        let (w, h, rgb) = img_src.decode_rgb().unwrap();
        assert_eq!((w, h), (1, 1));
        assert_eq!(rgb, vec![12, 34, 56]);

        // 2. Raw filesystem path (real existing file!) MUST be refused with `input_not_staged`.
        let mut raw_src = ImageInputSource::from_json(
            &serde_json::json!(secret_file.to_string_lossy()),
            &StagedInputs::empty(),
            "image",
        )
        .unwrap();
        let err = raw_src.resolve_inputs(&staged).unwrap_err();
        assert_eq!(err.code(), INPUT_NOT_STAGED_CODE);
        assert!(raw_src.decode_rgb().unwrap_err().to_string().contains("input_not_staged"));

        // 3. Unstaged sha256 digest MUST be refused even with empty `StagedInputs`.
        let other_digest = format!("sha256:{}", "b".repeat(64));
        let mut unstaged_src = ImageInputSource::from_json(
            &serde_json::json!(other_digest),
            &StagedInputs::empty(),
            "image",
        )
        .unwrap();
        assert_eq!(
            unstaged_src.resolve_inputs(&staged).unwrap_err().code(),
            INPUT_NOT_STAGED_CODE
        );

        // 4. Inline base64 / data-URI / extra locator spellings MUST be rejected at parse time.
        for bad in [
            serde_json::json!("data:image/png;base64,AA=="),
            serde_json::json!({ "data_uri": "data:image/png;base64,AA==" }),
            serde_json::json!({ "rgb_base64": "AAAA", "width": 1, "height": 1 }),
            serde_json::json!({ "path": "/etc/passwd" }),
        ] {
            assert!(
                ImageInputSource::from_json(&bad, &StagedInputs::empty(), "image").is_err(),
                "disallowed image input form {bad} must fail"
            );
        }
    }

    #[test]
    fn extract_prompt_and_references_handles_string_and_calcifer_structured_objects() {
        let digest = format!("sha256:{}", "a".repeat(64));
        let mut inputs = StagedInputs::empty();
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
            ImageInputSource::Staged(PathBuf::from("/spool/ref0.png"))
        );

        // Retired `instructions` key must fail loudly instead of silently falling back.
        let instr = serde_json::json!({
            "instructions": { "text": "pottery studio", "references": [] }
        });
        let instr_err = extract_prompt_and_references(instr.as_object().unwrap(), &inputs)
            .expect_err("retired instructions must fail loudly");
        assert!(instr_err.contains("instructions") && instr_err.contains("retired"));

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
        let err = ImageInputSource::Staged(missing.clone()).decode_rgb().unwrap_err();
        assert!(matches!(err, Error::Media(_)), "expected Error::Media, got: {err:?}");
        let msg = err.to_string();
        assert!(msg.contains("not found"), "{msg}");
        assert!(!msg.contains("invalid configuration"), "{msg}");

        // 2. Directory passed instead of file.
        let dir_err = ImageInputSource::Staged(dir.path().to_path_buf())
            .decode_rgba()
            .unwrap_err();
        assert!(matches!(dir_err, Error::Media(_)), "{dir_err:?}");
        assert!(dir_err.to_string().contains("directory"), "{dir_err}");

        // 3. Empty (0-byte) file.
        let empty = dir.path().join("empty.png");
        std::fs::write(&empty, b"").unwrap();
        let empty_err = ImageInputSource::Staged(empty).decode_rgb().unwrap_err();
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
        let inputs = StagedInputs::empty();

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
            "prompt": {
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
    }
}
