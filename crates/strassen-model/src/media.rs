//! Staged image resolution and stable prompt/reference ordering.
use cozy_plugin_spec::{MediaKind, PromptInput, SchemaError, StagedInputs, StagedMedia};
use serde_json::{Value, json};
use std::path::Path;
use strassen_media::image::{decode_image_file_rgb, decode_image_file_rgba};

use crate::{ModelError, Result};

/// Some wire contracts defer raw paths to Invoke for the input_not_staged
/// diagnostic. They must never become host filesystem reads.
#[derive(Debug, Clone)]
pub enum DeferredStagedMedia {
    Staged(StagedMedia),
    Unstageable { field: String, raw: String },
}

impl DeferredStagedMedia {
    pub fn from_wire_value(field: &str, value: Value) -> Result<Self> {
        match StagedMedia::from_wire_value(field, value) {
            Ok(media) => Ok(Self::Staged(media)),
            Err(SchemaError::InvalidStagedMediaRef {
                field, value: raw, ..
            }) if !raw.is_empty()
                && raw.trim() == raw
                && !raw.bytes().any(|b| b.is_ascii_control())
                && !raw.to_ascii_lowercase().starts_with("data:") =>
            {
                Ok(Self::Unstageable { field, raw })
            }
            Err(e) => Err(e.into()),
        }
    }

    pub fn resolve(&mut self, fallback_field: &str, staged: &StagedInputs) -> Result<()> {
        match self {
            Self::Staged(media) => media.resolve(fallback_field, MediaKind::Image, staged)?,
            Self::Unstageable { field, raw } => {
                return Err(SchemaError::UnresolvedStagedMedia {
                    field: field.clone(),
                    id: raw.clone(),
                    expected_kind: MediaKind::Image,
                }
                .into());
            }
        }
        Ok(())
    }
}

pub fn staged_image_path(media: &StagedMedia) -> Result<&Path> {
    let resolved = media.resolved().ok_or_else(|| {
        ModelError::InvalidInput(format!("staged image `{}` was not resolved", media.id()))
    })?;
    if resolved.kind != MediaKind::Image {
        return Err(ModelError::InvalidInput(format!(
            "expected an image for {}",
            media.id()
        )));
    }
    resolved.path().ok_or_else(|| {
        ModelError::InvalidInput(format!(
            "staged image `{}` has no backing file path",
            media.id()
        ))
    })
}

pub fn parse_role_is_edit(role: Option<&str>) -> std::result::Result<bool, String> {
    match role {
        None => Ok(false),
        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
            "" | "reference" | "ref" => Ok(false),
            "edit" => Ok(true),
            other => Err(format!(
                "unsupported reference `role` {other:?} (expected `reference` or `edit`)"
            )),
        },
    }
}

pub fn probe_staged_image_dims(media: &StagedMedia) -> Option<(u32, u32)> {
    let res = media.resolved()?;
    res.width
        .zip(res.height)
        .filter(|&(w, h)| w > 0 && h > 0)
        .or_else(|| {
            res.path()
                .and_then(strassen_media::image::probe_file)
                .filter(|h| h.width > 0 && h.height > 0)
                .map(|h| (h.width, h.height))
        })
}

fn digest(path: &Path) -> Result<String> {
    let error = |e| ModelError::Execution(format!("read staged image {}: {e}", path.display()));
    let mut file = std::fs::File::open(path).map_err(error)?;
    let mut hash = tensorfs::sha256::Sha256::new();
    std::io::copy(&mut file, &mut hash).map_err(error)?;
    Ok(format!("sha256:{}", tensorfs::sha256::hex(&hash.finish())))
}

/// Return the canonical `sha256:<hex>` content digest of a resolved [`StagedMedia`] asset.
///
/// Reuses `ResolvedStagedMedia.sha256` when staging already hashed the file (zero extra disk I/O),
/// and falls back to hashing the backing file on disk when `sha256` was not pre-populated.
pub fn staged_media_digest(media: &StagedMedia) -> String {
    let Some(resolved) = media.resolved() else {
        return String::new();
    };
    if let Some(raw) = resolved
        .sha256
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let lower = raw.to_ascii_lowercase();
        let hex = lower.strip_prefix("sha256:").unwrap_or(&lower);
        return format!("sha256:{hex}");
    }
    resolved
        .path()
        .and_then(|p| digest(p).ok())
        .unwrap_or_default()
}

/// Decode a `"sha256:<64 hex>"` or bare 64-character hex string into raw 32-byte SHA-256 digest bytes.
pub fn parse_sha256_bytes(raw: &str) -> Option<[u8; 32]> {
    let trimmed = raw.trim();
    let hex = trimmed.strip_prefix("sha256:").unwrap_or(trimmed);
    if hex.len() != 64 || !hex.is_ascii() {
        return None;
    }
    let mut out = [0u8; 32];
    for (i, byte) in out.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).ok()?;
    }
    Some(out)
}

pub fn decode_staged_image_rgb(media: &StagedMedia) -> Result<(u32, u32, Vec<u8>, String)> {
    let path = staged_image_path(media)?;
    let (w, h, rgb) = decode_image_file_rgb(path)?;
    Ok((w, h, rgb, digest(path)?))
}

pub fn decode_staged_image_rgba(media: &StagedMedia) -> Result<(u32, u32, Vec<u8>, String)> {
    let path = staged_image_path(media)?;
    let (w, h, rgba) = decode_image_file_rgba(path)?;
    Ok((w, h, rgba, digest(path)?))
}

/// Validate a parsed prompt and keep the original edit index for label remapping.
pub fn take_edit_references(
    mut prompt: PromptInput,
    model: &str,
    limit: usize,
) -> Result<(String, Vec<StagedMedia>, Option<usize>)> {
    if prompt.references.len() > limit {
        return Err(ModelError::InvalidInput(format!(
            "{model} supports at most {limit} reference images (got {})",
            prompt.references.len()
        )));
    }
    let edit = order_edit_reference(&mut prompt, true)?;
    Ok((
        prompt.text,
        prompt.references.into_iter().map(|r| r.media).collect(),
        edit,
    ))
}

/// Parse direct references before the prompt references, preserving list order,
/// names, boxes and descriptions. Promote the sole edit target when requested.
/// Both reference collections accept a list or a map ordered by its keys.
pub fn collect_prompt_and_direct_refs(
    mut prompt: Value,
    mut direct: Value,
    max_refs: usize,
    edit_first: bool,
) -> Result<PromptInput> {
    if let Some(Value::Object(map)) = prompt.get_mut("references") {
        map.sort_keys();
    }
    if let Value::Object(map) = &mut direct {
        map.sort_keys();
    }
    let mut prompt = PromptInput::from_wire_value("prompt", prompt)?;
    let mut refs = PromptInput::from_wire_value("direct", json!({"references":direct}))?.references;
    refs.append(&mut prompt.references);
    if refs.len() > max_refs {
        return Err(ModelError::InvalidInput(format!(
            "expected at most {max_refs} image references, got {}",
            refs.len()
        )));
    }
    prompt.references = refs;
    order_edit_reference(&mut prompt, edit_first)?;
    Ok(prompt)
}

/// Validate all roles before mutating the order. Return the original index
/// so callers can renumber labels in prompts, including a target already first.
pub fn order_edit_reference(prompt: &mut PromptInput, edit_first: bool) -> Result<Option<usize>> {
    let refs = &mut prompt.references;
    let mut edit = None;
    for (i, r) in refs.iter().enumerate() {
        let role = r.role.as_deref().unwrap_or("").trim().to_ascii_lowercase();
        match role.as_str() {
            "" | "ref" | "reference" => {}
            "edit" if edit.is_none() => edit = Some(i),
            "edit" => {
                return Err(ModelError::InvalidInput(
                    "only one image reference may have role edit".into(),
                ));
            }
            _ => {
                return Err(ModelError::InvalidInput(format!(
                    "unsupported reference role {role:?}"
                )));
            }
        }
    }
    if edit_first && let Some(idx) = edit {
        refs[..=idx].rotate_right(1);
    }
    Ok(edit)
}

/// Borrow a packed RGB8 clip or separate frames without constructing another packed copy.
pub enum RgbFrames<'a> {
    Packed(&'a [u8], usize),
    Separate(&'a [Vec<u8>]),
}

/// Convert to [1,3,T,H,W] with the original per-channel normalization.
/// Frame snapping repeats the last frame or trims the tail.
pub fn rgb8_video_tensor(
    ctx: &strassen::StepCtx,
    input: RgbFrames<'_>,
    frames: usize,
    width: u32,
    height: u32,
) -> Result<strassen::tensor::Tensor> {
    let bad = || ModelError::InvalidInput("invalid RGB8 clip size or frame count".into());
    let (w, h) = (width as usize, height as usize);
    let plane = w.checked_mul(h).filter(|&p| p > 0).ok_or_else(bad)?;
    let stride = plane.checked_mul(3).ok_or_else(bad)?;
    let thw = frames
        .checked_mul(plane)
        .filter(|&n| n > 0)
        .ok_or_else(bad)?;
    let count = match &input {
        RgbFrames::Packed(rgb, n) if *n > 0 && n.checked_mul(stride) == Some(rgb.len()) => *n,
        RgbFrames::Separate(list) if !list.is_empty() && list.iter().all(|v| v.len() == stride) => {
            list.len()
        }
        _ => return Err(bad()),
    };
    let elements = thw.checked_mul(3).ok_or_else(bad)?;
    let mut out = Vec::new();
    out.try_reserve_exact(elements).map_err(|_| bad())?;
    out.resize(elements, 0.0f32);
    for i in 0..frames {
        let index = i.min(count - 1);
        let frame = match &input {
            RgbFrames::Packed(rgb, _) => &rgb[index * stride..(index + 1) * stride],
            RgbFrames::Separate(list) => list[index].as_slice(),
        };
        for (j, pixel) in frame.as_chunks::<3>().0.iter().enumerate() {
            let at = i * plane + j;
            for channel in 0..3 {
                out[channel * thw + at] = f32::from(pixel[channel]) / 127.5 - 1.0;
            }
        }
    }
    let shape = [1, 3, frames, h, w];
    if ctx.engine().is_cuda() {
        Ok(ctx.from_host_f32_as_bf16(&out, shape)?)
    } else {
        Ok(ctx.from_host_f32(&out, shape)?)
    }
}

fn parse_angle_ref_parts(inner: &str) -> Option<(usize, usize, usize)> {
    let trimmed = inner.trim();
    let start = inner.find(trimmed)?;
    let end = start + trimmed.len();
    let lower = trimmed.to_ascii_lowercase();
    let prefix_len = if lower.starts_with("image") {
        5
    } else if lower.starts_with("picture") {
        7
    } else {
        return None;
    };
    let bytes = inner.as_bytes();
    let mut d_start = start + prefix_len;
    while d_start < end && matches!(bytes[d_start], b' ' | b'_') {
        d_start += 1;
    }
    if d_start >= end || !bytes[d_start..end].iter().all(u8::is_ascii_digit) {
        return None;
    }
    let n = inner[d_start..end]
        .parse::<usize>()
        .ok()
        .filter(|&v| v >= 1)?;
    Some((d_start, end, n))
}

/// Renumber `<imageN>` / `Picture N` prompt tags after promoting an edit reference from
/// `orig_edit_idx` (`0`-based) to index `0`.
pub fn renumber_promoted_angle_ref_labels(
    prompt: &str,
    orig_edit_idx: usize,
    ref_count: usize,
) -> String {
    if orig_edit_idx == 0 || orig_edit_idx >= ref_count || prompt.is_empty() {
        return prompt.to_owned();
    }
    let orig_1 = orig_edit_idx + 1;
    let remap = |n: usize| {
        if n == orig_1 {
            1
        } else if n < orig_1 {
            n + 1
        } else {
            n
        }
    };
    let bytes = prompt.as_bytes();
    let (mut out, mut i) = (String::with_capacity(prompt.len()), 0usize);
    while i < bytes.len() {
        if bytes[i] == b'<'
            && let Some(rel_close) = prompt[i + 1..].find('>')
        {
            let close = i + 1 + rel_close;
            let inner = &prompt[i + 1..close];
            if !inner.contains('<')
                && let Some((ds, de, n)) = parse_angle_ref_parts(inner)
                && n <= ref_count
            {
                out.push('<');
                out.push_str(&inner[..ds]);
                out.push_str(&remap(n).to_string());
                out.push_str(&inner[de..]);
                out.push('>');
                i = close + 1;
                continue;
            }
        } else if (i == 0 || (!bytes[i - 1].is_ascii_alphanumeric() && bytes[i - 1] != b'_'))
            && bytes.len() - i > 8
            && bytes[i..i + 7].eq_ignore_ascii_case(b"picture")
            && bytes[i + 7] == b' '
        {
            let mut ds = i + 7;
            while ds < bytes.len() && bytes[ds] == b' ' {
                ds += 1;
            }
            let mut de = ds;
            while de < bytes.len() && bytes[de].is_ascii_digit() {
                de += 1;
            }
            if de > ds
                && (de == bytes.len() || !bytes[de].is_ascii_alphanumeric())
                && let Ok(n) = prompt[ds..de].parse::<usize>()
                && (1..=ref_count).contains(&n)
            {
                out.push_str(&prompt[i..ds]);
                out.push_str(&remap(n).to_string());
                i = de;
                continue;
            }
        }
        let ch = prompt[i..].chars().next().expect("valid utf-8");
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Shift `<imageN>` tags by `+1` when an explicit source image is prepended as `<image1>`.
pub fn shift_angle_ref_labels(prompt: &str, extra_refs: usize) -> String {
    if extra_refs == 0 {
        return prompt.to_owned();
    }
    let (mut spans, mut cursor, mut max_seen) = (Vec::new(), 0usize, 0usize);
    while let Some(rel_open) = prompt[cursor..].find('<') {
        let open = cursor + rel_open;
        let Some(rel_close) = prompt[open + 1..].find('>') else {
            break;
        };
        let close = open + 1 + rel_close;
        if let Some((_, _, n)) = parse_angle_ref_parts(&prompt[open + 1..close]) {
            max_seen = max_seen.max(n);
            spans.push((open, close + 1, n));
            cursor = close + 1;
        } else {
            cursor = open + 1;
        }
    }
    if spans.is_empty() || max_seen > extra_refs {
        return prompt.to_owned();
    }
    let (mut out, mut last) = (String::with_capacity(prompt.len() + spans.len()), 0usize);
    for (s, e, n) in spans {
        out.push_str(&prompt[last..s]);
        out.push_str(&format!("<image{}>", n + 1));
        last = e;
    }
    out.push_str(&prompt[last..]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn video_planes_preserve_order_and_repeat_only_the_last_frame() {
        let ctx = strassen::StepCtx::new(4096);
        let rgb = [255, 0, 0, 0, 255, 0];
        let packed = rgb8_video_tensor(&ctx, RgbFrames::Packed(&rgb, 2), 3, 1, 1).unwrap();
        let separate = [vec![255, 0, 0], vec![0, 255, 0]];
        let split = rgb8_video_tensor(&ctx, RgbFrames::Separate(&separate), 3, 1, 1).unwrap();
        let actual = ctx.to_host_f32(&packed).unwrap();
        assert_eq!(packed.shape(), &[1, 3, 3, 1, 1]);
        assert_eq!(actual, [1., -1., -1., -1., 1., 1., -1., -1., -1.]);
        assert_eq!(actual, ctx.to_host_f32(&split).unwrap());
        assert!(rgb8_video_tensor(&ctx, RgbFrames::Packed(&rgb, 3), 2, 1, 1).is_err());
        assert!(rgb8_video_tensor(&ctx, RgbFrames::Separate(&[]), 1, 1, 1).is_err());
    }

    #[test]
    fn map_order_array_order_and_edit_promotion() {
        let prompt = json!({"text":"scene", "references":{"z":"z","a":"a"}});
        let direct = json!(["d", "c", {"file":"x","role":"edit"}]);
        let mut parsed = collect_prompt_and_direct_refs(prompt.clone(), direct, 5, false).unwrap();
        assert_eq!(order_edit_reference(&mut parsed, true).unwrap(), Some(2));
        assert_eq!(order_edit_reference(&mut parsed, false).unwrap(), Some(0));
        let ids = |p: PromptInput| {
            p.references
                .into_iter()
                .map(|r| r.media.id().to_owned())
                .collect::<Vec<_>>()
        };
        assert_eq!(ids(parsed), ["x", "d", "c", "a", "z"]);
        let named = json!({"b":"b","a":"a"});
        assert_eq!(
            ids(collect_prompt_and_direct_refs(prompt.clone(), named, 4, false).unwrap()),
            ["a", "b", "a", "z"]
        );
        assert!(collect_prompt_and_direct_refs(prompt, Value::Null, 1, false).is_err());
        let edit = json!([{"file":"x","role":"edit"}]);
        assert!(collect_prompt_and_direct_refs(json!({"references":edit}), edit, 2, true).is_err());
    }

    #[test]
    fn staged_image_only_decodes_after_invoke() {
        let mut bad = DeferredStagedMedia::from_wire_value("file", json!("/unknown/path")).unwrap();
        assert!(matches!(
            bad.resolve("file", &StagedInputs::new()),
            Err(ModelError::Schema(
                SchemaError::UnresolvedStagedMedia { .. }
            ))
        ));
        assert!(
            DeferredStagedMedia::from_wire_value("file", json!("data:image/png,abcd")).is_err()
        );
        let mut media = StagedMedia::new("crop").unwrap();
        assert!(decode_staged_image_rgb(&media).is_err());
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("crop.png");
        let png = strassen_media::image::encode_png_rgb(&[1, 2, 3], 1, 1).unwrap();
        std::fs::write(&path, &png).unwrap();
        let mut inputs = StagedInputs::new();
        inputs.insert(cozy_plugin_spec::ResolvedStagedMedia::from_path(
            "crop",
            MediaKind::Image,
            path,
        ));
        media.resolve("crop", MediaKind::Image, &inputs).unwrap();
        assert_eq!(decode_staged_image_rgba(&media).unwrap().2, [1, 2, 3, 255]);
        assert_eq!(
            decode_staged_image_rgb(&media).unwrap(),
            (
                1,
                1,
                vec![1, 2, 3],
                format!("sha256:{}", tensorfs::sha256::hex_digest(&png))
            )
        );
    }
}
