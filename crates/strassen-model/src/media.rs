//! Staged image resolution and stable prompt/reference ordering.
use cozy_plugin_spec::{MediaKind, PromptInput, StagedMedia};
use std::path::Path;

use crate::{ModelError, Result};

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
    use cozy_plugin_spec::StagedInputs;
    use serde_json::json;

    #[test]
    fn order_edit_reference_promotes_sole_edit_and_rejects_multiple() {
        let mut parsed = PromptInput::from_wire_value(
            "prompt",
            json!({"text":"scene", "references":["d", "c", {"file":"x","role":"edit"}]}),
        )
        .unwrap();
        assert_eq!(order_edit_reference(&mut parsed, true).unwrap(), Some(2));
        assert_eq!(order_edit_reference(&mut parsed, false).unwrap(), Some(0));
        let ids: Vec<_> = parsed
            .references
            .into_iter()
            .map(|r| r.media.id().to_owned())
            .collect();
        assert_eq!(ids, ["x", "d", "c"]);

        let mut dup = PromptInput::from_wire_value(
            "prompt",
            json!({"references":[{"file":"a","role":"edit"},{"file":"b","role":"edit"}]}),
        )
        .unwrap();
        assert!(order_edit_reference(&mut dup, true).is_err());
    }

    #[test]
    fn staged_image_path_and_digest_require_resolution() {
        let mut media = StagedMedia::new("crop").unwrap();
        assert!(staged_image_path(&media).is_err());
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("crop.png");
        let png = strassen_media::image::encode_png_rgb(&[1, 2, 3], 1, 1).unwrap();
        std::fs::write(&path, &png).unwrap();
        let mut inputs = StagedInputs::new();
        inputs.insert(cozy_plugin_spec::ResolvedStagedMedia::from_path(
            "crop",
            MediaKind::Image,
            path.clone(),
        ));
        media.resolve("crop", MediaKind::Image, &inputs).unwrap();
        assert_eq!(staged_image_path(&media).unwrap(), path.as_path());
        assert_eq!(
            staged_media_digest(&media),
            format!("sha256:{}", tensorfs::sha256::hex_digest(&png))
        );
    }
}
