//! Staged media resolution, video request validation helpers, and stable prompt/reference ordering.
use cozy_plugin_spec::{MediaKind, PromptInput, PromptReference, StagedMedia};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use strassen::SmArch;
use strassen::adapter::{
    AttentionBackend, AttentionPolicy, InferenceProfile, ModelWorkload, SparseAttentionSchedule,
};
use strassen::prelude::{AuthorError, AuthorResult, EncodedVideoOutput, RationalFps, Request, Video};

use crate::{ModelError, Result, WORK_DIR_RESOURCE_KEY};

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

/// Takes each Character's body sheet out of `prompt` where it follows that Character's face sheet, for a model that gets the two as one
/// picture (`strassen_media::character_picture`): it draws a person once for each picture (cm-016). Gives the body sheet of each reference
/// that's left, in their order. The prompt's `<imageN>` tags follow; other words, such as "picture 3", stay.
pub fn join_character_sheets(prompt: &mut PromptInput) -> Vec<Option<StagedMedia>> {
    let whose = |r: &PromptReference, which: &str| r.character_sheet.as_ref().filter(|s| s.sheet == which).map(|s| s.character_id.clone());
    let (mut kept, mut bodies, mut number) = (Vec::<PromptReference>::new(), Vec::<Option<StagedMedia>>::new(), vec![]);
    for reference in std::mem::take(&mut prompt.references) {
        let body = whose(&reference, "body");
        match (kept.last(), bodies.last_mut()) {
            (Some(face), Some(slot)) if slot.is_none() && body.is_some() && body == whose(face, "face") => *slot = Some(reference.media),
            _ => {
                kept.push(reference);
                bodies.push(None);
            }
        }
        number.push(kept.len());
    }
    if kept.len() < number.len() {
        let tags = angle_ref_tags(&prompt.text);
        prompt.text = renumber_angle_ref_tags(&prompt.text, &tags, |n| number.get(n - 1).copied().unwrap_or(n));
    }
    prompt.references = kept;
    bodies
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

/// Where each `<imageN>` tag in `prompt` begins and ends, and its number.
fn angle_ref_tags(prompt: &str) -> Vec<(usize, usize, usize)> {
    let (mut tags, mut cursor) = (Vec::new(), 0usize);
    while let Some(rel_open) = prompt[cursor..].find('<') {
        let open = cursor + rel_open;
        let Some(rel_close) = prompt[open + 1..].find('>') else {
            break;
        };
        let close = open + 1 + rel_close;
        if let Some((_, _, n)) = parse_angle_ref_parts(&prompt[open + 1..close]) {
            tags.push((open, close + 1, n));
            cursor = close + 1;
        } else {
            cursor = open + 1;
        }
    }
    tags
}

fn renumber_angle_ref_tags(prompt: &str, tags: &[(usize, usize, usize)], number: impl Fn(usize) -> usize) -> String {
    let (mut out, mut last) = (String::with_capacity(prompt.len() + tags.len()), 0usize);
    for &(start, end, n) in tags {
        out.push_str(&prompt[last..start]);
        out.push_str(&format!("<image{}>", number(n)));
        last = end;
    }
    out.push_str(&prompt[last..]);
    out
}

/// Shift `<imageN>` tags by `+1` when an explicit source image is prepended as `<image1>`.
pub fn shift_angle_ref_labels(prompt: &str, extra_refs: usize) -> String {
    let tags = angle_ref_tags(prompt);
    if extra_refs == 0 || tags.iter().any(|&(_, _, n)| n > extra_refs) {
        return prompt.to_owned();
    }
    renumber_angle_ref_tags(prompt, &tags, |n| n + 1)
}

/// Parse an optional `[width, height]` integer canvas override pair, refusing non-positive or
/// non-2-element arrays.
pub fn parse_positive_canvas_pair(canvas: &[i64]) -> Result<Option<(u32, u32)>> {
    if canvas.is_empty() {
        return Ok(None);
    }
    if canvas.len() != 2 || canvas[0] <= 0 || canvas[1] <= 0 {
        return Err(ModelError::InvalidInput(format!(
            "`canvas` must be `[width, height]` with positive integers, got {canvas:?}"
        )));
    }
    let w = u32::try_from(canvas[0])
        .map_err(|_| ModelError::InvalidInput(format!("`canvas` width {} out of range", canvas[0])))?;
    let h = u32::try_from(canvas[1])
        .map_err(|_| ModelError::InvalidInput(format!("`canvas` height {} out of range", canvas[1])))?;
    Ok(Some((w, h)))
}

/// Map standard Cozy quality preset strings (`full` / `standard` / `fast`) to [`InferenceProfile`], whose own `Fast` is `standard`.
pub fn parse_quality_profile(model: &str, quality: &str) -> Result<InferenceProfile> {
    match quality.trim().to_ascii_lowercase().as_str() {
        "" | "standard" => Ok(InferenceProfile::Fast),
        "full" => Ok(InferenceProfile::Quality),
        "fast" => Ok(InferenceProfile::Aggressive),
        other => Err(ModelError::InvalidInput(format!(
            "{model} `quality` must be full|standard|fast, got {other:?}"
        ))),
    }
}

/// Validate a finite half-open time range `[start_s, end_s)` with `0 <= start_s < end_s`.
pub fn validate_time_range(label: &str, start_s: f64, end_s: f64) -> Result<()> {
    if !start_s.is_finite() || !end_s.is_finite() || start_s < 0.0 || end_s <= start_s {
        return Err(ModelError::InvalidInput(format!(
            "`{label}` bounds [{start_s}, {end_s}] must be finite with 0 <= start_s < end_s"
        )));
    }
    Ok(())
}

/// Resolve an [`AttentionPolicy`] from a caller-supplied [`SparseAttentionSchedule`] for
/// `(profile, arch)` and apply an optional explicit backend override validated against `arch`.
pub fn resolve_sparse_attention_policy_with_override(
    schedule: SparseAttentionSchedule,
    profile: InferenceProfile,
    arch: SmArch,
    override_backend: Option<AttentionBackend>,
) -> strassen::Result<AttentionPolicy> {
    let base = AttentionPolicy::from_sparse_schedule(schedule, profile, arch);
    match override_backend {
        Some(backend) => base.with_validated_backend(backend, arch),
        None => Ok(base),
    }
}

/// Resolve an [`AttentionPolicy`] from `(workload, profile, arch)` and apply an optional explicit
/// backend override validated against `arch`.
pub fn resolve_attention_policy_with_override(
    workload: ModelWorkload,
    profile: InferenceProfile,
    arch: SmArch,
    override_backend: Option<AttentionBackend>,
) -> strassen::Result<AttentionPolicy> {
    let base = AttentionPolicy::from_table(workload, profile, arch);
    match override_backend {
        Some(backend) => base.with_validated_backend(backend, arch),
        None => Ok(base),
    }
}

/// Declarative per-modality and total reference limits for multimodal video/image models.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MultimodalRefLimits {
    pub max_images: usize,
    pub max_videos: usize,
    pub max_audios: usize,
    pub max_total: usize,
    pub require_visual_with_audio: bool,
}

impl MultimodalRefLimits {
    /// Validate `(images, videos, audios)` reference counts against these limits.
    pub fn validate(&self, model: &str, images: usize, videos: usize, audios: usize) -> Result<()> {
        let total = images + videos + audios;
        if images > self.max_images {
            return Err(ModelError::InvalidInput(format!(
                "{model} accepts at most {} image references, got {images}",
                self.max_images
            )));
        }
        if videos > self.max_videos {
            return Err(ModelError::InvalidInput(format!(
                "{model} accepts at most {} video references, got {videos}",
                self.max_videos
            )));
        }
        if audios > self.max_audios {
            return Err(ModelError::InvalidInput(format!(
                "{model} accepts at most {} audio references, got {audios}",
                self.max_audios
            )));
        }
        if !(1..=self.max_total).contains(&total) {
            return Err(ModelError::InvalidInput(format!(
                "{model} needs 1..={} references, got {total}",
                self.max_total
            )));
        }
        if self.require_visual_with_audio && audios == total {
            return Err(ModelError::InvalidInput(format!(
                "audio-only {model} requests are refused: an audio reference must be paired with at least one image or video reference"
            )));
        }
        Ok(())
    }
}

/// Decode all RGB8 frames and optional stereo audio from a resolved video [`StagedMedia`].
///
/// When `audio_sample_rate` is `None`, selects an AAC-compatible rate matching the source stream
/// (or `48_000` Hz fallback).
pub fn decode_staged_video_rgb8(
    media: &StagedMedia,
    audio_sample_rate: Option<u32>,
) -> AuthorResult<strassen_media::video::DecodedRgb8Video> {
    let path = media
        .resolved()
        .and_then(|r| r.path())
        .ok_or_else(|| AuthorError::InvalidOp {
            op: "strassen_model::decode_staged_video_rgb8".into(),
            detail: format!("staged video `{}` has no resolved file path", media.id()),
        })?;
    strassen_media::video::decode_video_file_rgb8_with_audio(path, audio_sample_rate).map_err(
        |e| {
            AuthorError::Strassen(strassen::Error::Config(format!(
                "failed to decode staged video {}: {e}",
                path.display()
            )))
        },
    )
}

/// The call's own folder, which goes with the call. Only a call with no media in or out has none.
pub fn resolve_work_dir(req: &Request<'_>) -> AuthorResult<PathBuf> {
    req.host_resource::<PathBuf>(WORK_DIR_RESOURCE_KEY).map(|dir| (*dir).clone()).ok_or_else(|| AuthorError::InvalidOp {
        op: "resolve_work_dir".into(),
        detail: "this call has no folder of its own".into(),
    })
}

/// Build standard [`EncodedVideoOutput`] (`RationalFps`, `video_meta`, `output_meta`) and emit
/// via `req`.
#[allow(clippy::too_many_arguments)]
pub fn emit_mp4_video(
    req: &mut Request<'_>,
    bytes: Vec<u8>,
    width: u32,
    height: u32,
    frame_count: u32,
    fps: f64,
    fps_rational: Option<(u32, u32)>,
    has_audio: bool,
    seed: u64,
    extra_output_meta: BTreeMap<String, Value>,
) -> AuthorResult<Video> {
    let rat_fps = match fps_rational {
        Some((num, den)) if num > 0 && den > 0 => RationalFps::new(num, den),
        _ => {
            let rounded = if fps.is_finite() && fps > 0.0 {
                fps.round().clamp(1.0, 240.0) as u32
            } else {
                24
            };
            RationalFps::new(rounded, 1)
        }
    };
    let video_meta = BTreeMap::from([
        ("has_audio".into(), json!(has_audio)),
        ("num_frames".into(), json!(frame_count)),
        ("fps".into(), json!(fps)),
        ("seed".into(), json!(seed)),
    ]);
    let mut output_meta = BTreeMap::from([
        ("width".into(), json!(width)),
        ("height".into(), json!(height)),
        ("num_frames".into(), json!(frame_count)),
        ("frame_count".into(), json!(frame_count)),
        ("fps".into(), json!(fps)),
        ("seed".into(), json!(seed)),
    ]);
    output_meta.extend(extra_output_meta);
    req.emit_encoded_video(EncodedVideoOutput {
        bytes,
        media_type: "video/mp4".into(),
        width,
        height,
        fps: rat_fps,
        frame_count,
        has_audio,
        video_meta,
        output_meta,
        model_override: None,
        sidecars: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use cozy_plugin_spec::StagedInputs;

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

    #[test]
    fn video_request_validation_helpers() {
        assert_eq!(parse_positive_canvas_pair(&[]).unwrap(), None);
        assert_eq!(parse_positive_canvas_pair(&[1344, 768]).unwrap(), Some((1344, 768)));
        assert!(parse_positive_canvas_pair(&[0, 768]).is_err());
        assert!(parse_positive_canvas_pair(&[1344]).is_err());

        assert_eq!(parse_quality_profile("h3", "").unwrap(), InferenceProfile::Fast);
        assert_eq!(parse_quality_profile("h3", "full").unwrap(), InferenceProfile::Quality);
        assert_eq!(parse_quality_profile("h3", "fast").unwrap(), InferenceProfile::Aggressive);
        assert!(parse_quality_profile("h3", "ultra").is_err());

        assert!(validate_time_range("retake", 1.0, 5.0).is_ok());
        assert!(validate_time_range("retake", 5.0, 5.0).is_err());
        assert!(validate_time_range("retake", -0.5, 2.0).is_err());

        let lim = MultimodalRefLimits {
            max_images: 9,
            max_videos: 3,
            max_audios: 3,
            max_total: 12,
            require_visual_with_audio: true,
        };
        assert!(lim.validate("H3", 1, 0, 1).is_ok());
        assert!(lim.validate("H3", 0, 0, 1).is_err());
        assert!(lim.validate("H3", 0, 0, 0).is_err());
        assert!(lim.validate("H3", 10, 0, 0).is_err());
    }
}
