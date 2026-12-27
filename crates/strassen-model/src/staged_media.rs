//! Staged media resolution, digest, edit-reference ordering, video decode, and MP4 output helpers.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use cozy_plugin_spec::{MediaKind, PromptInput, StagedMedia};
use serde_json::{Value, json};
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

/// Probe a staged video file's header metadata and exact resampled frame count at `target_fps`
/// without decoding any video frames.
pub fn probe_video_resampled_frame_count(
    path: &Path,
    target_fps: u32,
) -> AuthorResult<(strassen_media::mux::Mp4Probe, usize)> {
    let (probe, times) = strassen_media::mux::Mp4Reader::probe_frame_times(path).map_err(|e| {
        AuthorError::Strassen(strassen::Error::Config(format!(
            "failed to probe video {}: {e}",
            path.display()
        )))
    })?;
    if probe.width == 0
        || probe.height == 0
        || !probe.fps().is_finite()
        || probe.fps() <= 0.0
        || times.is_empty()
    {
        return Err(AuthorError::Strassen(strassen::Error::Config(format!(
            "video {} has invalid dimensions/fps or 0 frames",
            path.display()
        ))));
    }
    let resampled = strassen_media::fit::resample_frame_count_at_fps(
        times.len(),
        probe.fps(),
        target_fps,
    )
    .ok_or_else(|| {
        AuthorError::Strassen(strassen::Error::Config(format!(
            "video {} could not be resampled to {target_fps} fps",
            path.display()
        )))
    })?;
    Ok((probe, resampled))
}

/// Decode a bounded `[from_s ..)` range of up to `max_frames` frames from a video file resampled
/// to `target_fps`, fitted to `resolve_dst_size(src_w, src_h)`, with optional stereo audio.
#[allow(clippy::too_many_arguments)]
pub fn decode_video_range_resampled_rgb8(
    path: &Path,
    target_fps: u32,
    from_s: f64,
    max_frames: usize,
    audio_sample_rate: Option<u32>,
    fit: strassen_media::fit::FrameFit,
    resolve_dst_size: impl FnOnce(u32, u32) -> AuthorResult<(u32, u32)>,
) -> AuthorResult<strassen_media::video::DecodedResampledVideo> {
    if max_frames == 0 {
        return Err(AuthorError::InvalidOp {
            op: "strassen_model::decode_video_range_resampled_rgb8".into(),
            detail: format!("max_frames must be positive for {}", path.display()),
        });
    }
    enum SizeErr {
        Media(strassen_media::MediaError),
        Author(AuthorError),
    }
    impl From<strassen_media::MediaError> for SizeErr {
        fn from(e: strassen_media::MediaError) -> Self {
            Self::Media(e)
        }
    }
    strassen_media::video::decode_video_file_resampled_rgb8(
        path,
        target_fps,
        from_s,
        max_frames,
        audio_sample_rate,
        fit,
        |w, h| resolve_dst_size(w, h).map_err(SizeErr::Author),
    )
    .map_err(|e| match e {
        SizeErr::Author(err) => err,
        SizeErr::Media(err) => AuthorError::Strassen(strassen::Error::Config(format!(
            "failed to decode video {}: {err}",
            path.display()
        ))),
    })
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
    req.host_resource::<PathBuf>(WORK_DIR_RESOURCE_KEY)
        .map(|dir| (*dir).clone())
        .ok_or_else(|| AuthorError::InvalidOp {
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
    fn bounded_video_probe_and_range_decode_enforce_max_frames() {
        let dir = tempfile::tempdir().unwrap();
        let clip = dir.path().join("clip.mp4");
        assert!(matches!(
            decode_video_range_resampled_rgb8(
                &clip,
                24,
                0.0,
                0,
                None,
                strassen_media::fit::FrameFit::Cover,
                |w, h| Ok((w, h)),
            ),
            Err(AuthorError::InvalidOp { .. })
        ));
        if !strassen_media::mux::ffmpeg_available() {
            return;
        }
        let cfg = strassen_media::mux::Mp4StreamWriterConfig::new(&clip, 32, 32)
            .with_fps(24)
            .with_preset("ultrafast");
        let frames = vec![96u8; 12 * 32 * 32 * 3];
        let _ = strassen_media::mux::mux_rgb8_mp4_bytes(cfg, &frames, 12, None, true).unwrap();

        let (probe, resampled) = probe_video_resampled_frame_count(&clip, 24).unwrap();
        assert_eq!((probe.width, probe.height, resampled), (32, 32, 12));

        let one = decode_video_range_resampled_rgb8(
            &clip,
            24,
            0.0,
            1,
            None,
            strassen_media::fit::FrameFit::Cover,
            |_, _| Ok((16, 16)),
        )
        .unwrap();
        assert_eq!((one.width, one.height, one.num_frames, one.rgb_frames.len()), (16, 16, 1, 16 * 16 * 3));
    }
}
