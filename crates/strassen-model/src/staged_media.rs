//! Staged media resolution, digest, edit-reference ordering, video decode, and MP4 output helpers.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use cozy_plugin_spec::{MediaKind, PromptInput, StagedMedia};
use serde_json::{Value, json};
use strassen::prelude::{AuthorError, AuthorResult, EncodedVideoOutput, RationalFps, Request, Video};
use strassen_media::aspect::{
    ResolutionTier, fit_video_canvas, fit_video_canvas_by_area, parse_reduced_aspect_ratio,
};
use strassen_media::async_mux::ThreadedMp4Muxer;
use strassen_media::image::RgbImage;
use strassen_media::mux::DecodedAudioStereoF32;

use crate::weights::WORK_DIR_RESOURCE_KEY;
use crate::{ModelError, Result, media_err};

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
pub(crate) fn parse_sha256_bytes(raw: &str) -> Option<[u8; 32]> {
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

/// Probed source video geometry resolved during VSR prepare.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProbedVideoUpscaleSource {
    pub width: u32,
    pub height: u32,
    pub frame_count: Option<u64>,
    pub canvas: (usize, usize),
    pub is_bypass: bool,
}

/// Parsed `(resolution, aspect_ratio)` and optional probed source metadata for VSR prepare.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VideoUpscalePrepare {
    pub resolution: ResolutionTier,
    pub aspect_ratio: Option<(u32, u32)>,
    pub probed: Option<ProbedVideoUpscaleSource>,
}

fn fit_upscale_canvas(
    w: usize,
    h: usize,
    res: ResolutionTier,
    ar: Option<(u32, u32)>,
    fit_by_area: bool,
) -> strassen_media::Result<((usize, usize), (usize, usize))> {
    if fit_by_area {
        fit_video_canvas_by_area(w, h, res, ar)
    } else {
        fit_video_canvas(w, h, res, ar)
    }
}

/// Parse `(resolution, aspect_ratio)` and probe an optional resolved staged video header + fitted
/// canvas geometry (`fit_by_area = true` preserves total pixel area for SeedVR2).
pub fn probe_video_upscale_prepare(
    model_name: &str,
    video: &StagedMedia,
    resolution_raw: &str,
    default_if_empty: Option<ResolutionTier>,
    aspect_ratio_raw: Option<&str>,
    fit_by_area: bool,
) -> Result<VideoUpscalePrepare> {
    let resolution = if resolution_raw.trim().is_empty() && default_if_empty.is_some() {
        default_if_empty.unwrap()
    } else {
        ResolutionTier::parse(resolution_raw).ok_or_else(|| {
            ModelError::InvalidInput(format!(
                "unsupported {model_name} `resolution` {resolution_raw:?} (expected `1080p`, `1440p`, or `2160p`)"
            ))
        })?
    };
    let aspect_ratio = aspect_ratio_raw
        .map(|ar| {
            parse_reduced_aspect_ratio(ar, 0.25, 4.0)
                .map_err(|e| ModelError::InvalidInput(format!("invalid {model_name} `aspect_ratio`: {e}")))
        })
        .transpose()?
        .flatten();
    let probed = video
        .resolved()
        .and_then(|r| r.path())
        .and_then(|p| strassen_media::mux::Mp4Reader::probe(p).ok())
        .filter(|p| p.width > 0 && p.height > 0)
        .and_then(|p| {
            let (fitted, canvas) =
                fit_upscale_canvas(p.width as usize, p.height as usize, resolution, aspect_ratio, fit_by_area).ok()?;
            let frame_count = p.frame_count.filter(|&n| n > 0).or_else(|| {
                let (dur, fps) = (p.duration_secs.filter(|d| d.is_finite() && *d > 0.0)?, p.fps());
                (fps.is_finite() && fps > 0.0).then(|| (dur * fps).round().max(1.0) as u64)
            });
            let is_bypass = fitted.0 <= p.width as usize && fitted.1 <= p.height as usize && canvas == fitted;
            Some(ProbedVideoUpscaleSource { width: p.width, height: p.height, frame_count, canvas, is_bypass })
        });
    Ok(VideoUpscalePrepare { resolution, aspect_ratio, probed })
}

/// What [`run_streaming_video_mp4`] has to know of the source. The model reads its frames itself, all at once or as it gets to them:
/// a minute at 1080p is 9 GB.
pub struct VideoUpscaleSource<'a> {
    pub width: usize,
    pub height: usize,
    pub fps: f64,
    pub fps_rational: Option<(u32, u32)>,
    /// `None` where nobody knows how long the picture is. Its sound isn't cut then.
    pub frames: Option<usize>,
    pub audio: Option<&'a DecodedAudioStereoF32>,
}

/// Configuration for [`run_streaming_video_mp4`].
pub struct VideoUpscaleMuxConfig<'a> {
    pub model_name: &'a str,
    pub resolution: ResolutionTier,
    pub aspect_ratio: Option<(u32, u32)>,
    pub fit_by_area: bool,
    pub allow_bypass: bool,
    pub mux_queue_frames: usize,
    pub seed: u64,
}

/// Round odd frame dimensions up to even H.264 `yuv420p`-safe dimensions and symmetrically pad
/// `frame_data` when needed (used on the re-encode fallback path for odd-dimension non-MP4 inputs).
pub fn pad_odd_bypass_rgb8(
    frame_data: Vec<u8>,
    src_w: usize,
    src_h: usize,
    dst_w: u32,
    dst_h: u32,
) -> AuthorResult<Vec<u8>> {
    if src_w == dst_w as usize && src_h == dst_h as usize {
        return Ok(frame_data);
    }
    strassen_media::resize::pad_rgb8(
        &frame_data,
        (src_w as u32, src_h as u32),
        (dst_w, dst_h),
        (0, 0),
        strassen_media::resize::PadMode::Symmetric,
    )
    .map_err(media_err)
}

/// Run an overlapped [`ThreadedMp4Muxer`] fed via `push_frame`, finalize the MP4 (recording `video.frame0`/`video.frame_last` taps
/// when active), and emit [`Video`].
pub async fn run_streaming_video_mp4<'r, F>(
    req: &mut Request<'r>,
    source: VideoUpscaleSource<'_>,
    cfg: VideoUpscaleMuxConfig<'_>,
    produce: F,
) -> AuthorResult<Video>
where
    F: AsyncFnOnce(
        &mut Request<'r>,
        &mut dyn FnMut(RgbImage) -> AuthorResult<()>,
    ) -> AuthorResult<BTreeMap<String, Value>>,
{
    let (src_w, src_h) = (source.width, source.height);
    let (fitted, canvas) =
        fit_upscale_canvas(src_w, src_h, cfg.resolution, cfg.aspect_ratio, cfg.fit_by_area)
            .map_err(media_err)?;
    let is_bypass = cfg.allow_bypass && fitted.0 <= src_w && fitted.1 <= src_h && canvas == fitted;
    let (out_w, out_h) = if is_bypass {
        // Re-encode fallback for non-MP4 bypass inputs (e.g. odd-dimension WebM/MOV): round odd
        // dimensions up to even so H.264 yuv420p mux validation never crashes (`cr-711`).
        ((src_w + (src_w & 1)) as u32, (src_h + (src_h & 1)) as u32)
    } else {
        (canvas.0 as u32, canvas.1 as u32)
    };

    let mp4_path = resolve_work_dir(req)?.join(format!("{}_out.mp4", cfg.model_name));
    let mut muxer = ThreadedMp4Muxer::start(
        &mp4_path,
        out_w,
        out_h,
        source.fps,
        source.fps_rational,
        source.frames.unwrap_or(usize::MAX),
        source.audio,
        cfg.mux_queue_frames,
    )
    .map_err(media_err)?;
    let (has_audio, exact_fps, taps_enabled) = (muxer.has_audio(), muxer.exact_fps(), req.tap_enabled());
    let (mut pushed, mut first_tap, mut last_tap) = (0u32, None, None);
    let mut push_frame = |frame: RgbImage| -> AuthorResult<()> {
        let (fw, fh) = (frame.width, frame.height);
        let packed = pad_odd_bypass_rgb8(frame.data, fw, fh, out_w, out_h)?;
        if taps_enabled {
            if pushed == 0 {
                first_tap = Some((out_w as usize, out_h as usize, packed.clone()));
            }
            last_tap = Some((out_w as usize, out_h as usize, packed.clone()));
        }
        muxer.push_rgb8_frame(packed).map_err(media_err)?;
        pushed += 1;
        Ok(())
    };
    let mut extra_meta = produce(req, &mut push_frame).await?;
    drop(push_frame);

    req.check_cancelled()?;
    req.stage("muxing");
    let mp4_bytes = muxer.finish_bytes().map_err(media_err)?;
    req.progress(1, 1, "");
    for (tag, idx, tap) in [
        ("video.frame0", 0usize, first_tap),
        ("video.frame_last", (pushed as usize).saturating_sub(1), last_tap),
    ] {
        if let Some((w, h, rgb)) = tap {
            let vals: Vec<f32> = rgb.iter().map(|&b| f32::from(b) / 255.0).collect();
            req.tap_host_f32(tag, Some(idx), vec![h, w, 3], &vals);
        }
    }
    extra_meta.entry("resolution".into()).or_insert_with(|| json!(cfg.resolution.as_str()));
    emit_mp4_video(req, mp4_bytes, out_w, out_h, pushed, exact_fps, source.fps_rational, has_audio, cfg.seed, extra_meta)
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

        // Shared VSR prepare probes real MP4 dimensions, frame count, and bypass status.
        let mut media = StagedMedia::new("vid0").unwrap();
        let mut inputs = StagedInputs::new();
        inputs.insert(cozy_plugin_spec::ResolvedStagedMedia::from_path(
            "vid0",
            MediaKind::Video,
            clip,
        ));
        media.resolve("vid0", MediaKind::Video, &inputs).unwrap();
        let prep = probe_video_upscale_prepare(
            "test-vsr",
            &media,
            "",
            Some(ResolutionTier::R1080p),
            Some("21:9"),
            false,
        )
        .unwrap();
        assert_eq!(prep.resolution, ResolutionTier::R1080p);
        assert_eq!(prep.aspect_ratio, Some((7, 3)));
        let p = prep.probed.expect("probed real MP4");
        assert_eq!((p.width, p.height, p.frame_count, p.is_bypass), (32, 32, Some(12), false));
        assert_eq!(p.canvas, (1920, 822));
        let prep_area = probe_video_upscale_prepare(
            "test-vsr",
            &media,
            "1080p",
            None,
            Some("21:9"),
            true,
        )
        .unwrap();
        assert_eq!(prep_area.probed.expect("probed area").canvas, (2200, 942));
        assert!(probe_video_upscale_prepare("test-vsr", &media, "bogus", None, None, false).is_err());
    }
}
