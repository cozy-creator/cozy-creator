//! Shared image and MP4 emission. RunCtx owns byte limits and spool metadata.
use cozy_plugin_spec::{ImageArtifact, ImageFormat, ModelOutput};
use std::path::Path;
use strassen_media::image::{self, ImageOutputFormat};
use strassen_media::mux::{Mp4AudioConfig, Mp4StreamWriter, Mp4StreamWriterConfig};

use crate::{ModelError, Result, RunCtx};

fn format_for(format: ImageFormat) -> Result<ImageOutputFormat> {
    match format {
        ImageFormat::Png => Ok(ImageOutputFormat::Png),
        ImageFormat::Webp => Ok(ImageOutputFormat::Webp),
        ImageFormat::Jpeg => Err(ModelError::InvalidInput(
            "expected PNG or lossless WebP".into(),
        )),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ImageTaps {
    First,
    Every,
}

fn tap_image(
    ctx: &mut RunCtx<'_>,
    pixels: &[u8],
    w: u32,
    h: u32,
    channels: usize,
    taps: ImageTaps,
) {
    if ctx.tap_enabled() && (taps == ImageTaps::Every || ctx.emitted_images().len() == 1) {
        let values: Vec<_> = pixels.iter().map(|&b| f32::from(b) / 255.).collect();
        let shape = vec![h as usize, w as usize, channels];
        ctx.tap_f32("image", None, shape, &values);
        let rgb = if channels == 4 {
            image::rgba8_to_rgb8(pixels)
        } else {
            pixels.to_owned()
        };
        ctx.tap_recorder_mut().set_decoded_rgb(rgb);
    }
}

pub fn emit_rgb8_image(
    ctx: &mut RunCtx<'_>,
    rgb: &[u8],
    width: u32,
    height: u32,
    format: ImageFormat,
    seed: Option<u64>,
    prompt: Option<String>,
) -> Result<ImageArtifact> {
    emit_rgb8_image_with_taps(ctx, rgb, width, height, format, seed, prompt, ImageTaps::First)
}

#[allow(clippy::too_many_arguments)]
pub fn emit_rgb8_image_with_taps(
    ctx: &mut RunCtx<'_>,
    rgb: &[u8],
    width: u32,
    height: u32,
    format: ImageFormat,
    seed: Option<u64>,
    prompt: Option<String>,
    taps: ImageTaps,
) -> Result<ImageArtifact> {
    if ctx.is_cancelled() {
        return Err(ModelError::Cancelled);
    }
    let bytes = image::encode_image_rgb(rgb, width, height, format_for(format)?)?;
    let artifact = ctx.emit_image(bytes, format, width, height, seed, prompt)?;
    tap_image(ctx, rgb, width, height, 3, taps);
    Ok(artifact)
}

/// Set keep_alpha to force RGBA even for an entirely opaque PNG matte.
#[allow(clippy::too_many_arguments)]
pub fn emit_rgba8_image(
    ctx: &mut RunCtx<'_>,
    rgba: &[u8],
    width: u32,
    height: u32,
    format: ImageFormat,
    seed: Option<u64>,
    prompt: Option<String>,
    keep_alpha: bool,
) -> Result<ImageArtifact> {
    emit_rgba8_image_with_taps(
        ctx,
        rgba,
        width,
        height,
        format,
        seed,
        prompt,
        keep_alpha,
        ImageTaps::First,
    )
}

/// Every preserves per-image taps and the final decoded RGB buffer across batches.
#[allow(clippy::too_many_arguments)]
pub fn emit_rgba8_image_with_taps(
    ctx: &mut RunCtx<'_>,
    rgba: &[u8],
    width: u32,
    height: u32,
    format: ImageFormat,
    seed: Option<u64>,
    prompt: Option<String>,
    keep_alpha: bool,
    taps: ImageTaps,
) -> Result<ImageArtifact> {
    if ctx.is_cancelled() {
        return Err(ModelError::Cancelled);
    }
    let bytes = if keep_alpha && format == ImageFormat::Png {
        image::encode_png_rgba(rgba, width, height)?
    } else {
        image::encode_image_rgba(rgba, width, height, format_for(format)?)?
    };
    let artifact = ctx.emit_image(bytes, format, width, height, seed, prompt)?;
    tap_image(ctx, rgba, width, height, 4, taps);
    Ok(artifact)
}

/// Always own a private child, never remove the caller's work directory.
pub struct WorkDirGuard(tempfile::TempDir);

impl WorkDirGuard {
    pub fn new(parent: Option<&Path>) -> Result<Self> {
        let dir = match parent {
            Some(path) => tempfile::tempdir_in(path),
            None => tempfile::tempdir(),
        }
        .map_err(io_error)?;
        Ok(Self(dir))
    }

    pub fn path(&self) -> &Path {
        self.0.path()
    }
}

fn io_error(e: std::io::Error) -> ModelError {
    ModelError::Execution(format!("media output: {e}"))
}

/// A muxed stream carries the actual clock used by ffmpeg to publication.
pub struct MuxedVideo {
    bytes: Vec<u8>,
    width: u32,
    height: u32,
    fps: f64,
    frame_count: u32,
    audio_rate: Option<u32>,
}

pub fn mux_rgb8_mp4(
    parent: Option<&Path>,
    width: u32,
    height: u32,
    fps: (u32, u32),
    rgb: &[u8],
    stereo: Option<(u32, &[f32], &[f32])>,
) -> Result<MuxedVideo> {
    let size = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(3))
        .filter(|&n| n > 0)
        .ok_or_else(|| ModelError::InvalidInput("invalid frame size".into()))?;
    if rgb.is_empty() || !rgb.len().is_multiple_of(size) || fps.0 == 0 || fps.1 == 0 {
        return Err(ModelError::InvalidInput(
            "invalid RGB8 frames or frame rate".into(),
        ));
    }
    let frame_count = u32::try_from(rgb.len() / size)
        .map_err(|_| ModelError::InvalidInput("too many frames".into()))?;
    let dir = WorkDirGuard::new(parent)?;
    let audio_rate = stereo.map(|(hz, _, _)| hz);
    let config = Mp4StreamWriterConfig::new(dir.path().join("video.mp4"), width, height)
        .with_fps_rational(fps.0, fps.1)
        .with_audio(audio_rate.map(|sample_rate| Mp4AudioConfig {
            sample_rate,
            ..Default::default()
        }));
    let bytes = mux_frames(config, frame_count, rgb, stereo.map(|(_, l, r)| (l, r)))?;
    Ok(MuxedVideo {
        bytes,
        width,
        height,
        fps: f64::from(fps.0) / f64::from(fps.1),
        frame_count,
        audio_rate,
    })
}

pub fn finalize_video_output(
    ctx: &mut RunCtx<'_>,
    video: MuxedVideo,
    seed: Option<u64>,
    prompt: Option<String>,
) -> Result<ModelOutput> {
    if ctx.is_cancelled() {
        return Err(ModelError::Cancelled);
    }
    let artifact = ctx.emit_video(
        video.bytes,
        "video/mp4",
        video.width,
        video.height,
        video.fps,
        video.frame_count,
        video.audio_rate.is_some(),
        seed,
        prompt.clone(),
    )?;
    let meta = ctx.run_meta_mut();
    meta.width = video.width;
    meta.height = video.height;
    meta.audio_sample_rate = video.audio_rate.unwrap_or_default();
    if let Some(s) = seed {
        meta.seed = s;
    }
    if let Some(p) = prompt {
        meta.prompt = p;
    }
    Ok(ModelOutput::Video(artifact))
}

/// Encode a packed RGB8 clip with its exact model clock and optional stereo samples.
pub fn mux_frames(
    config: Mp4StreamWriterConfig,
    frame_count: u32,
    rgb: &[u8],
    stereo: Option<(&[f32], &[f32])>,
) -> Result<Vec<u8>> {
    let has_audio = config.audio.is_some();
    let mut mux = Mp4StreamWriter::start(config)?;
    mux.push_rgb8_chunk(rgb, frame_count as usize)?;
    if let Some((left, right)) = stereo {
        mux.push_audio_stereo_f32(left, right)?;
    }
    let summary = mux.finish()?;
    if summary.frames_written != frame_count as usize || summary.has_audio != has_audio {
        return Err(ModelError::Execution("incomplete MP4 stream".into()));
    }

    std::fs::read(summary.output_path).map_err(io_error)
}

pub fn fast_mp4_config(
    mp4_path: &Path,
    width: u32,
    height: u32,
    fps_rational: (u32, u32),
    audio_sample_rate: Option<u32>,
) -> Mp4StreamWriterConfig {
    let (fps_num, fps_den) = fps_rational;
    let mut cfg = Mp4StreamWriterConfig::new(mp4_path, width, height).with_preset("ultrafast");
    cfg = if fps_den <= 1 {
        cfg.with_fps(fps_num.max(1))
    } else {
        cfg.with_fps_rational(fps_num.max(1), fps_den)
    };
    cfg.audio = audio_sample_rate.map(|sr| Mp4AudioConfig {
        sample_rate: sr,
        channels: 2,
        bitrate_kbps: 192,
    });
    cfg
}

#[derive(Clone, Copy)]
pub enum FrameCountField {
    NumFrames,
    FrameCount,
}

/// Publish an already muxed video through the same output byte limit used by other models.
#[allow(clippy::too_many_arguments)]
pub fn emit_mp4(
    ctx: &mut RunCtx<'_>,
    bytes: Vec<u8>,
    width: u32,
    height: u32,
    frame_count: u32,
    fps: f64,
    has_audio: bool,
    sample_rate: u32,
    seed: u64,
    prompt: String,
    peak_vram_bytes: u64,
    field: FrameCountField,
) -> Result<ModelOutput> {
    use serde_json::json;
    let video = MuxedVideo {
        bytes,
        width,
        height,
        fps,
        frame_count,
        audio_rate: has_audio.then_some(sample_rate),
    };
    let out = finalize_video_output(ctx, video, Some(seed), Some(prompt))?;
    let meta = ctx.run_meta_mut();
    // Some silent runs retain the model's nominal sample rate for downstream callers.
    meta.audio_sample_rate = sample_rate;
    meta.peak_vram_bytes = peak_vram_bytes;
    for (key, value) in [
        ("fps", json!(fps)),
        ("seed", json!(seed)),
        ("has_audio", json!(has_audio)),
    ] {
        meta.video_fields.insert(key.into(), value.clone());
        meta.extra_doc_fields.insert(key.into(), value);
    }
    meta.video_fields
        .insert("num_frames".into(), json!(frame_count));
    meta.video_fields
        .insert("audio_sample_rate".into(), json!(sample_rate));
    let count_key = match field {
        FrameCountField::NumFrames => "num_frames",
        FrameCountField::FrameCount => {
            meta.extra_doc_fields
                .insert("audio_sample_rate".into(), json!(sample_rate));
            "frame_count"
        }
    };
    meta.extra_doc_fields
        .insert(count_key.into(), json!(frame_count));
    meta.extra_doc_fields.insert("width".into(), json!(width));
    meta.extra_doc_fields.insert("height".into(), json!(height));
    meta.extra_doc_fields
        .insert("prompt".into(), json!(meta.prompt));
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::LocalRunHarness;

    #[test]
    fn muxed_metadata_preserves_both_video_contracts() {
        for field in [FrameCountField::NumFrames, FrameCountField::FrameCount] {
            let mut harness = LocalRunHarness::new();
            let mut ctx = harness.ctx().unwrap();
            let fps = 24000. / 1001.;
            let out = emit_mp4(
                &mut ctx,
                vec![1; 8],
                128,
                64,
                9,
                fps,
                false,
                48000,
                42,
                "scene".into(),
                99,
                field,
            )
            .unwrap();
            assert!(
                matches!(out,ModelOutput::Video(v) if v.seed==Some(42) && v.fps==fps && !v.has_audio)
            );
            let meta = ctx.run_meta();
            assert_eq!(meta.video_fields["num_frames"], 9);
            assert_eq!(meta.video_fields["audio_sample_rate"], 48000);
            assert_eq!(meta.peak_vram_bytes, 99);
            let alt = matches!(field, FrameCountField::FrameCount);
            assert_eq!(meta.extra_doc_fields.contains_key("frame_count"), alt);
            assert_eq!(meta.extra_doc_fields.contains_key("audio_sample_rate"), alt);
            assert_eq!(meta.extra_doc_fields.contains_key("num_frames"), !alt);
        }
    }

    #[test]
    fn emitters_preserve_alpha_taps_and_output_limit() {
        let mut harness = LocalRunHarness::new().with_taps_enabled();
        let mut ctx = harness.ctx().unwrap();
        let rgba = [1, 2, 3, 255];
        let first = emit_rgba8_image(
            &mut ctx,
            &rgba,
            1,
            1,
            ImageFormat::Png,
            Some(42),
            None,
            true,
        )
        .unwrap();
        assert_eq!(first.seed, Some(42));
        assert_eq!(
            ctx.emitted_images()[0].bytes,
            image::encode_png_rgba(&rgba, 1, 1).unwrap()
        );
        let rgb = [5, 6, 7];
        emit_rgb8_image(&mut ctx, &rgb, 1, 1, ImageFormat::Webp, None, None).unwrap();
        assert_eq!(
            ctx.emitted_images()[1].bytes,
            image::encode_webp_rgb(&rgb, 1, 1).unwrap()
        );
        let report = ctx.oracle_report("test", "bf16", 42);
        assert_eq!(report.taps.len(), 1);
        assert_eq!(report.decoded_rgb, Some(vec![1, 2, 3]));
        emit_rgba8_image_with_taps(
            &mut ctx,
            &[7, 8, 9, 255],
            1,
            1,
            ImageFormat::Png,
            None,
            None,
            false,
            ImageTaps::Every,
        )
        .unwrap();
        let batch = ctx.oracle_report("test", "bf16", 42);
        assert_eq!(batch.taps.len(), 2);
        assert_eq!(batch.decoded_rgb, Some(vec![7, 8, 9]));
        assert_eq!(batch.output_digest, report.output_digest);
        let mut ctx = ctx.with_max_output_bytes(1);
        assert!(emit_rgb8_image(&mut ctx, &rgb, 1, 1, ImageFormat::Png, None, None).is_err());
    }

    #[test]
    fn private_workdir_and_incomplete_frames() {
        let parent = tempfile::tempdir().unwrap();
        let child = WorkDirGuard::new(Some(parent.path())).unwrap();
        let path = child.path().to_owned();
        assert!(path.starts_with(parent.path()));
        drop(child);
        assert!(!path.exists() && parent.path().exists());
        assert!(mux_rgb8_mp4(Some(parent.path()), 2, 2, (24, 1), &[0; 11], None).is_err());
    }

    #[test]
    fn mux_and_finalize_keep_rational_fps() {
        use strassen_media::mux::{Mp4Reader, ffmpeg_available, ffprobe_available};
        if !ffmpeg_available() || !ffprobe_available() {
            return;
        }
        let mut harness = LocalRunHarness::new();
        let mut ctx = harness.ctx().unwrap();
        let dir = tempfile::tempdir().unwrap();
        let video = mux_rgb8_mp4(
            Some(dir.path()),
            16,
            16,
            (30000, 1001),
            &[40; 16 * 16 * 3 * 4],
            None,
        )
        .unwrap();
        let out = finalize_video_output(&mut ctx, video, Some(42), None).unwrap();
        let ModelOutput::Video(v) = out else { panic!() };
        let path = dir.path().join("test.mp4");
        std::fs::write(&path, &ctx.emitted_videos()[0].bytes).unwrap();
        let probe = Mp4Reader::probe(&path).unwrap();
        assert_eq!((probe.fps_num, probe.fps_den), (30000, 1001));
        assert_eq!((v.frame_count, v.fps, v.has_audio), (4, probe.fps(), false));
    }
}
