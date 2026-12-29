//! An edit laid over the video it's of (`composite`, xs-293 / cr-738).
//!
//! Overlaps single-pass video-snapback compositing and final `libx264` MP4 encoding directly
//! inside MiniMax-H3's GPU tiled Video VAE decode phase via [`StreamingVideoCompositor`],
//! eliminating intermediate CRF 8 H.264 encode/decode round-trips and redundant source decodes.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use cozy_model_catalog::models::minimax_h3::VideoCompositeMode;
use strassen::prelude::AuthorResult;
use strassen_media::mux::{Mp4StreamWriter, Mp4StreamWriterConfig, mp4_writer_bytes};
use strassen_media::tiling::Rgb8FrameChunk;
use strassen_media::video_composite::{
    DitActiveSpacetimeMask, StreamingCompositeConfig, StreamingVideoCompositor,
    VideoCompositeConfig, VideoCompositeReport,
};

use super::{H3_FPS, invalid_op};

/// Below this share of the edit, the result says how much of the picture is the source again.
const MOSTLY_SOURCE: f64 = 0.5;

pub(super) fn left_out(why: &str) -> String {
    format!("the edit isn't laid over the source video, as {why}")
}

fn sanitize_composite_error(err: &str, source: &Path, edit: &Path, out: &Path) -> String {
    let files = [
        (source, "the source"),
        (edit, "the edit"),
        (out, "the new file"),
    ];
    files.iter().fold(err.to_owned(), |said, (path, name)| {
        said.replace(&*path.to_string_lossy(), name)
    })
}

fn format_source_fallback_result(
    edit_path: PathBuf,
    source: &Path,
    composited_path: &Path,
    err: &str,
    frames_processed: usize,
    gen_dims: (u32, u32),
) -> (PathBuf, VideoCompositeReport, Option<String>) {
    tracing::warn!(
        "an edit couldn't be laid over its source ({})",
        err.split(':').next().unwrap_or_default()
    );
    let why = sanitize_composite_error(err, source, &edit_path, composited_path);
    let report = VideoCompositeReport {
        bypassed: true,
        bypass_reason: Some(why),
        frames_processed,
        input_gen_dims: gen_dims,
        output_dims: gen_dims,
        ..Default::default()
    };
    (
        edit_path,
        report,
        Some("the edit couldn't be laid over the source video, so it's here as H3 made it".into()),
    )
}

/// Deletes an unfinished direct-fallback MP4 if dropped before `finish()`.
struct UnfinishedDirectMp4(Option<PathBuf>);

impl Drop for UnfinishedDirectMp4 {
    fn drop(&mut self) {
        if let Some(path) = self.0.take() {
            let _ = std::fs::remove_file(path);
        }
    }
}

enum H3CompositeSinkState {
    Streaming(StreamingVideoCompositor),
    /// Source video failed to probe/open at startup: stream decoded RGB8 chunks straight into a
    /// `for_keeping()` `Mp4StreamWriter` so the user still receives H3's edit cleanly.
    FallbackDirect {
        /// Dropped before `unfinished` so ffmpeg exits before any partial file removal.
        writer: Mp4StreamWriter,
        unfinished: UnfinishedDirectMp4,
        source_error: String,
    },
    Empty,
}

/// Rank-0 streaming compositor sink wired directly into H3's tiled Video VAE decode phase.
///
/// - Normal runs overlap Pass-1 sliding-window analysis, ROI-only Lanczos-3 compositing, and
///   final `for_keeping()` `libx264` encoding concurrently on CPU while GPU decodes subsequent
///   VAE chunks.
/// - Pre-bypassed runs (HDR source, aspect/scale mismatch) stream directly to `for_keeping()`
///   MP4 with zero compositor overhead.
/// - Startup probe/open failures on unreadable/corrupt source videos degrade cleanly to a direct
///   `for_keeping()` H3 MP4 in both `Auto` and `On` modes; mid-stream source decode or composited
///   writer errors fall back cleanly to the compact `for_keeping()` fallback MP4 encoded alongside
///   the live compositor in BOTH `Auto` and `On` modes (`StreamingCompositeOutput::source_error`).
pub(super) struct H3CompositeSink<'a> {
    source: PathBuf,
    composited_out_path: PathBuf,
    bypass_out_path: PathBuf,
    mode: VideoCompositeMode,
    gen_dims: (u32, u32),
    writer_cfg: Mp4StreamWriterConfig,
    audio: Option<(&'a [f32], &'a [f32])>,
    dit_mask: Option<Arc<DitActiveSpacetimeMask>>,
    partial_decode: bool,
    state: H3CompositeSinkState,
}

impl<'a> H3CompositeSink<'a> {
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn start(
        source: &Path,
        mode: VideoCompositeMode,
        writer_cfg: &Mp4StreamWriterConfig,
        audio: Option<(&'a [f32], &'a [f32])>,
    ) -> AuthorResult<Self> {
        Self::start_with_dit_mask(source, mode, writer_cfg, audio, None, false)
    }

    pub(super) fn start_with_dit_mask(
        source: &Path,
        mode: VideoCompositeMode,
        writer_cfg: &Mp4StreamWriterConfig,
        audio: Option<(&'a [f32], &'a [f32])>,
        dit_mask: Option<Arc<DitActiveSpacetimeMask>>,
        partial_decode: bool,
    ) -> AuthorResult<Self> {
        let bypass_out_path = writer_cfg.output_path.clone();
        let composited_out_path = bypass_out_path.with_file_name("minimax-h3-composited.mp4");
        let gen_dims = (writer_cfg.width, writer_cfg.height);
        let state = Self::start_state(
            source,
            &composited_out_path,
            &bypass_out_path,
            mode,
            gen_dims,
            writer_cfg,
            audio,
            dit_mask.clone(),
            partial_decode,
        )?;
        Ok(Self {
            source: source.to_path_buf(),
            composited_out_path,
            bypass_out_path,
            mode,
            gen_dims,
            writer_cfg: writer_cfg.clone(),
            audio,
            dit_mask,
            partial_decode,
            state,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn start_state(
        source: &Path,
        composited_out_path: &Path,
        bypass_out_path: &Path,
        mode: VideoCompositeMode,
        gen_dims: (u32, u32),
        writer_cfg: &Mp4StreamWriterConfig,
        audio: Option<(&[f32], &[f32])>,
        dit_mask: Option<Arc<DitActiveSpacetimeMask>>,
        partial_decode: bool,
    ) -> AuthorResult<H3CompositeSinkState> {
        let how = match mode {
            VideoCompositeMode::Auto => VideoCompositeConfig::auto(),
            VideoCompositeMode::On | VideoCompositeMode::Off => VideoCompositeConfig::forced(),
        };
        let streaming_cfg = StreamingCompositeConfig {
            orig_video_path: source.to_path_buf(),
            gen_dims,
            gen_fps: f64::from(H3_FPS),
            composited_out_path: composited_out_path.to_path_buf(),
            bypass_out_path: bypass_out_path.to_path_buf(),
            composite: how,
            auto_source_alignment: true,
            writer_template: writer_cfg.clone(),
        };
        match StreamingVideoCompositor::start_with_dit_mask(
            streaming_cfg,
            audio,
            dit_mask,
            partial_decode,
        ) {
            Ok(compositor) => Ok(H3CompositeSinkState::Streaming(compositor)),
            Err(err) => {
                // If the source video failed to probe/open (e.g. corrupt input), fall back cleanly
                // to writing H3's direct `for_keeping()` MP4. If `Mp4StreamWriter::start` ALSO
                // fails (e.g. `ffmpeg` missing or bad `work_dir`), surface that fatal error.
                let writer = Mp4StreamWriter::start(writer_cfg.clone(), audio)
                    .map_err(|werr| invalid_op("Mp4StreamWriter::start", werr))?;
                Ok(H3CompositeSinkState::FallbackDirect {
                    writer,
                    unfinished: UnfinishedDirectMp4(Some(bypass_out_path.to_path_buf())),
                    source_error: err.to_string(),
                })
            }
        }
    }

    /// Returns `true` when overlapped compositing is actively running (not pre-bypassed and not
    /// degraded to direct fallback), so partial (chunk-skipped / ROI-cropped) VAE decode is safe.
    pub(super) fn will_composite_overlapped(&self) -> bool {
        matches!(
            &self.state,
            H3CompositeSinkState::Streaming(compositor) if compositor.will_composite_overlapped()
        )
    }

    /// Tear down the current streaming compositor / ffmpeg child and restart fresh on a tiled VAE
    /// OOM retry so partial frames from the aborted attempt are never duplicated.
    pub(super) fn reset_for_retry(&mut self) -> AuthorResult<()> {
        self.state = H3CompositeSinkState::Empty;
        self.state = Self::start_state(
            &self.source,
            &self.composited_out_path,
            &self.bypass_out_path,
            self.mode,
            self.gen_dims,
            &self.writer_cfg,
            self.audio,
            self.dit_mask.clone(),
            self.partial_decode,
        )?;
        Ok(())
    }

    pub(super) fn estimated_host_ram_bytes(&self) -> u64 {
        match &self.state {
            H3CompositeSinkState::Streaming(compositor) => compositor.estimated_host_ram_bytes(),
            H3CompositeSinkState::FallbackDirect { .. } | H3CompositeSinkState::Empty => {
                mp4_writer_bytes(self.gen_dims.0 as usize, self.gen_dims.1 as usize, 16) as u64
            }
        }
    }

    pub(super) fn push_chunk(&mut self, chunk: Rgb8FrameChunk) -> AuthorResult<()> {
        match &mut self.state {
            H3CompositeSinkState::Streaming(compositor) => compositor
                .push_gen_rgb8_chunk_owned(chunk.data, chunk.num_frames)
                .map_err(|e| invalid_op("StreamingVideoCompositor::push_gen_rgb8_chunk_owned", e)),
            H3CompositeSinkState::FallbackDirect { writer, .. } => writer
                .push_rgb8_chunk_owned(chunk.data, chunk.num_frames)
                .map_err(|e| invalid_op("Mp4StreamWriter::push_rgb8_chunk_owned", e)),
            H3CompositeSinkState::Empty => {
                Err(invalid_op("H3CompositeSink::push_chunk", "composite sink not active"))
            }
        }
    }

    /// Flush remaining sliding-window frames, evaluate clip-wide bypass gates, and return the
    /// delivered MP4 path, structured [`VideoCompositeReport`], and optional user-facing note.
    /// A log line says nothing of a video: its numbers are in the report, which is the run's own.
    pub(super) fn finish(
        mut self,
        expected_frames: usize,
    ) -> AuthorResult<(PathBuf, VideoCompositeReport, Option<String>)> {
        match std::mem::replace(&mut self.state, H3CompositeSinkState::Empty) {
            H3CompositeSinkState::FallbackDirect {
                writer,
                mut unfinished,
                source_error,
            } => {
                let summary = writer
                    .finish_verified(expected_frames)
                    .map_err(|e| invalid_op("Mp4StreamWriter::finish_verified", e))?;
                unfinished.0 = None;
                Ok(format_source_fallback_result(
                    self.bypass_out_path,
                    &self.source,
                    &self.composited_out_path,
                    &source_error,
                    summary.frames_written,
                    self.gen_dims,
                ))
            }
            H3CompositeSinkState::Streaming(compositor) => {
                let expect_bypass_file = !compositor.is_partial_decode_overlapped();
                let out = compositor
                    .finish()
                    .map_err(|e| invalid_op("StreamingVideoCompositor::finish", e))?;
                if (!out.report.bypassed || expect_bypass_file)
                    && (expected_frames == 0 || out.frames_written != expected_frames)
                {
                    return Err(invalid_op(
                        "StreamingVideoCompositor::finish_verified",
                        format!(
                            "incomplete streaming video composite: wrote {}/{expected_frames} frames",
                            out.frames_written
                        ),
                    ));
                }
                if let Some(err) = out.source_error {
                    return Ok(format_source_fallback_result(
                        out.output_path,
                        &self.source,
                        &self.composited_out_path,
                        &err,
                        out.frames_written,
                        self.gen_dims,
                    ));
                }
                if out.report.bypassed {
                    tracing::info!("an edit isn't laid over its source, as it doesn't suit it");
                    let said = left_out(
                        out.report
                            .bypass_reason
                            .as_deref()
                            .unwrap_or("it doesn't suit it"),
                    );
                    Ok((out.output_path, out.report, Some(said)))
                } else {
                    tracing::info!("an edit is laid over its source");
                    let source_again = 1.0 - out.report.mean_edited_fraction;
                    let said = (out.report.mean_edited_fraction < MOSTLY_SOURCE).then(|| {
                        format!(
                            "about {:.0}% of the picture is the source video again. An even change of light or colour, or something small or faint, may be gone there; without `composite` the edit comes as H3 made it",
                            source_again * 100.0
                        )
                    });
                    Ok((out.output_path, out.report, said))
                }
            }
            H3CompositeSinkState::Empty => {
                Err(invalid_op("H3CompositeSink::finish", "composite sink not active"))
            }
        }
    }
}
