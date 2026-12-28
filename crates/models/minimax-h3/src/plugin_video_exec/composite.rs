//! An edit laid over the video it's of (`composite`, xs-293).

use std::path::{Path, PathBuf};

use cozy_model_catalog::models::minimax_h3::VideoCompositeMode;
use strassen_media::latent_roi::LatentRoiGate;
use strassen_media::mux::{Mp4Reader, Mp4StreamWriterConfig, transcode_mp4_video_copy_audio};
use strassen_media::video_composite::{
    VideoCompositeConfig, VideoCompositeReport, VideoSourceAlignment, composite_video_files,
    recommended_source_alignment,
};

/// Below this share of the edit, the result says how much of the picture is the source again.
const MOSTLY_SOURCE: f64 = 0.5;

pub(super) fn left_out(why: &str) -> String {
    format!("the edit isn't laid over the source video, as {why}")
}

/// `edit` laid over `source`, or as H3 made it if that can't be done, and what its take says of it. A log line says nothing of a video: its
/// numbers are in the report, which is the run's own.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn over_its_source(
    edit: PathBuf,
    source: &Path,
    mode: VideoCompositeMode,
    writer: &Mp4StreamWriterConfig,
    audio: Option<(&[f32], &[f32])>,
) -> (PathBuf, VideoCompositeReport, Option<String>) {
    over_its_source_with_gates(edit, source, mode, writer, audio, None)
}

/// Like [`over_its_source`] with optional per-frame latent outer ROI gates (`cr-766`).
pub(super) fn over_its_source_with_gates(
    edit: PathBuf,
    source: &Path,
    mode: VideoCompositeMode,
    writer: &Mp4StreamWriterConfig,
    audio: Option<(&[f32], &[f32])>,
    outer_roi_gates: Option<Vec<LatentRoiGate>>,
) -> (PathBuf, VideoCompositeReport, Option<String>) {
    let how = match mode {
        VideoCompositeMode::Auto => VideoCompositeConfig::auto(),
        VideoCompositeMode::On | VideoCompositeMode::Off => VideoCompositeConfig::forced(),
    };
    let source_alignment = Mp4Reader::probe(source)
        .ok()
        .zip(Mp4Reader::probe(&edit).ok())
        .map_or(VideoSourceAlignment::CoverCrop, |(src, ed)| {
            recommended_source_alignment((src.width, src.height), (ed.width, ed.height))
        });
    let how = VideoCompositeConfig {
        source_alignment,
        outer_roi_gates,
        ..how
    };
    let out = edit.with_file_name("minimax-h3-composited.mp4");
    match composite_video_files(source, &edit, &out, &how, Some(writer), audio) {
        Ok(report) if report.bypassed => {
            tracing::info!("an edit isn't laid over its source, as it doesn't suit it");
            let said = left_out(report.bypass_reason.as_deref().unwrap_or("it doesn't suit it"));
            (edit, report, Some(said))
        }
        Ok(report) => {
            tracing::info!("an edit is laid over its source");
            let source_again = 1.0 - report.mean_edited_fraction;
            let said = (report.mean_edited_fraction < MOSTLY_SOURCE).then(|| {
                format!(
                    "about {:.0}% of the picture is the source video again. An even change of light or colour, or something small or faint, may be gone there; without `composite` the edit comes as H3 made it",
                    source_again * 100.0
                )
            });
            (out, report, said)
        }
        Err(err) => {
            let err = err.to_string();
            tracing::warn!("an edit couldn't be laid over its source ({})", err.split(':').next().unwrap_or_default());
            let files = [(source, "the source"), (edit.as_path(), "the edit"), (out.as_path(), "the new file")];
            let why = files.iter().fold(err, |said, (path, name)| said.replace(&*path.to_string_lossy(), name));
            let report = VideoCompositeReport { bypassed: true, bypass_reason: Some(why), ..Default::default() };
            (edit, report, Some("the edit couldn't be laid over the source video, so it's here as H3 made it".into()))
        }
    }
}

/// Re-encode a CRF 8 `for_splicing()` intermediate MP4 into `writer` (`for_keeping()`, `veryfast`
/// CRF 14, BT.709 `tv`, stream-copying any AAC audio) when `VideoCompositeMode::Auto` bypasses so
/// bypassed deliveries are neither bloated nor rejected by `splice::WRITTEN` (`cr-710`).
pub(super) fn finalize_bypassed_splicing_mp4(
    edit: PathBuf,
    writer: &Mp4StreamWriterConfig,
) -> PathBuf {
    let mut kept_cfg = writer.clone();
    kept_cfg.output_path = edit.with_file_name("minimax-h3-kept.mp4");
    match transcode_mp4_video_copy_audio(&edit, &kept_cfg) {
        Ok(()) => kept_cfg.output_path,
        Err(err) => {
            tracing::warn!(
                "bypassed composite transcode to keeping preset failed ({err}); delivering raw edit"
            );
            edit
        }
    }
}
