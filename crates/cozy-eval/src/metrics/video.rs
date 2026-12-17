//! Pure-Rust native video & audio quality metrics, bounded `ffmpeg`/`ffprobe` keyframe & PCM
//! extraction, and horizontal N-frame filmstrip rendering.
//!
//! Zero Python dependencies and `#![forbid(unsafe_code)]`:
//! - Extracts bounded, evenly spaced RGB keyframes and mono f32le PCM via `ffprobe`/`ffmpeg` with
//!   strict timeouts and byte caps (gracefully skipping when `ffmpeg` is unavailable).
//! - Computes deterministic frame-sequence metrics (`blank_frame_ratio`, `frozen_frame_ratio`,
//!   `motion_energy`, `mean_temporal_ssim`, `temporal_flicker`, `subject_consistency`, optional
//!   keyframe `face_id_consistency`).
//! - Computes deterministic PCM audio metrics (`has_audio`, `audio_duration_s`,
//!   `av_duration_delta_s`, `rms_dbfs`, `peak_dbfs`, `clipping_ratio`, `silence_ratio`).
//! - Renders horizontal N-frame filmstrip images ([`render_filmstrip`]) consumed by both contact
//!   sheets (`sheet.rs`) and VIEScore VLM judging (`vlm_judge.rs`).

use std::ffi::OsString;
use std::fs;
use std::io::{ErrorKind, Read};
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use face_detailer::{FaceDetector, FaceEmbedder};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use strassen_media::{
    RgbImage, RoundingMode, decode_image_file_rgb, resize_lanczos3_rgb8, write_image_rgb,
};

use crate::metrics::face_id::FaceIdScorer;
use crate::metrics::similarity::rgb_histogram_similarity;
use crate::metrics::ssim::{
    DEFAULT_SSIM_WINDOW, compute_image_signal_stats, compute_ssim_luma,
};
use crate::{EvalError, Result};

/// Default number of evenly spaced keyframes sampled per video clip.
pub const DEFAULT_VIDEO_KEYFRAMES: usize = 8;

/// Maximum keyframes permitted by configuration bounds.
pub const MAX_VIDEO_KEYFRAMES: usize = 32;

/// Maximum stdout/stderr bytes captured from a single `ffmpeg`/`ffprobe` invocation.
const MAX_SUBPROCESS_CAPTURE_BYTES: usize = 4 * 1024 * 1024;

/// Allowed local media container demuxers passed to `ffprobe`/`ffmpeg` `-format_whitelist`.
const ALLOWED_FFMPEG_FORMATS: &str = "mov,matroska,webm,avi,asf,mpeg,mpegts,flv";

/// Decibel floor for zero-energy audio signals.
pub const SILENCE_DBFS_FLOOR: f64 = -120.0;

/// Configuration for bounded video keyframe extraction and pure-Rust video/audio scoring.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VideoEvalConfig {
    /// Number of evenly spaced RGB keyframes to extract (default `8`, clamped to `1..=32`).
    pub keyframe_count: usize,
    /// Maximum pixel dimension (width or height) for extracted keyframes (default `512`).
    pub max_frame_side: usize,
    /// Subprocess wall-clock timeout in seconds for `ffprobe` / `ffmpeg` (default `30`).
    pub ffmpeg_timeout_secs: u64,
    /// Sample rate (Hz) used when decoding PCM audio (default `16_000`).
    pub audio_sample_rate: u32,
    /// Maximum audio duration in seconds decoded per clip (default `120.0`).
    pub max_audio_seconds: f64,
    /// Adjacent-frame normalized L1 delta at or below which a transition counts as frozen
    /// (default `0.004`).
    pub frozen_l1_threshold: f64,
    /// Absolute normalized PCM sample magnitude at or above which a sample counts as clipped
    /// (default `0.99`).
    pub clipping_threshold: f32,
    /// Window RMS dBFS below which a 50ms audio window counts as silent (default `-60.0`).
    pub silence_dbfs_threshold: f64,
    /// SSIM window size for adjacent-frame temporal SSIM (default `11`, Wang 2004 Gaussian).
    pub ssim_block: usize,
}

impl Default for VideoEvalConfig {
    fn default() -> Self {
        Self {
            keyframe_count: DEFAULT_VIDEO_KEYFRAMES,
            max_frame_side: 512,
            ffmpeg_timeout_secs: 30,
            audio_sample_rate: 16_000,
            max_audio_seconds: 120.0,
            frozen_l1_threshold: 0.004,
            clipping_threshold: 0.99,
            silence_dbfs_threshold: -60.0,
            ssim_block: DEFAULT_SSIM_WINDOW,
        }
    }
}

/// Container metadata returned by `ffprobe`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VideoProbeInfo {
    pub width: u32,
    pub height: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub video_duration_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nb_frames: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fps: Option<f64>,
    pub has_audio: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_duration_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_channels: Option<u32>,
}

/// Deterministic pure-Rust audio quality and container duration-delta metrics (not A/V onset sync)
/// computed on decoded PCM (preserving mono or stereo channels).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AudioQualityMetrics {
    /// Whether the media file contains an audio stream.
    pub has_audio: bool,
    /// Measured audio stream duration in seconds (when `has_audio` is true).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_duration_s: Option<f64>,
    /// Absolute container stream duration difference `|audio_duration_s - video_duration_s|` in
    /// seconds (container duration delta, NOT audio-video onset sync).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub av_duration_delta_s: Option<f64>,
    /// Root-mean-square loudness in dBFS (`<= 0.0`, floored at `-120.0` for silence).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rms_dbfs: Option<f64>,
    /// Peak sample amplitude in dBFS (`<= 0.0`, floored at `-120.0` for silence).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peak_dbfs: Option<f64>,
    /// Fraction of PCM samples with `|sample| >= clipping_threshold` in `[0.0, 1.0]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clipping_ratio: Option<f64>,
    /// Fraction of 50ms windows whose RMS dBFS falls below `silence_dbfs_threshold` in `[0.0, 1.0]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub silence_ratio: Option<f64>,
    /// Longest contiguous silent run in seconds (using 50ms windows below `silence_dbfs_threshold`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_silence_run_s: Option<f64>,
    /// Number of decoded PCM channels analyzed (`1` = mono, `2` = stereo).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_channels: Option<u32>,
}

impl AudioQualityMetrics {
    /// Convenience constructor representing a video clip with no audio stream.
    pub fn absent() -> Self {
        Self {
            has_audio: false,
            audio_duration_s: None,
            av_duration_delta_s: None,
            rms_dbfs: None,
            peak_dbfs: None,
            clipping_ratio: None,
            silence_ratio: None,
            max_silence_run_s: None,
            audio_channels: None,
        }
    }
}

/// Deterministic pure-Rust video temporal/spatial quality metrics (plus optional audio metrics).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VideoQualityMetrics {
    /// Number of extracted keyframes analyzed.
    pub frame_count: usize,
    /// Video stream or container duration in seconds (when known).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub video_duration_s: Option<f64>,
    /// Native (or decoded) video width in pixels.
    pub width: u32,
    /// Native (or decoded) video height in pixels.
    pub height: u32,
    /// Fraction of keyframes flagged degenerate (blank/constant/black/clipped) in `[0.0, 1.0]`.
    pub blank_frame_ratio: f64,
    /// Fraction of adjacent keyframe pairs with near-zero pixel L1 delta in `[0.0, 1.0]`.
    pub frozen_frame_ratio: f64,
    /// Mean normalized RGB L1 delta across adjacent keyframes in `[0.0, 1.0]`.
    pub motion_energy: f64,
    /// Mean Rec.601 luminance SSIM across adjacent keyframes in `[-1.0, 1.0]`.
    pub mean_temporal_ssim: f64,
    /// Standard deviation of signed frame-to-frame luminance deltas (`L[i+1] - L[i]`).
    pub temporal_flicker: f64,
    /// Mean 32-bin RGB histogram cosine similarity of frames `1..N` vs frame `0` in `[0.0, 1.0]`.
    pub subject_consistency: f64,
    /// Optional mean FaceID cosine similarity across keyframes `1..N` vs frame `0` (when a
    /// [`FaceIdScorer`] is supplied and faces are detected).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub face_id_consistency: Option<f64>,
    /// Optional VBench / VBench-2.0 DINOv2 temporal subject consistency across sampled keyframes
    /// (when `--dinov2-weights` is supplied).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dinov2_subject_consistency: Option<f64>,
    /// Optional decoded PCM audio metrics.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio: Option<AudioQualityMetrics>,
}

/// Extracted video keyframes, optional decoded PCM audio, and container metadata.
#[derive(Debug, Clone)]
pub struct ExtractedVideoData {
    pub probe: VideoProbeInfo,
    pub keyframes: Vec<RgbImage>,
    pub audio_pcm: Vec<f32>,
    pub audio_sample_rate: u32,
    pub audio_channels: u32,
}

/// Graceful outcome when attempting to extract & score a video file via `ffmpeg`/`ffprobe`.
#[derive(Debug, Clone)]
pub enum VideoExtractionOutcome {
    /// Successfully probed and extracted keyframes (+ optional PCM audio).
    Extracted(ExtractedVideoData),
    /// `ffmpeg` or `ffprobe` is not installed on `PATH`; callers should skip gracefully.
    ToolUnavailable(String),
}

// ---------------------------------------------------------------------------
// Pure-Rust Deterministic Video Metrics
// ---------------------------------------------------------------------------

/// Compute pure-Rust deterministic video metrics on an ordered sequence of RGB keyframes.
///
/// Works completely offline without `ffmpeg`, making it directly unit-testable on synthetic frame
/// sequences.
pub fn compute_video_frame_metrics(
    frames: &[RgbImage],
    video_duration_s: Option<f64>,
    native_size: Option<(u32, u32)>,
    cfg: &VideoEvalConfig,
) -> Result<VideoQualityMetrics> {
    if frames.is_empty() {
        return Err(EvalError::Metric(
            "compute_video_frame_metrics requires at least 1 keyframe".into(),
        ));
    }

    for f in frames {
        f.validate()?;
    }

    let base_w = frames[0].width;
    let base_h = frames[0].height;
    let (width, height) = native_size.unwrap_or((base_w as u32, base_h as u32));

    // Normalize all frames to frame 0 dimensions if a synthetic caller passed mixed sizes.
    let mut normalized: Vec<RgbImage> = Vec::with_capacity(frames.len());
    for f in frames {
        if f.width == base_w && f.height == base_h {
            normalized.push(f.clone());
        } else {
            let resized = resize_lanczos3_rgb8(
                &f.data,
                f.width,
                f.height,
                base_w,
                base_h,
                RoundingMode::HalfAwayFromZero,
            )?;
            normalized.push(RgbImage::new(base_w, base_h, resized)?);
        }
    }

    let n = normalized.len();
    let mut blank_count = 0usize;
    let mut luma_means = Vec::with_capacity(n);

    for frame in &normalized {
        let stats = compute_image_signal_stats(frame)?;
        if stats.is_degenerate {
            blank_count += 1;
        }
        luma_means.push(stats.luma_mean);
    }

    let blank_frame_ratio = (blank_count as f64) / (n as f64);

    if n == 1 {
        return Ok(VideoQualityMetrics {
            frame_count: 1,
            video_duration_s: video_duration_s.map(round4),
            width,
            height,
            blank_frame_ratio: round4(blank_frame_ratio),
            frozen_frame_ratio: 0.0,
            motion_energy: 0.0,
            mean_temporal_ssim: 1.0,
            temporal_flicker: 0.0,
            subject_consistency: 1.0,
            face_id_consistency: None,
            dinov2_subject_consistency: None,
            audio: None,
        });
    }

    let transitions = n - 1;
    let mut frozen_count = 0usize;
    let mut l1_sum = 0.0_f64;
    let mut ssim_sum = 0.0_f64;
    let mut luma_deltas = Vec::with_capacity(transitions);
    let mut subj_sum = 0.0_f64;

    for i in 0..transitions {
        let a = &normalized[i];
        let b = &normalized[i + 1];
        let l1 = normalized_rgb_l1(a, b);
        if l1 <= cfg.frozen_l1_threshold {
            frozen_count += 1;
        }
        l1_sum += l1;
        ssim_sum += compute_ssim_luma(a, b, cfg.ssim_block)?;
        luma_deltas.push(luma_means[i + 1] - luma_means[i]);
    }

    for frame in normalized.iter().skip(1) {
        subj_sum += rgb_histogram_similarity(&normalized[0], frame, 32);
    }

    let frozen_frame_ratio = (frozen_count as f64) / (transitions as f64);
    let motion_energy = l1_sum / (transitions as f64);
    let mean_temporal_ssim = ssim_sum / (transitions as f64);
    let temporal_flicker = population_stddev(&luma_deltas);
    let subject_consistency = subj_sum / (transitions as f64);

    Ok(VideoQualityMetrics {
        frame_count: n,
        video_duration_s: video_duration_s.map(round4),
        width,
        height,
        blank_frame_ratio: round4(blank_frame_ratio),
        frozen_frame_ratio: round4(frozen_frame_ratio),
        motion_energy: round4(motion_energy),
        mean_temporal_ssim: round4(mean_temporal_ssim),
        temporal_flicker: round4(temporal_flicker),
        subject_consistency: round4(subject_consistency),
        face_id_consistency: None,
        dinov2_subject_consistency: None,
        audio: None,
    })
}

/// Compute optional temporal FaceID consistency across keyframes `1..N` vs frame `0` (or vs an
/// explicit `anchor_ref` when provided).
///
/// Returns `Ok(Some(mean_cosine_sim))` when at least one keyframe pair yields a valid FaceID score,
/// or `Ok(None)` when no detectable faces are present.
pub fn compute_video_face_id_consistency<D: FaceDetector, E: FaceEmbedder>(
    frames: &[RgbImage],
    anchor_ref: Option<&RgbImage>,
    scorer: &FaceIdScorer<D, E>,
) -> Option<f64> {
    if frames.is_empty() {
        return None;
    }
    let (anchor, targets): (&RgbImage, &[RgbImage]) = match anchor_ref {
        Some(r) => (r, frames),
        None => {
            if frames.len() < 2 {
                return None;
            }
            (&frames[0], &frames[1..])
        }
    };
    let mut sims = Vec::new();
    for frame in targets {
        let score = scorer.score_pair(anchor, frame);
        if let Some(sim) = score.similarity
            && sim.is_finite()
        {
            sims.push(sim);
        }
    }
    if sims.is_empty() {
        None
    } else {
        let mean = sims.iter().sum::<f64>() / (sims.len() as f64);
        Some(round4(mean))
    }
}

/// Compute optional temporal FaceID consistency across video keyframes against ALL input reference
/// images in `anchor_refs` (falling back to frame `0` vs `frames[1..]` when `anchor_refs` is empty).
pub fn compute_video_face_id_consistency_multi_ref<D: FaceDetector, E: FaceEmbedder>(
    frames: &[RgbImage],
    anchor_refs: &[RgbImage],
    scorer: &FaceIdScorer<D, E>,
) -> Option<f64> {
    if anchor_refs.is_empty() {
        return compute_video_face_id_consistency(frames, None, scorer);
    }
    if frames.is_empty() {
        return None;
    }
    let mut sims = Vec::new();
    for frame in frames {
        let score = scorer.score_multi_ref(anchor_refs, frame);
        if let Some(sim) = score.similarity
            && sim.is_finite()
        {
            sims.push(sim);
        }
    }
    if sims.is_empty() {
        None
    } else {
        let mean = sims.iter().sum::<f64>() / (sims.len() as f64);
        Some(round4(mean))
    }
}

// ---------------------------------------------------------------------------
// Pure-Rust Deterministic Audio Metrics
// ---------------------------------------------------------------------------

/// Compute deterministic pure-Rust audio metrics on normalized mono PCM samples in `[-1.0, 1.0]`.
pub fn compute_audio_metrics(
    samples: &[f32],
    sample_rate: u32,
    video_duration_s: Option<f64>,
    probed_audio_duration_s: Option<f64>,
    cfg: &VideoEvalConfig,
) -> AudioQualityMetrics {
    compute_audio_metrics_with_channels(
        samples,
        sample_rate,
        1,
        video_duration_s,
        probed_audio_duration_s,
        cfg,
    )
}

/// Compute deterministic pure-Rust audio metrics on interleaved PCM samples in `[-1.0, 1.0]` with
/// explicit channel count (`1` for mono, `2` for stereo), preserving stereo energy rather than
/// cancelling out-of-phase channels via mono downmix.
pub fn compute_audio_metrics_with_channels(
    samples: &[f32],
    sample_rate: u32,
    channels: u32,
    video_duration_s: Option<f64>,
    probed_audio_duration_s: Option<f64>,
    cfg: &VideoEvalConfig,
) -> AudioQualityMetrics {
    if samples.is_empty() && probed_audio_duration_s.is_none() {
        return AudioQualityMetrics::absent();
    }

    let sr = sample_rate.max(1);
    let ch = channels.max(1);
    let ch_usize = ch as usize;
    let total_frames = samples.len() / ch_usize;
    let computed_duration = (total_frames as f64) / (sr as f64);
    let audio_duration_s = probed_audio_duration_s
        .filter(|d| d.is_finite() && *d >= 0.0)
        .unwrap_or(computed_duration);
    let av_duration_delta_s = video_duration_s
        .filter(|d| d.is_finite() && *d >= 0.0)
        .map(|vd| round4((audio_duration_s - vd).abs()));

    if samples.is_empty() {
        return AudioQualityMetrics {
            has_audio: true,
            audio_duration_s: Some(round4(audio_duration_s)),
            av_duration_delta_s,
            rms_dbfs: None,
            peak_dbfs: None,
            clipping_ratio: None,
            silence_ratio: None,
            max_silence_run_s: None,
            audio_channels: Some(ch),
        };
    }

    let mut sq_sum = 0.0_f64;
    let mut peak = 0.0_f64;
    let mut clipped = 0usize;
    let mut valid_count = 0usize;
    let clip_thresh = f64::from(cfg.clipping_threshold.clamp(0.0, 1.0));

    for &s in samples {
        if s.is_nan() {
            continue;
        }
        if s.is_infinite() {
            clipped += 1;
            continue;
        }
        let v = f64::from(s);
        let abs_v = v.abs();
        sq_sum += v * v;
        if abs_v > peak {
            peak = abs_v;
        }
        if abs_v >= clip_thresh {
            clipped += 1;
        }
        valid_count += 1;
    }

    let total_count = samples.len();
    let clipping_ratio = Some(round4((clipped as f64) / (total_count as f64)));

    if valid_count == 0 {
        return AudioQualityMetrics {
            has_audio: true,
            audio_duration_s: Some(round4(audio_duration_s)),
            av_duration_delta_s,
            rms_dbfs: None,
            peak_dbfs: None,
            clipping_ratio,
            silence_ratio: None,
            max_silence_run_s: None,
            audio_channels: Some(ch),
        };
    }

    let rms = (sq_sum / (valid_count as f64)).sqrt();
    let rms_dbfs = linear_to_dbfs(rms);
    let peak_dbfs = linear_to_dbfs(peak);

    // 50ms non-overlapping multichannel windows for silence ratio and longest contiguous silent run.
    let win_frames = ((sr as usize) / 20).max(1);
    let win_samples = win_frames.saturating_mul(ch_usize).min(samples.len()).max(1);
    let mut silent_windows = 0usize;
    let mut total_windows = 0usize;
    let mut cur_silent_frames = 0usize;
    let mut max_silent_frames = 0usize;
    for chunk in samples.chunks(win_samples) {
        let mut w_sq = 0.0_f64;
        let mut w_valid = 0usize;
        for &s in chunk {
            if s.is_finite() {
                let v = f64::from(s);
                w_sq += v * v;
                w_valid += 1;
            }
        }
        if w_valid == 0 {
            continue;
        }
        let chunk_frames = (chunk.len() / ch_usize).max(1);
        let w_rms = (w_sq / (w_valid as f64)).sqrt();
        if linear_to_dbfs(w_rms) < cfg.silence_dbfs_threshold {
            silent_windows += 1;
            cur_silent_frames += chunk_frames;
            if cur_silent_frames > max_silent_frames {
                max_silent_frames = cur_silent_frames;
            }
        } else {
            cur_silent_frames = 0;
        }
        total_windows += 1;
    }
    let silence_ratio = (total_windows > 0)
        .then(|| round4((silent_windows as f64) / (total_windows as f64)));
    let max_silence_run_s = (total_windows > 0)
        .then(|| round4((max_silent_frames as f64) / (sr as f64)));

    AudioQualityMetrics {
        has_audio: true,
        audio_duration_s: Some(round4(audio_duration_s)),
        av_duration_delta_s,
        rms_dbfs: Some(round4(rms_dbfs)),
        peak_dbfs: Some(round4(peak_dbfs)),
        clipping_ratio,
        silence_ratio,
        max_silence_run_s,
        audio_channels: Some(ch),
    }
}

// ---------------------------------------------------------------------------
// Horizontal N-Frame Filmstrip Renderer
// ---------------------------------------------------------------------------

/// Render a horizontal N-frame filmstrip RGB image from ordered keyframes.
///
/// Each frame is resized with Lanczos3 preserving aspect ratio into a `(tile_width, tile_height)`
/// cell on a dark background, separated by `gap` pixels. When `tile_height == 0`, height is
/// automatically computed from `frames[0]`'s aspect ratio.
///
/// Used both by `sheet.rs` (for video contact sheets) and `VieScoreJudge` (`VideoGeneration`).
pub fn render_filmstrip(
    frames: &[RgbImage],
    tile_width: usize,
    tile_height: usize,
    gap: usize,
) -> Result<RgbImage> {
    if frames.is_empty() {
        return Err(EvalError::Sheet(
            "render_filmstrip requires at least 1 frame".into(),
        ));
    }
    for f in frames {
        f.validate()?;
    }

    let tw = tile_width.clamp(16, 1024);
    let th = if tile_height == 0 {
        let ratio = (frames[0].height as f64) / (frames[0].width.max(1) as f64);
        ((tw as f64 * ratio).round() as usize).clamp(16, tw.saturating_mul(2))
    } else {
        tile_height.clamp(16, 1024)
    };
    let n = frames.len().min(MAX_VIDEO_KEYFRAMES);
    let g = gap.min(32);

    let total_w = n
        .checked_mul(tw)
        .and_then(|v| v.checked_add((n - 1).saturating_mul(g)))
        .ok_or_else(|| EvalError::Sheet("filmstrip width overflow".into()))?;
    let total_bytes = total_w
        .checked_mul(th)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| EvalError::Sheet("filmstrip byte size overflow".into()))?;

    let bg: [u8; 3] = [18, 20, 26];
    let border: [u8; 3] = [56, 62, 78];
    let mut data = vec![0u8; total_bytes];
    for px in data.as_chunks_mut::<3>().0 {
        *px = bg;
    }

    for (idx, frame) in frames.iter().take(n).enumerate() {
        let cell_x = idx * (tw + g);
        let scale = ((tw as f64) / (frame.width.max(1) as f64))
            .min((th as f64) / (frame.height.max(1) as f64));
        let nw = ((frame.width as f64 * scale).round() as usize).clamp(1, tw);
        let nh = ((frame.height as f64 * scale).round() as usize).clamp(1, th);
        let resized = if nw == frame.width && nh == frame.height {
            frame.data.clone()
        } else {
            resize_lanczos3_rgb8(
                &frame.data,
                frame.width,
                frame.height,
                nw,
                nh,
                RoundingMode::HalfAwayFromZero,
            )?
        };
        let ox = cell_x + (tw - nw) / 2;
        let oy = (th - nh) / 2;
        for sy in 0..nh {
            let dy = oy + sy;
            let dst_row = dy * total_w;
            let src_row = sy * nw;
            for sx in 0..nw {
                let si = (src_row + sx) * 3;
                let di = (dst_row + ox + sx) * 3;
                data[di] = resized[si];
                data[di + 1] = resized[si + 1];
                data[di + 2] = resized[si + 2];
            }
        }
        // Crisp 1px top/bottom/side frame divider inside cell bounds.
        for x in cell_x..(cell_x + tw) {
            set_rgb(&mut data, total_w, th, x, 0, border);
            set_rgb(&mut data, total_w, th, x, th - 1, border);
        }
        for y in 0..th {
            set_rgb(&mut data, total_w, th, cell_x, y, border);
            set_rgb(&mut data, total_w, th, cell_x + tw - 1, y, border);
        }
    }

    Ok(RgbImage::new(total_w, th, data)?)
}

/// Render and persist a horizontal N-frame filmstrip PNG to `out_path`.
pub fn save_filmstrip_png(
    frames: &[RgbImage],
    tile_width: usize,
    tile_height: usize,
    gap: usize,
    out_path: &Path,
) -> Result<RgbImage> {
    let strip = render_filmstrip(frames, tile_width, tile_height, gap)?;
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    write_image_rgb(out_path, &strip.data, strip.width as u32, strip.height as u32)?;
    Ok(strip)
}

// ---------------------------------------------------------------------------
// Bounded `ffprobe` / `ffmpeg` Subprocess Extraction (Graceful Fallback)
// ---------------------------------------------------------------------------

/// Canonicalize `path` (or prefix relative paths with `./`) so `ffmpeg`/`ffprobe` never parse
/// a leading `-` filename as an option flag and preserve raw non-UTF-8 OS path bytes.
fn safe_ffmpeg_input_path(path: &Path) -> OsString {
    if let Ok(canon) = path.canonicalize() {
        return canon.into_os_string();
    }
    if path.is_relative() {
        Path::new(".").join(path).into_os_string()
    } else {
        path.as_os_str().to_os_string()
    }
}

/// Probe container dimensions, duration, frame count, and audio presence via `ffprobe`.
///
/// Returns `Ok(None)` when `ffprobe` is not installed on `PATH`.
pub fn probe_video_file(path: &Path, timeout_secs: u64) -> Result<Option<VideoProbeInfo>> {
    let safe_input = safe_ffmpeg_input_path(path);
    let args: Vec<OsString> = vec![
        OsString::from("-v"),
        OsString::from("error"),
        OsString::from("-protocol_whitelist"),
        OsString::from("file"),
        OsString::from("-format_whitelist"),
        OsString::from(ALLOWED_FFMPEG_FORMATS),
        OsString::from("-print_format"),
        OsString::from("json"),
        OsString::from("-show_format"),
        OsString::from("-show_streams"),
        OsString::from("-i"),
        safe_input,
    ];
    let res = match run_tool_bounded("ffprobe", &args, Duration::from_secs(timeout_secs.max(1)))? {
        ToolRun::NotInstalled(msg) => {
            let _ = msg;
            return Ok(None);
        }
        ToolRun::Completed(out) => out,
    };
    if res.timed_out {
        return Err(EvalError::Metric(format!(
            "ffprobe timed out probing {}",
            path.display()
        )));
    }
    if res.exit_code != Some(0) {
        return Err(EvalError::Metric(format!(
            "ffprobe failed on {} (exit {:?}): {}",
            path.display(),
            res.exit_code,
            res.stderr.trim()
        )));
    }

    let parsed: Value = serde_json::from_str(&res.stdout).map_err(|e| {
        EvalError::Metric(format!(
            "failed to parse ffprobe JSON for {}: {e}",
            path.display()
        ))
    })?;

    let container_dur = parsed
        .pointer("/format/duration")
        .and_then(parse_json_f64)
        .filter(|d| *d > 0.0);

    let streams = parsed
        .get("streams")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();

    let mut width = 0u32;
    let mut height = 0u32;
    let mut video_dur = None;
    let mut nb_frames = None;
    let mut fps = None;
    let mut has_audio = false;
    let mut audio_dur = None;
    let mut audio_channels = None;

    for s in &streams {
        let codec_type = s.get("codec_type").and_then(Value::as_str).unwrap_or("");
        if codec_type == "video" && width == 0 {
            width = s.get("width").and_then(Value::as_u64).unwrap_or(0) as u32;
            height = s.get("height").and_then(Value::as_u64).unwrap_or(0) as u32;
            video_dur = s.get("duration").and_then(parse_json_f64).filter(|d| *d > 0.0);
            nb_frames = s
                .get("nb_frames")
                .and_then(parse_json_u64)
                .filter(|f| *f > 0);
            fps = s
                .get("avg_frame_rate")
                .and_then(Value::as_str)
                .and_then(parse_rational_fps)
                .or_else(|| {
                    s.get("r_frame_rate")
                        .and_then(Value::as_str)
                        .and_then(parse_rational_fps)
                });
        } else if codec_type == "audio" && !has_audio {
            has_audio = true;
            audio_dur = s.get("duration").and_then(parse_json_f64).filter(|d| *d > 0.0);
            audio_channels = s
                .get("channels")
                .and_then(parse_json_u64)
                .filter(|&c| c > 0)
                .map(|c| c as u32);
        }
    }

    let video_duration_s = video_dur.or(container_dur);
    let audio_duration_s = if has_audio {
        audio_dur.or(container_dur)
    } else {
        None
    };

    if width == 0 || height == 0 {
        return Err(EvalError::Metric(format!(
            "ffprobe found no valid video stream in {}",
            path.display()
        )));
    }

    Ok(Some(VideoProbeInfo {
        width,
        height,
        video_duration_s,
        nb_frames,
        fps,
        has_audio,
        audio_duration_s,
        audio_channels,
    }))
}

/// Extract bounded, evenly spaced RGB keyframes (explicitly including frame `0` and the last /
/// near-end frame) + optional PCM audio (preserving mono or stereo channels) from `path`.
///
/// Gracefully returns [`VideoExtractionOutcome::ToolUnavailable`] if `ffprobe` or `ffmpeg` is not
/// installed on `PATH`.
pub fn extract_video_data(path: &Path, cfg: &VideoEvalConfig) -> Result<VideoExtractionOutcome> {
    let Some(probe) = probe_video_file(path, cfg.ffmpeg_timeout_secs)? else {
        return Ok(VideoExtractionOutcome::ToolUnavailable(
            "ffprobe not found on PATH".to_owned(),
        ));
    };

    let target_n = cfg.keyframe_count.clamp(1, MAX_VIDEO_KEYFRAMES);
    let effective_n = probe
        .nb_frames
        .map(|nf| (nf as usize).min(target_n).max(1))
        .unwrap_or(target_n);
    let max_side = cfg.max_frame_side.clamp(32, 2048);

    let scale_expr = format!(
        "scale='min({max_side},iw)':'min({max_side},ih)':force_original_aspect_ratio=decrease"
    );
    // Sample evenly spaced endpoints across `[0, last_frame]` (or `[0, dur - frame_dt]` when
    // `nb_frames` is unavailable) so frame 0 and the clip ending are always inspected rather than
    // skipped by `fps=N/dur` bin centers.
    let (vf, use_vfr) = if effective_n > 1
        && let Some(total) = probe.nb_frames
        && total > effective_n as u64
    {
        let mut expr_terms = Vec::with_capacity(effective_n);
        let mut last_idx = None;
        for k in 0..effective_n {
            let idx = (((k as f64) * ((total - 1) as f64)) / ((effective_n - 1) as f64))
                .round() as u64;
            if last_idx != Some(idx) {
                expr_terms.push(format!("eq(n,{idx})"));
                last_idx = Some(idx);
            }
        }
        (
            format!("select='{}',{scale_expr}", expr_terms.join("+")),
            true,
        )
    } else if effective_n > 1
        && probe.nb_frames.is_none()
        && let Some(dur) = probe.video_duration_s
        && dur > 0.05
    {
        let frame_dt = probe
            .fps
            .filter(|f| *f > 0.0 && f.is_finite())
            .map_or(1.0 / 24.0, |f| 1.0 / f);
        let span = (dur - frame_dt).max(dur * 0.90).max(0.01);
        let step = (span / ((effective_n - 1) as f64) - 1e-4).max(1e-4);
        (
            format!(
                "setpts=PTS-STARTPTS,select='eq(n,0)+gte(t,selected_n*{step:.6})',{scale_expr}"
            ),
            true,
        )
    } else {
        (scale_expr, false)
    };

    let tmp_dir = tempfile::Builder::new()
        .prefix("cozy_eval_video_")
        .tempdir()?;
    let frame_pattern = tmp_dir.path().join("frame_%03d.png");
    let safe_input = safe_ffmpeg_input_path(path);

    let mut frame_args: Vec<OsString> = vec![
        OsString::from("-v"),
        OsString::from("error"),
        OsString::from("-nostdin"),
        OsString::from("-protocol_whitelist"),
        OsString::from("file"),
        OsString::from("-format_whitelist"),
        OsString::from(ALLOWED_FFMPEG_FORMATS),
        OsString::from("-i"),
        safe_input.clone(),
        OsString::from("-an"),
    ];
    if use_vfr {
        frame_args.push(OsString::from("-vsync"));
        frame_args.push(OsString::from("vfr"));
    }
    frame_args.extend([
        OsString::from("-vf"),
        OsString::from(vf),
        OsString::from("-frames:v"),
        OsString::from(effective_n.to_string()),
        frame_pattern.into_os_string(),
    ]);

    let timeout = Duration::from_secs(cfg.ffmpeg_timeout_secs.max(1));
    let frame_res = match run_tool_bounded("ffmpeg", &frame_args, timeout)? {
        ToolRun::NotInstalled(msg) => return Ok(VideoExtractionOutcome::ToolUnavailable(msg)),
        ToolRun::Completed(out) => out,
    };
    if frame_res.timed_out {
        return Err(EvalError::Metric(format!(
            "ffmpeg keyframe extraction timed out on {}",
            path.display()
        )));
    }
    if frame_res.exit_code != Some(0) {
        return Err(EvalError::Metric(format!(
            "ffmpeg keyframe extraction failed on {} (exit {:?}): {}",
            path.display(),
            frame_res.exit_code,
            frame_res.stderr.trim()
        )));
    }

    let mut frame_paths: Vec<_> = fs::read_dir(tmp_dir.path())?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|s| s.to_str())
                .is_some_and(|n| n.starts_with("frame_") && n.ends_with(".png"))
        })
        .collect();
    frame_paths.sort();

    if frame_paths.is_empty() {
        return Err(EvalError::Metric(format!(
            "ffmpeg extracted 0 keyframes from {}",
            path.display()
        )));
    }

    let mut keyframes = Vec::with_capacity(frame_paths.len());
    for fp in &frame_paths {
        let (w, h, rgb) = decode_image_file_rgb(fp)?;
        keyframes.push(RgbImage::new(w as usize, h as usize, rgb)?);
    }

    let sr = cfg.audio_sample_rate.clamp(8_000, 48_000);
    let max_secs = cfg.max_audio_seconds.clamp(1.0, 600.0);
    let audio_channels = probe.audio_channels.unwrap_or(1).clamp(1, 2);
    let mut audio_pcm = Vec::new();

    if probe.has_audio {
        let pcm_path = tmp_dir.path().join("audio.f32");
        let audio_args: Vec<OsString> = vec![
            OsString::from("-v"),
            OsString::from("error"),
            OsString::from("-nostdin"),
            OsString::from("-protocol_whitelist"),
            OsString::from("file"),
            OsString::from("-format_whitelist"),
            OsString::from(ALLOWED_FFMPEG_FORMATS),
            OsString::from("-i"),
            safe_input,
            OsString::from("-vn"),
            OsString::from("-ac"),
            OsString::from(audio_channels.to_string()),
            OsString::from("-ar"),
            OsString::from(sr.to_string()),
            OsString::from("-t"),
            OsString::from(format!("{max_secs:.3}")),
            OsString::from("-f"),
            OsString::from("f32le"),
            pcm_path.as_os_str().to_os_string(),
        ];

        let audio_res = match run_tool_bounded("ffmpeg", &audio_args, timeout)? {
            ToolRun::NotInstalled(msg) => return Ok(VideoExtractionOutcome::ToolUnavailable(msg)),
            ToolRun::Completed(out) => out,
        };
        if audio_res.timed_out {
            return Err(EvalError::Metric(format!(
                "ffmpeg audio decode timed out on {}",
                path.display()
            )));
        }
        if audio_res.exit_code != Some(0) {
            return Err(EvalError::Metric(format!(
                "ffmpeg audio decode failed on {} (exit {:?}): {}",
                path.display(),
                audio_res.exit_code,
                audio_res.stderr.trim()
            )));
        }
        if !pcm_path.is_file() {
            return Err(EvalError::Metric(format!(
                "ffmpeg audio decode produced no PCM output for {}",
                path.display()
            )));
        }
        let max_bytes = ((sr as f64 * (max_secs + 1.0)).ceil() as usize)
            .saturating_mul(audio_channels as usize)
            .saturating_mul(4);
        let raw = read_file_capped(&pcm_path, max_bytes)?;
        audio_pcm.reserve(raw.len() / 4);
        for &chunk in raw.as_chunks::<4>().0 {
            audio_pcm.push(f32::from_le_bytes(chunk));
        }
    }

    Ok(VideoExtractionOutcome::Extracted(ExtractedVideoData {
        probe,
        keyframes,
        audio_pcm,
        audio_sample_rate: sr,
        audio_channels,
    }))
}

/// End-to-end helper: extract keyframes + audio from a video file, compute pure-Rust video and
/// audio quality metrics, and return both the metrics and extracted keyframes (for filmstrip
/// rendering / VLM judging / FaceID scoring).
///
/// Returns `Ok(None)` cleanly if `ffmpeg`/`ffprobe` is not installed.
pub fn evaluate_video_file(
    path: &Path,
    cfg: &VideoEvalConfig,
) -> Result<Option<(VideoQualityMetrics, Vec<RgbImage>)>> {
    match extract_video_data(path, cfg)? {
        VideoExtractionOutcome::ToolUnavailable(_) => Ok(None),
        VideoExtractionOutcome::Extracted(data) => {
            let mut metrics = compute_video_frame_metrics(
                &data.keyframes,
                data.probe.video_duration_s,
                Some((data.probe.width, data.probe.height)),
                cfg,
            )?;
            metrics.audio = Some(if data.probe.has_audio {
                compute_audio_metrics_with_channels(
                    &data.audio_pcm,
                    data.audio_sample_rate,
                    data.audio_channels,
                    data.probe.video_duration_s,
                    data.probe.audio_duration_s,
                    cfg,
                )
            } else {
                AudioQualityMetrics::absent()
            });
            Ok(Some((metrics, data.keyframes)))
        }
    }
}

// ---------------------------------------------------------------------------
// Internal Math & Subprocess Helpers
// ---------------------------------------------------------------------------

struct ToolOutput {
    exit_code: Option<i32>,
    stdout: String,
    stderr: String,
    timed_out: bool,
}

enum ToolRun {
    NotInstalled(String),
    Completed(ToolOutput),
}

fn run_tool_bounded(program: &str, args: &[OsString], timeout: Duration) -> Result<ToolRun> {
    let mut child = match Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(e) if e.kind() == ErrorKind::NotFound => {
            return Ok(ToolRun::NotInstalled(format!(
                "`{program}` binary not found on PATH"
            )));
        }
        Err(e) => {
            return Err(EvalError::Metric(format!(
                "failed to spawn `{program}`: {e}"
            )));
        }
    };

    let (tx_out, rx_out) = mpsc::channel();
    if let Some(pipe) = child.stdout.take() {
        thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = pipe
                .take(MAX_SUBPROCESS_CAPTURE_BYTES as u64)
                .read_to_end(&mut buf);
            let _ = tx_out.send(buf);
        });
    } else {
        let _ = tx_out.send(Vec::new());
    }

    let (tx_err, rx_err) = mpsc::channel();
    if let Some(pipe) = child.stderr.take() {
        thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = pipe
                .take(MAX_SUBPROCESS_CAPTURE_BYTES as u64)
                .read_to_end(&mut buf);
            let _ = tx_err.send(buf);
        });
    } else {
        let _ = tx_err.send(Vec::new());
    }

    let start = Instant::now();
    loop {
        match child.try_wait()? {
            Some(status) => {
                let out_bytes = rx_out
                    .recv_timeout(Duration::from_secs(2))
                    .unwrap_or_default();
                let err_bytes = rx_err
                    .recv_timeout(Duration::from_secs(2))
                    .unwrap_or_default();
                return Ok(ToolRun::Completed(ToolOutput {
                    exit_code: status.code(),
                    stdout: String::from_utf8_lossy(&out_bytes).into_owned(),
                    stderr: String::from_utf8_lossy(&err_bytes).into_owned(),
                    timed_out: false,
                }));
            }
            None => {
                if start.elapsed() >= timeout {
                    let _ = child.kill();
                    let _ = child.wait();
                    let out_bytes = rx_out
                        .recv_timeout(Duration::from_millis(250))
                        .unwrap_or_default();
                    let err_bytes = rx_err
                        .recv_timeout(Duration::from_millis(250))
                        .unwrap_or_default();
                    return Ok(ToolRun::Completed(ToolOutput {
                        exit_code: None,
                        stdout: String::from_utf8_lossy(&out_bytes).into_owned(),
                        stderr: String::from_utf8_lossy(&err_bytes).into_owned(),
                        timed_out: true,
                    }));
                }
                thread::sleep(Duration::from_millis(20));
            }
        }
    }
}

fn read_file_capped(path: &Path, max_bytes: usize) -> Result<Vec<u8>> {
    let f = fs::File::open(path)?;
    let mut buf = Vec::new();
    f.take(max_bytes as u64).read_to_end(&mut buf)?;
    Ok(buf)
}

fn normalized_rgb_l1(a: &RgbImage, b: &RgbImage) -> f64 {
    let n = a.data.len().min(b.data.len());
    if n == 0 {
        return 0.0;
    }
    let sum: f64 = a.data[..n]
        .iter()
        .zip(&b.data[..n])
        .map(|(&x, &y)| (f64::from(x) - f64::from(y)).abs() / 255.0)
        .sum();
    sum / (n as f64)
}

fn population_stddev(values: &[f64]) -> f64 {
    if values.len() < 2 {
        return 0.0;
    }
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let var = values
        .iter()
        .map(|&v| {
            let d = v - mean;
            d * d
        })
        .sum::<f64>()
        / n;
    var.max(0.0).sqrt()
}

fn linear_to_dbfs(amp: f64) -> f64 {
    if !amp.is_finite() || amp <= 1e-6 {
        SILENCE_DBFS_FLOOR
    } else {
        (20.0 * amp.log10()).clamp(SILENCE_DBFS_FLOOR, 6.0)
    }
}

fn parse_json_f64(v: &Value) -> Option<f64> {
    v.as_f64()
        .or_else(|| v.as_str().and_then(|s| s.trim().parse::<f64>().ok()))
        .filter(|x| x.is_finite())
}

fn parse_json_u64(v: &Value) -> Option<u64> {
    v.as_u64()
        .or_else(|| v.as_str().and_then(|s| s.trim().parse::<u64>().ok()))
}

fn parse_rational_fps(raw: &str) -> Option<f64> {
    let trimmed = raw.trim();
    if let Some((num_s, den_s)) = trimmed.split_once('/') {
        let num = num_s.trim().parse::<f64>().ok()?;
        let den = den_s.trim().parse::<f64>().ok()?;
        if den > 0.0 && num > 0.0 && (num / den).is_finite() {
            return Some(num / den);
        }
        None
    } else {
        trimmed
            .parse::<f64>()
            .ok()
            .filter(|v| *v > 0.0 && v.is_finite())
    }
}

#[inline]
fn set_rgb(buf: &mut [u8], width: usize, height: usize, x: usize, y: usize, rgb: [u8; 3]) {
    if x < width && y < height {
        let i = (y * width + x) * 3;
        buf[i] = rgb[0];
        buf[i + 1] = rgb[1];
        buf[i + 2] = rgb[2];
    }
}

fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}
