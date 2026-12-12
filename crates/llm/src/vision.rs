//! Multimodal vision / video-frame conditioning (`libmtmd`) and exact Qwen3-VL / MiniMax-H3
//! prompt & per-token modality-tag construction.
//!
//! This module is 100% safe Rust (zero `unsafe` blocks); live `libmtmd` C-ABI calls live behind
//! [`crate::ffi::mtmd_bridge`].

use std::path::{Path, PathBuf};

use base64::Engine as _;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::ffi::mtmd_bridge::{
    OwnedMtmdBitmap, OwnedMtmdChunks, OwnedMtmdContext, RawChunkSpan,
};
use crate::ffi::{LlamaToken, MtmdInputChunkType};

/// MiniMax-H3 per-token modality tag for vision tokens (`<|vision_start|>`, `<|image_pad|>`,
/// `<|video_pad|>`, `<|vision_end|>`). Matches `video_tag = 0` in `encoders.py`.
pub const TOKEN_TAG_VISION: u8 = 0;

/// MiniMax-H3 per-token modality tag for text tokens (reference labels, timestamps, prompt).
/// Matches `text_tag = 1` in `encoders.py`.
pub const TOKEN_TAG_TEXT: u8 = 1;

/// Default `libmtmd` media placeholder marker (`mtmd_default_marker()`).
pub const DEFAULT_MEDIA_MARKER: &str = "<__media__>";

/// Qwen3-VL special vision boundary & pad token strings.
pub const VISION_START_TOKEN: &str = "<|vision_start|>";
pub const VISION_END_TOKEN: &str = "<|vision_end|>";
pub const IMAGE_PAD_TOKEN: &str = "<|image_pad|>";
pub const VIDEO_PAD_TOKEN: &str = "<|video_pad|>";

/// Canonical Qwen-Image 2.1 Qwen3-VL system prompt prefix dropped via dynamic `drop_idx`.
pub const QWEN_IMAGE_2_SYS_PREFIX: &str =
    "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n";

/// Default MiniMax-H3 / Qwen3-VL video conditioning sample rate (2 frames per second).
pub const DEFAULT_VIDEO_SAMPLE_FPS: f64 = 2.0;

/// Default Qwen3-VL temporal patch merge size (2 consecutive frames per vision block).
pub const DEFAULT_TEMPORAL_PATCH_SIZE: usize = 2;

/// Errors raised during multimodal image/video validation, prompt construction, or `libmtmd` calls.
#[derive(Debug, thiserror::Error)]
pub enum VisionError {
    #[error("invalid RGB image: {0}")]
    InvalidImage(String),
    #[error("invalid video specification: {0}")]
    InvalidVideo(String),
    #[error("invalid Qwen3-VL multimodal prompt configuration: {0}")]
    InvalidPrompt(String),
    #[error("token tag alignment mismatch: {0}")]
    TagAlignment(String),
    #[error("libmtmd unavailable: {0}")]
    MtmdUnavailable(String),
    #[error("libmtmd error: {0}")]
    Mtmd(String),
}

/// Validated tightly-packed RGB24 image or video frame (`width * height * 3` bytes).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RgbImage {
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<u8>,
    pub id: Option<String>,
    pub is_video_frame: bool,
    pub mergeable: bool,
}

impl RgbImage {
    /// Construct and validate an RGB24 image buffer (`rgb.len() == width * height * 3`).
    pub fn new(width: u32, height: u32, rgb: Vec<u8>) -> Result<Self, VisionError> {
        if width == 0 || height == 0 {
            return Err(VisionError::InvalidImage(format!(
                "image dimensions must be positive, got {width}x{height}"
            )));
        }
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|px| px.checked_mul(3))
            .ok_or_else(|| {
                VisionError::InvalidImage(format!("image dimensions overflow: {width}x{height}"))
            })?;
        if rgb.len() != expected {
            return Err(VisionError::InvalidImage(format!(
                "RGB byte length {} does not match {width}x{height}x3 ({expected})",
                rgb.len()
            )));
        }
        Ok(Self {
            width,
            height,
            rgb,
            id: None,
            is_video_frame: false,
            mergeable: false,
        })
    }

    /// Mark this bitmap as a temporal-mergeable video frame (`mtmd_bitmap_set_is_video(true)` +
    /// `mtmd_bitmap_set_mergeable(true)`).
    pub fn as_video_frame(mut self) -> Self {
        self.is_video_frame = true;
        self.mergeable = true;
        self
    }

    /// Attach an optional cache/content ID (e.g. SHA-256 hex digest).
    pub fn with_id(mut self, id: impl Into<String>) -> Self {
        self.id = Some(id.into());
        self
    }

    /// Convert into an owned `libmtmd` bitmap handle.
    pub fn to_mtmd_bitmap(&self) -> Result<OwnedMtmdBitmap, VisionError> {
        OwnedMtmdBitmap::from_rgb(
            self.width,
            self.height,
            &self.rgb,
            self.id.as_deref(),
            self.is_video_frame,
            self.mergeable,
        )
        .map_err(|msg| {
            if crate::ffi::mtmd_bridge::is_linked() {
                VisionError::Mtmd(msg)
            } else {
                VisionError::MtmdUnavailable(msg)
            }
        })
    }
}

/// Qwen3-VL / MiniMax-H3 presentation mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Qwen3VlPromptMode {
    /// Text-to-video/audio: verbatim prompt only, zero references, all tokens tagged `1`.
    T2Va,
    /// First/last keyframe conditioning: `<Picture i>: ` + vision block (`tag=0`), then prompt.
    Fl2Va,
    /// Multi-reference conditioning: `<Audio j>: ` (text-only BEFORE `<Video k>: `),
    /// `<Picture i>: `, `<Video k>: ` with 2 fps timestamped frame pairs, then prompt verbatim.
    Ref2Va,
    /// MiniMax-H3-Image reference conditioning (`Diffusers::MiniMaxH3ImageEditTextEncoderStep`):
    /// `Picture i: ` (no angle brackets, `tag=1`) + image vision block (`tag=0`) per reference,
    /// then prompt verbatim (`tag=1`, where prompt mentions use `<Picture i>`).
    #[serde(rename = "minimax_h3_image")]
    MinimaxH3Image,
    /// Qwen-Image 2.1 T2I & TI2I chat template with canonical system prefix and optional
    /// `<image1>{media_marker} ... <imageN>{media_marker}` reference-image prefix.
    #[serde(rename = "qwen_image_2")]
    QwenImage2,
}

impl Qwen3VlPromptMode {
    pub fn parse(s: &str) -> Result<Self, VisionError> {
        match s {
            "t2va" | "t2va_turbo" => Ok(Self::T2Va),
            "fl2va" | "fl2va_turbo" | "fl2va_regenerate" => Ok(Self::Fl2Va),
            "ref2va" | "ref2va_turbo" => Ok(Self::Ref2Va),
            "minimax_h3_image" => Ok(Self::MinimaxH3Image),
            "qwen_image_2" => Ok(Self::QwenImage2),
            other => Err(VisionError::InvalidPrompt(format!(
                "unsupported qwen3vl_mode `{other}` (expected `t2va`, `fl2va`, `ref2va`, `minimax_h3_image`, or `qwen_image_2`)"
            ))),
        }
    }
}

/// Schedule of sampled frame indices and per-pair block timestamps produced by
/// [`sample_video_condition_frames`].
#[derive(Clone, Debug, PartialEq)]
pub struct SampledVideoSchedule {
    /// Source frame indices selected at `sample_fps` (deduplicated, in ascending order).
    pub frame_indices: Vec<usize>,
    /// Padded frame indices of length divisible by `temporal_patch` (last frame repeated if odd).
    pub padded_frame_indices: Vec<usize>,
    /// Midpoint timestamp (seconds) for each merged temporal block.
    pub block_timestamps: Vec<f64>,
}

/// Format a video-pair midpoint timestamp using exact IEEE-754 round-half-to-even (`<{ts:.1f} seconds>`),
/// matching Python's `f"<{timestamp:.1f} seconds>"` in Diffusers MiniMax-H3 (`encoders.py:603`).
///
/// At 2 fps (`dt = 0.5 s`), frame pairs `(0, 1)`, `(2, 3)`, `(4, 5)` have midpoints `0.25`, `1.25`,
/// `2.25`, which round half-to-even to `<0.2 seconds>`, `<1.2 seconds>`, `<2.2 seconds>` (never
/// `<0.3 seconds>`).
pub fn format_qwen3vl_timestamp(ts: f64) -> String {
    // Normalize negative zero so `-0.0` always renders as `<0.0 seconds>`.
    let normalized = if ts == 0.0 { 0.0 } else { ts };
    format!("<{normalized:.1} seconds>")
}

/// Sample conditioning frames from a reference video and compute per-pair timestamps.
///
/// Mirrors Diffusers 0.40.0 `MiniMaxH3Ref2VATextEncoderStep._sample_video_condition_frames`
/// (`encoders.py:442-483`):
/// - Walks `cursor = 0.0` by `stride = source_fps / sample_fps`, selecting `round_ties_even(cursor)`
///   while `< total_frames` and deduplicating consecutive equal indices.
/// - Requires at least `temporal_patch` sampled frames.
/// - Assigns sampled timestamps `[0 / sample_fps, 1 / sample_fps, ...]`, repeats the last frame
///   and timestamp to reach a multiple of `temporal_patch`, and labels each group with the mean of
///   its first and last timestamp.
pub fn sample_video_condition_frames(
    total_frames: usize,
    source_fps: f64,
    sample_fps: f64,
    temporal_patch: usize,
) -> Result<SampledVideoSchedule, VisionError> {
    if total_frames == 0 {
        return Err(VisionError::InvalidVideo(
            "reference video must contain at least 1 frame".into(),
        ));
    }
    if !source_fps.is_finite() || source_fps <= 0.0 {
        return Err(VisionError::InvalidVideo(format!(
            "source_fps must be finite and > 0, got {source_fps}"
        )));
    }
    if !sample_fps.is_finite() || sample_fps <= 0.0 {
        return Err(VisionError::InvalidVideo(format!(
            "sample_fps must be finite and > 0, got {sample_fps}"
        )));
    }
    if temporal_patch == 0 {
        return Err(VisionError::InvalidVideo(
            "temporal_patch must be >= 1".into(),
        ));
    }

    let stride = source_fps / sample_fps;
    let mut indices: Vec<usize> = Vec::new();
    let mut cursor = 0.0_f64;
    loop {
        let idx_f = cursor.round_ties_even();
        if idx_f < 0.0 || !idx_f.is_finite() {
            break;
        }
        let idx = idx_f as usize;
        if idx >= total_frames {
            break;
        }
        if indices.last().is_none_or(|&prev| idx > prev) {
            indices.push(idx);
        }
        cursor += stride;
    }

    if indices.len() < temporal_patch {
        let minimum = (((temporal_patch - 1) as f64) * stride).round_ties_even() as usize + 1;
        return Err(VisionError::InvalidVideo(format!(
            "reference video read at {sample_fps} fps with temporal_patch={temporal_patch} requires at least {minimum} frames at {source_fps} fps, got {total_frames}"
        )));
    }

    let mut timestamps: Vec<f64> = (0..indices.len())
        .map(|i| (i as f64) / sample_fps)
        .collect();
    let mut padded_indices = indices.clone();
    let rem = timestamps.len() % temporal_patch;
    if rem != 0 {
        let pad = temporal_patch - rem;
        let last_ts = *timestamps.last().expect("non-empty timestamps");
        let last_idx = *padded_indices.last().expect("non-empty indices");
        timestamps.extend(std::iter::repeat_n(last_ts, pad));
        padded_indices.extend(std::iter::repeat_n(last_idx, pad));
    }

    let block_timestamps = timestamps
        .chunks_exact(temporal_patch)
        .map(|grp| (grp[0] + grp[temporal_patch - 1]) / 2.0)
        .collect();

    Ok(SampledVideoSchedule {
        frame_indices: indices,
        padded_frame_indices: padded_indices,
        block_timestamps,
    })
}

/// Compute per-pair block timestamps directly from already-sampled video frames at `sample_fps`
/// (or explicit per-frame timestamps when supplied).
pub fn video_block_timestamps_from_frames(
    num_sampled_frames: usize,
    sample_fps: f64,
    temporal_patch: usize,
    explicit_timestamps: Option<&[f64]>,
) -> Result<(Vec<usize>, Vec<f64>), VisionError> {
    if temporal_patch == 0 {
        return Err(VisionError::InvalidVideo(
            "temporal_patch must be >= 1".into(),
        ));
    }
    if num_sampled_frames < temporal_patch {
        return Err(VisionError::InvalidVideo(format!(
            "video requires at least {temporal_patch} sampled frames, got {num_sampled_frames}"
        )));
    }
    let mut timestamps = if let Some(ts) = explicit_timestamps {
        if ts.len() != num_sampled_frames {
            return Err(VisionError::InvalidVideo(format!(
                "explicit timestamp count ({}) must match sampled frame count ({num_sampled_frames})",
                ts.len()
            )));
        }
        for &t in ts {
            if !t.is_finite() || t < 0.0 {
                return Err(VisionError::InvalidVideo(format!(
                    "frame timestamp must be finite and >= 0, got {t}"
                )));
            }
        }
        ts.to_vec()
    } else {
        if !sample_fps.is_finite() || sample_fps <= 0.0 {
            return Err(VisionError::InvalidVideo(format!(
                "sample_fps must be finite and > 0, got {sample_fps}"
            )));
        }
        (0..num_sampled_frames)
            .map(|i| (i as f64) / sample_fps)
            .collect()
    };

    let mut padded_indices: Vec<usize> = (0..num_sampled_frames).collect();
    let rem = timestamps.len() % temporal_patch;
    if rem != 0 {
        let pad = temporal_patch - rem;
        let last_ts = *timestamps.last().expect("non-empty");
        let last_idx = *padded_indices.last().expect("non-empty");
        timestamps.extend(std::iter::repeat_n(last_ts, pad));
        padded_indices.extend(std::iter::repeat_n(last_idx, pad));
    }

    let block_timestamps = timestamps
        .chunks_exact(temporal_patch)
        .map(|grp| (grp[0] + grp[temporal_patch - 1]) / 2.0)
        .collect();

    Ok((padded_indices, block_timestamps))
}

/// Reference descriptor for [`build_qwen3vl_multimodal_prompt`].
#[derive(Clone, Debug, PartialEq)]
pub enum Qwen3VlReferenceSpec {
    /// Standalone audio reference (`<Audio j>: ` text-only; waveform never enters Qwen3-VL).
    Audio,
    /// Image reference or FL2VA keyframe (`<Picture i>: ` + vision block).
    Image,
    /// Video reference (`<Audio j>: ` before `<Video k>: ` when `has_audio == true`, followed by
    /// one `<{ts:.1f} seconds>` + vision block per temporal frame pair).
    Video {
        /// Whether this reference video carries a soundtrack (`<Audio j>: ` emitted BEFORE `<Video k>: `).
        has_audio: bool,
        /// Number of frames (either pre-sampled at `sample_fps` or at `source_fps` when set).
        num_frames: usize,
        /// Optional source frame rate (e.g., `Some(24.0)`). When `None`, `num_frames` are treated
        /// as already sampled at `sample_fps`.
        source_fps: Option<f64>,
        /// Conditioning sample rate (defaults to `2.0` fps).
        sample_fps: f64,
        /// Temporal patch size (defaults to `2` frames per merged vision block).
        temporal_patch: usize,
        /// Optional explicit timestamps for already-sampled frames.
        explicit_timestamps: Option<Vec<f64>>,
    },
}

impl Qwen3VlReferenceSpec {
    /// Convenience constructor for a 2 fps video reference with pre-sampled frames.
    pub fn video_2fps(num_sampled_frames: usize, has_audio: bool) -> Self {
        Self::Video {
            has_audio,
            num_frames: num_sampled_frames,
            source_fps: None,
            sample_fps: DEFAULT_VIDEO_SAMPLE_FPS,
            temporal_patch: DEFAULT_TEMPORAL_PATCH_SIZE,
            explicit_timestamps: None,
        }
    }

    /// Convenience constructor for a source-rate (e.g. 24 fps) video reference sampled at 2 fps.
    pub fn video_from_source(total_frames: usize, source_fps: f64, has_audio: bool) -> Self {
        Self::Video {
            has_audio,
            num_frames: total_frames,
            source_fps: Some(source_fps),
            sample_fps: DEFAULT_VIDEO_SAMPLE_FPS,
            temporal_patch: DEFAULT_TEMPORAL_PATCH_SIZE,
            explicit_timestamps: None,
        }
    }
}

/// Ordered prompt segment produced by [`build_qwen3vl_multimodal_prompt`].
#[derive(Clone, Debug, PartialEq)]
pub enum PromptSegment {
    /// Plain text segment (label, timestamp, or verbatim user prompt). Tagged `TOKEN_TAG_TEXT (1)`.
    Text { text: String, tag: u8 },
    /// Single image vision block (`<Picture i>: `). Tagged `TOKEN_TAG_VISION (0)`.
    ImageVision {
        /// 1-based picture index (`<Picture i>`).
        picture_index: usize,
        /// 0-based index into the flat `mtmd` bitmap list.
        bitmap_index: usize,
        tag: u8,
    },
    /// Merged video frame-pair vision block (`<Video k>: `). Tagged `TOKEN_TAG_VISION (0)`.
    VideoPairVision {
        /// 1-based video index (`<Video k>`).
        video_index: usize,
        /// 0-based temporal pair index within this video.
        pair_index: usize,
        /// Midpoint timestamp in seconds used for the immediately preceding `<{ts:.1f} seconds>`.
        timestamp_sec: f64,
        /// 0-based indices into the flat `mtmd` bitmap list (one per frame in the temporal patch).
        bitmap_indices: Vec<usize>,
        /// Source frame indices mapped into this temporal pair.
        source_frame_indices: Vec<usize>,
        tag: u8,
    },
}

impl PromptSegment {
    pub const fn tag(&self) -> u8 {
        match self {
            Self::Text { tag, .. }
            | Self::ImageVision { tag, .. }
            | Self::VideoPairVision { tag, .. } => *tag,
        }
    }

    pub const fn is_vision(&self) -> bool {
        matches!(
            self,
            Self::ImageVision { .. } | Self::VideoPairVision { .. }
        )
    }
}

/// Output of [`build_qwen3vl_multimodal_prompt`]: exact prompt text for `libmtmd`, ordered segments,
/// per-video sampled frame schedules, and tokenizer flags (`add_special_tokens = false`, no chat template).
#[derive(Clone, Debug, PartialEq)]
pub struct Qwen3VlPromptPlan {
    pub mode: Qwen3VlPromptMode,
    /// Exact prompt text with `media_marker` placeholders (NO chat template).
    pub prompt_text: String,
    /// Ordered text and vision segments preserving exact MiniMax-H3 modality tagging.
    pub segments: Vec<PromptSegment>,
    /// Always `false` for Qwen3-VL / MiniMax-H3 conditioning (`add_special_tokens=False`).
    pub add_special_tokens: bool,
    /// Always `true` so special tokens / media markers are recognized.
    pub parse_special: bool,
    /// Always `false` for Qwen3-VL / MiniMax-H3 conditioning (no chat template).
    pub use_chat_template: bool,
    /// Total number of `mtmd_bitmap` entries expected to match `media_marker` occurrences.
    pub media_bitmap_count: usize,
    pub audio_count: usize,
    pub picture_count: usize,
    pub video_count: usize,
    /// Per-video padded frame index sequences (in video reference order) for bitmap construction.
    pub video_padded_frame_indices: Vec<Vec<usize>>,
}

impl Qwen3VlPromptPlan {
    /// Align per-token modality tags (`0` = vision block including `<|vision_start|>`/`<|vision_end|>`,
    /// `1` = text) given the token count of each text segment and each vision block.
    pub fn align_token_tags(
        &self,
        text_token_counts: &[usize],
        vision_block_token_counts: &[usize],
    ) -> Result<Vec<u8>, VisionError> {
        let expected_text = self.segments.iter().filter(|s| !s.is_vision()).count();
        let expected_vision = self.segments.iter().filter(|s| s.is_vision()).count();
        if text_token_counts.len() != expected_text {
            return Err(VisionError::TagAlignment(format!(
                "expected {expected_text} text segment token counts, got {}",
                text_token_counts.len()
            )));
        }
        if vision_block_token_counts.len() != expected_vision {
            return Err(VisionError::TagAlignment(format!(
                "expected {expected_vision} vision block token counts, got {}",
                vision_block_token_counts.len()
            )));
        }

        let total: usize = text_token_counts
            .iter()
            .chain(vision_block_token_counts.iter())
            .sum();
        let mut tags = Vec::with_capacity(total);
        let mut t_idx = 0usize;
        let mut v_idx = 0usize;
        for seg in &self.segments {
            if seg.is_vision() {
                let n = vision_block_token_counts[v_idx];
                v_idx += 1;
                tags.extend(std::iter::repeat_n(seg.tag(), n));
            } else {
                let n = text_token_counts[t_idx];
                t_idx += 1;
                tags.extend(std::iter::repeat_n(seg.tag(), n));
            }
        }
        Ok(tags)
    }
}

/// Build the exact Qwen3-VL / MiniMax-H3 multimodal prompt string and segment/modality-tag plan.
///
/// Exact parity with Diffusers 0.40.0 `MiniMaxH3TextEncoderStep`, `MiniMaxH3FL2VATextEncoderStep`,
/// and `MiniMaxH3Ref2VATextEncoderStep` (`encoders.py:139-650`):
/// - No chat template (`use_chat_template = false`), `add_special_tokens = false`.
/// - `T2Va`: verbatim `prompt`, zero references, all tokens tagged `TOKEN_TAG_TEXT (1)`.
/// - `Fl2Va`: `<Picture i>: ` (`tag=1`) + image vision block (`tag=0`) per keyframe, then `prompt` verbatim (`tag=1`).
/// - `Ref2Va`: emits in request order:
///   - `<Audio j>: ` (text-only, `tag=1`; emitted BEFORE `<Video k>: ` when a video carries sound)
///   - `<Picture i>: ` (`tag=1`) + image vision block (`tag=0`)
///   - `<Video k>: ` (`tag=1`) + for each 2 fps temporal pair: `<{ts:.1f} seconds>` (round-half-to-even, `tag=1`) + video vision block (`tag=0`)
///   - `prompt` verbatim (`tag=1`).
pub fn build_qwen3vl_multimodal_prompt(
    mode: Qwen3VlPromptMode,
    prompt: &str,
    references: &[Qwen3VlReferenceSpec],
    media_marker: &str,
) -> Result<Qwen3VlPromptPlan, VisionError> {
    if media_marker.is_empty() {
        return Err(VisionError::InvalidPrompt(
            "media_marker must not be empty".into(),
        ));
    }

    match mode {
        Qwen3VlPromptMode::T2Va => {
            if !references.is_empty() {
                return Err(VisionError::InvalidPrompt(format!(
                    "t2va mode does not accept references, got {}",
                    references.len()
                )));
            }
        }
        Qwen3VlPromptMode::Fl2Va => {
            for r in references {
                if !matches!(r, Qwen3VlReferenceSpec::Image) {
                    return Err(VisionError::InvalidPrompt(
                        "fl2va mode only accepts image keyframe references".into(),
                    ));
                }
            }
        }
        Qwen3VlPromptMode::Ref2Va => {}
        Qwen3VlPromptMode::MinimaxH3Image => {
            for r in references {
                if !matches!(r, Qwen3VlReferenceSpec::Image) {
                    return Err(VisionError::InvalidPrompt(
                        "minimax_h3_image mode only accepts image references".into(),
                    ));
                }
            }
        }
        Qwen3VlPromptMode::QwenImage2 => {
            for r in references {
                if !matches!(r, Qwen3VlReferenceSpec::Image) {
                    return Err(VisionError::InvalidPrompt(
                        "qwen_image_2 mode only accepts image references".into(),
                    ));
                }
            }
            let image_count = references.len();
            let mut prompt_text = String::new();
            let mut segments = Vec::new();
            if image_count == 0 {
                prompt_text = format!(
                    "{QWEN_IMAGE_2_SYS_PREFIX}<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
                );
                segments.push(PromptSegment::Text {
                    text: prompt_text.clone(),
                    tag: TOKEN_TAG_TEXT,
                });
            } else {
                let header = format!("{QWEN_IMAGE_2_SYS_PREFIX}<|im_start|>user\n<image1>");
                prompt_text.push_str(&header);
                segments.push(PromptSegment::Text {
                    text: header,
                    tag: TOKEN_TAG_TEXT,
                });
                prompt_text.push_str(media_marker);
                segments.push(PromptSegment::ImageVision {
                    picture_index: 1,
                    bitmap_index: 0,
                    tag: TOKEN_TAG_VISION,
                });
                for n in 2..=image_count {
                    let sep = format!(" <image{n}>");
                    prompt_text.push_str(&sep);
                    segments.push(PromptSegment::Text {
                        text: sep,
                        tag: TOKEN_TAG_TEXT,
                    });
                    prompt_text.push_str(media_marker);
                    segments.push(PromptSegment::ImageVision {
                        picture_index: n,
                        bitmap_index: n - 1,
                        tag: TOKEN_TAG_VISION,
                    });
                }
                let tail = format!("{prompt}<|im_end|>\n<|im_start|>assistant\n");
                prompt_text.push_str(&tail);
                segments.push(PromptSegment::Text {
                    text: tail,
                    tag: TOKEN_TAG_TEXT,
                });
            }
            return Ok(Qwen3VlPromptPlan {
                mode,
                prompt_text,
                segments,
                add_special_tokens: false,
                parse_special: true,
                use_chat_template: true,
                media_bitmap_count: image_count,
                audio_count: 0,
                picture_count: image_count,
                video_count: 0,
                video_padded_frame_indices: Vec::new(),
            });
        }
    }

    let mut prompt_text = String::new();
    let mut segments = Vec::new();
    let mut audio_count = 0usize;
    let mut picture_count = 0usize;
    let mut video_count = 0usize;
    let mut bitmap_cursor = 0usize;
    let mut video_padded_frame_indices = Vec::new();

    for reference in references {
        match reference {
            Qwen3VlReferenceSpec::Audio => {
                audio_count += 1;
                let label = format!("<Audio {audio_count}>: ");
                prompt_text.push_str(&label);
                segments.push(PromptSegment::Text {
                    text: label,
                    tag: TOKEN_TAG_TEXT,
                });
            }
            Qwen3VlReferenceSpec::Image => {
                picture_count += 1;
                let label = if mode == Qwen3VlPromptMode::MinimaxH3Image {
                    format!("Picture {picture_count}: ")
                } else {
                    format!("<Picture {picture_count}>: ")
                };
                prompt_text.push_str(&label);
                segments.push(PromptSegment::Text {
                    text: label,
                    tag: TOKEN_TAG_TEXT,
                });

                prompt_text.push_str(media_marker);
                segments.push(PromptSegment::ImageVision {
                    picture_index: picture_count,
                    bitmap_index: bitmap_cursor,
                    tag: TOKEN_TAG_VISION,
                });
                bitmap_cursor += 1;
            }
            Qwen3VlReferenceSpec::Video {
                has_audio,
                num_frames,
                source_fps,
                sample_fps,
                temporal_patch,
                explicit_timestamps,
            } => {
                // MiniMax-H3 invariant: a video with sound emits `<Audio j>: ` BEFORE `<Video k>: `.
                if *has_audio {
                    audio_count += 1;
                    let audio_label = format!("<Audio {audio_count}>: ");
                    prompt_text.push_str(&audio_label);
                    segments.push(PromptSegment::Text {
                        text: audio_label,
                        tag: TOKEN_TAG_TEXT,
                    });
                }

                let (padded_indices, block_timestamps) = if let Some(src_fps) = source_fps {
                    let sched = sample_video_condition_frames(
                        *num_frames,
                        *src_fps,
                        *sample_fps,
                        *temporal_patch,
                    )?;
                    (sched.padded_frame_indices, sched.block_timestamps)
                } else {
                    video_block_timestamps_from_frames(
                        *num_frames,
                        *sample_fps,
                        *temporal_patch,
                        explicit_timestamps.as_deref(),
                    )?
                };

                video_count += 1;
                let video_label = format!("<Video {video_count}>: ");
                prompt_text.push_str(&video_label);
                segments.push(PromptSegment::Text {
                    text: video_label,
                    tag: TOKEN_TAG_TEXT,
                });

                for (pair_index, (&ts, src_group)) in block_timestamps
                    .iter()
                    .zip(padded_indices.chunks_exact(*temporal_patch))
                    .enumerate()
                {
                    let ts_label = format_qwen3vl_timestamp(ts);
                    prompt_text.push_str(&ts_label);
                    segments.push(PromptSegment::Text {
                        text: ts_label,
                        tag: TOKEN_TAG_TEXT,
                    });

                    let mut bitmap_indices = Vec::with_capacity(*temporal_patch);
                    for _ in 0..*temporal_patch {
                        prompt_text.push_str(media_marker);
                        bitmap_indices.push(bitmap_cursor);
                        bitmap_cursor += 1;
                    }
                    segments.push(PromptSegment::VideoPairVision {
                        video_index: video_count,
                        pair_index,
                        timestamp_sec: ts,
                        bitmap_indices,
                        source_frame_indices: src_group.to_vec(),
                        tag: TOKEN_TAG_VISION,
                    });
                }

                video_padded_frame_indices.push(padded_indices);
            }
        }
    }

    prompt_text.push_str(prompt);
    segments.push(PromptSegment::Text {
        text: prompt.to_owned(),
        tag: TOKEN_TAG_TEXT,
    });

    Ok(Qwen3VlPromptPlan {
        mode,
        prompt_text,
        segments,
        add_special_tokens: false,
        parse_special: true,
        use_chat_template: false,
        media_bitmap_count: bitmap_cursor,
        audio_count,
        picture_count,
        video_count,
        video_padded_frame_indices,
    })
}

/// Derive exact MiniMax-H3 per-token modality tags (`0` = vision, `1` = text) from `libmtmd`
/// `mtmd_tokenize` chunk spans.
///
/// `libmtmd` places `<|vision_start|>` at the end of the text chunk immediately preceding an
/// `Image` chunk and `<|vision_end|>` at the start of the text chunk immediately following an
/// `Image` chunk. MiniMax-H3 (`encoders.py:575-581`) tags the entire `[<|vision_start|>, pad...,
/// <|vision_end|>]` run as `TOKEN_TAG_VISION (0)`. Passing the model's `vision_start_token` and
/// `vision_end_token` IDs reproduces that exact boundary tagging.
pub fn build_token_tags_from_mtmd_chunks(
    spans: &[RawChunkSpan],
    vision_start_token: Option<LlamaToken>,
    vision_end_token: Option<LlamaToken>,
) -> Vec<u8> {
    let total: usize = spans.iter().map(|s| s.n_tokens).sum();
    let mut tags = Vec::with_capacity(total);

    for (idx, span) in spans.iter().enumerate() {
        match span.kind {
            MtmdInputChunkType::Image => {
                tags.extend(std::iter::repeat_n(TOKEN_TAG_VISION, span.n_tokens));
            }
            MtmdInputChunkType::Text | MtmdInputChunkType::Audio => {
                let start_offset = tags.len();
                tags.extend(std::iter::repeat_n(TOKEN_TAG_TEXT, span.n_tokens));

                if span.kind == MtmdInputChunkType::Text && !span.text_tokens.is_empty() {
                    let prev_is_image =
                        idx > 0 && spans[idx - 1].kind == MtmdInputChunkType::Image;
                    let next_is_image = idx + 1 < spans.len()
                        && spans[idx + 1].kind == MtmdInputChunkType::Image;

                    if prev_is_image
                        && let Some(end_id) = vision_end_token
                        && span.text_tokens.first().copied() == Some(end_id)
                    {
                        tags[start_offset] = TOKEN_TAG_VISION;
                    }
                    if next_is_image
                        && let Some(start_id) = vision_start_token
                        && span.text_tokens.last().copied() == Some(start_id)
                        && let Some(last) = tags.last_mut()
                    {
                        *last = TOKEN_TAG_VISION;
                    }
                }
            }
        }
    }

    tags
}

/// Build the Qwen-Image-2 TI2I reference-image prefix (`<image1><__media__> <image2><__media__> ...`)
/// matching `qwen-image-2/qwen_image_2/model.py::_fit_prompt` (`<image{n}><|vision_start|><|image_pad|><|vision_end|>`
/// with each vision span replaced by `libmtmd`'s `media_marker`).
///
/// Returns an empty string when `image_count == 0`.
pub fn build_qwen_image2_ti2i_prefix(image_count: usize, media_marker: &str) -> Result<String, VisionError> {
    if media_marker.is_empty() {
        return Err(VisionError::InvalidPrompt(
            "media_marker must not be empty".into(),
        ));
    }
    if image_count == 0 {
        return Ok(String::new());
    }
    let mut out = String::new();
    for i in 1..=image_count {
        if i > 1 {
            out.push(' ');
        }
        out.push_str(&format!("<image{i}>{media_marker}"));
    }
    Ok(out)
}

/// Format a Qwen-Image-2 chat-template prompt (`<|im_start|>system\n...<|im_end|>\n<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n`)
/// for either T2I (`image_count == 0`) or TI2I (`image_count > 0`) conditioning.
///
/// Matches Diffusers `QwenImage21Pipeline` / `qwen-image-2`:
/// - An empty `user_prompt` is rendered as `" "` so tokenization never collapses the user turn.
/// - When `image_count > 0`, prepends `<image1>{media_marker} ... <imageN>{media_marker}` before
///   the user prompt inside the user turn.
pub fn format_qwen_image2_prompt(
    system_prompt: &str,
    user_prompt: &str,
    image_count: usize,
    media_marker: &str,
) -> Result<String, VisionError> {
    let prefix = build_qwen_image2_ti2i_prefix(image_count, media_marker)?;
    let body = if user_prompt.is_empty() { " " } else { user_prompt };
    Ok(format!(
        "<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n{prefix}{body}<|im_end|>\n<|im_start|>assistant\n"
    ))
}

/// Derive a boolean `image_pad_mask` (`true` for `<|image_pad|>` vision tokens, `false` for all
/// text tokens including `<|vision_start|>` and `<|vision_end|>`) from `libmtmd` chunk spans.
///
/// Unlike [`build_token_tags_from_mtmd_chunks`] (MiniMax-H3, which tags the entire
/// `[<|vision_start|>, pad..., <|vision_end|>]` run as vision), Qwen-Image-2's `image_pad_mask`
/// matches `token == _img_token_id` (`<|image_pad|>`) exclusively.
pub fn build_image_pad_mask_from_mtmd_chunks(
    spans: &[RawChunkSpan],
    image_pad_token: Option<LlamaToken>,
) -> Vec<bool> {
    let total: usize = spans.iter().map(|s| s.n_tokens).sum();
    let mut mask = Vec::with_capacity(total);
    for span in spans {
        match span.kind {
            MtmdInputChunkType::Image => {
                mask.extend(std::iter::repeat_n(true, span.n_tokens));
            }
            MtmdInputChunkType::Text => {
                if let Some(pad_id) = image_pad_token
                    && span.text_tokens.len() == span.n_tokens
                {
                    mask.extend(span.text_tokens.iter().map(|&tok| tok == pad_id));
                } else {
                    mask.extend(std::iter::repeat_n(false, span.n_tokens));
                }
            }
            MtmdInputChunkType::Audio => {
                mask.extend(std::iter::repeat_n(false, span.n_tokens));
            }
        }
    }
    mask
}

// --------------------------------------------------------------------------- Multimodal IPC payloads

/// JSON image payload accepted in `Command::Invoke` (`generate` and `encode_hidden_states`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageInputPayload {
    pub width: u32,
    pub height: u32,
    /// Base64-encoded tightly-packed RGB24 bytes (`width * height * 3`).
    pub rgb_base64: String,
    #[serde(default)]
    pub id: Option<String>,
}

impl ImageInputPayload {
    /// Decode and validate base64 RGB24 bytes into an [`RgbImage`].
    pub fn decode(&self) -> Result<RgbImage, VisionError> {
        let rgb = base64::engine::general_purpose::STANDARD
            .decode(&self.rgb_base64)
            .map_err(|e| VisionError::InvalidImage(format!("decode rgb_base64: {e}")))?;
        let mut img = RgbImage::new(self.width, self.height, rgb)?;
        if let Some(id) = &self.id {
            img = img.with_id(id.clone());
        }
        Ok(img)
    }
}

/// JSON video payload accepted in `Command::Invoke` (`generate` and `encode_hidden_states`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VideoInputPayload {
    /// Ordered RGB24 video frames.
    pub frames: Vec<ImageInputPayload>,
    /// Whether this video carries a soundtrack (`<Audio j>: ` emitted before `<Video k>: `).
    #[serde(default)]
    pub has_audio: bool,
    /// Optional source FPS when `frames` are un-subsampled (e.g. 24.0).
    #[serde(default)]
    pub source_fps: Option<f64>,
    /// Target conditioning FPS (default 2.0).
    #[serde(default = "default_sample_fps")]
    pub sample_fps: f64,
    /// Temporal patch merge count (default 2).
    #[serde(default = "default_temporal_patch")]
    pub temporal_patch: usize,
    /// Optional explicit timestamps for pre-sampled frames.
    #[serde(default)]
    pub timestamps_sec: Option<Vec<f64>>,
}

fn default_sample_fps() -> f64 {
    DEFAULT_VIDEO_SAMPLE_FPS
}

fn default_temporal_patch() -> usize {
    DEFAULT_TEMPORAL_PATCH_SIZE
}

/// Ordered reference entry in `ref2va` / multimodal `Command::Invoke` payloads.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ReferenceInputPayload {
    Audio,
    Image(ImageInputPayload),
    Video(VideoInputPayload),
}

/// Multimodal conditioning payload attached to `GenerationRequest` or `HiddenStateRequest`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct MultimodalPayload {
    /// Optional Qwen3-VL / MiniMax-H3 presentation mode (`"t2va"`, `"fl2va"`, `"ref2va"`).
    /// When omitted, plain `images`/`videos` are prepended with `media_marker` (for `qwen3`
    /// `ask`/`write`/`caption` over images and video frames).
    #[serde(default)]
    pub qwen3vl_mode: Option<Qwen3VlPromptMode>,
    /// Optional ordered references (used by `ref2va` and `fl2va`).
    #[serde(default)]
    pub references: Vec<ReferenceInputPayload>,
    /// Convenience flat list of images (shorthand for `ReferenceInputPayload::Image`).
    #[serde(default)]
    pub images: Vec<ImageInputPayload>,
    /// Convenience flat list of videos (shorthand for `ReferenceInputPayload::Video`).
    #[serde(default)]
    pub videos: Vec<VideoInputPayload>,
    /// Convenience standalone audio count (shorthand for `ReferenceInputPayload::Audio`).
    #[serde(default)]
    pub audio_count: usize,
    /// Optional custom media marker override (defaults to `<__media__>`).
    #[serde(default)]
    pub media_marker: Option<String>,
}

impl MultimodalPayload {
    /// Returns `true` if any multimodal reference, image, video, audio, or Qwen3-VL mode is present.
    pub fn has_media_or_mode(&self) -> bool {
        self.qwen3vl_mode.is_some()
            || !self.references.is_empty()
            || !self.images.is_empty()
            || !self.videos.is_empty()
            || self.audio_count > 0
    }

    /// Total number of raw visual inputs (images + video frames) before temporal padding.
    pub fn raw_visual_count(&self) -> usize {
        let ref_count: usize = self
            .references
            .iter()
            .map(|r| match r {
                ReferenceInputPayload::Audio => 0,
                ReferenceInputPayload::Image(_) => 1,
                ReferenceInputPayload::Video(v) => v.frames.len(),
            })
            .sum();
        let vid_frames: usize = self.videos.iter().map(|v| v.frames.len()).sum();
        ref_count + self.images.len() + vid_frames
    }

    /// Parse optional multimodal fields from an `executor-api` JSON payload object.
    pub fn from_json_object(obj: &serde_json::Map<String, Value>) -> Result<Option<Self>, String> {
        // Security boundary: never allow untrusted request payloads to specify arbitrary local
        // filesystem paths for `mmproj` loading. Projectors are configured via trusted CLI
        // `--mmproj` / `EngineConfig` or `Command::Load`.
        if obj.get("mmproj").is_some_and(|v| !v.is_null())
            || obj.get("mmproj_path").is_some_and(|v| !v.is_null())
        {
            return Err(
                "mmproj/mmproj_path is not permitted in request payloads; configure the vision projector via CLI --mmproj or trusted model load"
                    .into(),
            );
        }

        let has_any = obj.contains_key("qwen3vl_mode")
            || obj.contains_key("references")
            || obj.contains_key("images")
            || obj.contains_key("videos")
            || obj.contains_key("audios")
            || obj.contains_key("audio_count")
            || obj.contains_key("media_marker");
        if !has_any {
            return Ok(None);
        }

        let qwen3vl_mode = match obj.get("qwen3vl_mode") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => {
                Some(Qwen3VlPromptMode::parse(s).map_err(|e| e.to_string())?)
            }
            Some(_) => return Err("qwen3vl_mode must be a string".into()),
        };

        let references: Vec<ReferenceInputPayload> = match obj.get("references") {
            None | Some(Value::Null) => Vec::new(),
            Some(v) => serde_json::from_value(v.clone())
                .map_err(|e| format!("invalid `references` array: {e}"))?,
        };
        let images: Vec<ImageInputPayload> = match obj.get("images") {
            None | Some(Value::Null) => Vec::new(),
            Some(v) => serde_json::from_value(v.clone())
                .map_err(|e| format!("invalid `images` array: {e}"))?,
        };
        let videos: Vec<VideoInputPayload> = match obj.get("videos") {
            None | Some(Value::Null) => Vec::new(),
            Some(v) => serde_json::from_value(v.clone())
                .map_err(|e| format!("invalid `videos` array: {e}"))?,
        };
        let audio_count = if let Some(arr) = obj.get("audios").and_then(Value::as_array) {
            arr.len()
        } else if let Some(n) = obj.get("audio_count").and_then(Value::as_u64) {
            usize::try_from(n).map_err(|_| "audio_count overflow".to_owned())?
        } else {
            0
        };
        let media_marker = obj
            .get("media_marker")
            .and_then(Value::as_str)
            .map(str::to_owned);

        let payload = Self {
            qwen3vl_mode,
            references,
            images,
            videos,
            audio_count,
            media_marker,
        };
        // Validate every image/video eagerly during PrepareRequest (zero GPU work).
        payload
            .validate_media()
            .map_err(|e| e.to_string())?;
        Ok(Some(payload))
    }

    /// Validate all decoded RGB buffers and video frame schedules without touching any GPU.
    pub fn validate_media(&self) -> Result<(), VisionError> {
        let (specs, _) = self.collect_reference_specs_and_bitmaps()?;
        if let Some(mode) = self.qwen3vl_mode {
            let marker = self
                .media_marker
                .as_deref()
                .unwrap_or(DEFAULT_MEDIA_MARKER);
            let _ = build_qwen3vl_multimodal_prompt(mode, "", &specs, marker)?;
        }
        Ok(())
    }

    /// Build the final prompt string, decoded RGB bitmaps (aligned 1:1 with `media_marker`), and
    /// optional [`Qwen3VlPromptPlan`] for `libmtmd`.
    pub fn build_prompt_and_bitmaps(
        &self,
        prompt: &str,
        default_marker: &str,
    ) -> Result<(String, Vec<RgbImage>, Option<Qwen3VlPromptPlan>), VisionError> {
        let marker = self.media_marker.as_deref().unwrap_or(default_marker);
        let (specs, raw_media) = self.collect_reference_specs_and_bitmaps()?;

        if let Some(mode) = self.qwen3vl_mode {
            let plan = build_qwen3vl_multimodal_prompt(mode, prompt, &specs, marker)?;
            let bitmaps = expand_bitmaps_for_plan(&raw_media, &plan.video_padded_frame_indices)?;
            if bitmaps.len() != plan.media_bitmap_count {
                return Err(VisionError::InvalidPrompt(format!(
                    "bitmap count ({}) disagrees with media marker count ({})",
                    bitmaps.len(),
                    plan.media_bitmap_count
                )));
            }
            return Ok((plan.prompt_text.clone(), bitmaps, Some(plan)));
        }

        // Generic multimodal prompt (e.g. `qwen3` ask/write/caption over images & video frames):
        // if the caller already embedded `media_marker` N times, keep their placement; otherwise
        // prepend the markers before the prompt.
        let mut bitmaps = Vec::new();
        for entry in raw_media {
            match entry {
                RawMediaEntry::Image(img) => bitmaps.push(img),
                RawMediaEntry::Video(frames) => {
                    for f in frames {
                        bitmaps.push(f.as_video_frame());
                    }
                }
            }
        }
        let existing_markers = prompt.matches(marker).count();
        let final_prompt = if existing_markers == bitmaps.len() {
            prompt.to_owned()
        } else if existing_markers == 0 {
            let mut out = String::new();
            for _ in 0..bitmaps.len() {
                out.push_str(marker);
            }
            out.push_str(prompt);
            out
        } else {
            return Err(VisionError::InvalidPrompt(format!(
                "prompt contains {existing_markers} `{marker}` markers, but {} image/frame bitmaps were supplied",
                bitmaps.len()
            )));
        };
        Ok((final_prompt, bitmaps, None))
    }

    fn collect_reference_specs_and_bitmaps(
        &self,
    ) -> Result<(Vec<Qwen3VlReferenceSpec>, Vec<RawMediaEntry>), VisionError> {
        let mut specs = Vec::new();
        let mut media = Vec::new();

        if !self.references.is_empty() {
            for r in &self.references {
                match r {
                    ReferenceInputPayload::Audio => specs.push(Qwen3VlReferenceSpec::Audio),
                    ReferenceInputPayload::Image(img) => {
                        specs.push(Qwen3VlReferenceSpec::Image);
                        media.push(RawMediaEntry::Image(img.decode()?));
                    }
                    ReferenceInputPayload::Video(vid) => {
                        let decoded: Vec<RgbImage> = vid
                            .frames
                            .iter()
                            .map(ImageInputPayload::decode)
                            .collect::<Result<_, _>>()?;
                        specs.push(Qwen3VlReferenceSpec::Video {
                            has_audio: vid.has_audio,
                            num_frames: decoded.len(),
                            source_fps: vid.source_fps,
                            sample_fps: vid.sample_fps,
                            temporal_patch: vid.temporal_patch,
                            explicit_timestamps: vid.timestamps_sec.clone(),
                        });
                        media.push(RawMediaEntry::Video(decoded));
                    }
                }
            }
        } else {
            for _ in 0..self.audio_count {
                specs.push(Qwen3VlReferenceSpec::Audio);
            }
            for img in &self.images {
                specs.push(Qwen3VlReferenceSpec::Image);
                media.push(RawMediaEntry::Image(img.decode()?));
            }
            for vid in &self.videos {
                let decoded: Vec<RgbImage> = vid
                    .frames
                    .iter()
                    .map(ImageInputPayload::decode)
                    .collect::<Result<_, _>>()?;
                specs.push(Qwen3VlReferenceSpec::Video {
                    has_audio: vid.has_audio,
                    num_frames: decoded.len(),
                    source_fps: vid.source_fps,
                    sample_fps: vid.sample_fps,
                    temporal_patch: vid.temporal_patch,
                    explicit_timestamps: vid.timestamps_sec.clone(),
                });
                media.push(RawMediaEntry::Video(decoded));
            }
        }

        Ok((specs, media))
    }
}

enum RawMediaEntry {
    Image(RgbImage),
    Video(Vec<RgbImage>),
}

fn expand_bitmaps_for_plan(
    raw_media: &[RawMediaEntry],
    video_padded_indices: &[Vec<usize>],
) -> Result<Vec<RgbImage>, VisionError> {
    let mut bitmaps = Vec::new();
    let mut vid_cursor = 0usize;
    for entry in raw_media {
        match entry {
            RawMediaEntry::Image(img) => bitmaps.push(img.clone()),
            RawMediaEntry::Video(frames) => {
                let indices = video_padded_indices.get(vid_cursor).ok_or_else(|| {
                    VisionError::InvalidVideo("missing padded frame schedule for video".into())
                })?;
                vid_cursor += 1;
                for &idx in indices {
                    let frame = frames.get(idx).ok_or_else(|| {
                        VisionError::InvalidVideo(format!(
                            "sampled frame index {idx} out of bounds for {} frames",
                            frames.len()
                        ))
                    })?;
                    bitmaps.push(frame.clone().as_video_frame());
                }
            }
        }
    }
    Ok(bitmaps)
}

// --------------------------------------------------------------------------- Safe libmtmd wrapper

/// Safe Rust wrapper around `libmtmd`'s `mtmd_context` (`tools/mtmd/mtmd.h` b12466).
pub struct MtmdVisionContext {
    inner: OwnedMtmdContext,
}

impl MtmdVisionContext {
    /// Returns `true` if `libmtmd` was detected and linked at build time.
    pub const fn is_available() -> bool {
        crate::ffi::mtmd_bridge::is_linked()
    }

    /// Wrap an initialized [`OwnedMtmdContext`] (created by `LlamaEngine` from a live `llama_model`).
    pub fn from_owned(inner: OwnedMtmdContext) -> Self {
        Self { inner }
    }

    pub fn marker(&self) -> &str {
        self.inner.marker()
    }

    pub const fn supports_vision(&self) -> bool {
        self.inner.supports_vision()
    }

    pub const fn uses_mrope(&self) -> bool {
        self.inner.uses_mrope()
    }

    /// Tokenize a prompt with aligned [`RgbImage`] bitmaps via `mtmd_tokenize`.
    pub fn tokenize(
        &self,
        prompt: &str,
        add_special: bool,
        parse_special: bool,
        images: &[RgbImage],
    ) -> Result<OwnedMtmdChunks, VisionError> {
        let bitmaps: Vec<OwnedMtmdBitmap> = images
            .iter()
            .map(RgbImage::to_mtmd_bitmap)
            .collect::<Result<_, _>>()?;
        self.inner
            .tokenize(prompt, add_special, parse_special, &bitmaps)
            .map_err(VisionError::Mtmd)
    }

    /// Access the underlying `OwnedMtmdContext` for `LlamaEngine` evaluation.
    pub fn inner_mut(&mut self) -> &mut OwnedMtmdContext {
        &mut self.inner
    }

    /// Validate that an `mmproj` file path contains no traversal (`..`), is not a symlink,
    /// points to a regular file, and return its canonical path (for load-cache comparison).
    pub fn validate_mmproj_path(path: &Path) -> Result<PathBuf, VisionError> {
        if path.as_os_str().is_empty() {
            return Err(VisionError::Mtmd("mmproj path must not be empty".into()));
        }
        if path
            .components()
            .any(|c| matches!(c, std::path::Component::ParentDir))
        {
            return Err(VisionError::Mtmd(format!(
                "mmproj path must not contain `..` traversal components: {}",
                path.display()
            )));
        }
        let meta = std::fs::symlink_metadata(path).map_err(|e| {
            VisionError::Mtmd(format!("stat mmproj file `{}`: {e}", path.display()))
        })?;
        if meta.file_type().is_symlink() {
            return Err(VisionError::Mtmd(format!(
                "refusing symlinked mmproj file: {}",
                path.display()
            )));
        }
        if !meta.is_file() {
            return Err(VisionError::Mtmd(format!(
                "mmproj path is not a regular file: {}",
                path.display()
            )));
        }
        std::fs::canonicalize(path).map_err(|e| {
            VisionError::Mtmd(format!("canonicalize mmproj file `{}`: {e}", path.display()))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen3vl_timestamp_uses_round_half_to_even() {
        // 2 fps frame pairs: (0.0, 0.5)->0.25, (1.0, 1.5)->1.25, (2.0, 2.5)->2.25
        assert_eq!(format_qwen3vl_timestamp(0.25), "<0.2 seconds>");
        assert_eq!(format_qwen3vl_timestamp(1.25), "<1.2 seconds>");
        assert_eq!(format_qwen3vl_timestamp(2.25), "<2.2 seconds>");
        // Halfway to odd tenths rounds UP to even tenths:
        assert_eq!(format_qwen3vl_timestamp(0.75), "<0.8 seconds>");
        assert_eq!(format_qwen3vl_timestamp(1.75), "<1.8 seconds>");
        // Exact tenths & negative zero:
        assert_eq!(format_qwen3vl_timestamp(-0.0), "<0.0 seconds>");
        assert_eq!(format_qwen3vl_timestamp(1.0), "<1.0 seconds>");
    }

    #[test]
    fn sample_video_condition_frames_matches_minimax_h3_2fps_schedule() {
        // 48 frames at 24 fps -> 4 sampled frames at indices [0, 12, 24, 36] -> 2 blocks at 0.25s, 1.25s.
        let sched = sample_video_condition_frames(48, 24.0, 2.0, 2).expect("sample 48f");
        assert_eq!(sched.frame_indices, vec![0, 12, 24, 36]);
        assert_eq!(sched.padded_frame_indices, vec![0, 12, 24, 36]);
        assert_eq!(sched.block_timestamps, vec![0.25, 1.25]);

        // 37 frames at 24 fps -> 3 sampled frames [0, 12, 24, 36]? Wait: cursor=36 < 37 -> 4 frames.
        // 36 frames at 24 fps -> 3 sampled frames [0, 12, 24] -> odd, repeats 24 -> [0, 12, 24, 24].
        // timestamps: [0.0, 0.5, 1.0, 1.0] -> block midpoints: [0.25, 1.0].
        let odd = sample_video_condition_frames(36, 24.0, 2.0, 2).expect("sample 36f");
        assert_eq!(odd.frame_indices, vec![0, 12, 24]);
        assert_eq!(odd.padded_frame_indices, vec![0, 12, 24, 24]);
        assert_eq!(odd.block_timestamps, vec![0.25, 1.0]);

        // Too short (< 2 sampled frames at 2 fps from 24 fps -> < 13 frames).
        let err = sample_video_condition_frames(12, 24.0, 2.0, 2).unwrap_err();
        assert!(err.to_string().contains("at least 13 frames"), "{err}");
    }

    #[test]
    fn build_qwen3vl_prompt_t2va_verbatim_no_chat_template_all_text_tags() {
        let plan = build_qwen3vl_multimodal_prompt(
            Qwen3VlPromptMode::T2Va,
            "A lighthouse beam sweeps across a stormy sea.",
            &[],
            DEFAULT_MEDIA_MARKER,
        )
        .expect("t2va plan");

        assert_eq!(
            plan.prompt_text,
            "A lighthouse beam sweeps across a stormy sea."
        );
        assert!(!plan.add_special_tokens);
        assert!(plan.parse_special);
        assert!(!plan.use_chat_template);
        assert_eq!(plan.media_bitmap_count, 0);
        assert_eq!(plan.segments.len(), 1);
        let tags = plan.align_token_tags(&[9], &[]).expect("align tags");
        assert_eq!(tags, vec![TOKEN_TAG_TEXT; 9]);

        // T2Va must reject visual references.
        assert!(
            build_qwen3vl_multimodal_prompt(
                Qwen3VlPromptMode::T2Va,
                "hi",
                &[Qwen3VlReferenceSpec::Image],
                DEFAULT_MEDIA_MARKER,
            )
            .is_err()
        );
    }

    #[test]
    fn build_qwen3vl_prompt_fl2va_tags_picture_labels_text_and_vision_blocks_zero() {
        let plan = build_qwen3vl_multimodal_prompt(
            Qwen3VlPromptMode::Fl2Va,
            "Camera pans smoothly right.",
            &[Qwen3VlReferenceSpec::Image, Qwen3VlReferenceSpec::Image],
            DEFAULT_MEDIA_MARKER,
        )
        .expect("fl2va plan");

        assert_eq!(
            plan.prompt_text,
            "<Picture 1>: <__media__><Picture 2>: <__media__>Camera pans smoothly right."
        );
        assert!(!plan.add_special_tokens);
        assert!(!plan.use_chat_template);
        assert_eq!(plan.picture_count, 2);
        assert_eq!(plan.media_bitmap_count, 2);

        // Text segments: "<Picture 1>: " (4 tok), "<Picture 2>: " (4 tok), prompt (5 tok).
        // Vision blocks: pic1 (10 tok incl vision_start/end), pic2 (12 tok).
        let tags = plan
            .align_token_tags(&[4, 4, 5], &[10, 12])
            .expect("align tags");
        let mut expected = Vec::new();
        expected.extend([TOKEN_TAG_TEXT; 4]);
        expected.extend([TOKEN_TAG_VISION; 10]);
        expected.extend([TOKEN_TAG_TEXT; 4]);
        expected.extend([TOKEN_TAG_VISION; 12]);
        expected.extend([TOKEN_TAG_TEXT; 5]);
        assert_eq!(tags, expected);
    }

    #[test]
    fn build_qwen3vl_prompt_ref2va_orders_audio_before_video_and_formats_2fps_pairs() {
        let refs = vec![
            Qwen3VlReferenceSpec::Audio,
            Qwen3VlReferenceSpec::Image,
            // Video carrying its own soundtrack: must emit `<Audio 2>: ` BEFORE `<Video 1>: `!
            Qwen3VlReferenceSpec::video_from_source(48, 24.0, true),
        ];
        let plan = build_qwen3vl_multimodal_prompt(
            Qwen3VlPromptMode::Ref2Va,
            "<Picture 1> walks while <Audio 1> plays in the style of <Video 1>.",
            &refs,
            DEFAULT_MEDIA_MARKER,
        )
        .expect("ref2va plan");

        let expected_prompt = concat!(
            "<Audio 1>: ",
            "<Picture 1>: <__media__>",
            "<Audio 2>: ",
            "<Video 1>: ",
            "<0.2 seconds><__media__><__media__>",
            "<1.2 seconds><__media__><__media__>",
            "<Picture 1> walks while <Audio 1> plays in the style of <Video 1>."
        );
        assert_eq!(plan.prompt_text, expected_prompt);
        assert_eq!(plan.audio_count, 2);
        assert_eq!(plan.picture_count, 1);
        assert_eq!(plan.video_count, 1);
        // 1 image bitmap + 4 video frame bitmaps (2 temporal pairs x 2 frames) = 5 bitmaps.
        assert_eq!(plan.media_bitmap_count, 5);
        assert!(!plan.add_special_tokens);
        assert!(!plan.use_chat_template);

        // Verify exact ordering: <Audio 2>: precedes <Video 1>:
        let pos_audio2 = plan.prompt_text.find("<Audio 2>: ").expect("audio 2");
        let pos_video1 = plan.prompt_text.find("<Video 1>: ").expect("video 1");
        assert!(pos_audio2 < pos_video1);

        // Text segments: Audio1, Picture1, Audio2, Video1, ts0, ts1, prompt (7 text segments).
        // Vision blocks: Picture1, Video1 pair 0, Video1 pair 1 (3 vision blocks).
        let tags = plan
            .align_token_tags(&[3, 4, 3, 4, 5, 5, 11], &[8, 6, 6])
            .expect("align ref2va tags");
        assert_eq!(tags.len(), 3 + 4 + 8 + 3 + 4 + 5 + 6 + 5 + 6 + 11);
        assert!(tags[..7].iter().all(|&t| t == TOKEN_TAG_TEXT));
        assert!(tags[7..15].iter().all(|&t| t == TOKEN_TAG_VISION));
        assert!(tags[15..27].iter().all(|&t| t == TOKEN_TAG_TEXT));
        assert!(tags[27..33].iter().all(|&t| t == TOKEN_TAG_VISION));
        assert!(tags[33..38].iter().all(|&t| t == TOKEN_TAG_TEXT));
        assert!(tags[38..44].iter().all(|&t| t == TOKEN_TAG_VISION));
        assert!(tags[44..].iter().all(|&t| t == TOKEN_TAG_TEXT));
    }

    #[test]
    fn build_token_tags_from_mtmd_chunks_tags_vision_delimiters_as_vision() {
        const VISION_START: LlamaToken = 151_652;
        const VISION_END: LlamaToken = 151_653;

        // Simulates `mtmd_tokenize("<Picture 1>: <__media__>hello")`:
        // chunk 0: TEXT ["<Picture", " 1", ">:", " ", "<|vision_start|>"] (5 tokens)
        // chunk 1: IMAGE (4 image_pad tokens)
        // chunk 2: TEXT ["<|vision_end|>", "hello"] (2 tokens)
        let spans = vec![
            RawChunkSpan {
                kind: MtmdInputChunkType::Text,
                n_tokens: 5,
                text_tokens: vec![10, 11, 12, 13, VISION_START],
            },
            RawChunkSpan {
                kind: MtmdInputChunkType::Image,
                n_tokens: 4,
                text_tokens: Vec::new(),
            },
            RawChunkSpan {
                kind: MtmdInputChunkType::Text,
                n_tokens: 2,
                text_tokens: vec![VISION_END, 99],
            },
        ];

        let tags =
            build_token_tags_from_mtmd_chunks(&spans, Some(VISION_START), Some(VISION_END));
        // 4 label tokens (1) + vision_start (0) + 4 image_pad (0) + vision_end (0) + "hello" (1)
        assert_eq!(tags, vec![1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1]);

        // Qwen-Image-2 `image_pad_mask` marks ONLY image-pad tokens (NOT vision_start/vision_end).
        const IMAGE_PAD: LlamaToken = 151_655;
        let pad_mask = build_image_pad_mask_from_mtmd_chunks(&spans, Some(IMAGE_PAD));
        assert_eq!(
            pad_mask,
            vec![false, false, false, false, false, true, true, true, true, false, false]
        );
    }

    #[test]
    fn qwen_image2_prompt_templates_and_image_pad_mask_match_spec() {
        assert_eq!(
            build_qwen_image2_ti2i_prefix(0, DEFAULT_MEDIA_MARKER).unwrap(),
            ""
        );
        assert_eq!(
            build_qwen_image2_ti2i_prefix(2, DEFAULT_MEDIA_MARKER).unwrap(),
            "<image1><__media__> <image2><__media__>"
        );
        assert!(build_qwen_image2_ti2i_prefix(1, "").is_err());

        let t2i = format_qwen_image2_prompt("Describe the image.", "", 0, DEFAULT_MEDIA_MARKER)
            .expect("t2i");
        assert_eq!(
            t2i,
            "<|im_start|>system\nDescribe the image.<|im_end|>\n<|im_start|>user\n <|im_end|>\n<|im_start|>assistant\n"
        );

        let ti2i = format_qwen_image2_prompt(
            "Edit the image.",
            "Make the sky sunset orange.",
            2,
            DEFAULT_MEDIA_MARKER,
        )
        .expect("ti2i");
        assert_eq!(
            ti2i,
            "<|im_start|>system\nEdit the image.<|im_end|>\n<|im_start|>user\n<image1><__media__> <image2><__media__>Make the sky sunset orange.<|im_end|>\n<|im_start|>assistant\n"
        );

        // Literal `<|image_pad|>` tokens inside a text span are also marked `true`.
        const IMAGE_PAD: LlamaToken = 151_655;
        let spans = vec![RawChunkSpan {
            kind: MtmdInputChunkType::Text,
            n_tokens: 4,
            text_tokens: vec![1, IMAGE_PAD, IMAGE_PAD, 2],
        }];
        assert_eq!(
            build_image_pad_mask_from_mtmd_chunks(&spans, Some(IMAGE_PAD)),
            vec![false, true, true, false]
        );
    }

    #[test]
    fn build_qwen3vl_prompt_qwen_image_2_formats_t2i_and_ti2i_and_round_trips_serde() {
        assert_eq!(
            Qwen3VlPromptMode::parse("qwen_image_2").unwrap(),
            Qwen3VlPromptMode::QwenImage2
        );
        assert_eq!(
            serde_json::to_string(&Qwen3VlPromptMode::QwenImage2).unwrap(),
            "\"qwen_image_2\""
        );
        assert_eq!(
            serde_json::from_str::<Qwen3VlPromptMode>("\"qwen_image_2\"").unwrap(),
            Qwen3VlPromptMode::QwenImage2
        );

        // 0 images (T2I)
        let t2i = build_qwen3vl_multimodal_prompt(
            Qwen3VlPromptMode::QwenImage2,
            "ceramic teapot on warm oak",
            &[],
            DEFAULT_MEDIA_MARKER,
        )
        .expect("qwen_image_2 t2i");
        assert_eq!(
            t2i.prompt_text,
            "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n<|im_start|>user\nceramic teapot on warm oak<|im_end|>\n<|im_start|>assistant\n"
        );
        assert!(!t2i.add_special_tokens);
        assert!(t2i.parse_special);
        assert!(t2i.use_chat_template);
        assert_eq!(t2i.media_bitmap_count, 0);
        assert_eq!(t2i.picture_count, 0);

        // 1 image (TI2I)
        let ti2i_1 = build_qwen3vl_multimodal_prompt(
            Qwen3VlPromptMode::QwenImage2,
            "change the sky to twilight",
            &[Qwen3VlReferenceSpec::Image],
            DEFAULT_MEDIA_MARKER,
        )
        .expect("qwen_image_2 ti2i 1");
        assert_eq!(
            ti2i_1.prompt_text,
            "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n<|im_start|>user\n<image1><__media__>change the sky to twilight<|im_end|>\n<|im_start|>assistant\n"
        );
        assert_eq!(ti2i_1.media_bitmap_count, 1);
        assert_eq!(ti2i_1.picture_count, 1);

        // 2 images (TI2I)
        let ti2i_2 = build_qwen3vl_multimodal_prompt(
            Qwen3VlPromptMode::QwenImage2,
            "combine both subjects",
            &[Qwen3VlReferenceSpec::Image, Qwen3VlReferenceSpec::Image],
            DEFAULT_MEDIA_MARKER,
        )
        .expect("qwen_image_2 ti2i 2");
        assert_eq!(
            ti2i_2.prompt_text,
            "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n<|im_start|>user\n<image1><__media__> <image2><__media__>combine both subjects<|im_end|>\n<|im_start|>assistant\n"
        );
        assert_eq!(ti2i_2.media_bitmap_count, 2);
        assert_eq!(ti2i_2.picture_count, 2);

        // Rejects non-image references loudly.
        assert!(
            build_qwen3vl_multimodal_prompt(
                Qwen3VlPromptMode::QwenImage2,
                "bad",
                &[Qwen3VlReferenceSpec::Audio],
                DEFAULT_MEDIA_MARKER,
            )
            .is_err()
        );

        // Wire JSON parsing + has_media_or_mode works for T2I (0 images) so T2I enters chat template path.
        let mut obj = serde_json::Map::new();
        obj.insert("qwen3vl_mode".into(), serde_json::json!("qwen_image_2"));
        let mm = MultimodalPayload::from_json_object(&obj)
            .expect("parse qwen_image_2")
            .expect("present");
        assert!(mm.has_media_or_mode());
        let (built, bitmaps, plan) = mm
            .build_prompt_and_bitmaps("sunlit studio", DEFAULT_MEDIA_MARKER)
            .expect("build t2i");
        assert!(bitmaps.is_empty());
        assert_eq!(plan.unwrap().mode, Qwen3VlPromptMode::QwenImage2);
        assert_eq!(
            built,
            "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n<|im_start|>user\nsunlit studio<|im_end|>\n<|im_start|>assistant\n"
        );
    }

    #[test]
    fn build_qwen3vl_prompt_minimax_h3_image_uses_unbracketed_picture_labels_and_vision_tags() {
        assert_eq!(
            Qwen3VlPromptMode::parse("minimax_h3_image").unwrap(),
            Qwen3VlPromptMode::MinimaxH3Image
        );
        assert_eq!(
            serde_json::to_string(&Qwen3VlPromptMode::MinimaxH3Image).unwrap(),
            "\"minimax_h3_image\""
        );
        assert_eq!(
            serde_json::from_str::<Qwen3VlPromptMode>("\"minimax_h3_image\"").unwrap(),
            Qwen3VlPromptMode::MinimaxH3Image
        );

        let plan = build_qwen3vl_multimodal_prompt(
            Qwen3VlPromptMode::MinimaxH3Image,
            "Put the woman from <Picture 1> in a desert holding the sword from <Picture 2>.",
            &[Qwen3VlReferenceSpec::Image, Qwen3VlReferenceSpec::Image],
            DEFAULT_MEDIA_MARKER,
        )
        .expect("minimax_h3_image plan");
        assert_eq!(
            plan.prompt_text,
            "Picture 1: <__media__>Picture 2: <__media__>Put the woman from <Picture 1> in a desert holding the sword from <Picture 2>."
        );
        assert!(!plan.add_special_tokens);
        assert!(plan.parse_special);
        assert!(!plan.use_chat_template);
        assert_eq!(plan.picture_count, 2);
        assert_eq!(plan.media_bitmap_count, 2);
        let tags = plan
            .align_token_tags(&[3, 3, 12], &[4, 5])
            .expect("align tags");
        assert_eq!(
            tags,
            vec![
                TOKEN_TAG_TEXT, TOKEN_TAG_TEXT, TOKEN_TAG_TEXT,
                TOKEN_TAG_VISION, TOKEN_TAG_VISION, TOKEN_TAG_VISION, TOKEN_TAG_VISION,
                TOKEN_TAG_TEXT, TOKEN_TAG_TEXT, TOKEN_TAG_TEXT,
                TOKEN_TAG_VISION, TOKEN_TAG_VISION, TOKEN_TAG_VISION, TOKEN_TAG_VISION, TOKEN_TAG_VISION,
                TOKEN_TAG_TEXT, TOKEN_TAG_TEXT, TOKEN_TAG_TEXT, TOKEN_TAG_TEXT,
                TOKEN_TAG_TEXT, TOKEN_TAG_TEXT, TOKEN_TAG_TEXT, TOKEN_TAG_TEXT,
                TOKEN_TAG_TEXT, TOKEN_TAG_TEXT, TOKEN_TAG_TEXT, TOKEN_TAG_TEXT,
            ]
        );

        // Rejects non-image references loudly.
        assert!(
            build_qwen3vl_multimodal_prompt(
                Qwen3VlPromptMode::MinimaxH3Image,
                "bad",
                &[Qwen3VlReferenceSpec::Audio],
                DEFAULT_MEDIA_MARKER,
            )
            .is_err()
        );
    }

    #[test]
    fn rgb_image_validation_rejects_mismatched_lengths() {
        let ok = RgbImage::new(2, 2, vec![0u8; 12]).expect("valid 2x2 RGB");
        assert_eq!(ok.width, 2);
        assert_eq!(ok.height, 2);

        assert!(RgbImage::new(0, 2, vec![]).is_err());
        assert!(RgbImage::new(2, 2, vec![0u8; 11]).is_err());
    }

    #[test]
    fn multimodal_payload_refuses_untrusted_mmproj_and_validates_trusted_mmproj_paths() {
        let mut obj = serde_json::Map::new();
        obj.insert("mmproj_path".into(), serde_json::json!("/etc/passwd"));
        let err = MultimodalPayload::from_json_object(&obj).unwrap_err();
        assert!(err.contains("not permitted"), "{err}");

        let mut obj2 = serde_json::Map::new();
        obj2.insert("mmproj".into(), serde_json::json!("/tmp/evil.gguf"));
        assert!(MultimodalPayload::from_json_object(&obj2).is_err());

        let dir = tempfile::tempdir().expect("tempdir");
        let real = dir.path().join("mmproj.gguf");
        std::fs::write(&real, b"gguf").expect("write");
        let canon = MtmdVisionContext::validate_mmproj_path(&real).expect("valid regular file");
        assert!(canon.is_file());

        // Reject `..` traversal even if target exists.
        let traversed = dir.path().join("sub").join("..").join("mmproj.gguf");
        assert!(MtmdVisionContext::validate_mmproj_path(&traversed).is_err());

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let link = dir.path().join("mmproj-link.gguf");
            symlink(&real, &link).expect("symlink");
            assert!(MtmdVisionContext::validate_mmproj_path(&link).is_err());
        }
    }
}
