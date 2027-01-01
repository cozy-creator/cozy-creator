//! Reference grid/vision-token budget helpers, `RetakeWindow`, and admission row/memory estimates
//! (`step_rows` / `needs`) for MiniMax-H3, Upscale, and Orbit requests.

use strassen::adapter::InferenceProfile;
use strassen::prelude::{AuthorResult, ClipGrid, thin_clip_range};
use strassen::{Error, Result};
use strassen_media::fit::resample_frame_count_at_fps;

use super::av_context::read_media_raw_bytes;
use super::{h3_vae_latent_pixel_ranges, invalid_op};
use super::upscale::resolve_upscale_draft_hw;
use crate::continuation::{
    AVContext, RETAKE_PREFIX_FRAMES, RETAKE_SUFFIX_FRAMES, RetakePlan,
};
use crate::orbit::ORBIT_GENERATED_FRAMES;
use crate::plugin_video_req::{
    H3_DEFAULT_REF_IMAGE_SHORT_EDGE, H3GuideWindow, MediaSource, MinimaxH3Request,
    MinimaxH3UpscaleRequest, OrbitRequest, RetakeRequest, encoded_latent_frames,
};
use crate::ref2va::{
    H3_QWEN_VIDEO_SAMPLE_FPS, H3_REFERENCE_IMAGE_SHORT_EDGE, RefKind, clip_canvas_size,
    thins_clips, within_ratio,
};
use crate::upscale::{LatentResizer3DConfig, Upscale2kPlan, latent_resizer_bytes};
use crate::{
    H3_AUDIO_CHANNELS, H3_CANVAS_MULTIPLE, H3_FPS, H3_MAX_DURATION_S, H3_MAX_FRAMES,
    H3_MIN_FRAMES, H3_PATCH_SIZE, H3SequenceGeometry, KeyframeAnchor, MinimaxH3Error, align_num_frames,
    audio_latent_num_frames, video_latent_num_frames,
};

/// Qwen3-VL multimodal conditioner vision-token budget.
const H3_MAX_CONDITIONER_VISION_TOKENS: usize = 32_768;
/// Step-down ladder for Ref2VA picture reference short edges.
const H3_REF_SHORT_EDGE_LADDER: [u32; 6] = [2048, 1536, 1024, 768, 512, 256];

fn snap_to_32(v: u32) -> u32 {
    strassen_media::aspect::snap_to_multiple(v, H3_CANVAS_MULTIPLE)
}

pub(super) fn resolve_reference_image_grid(
    raw_w: u32,
    raw_h: u32,
    short_edge: u32,
) -> Result<(u32, u32)> {
    if raw_w == 0 || raw_h == 0 || short_edge == 0 {
        return Err(Error::Config(format!(
            "reference image dims ({raw_w}x{raw_h}) and short_edge ({short_edge}) must be positive"
        )));
    }
    let (cw, ch) = within_ratio(raw_w, raw_h);
    let min_side = cw.min(ch);
    if min_side <= short_edge {
        Ok((snap_to_32(cw), snap_to_32(ch)))
    } else {
        let scale = f64::from(short_edge) / f64::from(min_side);
        let m = f64::from(H3_CANVAS_MULTIPLE);
        let w = (((f64::from(cw) * scale / m).round_ties_even() as u32) * H3_CANVAS_MULTIPLE)
            .max(H3_CANVAS_MULTIPLE);
        let h = (((f64::from(ch) * scale / m).round_ties_even() as u32) * H3_CANVAS_MULTIPLE)
            .max(H3_CANVAS_MULTIPLE);
        Ok((w, h))
    }
}

fn qwen3_vl_span_tokens(media_info: &strassen::author::MediaInfo) -> Option<usize> {
    let cfg = qwen_lm::qwen3_vl::Qwen3VlVisionConfig::default_layout_config();
    qwen_lm::qwen3_vl::vl_layout_with_config(&cfg, media_info)
        .ok()
        .map(|layout| {
            layout
                .pieces
                .iter()
                .map(|p| match p {
                    strassen::author::MediaPiece::Span { rows, .. } => *rows as usize,
                    strassen::author::MediaPiece::Delimiter(_) => 0,
                })
                .sum()
        })
}

pub(super) fn reference_image_vision_tokens(w: u32, h: u32) -> usize {
    let media_info = strassen::author::MediaInfo {
        kind: strassen::author::MediaKind::Image,
        width: w,
        height: h,
        frames: 1,
        fps: 0.0,
        sample_fps: None,
        frame_times: Vec::new(),
        samples: 0,
        sample_rate: 0,
        channels: 3,
    };
    qwen3_vl_span_tokens(&media_info)
        .unwrap_or_else(|| ((w as usize) * (h as usize)) / (16 * 16 * 2 * 2))
}

pub(super) fn reference_video_vision_tokens(
    w: u32,
    h: u32,
    num_frames: usize,
    source_fps: f64,
) -> usize {
    let media_info = strassen::author::MediaInfo {
        kind: strassen::author::MediaKind::Video,
        width: w,
        height: h,
        frames: num_frames as u32,
        fps: source_fps as f32,
        sample_fps: Some(H3_QWEN_VIDEO_SAMPLE_FPS as f32),
        frame_times: Vec::new(),
        samples: 0,
        sample_rate: 0,
        channels: 3,
    };
    qwen3_vl_span_tokens(&media_info).unwrap_or_else(|| {
        let pair_count = num_frames.div_ceil(12).max(1).div_ceil(2);
        pair_count * reference_image_vision_tokens(w, h)
    })
}

pub(super) fn default_reference_image_short_edge(profile: InferenceProfile) -> u32 {
    match profile {
        InferenceProfile::Quality | InferenceProfile::Exact => H3_REFERENCE_IMAGE_SHORT_EDGE,
        _ => H3_DEFAULT_REF_IMAGE_SHORT_EDGE,
    }
}

pub(super) fn resolve_reference_image_short_edge(
    raw_image_dims: &[(u32, u32)],
    default_short_edge: u32,
    video_tokens: usize,
) -> u32 {
    if raw_image_dims.is_empty() {
        return default_short_edge;
    }
    let mut candidates = Vec::with_capacity(H3_REF_SHORT_EDGE_LADDER.len() + 1);
    candidates.push(default_short_edge);
    for &rung in &H3_REF_SHORT_EDGE_LADDER {
        if rung < default_short_edge {
            candidates.push(rung);
        }
    }
    for &edge in &candidates {
        let img_tokens: usize = raw_image_dims
            .iter()
            .filter_map(|&(w, h)| resolve_reference_image_grid(w, h, edge).ok())
            .map(|(gw, gh)| reference_image_vision_tokens(gw, gh))
            .sum();
        if video_tokens.saturating_add(img_tokens) <= H3_MAX_CONDITIONER_VISION_TOKENS {
            return edge;
        }
    }
    *candidates.last().unwrap_or(&256)
}

/// The rows of one denoise step, how many of them it makes, where the others are only read, and into how many stretches they fall
/// that are modulated alike.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StepRows {
    pub(crate) fewest: usize,
    pub(crate) most: usize,
    pub(crate) made: usize,
    pub(crate) stretches: usize,
}

impl MinimaxH3Request {
    /// The fewest and the most rows of one denoise step as [`crate::ref2va::Ref2VaPackedPlan`] lays
    /// them out, without decoding a picture or a video: how much of a clip is thinned out depends on
    /// what it shows. The prompt's own words are taken for 128; sound that is carried in, given as a
    /// reference or kept from a clip (80 rows a second) isn't counted, nor is a file that isn't there
    /// yet. `profile` is the one it runs in, which the request may pin beside its quality.
    pub(crate) fn step_rows(&self, profile: InferenceProfile) -> Result<StepRows> {
        let geometry = |e: MinimaxH3Error| Error::Config(e.to_string());
        let redo = match &self.retake {
            Some(RetakeRequest { source_video: Some(source), .. }) => {
                Some(self.retake_window(source).map_err(|e| Error::Config(e.to_string()))?)
            }
            _ => None,
        };
        let rows_of = |w: u32, h: u32| ((w / H3_CANVAS_MULTIPLE) * (h / H3_CANVAS_MULTIPLE)) as usize;
        // Of a clip of `frames` frames at `w` x `h`, as it's encoded.
        let kept = |w: u32, h: u32, frames: usize, latent_frames: usize| {
            let (rows, columns) = ((h / H3_CANVAS_MULTIPLE) as usize, (w / H3_CANVAS_MULTIPLE) as usize);
            if thins_clips(profile) {
                thin_clip_range(&ClipGrid { rows, columns, encoded_from: &h3_vae_latent_pixel_ranges(frames, latent_frames) })
            } else {
                (rows * columns * latent_frames, rows * columns * latent_frames)
            }
        };
        let mut may_stay = 0;
        // The words, the sound and the video itself. A picture or a carried part comes with words of its own at most.
        let mut stretches = 3;

        let plate = (self.guide_video.as_ref().filter(|_| self.retake.is_none()))
            .map(|guide| {
                let heard = self.should_encode_guide_audio();
                H3GuideWindow::resolve(self.num_frames, guide.video_frames_at_24fps(), heard)
            });
        let frames = match (&redo, &plate) {
            (Some(redo), _) => redo.sample_frames,
            (None, Some(plate)) => plate.target_frames,
            (None, None) => self.num_frames,
        };
        let target =
            H3SequenceGeometry::build(self.width, self.height, frames, 128, Vec::new()).map_err(geometry)?;
        let mut rows = target.total_tokens - if self.samples_sound() { 0 } else { target.audio_tokens };
        let made = rows;
        // A clip that's a reference is counted among them.
        if let Some(plate) = plate.filter(|_| !self.clip_is_a_reference()) {
            let (fewest, most) =
                kept(self.width, self.height, plate.guide_frames as usize, plate.guide_video_latents as usize);
            rows += fewest + plate.guide_audio_rows;
            may_stay += most - fewest;
            stretches += 2;
        }

        // A retake is held to the take's own frame at its end where no picture of its own is.
        let own_end = self.keyframes.iter().any(|pinned| pinned.at == KeyframeAnchor::Last);
        let keyframes = self.keyframes.len() + usize::from(!own_end && redo.as_ref().is_some_and(|redo| redo.plan.last_frame_anchor.is_some()));
        let seen = if self.qwen3vl_mode_str() == "fl2va" {
            reference_image_vision_tokens(self.width, self.height)
        } else {
            0
        };
        rows += keyframes * (target.rows_per_frame + seen);
        stretches += 3 * keyframes + 2 * usize::from(self.continuation.is_some() || self.pickup.is_some()) + 2 * usize::from(redo.is_some());

        let taken = |frames: u32| encoded_latent_frames(frames) as usize * target.rows_per_frame;
        rows += match (&self.continuation, &redo, &self.pickup) {
            // What the file holds, which needn't be what was asked for.
            (Some(context), _, _) => {
                let held = AVContext::decode_safetensors(&read_media_raw_bytes(&context.source)?).map_err(geometry)?;
                held.video.map_or(0, |v| {
                    v.shape[2] * (v.shape[3] / H3_PATCH_SIZE[1] as usize) * (v.shape[4] / H3_PATCH_SIZE[2] as usize)
                })
            }
            (None, Some(redo), _) => taken(redo.prefix_frames),
            (None, None, Some(pickup)) if pickup.take_video.is_some() => {
                taken(pickup.frames_from_video())
            }
            _ => 0,
        };
        if let Some(redo) = redo.filter(|redo| redo.suffix_frames > 0) {
            rows += taken(redo.suffix_frames);
        }

        let (mut pictures, mut vision) = (Vec::new(), 0);
        for reference in &self.references {
            match reference.kind {
                RefKind::Image if matches!(reference.source, MediaSource::PlateOpening) => {
                    pictures.push((self.width, self.height));
                }
                RefKind::Image => pictures.extend(reference.source.probe_image_dimensions()),
                RefKind::Video => {
                    let Some((frames, probe)) = reference.source.probe_video().and_then(|(probe, frames)| {
                        Some((resample_frame_count_at_fps(frames, probe.fps(), H3_FPS)?, probe))
                    }) else {
                        continue;
                    };
                    let frames = self.clip_frames().filter(|_| reference.is_edit).map_or(frames, |most| frames.min(most));
                    let clip = clip_canvas_size(probe.width, probe.height).map_err(geometry)?;
                    let latent_frames = encoded_latent_frames(frames as u32) as usize;
                    vision += reference_video_vision_tokens(clip.width, clip.height, frames, f64::from(H3_FPS));
                    // The text encoder sees two frames for each second: each pair with its time in words before it.
                    stretches += 2 + 2 * frames.div_ceil(12).div_ceil(2);
                    let (fewest, most) = kept(clip.width, clip.height, frames, latent_frames);
                    rows += fewest;
                    may_stay += most - fewest;
                    if reference.has_audio.unwrap_or(false) {
                        rows += audio_latent_num_frames(frames as u32) as usize * H3_AUDIO_CHANNELS as usize;
                    }
                }
                RefKind::Audio => {}
            }
        }
        let default_edge = default_reference_image_short_edge(profile);
        let short_edge = resolve_reference_image_short_edge(&pictures, default_edge, vision);
        for (w, h) in pictures {
            let (w, h) = resolve_reference_image_grid(w, h, short_edge)?;
            rows += rows_of(w, h);
            vision += reference_image_vision_tokens(w, h);
            stretches += 3;
        }
        Ok(StepRows { fewest: rows + vision, most: rows + vision + may_stay, made, stretches })
    }

    /// What a redo of a part of `source` renders.
    pub(super) fn retake_window(&self, source: &MediaSource) -> AuthorResult<RetakeWindow> {
        let retake = self.retake.as_ref().ok_or_else(|| invalid_op("retake", "no part to redo"))?;
        let start_f = (retake.start_s * f64::from(H3_FPS)).round() as u32;
        let end_f = (retake.end_s * f64::from(H3_FPS)).round() as u32;
        let total_f = source
            .video_frames_at_24fps()
            .ok_or_else(|| invalid_op("retake", "couldn't read the video to redo a part of"))?
            as u32;
        if start_f >= total_f {
            return Err(invalid_op(
                "retake",
                format!(
                    "invalid retake window: start {:.2}s (frame {start_f}) is at or past source video end ({total_f} frames at {H3_FPS} fps)",
                    retake.start_s
                ),
            ));
        }
        let plan = RetakePlan::plan(start_f, end_f, total_f, false, None)
            .map_err(|e| invalid_op("RetakePlan::plan", e))?;
        if plan.lengths.len() > 1 {
            return Err(invalid_op(
                "retake",
                format!(
                    "minimax-h3 single-pass retake window [{:.2}s, {:.2}s] ({} frames) exceeds single-pass ceiling ({H3_MAX_FRAMES} frames)",
                    retake.start_s,
                    retake.end_s,
                    plan.end.saturating_sub(plan.start)
                ),
            ));
        }
        let prefix_frames = self.continuation.as_ref().map_or(RETAKE_PREFIX_FRAMES, |c| c.carry_frames);
        let replacement_frames = plan.end.saturating_sub(plan.start).max(1);
        let suffix_frames = if plan.suffix { RETAKE_SUFFIX_FRAMES } else { 0 };
        let raw_sample = align_num_frames(prefix_frames + replacement_frames + suffix_frames)
            .map_err(|e| invalid_op("align_num_frames", e))?;
        if raw_sample > H3_MAX_FRAMES {
            return Err(invalid_op(
                "retake",
                format!(
                    "minimax-h3 single-pass retake requires {raw_sample} frames, exceeding the {H3_MAX_FRAMES}-frame ({H3_MAX_DURATION_S} s) single-pass ceiling"
                ),
            ));
        }
        let sample_frames = raw_sample.max(H3_MIN_FRAMES);
        Ok(RetakeWindow { plan, prefix_frames, replacement_frames, suffix_frames, sample_frames })
    }
}

/// The part of a take that a redo renders, with the frames it carries in from before it and, unless it runs to the
/// take's end, from after it.
pub(super) struct RetakeWindow {
    pub(super) plan: RetakePlan,
    pub(super) prefix_frames: u32,
    pub(super) replacement_frames: u32,
    pub(super) suffix_frames: u32,
    pub(super) sample_frames: u32,
}

impl MinimaxH3UpscaleRequest {
    /// Rows of one step, which computes one window of the video, and what upscaling its latents needs before that: they are
    /// upscaled whole.
    pub(crate) fn needs(&self) -> Option<(StepRows, u64)> {
        let (probe, frames) = self.video.probe_video()?;
        let latent_frames = video_latent_num_frames(align_num_frames(frames as u32).ok()?).ok()?;
        let draft = resolve_upscale_draft_hw(probe.height, probe.width, self.resolution);
        let plan =
            Upscale2kPlan::build(latent_frames as usize, draft, self.resolution, self.strength, self.preset).ok()?;
        let rows = plan.windows.iter().map(|window| window.num_rows).max()?;
        let resizer = LatentResizer3DConfig::canonical();
        let latents = plan.upscale_passes_latent_hw.iter().map(|&hw| latent_resizer_bytes(&resizer, latent_frames as usize, hw)).max();
        Some((StepRows { fewest: rows, most: rows, made: rows, stretches: 3 }, latents.unwrap_or(0)))
    }
}

impl OrbitRequest {
    pub(crate) fn step_rows(&self, profile: InferenceProfile) -> Result<StepRows> {
        let (w, h) = self.subject.probe_image_dimensions().unwrap_or((self.width, self.height));
        MinimaxH3Request::for_orbit(
            "",
            &self.subject_mention,
            Vec::new(),
            w,
            h,
            Vec::new(),
            self.width,
            self.height,
            ORBIT_GENERATED_FRAMES,
            self.seed,
            self.turbo,
            profile,
        )?
        .step_rows(profile)
    }
}
