//! Generalized MiniMax-H3 `Ref2VA` multi-reference packing, video-edit plate `guide_rows`,
//! keyframe `anchor_rows`, Cozy 3-cut `ClipRows` compression (`motion_size` / `thin` / `release`),
//! exact 5-stage RNG draw order, 4-slot deduplicated timestep planning, and Qwen3-VL multimodal
//! prompt ordering helper.
//!
//! Matches `diffusers/modular_pipelines/minimax_h3/{before_denoise,encoders}.py` and
//! `packages/minimax-h3/minimax_h3/{reference_rows,guide_rows,official}.py` verbatim.

use serde::{Deserialize, Serialize};

use crate::{
    H3_AUDIO_CHANNELS, H3_AUDIO_TAG, H3_CANVAS_MULTIPLE, H3_FRAMES_PER_CHUNK,
    H3_KEYFRAME_NOISE_AUG, H3_LATENTS_PER_CHUNK, H3_ROPE_FRAME_RESCALE,
    H3_ROPE_FRAMES_PER_LATENT, H3_TEXT_TAG, H3_VAE_SPATIAL_COMPRESSION, H3_VIDEO_TAG,
    H3DualSchedule, KeyframeAnchor, MinimaxH3Error, MinimaxH3Scheduler, Result,
    audio_latent_num_frames, patchify_video_latents, resolve_canvas_size, spatial_position_grid,
    temporal_position_grid, video_latent_num_frames,
};

/// Official MiniMax-H3 Ref2VA reference limits (`official.py`).
pub const H3_MAX_IMAGE_REFERENCES: usize = 9;
pub const H3_MAX_VIDEO_REFERENCES: usize = 3;
pub const H3_MAX_AUDIO_REFERENCES: usize = 3;
pub const H3_MAX_REFERENCES: usize = 12;
/// Default reference image short edge for official Ref2VA encoding.
pub const H3_REFERENCE_IMAGE_SHORT_EDGE: u32 = 2048;
/// Maximum canvas aspect ratio (4:1 either way; wider/taller media center-crops to 4:1).
pub const H3_MAX_CANVAS_RATIO: u32 = 4;
/// Cozy 3-cut video-ref compression constants (`reference_rows.py`).
pub const H3_MOTION_CANVAS_DIVISOR: u32 = 2;
pub const H3_MOTION_FRAME_STRIDE: usize = 2;
pub const H3_MOTION_GRID: u32 = H3_CANVAS_MULTIPLE;
/// Default Qwen3-VL sampling rate for reference video vision blocks (2.0 fps, merged in pairs).
pub const H3_QWEN_VIDEO_SAMPLE_FPS: f64 = 2.0;
pub const H3_QWEN_TEMPORAL_PATCH_SIZE: usize = 2;

// ============================================================================
// Reference Policy Limits & Canvas / Motion Sizing
// ============================================================================

/// Kind of a MiniMax-H3 reference entry in request order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RefKind {
    Image,
    Video,
    Audio,
}

/// Summary counts returned by [`validate_reference_policy`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RefPolicyFacts {
    pub images: usize,
    pub videos: usize,
    pub audios: usize,
    pub total: usize,
}

/// Validate the official ordered-reference cardinality policy before encoding:
/// - At most `9` images, `3` videos, `3` standalone audios, `12` total, and at least `1`.
/// - Refuses audio-only requests loudly (`MinimaxH3Error::InvalidRequest`).
pub fn validate_reference_policy(kinds: &[RefKind]) -> Result<RefPolicyFacts> {
    let images = kinds.iter().filter(|&&k| k == RefKind::Image).count();
    let videos = kinds.iter().filter(|&&k| k == RefKind::Video).count();
    let audios = kinds.iter().filter(|&&k| k == RefKind::Audio).count();
    let total = kinds.len();

    if images > H3_MAX_IMAGE_REFERENCES {
        return Err(MinimaxH3Error::InvalidRequest(format!(
            "MiniMax-H3 accepts at most {H3_MAX_IMAGE_REFERENCES} image references, got {images}"
        )));
    }
    if videos > H3_MAX_VIDEO_REFERENCES {
        return Err(MinimaxH3Error::InvalidRequest(format!(
            "MiniMax-H3 accepts at most {H3_MAX_VIDEO_REFERENCES} video references, got {videos}"
        )));
    }
    if audios > H3_MAX_AUDIO_REFERENCES {
        return Err(MinimaxH3Error::InvalidRequest(format!(
            "MiniMax-H3 accepts at most {H3_MAX_AUDIO_REFERENCES} audio references, got {audios}"
        )));
    }
    if !(1..=H3_MAX_REFERENCES).contains(&total) {
        return Err(MinimaxH3Error::InvalidRequest(format!(
            "MiniMax-H3 needs 1..={H3_MAX_REFERENCES} references, got {total}"
        )));
    }
    if audios == total {
        return Err(MinimaxH3Error::InvalidRequest(
            "audio-only Ref2VA requests are refused: an audio reference must be paired with at least one image or video reference".into(),
        ));
    }

    Ok(RefPolicyFacts {
        images,
        videos,
        audios,
        total,
    })
}

/// Clamp a frame's `(width, height)` so its aspect ratio stays within `[1/4, 4]`
/// (matching `official.py::within_ratio`).
pub fn within_ratio(width: u32, height: u32) -> (u32, u32) {
    (
        width.min(H3_MAX_CANVAS_RATIO.saturating_mul(height)),
        height.min(H3_MAX_CANVAS_RATIO.saturating_mul(width)),
    )
}

/// Cozy 3-cut Cut 1 (`reference_rows.py::motion_size`): shrink a canvas `(height, width)` to
/// half-edge rounded to the nearest `32` (ties-to-even, matching Python `round()`), clamped `>= 32`.
/// Reduces public video-reference latent rows & Qwen vision tokens by ~4×.
pub fn motion_size(height: u32, width: u32) -> (u32, u32) {
    let shrink = |edge: u32| -> u32 {
        let cells = (f64::from(edge) / f64::from(H3_MOTION_CANVAS_DIVISOR) / f64::from(H3_MOTION_GRID))
            .round_ties_even() as u32;
        (cells * H3_MOTION_GRID).max(H3_MOTION_GRID)
    };
    (shrink(height), shrink(width))
}

/// Resolve the `(height, width)` a clip is read at (`official.py::clip_size`):
/// - `guide == true`: full canvas snapped to `32` (short edge `768`, max pixels `768 * 1344`).
/// - `guide == false`: `motion_size` of that canvas (~4× fewer tokens).
pub fn clip_size(width: u32, height: u32, guide: bool) -> Result<(u32, u32)> {
    let (cw, ch) = within_ratio(width, height);
    let (canvas_h, canvas_w) = resolve_canvas_size(f64::from(cw), f64::from(ch))?;
    if guide {
        Ok((canvas_h, canvas_w))
    } else {
        Ok(motion_size(canvas_h, canvas_w))
    }
}

/// Snap a reference/guide clip's frame count *down* to `17 * n + 5` (`n >= 1`), matching
/// `official.py::_snapped` so the video VAE encodes without padding.
pub fn snap_clip_frames(frames: u32) -> u32 {
    let chunks = frames
        .saturating_sub(H3_LATENTS_PER_CHUNK)
        .checked_div(H3_FRAMES_PER_CHUNK)
        .unwrap_or(0)
        .max(1);
    chunks * H3_FRAMES_PER_CHUNK + H3_LATENTS_PER_CHUNK
}

/// Latent frame count for a snapped clip (`official.py::_clip_latent_frames`).
pub fn clip_latent_frames(frames: u32) -> Result<u32> {
    video_latent_num_frames(snap_clip_frames(frames))
}

// ============================================================================
// Exact FP64 RoPE Helpers & Ref2VA Packed Sequence Builder
// ============================================================================

/// Pairwise FP64 summation matching NumPy `np.sum` (used for FL2VA / `anchor_rows` last-frame
/// rotary anchor time to preserve bit-exact last-ULP parity from 16 latent frames onwards).
fn pairwise_sum_f64(xs: &[f64]) -> f64 {
    if xs.len() <= 8 {
        xs.iter().copied().sum()
    } else {
        let mid = xs.len() / 2;
        pairwise_sum_f64(&xs[..mid]) + pairwise_sum_f64(&xs[mid..])
    }
}

/// Compute `(h, w)` spatial grid for one latent frame and the `width_grid` axis in FP64.
pub fn frame_position_grid(
    latent_height: u32,
    latent_width: u32,
    patch_h: u32,
    patch_w: u32,
) -> (Vec<(f64, f64)>, Vec<f64>) {
    let sqrt_area = (f64::from(latent_height) * f64::from(latent_width)).sqrt();
    let h_grid = spatial_position_grid(latent_height, patch_h, sqrt_area);
    let w_grid = spatial_position_grid(latent_width, patch_w, sqrt_area);
    let mut frame_hw = Vec::with_capacity(h_grid.len() * w_grid.len());
    for &hv in &h_grid {
        for &wv in &w_grid {
            frame_hw.push((hv, wv));
        }
    }
    (frame_hw, w_grid)
}

/// Fill one channel-major stereo audio block in `position_ids[start..start + audio_channels * n_aud]`.
fn fill_audio_positions(
    position_ids: &mut [[f64; 3]],
    start: usize,
    num_audio_latents: usize,
    rotary_time: f64,
    width_grid: &[f64],
    audio_channels: usize,
) {
    if num_audio_latents == 0 || audio_channels == 0 {
        return;
    }
    let w_left = width_grid.first().copied().unwrap_or(0.0);
    let w_right = width_grid.last().copied().unwrap_or(w_left);
    for ch in 0..audio_channels {
        let w_coord = if ch == 0 { w_left } else { w_right };
        let base = start + ch * num_audio_latents;
        for i in 0..num_audio_latents {
            position_ids[base + i] = [rotary_time + (i as f64), 0.0, w_coord];
        }
    }
}

/// Reference descriptor for layout packing (`build_ref2va_packed_sequence`).
///
/// Public references carry `is_public = true` (appear in Qwen3-VL prompt presentation; public
/// videos are subject to `ClipRows::thin` and `ClipRows::release`). Private continuation carries
/// and retake suffixes carry `is_public = false` (`ContextReferenceLayout`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RefLayoutEntry {
    pub kind: RefKind,
    pub has_audio: bool,
    pub is_public: bool,
    /// Visual latent geometry `(T_lat, H_lat, W_lat)` for `Image` / `Video` references.
    pub visual_shape: Option<[u32; 3]>,
    /// Number of packed audio rows (`2 * N_aud`) for audio-bearing references.
    pub audio_rows: usize,
}

impl RefLayoutEntry {
    pub fn image(latent_height: u32, latent_width: u32) -> Self {
        Self {
            kind: RefKind::Image,
            has_audio: false,
            is_public: true,
            visual_shape: Some([1, latent_height, latent_width]),
            audio_rows: 0,
        }
    }

    pub fn video(
        latent_frames: u32,
        latent_height: u32,
        latent_width: u32,
        audio_rows: usize,
    ) -> Self {
        Self {
            kind: RefKind::Video,
            has_audio: audio_rows > 0,
            is_public: true,
            visual_shape: Some([latent_frames, latent_height, latent_width]),
            audio_rows,
        }
    }

    pub fn audio(audio_rows: usize) -> Self {
        Self {
            kind: RefKind::Audio,
            has_audio: true,
            is_public: true,
            visual_shape: None,
            audio_rows,
        }
    }

    /// Private continuation carry or retake suffix entry (never seen by Qwen, never thinned/released).
    pub fn context(visual_shape: Option<[u32; 3]>, audio_rows: usize) -> Self {
        let kind = if visual_shape.is_some() {
            RefKind::Video
        } else {
            RefKind::Audio
        };
        Self {
            kind,
            has_audio: audio_rows > 0,
            is_public: false,
            visual_shape,
            audio_rows,
        }
    }

    pub fn is_public_video(&self) -> bool {
        self.kind == RefKind::Video && self.is_public
    }
}

/// Deduplicated sorted unique timesteps and per-row indices for one denoising step.
///
/// Up to 4 unique timesteps exist on a single step:
/// - `t_video` (target video + text)
/// - `t_audio` (target audio)
/// - `t_cond_video = max(t_video, 0.999)` (all visual conditions: refs, guides, anchors, carry, suffix)
/// - `t_cond_audio = 1.0` (all audio conditions: clean, never noised)
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepTimestepPlan {
    /// Strictly ascending deduplicated float32 timesteps (len `1..=4`).
    pub unique_timesteps: Vec<f32>,
    /// Per packed-sequence row index into `unique_timesteps`.
    pub timestep_indices: Vec<usize>,
}

impl StepTimestepPlan {
    /// Compute per-row 3-modality AdaLN index `timestep_idx * 3 + token_tag` (`0=video, 1=text, 2=audio`).
    pub fn adaln_indices(&self, token_tags: &[u8]) -> Result<Vec<usize>> {
        if self.timestep_indices.len() != token_tags.len() {
            return Err(MinimaxH3Error::Geometry(format!(
                "timestep_indices len ({}) != token_tags len ({})",
                self.timestep_indices.len(),
                token_tags.len()
            )));
        }
        Ok(self
            .timestep_indices
            .iter()
            .zip(token_tags.iter())
            .map(|(&ti, &tag)| ti * 3 + usize::from(tag))
            .collect())
    }

    /// Look up the exact slot index of `timestep` inside `unique_timesteps`.
    pub fn slot_for(&self, timestep: f32) -> Option<usize> {
        let bits = timestep.to_bits();
        self.unique_timesteps
            .iter()
            .position(|t| t.to_bits() == bits)
    }
}

/// Build the deduplicated sorted `(unique_timesteps, timestep_indices)` pair for one step,
/// matching `before_denoise.py::MiniMaxH3SetTimestepsStep.build_row_timesteps` verbatim.
#[allow(clippy::too_many_arguments)]
pub fn build_row_timesteps(
    video_indices: &[usize],
    audio_indices: &[usize],
    num_condition_video_rows: usize,
    num_condition_audio_rows: usize,
    num_text_tokens: usize,
    video_timestep: f32,
    audio_timestep: f32,
    condition_video_timestep: f32,
    condition_audio_timestep: f32,
) -> Result<StepTimestepPlan> {
    let seq_len = video_indices.len() + audio_indices.len() + num_text_tokens;
    if num_condition_video_rows > video_indices.len() {
        return Err(MinimaxH3Error::Geometry(format!(
            "num_condition_video_rows ({num_condition_video_rows}) > video_indices.len() ({})",
            video_indices.len()
        )));
    }
    if num_condition_audio_rows > audio_indices.len() {
        return Err(MinimaxH3Error::Geometry(format!(
            "num_condition_audio_rows ({num_condition_audio_rows}) > audio_indices.len() ({})",
            audio_indices.len()
        )));
    }

    let mut row_ts = vec![video_timestep; seq_len];
    for &idx in &video_indices[..num_condition_video_rows] {
        row_ts[idx] = condition_video_timestep;
    }
    for &idx in &audio_indices[num_condition_audio_rows..] {
        row_ts[idx] = audio_timestep;
    }
    for &idx in &audio_indices[..num_condition_audio_rows] {
        row_ts[idx] = condition_audio_timestep;
    }

    // Deduplicate & sort ascending (matching `torch.unique(row_timesteps, sorted=True, return_inverse=True)`).
    let mut unique: Vec<f32> = row_ts.clone();
    unique.sort_by(f32::total_cmp);
    unique.dedup_by(|a, b| a.to_bits() == b.to_bits());

    let timestep_indices = row_ts
        .into_iter()
        .map(|t| {
            unique
                .binary_search_by(|u| u.total_cmp(&t))
                .expect("every row timestep is present in unique")
        })
        .collect();

    Ok(StepTimestepPlan {
        unique_timesteps: unique,
        timestep_indices,
    })
}

/// Complete generalized packed sequence plan for `Ref2VA`, video-edit plates (`guide_rows`),
/// keyframe `anchor_rows`, `AVContext` motion continuation, and `retake`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Ref2VaPackedPlan {
    pub width: u32,
    pub height: u32,
    pub num_frames: u32,
    pub num_latent_frames: u32,
    pub latent_height: u32,
    pub latent_width: u32,
    pub num_audio_latents: usize,
    pub patch_size: [u32; 3],
    pub video_patch_dim: usize,
    pub audio_in_channels: usize,
    /// FP64 `(t, h, w)` rotary coordinate of every row in the packed sequence.
    pub position_ids: Vec<[f64; 3]>,
    /// Per-row modality tag (`0 = video`, `1 = text`, `2 = audio`).
    pub token_tags: Vec<u8>,
    /// Packed sequence indices of text/vision-presentation rows.
    pub text_indices: Vec<usize>,
    /// Packed sequence indices of all video rows (**condition rows first**, then target rows).
    pub video_indices: Vec<usize>,
    /// Packed sequence indices of all audio rows (**condition rows first**, then target rows).
    pub audio_indices: Vec<usize>,
    /// Leading video rows that are hard-locked conditioning rows.
    pub num_condition_video_rows: usize,
    /// Leading audio rows that are hard-locked clean conditioning rows.
    pub num_condition_audio_rows: usize,
    /// Carried picture rows moved out of `protected_prefix` via `unprotect_carried`.
    pub carried_video_rows: usize,
    /// Guide plate rows moved out of `protected_prefix` via `unprotect_guide`.
    pub guide_video_rows: usize,
    /// Row-major packed video latents `[video_indices.len(), video_patch_dim]` (cond first, then target).
    pub video_latents: Vec<f32>,
    /// Row-major packed audio latents `[audio_indices.len(), audio_in_channels]` (cond first, then target).
    pub audio_latents: Vec<f32>,
    /// Per-step deduplicated 4-slot timestep plan (`build_timestep_plan`).
    pub row_timestep_plan: Vec<StepTimestepPlan>,
}

impl Ref2VaPackedPlan {
    /// Build the exact `[text | reference blocks | target audio | target video]` Ref2VA packed
    /// sequence layout matching `before_denoise.py::build_ref2va_packed_sequence`.
    ///
    /// Note: `video_latents` and `audio_latents` are initialized to zeros of the exact packed
    /// shapes; call [`Self::set_latents`] or [`pack_ref2va_noised_latents`] to populate them.
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        text_token_tags: &[u8],
        references: &[RefLayoutEntry],
        width: u32,
        height: u32,
        num_frames: u32,
        patch_size: [u32; 3],
        video_patch_dim: usize,
        audio_in_channels: usize,
    ) -> Result<Self> {
        if width == 0
            || height == 0
            || !width.is_multiple_of(H3_CANVAS_MULTIPLE)
            || !height.is_multiple_of(H3_CANVAS_MULTIPLE)
        {
            return Err(MinimaxH3Error::Geometry(format!(
                "width ({width}) and height ({height}) must be positive multiples of {H3_CANVAS_MULTIPLE}"
            )));
        }
        if text_token_tags.is_empty() {
            return Err(MinimaxH3Error::Geometry(
                "text_token_tags must be non-empty".into(),
            ));
        }

        let num_latent_frames = video_latent_num_frames(num_frames)?;
        let latent_height = height / H3_VAE_SPATIAL_COMPRESSION;
        let latent_width = width / H3_VAE_SPATIAL_COMPRESSION;
        let num_audio_latents = audio_latent_num_frames(num_frames) as usize;
        let audio_channels = H3_AUDIO_CHANNELS as usize;
        let [_, patch_h, patch_w] = patch_size;

        let target_rows_per_frame =
            ((latent_height / patch_h) as usize) * ((latent_width / patch_w) as usize);
        let num_target_video_rows = (num_latent_frames as usize) * target_rows_per_frame;
        let num_target_audio_rows = num_audio_latents * audio_channels;
        let num_text_tokens = text_token_tags.len();

        let mut num_ref_video_rows = 0usize;
        let mut num_ref_audio_rows = 0usize;
        for r in references {
            if !r.has_audio && r.audio_rows > 0 {
                return Err(MinimaxH3Error::Geometry(format!(
                    "reference of kind {:?} has has_audio=false with non-zero audio_rows ({})",
                    r.kind, r.audio_rows
                )));
            }
            if r.kind == RefKind::Audio {
                if r.visual_shape.is_some() {
                    return Err(MinimaxH3Error::Geometry(
                        "audio reference must not specify visual_shape".into(),
                    ));
                }
                if !r.has_audio {
                    return Err(MinimaxH3Error::Geometry(
                        "audio reference must set has_audio=true".into(),
                    ));
                }
            } else if let Some([tf, lh, lw]) = r.visual_shape {
                if lh == 0 || lw == 0 {
                    return Err(MinimaxH3Error::Geometry(format!(
                        "reference latent spatial dims ({lh}, {lw}) must be positive"
                    )));
                }
                if !lh.is_multiple_of(patch_h) || !lw.is_multiple_of(patch_w) {
                    return Err(MinimaxH3Error::Geometry(format!(
                        "reference latent spatial dims ({lh}, {lw}) must be divisible by patch ({patch_h}, {patch_w})"
                    )));
                }
                num_ref_video_rows +=
                    (tf as usize) * ((lh / patch_h) as usize) * ((lw / patch_w) as usize);
            } else {
                return Err(MinimaxH3Error::Geometry(format!(
                    "reference of kind {:?} missing visual_shape",
                    r.kind
                )));
            }
            if r.has_audio {
                if !r.audio_rows.is_multiple_of(audio_channels) {
                    return Err(MinimaxH3Error::Geometry(format!(
                        "reference audio_rows ({}) must be a multiple of {audio_channels}",
                        r.audio_rows
                    )));
                }
                num_ref_audio_rows += r.audio_rows;
            }
        }

        let seq_len = num_text_tokens
            + num_ref_video_rows
            + num_ref_audio_rows
            + num_target_audio_rows
            + num_target_video_rows;

        let mut position_ids = vec![[0.0_f64; 3]; seq_len];
        for (i, pos) in position_ids.iter_mut().take(num_text_tokens).enumerate() {
            pos[0] = i as f64;
        }

        let (target_frame_grid, target_width_grid) =
            frame_position_grid(latent_height, latent_width, patch_h, patch_w);

        let mut video_indices = Vec::with_capacity(num_ref_video_rows + num_target_video_rows);
        let mut audio_indices = Vec::with_capacity(num_ref_audio_rows + num_target_audio_rows);
        let mut cursor = num_text_tokens;
        let mut rotary_time = num_text_tokens as f64;

        for r in references {
            match r.kind {
                RefKind::Image => {
                    let [tf, rh, rw] = r.visual_shape.expect("validated above");
                    let (frame_grid, _) = frame_position_grid(rh, rw, patch_h, patch_w);
                    let n_rows = (tf as usize) * frame_grid.len();
                    for row_offset in 0..n_rows {
                        let (hv, wv) = frame_grid[row_offset % frame_grid.len()];
                        position_ids[cursor + row_offset] = [rotary_time, hv, wv];
                    }
                    video_indices.extend(cursor..cursor + n_rows);
                    cursor += n_rows;
                    // An image takes a single integer rotary slot, not 5/3.
                    rotary_time += 1.0;
                }
                RefKind::Audio => {
                    let n_aud_rows = r.audio_rows;
                    let ref_aud_latents = n_aud_rows / audio_channels;
                    fill_audio_positions(
                        &mut position_ids,
                        cursor,
                        ref_aud_latents,
                        rotary_time,
                        &target_width_grid,
                        audio_channels,
                    );
                    audio_indices.extend(cursor..cursor + n_aud_rows);
                    cursor += n_aud_rows;
                    rotary_time += ref_aud_latents as f64;
                }
                RefKind::Video => {
                    let n_aud_rows = if r.has_audio { r.audio_rows } else { 0 };
                    let ref_aud_latents = n_aud_rows / audio_channels;
                    let [tf, rh, rw] = r.visual_shape.expect("validated above");
                    let (frame_grid, width_grid) = frame_position_grid(rh, rw, patch_h, patch_w);
                    let per_frame = frame_grid.len();
                    let n_vid_rows = (tf as usize) * per_frame;

                    if n_aud_rows > 0 {
                        fill_audio_positions(
                            &mut position_ids,
                            cursor,
                            ref_aud_latents,
                            rotary_time,
                            &width_grid,
                            audio_channels,
                        );
                        audio_indices.extend(cursor..cursor + n_aud_rows);
                        cursor += n_aud_rows;
                    }

                    let frame_times = temporal_position_grid(tf, rotary_time);
                    for (f_idx, &ft) in frame_times.iter().enumerate() {
                        let base = cursor + f_idx * per_frame;
                        for (p_idx, &(hv, wv)) in frame_grid.iter().enumerate() {
                            position_ids[base + p_idx] = [ft, hv, wv];
                        }
                    }
                    video_indices.extend(cursor..cursor + n_vid_rows);
                    cursor += n_vid_rows;

                    // Sequential FP64 summation matching `before_denoise.py:682`.
                    let video_span: f64 = (0..(tf as usize))
                        .map(|idx| H3_ROPE_FRAME_RESCALE * H3_ROPE_FRAMES_PER_LATENT[idx % 5])
                        .sum();
                    rotary_time += (ref_aud_latents as f64).max(video_span);
                }
            }
        }

        // Target audio & target video share the rotary origin left behind by references.
        let audio_start = cursor;
        let video_start = audio_start + num_target_audio_rows;
        fill_audio_positions(
            &mut position_ids,
            audio_start,
            num_audio_latents,
            rotary_time,
            &target_width_grid,
            audio_channels,
        );
        audio_indices.extend(audio_start..video_start);

        let target_times = temporal_position_grid(num_latent_frames, rotary_time);
        for (f_idx, &tv) in target_times.iter().enumerate() {
            let base = video_start + f_idx * target_rows_per_frame;
            for (p_idx, &(hv, wv)) in target_frame_grid.iter().enumerate() {
                position_ids[base + p_idx] = [tv, hv, wv];
            }
        }
        video_indices.extend(video_start..seq_len);

        let text_indices: Vec<usize> = (0..num_text_tokens).collect();
        let mut token_tags = vec![0u8; seq_len];
        for (&idx, &tag) in text_indices.iter().zip(text_token_tags.iter()) {
            token_tags[idx] = tag;
        }
        for &idx in &audio_indices {
            token_tags[idx] = H3_AUDIO_TAG;
        }
        for &idx in &video_indices {
            token_tags[idx] = H3_VIDEO_TAG;
        }

        let total_vid = video_indices.len();
        let total_aud = audio_indices.len();

        Ok(Self {
            width,
            height,
            num_frames,
            num_latent_frames,
            latent_height,
            latent_width,
            num_audio_latents,
            patch_size,
            video_patch_dim,
            audio_in_channels,
            position_ids,
            token_tags,
            text_indices,
            video_indices,
            audio_indices,
            num_condition_video_rows: num_ref_video_rows,
            num_condition_audio_rows: num_ref_audio_rows,
            carried_video_rows: 0,
            guide_video_rows: 0,
            video_latents: vec![0.0_f32; total_vid * video_patch_dim],
            audio_latents: vec![0.0_f32; total_aud * audio_in_channels],
            row_timestep_plan: Vec::new(),
        })
    }

    /// Total rows currently in the packed sequence.
    #[inline]
    pub fn total_tokens(&self) -> usize {
        self.token_tags.len()
    }

    /// Number of target (generated) video rows.
    #[inline]
    pub fn target_video_rows(&self) -> usize {
        self.video_indices
            .len()
            .saturating_sub(self.num_condition_video_rows)
    }

    /// Number of target (generated) audio rows.
    #[inline]
    pub fn target_audio_rows(&self) -> usize {
        self.audio_indices
            .len()
            .saturating_sub(self.num_condition_audio_rows)
    }

    /// Number of rows protected from sparse-attention routing (`official.py::_attention_layout`):
    /// text + references + anchors + all audio, excluding unprotected carried/guide video rows.
    #[inline]
    pub fn protected_prefix(&self) -> usize {
        self.text_indices.len()
            + self.num_condition_video_rows
            - self.carried_video_rows
            - self.guide_video_rows
            + self.audio_indices.len()
    }

    /// Slice of packed condition video rows `[0 .. num_condition_video_rows * video_patch_dim]`.
    pub fn condition_video_slice(&self) -> &[f32] {
        &self.video_latents[..self.num_condition_video_rows * self.video_patch_dim]
    }

    /// Slice of packed target video rows `[num_condition_video_rows * video_patch_dim ..]`.
    pub fn target_video_slice(&self) -> &[f32] {
        &self.video_latents[self.num_condition_video_rows * self.video_patch_dim..]
    }

    /// Slice of packed condition audio rows `[0 .. num_condition_audio_rows * audio_in_channels]`.
    pub fn condition_audio_slice(&self) -> &[f32] {
        &self.audio_latents[..self.num_condition_audio_rows * self.audio_in_channels]
    }

    /// Slice of packed target audio rows `[num_condition_audio_rows * audio_in_channels ..]`.
    pub fn target_audio_slice(&self) -> &[f32] {
        &self.audio_latents[self.num_condition_audio_rows * self.audio_in_channels..]
    }

    /// Replace packed `video_latents` and `audio_latents` after validating exact dimensions.
    pub fn set_latents(&mut self, video_latents: Vec<f32>, audio_latents: Vec<f32>) -> Result<()> {
        let want_v = self.video_indices.len() * self.video_patch_dim;
        let want_a = self.audio_indices.len() * self.audio_in_channels;
        if video_latents.len() != want_v {
            return Err(MinimaxH3Error::Geometry(format!(
                "video_latents len ({}) != expected ({want_v})",
                video_latents.len()
            )));
        }
        if audio_latents.len() != want_a {
            return Err(MinimaxH3Error::Geometry(format!(
                "audio_latents len ({}) != expected ({want_a})",
                audio_latents.len()
            )));
        }
        self.video_latents = video_latents;
        self.audio_latents = audio_latents;
        Ok(())
    }

    /// Pack a video-edit plate (`guide_rows.py::guide_rows`) immediately after text, at exact target
    /// `(t, h, w)` rotary coordinates!
    ///
    /// - `guide_video_rows`: already noised (`t_aug = 0.999`) & patchified rows `[count_video * video_patch_dim]`.
    /// - `guide_audio_rows`: optional clean channel-major rows `[2 * guide_audio_latents * audio_in_channels]`.
    ///
    /// Returns `count_video` (number of guide video rows inserted).
    pub fn apply_guide_rows(
        &mut self,
        guide_video_rows: &[f32],
        guide_audio_rows: Option<&[f32]>,
    ) -> Result<usize> {
        if !self.row_timestep_plan.is_empty() {
            return Err(MinimaxH3Error::Schedule(
                "apply_guide_rows must be called before build_timestep_plan".into(),
            ));
        }
        if !guide_video_rows.len().is_multiple_of(self.video_patch_dim) {
            return Err(MinimaxH3Error::Geometry(
                "guide_video_rows length must be a multiple of video_patch_dim".into(),
            ));
        }
        let count_video = guide_video_rows.len() / self.video_patch_dim;
        let target_video = &self.video_indices[self.num_condition_video_rows..];
        let target_audio = &self.audio_indices[self.num_condition_audio_rows..];
        if count_video > target_video.len() {
            return Err(MinimaxH3Error::InvalidRequest(
                "a guide video has more frames than the render".into(),
            ));
        }

        let audio_channels = H3_AUDIO_CHANNELS as usize;
        let mut new_pos = Vec::with_capacity(count_video);
        let mut new_tags = Vec::with_capacity(count_video);
        for &row in &target_video[..count_video] {
            new_pos.push(self.position_ids[row]);
            new_tags.push(self.token_tags[row]);
        }

        let mut count_audio = 0usize;
        if let Some(ga) = guide_audio_rows {
            if !ga.len().is_multiple_of(self.audio_in_channels * audio_channels) {
                return Err(MinimaxH3Error::Geometry(
                    "guide_audio_rows length must be a multiple of 2 * audio_in_channels".into(),
                ));
            }
            count_audio = ga.len() / self.audio_in_channels;
            let guide_latents = count_audio / audio_channels;
            let target_latents = target_audio.len() / audio_channels;
            if guide_latents > target_latents {
                return Err(MinimaxH3Error::InvalidRequest(
                    "a guide video's soundtrack is longer than the render's".into(),
                ));
            }
            for ch in 0..audio_channels {
                for l in 0..guide_latents {
                    let src = target_audio[ch * target_latents + l];
                    new_pos.push(self.position_ids[src]);
                    new_tags.push(self.token_tags[src]);
                }
            }
        }

        let count = count_video + count_audio;
        let text = self.text_indices.len();

        // Splice position_ids and token_tags right after text.
        self.position_ids.splice(text..text, new_pos);
        self.token_tags.splice(text..text, new_tags);

        // Shift every existing video/audio index >= text by +count, then prepend guide indices.
        for idx in &mut self.video_indices {
            if *idx >= text {
                *idx += count;
            }
        }
        for idx in &mut self.audio_indices {
            if *idx >= text {
                *idx += count;
            }
        }
        let mut new_v_idx: Vec<usize> = (text..text + count_video).collect();
        new_v_idx.extend_from_slice(&self.video_indices);
        self.video_indices = new_v_idx;

        if count_audio > 0 {
            let mut new_a_idx: Vec<usize> = (text + count_video..text + count).collect();
            new_a_idx.extend_from_slice(&self.audio_indices);
            self.audio_indices = new_a_idx;
            self.num_condition_audio_rows += count_audio;

            let ga = guide_audio_rows.expect("count_audio > 0");
            let mut combined_audio = Vec::with_capacity(ga.len() + self.audio_latents.len());
            combined_audio.extend_from_slice(ga);
            combined_audio.extend_from_slice(&self.audio_latents);
            self.audio_latents = combined_audio;
        }

        self.num_condition_video_rows += count_video;
        let mut combined_video =
            Vec::with_capacity(guide_video_rows.len() + self.video_latents.len());
        combined_video.extend_from_slice(guide_video_rows);
        combined_video.extend_from_slice(&self.video_latents);
        self.video_latents = combined_video;

        Ok(count_video)
    }

    /// Pack one keyframe anchor (`guide_rows.py::anchor_rows`) immediately after text at the exact
    /// FL2VA first or last rotary coordinate.
    ///
    /// - `anchor_video_rows`: one latent frame, noised (`t_aug = 0.999`) & patchified
    ///   (`[rows_per_frame * video_patch_dim]`).
    ///
    /// Returns `count` (number of anchor video rows inserted).
    pub fn apply_anchor_rows(
        &mut self,
        anchor_video_rows: &[f32],
        anchor: KeyframeAnchor,
    ) -> Result<usize> {
        if !self.row_timestep_plan.is_empty() {
            return Err(MinimaxH3Error::Schedule(
                "apply_anchor_rows must be called before build_timestep_plan".into(),
            ));
        }
        if !anchor_video_rows.len().is_multiple_of(self.video_patch_dim) {
            return Err(MinimaxH3Error::Geometry(
                "anchor_video_rows length must be a multiple of video_patch_dim".into(),
            ));
        }
        let count = anchor_video_rows.len() / self.video_patch_dim;
        let target = &self.video_indices[self.num_condition_video_rows..];
        if count == 0 || count > target.len() || !target.len().is_multiple_of(count) {
            return Err(MinimaxH3Error::InvalidRequest(
                "a keyframe's rows are not one of the render's latent frames".into(),
            ));
        }

        let mut grid: Vec<[f64; 3]> = target[..count]
            .iter()
            .map(|&row| self.position_ids[row])
            .collect();
        let tags: Vec<u8> = target[..count]
            .iter()
            .map(|&row| self.token_tags[row])
            .collect();

        if anchor == KeyframeAnchor::Last {
            let num_frames_lat = target.len() / count;
            let spans: Vec<f64> = (0..num_frames_lat)
                .map(|i| H3_ROPE_FRAME_RESCALE * H3_ROPE_FRAMES_PER_LATENT[i % 5])
                .collect();
            let delta = pairwise_sum_f64(&spans) - H3_ROPE_FRAME_RESCALE;
            for p in &mut grid {
                p[0] += delta;
            }
        }

        let text = self.text_indices.len();
        self.position_ids.splice(text..text, grid);
        self.token_tags.splice(text..text, tags);

        for idx in &mut self.video_indices {
            if *idx >= text {
                *idx += count;
            }
        }
        for idx in &mut self.audio_indices {
            if *idx >= text {
                *idx += count;
            }
        }
        let mut new_v_idx: Vec<usize> = (text..text + count).collect();
        new_v_idx.extend_from_slice(&self.video_indices);
        self.video_indices = new_v_idx;
        self.num_condition_video_rows += count;

        let mut combined_video =
            Vec::with_capacity(anchor_video_rows.len() + self.video_latents.len());
        combined_video.extend_from_slice(anchor_video_rows);
        combined_video.extend_from_slice(&self.video_latents);
        self.video_latents = combined_video;

        Ok(count)
    }

    /// Build the full per-step 4-slot deduplicated timestep plan for `schedule`
    /// (`before_denoise.py::MiniMaxH3SetTimestepsStep`).
    pub fn build_timestep_plan(&mut self, schedule: &H3DualSchedule) -> Result<()> {
        let steps = schedule.num_evaluations();
        let mut plan = Vec::with_capacity(steps);
        for i in 0..steps {
            let tv = schedule.video.timesteps[i];
            let ta = schedule.audio.timesteps[i];
            plan.push(build_row_timesteps(
                &self.video_indices,
                &self.audio_indices,
                self.num_condition_video_rows,
                self.num_condition_audio_rows,
                self.text_indices.len(),
                tv,
                ta,
                tv.max(H3_KEYFRAME_NOISE_AUG),
                1.0_f32,
            )?);
        }
        self.row_timestep_plan = plan;
        Ok(())
    }

    /// Keep only the packed rows marked `true` in `keep`, renumbering all indices in order while
    /// preserving original `position_ids` (`reference_rows.py::select_rows`).
    pub fn select_rows(&mut self, keep: &[bool]) -> Result<()> {
        if keep.len() != self.token_tags.len() {
            return Err(MinimaxH3Error::Geometry(format!(
                "select_rows mask len ({}) != total_tokens ({})",
                keep.len(),
                self.token_tags.len()
            )));
        }

        // Map old packed row index -> new packed row index.
        let mut new_pos = vec![0usize; keep.len()];
        let mut cursor = 0usize;
        for (old_idx, &k) in keep.iter().enumerate() {
            new_pos[old_idx] = cursor;
            if k {
                cursor += 1;
            }
        }

        let video_kept: Vec<bool> = self.video_indices.iter().map(|&i| keep[i]).collect();
        let audio_kept: Vec<bool> = self.audio_indices.iter().map(|&i| keep[i]).collect();
        let text_kept: Vec<bool> = self.text_indices.iter().map(|&i| keep[i]).collect();

        self.num_condition_video_rows = video_kept[..self.num_condition_video_rows]
            .iter()
            .filter(|&&k| k)
            .count();
        self.num_condition_audio_rows = audio_kept[..self.num_condition_audio_rows]
            .iter()
            .filter(|&&k| k)
            .count();

        self.video_indices = self
            .video_indices
            .iter()
            .zip(video_kept.iter())
            .filter_map(|(&old, &k)| k.then_some(new_pos[old]))
            .collect();
        self.audio_indices = self
            .audio_indices
            .iter()
            .zip(audio_kept.iter())
            .filter_map(|(&old, &k)| k.then_some(new_pos[old]))
            .collect();
        self.text_indices = self
            .text_indices
            .iter()
            .zip(text_kept.iter())
            .filter_map(|(&old, &k)| k.then_some(new_pos[old]))
            .collect();

        self.position_ids = self
            .position_ids
            .iter()
            .zip(keep.iter())
            .filter_map(|(&p, &k)| k.then_some(p))
            .collect();
        self.token_tags = self
            .token_tags
            .iter()
            .zip(keep.iter())
            .filter_map(|(&t, &k)| k.then_some(t))
            .collect();

        // Filter packed video & audio latent rows identically.
        let mut new_vid_lat = Vec::with_capacity(self.video_indices.len() * self.video_patch_dim);
        for (row_idx, &k) in video_kept.iter().enumerate() {
            if k {
                let start = row_idx * self.video_patch_dim;
                new_vid_lat
                    .extend_from_slice(&self.video_latents[start..start + self.video_patch_dim]);
            }
        }
        self.video_latents = new_vid_lat;

        let mut new_aud_lat = Vec::with_capacity(self.audio_indices.len() * self.audio_in_channels);
        for (row_idx, &k) in audio_kept.iter().enumerate() {
            if k {
                let start = row_idx * self.audio_in_channels;
                new_aud_lat
                    .extend_from_slice(&self.audio_latents[start..start + self.audio_in_channels]);
            }
        }
        self.audio_latents = new_aud_lat;

        for step in &mut self.row_timestep_plan {
            step.timestep_indices = step
                .timestep_indices
                .iter()
                .zip(keep.iter())
                .filter_map(|(&ti, &k)| k.then_some(ti))
                .collect();
        }

        Ok(())
    }

    /// Permute packed rows into `order` (`order[new] = old`), updating every per-row field
    /// (`reference_rows.py::permute_rows`).
    pub fn permute_rows(&mut self, order: &[usize]) -> Result<()> {
        let n = self.token_tags.len();
        if order.len() != n {
            return Err(MinimaxH3Error::Geometry(format!(
                "permute_rows order len ({}) != total_tokens ({n})",
                order.len()
            )));
        }
        let mut moved = vec![usize::MAX; n];
        for (new_idx, &old_idx) in order.iter().enumerate() {
            if old_idx >= n || moved[old_idx] != usize::MAX {
                return Err(MinimaxH3Error::Geometry(
                    "permute_rows order is not a valid bijection".into(),
                ));
            }
            moved[old_idx] = new_idx;
        }

        for idx in &mut self.video_indices {
            *idx = moved[*idx];
        }
        for idx in &mut self.audio_indices {
            *idx = moved[*idx];
        }
        for idx in &mut self.text_indices {
            *idx = moved[*idx];
        }

        self.position_ids = order.iter().map(|&old| self.position_ids[old]).collect();
        self.token_tags = order.iter().map(|&old| self.token_tags[old]).collect();
        for step in &mut self.row_timestep_plan {
            step.timestep_indices = order.iter().map(|&old| step.timestep_indices[old]).collect();
        }
        Ok(())
    }

    /// Move contiguous condition video rows `first..first + count` right before the first target
    /// video row (`reference_rows.py::_unprotect`) so sparse attention routes them after dense
    /// steps while keeping `protected_prefix` one contiguous prefix.
    ///
    /// Returns the number of rows moved (`0` when the slice isn't a contiguous run before target).
    pub(crate) fn unprotect_video_run(&mut self, first: usize, count: usize) -> Result<usize> {
        let conditions = self.num_condition_video_rows;
        let rows = self.token_tags.len();
        if count == 0
            || first.saturating_add(count) > conditions
            || conditions >= self.video_indices.len()
        {
            return Ok(0);
        }
        let block = &self.video_indices[first..first + count];
        let start = block[0];
        let target = self.video_indices[conditions];
        let contiguous = block
            .iter()
            .enumerate()
            .all(|(i, &idx)| idx == start + i);
        if !contiguous || target < start + count {
            return Ok(0);
        }

        let mut order = Vec::with_capacity(rows);
        order.extend(0..start);
        order.extend(start + count..target);
        order.extend(start..start + count);
        order.extend(target..rows);
        self.permute_rows(&order)?;
        Ok(count)
    }

    /// Move a video-edit plate's `guide_rows` out of `protected_prefix` right before target video
    /// (`reference_rows.py::unprotect_guide`). `first` is the first condition video row of the
    /// guide (anchors pack in front of it); `count` is the guide's video row count.
    pub fn unprotect_guide(&mut self, first: usize, count: usize) -> Result<usize> {
        let moved = self.unprotect_video_run(first, count)?;
        self.guide_video_rows += moved;
        Ok(moved)
    }
}

// ============================================================================
// Cozy 3-Cut Video-Ref Compression (`ClipRows`: thin & release)
// ============================================================================

/// Tracks each packed video row's latent frame index within its public video reference (`-1` for
/// anchors, guides, image refs, carried/suffix video, and target video) across `thin` and `release`
/// (`reference_rows.py::ClipRows`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClipRows {
    /// Length == `plan.video_indices.len()`. `>= 0` for public video ref rows, `-1` otherwise.
    pub frame: Vec<i64>,
}

impl ClipRows {
    /// Construct `ClipRows` after `guide_rows` and `anchor_rows` have been packed in front of the
    /// reference rows (`start = anchor_rows_count + guide_rows_count`).
    pub fn new(
        plan: &Ref2VaPackedPlan,
        references: &[RefLayoutEntry],
        start: usize,
    ) -> Result<Self> {
        let [_, patch_h, patch_w] = plan.patch_size;
        let mut frame = vec![-1_i64; plan.video_indices.len()];
        let mut offset = start;
        for r in references {
            if !matches!(r.kind, RefKind::Image | RefKind::Video) {
                continue;
            }
            let [tf, lh, lw] = r.visual_shape.ok_or_else(|| {
                MinimaxH3Error::Geometry("visual reference missing visual_shape".into())
            })?;
            let per_frame = ((lh / patch_h) as usize) * ((lw / patch_w) as usize);
            let total_rows = (tf as usize) * per_frame;
            if offset + total_rows > plan.num_condition_video_rows {
                return Err(MinimaxH3Error::Geometry(
                    "video reference rows disagree with the packed layout".into(),
                ));
            }
            if r.is_public_video() {
                for f in 0..(tf as usize) {
                    let span_start = offset + f * per_frame;
                    for slot in &mut frame[span_start..span_start + per_frame] {
                        *slot = f as i64;
                    }
                }
            }
            offset += total_rows;
        }
        if offset != plan.num_condition_video_rows {
            return Err(MinimaxH3Error::Geometry(format!(
                "video reference rows ({offset}) disagree with num_condition_video_rows ({})",
                plan.num_condition_video_rows
            )));
        }
        Ok(Self { frame })
    }

    /// Cut 2 (`reference_rows.py::ClipRows.thin`): before step 0, drop odd latent frames
    /// (`frame % 2 != 0`) of every public video reference while preserving original `position_ids`.
    /// Returns number of rows dropped.
    pub fn thin(&mut self, plan: &mut Ref2VaPackedPlan) -> Result<usize> {
        self.drop_matching(plan, |f| {
            !(f as usize).is_multiple_of(H3_MOTION_FRAME_STRIDE)
        })
    }

    /// Returns `true` if any public video-reference rows remain to be released before sparse steps.
    pub fn releases(&self) -> bool {
        self.frame.iter().any(|&f| f >= 0)
    }

    /// Cut 3 (`reference_rows.py::ClipRows.release`): before the first sparse step
    /// (`step == sol_dense_steps`), drop all remaining public video-reference rows cleanly.
    /// Returns number of rows dropped.
    pub fn release(&mut self, plan: &mut Ref2VaPackedPlan) -> Result<usize> {
        self.drop_matching(plan, |_| true)
    }

    fn drop_matching<F>(&mut self, plan: &mut Ref2VaPackedPlan, pred: F) -> Result<usize>
    where
        F: Fn(i64) -> bool,
    {
        if self.frame.len() != plan.video_indices.len() {
            return Err(MinimaxH3Error::Geometry(format!(
                "ClipRows len ({}) != video_indices len ({})",
                self.frame.len(),
                plan.video_indices.len()
            )));
        }
        let mut dropped_count = 0usize;
        let mut keep_packed = vec![true; plan.total_tokens()];
        let mut kept_frames = Vec::with_capacity(self.frame.len());
        for (&f, &packed_idx) in self.frame.iter().zip(plan.video_indices.iter()) {
            if f >= 0 && pred(f) {
                keep_packed[packed_idx] = false;
                dropped_count += 1;
            } else {
                kept_frames.push(f);
            }
        }
        if dropped_count == 0 {
            return Ok(0);
        }
        plan.select_rows(&keep_packed)?;
        self.frame = kept_frames;
        Ok(dropped_count)
    }
}

// ============================================================================
// Exact 5-Stage RNG Draw Order
// ============================================================================

/// Source of standard normal `N(0, 1)` FP32 draws for deterministic MiniMax-H3 latent initialization.
pub trait GaussianRng {
    /// Draw `count` i.i.d. `N(0, 1)` FP32 samples for the named logical stage & tensor shape.
    fn draw_normal(&mut self, label: &str, shape: &[usize]) -> Vec<f32>;
}

/// Deterministic Box-Muller standard-normal generator (SplitMix64-seeded) with optional draw trace.
#[derive(Debug, Clone)]
pub struct DeterministicNormalRng {
    state: u64,
    pub trace: Vec<(String, Vec<usize>)>,
}

impl DeterministicNormalRng {
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9e37_79b9_7f4a_7c15),
            trace: Vec::new(),
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_uniform_open(&mut self) -> f64 {
        // Map top 53 bits strictly into (0, 1).
        let bits = self.next_u64() >> 11;
        ((bits as f64) + 0.5) / ((1u64 << 53) as f64)
    }
}

impl GaussianRng for DeterministicNormalRng {
    fn draw_normal(&mut self, label: &str, shape: &[usize]) -> Vec<f32> {
        self.trace.push((label.to_owned(), shape.to_vec()));
        let count: usize = shape.iter().copied().product();
        let mut out = Vec::with_capacity(count);
        let mut i = 0;
        while i < count {
            let u1 = self.next_uniform_open();
            let u2 = self.next_uniform_open();
            let r = (-2.0 * u1.ln()).sqrt();
            let theta = std::f64::consts::TAU * u2;
            out.push((r * theta.cos()) as f32);
            if i + 1 < count {
                out.push((r * theta.sin()) as f32);
            }
            i += 2;
        }
        out
    }
}

/// Visual condition latent tensor `[1, C, T, H, W]` in normalized VAE space.
#[derive(Debug, Clone)]
pub struct VisualConditionLatent<'a> {
    pub shape: [usize; 5],
    pub data: &'a [f32],
}

/// Optional video-edit plate guide input (normalized video latent + optional clean audio rows).
#[derive(Debug, Clone)]
pub struct GuideLatentInput<'a> {
    pub video: VisualConditionLatent<'a>,
    /// Clean stereo audio condition rows `[2 * guide_audio_latents * audio_in_channels]` (never noised!).
    pub audio_rows: Option<&'a [f32]>,
}

/// Keyframe anchor input (normalized single-frame latent `[1, C, 1, H, W]` + end).
#[derive(Debug, Clone)]
pub struct AnchorLatentInput<'a> {
    pub video: VisualConditionLatent<'a>,
    pub anchor: KeyframeAnchor,
}

/// Populate a [`Ref2VaPackedPlan`] using the **exact 5-stage Python RNG draw order**:
/// 1. Visual condition noises in packed order (`0.999 * cond + 0.001 * noise`, then patchified)
/// 2. Target video noise (`[1, C_v, F_lat, H_lat, W_lat]`, then patchified)
/// 3. Target audio noise (`[2 * N_aud, C_a]`)
/// 4. `guide_rows` video noise (`0.999 * guide + 0.001 * noise`, then patchified; guide audio stays clean!)
/// 5. `anchor_rows` video noises in anchor order (`0.999 * anchor + 0.001 * noise`, then patchified)
///
/// Audio condition rows (`audio_condition_latents`, `guide.audio_rows`) are **never noised**
/// (clean at `t = 1.0`, hard-locked).
///
/// Returns `(guide_video_row_count, anchor_video_row_count)` so the caller can construct
/// `ClipRows::new(plan, references, guide_rows + anchor_rows)` and call
/// `plan.unprotect_guide(anchor_rows, guide_rows)`.
#[allow(clippy::too_many_arguments)]
pub fn pack_ref2va_noised_latents<R: GaussianRng>(
    plan: &mut Ref2VaPackedPlan,
    rng: &mut R,
    visual_conditions: &[VisualConditionLatent<'_>],
    audio_conditions: &[&[f32]],
    guide: Option<GuideLatentInput<'_>>,
    anchors: &[AnchorLatentInput<'_>],
    video_latent_channels: usize,
) -> Result<(usize, usize)> {
    // Stage 1: visual condition noises in packed order (`t_aug = 0.999`).
    let mut cond_video_rows = Vec::new();
    for (idx, cond) in visual_conditions.iter().enumerate() {
        let [b, c, f, h, w] = cond.shape;
        if b != 1 || c != video_latent_channels {
            return Err(MinimaxH3Error::Geometry(format!(
                "visual condition {idx} shape {:?} expected [1, {video_latent_channels}, ..]",
                cond.shape
            )));
        }
        let noise = rng.draw_normal(&format!("cond_video.{idx}"), &cond.shape);
        let noised = MinimaxH3Scheduler::scale_noise(cond.data, &noise, H3_KEYFRAME_NOISE_AUG)?;
        let packed = patchify_video_latents(&noised, c, f, h, w)?;
        cond_video_rows.extend_from_slice(&packed);
    }
    let expected_cond_video = plan.num_condition_video_rows * plan.video_patch_dim;
    if cond_video_rows.len() != expected_cond_video {
        return Err(MinimaxH3Error::Geometry(format!(
            "packed visual condition rows ({}) != layout reservation ({expected_cond_video})",
            cond_video_rows.len()
        )));
    }

    // Stage 2: target video noise `[1, C_v, F_lat, H_lat, W_lat]`.
    let target_v_shape = [
        1,
        video_latent_channels,
        plan.num_latent_frames as usize,
        plan.latent_height as usize,
        plan.latent_width as usize,
    ];
    let target_v_noise = rng.draw_normal("target_video", &target_v_shape);
    let target_v_rows = patchify_video_latents(
        &target_v_noise,
        target_v_shape[1],
        target_v_shape[2],
        target_v_shape[3],
        target_v_shape[4],
    )?;

    // Stage 3: target audio noise `[2 * N_aud, C_a]`.
    let target_a_shape = [plan.target_audio_rows(), plan.audio_in_channels];
    let target_a_rows = rng.draw_normal("target_audio", &target_a_shape);

    // Assemble clean audio conditions (NEVER noised!) + target audio, and noised visual conditions + target video.
    let mut all_video = Vec::with_capacity(cond_video_rows.len() + target_v_rows.len());
    all_video.extend_from_slice(&cond_video_rows);
    all_video.extend_from_slice(&target_v_rows);

    let mut all_audio = Vec::with_capacity(plan.audio_indices.len() * plan.audio_in_channels);
    for ac in audio_conditions {
        all_audio.extend_from_slice(ac);
    }
    let expected_cond_audio = plan.num_condition_audio_rows * plan.audio_in_channels;
    if all_audio.len() != expected_cond_audio {
        return Err(MinimaxH3Error::Geometry(format!(
            "packed audio condition rows ({}) != layout reservation ({expected_cond_audio})",
            all_audio.len()
        )));
    }
    all_audio.extend_from_slice(&target_a_rows);
    plan.set_latents(all_video, all_audio)?;

    // Stage 4: guide_rows video noise (`t_aug = 0.999`); guide audio stays clean!
    let guide_count = if let Some(g) = guide {
        let [b, c, f, h, w] = g.video.shape;
        if b != 1 || c != video_latent_channels {
            return Err(MinimaxH3Error::Geometry(format!(
                "guide video shape {:?} expected [1, {video_latent_channels}, ..]",
                g.video.shape
            )));
        }
        let noise = rng.draw_normal("guide_video", &g.video.shape);
        let noised = MinimaxH3Scheduler::scale_noise(g.video.data, &noise, H3_KEYFRAME_NOISE_AUG)?;
        let packed = patchify_video_latents(&noised, c, f, h, w)?;
        plan.apply_guide_rows(&packed, g.audio_rows)?
    } else {
        0
    };

    // Stage 5: anchor_rows video noises in anchor order (`t_aug = 0.999`).
    let mut anchor_count = 0usize;
    for (idx, a) in anchors.iter().enumerate() {
        let [b, c, f, h, w] = a.video.shape;
        if b != 1 || c != video_latent_channels || f != 1 {
            return Err(MinimaxH3Error::Geometry(format!(
                "anchor {idx} shape {:?} expected [1, {video_latent_channels}, 1, H, W]",
                a.video.shape
            )));
        }
        let noise = rng.draw_normal(&format!("anchor_video.{idx}"), &a.video.shape);
        let noised = MinimaxH3Scheduler::scale_noise(a.video.data, &noise, H3_KEYFRAME_NOISE_AUG)?;
        let packed = patchify_video_latents(&noised, c, f, h, w)?;
        anchor_count += plan.apply_anchor_rows(&packed, a.anchor)?;
    }

    Ok((guide_count, anchor_count))
}

// ============================================================================
// Qwen3-VL Multimodal Prompt Ordering Helper
// ============================================================================

/// Descriptor of one public reference for building the Qwen3-VL presentation string and modality tags.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QwenRefSpec {
    pub kind: RefKind,
    pub has_audio: bool,
    /// Number of merged `<|image_pad|>` tokens for an image ref (ignored for audio/video).
    pub image_vision_tokens: usize,
    /// Number of merged `<|video_pad|>` tokens per merged temporal block for a video ref.
    pub video_block_vision_tokens: usize,
    /// Source frame count at 24 fps for a video ref (used to compute 2 fps merged timestamps).
    pub video_num_frames: usize,
}

/// One ordered segment of a Qwen3-VL Ref2VA prompt presentation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum QwenPresentationSegment {
    /// Verbatim text chunk (`token_tag = H3_TEXT_TAG = 1`).
    Text(String),
    /// Image vision block: `<|vision_start|>` + `num_pad_tokens × <|image_pad|>` + `<|vision_end|>`
    /// (every token tagged `H3_VIDEO_TAG = 0`).
    ImageVision { num_pad_tokens: usize },
    /// Video vision block: `<|vision_start|>` + `num_pad_tokens × <|video_pad|>` + `<|vision_end|>`
    /// (every token tagged `H3_VIDEO_TAG = 0`).
    VideoVision { num_pad_tokens: usize },
}

impl QwenPresentationSegment {
    /// MiniMax-H3 modality tag (`1 = text`, `0 = video`) carried by every token of this segment.
    #[inline]
    pub fn modality_tag(&self) -> u8 {
        match self {
            Self::Text(_) => H3_TEXT_TAG,
            Self::ImageVision { .. } | Self::VideoVision { .. } => H3_VIDEO_TAG,
        }
    }

    /// Render the segment to Qwen3-VL's literal string form (for tokenizers or inspection).
    pub fn render(&self) -> String {
        match self {
            Self::Text(s) => s.clone(),
            Self::ImageVision { num_pad_tokens } => {
                let mut out = String::from("<|vision_start|>");
                for _ in 0..*num_pad_tokens {
                    out.push_str("<|image_pad|>");
                }
                out.push_str("<|vision_end|>");
                out
            }
            Self::VideoVision { num_pad_tokens } => {
                let mut out = String::from("<|vision_start|>");
                for _ in 0..*num_pad_tokens {
                    out.push_str("<|video_pad|>");
                }
                out.push_str("<|vision_end|>");
                out
            }
        }
    }
}

/// Built Qwen3-VL Ref2VA prompt presentation (`encoders.py::_build_presentation`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QwenPresentation {
    pub segments: Vec<QwenPresentationSegment>,
    /// Complete rendered prompt string (no chat template, no special BOS/EOS tokens).
    pub prompt_string: String,
    /// Per-segment modality tags (`1 = text`, `0 = video`).
    pub segment_tags: Vec<u8>,
}

impl QwenPresentation {
    /// Expand segment modality tags to per-token modality tags given a tokenizer length function
    /// for text segments (vision blocks always emit `num_pad_tokens + 2` tokens with tag `0`).
    pub fn build_token_tags<F>(&self, mut count_text_tokens: F) -> Vec<u8>
    where
        F: FnMut(&str) -> usize,
    {
        let mut tags = Vec::new();
        for seg in &self.segments {
            match seg {
                QwenPresentationSegment::Text(s) => {
                    let n = count_text_tokens(s);
                    tags.extend(std::iter::repeat_n(H3_TEXT_TAG, n));
                }
                QwenPresentationSegment::ImageVision { num_pad_tokens }
                | QwenPresentationSegment::VideoVision { num_pad_tokens } => {
                    // `<|vision_start|>` + pad tokens + `<|vision_end|>`
                    tags.extend(std::iter::repeat_n(H3_VIDEO_TAG, num_pad_tokens + 2));
                }
            }
        }
        tags
    }
}

/// Sample 24 fps video frames at `sample_fps` (default 2.0 fps) and compute merged-pair block
/// timestamps matching `encoders.py::_sample_video_condition_frames` verbatim.
pub fn sample_video_condition_frames(
    num_frames: usize,
    fps: f64,
    sample_fps: f64,
    temporal_patch: usize,
) -> Result<(Vec<usize>, Vec<f64>)> {
    if fps <= 0.0 || sample_fps <= 0.0 || temporal_patch == 0 {
        return Err(MinimaxH3Error::InvalidRequest(
            "fps, sample_fps, and temporal_patch must be positive".into(),
        ));
    }
    let stride = fps / sample_fps;
    let mut indices: Vec<usize> = Vec::new();
    let mut cursor = 0.0_f64;
    while (cursor.round_ties_even() as usize) < num_frames {
        let idx = cursor.round_ties_even() as usize;
        if indices.last().copied() != Some(idx) {
            indices.push(idx);
        }
        cursor += stride;
    }
    if indices.len() < temporal_patch {
        let minimum = (((temporal_patch - 1) as f64) * stride).round_ties_even() as usize + 1;
        return Err(MinimaxH3Error::InvalidRequest(format!(
            "a reference video must run at least {minimum} frames at {fps} fps for {sample_fps} fps sampling with temporal_patch={temporal_patch}, got {num_frames}"
        )));
    }

    let mut timestamps: Vec<f64> = (0..indices.len())
        .map(|i| (i as f64) / sample_fps)
        .collect();
    let rem = timestamps.len() % temporal_patch;
    if rem != 0 {
        let last = *timestamps.last().unwrap();
        for _ in 0..(temporal_patch - rem) {
            timestamps.push(last);
        }
    }
    let block_timestamps: Vec<f64> = timestamps
        .chunks_exact(temporal_patch)
        .map(|chunk| (chunk[0] + chunk[temporal_patch - 1]) / 2.0)
        .collect();
    Ok((indices, block_timestamps))
}

/// Format a Qwen3-VL video block timestamp tag `<{ts:.1f} seconds>` using Python's
/// round-half-to-even (`0.25 -> "<0.2 seconds>"`, `0.75 -> "<0.8 seconds>"`).
pub fn format_video_timestamp_tag(ts: f64) -> String {
    let tenths = (ts * 10.0).round_ties_even();
    format!("<{:.1} seconds>", tenths / 10.0)
}

/// Build the exact request-order Qwen3-VL presentation string and modality tag map for `Ref2VA`
/// (`encoders.py::MiniMaxH3Ref2VATextEncoderStep._build_presentation`):
/// - `<Audio j>: ` (text-only; emitted BEFORE `<Video k>: ` when a video carries sound)
/// - `<Picture i>: ` + vision image slot (`tag = 0`)
/// - `<Video k>: ` + 2 fps frame pairs `<{ts:.1f} seconds>` + vision video slot (`tag = 0`)
/// - `prompt` verbatim (`tag = 1`).
pub fn build_ref2va_qwen_presentation(
    prompt: &str,
    references: &[QwenRefSpec],
    fps: f64,
    sample_fps: f64,
    temporal_patch: usize,
) -> Result<QwenPresentation> {
    let mut segments = Vec::new();
    let mut img_idx = 0usize;
    let mut vid_idx = 0usize;
    let mut aud_idx = 0usize;

    for r in references {
        if r.has_audio {
            aud_idx += 1;
            segments.push(QwenPresentationSegment::Text(format!("<Audio {aud_idx}>: ")));
        }
        match r.kind {
            RefKind::Image => {
                img_idx += 1;
                segments.push(QwenPresentationSegment::Text(format!(
                    "<Picture {img_idx}>: "
                )));
                segments.push(QwenPresentationSegment::ImageVision {
                    num_pad_tokens: r.image_vision_tokens,
                });
            }
            RefKind::Video => {
                vid_idx += 1;
                segments.push(QwenPresentationSegment::Text(format!(
                    "<Video {vid_idx}>: "
                )));
                let (_, block_timestamps) = sample_video_condition_frames(
                    r.video_num_frames,
                    fps,
                    sample_fps,
                    temporal_patch,
                )?;
                for ts in block_timestamps {
                    segments.push(QwenPresentationSegment::Text(format_video_timestamp_tag(
                        ts,
                    )));
                    segments.push(QwenPresentationSegment::VideoVision {
                        num_pad_tokens: r.video_block_vision_tokens,
                    });
                }
            }
            RefKind::Audio => {}
        }
    }

    segments.push(QwenPresentationSegment::Text(prompt.to_owned()));

    let mut prompt_string = String::new();
    let mut segment_tags = Vec::with_capacity(segments.len());
    for seg in &segments {
        prompt_string.push_str(&seg.render());
        segment_tags.push(seg.modality_tag());
    }

    Ok(QwenPresentation {
        segments,
        prompt_string,
        segment_tags,
    })
}

/// Convert packed FP32 rows into little-endian BF16 bytes for `MinimaxH3Pipeline::denoise_ref2va`.
pub fn f32_slice_to_bf16_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 2);
    for &v in values {
        out.extend_from_slice(&strassen::scheduler::f32_to_bf16_bits(v).to_le_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{H3_DEFAULT_HEIGHT, H3_DEFAULT_WIDTH, H3_FPS, H3_PATCH_SIZE};

    #[test]
    fn reference_policy_limits_and_audio_only_refusal() {
        // Valid mixed request: 9 images + 2 videos + 1 audio = 12 total.
        let mut kinds = vec![RefKind::Image; 9];
        kinds.extend([RefKind::Video, RefKind::Video, RefKind::Audio]);
        let facts = validate_reference_policy(&kinds).unwrap();
        assert_eq!(
            facts,
            RefPolicyFacts {
                images: 9,
                videos: 2,
                audios: 1,
                total: 12,
            }
        );

        // Exceeding per-modality limits refused with InvalidRequest.
        assert!(matches!(
            validate_reference_policy(&[RefKind::Image; 10]),
            Err(MinimaxH3Error::InvalidRequest(_))
        ));
        assert!(matches!(
            validate_reference_policy(&[RefKind::Video; 4]),
            Err(MinimaxH3Error::InvalidRequest(_))
        ));
        let mut too_many_audio = vec![RefKind::Image];
        too_many_audio.extend(vec![RefKind::Audio; 4]);
        assert!(matches!(
            validate_reference_policy(&too_many_audio),
            Err(MinimaxH3Error::InvalidRequest(_))
        ));

        // Exceeding 12 total refused.
        let mut too_many_total = vec![RefKind::Image; 9];
        too_many_total.extend(vec![RefKind::Video; 3]);
        too_many_total.push(RefKind::Audio);
        assert!(matches!(
            validate_reference_policy(&too_many_total),
            Err(MinimaxH3Error::InvalidRequest(_))
        ));

        // Empty refused.
        assert!(matches!(
            validate_reference_policy(&[]),
            Err(MinimaxH3Error::InvalidRequest(_))
        ));

        // Audio-only strictly refused loudly (`InvalidRequest`)!
        for n in 1..=3 {
            let err = validate_reference_policy(&vec![RefKind::Audio; n]).unwrap_err();
            assert!(
                matches!(err, MinimaxH3Error::InvalidRequest(_)),
                "audio-only must return InvalidRequest, got {err:?}"
            );
        }
    }

    #[test]
    fn canvas_snapping_and_motion_size_match_python() {
        // Default 16:9 -> 768x1344, motion_size halves to 384x672 (~4x fewer tokens).
        assert_eq!(resolve_canvas_size(16.0, 9.0).unwrap(), (768, 1344));
        assert_eq!(motion_size(768, 1344), (384, 672));
        assert_eq!(clip_size(1920, 1080, true).unwrap(), (768, 1344));
        assert_eq!(clip_size(1920, 1080, false).unwrap(), (384, 672));

        // Aspect ratio bounds [1/4, 4] enforced; within_ratio clamps ultra-wide to 4:1.
        assert!(resolve_canvas_size(5.0, 1.0).is_err());
        assert!(resolve_canvas_size(1.0, 5.0).is_err());
        assert_eq!(within_ratio(1000, 100), (400, 100));
        assert_eq!(within_ratio(100, 1000), (100, 400));
        let (h, w) = clip_size(1000, 100, true).unwrap();
        assert_eq!(h % 32, 0);
        assert_eq!(w % 32, 0);
        assert!(h * w <= H3_DEFAULT_HEIGHT * H3_DEFAULT_WIDTH + 32 * 2048);

        // Very small edge clamps to grid 32.
        assert_eq!(motion_size(32, 32), (32, 32));
        // Frame snapping down to 17n+5.
        assert_eq!(snap_clip_frames(22), 22);
        assert_eq!(snap_clip_frames(38), 22);
        assert_eq!(snap_clip_frames(39), 39);
        assert_eq!(clip_latent_frames(39).unwrap(), 12);
    }

    #[test]
    fn ref2va_fp64_rope_packing_multi_ref_image_video_audio() {
        // Text: 6 tokens (4 text tag=1, 2 vision tag=0).
        let text_tags = vec![1, 1, 0, 0, 1, 1];
        // References: 1 image (4x4 lat -> 2x2=4 rows), 1 video (7 lat frames, 4x4 lat -> 28 rows + 20 audio rows),
        // 1 standalone audio (16 rows = 8 latents/ch).
        let refs = vec![
            RefLayoutEntry::image(4, 4),
            RefLayoutEntry::video(7, 4, 4, 20),
            RefLayoutEntry::audio(16),
        ];
        // Target: 64x64 (4x4 lat -> 4 rows/frame), 22 frames (7 lat frames -> 28 target video rows, 37 aud lat/ch -> 74 aud rows).
        let plan = Ref2VaPackedPlan::build(&text_tags, &refs, 64, 64, 22, H3_PATCH_SIZE, 96, 32)
            .unwrap();

        assert_eq!(plan.num_condition_video_rows, 4 + 28);
        assert_eq!(plan.num_condition_audio_rows, 20 + 16);
        assert_eq!(plan.target_video_rows(), 28);
        assert_eq!(plan.target_audio_rows(), 74);
        assert_eq!(plan.total_tokens(), 6 + 4 + 20 + 28 + 16 + 74 + 28);

        // Text timestamps 0..6, tags preserved verbatim.
        for (i, &expected_tag) in text_tags.iter().enumerate() {
            assert_eq!(plan.position_ids[i], [i as f64, 0.0, 0.0]);
            assert_eq!(plan.token_tags[i], expected_tag);
        }

        // Image ref at rows 6..10: t = 6.0, advances rotary clock by +1.0 -> 7.0.
        for r in 6..10 {
            assert_eq!(plan.position_ids[r][0], 6.0);
            assert_eq!(plan.token_tags[r], H3_VIDEO_TAG);
        }

        // Video ref soundtrack at rows 10..30: 10 latents/ch at t = 7.0..17.0.
        assert_eq!(plan.position_ids[10][0], 7.0);
        assert_eq!(plan.position_ids[19][0], 16.0);
        assert_eq!(plan.position_ids[20][0], 7.0); // channel 1
        assert!(plan.position_ids[10][2] < plan.position_ids[20][2]);

        // Video ref frames at rows 30..58: 7 latent frames starting at t = 7.0 with 5/3*(1,4,4,4,4) spacing.
        assert!((plan.position_ids[30][0] - 7.0).abs() < 1e-12);
        assert!((plan.position_ids[34][0] - (7.0 + 5.0 / 3.0)).abs() < 1e-12);
        assert!((plan.position_ids[38][0] - (7.0 + 25.0 / 3.0)).abs() < 1e-12);

        // Video span of 7 latent frames = 5/3 * (1+4+4+4+4 + 1+4) = 5/3 * 22 = 110/3 = 36.666666...
        // Max(10.0, 110/3) = 110/3 -> standalone audio starts at 7.0 + 110/3.
        let expected_sa_origin = 7.0
            + (0..7)
                .map(|i| H3_ROPE_FRAME_RESCALE * H3_ROPE_FRAMES_PER_LATENT[i % 5])
                .sum::<f64>();
        assert!((plan.position_ids[58][0] - expected_sa_origin).abs() < 1e-12);
        // Standalone audio has 8 latents -> target origin = expected_sa_origin + 8.0.
        let target_origin = expected_sa_origin + 8.0;
        let target_audio_start = plan.audio_indices[plan.num_condition_audio_rows];
        let target_video_start = plan.video_indices[plan.num_condition_video_rows];
        assert!((plan.position_ids[target_audio_start][0] - target_origin).abs() < 1e-12);
        assert!((plan.position_ids[target_video_start][0] - target_origin).abs() < 1e-12);
    }

    #[test]
    fn guide_rows_anchor_rows_unprotect_and_exact_rng_draw_order() {
        let text_tags = vec![1; 4];
        let refs = vec![RefLayoutEntry::image(4, 4), RefLayoutEntry::audio(8)];
        let mut plan = Ref2VaPackedPlan::build(&text_tags, &refs, 64, 64, 22, H3_PATCH_SIZE, 8, 4)
            .unwrap();
        // Mini channel counts: C_v = 2 -> patch_dim = 8, C_a = 4.
        let img_cond = vec![1.0_f32; 2 * 4 * 4];
        let aud_cond = vec![0.5_f32; 8 * 4];
        let guide_vid = vec![2.0_f32; 2 * 3 * 4 * 4]; // 3 latent frames -> 12 video rows
        let guide_aud = vec![0.25_f32; 10 * 4]; // 5 latents/ch -> 10 audio rows
        let anchor_first = vec![3.0_f32; 2 * 4 * 4]; // 4 video rows
        let anchor_last = vec![4.0_f32; 2 * 4 * 4]; // 4 video rows

        let mut rng = DeterministicNormalRng::new(12345);
        let (guide_rows, anchor_rows) = pack_ref2va_noised_latents(
            &mut plan,
            &mut rng,
            &[VisualConditionLatent {
                shape: [1, 2, 1, 4, 4],
                data: &img_cond,
            }],
            &[&aud_cond],
            Some(GuideLatentInput {
                video: VisualConditionLatent {
                    shape: [1, 2, 3, 4, 4],
                    data: &guide_vid,
                },
                audio_rows: Some(&guide_aud),
            }),
            &[
                AnchorLatentInput {
                    video: VisualConditionLatent {
                        shape: [1, 2, 1, 4, 4],
                        data: &anchor_first,
                    },
                    anchor: KeyframeAnchor::First,
                },
                AnchorLatentInput {
                    video: VisualConditionLatent {
                        shape: [1, 2, 1, 4, 4],
                        data: &anchor_last,
                    },
                    anchor: KeyframeAnchor::Last,
                },
            ],
            2,
        )
        .unwrap();

        assert_eq!(guide_rows, 12);
        assert_eq!(anchor_rows, 8);

        // Verify exact 5-stage RNG draw order!
        let labels: Vec<&str> = rng.trace.iter().map(|(l, _)| l.as_str()).collect();
        assert_eq!(
            labels,
            vec![
                "cond_video.0",
                "target_video",
                "target_audio",
                "guide_video",
                "anchor_video.0",
                "anchor_video.1",
            ]
        );

        // Verify audio conditions (guide audio + ref audio) are CLEAN (exact original values, never noised!).
        assert_eq!(&plan.audio_latents[..guide_aud.len()], &guide_aud[..]);
        assert_eq!(
            &plan.audio_latents[guide_aud.len()..guide_aud.len() + aud_cond.len()],
            &aud_cond[..]
        );

        // Verify anchors sit immediately after text with exact FL2VA first/last rotary coords!
        let target_start_pos = plan.position_ids[plan.video_indices[plan.num_condition_video_rows]];
        // AnchorLast was inserted second so it sits at indices 4..8, AnchorFirst at 8..12.
        let spans: Vec<f64> = (0..7)
            .map(|i| H3_ROPE_FRAME_RESCALE * H3_ROPE_FRAMES_PER_LATENT[i % 5])
            .collect();
        let expected_last_t = target_start_pos[0] + pairwise_sum_f64(&spans) - H3_ROPE_FRAME_RESCALE;
        assert!((plan.position_ids[4][0] - expected_last_t).abs() < 1e-12);
        assert!((plan.position_ids[8][0] - target_start_pos[0]).abs() < 1e-12);

        // Guide video rows sit at condition video indices `anchor_rows .. anchor_rows + guide_rows`,
        // with exact target video (t, h, w) coordinates!
        for i in 0..guide_rows {
            let g_pos = plan.position_ids[plan.video_indices[anchor_rows + i]];
            let t_pos = plan.position_ids[plan.video_indices[plan.num_condition_video_rows + i]];
            assert_eq!(g_pos, t_pos);
        }

        // Build timestep plan BEFORE unprotect_guide, then unprotect_guide permutes guide rows
        // right before target video and shrinks protected_prefix!
        let sched = H3DualSchedule::build(4, false).unwrap();
        plan.build_timestep_plan(&sched).unwrap();
        let protected_before = plan.protected_prefix();
        let moved = plan.unprotect_guide(anchor_rows, guide_rows).unwrap();
        assert_eq!(moved, guide_rows);
        assert_eq!(plan.protected_prefix(), protected_before - guide_rows);

        // After unprotect_guide, guide rows sit immediately before the first target video row!
        let first_target_pos = plan.video_indices[plan.num_condition_video_rows];
        for i in 0..guide_rows {
            assert_eq!(
                plan.video_indices[anchor_rows + i],
                first_target_pos - guide_rows + i
            );
            // Rotary coordinates stayed identical!
            let g_pos = plan.position_ids[plan.video_indices[anchor_rows + i]];
            let t_pos = plan.position_ids[plan.video_indices[plan.num_condition_video_rows + i]];
            assert_eq!(g_pos, t_pos);
        }
    }

    #[test]
    fn clip_rows_thin_and_release_preserve_positions_and_contract_sequence() {
        let text_tags = vec![1; 4];
        let refs = vec![
            RefLayoutEntry::image(4, 4),          // 4 rows (kept through thin & release)
            RefLayoutEntry::video(7, 4, 4, 0),    // 7 frames * 4 rows = 28 rows (public video!)
            RefLayoutEntry::context(Some([7, 4, 4]), 0), // 28 rows (carried context — NOT public!)
        ];
        let mut plan = Ref2VaPackedPlan::build(&text_tags, &refs, 64, 64, 22, H3_PATCH_SIZE, 8, 4)
            .unwrap();
        let sched = H3DualSchedule::pdd8_turbo().unwrap();
        plan.build_timestep_plan(&sched).unwrap();

        let total_initial = plan.total_tokens();
        let target_video_t0_before =
            plan.position_ids[plan.video_indices[plan.num_condition_video_rows]][0];
        let mut clips = ClipRows::new(&plan, &refs, 0).unwrap();
        assert!(clips.releases());

        // Record original rotary times of even frames (0, 2, 4, 6) of the public video ref.
        let even_times_before: Vec<f64> = [0usize, 2, 4, 6]
            .iter()
            .map(|&f| plan.position_ids[plan.video_indices[4 + f * 4]][0])
            .collect();

        // Thin drops odd frames (1, 3, 5) = 3 * 4 = 12 rows.
        let dropped_thin = clips.thin(&mut plan).unwrap();
        assert_eq!(dropped_thin, 12);
        assert_eq!(plan.total_tokens(), total_initial - 12);
        assert_eq!(plan.num_condition_video_rows, 4 + 16 + 28);
        assert!(clips.releases());

        // Kept even frames retain their exact original rotary times!
        let even_times_after: Vec<f64> = (0..4)
            .map(|k| plan.position_ids[plan.video_indices[4 + k * 4]][0])
            .collect();
        assert_eq!(even_times_after, even_times_before);
        // Target video origin unchanged!
        assert_eq!(
            plan.position_ids[plan.video_indices[plan.num_condition_video_rows]][0],
            target_video_t0_before
        );

        // Release drops remaining 4 * 4 = 16 public video ref rows, leaving image ref (4) + carried context (28)!
        let dropped_release = clips.release(&mut plan).unwrap();
        assert_eq!(dropped_release, 16);
        assert!(!clips.releases());
        assert_eq!(plan.total_tokens(), total_initial - 28);
        assert_eq!(plan.num_condition_video_rows, 4 + 28);
        assert_eq!(plan.row_timestep_plan[0].timestep_indices.len(), plan.total_tokens());
    }

    #[test]
    fn qwen3vl_prompt_ordering_and_modality_tags_match_encoders_py() {
        let refs = vec![
            QwenRefSpec {
                kind: RefKind::Audio,
                has_audio: true,
                image_vision_tokens: 0,
                video_block_vision_tokens: 0,
                video_num_frames: 0,
            },
            QwenRefSpec {
                kind: RefKind::Image,
                has_audio: false,
                image_vision_tokens: 3,
                video_block_vision_tokens: 0,
                video_num_frames: 0,
            },
            QwenRefSpec {
                kind: RefKind::Video,
                has_audio: true,
                image_vision_tokens: 0,
                video_block_vision_tokens: 2,
                video_num_frames: 36, // 2 fps -> indices [0, 12, 24] -> timestamps [0.0, 0.5, 1.0, 1.0] -> blocks [0.25, 1.0]
            },
        ];

        let pres = build_ref2va_qwen_presentation(
            "A cinematic shot",
            &refs,
            f64::from(H3_FPS),
            H3_QWEN_VIDEO_SAMPLE_FPS,
            H3_QWEN_TEMPORAL_PATCH_SIZE,
        )
        .unwrap();

        // Notice Python's round-half-to-even: 0.25 -> "<0.2 seconds>"!
        assert_eq!(
            pres.prompt_string,
            "<Audio 1>: <Picture 1>: <|vision_start|><|image_pad|><|image_pad|><|image_pad|><|vision_end|><Audio 2>: <Video 1>: <0.2 seconds><|vision_start|><|video_pad|><|video_pad|><|vision_end|><1.0 seconds><|vision_start|><|video_pad|><|video_pad|><|vision_end|>A cinematic shot"
        );

        let token_tags = pres.build_token_tags(|s| s.len());
        // Vision tokens tagged 0 (video), text tokens tagged 1 (text).
        assert!(token_tags.contains(&H3_VIDEO_TAG));
        assert!(token_tags.contains(&H3_TEXT_TAG));
        assert_eq!(
            pres.segment_tags,
            vec![
                H3_TEXT_TAG,  // <Audio 1>:
                H3_TEXT_TAG,  // <Picture 1>:
                H3_VIDEO_TAG, // image vision
                H3_TEXT_TAG,  // <Audio 2>:
                H3_TEXT_TAG,  // <Video 1>:
                H3_TEXT_TAG,  // <0.2 seconds>
                H3_VIDEO_TAG, // video block 0
                H3_TEXT_TAG,  // <1.0 seconds>
                H3_VIDEO_TAG, // video block 1
                H3_TEXT_TAG,  // prompt
            ]
        );
    }

    #[test]
    fn four_slot_deduplicated_timesteps_and_adaln_indices() {
        let text_tags = vec![1; 2];
        let refs = vec![RefLayoutEntry::image(4, 4), RefLayoutEntry::audio(4)];
        let mut plan = Ref2VaPackedPlan::build(&text_tags, &refs, 64, 64, 22, H3_PATCH_SIZE, 8, 4)
            .unwrap();
        let sched = H3DualSchedule::pdd8_turbo().unwrap();
        plan.build_timestep_plan(&sched).unwrap();

        // Step 0: t_video == t_audio == 0.0 -> 3 unique slots [0.0, 0.999, 1.0].
        assert_eq!(plan.row_timestep_plan[0].unique_timesteps, vec![0.0, 0.999, 1.0]);
        // Step 1: t_video != t_audio -> 4 unique slots [t_v, t_a, 0.999, 1.0] sorted ascending!
        let s1 = &plan.row_timestep_plan[1];
        assert_eq!(s1.unique_timesteps.len(), 4);
        for w in s1.unique_timesteps.windows(2) {
            assert!(w[0] < w[1]);
        }
        let adaln = s1.adaln_indices(&plan.token_tags).unwrap();
        assert_eq!(adaln.len(), plan.total_tokens());
        // Condition audio row sits at t = 1.0 (slot 3), tag = 2 -> adaln row = 3*3 + 2 = 11.
        let cond_aud_row = plan.audio_indices[0];
        assert_eq!(adaln[cond_aud_row], 3 * 3 + usize::from(H3_AUDIO_TAG));
        // Condition video row sits at t = 0.999 (slot 2), tag = 0 -> adaln row = 2*3 + 0 = 6.
        let cond_vid_row = plan.video_indices[0];
        assert_eq!(adaln[cond_vid_row], 2 * 3 + usize::from(H3_VIDEO_TAG));

        // Calling apply_guide_rows / apply_anchor_rows after build_timestep_plan must be refused.
        assert!(matches!(
            plan.apply_guide_rows(&[0.0_f32; 4 * 8], None),
            Err(MinimaxH3Error::Schedule(_))
        ));
        assert!(matches!(
            plan.apply_anchor_rows(&[0.0_f32; 4 * 8], KeyframeAnchor::First),
            Err(MinimaxH3Error::Schedule(_))
        ));

        // Malformed RefLayoutEntry (zero spatial dim, inconsistent has_audio=false with audio_rows>0) refused.
        let bad_zero_dim = [RefLayoutEntry::image(0, 4)];
        assert!(Ref2VaPackedPlan::build(&text_tags, &bad_zero_dim, 64, 64, 22, H3_PATCH_SIZE, 8, 4).is_err());
        let bad_audio_mismatch = [RefLayoutEntry {
            kind: RefKind::Audio,
            has_audio: false,
            is_public: true,
            visual_shape: None,
            audio_rows: 8,
        }];
        assert!(Ref2VaPackedPlan::build(&text_tags, &bad_audio_mismatch, 64, 64, 22, H3_PATCH_SIZE, 8, 4).is_err());
    }
}
