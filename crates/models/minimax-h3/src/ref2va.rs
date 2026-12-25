//! Generalized MiniMax-H3 `Ref2VA` multi-reference packing, video-edit plate `guide_rows`,
//! keyframe `anchor_rows`, Cozy 3-cut `ClipRows` compression (`motion_size` / `thin` / `release`),
//! exact 5-stage RNG draw order, 4-slot deduplicated timestep planning, and Qwen3-VL multimodal
//! prompt ordering helper.
//!
//! Matches `diffusers/modular_pipelines/minimax_h3/{before_denoise,encoders}.py` and
//! `packages/minimax-h3/minimax_h3/{reference_rows,guide_rows,official}.py` verbatim.

use serde::{Deserialize, Serialize};
use strassen_media::fit::{clamp_aspect_dims, sample_uniform_video_frames, scaled_grid_size};
use strassen_model::MultimodalRefLimits;

use crate::{
    H3_AUDIO_CHANNELS, H3_AUDIO_TAG, H3_CANVAS_MULTIPLE, H3_KEYFRAME_NOISE_AUG,
    H3_ROPE_FRAME_RESCALE, H3_ROPE_FRAMES_PER_LATENT, H3_TEXT_TAG, H3_VAE_SPATIAL_COMPRESSION,
    H3_VIDEO_TAG, H3DualSchedule, KeyframeAnchor, MinimaxH3Error, MinimaxH3Scheduler, Result,
    audio_latent_num_frames, patchify_video_latents, resolve_canvas_size, spatial_position_grid,
    temporal_position_grid, video_latent_num_frames,
};

pub const H3_MAX_IMAGE_REFERENCES: usize = 9;
pub const H3_MAX_VIDEO_REFERENCES: usize = 3;
pub const H3_MAX_AUDIO_REFERENCES: usize = 3;
pub const H3_MAX_REFERENCES: usize = 12;
pub const H3_REFERENCE_IMAGE_SHORT_EDGE: u32 = 2048;
pub const H3_MAX_CANVAS_RATIO: u32 = 4;
pub const H3_MOTION_CANVAS_DIVISOR: u32 = 2;
pub const H3_MOTION_FRAME_STRIDE: usize = 2;
pub const H3_MOTION_GRID: u32 = H3_CANVAS_MULTIPLE;
pub const H3_QWEN_VIDEO_SAMPLE_FPS: f64 = 2.0;
pub const H3_QWEN_TEMPORAL_PATCH_SIZE: usize = 2;

const H3_REF_LIMITS: MultimodalRefLimits = MultimodalRefLimits {
    max_images: H3_MAX_IMAGE_REFERENCES,
    max_videos: H3_MAX_VIDEO_REFERENCES,
    max_audios: H3_MAX_AUDIO_REFERENCES,
    max_total: H3_MAX_REFERENCES,
    require_visual_with_audio: true,
};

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

/// Validate the official ordered-reference cardinality policy before encoding
/// (`<= 9` images, `<= 3` videos, `<= 3` audios, `1..=12` total, never audio-only).
pub fn validate_reference_policy(kinds: &[RefKind]) -> Result<RefPolicyFacts> {
    let images = kinds.iter().filter(|&&k| k == RefKind::Image).count();
    let videos = kinds.iter().filter(|&&k| k == RefKind::Video).count();
    let audios = kinds.iter().filter(|&&k| k == RefKind::Audio).count();
    H3_REF_LIMITS
        .validate("MiniMax-H3", images, videos, audios)
        .map_err(|e| MinimaxH3Error::InvalidRequest(e.to_string()))?;
    Ok(RefPolicyFacts {
        images,
        videos,
        audios,
        total: kinds.len(),
    })
}

/// Clamp `(width, height)` so its aspect ratio stays within `[1/4, 4]` (`official.py::within_ratio`).
pub fn within_ratio(width: u32, height: u32) -> (u32, u32) {
    clamp_aspect_dims(width, height, H3_MAX_CANVAS_RATIO)
}

/// Cozy 3-cut Cut 1 (`reference_rows.py::motion_size`): shrink `(height, width)` to half-edge
/// rounded to nearest `32` (ties-to-even), clamped `>= 32`.
pub fn motion_size(height: u32, width: u32) -> (u32, u32) {
    scaled_grid_size(height, width, H3_MOTION_CANVAS_DIVISOR, H3_MOTION_GRID)
}

/// Resolve the `(height, width)` a clip is read at (`official.py::clip_size`).
pub fn clip_size(width: u32, height: u32, guide: bool) -> Result<(u32, u32)> {
    let (cw, ch) = within_ratio(width, height);
    let canvas = resolve_canvas_size(f64::from(cw), f64::from(ch))?;
    Ok(if guide {
        (canvas.height, canvas.width)
    } else {
        motion_size(canvas.height, canvas.width)
    })
}

// ============================================================================
// Exact FP64 RoPE Helpers & Ref2VA Packed Sequence Builder
// ============================================================================

/// Pairwise FP64 summation matching NumPy `np.sum` for bit-exact last-frame rotary anchor time.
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

/// Compute continuous FP64 `(h, w)` RoPE coordinates for a sub-rectangle `(patch_row_off,
/// patch_col_off, ref_lat_h, ref_lat_w)` embedded inside a target canvas `(target_lat_h,
/// target_lat_w)` (used by [`strassen_media::edit_frame::OutpaintStrategy::UnpaddedShiftedRope`]).
pub fn subrect_frame_position_grid(
    ref_latent_h: u32,
    ref_latent_w: u32,
    patch_row_off: u32,
    patch_col_off: u32,
    target_latent_h: u32,
    target_latent_w: u32,
    patch_h: u32,
    patch_w: u32,
) -> Vec<(f64, f64)> {
    let sqrt_area = (f64::from(target_latent_h) * f64::from(target_latent_w)).sqrt();
    let full_h = spatial_position_grid(target_latent_h, patch_h, sqrt_area);
    let full_w = spatial_position_grid(target_latent_w, patch_w, sqrt_area);
    let (rh_p, rw_p) = ((ref_latent_h / patch_h) as usize, (ref_latent_w / patch_w) as usize);
    let (r0, c0) = (patch_row_off as usize, patch_col_off as usize);
    let mut frame_hw = Vec::with_capacity(rh_p * rw_p);
    for r in 0..rh_p {
        let hv = full_h[(r0 + r).min(full_h.len().saturating_sub(1))];
        for c in 0..rw_p {
            let wv = full_w[(c0 + c).min(full_w.len().saturating_sub(1))];
            frame_hw.push((hv, wv));
        }
    }
    frame_hw
}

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

/// Reference descriptor for layout packing (`Ref2VaPackedPlan::build`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RefLayoutEntry {
    pub kind: RefKind,
    pub has_audio: bool,
    pub is_public: bool,
    pub visual_shape: Option<[u32; 3]>,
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
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepTimestepPlan {
    pub unique_timesteps: Vec<f32>,
    pub timestep_indices: Vec<usize>,
}

impl StepTimestepPlan {
    /// Compute per-row 3-modality AdaLN index `timestep_idx * 3 + token_tag`.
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

    pub fn slot_for(&self, timestep: f32) -> Option<usize> {
        let bits = timestep.to_bits();
        self.unique_timesteps
            .iter()
            .position(|t| t.to_bits() == bits)
    }
}

/// Build the deduplicated sorted `(unique_timesteps, timestep_indices)` pair for one step.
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
    if num_condition_video_rows > video_indices.len()
        || num_condition_audio_rows > audio_indices.len()
    {
        return Err(MinimaxH3Error::Geometry(format!(
            "condition rows ({num_condition_video_rows}/{num_condition_audio_rows}) exceed total ({}/{})",
            video_indices.len(),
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

    let mut unique = row_ts.clone();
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

fn filter_packed_rows(data: &[f32], kept: &[bool], row_width: usize, kept_count: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(kept_count * row_width);
    for (row_idx, &k) in kept.iter().enumerate() {
        if k {
            let start = row_idx * row_width;
            out.extend_from_slice(&data[start..start + row_width]);
        }
    }
    out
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
    pub position_ids: Vec<[f64; 3]>,
    pub token_tags: Vec<u8>,
    pub text_indices: Vec<usize>,
    pub video_indices: Vec<usize>,
    pub audio_indices: Vec<usize>,
    pub num_condition_video_rows: usize,
    pub num_condition_audio_rows: usize,
    pub carried_video_rows: usize,
    pub guide_video_rows: usize,
    pub video_latents: Vec<f32>,
    pub audio_latents: Vec<f32>,
    pub row_timestep_plan: Vec<StepTimestepPlan>,
}

impl Ref2VaPackedPlan {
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

        let (mut num_ref_video_rows, mut num_ref_audio_rows) = (0usize, 0usize);
        for r in references {
            if !r.has_audio && r.audio_rows > 0 {
                return Err(MinimaxH3Error::Geometry(format!(
                    "reference of kind {:?} has has_audio=false with non-zero audio_rows ({})",
                    r.kind, r.audio_rows
                )));
            }
            if r.kind == RefKind::Audio {
                if r.visual_shape.is_some() || !r.has_audio {
                    return Err(MinimaxH3Error::Geometry(
                        "audio reference must omit visual_shape and set has_audio=true".into(),
                    ));
                }
            } else if let Some([tf, lh, lw]) = r.visual_shape {
                if lh == 0
                    || lw == 0
                    || !lh.is_multiple_of(patch_h)
                    || !lw.is_multiple_of(patch_w)
                {
                    return Err(MinimaxH3Error::Geometry(format!(
                        "reference latent spatial dims ({lh}, {lw}) must be positive multiples of patch ({patch_h}, {patch_w})"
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
                    rotary_time += 1.0;
                }
                RefKind::Audio => {
                    let ref_aud_latents = r.audio_rows / audio_channels;
                    fill_audio_positions(
                        &mut position_ids,
                        cursor,
                        ref_aud_latents,
                        rotary_time,
                        &target_width_grid,
                        audio_channels,
                    );
                    audio_indices.extend(cursor..cursor + r.audio_rows);
                    cursor += r.audio_rows;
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
                    for (f_idx, ft) in temporal_position_grid(tf, rotary_time).into_iter().enumerate() {
                        let base = cursor + f_idx * per_frame;
                        for (p_idx, &(hv, wv)) in frame_grid.iter().enumerate() {
                            position_ids[base + p_idx] = [ft, hv, wv];
                        }
                    }
                    video_indices.extend(cursor..cursor + n_vid_rows);
                    cursor += n_vid_rows;

                    let video_span: f64 = (0..(tf as usize))
                        .map(|idx| H3_ROPE_FRAME_RESCALE * H3_ROPE_FRAMES_PER_LATENT[idx % 5])
                        .sum();
                    rotary_time += (ref_aud_latents as f64).max(video_span);
                }
            }
        }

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

        for (f_idx, tv) in temporal_position_grid(num_latent_frames, rotary_time)
            .into_iter()
            .enumerate()
        {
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

        let (total_vid, total_aud) = (video_indices.len(), audio_indices.len());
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

    #[inline]
    pub fn total_tokens(&self) -> usize {
        self.token_tags.len()
    }

    #[inline]
    pub fn target_video_rows(&self) -> usize {
        self.video_indices
            .len()
            .saturating_sub(self.num_condition_video_rows)
    }

    #[inline]
    pub fn target_audio_rows(&self) -> usize {
        self.audio_indices
            .len()
            .saturating_sub(self.num_condition_audio_rows)
    }

    #[inline]
    pub fn protected_prefix(&self) -> usize {
        self.text_indices.len() + self.num_condition_video_rows
            - self.carried_video_rows
            - self.guide_video_rows
            + self.audio_indices.len()
    }

    pub fn condition_video_slice(&self) -> &[f32] {
        &self.video_latents[..self.num_condition_video_rows * self.video_patch_dim]
    }

    pub fn target_video_slice(&self) -> &[f32] {
        &self.video_latents[self.num_condition_video_rows * self.video_patch_dim..]
    }

    pub fn condition_audio_slice(&self) -> &[f32] {
        &self.audio_latents[..self.num_condition_audio_rows * self.audio_in_channels]
    }

    pub fn target_audio_slice(&self) -> &[f32] {
        &self.audio_latents[self.num_condition_audio_rows * self.audio_in_channels..]
    }

    pub fn set_latents(&mut self, video_latents: Vec<f32>, audio_latents: Vec<f32>) -> Result<()> {
        let want_v = self.video_indices.len() * self.video_patch_dim;
        let want_a = self.audio_indices.len() * self.audio_in_channels;
        if video_latents.len() != want_v || audio_latents.len() != want_a {
            return Err(MinimaxH3Error::Geometry(format!(
                "packed latent len mismatch: video {} (want {want_v}), audio {} (want {want_a})",
                video_latents.len(),
                audio_latents.len()
            )));
        }
        self.video_latents = video_latents;
        self.audio_latents = audio_latents;
        Ok(())
    }

    /// Overwrite ONLY the denoised target `(video, audio)` suffix slices in-place while preserving
    /// every conditioning prefix row (`cr-497` step-boundary checkpointing).
    pub fn set_target_latents(&mut self, target_video: &[f32], target_audio: &[f32]) -> Result<()> {
        let v_off = self.num_condition_video_rows * self.video_patch_dim;
        let a_off = self.num_condition_audio_rows * self.audio_in_channels;
        let want_v = self.video_latents.len().saturating_sub(v_off);
        let want_a = self.audio_latents.len().saturating_sub(a_off);
        if target_video.len() != want_v || target_audio.len() != want_a {
            return Err(MinimaxH3Error::Geometry(format!(
                "target latent len mismatch: video {} (want {want_v}), audio {} (want {want_a})",
                target_video.len(),
                target_audio.len()
            )));
        }
        self.video_latents[v_off..].copy_from_slice(target_video);
        self.audio_latents[a_off..].copy_from_slice(target_audio);
        Ok(())
    }

    fn prepend_condition_rows(
        &mut self,
        new_pos: Vec<[f64; 3]>,
        new_tags: Vec<u8>,
        video_rows: &[f32],
        count_video: usize,
        audio_rows: Option<&[f32]>,
        count_audio: usize,
    ) {
        let count = count_video + count_audio;
        let text = self.text_indices.len();
        self.position_ids.splice(text..text, new_pos);
        self.token_tags.splice(text..text, new_tags);
        for idx in self.video_indices.iter_mut().chain(self.audio_indices.iter_mut()) {
            if *idx >= text {
                *idx += count;
            }
        }
        let mut new_v_idx: Vec<usize> = (text..text + count_video).collect();
        new_v_idx.extend_from_slice(&self.video_indices);
        self.video_indices = new_v_idx;
        self.num_condition_video_rows += count_video;
        let mut combined_v = Vec::with_capacity(video_rows.len() + self.video_latents.len());
        combined_v.extend_from_slice(video_rows);
        combined_v.extend_from_slice(&self.video_latents);
        self.video_latents = combined_v;

        if count_audio > 0
            && let Some(ga) = audio_rows
        {
            let mut new_a_idx: Vec<usize> = (text + count_video..text + count).collect();
            new_a_idx.extend_from_slice(&self.audio_indices);
            self.audio_indices = new_a_idx;
            self.num_condition_audio_rows += count_audio;
            let mut combined_a = Vec::with_capacity(ga.len() + self.audio_latents.len());
            combined_a.extend_from_slice(ga);
            combined_a.extend_from_slice(&self.audio_latents);
            self.audio_latents = combined_a;
        }
    }

    /// Pack a video-edit plate (`guide_rows.py::guide_rows`) immediately after text at target
    /// `(t, h, w)` rotary coordinates.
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
        let mut new_pos: Vec<[f64; 3]> = target_video[..count_video]
            .iter()
            .map(|&row| self.position_ids[row])
            .collect();
        let mut new_tags: Vec<u8> = target_video[..count_video]
            .iter()
            .map(|&row| self.token_tags[row])
            .collect();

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

        self.prepend_condition_rows(
            new_pos,
            new_tags,
            guide_video_rows,
            count_video,
            guide_audio_rows,
            count_audio,
        );
        Ok(count_video)
    }

    /// Pack one keyframe anchor (`guide_rows.py::anchor_rows`) immediately after text at exact
    /// FL2VA first or last rotary coordinates.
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
        self.prepend_condition_rows(grid, tags, anchor_video_rows, count, None, 0);
        Ok(count)
    }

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

    pub fn select_rows(&mut self, keep: &[bool]) -> Result<()> {
        if keep.len() != self.token_tags.len() {
            return Err(MinimaxH3Error::Geometry(format!(
                "select_rows mask len ({}) != total_tokens ({})",
                keep.len(),
                self.token_tags.len()
            )));
        }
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

        let remap = |indices: &[usize], kept: &[bool]| -> Vec<usize> {
            indices
                .iter()
                .zip(kept.iter())
                .filter_map(|(&old, &k)| k.then_some(new_pos[old]))
                .collect()
        };
        self.video_indices = remap(&self.video_indices, &video_kept);
        self.audio_indices = remap(&self.audio_indices, &audio_kept);
        self.text_indices = remap(&self.text_indices, &text_kept);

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
        self.video_latents = filter_packed_rows(
            &self.video_latents,
            &video_kept,
            self.video_patch_dim,
            self.video_indices.len(),
        );
        self.audio_latents = filter_packed_rows(
            &self.audio_latents,
            &audio_kept,
            self.audio_in_channels,
            self.audio_indices.len(),
        );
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
        for idx in self
            .video_indices
            .iter_mut()
            .chain(self.audio_indices.iter_mut())
            .chain(self.text_indices.iter_mut())
        {
            *idx = moved[*idx];
        }
        self.position_ids = order.iter().map(|&old| self.position_ids[old]).collect();
        self.token_tags = order.iter().map(|&old| self.token_tags[old]).collect();
        for step in &mut self.row_timestep_plan {
            step.timestep_indices = order.iter().map(|&old| step.timestep_indices[old]).collect();
        }
        Ok(())
    }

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
        if !block.iter().enumerate().all(|(i, &idx)| idx == start + i) || target < start + count {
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

    pub fn unprotect_guide(&mut self, first: usize, count: usize) -> Result<usize> {
        let moved = self.unprotect_video_run(first, count)?;
        self.guide_video_rows += moved;
        Ok(moved)
    }
}

// ============================================================================
// Cozy 3-Cut Video-Ref Compression (`ClipRows`: thin & release)
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClipRows {
    pub frame: Vec<i64>,
}

impl ClipRows {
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
                    frame[offset + f * per_frame..offset + (f + 1) * per_frame].fill(f as i64);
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

    pub fn thin(&mut self, plan: &mut Ref2VaPackedPlan) -> Result<usize> {
        self.drop_matching(plan, |f| !(f as usize).is_multiple_of(H3_MOTION_FRAME_STRIDE))
    }

    pub fn releases(&self) -> bool {
        self.frame.iter().any(|&f| f >= 0)
    }

    pub fn release(&mut self, plan: &mut Ref2VaPackedPlan) -> Result<usize> {
        self.drop_matching(plan, |_| true)
    }

    fn drop_matching(&mut self, plan: &mut Ref2VaPackedPlan, pred: impl Fn(i64) -> bool) -> Result<usize> {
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
        if dropped_count > 0 {
            plan.select_rows(&keep_packed)?;
            self.frame = kept_frames;
        }
        Ok(dropped_count)
    }
}

// ============================================================================
// Exact 5-Stage RNG Draw Order
// ============================================================================

pub trait GaussianRng {
    fn draw_normal(&mut self, label: &str, shape: &[usize]) -> Vec<f32>;
}

#[derive(Debug, Clone)]
pub struct DeterministicNormalRng {
    inner: strassen_components::fixture::DeterministicNormalRng,
    pub trace: Vec<(String, Vec<usize>)>,
}

impl DeterministicNormalRng {
    pub fn new(seed: u64) -> Self {
        Self {
            inner: strassen_components::fixture::DeterministicNormalRng::with_offset_seed(seed),
            trace: Vec::new(),
        }
    }
}

impl GaussianRng for DeterministicNormalRng {
    fn draw_normal(&mut self, label: &str, shape: &[usize]) -> Vec<f32> {
        self.trace.push((label.to_owned(), shape.to_vec()));
        self.inner.next_gaussian_vec(shape.iter().copied().product())
    }
}

#[derive(Debug, Clone)]
pub struct VisualConditionLatent<'a> {
    pub shape: [usize; 5],
    pub data: &'a [f32],
}

#[derive(Debug, Clone)]
pub struct GuideLatentInput<'a> {
    pub video: VisualConditionLatent<'a>,
    pub audio_rows: Option<&'a [f32]>,
}

#[derive(Debug, Clone)]
pub struct AnchorLatentInput<'a> {
    pub video: VisualConditionLatent<'a>,
    pub anchor: KeyframeAnchor,
}

fn noise_and_patchify_condition<R: GaussianRng>(
    rng: &mut R,
    label: &str,
    cond: &VisualConditionLatent<'_>,
    video_latent_channels: usize,
    require_single_frame: bool,
) -> Result<Vec<f32>> {
    let [b, c, f, h, w] = cond.shape;
    if b != 1 || c != video_latent_channels || (require_single_frame && f != 1) {
        return Err(MinimaxH3Error::Geometry(format!(
            "{label} shape {:?} expected [1, {video_latent_channels}, {}, H, W]",
            cond.shape,
            if require_single_frame { "1" } else { "T" }
        )));
    }
    let noise = rng.draw_normal(label, &cond.shape);
    let noised = MinimaxH3Scheduler::scale_noise(cond.data, &noise, H3_KEYFRAME_NOISE_AUG)?;
    patchify_video_latents(&noised, c, f, h, w)
}

/// Populate a [`Ref2VaPackedPlan`] using the exact 5-stage Python RNG draw order:
/// 1. `cond_video.{idx}` (`t_aug = 0.999`)
/// 2. `target_video`
/// 3. `target_audio`
/// 4. `guide_video` (`t_aug = 0.999`; guide audio stays clean)
/// 5. `anchor_video.{idx}` (`t_aug = 0.999`)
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
    // Stage 1: visual condition noises in packed order.
    let mut cond_video_rows = Vec::new();
    for (idx, cond) in visual_conditions.iter().enumerate() {
        let packed = noise_and_patchify_condition(
            rng,
            &format!("cond_video.{idx}"),
            cond,
            video_latent_channels,
            false,
        )?;
        cond_video_rows.extend_from_slice(&packed);
    }
    let expected_cond_video = plan.num_condition_video_rows * plan.video_patch_dim;
    if cond_video_rows.len() != expected_cond_video {
        return Err(MinimaxH3Error::Geometry(format!(
            "packed visual condition rows ({}) != layout reservation ({expected_cond_video})",
            cond_video_rows.len()
        )));
    }

    // Stage 2: target video noise.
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

    // Stage 3: target audio noise.
    let target_a_rows =
        rng.draw_normal("target_audio", &[plan.target_audio_rows(), plan.audio_in_channels]);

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

    // Stage 4: guide_rows video noise (guide audio stays clean).
    let guide_count = if let Some(g) = guide {
        let packed =
            noise_and_patchify_condition(rng, "guide_video", &g.video, video_latent_channels, false)?;
        plan.apply_guide_rows(&packed, g.audio_rows)?
    } else {
        0
    };

    // Stage 5: anchor_rows video noises in anchor order.
    let mut anchor_count = 0usize;
    for (idx, a) in anchors.iter().enumerate() {
        let packed = noise_and_patchify_condition(
            rng,
            &format!("anchor_video.{idx}"),
            &a.video,
            video_latent_channels,
            true,
        )?;
        anchor_count += plan.apply_anchor_rows(&packed, a.anchor)?;
    }
    Ok((guide_count, anchor_count))
}

// ============================================================================
// Qwen3-VL Multimodal Prompt Ordering Helper
// ============================================================================

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QwenRefSpec {
    pub kind: RefKind,
    pub has_audio: bool,
    pub image_vision_tokens: usize,
    pub video_block_vision_tokens: usize,
    pub video_num_frames: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum QwenPresentationSegment {
    Text(String),
    ImageVision { num_pad_tokens: usize },
    VideoVision { num_pad_tokens: usize },
}

impl QwenPresentationSegment {
    #[inline]
    pub fn modality_tag(&self) -> u8 {
        match self {
            Self::Text(_) => H3_TEXT_TAG,
            Self::ImageVision { .. } | Self::VideoVision { .. } => H3_VIDEO_TAG,
        }
    }

    pub fn render(&self) -> String {
        match self {
            Self::Text(s) => s.clone(),
            Self::ImageVision { num_pad_tokens } => {
                format!("<|vision_start|>{}<|vision_end|>", "<|image_pad|>".repeat(*num_pad_tokens))
            }
            Self::VideoVision { num_pad_tokens } => {
                format!("<|vision_start|>{}<|vision_end|>", "<|video_pad|>".repeat(*num_pad_tokens))
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QwenPresentation {
    pub segments: Vec<QwenPresentationSegment>,
    pub prompt_string: String,
    pub segment_tags: Vec<u8>,
}

impl QwenPresentation {
    pub fn build_token_tags<F>(&self, mut count_text_tokens: F) -> Vec<u8>
    where
        F: FnMut(&str) -> usize,
    {
        let mut tags = Vec::new();
        for seg in &self.segments {
            match seg {
                QwenPresentationSegment::Text(s) => {
                    tags.extend(std::iter::repeat_n(H3_TEXT_TAG, count_text_tokens(s)));
                }
                QwenPresentationSegment::ImageVision { num_pad_tokens }
                | QwenPresentationSegment::VideoVision { num_pad_tokens } => {
                    tags.extend(std::iter::repeat_n(H3_VIDEO_TAG, num_pad_tokens + 2));
                }
            }
        }
        tags
    }
}

pub fn sample_video_condition_frames(
    num_frames: usize,
    fps: f64,
    sample_fps: f64,
    temporal_patch: usize,
) -> Result<(Vec<usize>, Vec<f64>)> {
    sample_uniform_video_frames(num_frames, fps, sample_fps, temporal_patch)
        .map_err(|e| MinimaxH3Error::InvalidRequest(e.to_string()))
}

pub fn format_video_timestamp_tag(ts: f64) -> String {
    let tenths = (ts * 10.0).round_ties_even();
    format!("<{:.1} seconds>", tenths / 10.0)
}

pub fn build_ref2va_qwen_presentation(
    prompt: &str,
    references: &[QwenRefSpec],
    fps: f64,
    sample_fps: f64,
    temporal_patch: usize,
) -> Result<QwenPresentation> {
    let mut segments = Vec::new();
    let (mut img_idx, mut vid_idx, mut aud_idx) = (0usize, 0usize, 0usize);

    for r in references {
        if r.has_audio {
            aud_idx += 1;
            segments.push(QwenPresentationSegment::Text(format!("<Audio {aud_idx}>: ")));
        }
        match r.kind {
            RefKind::Image => {
                img_idx += 1;
                segments.push(QwenPresentationSegment::Text(format!("<Picture {img_idx}>: ")));
                segments.push(QwenPresentationSegment::ImageVision {
                    num_pad_tokens: r.image_vision_tokens,
                });
            }
            RefKind::Video => {
                vid_idx += 1;
                segments.push(QwenPresentationSegment::Text(format!("<Video {vid_idx}>: ")));
                let (_, block_timestamps) =
                    sample_video_condition_frames(r.video_num_frames, fps, sample_fps, temporal_patch)?;
                for ts in block_timestamps {
                    segments.push(QwenPresentationSegment::Text(format_video_timestamp_tag(ts)));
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
