//! Generalized MiniMax-H3 `Ref2VA` multi-reference packing, video-edit plate `guide_rows`,
//! keyframe `anchor_rows`, downscale-only `<= 768p` conditioning clip sizing (`clip_canvas_size`),
//! uniform Sol block-sparse unprotection (`unprotect_guide` / `unprotect_reference_videos`),
//! exact 5-stage RNG draw order, 4-slot deduplicated timestep planning, and Qwen3-VL multimodal
//! prompt ordering helper.
//!
//! Matches `diffusers/modular_pipelines/minimax_h3/{before_denoise,encoders}.py` and
//! upstream ComfyUI `comfy_extras/nodes_minimax_h3.py` (`adapt_canvas` downscale-only semantics).

use serde::{Deserialize, Serialize};
use strassen::adapter::InferenceProfile;
use strassen::prelude::{
    PcrgPruneConfig, PcrgRgbVideoGuide, SpatialRgbGuide, WhiteMarginPruneConfig,
    prune_static_video_tokens_2d_with_rgb_guide, prune_white_margin_tokens_guide,
};
use strassen_media::fit::{
    cap_reference_video_size, clamp_aspect_dims, sample_uniform_video_frames,
};

use crate::{
    CanvasSize, H3_AUDIO_CHANNELS, H3_AUDIO_TAG, H3_CANVAS_MULTIPLE, H3_DEFAULT_HEIGHT,
    H3_DEFAULT_WIDTH, H3_KEYFRAME_NOISE_AUG, H3_ROPE_FRAME_RESCALE, H3_ROPE_FRAMES_PER_LATENT,
    H3_TEXT_TAG, H3_VAE_SPATIAL_COMPRESSION, H3_VIDEO_TAG, H3DualSchedule, KeyframeAnchor,
    MinimaxH3Error, MinimaxH3Scheduler, Result, audio_latent_num_frames, patchify_video_latents,
    spatial_position_grid, temporal_position_grid, video_latent_num_frames,
};

pub use cozy_model_catalog::models::minimax_h3::subjects::{
    H3_MAX_AUDIO_REFERENCES, H3_MAX_IMAGE_REFERENCES, H3_MAX_REFERENCES, H3_MAX_VIDEO_REFERENCES,
};
pub const H3_REFERENCE_IMAGE_SHORT_EDGE: u32 = 2048;
pub const H3_MAX_CANVAS_RATIO: u32 = 4;
pub const H3_QWEN_VIDEO_SAMPLE_FPS: f64 = 2.0;
pub const H3_QWEN_TEMPORAL_PATCH_SIZE: usize = 2;
/// Sol block-sparse key/query block size in tokens (`block_sparse_select.cu` / `comfy_kitchen.cu`).
pub const H3_SOL_BLOCK_SIZE: usize = 64;
/// What an [`InferenceProfile`] leaves out of a clip (`cr-623`): only `Aggressive` leaves out still 8×8 tiles, of clips to guide a video
/// and to refer to alike. A tile is 256 × 256 pixels and counts as still while a hand or a shoe moves in it, so that changes people.
pub fn clip_pruning(profile: InferenceProfile) -> Option<PcrgPruneConfig> {
    (profile == InferenceProfile::Aggressive).then(|| PcrgPruneConfig {
        anchor_every_frames: 8,
        l2_rel_threshold: 0.08,
        min_keep_ratio: 0.20,
        max_keep_ratio: 0.65,
        preserve_first_frame: true,
        preserve_last_frame: false,
        spatial_detail_sensitivity: 1.5,
        spatial_flat_floor: 0.10,
        auto_noise_floor_multiplier: 1.90,
        max_auto_threshold: 0.65,
        tile_size: 8,
        rgb_delta_threshold: 0.060,
        rgb_spatial_detail_sensitivity: 1.2,
        rgb_spatial_flat_floor: 0.05,
        rgb_detail_weight_cap: 2.0,
        tile_score_quantile: 0.75,
        require_rgb_guide: false,
    })
}

/// Summary of PCRG static-patch pruning applied to conditioning video latents in [`Ref2VaPackedPlan`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct H3PcrgSummary {
    pub videos_pruned: usize,
    pub total_video_tokens: usize,
    pub kept_video_tokens: usize,
    pub pruned_video_tokens: usize,
    /// Whether RGB pixel-guided scoring was active (`cr-623`).
    #[serde(default)]
    pub rgb_guided: bool,
    /// Token-weighted mean spatial detail energy across pruned videos (`cr-623`).
    #[serde(default)]
    pub mean_spatial_energy: f32,
    /// Token-weighted clip-adaptive 30th-percentile spatial gradient baseline (`p30(g)`).
    #[serde(default)]
    pub spatial_floor_p30: f32,
    /// Token-weighted 15th-percentile frame-to-frame temporal noise floor (`p15`).
    #[serde(default)]
    pub temporal_noise_p15: f32,
    /// Token-weighted effective base temporal threshold used after auto-calibration.
    #[serde(default)]
    pub effective_threshold: f32,
    /// Token-weighted median (`p50`) frame-to-frame temporal relative-L2 delta.
    #[serde(default)]
    pub delta_p50: f32,
    /// Token-weighted 75th-percentile (`p75`) frame-to-frame temporal relative-L2 delta.
    #[serde(default)]
    pub delta_p75: f32,
}

impl H3PcrgSummary {
    #[inline]
    pub fn kept_ratio(self) -> f32 {
        if self.total_video_tokens == 0 {
            1.0
        } else {
            (self.kept_video_tokens as f64 / self.total_video_tokens as f64) as f32
        }
    }
}

/// Packed-sequence span of one `RefKind::Image` conditioning reference inside
/// [`Ref2VaPackedPlan`]'s `protected_prefix` prior to PCRG / white-margin pruning (`cr-677`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageRefPackedSpan {
    /// 0-based index in the `references` slice (`ref #i`).
    pub ref_idx: usize,
    /// 0-based index in the `visual_conditions` / `image_rgb_guides` slice.
    pub vis_idx: usize,
    /// Starting packed row index inside `[0..protected_prefix)`.
    pub packed_start: usize,
    /// DiT latent patch grid height (`latent_h / patch_h`).
    pub grid_h: usize,
    /// DiT latent patch grid width (`latent_w / patch_w`).
    pub grid_w: usize,
}

/// Per-reference white-margin pruning outcome recorded by
/// [`Ref2VaPackedPlan::apply_white_margin_pruning_spans`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct H3WhiteMarginRefPrune {
    pub ref_idx: usize,
    pub kept_tokens: usize,
    pub total_tokens: usize,
    pub dropped_tokens: usize,
}

impl H3WhiteMarginRefPrune {
    #[inline]
    pub fn dropped_pct(self) -> f64 {
        if self.total_tokens == 0 {
            0.0
        } else {
            (self.dropped_tokens as f64 / self.total_tokens as f64) * 100.0
        }
    }
}

/// Summary of border-connected white-margin pruning applied to non-edit `RefKind::Image`
/// references inside [`Ref2VaPackedPlan`] (`cr-677`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct H3WhiteMarginPruneSummary {
    pub pruned_refs: Vec<H3WhiteMarginRefPrune>,
    pub total_tokens_before: usize,
    pub total_tokens_after: usize,
    pub dropped_tokens: usize,
}

/// Declarative per-modality and total reference limits for MiniMax-H3 multimodal requests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MultimodalRefLimits {
    max_images: usize,
    max_videos: usize,
    max_audios: usize,
    max_total: usize,
    require_visual_with_audio: bool,
}

impl MultimodalRefLimits {
    fn validate(&self, model: &str, images: usize, videos: usize, audios: usize) -> Result<()> {
        let total = images + videos + audios;
        if images > self.max_images {
            return Err(MinimaxH3Error::InvalidRequest(format!(
                "{model} accepts at most {} image references, got {images}",
                self.max_images
            )));
        }
        if videos > self.max_videos {
            return Err(MinimaxH3Error::InvalidRequest(format!(
                "{model} accepts at most {} video references, got {videos}",
                self.max_videos
            )));
        }
        if audios > self.max_audios {
            return Err(MinimaxH3Error::InvalidRequest(format!(
                "{model} accepts at most {} audio references, got {audios}",
                self.max_audios
            )));
        }
        if !(1..=self.max_total).contains(&total) {
            return Err(MinimaxH3Error::InvalidRequest(format!(
                "{model} needs 1..={} references, got {total}",
                self.max_total
            )));
        }
        if self.require_visual_with_audio && audios == total {
            return Err(MinimaxH3Error::InvalidRequest(format!(
                "audio-only {model} requests are refused: an audio reference must be paired with at least one image or video reference"
            )));
        }
        Ok(())
    }
}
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
    H3_REF_LIMITS.validate("MiniMax-H3", images, videos, audios)?;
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

/// Resolve the downscale-only `<= 768p` [`CanvasSize`] for any MiniMax-H3 conditioning video
/// clip (identical for both Alissonerdx `VideoFor::Guide` and Akatz `VideoFor::Reference` /
/// `<Video 1>`), clamping extreme aspect ratios into `[1/4, 4]` and never upscaling smaller
/// sources (`cr-578`).
pub fn clip_canvas_size(width: u32, height: u32) -> Result<CanvasSize> {
    if width == 0 || height == 0 {
        return Err(MinimaxH3Error::Geometry(format!(
            "video clip dimensions must be positive, got {width}x{height}"
        )));
    }
    let (cw, ch) = within_ratio(width, height);
    let (cap_w, cap_h) = cap_reference_video_size(
        cw,
        ch,
        H3_DEFAULT_WIDTH,
        H3_DEFAULT_HEIGHT,
        H3_CANVAS_MULTIPLE,
    );
    // Re-clamp after grid snapping: both axes are already multiples of `H3_CANVAS_MULTIPLE`, so
    // `within_ratio` preserves 32-px alignment, never upscales, and strictly guarantees `[1/4, 4]`.
    let (final_w, final_h) = within_ratio(cap_w, cap_h);
    Ok(CanvasSize {
        width: final_w,
        height: final_h,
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
/// target_lat_w)`.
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
    pub ref_video_rows: usize,
    pub video_latents: Vec<f32>,
    pub audio_latents: Vec<f32>,
    pub row_timestep_plan: Vec<StepTimestepPlan>,
}

/// Trim trailing Conv1d / AAC-padding or excess conditioning audio latent ticks evenly across
/// BOTH stereo channels (`[2 * src_ticks, a_channels]` -> `[2 * target_ticks, a_channels]`).
pub fn trim_stereo_audio_latent_ticks(
    rows: Vec<f32>,
    a_channels: usize,
    target_ticks: usize,
) -> Vec<f32> {
    let stereo_channels = H3_AUDIO_CHANNELS as usize;
    if a_channels == 0 || stereo_channels == 0 {
        return rows;
    }
    let stereo_stride = stereo_channels * a_channels;
    if !rows.len().is_multiple_of(stereo_stride) {
        return rows;
    }
    let src_ticks = rows.len() / stereo_stride;
    if src_ticks <= target_ticks {
        return rows;
    }
    let mut trimmed = Vec::with_capacity(stereo_channels * target_ticks * a_channels);
    for ch in 0..stereo_channels {
        let start = ch * src_ticks * a_channels;
        trimmed.extend_from_slice(&rows[start..start + target_ticks * a_channels]);
    }
    trimmed
}

/// Keep the **trailing** `target_ticks` per stereo channel (`[2 * src_ticks, a_channels]` ->
/// `[2 * target_ticks, a_channels]`), used after encoding a 5 s causal audio lead-in so the
/// AudioVAE Transformer `pre_block` enters a pickup/retake seam with warm context (`cr-669`).
pub fn slice_trailing_stereo_audio_latent_ticks(
    rows: Vec<f32>,
    a_channels: usize,
    target_ticks: usize,
) -> Vec<f32> {
    let stereo_channels = H3_AUDIO_CHANNELS as usize;
    if a_channels == 0 || stereo_channels == 0 {
        return rows;
    }
    let stereo_stride = stereo_channels * a_channels;
    if !rows.len().is_multiple_of(stereo_stride) {
        return rows;
    }
    let src_ticks = rows.len() / stereo_stride;
    if src_ticks <= target_ticks {
        return rows;
    }
    let skip_ticks = src_ticks - target_ticks;
    let mut sliced = Vec::with_capacity(stereo_channels * target_ticks * a_channels);
    for ch in 0..stereo_channels {
        let start = (ch * src_ticks + skip_ticks) * a_channels;
        sliced.extend_from_slice(&rows[start..start + target_ticks * a_channels]);
    }
    sliced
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
        Self::build_with_audio(
            text_token_tags,
            references,
            width,
            height,
            num_frames,
            patch_size,
            video_patch_dim,
            audio_in_channels,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn build_with_audio(
        text_token_tags: &[u8],
        references: &[RefLayoutEntry],
        width: u32,
        height: u32,
        num_frames: u32,
        patch_size: [u32; 3],
        video_patch_dim: usize,
        audio_in_channels: usize,
        include_target_audio: bool,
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
        let num_audio_latents = if include_target_audio {
            audio_latent_num_frames(num_frames) as usize
        } else {
            0
        };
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
            ref_video_rows: 0,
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
            - self.ref_video_rows
            + self.audio_indices.len()
    }

    /// Packed video patch rows per target latent frame (`(latent_h / patch_h) * (latent_w / patch_w)`).
    #[inline]
    pub fn target_rows_per_frame(&self) -> usize {
        let [_, patch_h, patch_w] = self.patch_size;
        if patch_h == 0 || patch_w == 0 || self.target_video_rows() == 0 {
            return 0;
        }
        ((self.latent_height / patch_h) as usize) * ((self.latent_width / patch_w) as usize)
    }

    /// Unprotected conditioning video rows positioned between `protected_prefix` and target video
    /// (`carried_video_rows + guide_video_rows + ref_video_rows`).
    #[inline]
    pub fn unprotected_cond_video_rows(&self) -> usize {
        self.carried_video_rows
            .saturating_add(self.guide_video_rows)
            .saturating_add(self.ref_video_rows)
    }

    /// Key-side exact Sol sink token count (`sink_k_tokens`, `cr-678`).
    ///
    /// When `include_target_frame0` is `true` and Target Frame 0 begins immediately after
    /// `protected_prefix()` (`unprotected_cond_video_rows() == 0`), extends the key-only sink to
    /// cover 100% of `protected_prefix() + target_rows_per_frame()`, rounded up to a full
    /// 64-token Sol block boundary and clamped to `total_tokens()`. Every late video query block
    /// (`t = 1..F-1`) then attends exact to Target Frame 0's K/V blocks while Target Frame 0
    /// queries themselves remain sparse (`sink_q_tokens = protected_prefix()`).
    ///
    /// When unprotected conditioning video rows `U` sit between `P` and target video
    /// (`[P | U | TV]`), returns `protected_prefix()` so `U` is not forced dense.
    #[inline]
    pub fn sol_sink_k_tokens(&self, include_target_frame0: bool) -> usize {
        let total = self.total_tokens();
        let p = self.protected_prefix().min(total);
        if !include_target_frame0 {
            return p;
        }
        let frame0 = self.target_rows_per_frame();
        if frame0 == 0
            || self.unprotected_cond_video_rows() > 0
            || self.video_indices.get(self.num_condition_video_rows).copied() != Some(p)
        {
            return p;
        }
        let raw_end = p.saturating_add(frame0).min(total);
        raw_end.next_multiple_of(H3_SOL_BLOCK_SIZE).min(total)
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

    fn target_aligned_audio_positions(
        &self,
        audio_latents: usize,
        too_long_msg: &str,
    ) -> Result<(Vec<[f64; 3]>, Vec<u8>)> {
        let audio_channels = H3_AUDIO_CHANNELS as usize;
        let target_video = &self.video_indices[self.num_condition_video_rows..];
        let target_audio = &self.audio_indices[self.num_condition_audio_rows..];
        let max_latents = if target_audio.is_empty() {
            audio_latent_num_frames(self.num_frames) as usize
        } else {
            target_audio.len() / audio_channels
        };
        if audio_latents > max_latents {
            return Err(MinimaxH3Error::InvalidRequest(too_long_msg.into()));
        }
        let count_audio = audio_latents * audio_channels;
        let mut pos = Vec::with_capacity(count_audio);
        let mut tags = Vec::with_capacity(count_audio);
        if !target_audio.is_empty() {
            let target_latents = target_audio.len() / audio_channels;
            for ch in 0..audio_channels {
                for l in 0..audio_latents {
                    let src = target_audio[ch * target_latents + l];
                    pos.push(self.position_ids[src]);
                    tags.push(self.token_tags[src]);
                }
            }
        } else {
            // `target_audio_rows == 0` (`hear_source_audio=true, generate_audio=false`):
            // align clean locked conditioning audio directly onto target video's `rotary_time`
            // and spatial width endpoints so video tokens attend to speech/beats accurately.
            let rotary_time = target_video
                .first()
                .map_or(0.0, |&row| self.position_ids[row][0]);
            let [_, patch_h, patch_w] = self.patch_size;
            let (_, width_grid) =
                frame_position_grid(self.latent_height, self.latent_width, patch_h, patch_w);
            pos.resize(count_audio, [0.0; 3]);
            fill_audio_positions(
                &mut pos,
                0,
                audio_latents,
                rotary_time,
                &width_grid,
                audio_channels,
            );
            tags.extend(std::iter::repeat_n(H3_AUDIO_TAG, count_audio));
        }
        Ok((pos, tags))
    }

    /// Pack clean (`t = 1.0`) target-aligned conditioning audio rows immediately after text
    /// inside `protected_prefix`, `first_tick` ticks after `target_video[0]`'s exact `rotary_time`
    /// (Exact Audio Lock for Q1 `hear_source_audio=true, generate_audio=false` across `<Audio 1>`
    /// and `<Video 1>`).
    pub fn apply_locked_target_audio(&mut self, first_tick: usize, locked_audio_rows: &[f32]) -> Result<usize> {
        if !self.row_timestep_plan.is_empty() {
            return Err(MinimaxH3Error::Schedule(
                "apply_locked_target_audio must be called before build_timestep_plan".into(),
            ));
        }
        if locked_audio_rows.is_empty() {
            return Ok(0);
        }
        let audio_channels = H3_AUDIO_CHANNELS as usize;
        if !locked_audio_rows
            .len()
            .is_multiple_of(self.audio_in_channels * audio_channels)
        {
            return Err(MinimaxH3Error::Geometry(
                "locked_audio_rows length must be a multiple of 2 * audio_in_channels".into(),
            ));
        }
        let count_audio = locked_audio_rows.len() / self.audio_in_channels;
        let locked_latents = count_audio / audio_channels;
        let ticks = first_tick + locked_latents;
        let (pos, tags) = self.target_aligned_audio_positions(
            ticks,
            "locked conditioning audio is longer than the render",
        )?;
        let (new_pos, new_tags) =
            pos.into_iter().zip(tags).enumerate().filter(|(i, _)| i % ticks >= first_tick).map(|(_, row)| row).unzip();
        self.prepend_condition_rows(
            new_pos,
            new_tags,
            &[],
            0,
            Some(locked_audio_rows),
            count_audio,
        );
        Ok(count_audio)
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
            let (aud_pos, aud_tags) = self.target_aligned_audio_positions(
                guide_latents,
                "a guide video's soundtrack is longer than the render's",
            )?;
            new_pos.extend(aud_pos);
            new_tags.extend(aud_tags);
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
        let ordered: Vec<usize> = keep
            .iter()
            .enumerate()
            .filter_map(|(i, &k)| k.then_some(i))
            .collect();
        self.select_and_reorder_rows(&ordered)
    }

    /// Compact and/or reorder the packed sequence to the exact sequence of unique old packed row
    /// indices `ordered_packed_indices`, preserving 1-to-1 correspondence across `video_indices`,
    /// `video_latents`, `audio_indices`, `audio_latents`, `text_indices`, `position_ids`,
    /// `token_tags`, `row_timestep_plan`, `protected_prefix`, and `num_condition_video_rows`.
    ///
    /// Kept unprotected conditioning video rows (`old_packed >= old_prefix`) are reordered inside
    /// `video_indices` and `video_latents` to match their ascending new packed order so `runner.rs`
    /// coalesces tile-major `U` into a single contiguous `H3StaticRun::CondVideo` slice (`cr-623`).
    pub fn select_and_reorder_rows(&mut self, ordered_packed_indices: &[usize]) -> Result<()> {
        let old_total = self.token_tags.len();
        let mut new_pos: Vec<Option<usize>> = vec![None; old_total];
        for (new_idx, &old_idx) in ordered_packed_indices.iter().enumerate() {
            if old_idx >= old_total || new_pos[old_idx].is_some() {
                return Err(MinimaxH3Error::Geometry(format!(
                    "select_and_reorder_rows index {old_idx} is out of bounds or duplicated (total_tokens={old_total})"
                )));
            }
            new_pos[old_idx] = Some(new_idx);
        }

        let old_prefix = self.protected_prefix();
        let old_cond_v = self.num_condition_video_rows;
        let dropped_unprotected_cond_v = self.video_indices[..old_cond_v]
            .iter()
            .filter(|&&idx| idx >= old_prefix && new_pos[idx].is_none())
            .count();

        // Partition kept condition video slots into protected (kept in original logical order) and
        // unprotected (sorted by ascending `new_packed_idx` so tile-major `U` coalesces into one
        // contiguous `CondVideo` run while keeping `video_indices` and `video_latents` 1-to-1).
        let mut kept_unprot_cond_v: Vec<(usize, usize)> = Vec::new();
        for (old_slot, &old_p) in self.video_indices[..old_cond_v].iter().enumerate() {
            if let Some(np) = new_pos[old_p]
                && old_p >= old_prefix
            {
                kept_unprot_cond_v.push((np, old_slot));
            }
        }
        kept_unprot_cond_v.sort_unstable_by_key(|&(np, _)| np);
        let mut unprot_iter = kept_unprot_cond_v.into_iter();

        let mut new_video_indices = Vec::with_capacity(self.video_indices.len());
        let mut new_video_old_slots = Vec::with_capacity(self.video_indices.len());
        for (old_slot, &old_p) in self.video_indices[..old_cond_v].iter().enumerate() {
            if let Some(np) = new_pos[old_p] {
                if old_p < old_prefix {
                    new_video_indices.push(np);
                    new_video_old_slots.push(old_slot);
                } else {
                    let (sorted_np, sorted_old_slot) =
                        unprot_iter.next().expect("unprotected slot count matches");
                    new_video_indices.push(sorted_np);
                    new_video_old_slots.push(sorted_old_slot);
                }
            }
        }
        let new_cond_v = new_video_indices.len();
        for (offset, &old_p) in self.video_indices[old_cond_v..].iter().enumerate() {
            if let Some(np) = new_pos[old_p] {
                new_video_indices.push(np);
                new_video_old_slots.push(old_cond_v + offset);
            }
        }

        let audio_kept: Vec<bool> = self.audio_indices.iter().map(|&i| new_pos[i].is_some()).collect();
        let text_kept: Vec<bool> = self.text_indices.iter().map(|&i| new_pos[i].is_some()).collect();

        self.num_condition_video_rows = new_cond_v;
        self.num_condition_audio_rows = audio_kept[..self.num_condition_audio_rows]
            .iter()
            .filter(|&&k| k)
            .count();

        if dropped_unprotected_cond_v > 0 {
            let mut rem = dropped_unprotected_cond_v;
            for counter in [
                &mut self.ref_video_rows,
                &mut self.guide_video_rows,
                &mut self.carried_video_rows,
            ] {
                let take = rem.min(*counter);
                *counter -= take;
                rem -= take;
            }
        }

        if !self.video_latents.is_empty() {
            let mut gathered = Vec::with_capacity(new_video_old_slots.len() * self.video_patch_dim);
            for &old_slot in &new_video_old_slots {
                let start = old_slot * self.video_patch_dim;
                gathered.extend_from_slice(&self.video_latents[start..start + self.video_patch_dim]);
            }
            self.video_latents = gathered;
        }
        self.video_indices = new_video_indices;

        let remap = |indices: &[usize], kept: &[bool]| -> Vec<usize> {
            indices
                .iter()
                .zip(kept.iter())
                .filter_map(|(&old, &k)| k.then(|| new_pos[old].expect("kept row has new_pos")))
                .collect()
        };
        self.audio_indices = remap(&self.audio_indices, &audio_kept);
        self.text_indices = remap(&self.text_indices, &text_kept);

        if !self.audio_latents.is_empty() {
            self.audio_latents = filter_packed_rows(
                &self.audio_latents,
                &audio_kept,
                self.audio_in_channels,
                self.audio_indices.len(),
            );
        }

        self.position_ids = ordered_packed_indices
            .iter()
            .map(|&old| self.position_ids[old])
            .collect();
        self.token_tags = ordered_packed_indices
            .iter()
            .map(|&old| self.token_tags[old])
            .collect();
        for step in &mut self.row_timestep_plan {
            step.timestep_indices = ordered_packed_indices
                .iter()
                .map(|&old| step.timestep_indices[old])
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
        let prefix = self.protected_prefix();
        let target = self.video_indices[conditions];
        if !block.iter().enumerate().all(|(i, &idx)| idx == start + i)
            || start + count > prefix
            || target < start + count
        {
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

    /// Permute every public reference video (`RefKind::Video` with `is_public == true`, i.e.
    /// `<Video 1>`, `<Video 2>`, ...) out of `protected_prefix` right before the first target
    /// video row so Sol block-sparse attention covers conditioning video tokens uniformly across
    /// both Alissonerdx (`VideoFor::Guide`) and Akatz (`RefKind::Video`), while keeping text,
    /// reference images, keyframe anchors, and audio safely inside `protected_prefix` (`cr-578`).
    ///
    /// `start` is the number of prepended condition video rows before `references` in
    /// `self.video_indices` (`anchor_rows + guide_rows`).
    pub fn unprotect_reference_videos(
        &mut self,
        references: &[RefLayoutEntry],
        start: usize,
    ) -> Result<usize> {
        let [_, patch_h, patch_w] = self.patch_size;
        let mut offset = start;
        let mut runs = Vec::new();
        // Pre-validate every reference shape and total row count before mutating `self` so an
        // error never leaves the packed sequence partially permuted.
        for r in references {
            if !matches!(r.kind, RefKind::Image | RefKind::Video) {
                continue;
            }
            let [tf, lh, lw] = r.visual_shape.ok_or_else(|| {
                MinimaxH3Error::Geometry("visual reference missing visual_shape".into())
            })?;
            let per_frame = ((lh / patch_h) as usize) * ((lw / patch_w) as usize);
            let total_rows = (tf as usize) * per_frame;
            if offset + total_rows > self.num_condition_video_rows {
                return Err(MinimaxH3Error::Geometry(
                    "video reference rows disagree with the packed layout".into(),
                ));
            }
            if r.is_public_video() {
                runs.push((offset, total_rows));
            }
            offset += total_rows;
        }
        if offset != self.num_condition_video_rows {
            return Err(MinimaxH3Error::Geometry(format!(
                "video reference rows ({offset}) disagree with num_condition_video_rows ({})",
                self.num_condition_video_rows
            )));
        }

        let mut total_moved = 0usize;
        for (run_offset, run_rows) in runs {
            let moved = self.unprotect_video_run(run_offset, run_rows)?;
            self.ref_video_rows += moved;
            total_moved += moved;
        }
        Ok(total_moved)
    }

    /// Apply modular PCRG static-patch pruning (`strassen::diffusion::pcrg`) orthogonally to clean
    /// conditioning video latents for BOTH Alissonerdx (`guide_video`) AND Akatz
    /// (`RefKind::Video` with `is_public == true`, i.e. `<Video 1>`..`<Video k>`), compacting the
    /// packed sequence via [`Self::select_and_reorder_rows`] while preserving exact 3D RoPE `position_ids`,
    /// `token_tags`, `video_indices`, `audio_indices`, and `protected_prefix()` (`cr-577` / `cr-578`).
    ///
    /// Never prunes target latents, text, keyframe anchors, reference images, carried continuation
    /// contexts, audio, or clips with `< 2` latent frames. Must be called BEFORE
    /// [`Self::build_timestep_plan`] (and AFTER `unprotect_guide` / `unprotect_carried` /
    /// `unprotect_reference_videos`).
    #[allow(clippy::too_many_arguments)]
    pub fn apply_pcrg_pruning(
        &mut self,
        guide_clean: Option<&VisualConditionLatent<'_>>,
        references: &[RefLayoutEntry],
        visual_conditions: &[VisualConditionLatent<'_>],
        anchor_rows: usize,
        guide_rows: usize,
        cfg: &PcrgPruneConfig,
    ) -> Result<H3PcrgSummary> {
        self.apply_pcrg_pruning_with_rgb_guides(
            guide_clean,
            None,
            references,
            visual_conditions,
            &[],
            anchor_rows,
            guide_rows,
            cfg,
        )
    }

    /// Apply modular PCRG static-patch pruning (`strassen::diffusion::pcrg`) with optional RGB
    /// pixel-space guides (`PcrgRgbVideoGuide`, `cr-623`) orthogonally to BOTH Alissonerdx
    /// (`guide_video`) AND Akatz (`RefKind::Video` with `is_public == true`, i.e. `<Video 1>`..`<Video k>`).
    ///
    /// When `vis_rgb_guides` is non-empty, its length MUST match `visual_conditions.len()`.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_pcrg_pruning_with_rgb_guides(
        &mut self,
        guide_clean: Option<&VisualConditionLatent<'_>>,
        guide_rgb: Option<&PcrgRgbVideoGuide>,
        references: &[RefLayoutEntry],
        visual_conditions: &[VisualConditionLatent<'_>],
        vis_rgb_guides: &[Option<&PcrgRgbVideoGuide>],
        anchor_rows: usize,
        guide_rows: usize,
        cfg: &PcrgPruneConfig,
    ) -> Result<H3PcrgSummary> {
        if !self.row_timestep_plan.is_empty() {
            return Err(MinimaxH3Error::Schedule(
                "apply_pcrg_pruning must be called before build_timestep_plan".into(),
            ));
        }
        if !vis_rgb_guides.is_empty() && vis_rgb_guides.len() != visual_conditions.len() {
            return Err(MinimaxH3Error::Geometry(format!(
                "vis_rgb_guides len ({}) != visual_conditions len ({})",
                vis_rgb_guides.len(),
                visual_conditions.len()
            )));
        }
        let [_, patch_h, patch_w] = self.patch_size;
        let patch_area = (patch_h as usize) * (patch_w as usize);
        if anchor_rows.saturating_add(guide_rows) > self.num_condition_video_rows {
            return Err(MinimaxH3Error::Geometry(format!(
                "anchor_rows ({anchor_rows}) + guide_rows ({guide_rows}) exceed num_condition_video_rows ({})",
                self.num_condition_video_rows
            )));
        }

        // Pre-validate every guide and reference video shape before mutating `self`.
        struct PruneTarget<'a> {
            logical_offset: usize,
            frames: usize,
            frame_height: usize,
            frame_width: usize,
            channels: usize,
            height: usize,
            width: usize,
            clean_data: &'a [f32],
            rgb_guide: Option<&'a PcrgRgbVideoGuide>,
        }
        let mut targets: Vec<PruneTarget<'_>> = Vec::new();

        if guide_rows > 0
            && let Some(g) = guide_clean
        {
            let [b, c, f, lh, lw] = g.shape;
            if b != 1
                || c * patch_area != self.video_patch_dim
                || !lh.is_multiple_of(patch_h as usize)
                || !lw.is_multiple_of(patch_w as usize)
            {
                return Err(MinimaxH3Error::Geometry(format!(
                    "guide clean latent shape {:?} incompatible with patch {:?} / patch_dim {}",
                    g.shape, self.patch_size, self.video_patch_dim
                )));
            }
            let frame_height = lh / patch_h as usize;
            let frame_width = lw / patch_w as usize;
            let per_frame = frame_height * frame_width;
            if f * per_frame != guide_rows {
                return Err(MinimaxH3Error::Geometry(format!(
                    "guide clean latent rows ({}) != guide_rows ({guide_rows})",
                    f * per_frame
                )));
            }
            if f >= 2 {
                targets.push(PruneTarget {
                    logical_offset: anchor_rows,
                    frames: f,
                    frame_height,
                    frame_width,
                    channels: c,
                    height: lh,
                    width: lw,
                    clean_data: g.data,
                    rgb_guide: guide_rgb,
                });
            }
        }

        let mut offset = anchor_rows + guide_rows;
        let mut vis_idx = 0usize;
        for r in references {
            if !matches!(r.kind, RefKind::Image | RefKind::Video) {
                continue;
            }
            let [tf, lh, lw] = r.visual_shape.ok_or_else(|| {
                MinimaxH3Error::Geometry("visual reference missing visual_shape".into())
            })?;
            let vis = visual_conditions.get(vis_idx).ok_or_else(|| {
                MinimaxH3Error::Geometry(format!(
                    "missing visual condition latent at index {vis_idx}"
                ))
            })?;
            let vis_rgb = vis_rgb_guides.get(vis_idx).copied().flatten();
            vis_idx += 1;

            let frame_height = (lh / patch_h) as usize;
            let frame_width = (lw / patch_w) as usize;
            let per_frame = frame_height * frame_width;
            let total_rows = (tf as usize) * per_frame;
            if offset + total_rows > self.num_condition_video_rows {
                return Err(MinimaxH3Error::Geometry(
                    "video reference rows disagree with the packed layout".into(),
                ));
            }
            if r.is_public_video() && tf >= 2 {
                let [b, c, f, vh, vw] = vis.shape;
                if b != 1
                    || c * patch_area != self.video_patch_dim
                    || f != tf as usize
                    || vh != lh as usize
                    || vw != lw as usize
                    || !vh.is_multiple_of(patch_h as usize)
                    || !vw.is_multiple_of(patch_w as usize)
                {
                    return Err(MinimaxH3Error::Geometry(format!(
                        "reference video clean latent shape {:?} disagrees with layout [{tf}, {lh}, {lw}]",
                        vis.shape
                    )));
                }
                targets.push(PruneTarget {
                    logical_offset: offset,
                    frames: f,
                    frame_height: vh / patch_h as usize,
                    frame_width: vw / patch_w as usize,
                    channels: c,
                    height: vh,
                    width: vw,
                    clean_data: vis.data,
                    rgb_guide: vis_rgb,
                });
            }
            offset += total_rows;
        }
        if offset != self.num_condition_video_rows || vis_idx != visual_conditions.len() {
            return Err(MinimaxH3Error::Geometry(format!(
                "PCRG reference layout mismatch: offset={offset} (want {}), vis_idx={vis_idx} (want {})",
                self.num_condition_video_rows,
                visual_conditions.len()
            )));
        }

        if targets.is_empty() {
            return Ok(H3PcrgSummary::default());
        }

        let old_total = self.total_tokens();
        let mut summary = H3PcrgSummary::default();
        let mut rgb_guided_videos = 0usize;
        let mut weighted_spatial_energy_sum = 0.0_f64;
        let mut weighted_spatial_p30_sum = 0.0_f64;
        let mut weighted_temporal_p15_sum = 0.0_f64;
        let mut weighted_eff_thresh_sum = 0.0_f64;
        let mut weighted_delta_p50_sum = 0.0_f64;
        let mut weighted_delta_p75_sum = 0.0_f64;

        // Per-target replacement span `(packed_start, packed_len, ordered_kept_packed_indices)`.
        let mut span_replacements: Vec<(usize, usize, Vec<usize>)> =
            Vec::with_capacity(targets.len());
        for t in targets {
            if cfg.require_rgb_guide && t.rgb_guide.is_none() {
                continue;
            }
            let clean_packed =
                patchify_video_latents(t.clean_data, t.channels, t.frames, t.height, t.width)?;
            let res = prune_static_video_tokens_2d_with_rgb_guide(
                &clean_packed,
                t.frames,
                t.frame_height,
                t.frame_width,
                self.video_patch_dim,
                None,
                t.rgb_guide,
                cfg,
            )?;
            let w_tok = res.total_tokens as f64;
            summary.videos_pruned += 1;
            summary.total_video_tokens += res.total_tokens;
            summary.kept_video_tokens += res.kept_tokens;
            summary.pruned_video_tokens += res.pruned_tokens;
            if res.rgb_guided {
                rgb_guided_videos += 1;
            }
            weighted_spatial_energy_sum += f64::from(res.mean_spatial_energy) * w_tok;
            weighted_spatial_p30_sum += f64::from(res.spatial_floor_p30) * w_tok;
            weighted_temporal_p15_sum += f64::from(res.temporal_noise_p15) * w_tok;
            weighted_eff_thresh_sum += f64::from(res.effective_threshold) * w_tok;
            weighted_delta_p50_sum += f64::from(res.delta_p50) * w_tok;
            weighted_delta_p75_sum += f64::from(res.delta_p75) * w_tok;

            let span_slice = &self.video_indices[t.logical_offset..t.logical_offset + res.total_tokens];
            let span_start = span_slice[0];
            if !span_slice
                .iter()
                .enumerate()
                .all(|(i, &p)| p == span_start + i)
            {
                return Err(MinimaxH3Error::Geometry(format!(
                    "PCRG target video at logical_offset={} is not contiguous in packed order",
                    t.logical_offset
                )));
            }
            let ordered_packed: Vec<usize> = res
                .kept_indices_ordered()
                .into_iter()
                .map(|local_idx| self.video_indices[t.logical_offset + local_idx])
                .collect();
            span_replacements.push((span_start, res.total_tokens, ordered_packed));
        }
        let homogeneous_units =
            rgb_guided_videos == 0 || rgb_guided_videos == summary.videos_pruned;
        summary.rgb_guided = summary.videos_pruned > 0 && rgb_guided_videos == summary.videos_pruned;
        if summary.total_video_tokens > 0 && homogeneous_units {
            let denom = summary.total_video_tokens as f64;
            summary.mean_spatial_energy = (weighted_spatial_energy_sum / denom) as f32;
            summary.spatial_floor_p30 = (weighted_spatial_p30_sum / denom) as f32;
            summary.temporal_noise_p15 = (weighted_temporal_p15_sum / denom) as f32;
            summary.effective_threshold = (weighted_eff_thresh_sum / denom) as f32;
            summary.delta_p50 = (weighted_delta_p50_sum / denom) as f32;
            summary.delta_p75 = (weighted_delta_p75_sum / denom) as f32;
        }

        // Preserve `[0..protected_prefix)`, emit each pruned video's retained rows in
        // `kept_indices_ordered()` (tile-major 8x8 order even when `pruned == 0` to sharpen Sol
        // block-mean keys), and preserve target video/audio/carried rows in exact order.
        span_replacements.sort_unstable_by_key(|&(start, _, _)| start);
        let mut ordered_packed_indices = Vec::with_capacity(old_total);
        let mut cursor = 0usize;
        for (span_start, span_len, replacement) in span_replacements {
            if span_start < cursor {
                return Err(MinimaxH3Error::Geometry(
                    "overlapping PCRG video spans in packed sequence".into(),
                ));
            }
            ordered_packed_indices.extend(cursor..span_start);
            ordered_packed_indices.extend(replacement);
            cursor = span_start + span_len;
        }
        ordered_packed_indices.extend(cursor..old_total);

        let changed = ordered_packed_indices.len() != old_total
            || ordered_packed_indices
                .iter()
                .enumerate()
                .any(|(i, &p)| i != p);
        if changed {
            self.select_and_reorder_rows(&ordered_packed_indices)?;
        }
        Ok(summary)
    }

    /// Locate every single-frame `RefKind::Image` conditioning reference's contiguous packed span
    /// inside `[0..self.protected_prefix())` prior to PCRG / white-margin pruning (`cr-677`).
    ///
    /// Because PCRG only ever touches unprotected conditioning video rows `>= protected_prefix()`,
    /// spans captured here remain invariant across `apply_pcrg_pruning_with_rgb_guides` so both
    /// pruners compose cleanly in the same run.
    pub fn collect_image_ref_packed_spans(
        &self,
        references: &[RefLayoutEntry],
        start_logical_offset: usize,
    ) -> Result<Vec<ImageRefPackedSpan>> {
        let [_, patch_h, patch_w] = self.patch_size;
        let prefix = self.protected_prefix();
        let mut offset = start_logical_offset;
        let mut vis_idx = 0usize;
        let mut spans = Vec::new();

        for (ref_idx, r) in references.iter().enumerate() {
            if !matches!(r.kind, RefKind::Image | RefKind::Video) {
                continue;
            }
            let [tf, lh, lw] = r.visual_shape.ok_or_else(|| {
                MinimaxH3Error::Geometry("visual reference missing visual_shape".into())
            })?;
            let grid_h = (lh / patch_h) as usize;
            let grid_w = (lw / patch_w) as usize;
            let total_rows = (tf as usize) * grid_h * grid_w;
            if offset + total_rows > self.num_condition_video_rows {
                return Err(MinimaxH3Error::Geometry(
                    "reference visual rows disagree with num_condition_video_rows".into(),
                ));
            }
            if r.kind == RefKind::Image && tf == 1 && total_rows > 0 {
                let slice = &self.video_indices[offset..offset + total_rows];
                let packed_start = slice[0];
                if !slice
                    .iter()
                    .enumerate()
                    .all(|(i, &p)| p == packed_start + i)
                {
                    return Err(MinimaxH3Error::Geometry(format!(
                        "image reference {ref_idx} rows are not contiguous in packed order"
                    )));
                }
                if packed_start + total_rows > prefix {
                    return Err(MinimaxH3Error::Geometry(format!(
                        "image reference {ref_idx} span [{packed_start}..{}) exceeds protected_prefix ({prefix})",
                        packed_start + total_rows
                    )));
                }
                spans.push(ImageRefPackedSpan {
                    ref_idx,
                    vis_idx,
                    packed_start,
                    grid_h,
                    grid_w,
                });
            }
            offset += total_rows;
            vis_idx += 1;
        }
        if offset != self.num_condition_video_rows {
            return Err(MinimaxH3Error::Geometry(format!(
                "image span scan offset ({offset}) disagrees with num_condition_video_rows ({})",
                self.num_condition_video_rows
            )));
        }
        Ok(spans)
    }

    /// Apply targeted border-connected white-margin pruning (`cr-677`) to eligible non-edit
    /// `RefKind::Image` spans captured via [`Self::collect_image_ref_packed_spans`].
    ///
    /// Preserves exact original 3D RoPE `position_ids` on every kept patch, keeps `first_frame` /
    /// `last_frame` anchors, text, audio, edit images (`guide == None`), and target video 100%
    /// untouched, and shortens `protected_prefix()` cleanly by the exact dropped token count.
    /// Must be called BEFORE [`Self::build_timestep_plan`].
    pub fn apply_white_margin_pruning_spans(
        &mut self,
        spans: &[ImageRefPackedSpan],
        image_rgb_guides: &[Option<&SpatialRgbGuide>],
        cfg: &WhiteMarginPruneConfig,
    ) -> Result<H3WhiteMarginPruneSummary> {
        if !self.row_timestep_plan.is_empty() {
            return Err(MinimaxH3Error::Schedule(
                "apply_white_margin_pruning_spans must be called before build_timestep_plan".into(),
            ));
        }
        if spans.is_empty() {
            return Ok(H3WhiteMarginPruneSummary::default());
        }
        let prefix = self.protected_prefix();
        let total_tokens = self.total_tokens();
        let mut keep = vec![true; total_tokens];
        let mut summary = H3WhiteMarginPruneSummary::default();

        for &span in spans {
            let Some(guide) = image_rgb_guides.get(span.vis_idx).copied().flatten() else {
                continue;
            };
            let span_len = span.grid_h * span.grid_w;
            if span.packed_start + span_len > prefix {
                return Err(MinimaxH3Error::Geometry(format!(
                    "image reference {} span [{}..{}) exceeds protected_prefix ({prefix})",
                    span.ref_idx,
                    span.packed_start,
                    span.packed_start + span_len
                )));
            }
            if guide.height != span.grid_h || guide.width != span.grid_w {
                return Err(MinimaxH3Error::Geometry(format!(
                    "image reference {} RGB guide dims ({}x{}) != patch grid ({}x{})",
                    span.ref_idx, guide.height, guide.width, span.grid_h, span.grid_w
                )));
            }
            let res = prune_white_margin_tokens_guide(guide, cfg)?;
            summary.total_tokens_before += res.total_tokens;
            summary.total_tokens_after += res.kept_tokens;
            if res.activated {
                for (local_idx, &k) in res.kept_mask.iter().enumerate() {
                    if !k {
                        keep[span.packed_start + local_idx] = false;
                    }
                }
                summary.dropped_tokens += res.dropped_tokens;
                summary.pruned_refs.push(H3WhiteMarginRefPrune {
                    ref_idx: span.ref_idx,
                    kept_tokens: res.kept_tokens,
                    total_tokens: res.total_tokens,
                    dropped_tokens: res.dropped_tokens,
                });
            }
        }

        if summary.dropped_tokens > 0 {
            self.select_rows(&keep)?;
        }
        Ok(summary)
    }

    /// Convenience wrapper collecting `RefKind::Image` spans and applying border-connected
    /// white-margin pruning in one call when PCRG has not mutated conditioning video rows.
    pub fn apply_white_margin_pruning(
        &mut self,
        references: &[RefLayoutEntry],
        image_rgb_guides: &[Option<&SpatialRgbGuide>],
        anchor_rows: usize,
        guide_rows: usize,
        cfg: &WhiteMarginPruneConfig,
    ) -> Result<H3WhiteMarginPruneSummary> {
        let spans = self.collect_image_ref_packed_spans(references, anchor_rows + guide_rows)?;
        self.apply_white_margin_pruning_spans(&spans, image_rgb_guides, cfg)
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

    // Stage 3: target audio noise (skipped when `target_audio_rows == 0`, e.g. `generate_audio == false`).
    let target_a_rows = if plan.target_audio_rows() > 0 {
        rng.draw_normal("target_audio", &[plan.target_audio_rows(), plan.audio_in_channels])
    } else {
        Vec::new()
    };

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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MinimaxH3Config;

    #[test]
    fn clip_canvas_size_uses_downscale_only_768p_cap_with_aspect_clamp() {
        assert_eq!(clip_canvas_size(3840, 2160).unwrap(), CanvasSize { width: 1344, height: 768 });
        assert_eq!(clip_canvas_size(1920, 1080).unwrap(), CanvasSize { width: 1344, height: 768 });
        assert_eq!(clip_canvas_size(1280, 720).unwrap(), CanvasSize { width: 1280, height: 704 });
        assert_eq!(clip_canvas_size(640, 480).unwrap(), CanvasSize { width: 640, height: 480 });
        assert_eq!(clip_canvas_size(1080, 1920).unwrap(), CanvasSize { width: 768, height: 1344 });
        assert_eq!(clip_canvas_size(64, 64).unwrap(), CanvasSize { width: 64, height: 64 });
        assert!(clip_canvas_size(0, 720).is_err());

        // Extreme aspect ratios clamp strictly into `[1/4, 4]` even after 32-px grid snapping.
        let extreme = clip_canvas_size(3200, 400).unwrap();
        assert_eq!(extreme, CanvasSize { width: 1536, height: 384 });
        assert!(extreme.width <= extreme.height * H3_MAX_CANVAS_RATIO);
        assert_eq!(extreme.width % H3_CANVAS_MULTIPLE, 0);
        assert_eq!(extreme.height % H3_CANVAS_MULTIPLE, 0);

        let tiny_skinny = clip_canvas_size(256, 47).unwrap();
        assert_eq!(tiny_skinny, CanvasSize { width: 128, height: 32 });
        assert!(tiny_skinny.width <= tiny_skinny.height * H3_MAX_CANVAS_RATIO);
        assert_eq!(tiny_skinny.width % H3_CANVAS_MULTIPLE, 0);
        assert_eq!(tiny_skinny.height % H3_CANVAS_MULTIPLE, 0);
    }

    #[test]
    fn unprotect_reference_videos_moves_video_refs_past_prefix_and_preserves_rope_and_timesteps() {
        let cfg = MinimaxH3Config::ref2va();
        let patch = [1u32, 2, 2];
        let v_dim = cfg.video_patch_dim() as usize;
        let a_dim = cfg.audio_in_channels as usize;

        // Mixed references: Picture 1 (image), Video 1 (public video + audio), Picture 2 (image),
        // Video 2 (public video, silent), plus non-public carried context video + audio.
        let refs = vec![
            RefLayoutEntry::image(4, 4),          // 4 rows (must stay protected)
            RefLayoutEntry::video(3, 4, 4, 6),    // 12 vid rows (unprotect), 6 aud rows (protected)
            RefLayoutEntry::image(2, 4),          // 2 rows (must stay protected)
            RefLayoutEntry::video(2, 4, 4, 0),    // 8 vid rows (unprotect)
            RefLayoutEntry::context(Some([1, 4, 4]), 4), // 4 non-public vid rows + 4 aud rows
        ];
        let text_tags = vec![H3_TEXT_TAG; 5];
        let mut plan = Ref2VaPackedPlan::build(
            &text_tags,
            &refs,
            64,
            64,
            22,
            patch,
            v_dim,
            a_dim,
        )
        .unwrap();

        // Prepend a guide video (4 rows) and a first-frame anchor (4 rows) to test full stacking.
        let guide_rows = plan.apply_guide_rows(&vec![0.25_f32; 4 * v_dim], None).unwrap();
        let anchor_rows = plan
            .apply_anchor_rows(&vec![0.5_f32; 4 * v_dim], KeyframeAnchor::First)
            .unwrap();
        assert_eq!((guide_rows, anchor_rows), (4, 4));

        let sched = H3DualSchedule::pdd8_turbo().unwrap();
        plan.build_timestep_plan(&sched).unwrap();

        // Record exact pre-permutation RoPE coordinates, tags, and step-0 timesteps by logical row.
        let orig_text_pos: Vec<_> = plan.text_indices.iter().map(|&i| plan.position_ids[i]).collect();
        let orig_vid_pos: Vec<_> = plan.video_indices.iter().map(|&i| plan.position_ids[i]).collect();
        let orig_aud_pos: Vec<_> = plan.audio_indices.iter().map(|&i| plan.position_ids[i]).collect();
        let orig_vid_ts0: Vec<_> = plan
            .video_indices
            .iter()
            .map(|&i| plan.row_timestep_plan[0].timestep_indices[i])
            .collect();
        let orig_aud_ts0: Vec<_> = plan
            .audio_indices
            .iter()
            .map(|&i| plan.row_timestep_plan[0].timestep_indices[i])
            .collect();

        // Invalid reference list must fail atomically BEFORE mutating `plan`.
        let snapshot = plan.clone();
        assert!(
            plan.unprotect_reference_videos(&refs[..refs.len() - 1], anchor_rows + guide_rows)
                .is_err()
        );
        assert_eq!(plan, snapshot);

        let moved_guide = plan.unprotect_guide(anchor_rows, guide_rows).unwrap();
        assert_eq!(moved_guide, 4);
        let moved_refs = plan
            .unprotect_reference_videos(&refs, anchor_rows + guide_rows)
            .unwrap();
        assert_eq!(moved_refs, 12 + 8);
        assert_eq!(plan.ref_video_rows, 20);

        // Idempotent: calling again moves 0 rows and leaves protected_prefix unchanged.
        let prefix = plan.protected_prefix();
        assert_eq!(
            plan.unprotect_reference_videos(&refs, anchor_rows + guide_rows).unwrap(),
            0
        );
        assert_eq!(plan.protected_prefix(), prefix);

        // Expected protected set: text (5) + anchor (4) + img1 (4) + img2 (2) + carried_vid (4)
        // + all audio (ref_aud 6 + carried_aud 4 + target_aud).
        let expected_prefix = 5 + 4 + 4 + 2 + 4 + plan.audio_indices.len();
        assert_eq!(prefix, expected_prefix);

        // Text, anchors, ref images, carried (not yet unprotected), and ALL audio stay strictly
        // inside `[0..prefix)`.
        assert!(plan.text_indices.iter().all(|&i| i < prefix));
        assert!(plan.audio_indices.iter().all(|&i| i < prefix));
        // Logical video ranges:
        // [0..4): anchor (protected)
        // [4..8): guide (unprotected)
        // [8..12): img1 (protected)
        // [12..24): vid1 (unprotected)
        // [24..26): img2 (protected)
        // [26..34): vid2 (unprotected)
        // [34..38): non-public context (protected until unprotect_carried)
        // [38..): target video (unprotected)
        assert!(plan.video_indices[0..4].iter().all(|&i| i < prefix));
        assert!(plan.video_indices[4..8].iter().all(|&i| i >= prefix));
        assert!(plan.video_indices[8..12].iter().all(|&i| i < prefix));
        assert!(plan.video_indices[12..24].iter().all(|&i| i >= prefix));
        assert!(plan.video_indices[24..26].iter().all(|&i| i < prefix));
        assert!(plan.video_indices[26..34].iter().all(|&i| i >= prefix));
        assert!(plan.video_indices[34..38].iter().all(|&i| i < prefix));
        assert!(plan.video_indices[38..].iter().all(|&i| i >= prefix));

        // Exact RoPE position_ids, token_tags, and timestep slots preserved for every logical token!
        assert_eq!(
            plan.text_indices.iter().map(|&i| plan.position_ids[i]).collect::<Vec<_>>(),
            orig_text_pos
        );
        assert_eq!(
            plan.video_indices.iter().map(|&i| plan.position_ids[i]).collect::<Vec<_>>(),
            orig_vid_pos
        );
        assert_eq!(
            plan.audio_indices.iter().map(|&i| plan.position_ids[i]).collect::<Vec<_>>(),
            orig_aud_pos
        );
        assert!(plan.video_indices.iter().all(|&i| plan.token_tags[i] == H3_VIDEO_TAG));
        assert!(plan.audio_indices.iter().all(|&i| plan.token_tags[i] == H3_AUDIO_TAG));
        assert!(plan.text_indices.iter().all(|&i| plan.token_tags[i] == H3_TEXT_TAG));
        assert_eq!(
            plan.video_indices
                .iter()
                .map(|&i| plan.row_timestep_plan[0].timestep_indices[i])
                .collect::<Vec<_>>(),
            orig_vid_ts0
        );
        assert_eq!(
            plan.audio_indices
                .iter()
                .map(|&i| plan.row_timestep_plan[0].timestep_indices[i])
                .collect::<Vec<_>>(),
            orig_aud_ts0
        );

        // Pruning unprotected ref video rows via `select_rows` (PCRG path) keeps `protected_prefix` exact!
        let mut keep = vec![true; plan.total_tokens()];
        for &packed_idx in &plan.video_indices[12..18] {
            keep[packed_idx] = false;
        }
        plan.select_rows(&keep).unwrap();
        assert_eq!(plan.protected_prefix(), prefix);
        assert!(plan.audio_indices.iter().all(|&i| i < plan.protected_prefix()));
        assert!(plan.video_indices[plan.num_condition_video_rows..].iter().all(|&i| i >= plan.protected_prefix()));
    }

    #[test]
    fn pcrg_pruning_works_orthogonally_on_guide_and_reference_videos_preserving_rope_and_prefix() {
        let cfg = MinimaxH3Config::ref2va();
        let patch = [1u32, 2, 2];
        let v_ch = cfg.in_channels as usize;
        let v_dim = cfg.video_patch_dim() as usize;
        let a_dim = cfg.audio_in_channels as usize;
        let pcrg_cfg = PcrgPruneConfig {
            anchor_every_frames: 0,
            l2_rel_threshold: 0.08,
            min_keep_ratio: 0.0,
            ..Default::default()
        };

        // Helper: 4 latent frames of [1, 24, 4, 4, 4] (= 4 patches/frame, 16 tokens total).
        // Patch (0,0), (0,1), (1,0) stay completely static across frames 0..3; patch (1,1) moves
        // on frames 1..3 -> expect frame 0 (4 patches) + patch (1,1) on frames 1..3 (3 patches) = 7 kept, 9 pruned!
        let make_clip = || -> Vec<f32> {
            let (f, h, w) = (4usize, 4usize, 4usize);
            let mut lat = vec![0.0_f32; v_ch * f * h * w];
            for ch in 0..v_ch {
                for t in 0..f {
                    for r in 0..h {
                        for c in 0..w {
                            let idx = ((ch * f + t) * h + r) * w + c;
                            let moving = r >= 2 && c >= 2;
                            lat[idx] = if moving {
                                1.0 + 0.5 * (t as f32)
                            } else {
                                1.0 + 0.01 * (ch as f32)
                            };
                        }
                    }
                }
            }
            lat
        };
        let clip_data = make_clip();
        let img_data = vec![0.5_f32; v_ch * 4 * 4];
        let text_tags = vec![H3_TEXT_TAG; 6];
        let sched = H3DualSchedule::pdd8_turbo().unwrap();

        // --- Arm A: Alissonerdx (`VideoFor::Guide` + `<Picture 1>`) ---
        let guide_refs = vec![RefLayoutEntry::image(4, 4)];
        let mut guide_plan = Ref2VaPackedPlan::build(
            &text_tags, &guide_refs, 64, 64, 22, patch, v_dim, a_dim,
        )
        .unwrap();
        let mut rng_g = DeterministicNormalRng::new(42);
        let vis_g = [VisualConditionLatent { shape: [1, v_ch, 1, 4, 4], data: &img_data }];
        let guide_in = GuideLatentInput {
            video: VisualConditionLatent { shape: [1, v_ch, 4, 4, 4], data: &clip_data },
            audio_rows: None,
        };
        let (guide_rows, anchor_rows) = pack_ref2va_noised_latents(
            &mut guide_plan, &mut rng_g, &vis_g, &[], Some(guide_in), &[], v_ch,
        )
        .unwrap();
        guide_plan.unprotect_guide(anchor_rows, guide_rows).unwrap();
        let prefix_g_before = guide_plan.protected_prefix();
        // Record RoPE coords of the 7 tokens that MUST survive (frame 0: 0..4, moving patch 3 on frames 1..3: 7, 11, 15).
        let expected_guide_rope: Vec<_> = [0usize, 1, 2, 3, 7, 11, 15]
            .into_iter()
            .map(|li| guide_plan.position_ids[guide_plan.video_indices[anchor_rows + li]])
            .collect();
        let guide_clean = VisualConditionLatent { shape: [1, v_ch, 4, 4, 4], data: &clip_data };
        let sum_g = guide_plan
            .apply_pcrg_pruning(Some(&guide_clean), &guide_refs, &vis_g, anchor_rows, guide_rows, &pcrg_cfg)
            .unwrap();
        assert_eq!((sum_g.videos_pruned, sum_g.total_video_tokens, sum_g.kept_video_tokens, sum_g.pruned_video_tokens), (1, 16, 7, 9));
        assert_eq!(guide_plan.protected_prefix(), prefix_g_before);
        let actual_guide_rope: Vec<_> = (0..7)
            .map(|i| guide_plan.position_ids[guide_plan.video_indices[anchor_rows + i]])
            .collect();
        assert_eq!(actual_guide_rope, expected_guide_rope, "guide 3D RoPE coords must stay exact after PCRG");
        guide_plan.build_timestep_plan(&sched).unwrap();
        assert_eq!(guide_plan.row_timestep_plan[0].timestep_indices.len(), guide_plan.total_tokens());

        // --- Arm B: Akatz (`<Picture 1>` + `<Video 1>` with audio) ---
        let akatz_refs = vec![
            RefLayoutEntry::image(4, 4),
            RefLayoutEntry::video(4, 4, 4, 6),
        ];
        let mut akatz_plan = Ref2VaPackedPlan::build(
            &text_tags, &akatz_refs, 64, 64, 22, patch, v_dim, a_dim,
        )
        .unwrap();
        let mut rng_a = DeterministicNormalRng::new(42);
        let vis_a = [
            VisualConditionLatent { shape: [1, v_ch, 1, 4, 4], data: &img_data },
            VisualConditionLatent { shape: [1, v_ch, 4, 4, 4], data: &clip_data },
        ];
        let aud_a = vec![0.1_f32; 6 * a_dim];
        pack_ref2va_noised_latents(
            &mut akatz_plan, &mut rng_a, &vis_a, &[aud_a.as_slice()], None, &[], v_ch,
        )
        .unwrap();
        akatz_plan.unprotect_reference_videos(&akatz_refs, 0).unwrap();
        let prefix_a_before = akatz_plan.protected_prefix();
        let expected_akatz_rope: Vec<_> = [0usize, 1, 2, 3, 7, 11, 15]
            .into_iter()
            .map(|li| akatz_plan.position_ids[akatz_plan.video_indices[4 + li]])
            .collect();
        let sum_a = akatz_plan
            .apply_pcrg_pruning(None, &akatz_refs, &vis_a, 0, 0, &pcrg_cfg)
            .unwrap();
        assert_eq!(sum_a, sum_g, "Akatz and Alissonerdx must prune identically on identical 768p latents");
        assert_eq!(akatz_plan.protected_prefix(), prefix_a_before);
        let actual_akatz_rope: Vec<_> = (0..7)
            .map(|i| akatz_plan.position_ids[akatz_plan.video_indices[4 + i]])
            .collect();
        assert_eq!(actual_akatz_rope, expected_akatz_rope, "Akatz <Video 1> 3D RoPE coords must stay exact after PCRG");
        // Ref image (0..4) + text + all audio remain strictly protected; kept <Video 1> (4..11) + target remain unprotected.
        assert!(akatz_plan.text_indices.iter().all(|&i| i < prefix_a_before));
        assert!(akatz_plan.audio_indices.iter().all(|&i| i < prefix_a_before));
        assert!(akatz_plan.video_indices[0..4].iter().all(|&i| i < prefix_a_before));
        assert!(akatz_plan.video_indices[4..11].iter().all(|&i| i >= prefix_a_before));
        assert!(akatz_plan.video_indices[11..].iter().all(|&i| i >= prefix_a_before));
        akatz_plan.build_timestep_plan(&sched).unwrap();
        assert_eq!(akatz_plan.row_timestep_plan[0].timestep_indices.len(), akatz_plan.total_tokens());

        // --- Arm C: No-op when only 1-frame image refs (T2V / I2V) ---
        let mut i2v_plan = Ref2VaPackedPlan::build(
            &text_tags, &guide_refs, 64, 64, 22, patch, v_dim, a_dim,
        )
        .unwrap();
        let tokens_before = i2v_plan.total_tokens();
        let sum_i2v = i2v_plan
            .apply_pcrg_pruning(None, &guide_refs, &vis_g, 0, 0, &pcrg_cfg)
            .unwrap();
        assert_eq!(sum_i2v, H3PcrgSummary::default());
        assert_eq!(i2v_plan.total_tokens(), tokens_before);
    }

    #[test]
    fn cond_audio_without_target_audio_aligns_guide_rope_and_builds_clean_timestep_plan() {
        let cfg = MinimaxH3Config::ref2va();
        let patch = [1u32, 2, 2];
        let v_ch = cfg.in_channels as usize;
        let v_dim = cfg.video_patch_dim() as usize;
        let a_dim = cfg.audio_in_channels as usize;
        let text_tags = vec![H3_TEXT_TAG; 5];
        let refs = vec![RefLayoutEntry::image(4, 4)];
        let img_data = vec![0.25_f32; v_ch * 4 * 4];
        let guide_vid_data = vec![0.5_f32; v_ch * 2 * 4 * 4];
        let guide_aud_latents = 4usize; // 4 stereo ticks = 8 rows
        let guide_aud_rows = vec![0.125_f32; guide_aud_latents * 2 * a_dim];
        let sched = H3DualSchedule::pdd8_turbo().unwrap();

        // Build both `include_target_audio = true` (Q2) and `include_target_audio = false` (Q1)
        // and verify Q1's guide audio rows receive the EXACT same 3D RoPE coordinates, tags,
        // `protected_prefix` containment, and `t = 1.0` clean conditioning timesteps!
        let mut plan_q1 = Ref2VaPackedPlan::build_with_audio(
            &text_tags, &refs, 64, 64, 22, patch, v_dim, a_dim, false,
        )
        .unwrap();
        let mut plan_q2 = Ref2VaPackedPlan::build_with_audio(
            &text_tags, &refs, 64, 64, 22, patch, v_dim, a_dim, true,
        )
        .unwrap();

        let vis = [VisualConditionLatent { shape: [1, v_ch, 1, 4, 4], data: &img_data }];
        let make_guide = || GuideLatentInput {
            video: VisualConditionLatent { shape: [1, v_ch, 2, 4, 4], data: &guide_vid_data },
            audio_rows: Some(guide_aud_rows.as_slice()),
        };
        let mut rng1 = DeterministicNormalRng::new(7);
        let (g1, a1) = pack_ref2va_noised_latents(
            &mut plan_q1, &mut rng1, &vis, &[], Some(make_guide()), &[], v_ch,
        )
        .unwrap();
        let mut rng2 = DeterministicNormalRng::new(7);
        let (g2, a2) = pack_ref2va_noised_latents(
            &mut plan_q2, &mut rng2, &vis, &[], Some(make_guide()), &[], v_ch,
        )
        .unwrap();
        assert_eq!((g1, a1), (g2, a2));
        assert_eq!(plan_q1.num_condition_audio_rows, 8);
        assert_eq!(plan_q1.target_audio_rows(), 0);
        assert_eq!(plan_q1.condition_audio_slice(), guide_aud_rows.as_slice());
        assert!(plan_q1.target_audio_slice().is_empty());

        plan_q1.unprotect_guide(a1, g1).unwrap();
        plan_q2.unprotect_guide(a2, g2).unwrap();
        plan_q1.build_timestep_plan(&sched).unwrap();
        plan_q2.build_timestep_plan(&sched).unwrap();

        let q1_aud_pos: Vec<_> = plan_q1.audio_indices.iter().map(|&i| plan_q1.position_ids[i]).collect();
        let q2_cond_aud_pos: Vec<_> = plan_q2.audio_indices[..8]
            .iter()
            .map(|&i| plan_q2.position_ids[i])
            .collect();
        assert_eq!(q1_aud_pos, q2_cond_aud_pos);
        assert!(plan_q1.audio_indices.iter().all(|&i| i < plan_q1.protected_prefix()));
        assert!(plan_q1.audio_indices.iter().all(|&i| plan_q1.token_tags[i] == H3_AUDIO_TAG));
        for step in &plan_q1.row_timestep_plan {
            let slot_1 = step.slot_for(1.0).expect("t=1.0 slot present for cond audio");
            assert!(plan_q1.audio_indices.iter().all(|&i| step.timestep_indices[i] == slot_1));
        }
        // Step-boundary target-latent update preserves cond audio verbatim with empty target audio.
        let new_tv = vec![0.75_f32; plan_q1.target_video_slice().len()];
        plan_q1.set_target_latents(&new_tv, &[]).unwrap();
        assert_eq!(plan_q1.condition_audio_slice(), guide_aud_rows.as_slice());
    }

    #[test]
    fn exact_audio_lock_aligns_standalone_audio_1_and_video_1_and_trims_15s_to_5s() {
        let cfg = MinimaxH3Config::ref2va();
        let patch = [1u32, 2, 2];
        let v_ch = cfg.in_channels as usize;
        let v_dim = cfg.video_patch_dim() as usize;
        let a_dim = cfg.audio_in_channels as usize;
        let text_tags = vec![H3_TEXT_TAG; 4];
        let img_data = vec![0.25_f32; v_ch * 4 * 4];
        let vid_data = vec![0.5_f32; v_ch * 4 * 4 * 4];
        let sched = H3DualSchedule::pdd8_turbo().unwrap();

        // --- Path A: Q1 `<Picture 1>` + standalone `<Audio 1>` (15 s trimmed to 5 s = 124 frames) ---
        let target_5s_frames = 124u32;
        let ticks_5s = audio_latent_num_frames(target_5s_frames) as usize;
        let ticks_15s = audio_latent_num_frames(362) as usize;
        assert!(ticks_15s > ticks_5s);
        let mut raw_15s = vec![0.0_f32; 2 * ticks_15s * a_dim];
        for ch in 0..2 {
            for t in 0..ticks_15s {
                let val = (ch as f32) * 1000.0 + (t as f32);
                let off = (ch * ticks_15s + t) * a_dim;
                raw_15s[off..off + a_dim].fill(val);
            }
        }
        let trimmed_5s = trim_stereo_audio_latent_ticks(raw_15s, a_dim, ticks_5s);
        assert_eq!(trimmed_5s.len(), 2 * ticks_5s * a_dim);
        // Verify stereo channel layout stayed intact across both channels after trimming.
        assert_eq!(trimmed_5s[0], 0.0);
        assert_eq!(trimmed_5s[(ticks_5s - 1) * a_dim], (ticks_5s - 1) as f32);
        assert_eq!(trimmed_5s[ticks_5s * a_dim], 1000.0);
        assert_eq!(
            trimmed_5s[(2 * ticks_5s - 1) * a_dim],
            1000.0 + (ticks_5s - 1) as f32
        );

        let refs_img_only = vec![RefLayoutEntry::image(4, 4)];
        let mut plan_a = Ref2VaPackedPlan::build_with_audio(
            &text_tags,
            &refs_img_only,
            64,
            64,
            target_5s_frames,
            patch,
            v_dim,
            a_dim,
            false,
        )
        .unwrap();
        let mut rng_a = DeterministicNormalRng::new(11);
        let vis_a = [VisualConditionLatent { shape: [1, v_ch, 1, 4, 4], data: &img_data }];
        pack_ref2va_noised_latents(&mut plan_a, &mut rng_a, &vis_a, &[], None, &[], v_ch).unwrap();
        let locked_count = plan_a.apply_locked_target_audio(0, &trimmed_5s).unwrap();
        assert_eq!(locked_count, 2 * ticks_5s);
        assert_eq!(plan_a.num_condition_audio_rows, 2 * ticks_5s);
        assert_eq!(plan_a.target_audio_rows(), 0);
        plan_a.build_timestep_plan(&sched).unwrap();

        let target_v0_t = plan_a.position_ids[plan_a.video_indices[plan_a.num_condition_video_rows]][0];
        // In a part whose first 35 ticks are carried in, the sound starts after them, in both channels.
        let mut later = Ref2VaPackedPlan::build_with_audio(&text_tags, &refs_img_only, 64, 64, target_5s_frames, patch, v_dim, a_dim, false).unwrap();
        pack_ref2va_noised_latents(&mut later, &mut DeterministicNormalRng::new(11), &vis_a, &[], None, &[], v_ch).unwrap();
        let rest = ticks_5s - 35;
        let rows = trim_stereo_audio_latent_ticks(trimmed_5s.clone(), a_dim, rest);
        assert_eq!(later.apply_locked_target_audio(35, &rows).unwrap(), 2 * rest);
        let starts = later.position_ids[later.video_indices[later.num_condition_video_rows]][0];
        for channel in [0, rest] {
            let at = |tick: usize| later.position_ids[later.audio_indices[channel + tick]][0] - starts;
            assert!((at(0) - 35.0).abs() < 1e-9 && (at(rest - 1) - (ticks_5s - 1) as f64).abs() < 1e-9);
        }
        assert!(later.apply_locked_target_audio(36, &rows).is_err(), "it goes on past the render");

        // Both stereo channels of locked `<Audio 1>` start at `target_video[0]`'s exact `rotary_time`!
        assert!((plan_a.position_ids[plan_a.audio_indices[0]][0] - target_v0_t).abs() < 1e-9);
        assert!((plan_a.position_ids[plan_a.audio_indices[ticks_5s]][0] - target_v0_t).abs() < 1e-9);
        assert!(plan_a.audio_indices.iter().all(|&i| i < plan_a.protected_prefix()));
        for step in &plan_a.row_timestep_plan {
            let slot_1 = step.slot_for(1.0).expect("t=1.0 slot present");
            assert!(plan_a.audio_indices.iter().all(|&i| step.timestep_indices[i] == slot_1));
        }

        // --- Path B: Q1 Akatz `<Picture 1>` + `<Video 1>` (ref audio paired with `<Video 1>` AND
        //     target-trimmed locked copy aligned at `target_video[0]`'s exact `rotary_time`) ---
        let ref_vid_aud_ticks = 6usize;
        let target_22f_ticks = audio_latent_num_frames(22) as usize;
        let ref_vid_aud = vec![0.2_f32; 2 * ref_vid_aud_ticks * a_dim];
        let locked_vid_aud = trim_stereo_audio_latent_ticks(
            vec![0.4_f32; 2 * (target_22f_ticks + 10) * a_dim],
            a_dim,
            target_22f_ticks,
        );
        let refs_akatz = vec![
            RefLayoutEntry::image(4, 4),
            RefLayoutEntry::video(4, 4, 4, 2 * ref_vid_aud_ticks),
        ];
        let mut plan_b = Ref2VaPackedPlan::build_with_audio(
            &text_tags,
            &refs_akatz,
            64,
            64,
            22,
            patch,
            v_dim,
            a_dim,
            false,
        )
        .unwrap();
        let mut rng_b = DeterministicNormalRng::new(19);
        let vis_b = [
            VisualConditionLatent { shape: [1, v_ch, 1, 4, 4], data: &img_data },
            VisualConditionLatent { shape: [1, v_ch, 4, 4, 4], data: &vid_data },
        ];
        pack_ref2va_noised_latents(
            &mut plan_b,
            &mut rng_b,
            &vis_b,
            &[ref_vid_aud.as_slice()],
            None,
            &[],
            v_ch,
        )
        .unwrap();
        let locked_b = plan_b.apply_locked_target_audio(0, &locked_vid_aud).unwrap();
        assert_eq!(locked_b, 2 * target_22f_ticks);
        plan_b.unprotect_reference_videos(&refs_akatz, 0).unwrap();
        plan_b.build_timestep_plan(&sched).unwrap();

        assert_eq!(
            plan_b.num_condition_audio_rows,
            2 * target_22f_ticks + 2 * ref_vid_aud_ticks
        );
        assert_eq!(plan_b.target_audio_rows(), 0);
        let akatz_target_t =
            plan_b.position_ids[plan_b.video_indices[plan_b.num_condition_video_rows]][0];
        // Prepended locked copy sits at `target_video[0]`'s exact `rotary_time`, while `<Video 1>`'s
        // paired ref audio stays earlier in reference time.
        let locked_t = plan_b.position_ids[plan_b.audio_indices[0]][0];
        let ref_vid_aud_t = plan_b.position_ids[plan_b.audio_indices[locked_b]][0];
        assert!((locked_t - akatz_target_t).abs() < 1e-9);
        assert!(ref_vid_aud_t < akatz_target_t);
        assert!(plan_b.audio_indices.iter().all(|&i| i < plan_b.protected_prefix()));
    }

    #[test]
    fn only_aggressive_leaves_out_tiles_of_a_clip() {
        for whole in [InferenceProfile::Exact, InferenceProfile::Quality, InferenceProfile::Fast] {
            assert!(clip_pruning(whole).is_none(), "{whole:?}");
        }

        let a_pcrg = clip_pruning(InferenceProfile::Aggressive).unwrap();
        assert_eq!(a_pcrg.anchor_every_frames, 8);
        assert!((a_pcrg.rgb_delta_threshold - 0.060).abs() < 1e-6);
        assert!((a_pcrg.rgb_spatial_detail_sensitivity - 1.2).abs() < 1e-6);
        assert!((a_pcrg.rgb_spatial_flat_floor - 0.05).abs() < 1e-6);
        assert!((a_pcrg.rgb_detail_weight_cap - 2.0).abs() < 1e-6);
        assert!((a_pcrg.tile_score_quantile - 0.75).abs() < 1e-6);
        assert!((a_pcrg.min_keep_ratio - 0.20).abs() < 1e-6);
        assert!((a_pcrg.max_keep_ratio - 0.65).abs() < 1e-6);
        assert_eq!(a_pcrg.tile_size, 8);
        assert!(!a_pcrg.require_rgb_guide);
        assert!(a_pcrg.preserve_first_frame && !a_pcrg.preserve_last_frame);
    }

    #[test]
    fn apply_pcrg_pruning_plumbs_2d_grid_to_keep_textured_regions_and_prune_flat_bg() {
        let cfg = MinimaxH3Config::ref2va();
        let patch = [1u32, 2, 2];
        let v_ch = cfg.in_channels as usize;
        let v_dim = cfg.video_patch_dim() as usize;
        let a_dim = cfg.audio_in_channels as usize;

        // 16 latent frames on a NON-SQUARE 16x32 latent grid (= 8x16 patched 2D grid, TWO full 8x8
        // Sol-aligned tiles side-by-side, 128 patches/frame, 2048 tokens) so any transposed
        // `(height, width)` regression is caught immediately!
        // Left 8x8 tile (`px < 8`): flat studio wall; right 8x8 tile (`px >= 8`): checkerboard subject.
        // Identical subtle alternating motion (`delta = 0.025 < base 0.06`) across both halves.
        let (frames, lh, lw) = (16usize, 16usize, 32usize);
        let (ph, pw) = (lh / 2, lw / 2);
        let mut clip_data = vec![0.0_f32; v_ch * frames * lh * lw];
        let base_norm_detail = (132.0_f32).sqrt();
        for ch in 0..v_ch {
            for t in 0..frames {
                let odd_frame = t % 2 == 1;
                for r in 0..lh {
                    let py = r / 2;
                    for c in 0..lw {
                        let px = c / 2;
                        let idx = ((ch * frames + t) * lh + r) * lw + c;
                        clip_data[idx] = if px < 8 {
                            match ch {
                                0 => 10.0,
                                3 => if odd_frame { 0.25 } else { 0.0 },
                                _ => 0.0,
                            }
                        } else {
                            let sign = if (py + px).is_multiple_of(2) { 1.0 } else { -1.0 };
                            match ch {
                                0 => 10.0,
                                1 => 4.0 * sign,
                                2 => -4.0 * sign,
                                3 => if odd_frame { 0.025 * base_norm_detail } else { 0.0 },
                                _ => 0.0,
                            }
                        };
                    }
                }
            }
        }

        let refs = vec![RefLayoutEntry::video(frames as u32, lh as u32, lw as u32, 0)];
        let mut plan = Ref2VaPackedPlan::build(
            &vec![H3_TEXT_TAG; 4],
            &refs,
            64,
            64,
            5,
            patch,
            v_dim,
            a_dim,
        )
        .unwrap();
        let vis = [VisualConditionLatent {
            shape: [1, v_ch, frames, lh, lw],
            data: &clip_data,
        }];
        let mut rng = DeterministicNormalRng::new(7);
        pack_ref2va_noised_latents(&mut plan, &mut rng, &vis, &[], None, &[], v_ch).unwrap();
        plan.unprotect_reference_videos(&refs, 0).unwrap();
        let prefix_before = plan.protected_prefix();
        let orig_pos_before = plan.position_ids.clone();
        let orig_v_latents_before = plan.video_latents.clone();
        let orig_target_pos: Vec<_> = plan.video_indices[plan.num_condition_video_rows..]
            .iter()
            .map(|&p| plan.position_ids[p])
            .collect();
        let orig_prefix_pos = plan.position_ids[..prefix_before].to_vec();

        let summary = plan
            .apply_pcrg_pruning(None, &refs, &vis, 0, 0, &PcrgPruneConfig::adaptive())
            .unwrap();
        assert_eq!(summary.videos_pruned, 1);
        assert_eq!(summary.total_video_tokens, frames * ph * pw);
        assert!(summary.mean_spatial_energy > 0.40);
        // Left 8x8 flat tile keeps only anchors {0, 8, 15} (3 * 64 = 192 tokens);
        // Right 8x8 high-detail tile survives 100% across all 16 frames (16 * 64 = 1024 tokens)
        // -> total kept = 19 whole 8x8 tiles = 1216 / 2048!
        // (If `(height, width)` were transposed to 16x8, every 8x8 tile would be 50% textured and
        // all 2048 tokens would be kept instead.)
        assert_eq!(summary.kept_video_tokens, 1216);
        assert_eq!(summary.pruned_video_tokens, 2048 - 1216);
        assert_eq!(plan.protected_prefix(), prefix_before);
        assert_eq!(plan.position_ids[..prefix_before], orig_prefix_pos);
        let new_target_pos: Vec<_> = plan.video_indices[plan.num_condition_video_rows..]
            .iter()
            .map(|&p| plan.position_ids[p])
            .collect();
        assert_eq!(new_target_pos, orig_target_pos);

        // Verify `U` packs all 19 retained 8x8 tiles contiguously in tile-major order, with
        // strictly sequential `video_indices` (so `runner.rs` coalesces `U` into 1 CondVideo slice)
        // and exact 1-to-1 `(position_id, video_latent)` preservation!
        let u_packed_slice = &plan.video_indices[..plan.num_condition_video_rows];
        assert_eq!(u_packed_slice.len(), 1216);
        for (i, &packed_idx) in u_packed_slice.iter().enumerate() {
            assert_eq!(packed_idx, prefix_before + i, "U must stay contiguous right after protected_prefix");
        }
        // Build expected tile-major order of the 19 retained tiles:
        // frames {0, 8, 15} emit tile (0,0) then (0,1); all other frames emit only tile (0,1).
        let mut expected_local = Vec::with_capacity(1216);
        for t in 0..frames {
            let kept_txs: &[usize] = if matches!(t, 0 | 8 | 15) { &[0, 1] } else { &[1] };
            for &tx in kept_txs {
                for ly in 0..8 {
                    for lx in 0..8 {
                        expected_local.push(t * (ph * pw) + ly * pw + (tx * 8 + lx));
                    }
                }
            }
        }
        assert_eq!(expected_local.len(), 1216);
        for (new_slot, &orig_local) in expected_local.iter().enumerate() {
            let new_packed = plan.video_indices[new_slot];
            let orig_packed = prefix_before + orig_local;
            assert_eq!(
                plan.position_ids[new_packed], orig_pos_before[orig_packed],
                "3D RoPE must match exact tile-major token at slot {new_slot}"
            );
            assert_eq!(
                &plan.video_latents[new_slot * v_dim..(new_slot + 1) * v_dim],
                &orig_v_latents_before[orig_local * v_dim..(orig_local + 1) * v_dim],
                "packed video_latents must move 1-to-1 with tile-major video_indices at slot {new_slot}"
            );
        }
        // Every 64-token Sol block inside U shares one single frame timestamp `pos_t`!
        for chunk in plan.position_ids[prefix_before..prefix_before + 1216].chunks_exact(64) {
            let t0 = chunk[0][0];
            assert!(
                chunk.iter().all(|p| (p[0] - t0).abs() < 1e-12),
                "every 64-token 8x8 tile in U must belong to a single latent frame"
            );
        }
    }

    #[test]
    fn apply_pcrg_pruning_with_rgb_guides_plumbs_guide_and_ref_videos_orthogonally() {
        let cfg = MinimaxH3Config::ref2va();
        let patch = [1u32, 2, 2];
        let v_ch = cfg.in_channels as usize;
        let v_dim = cfg.video_patch_dim() as usize;
        let a_dim = cfg.audio_in_channels as usize;
        let rgb_only = PcrgPruneConfig { require_rgb_guide: true, ..PcrgPruneConfig::adaptive() };

        // 16 latent frames on `16×32` latent grid (= `8×16` patches = two `8×8` tiles).
        // Inject heavy 3D-VAE jitter into latents so latent-space PCRG would keep ~100%, while
        // the RGB guide marks left `8×8` tile static and right `8×8` tile moving!
        let (frames, lh, lw) = (16usize, 16usize, 32usize);
        let (ph, pw) = (lh / 2, lw / 2);
        let mut noisy_clip = vec![0.0_f32; v_ch * frames * lh * lw];
        for (i, val) in noisy_clip.iter_mut().enumerate() {
            let hash = (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            *val = if (hash >> 32) & 1 == 0 { 1.0 } else { -1.0 };
        }
        let total = frames * ph * pw;
        let mut sub_rgb = vec![[[0.5_f32; 3]; 4]; total];
        for t in 0..frames {
            let odd = t % 2 == 1;
            for y in 0..ph {
                for x in 0..pw {
                    let idx = t * (ph * pw) + y * pw + x;
                    if x >= 8 && odd {
                        sub_rgb[idx] = [[0.9, 0.2, 0.2]; 4];
                    }
                }
            }
        }
        let rgb_guide = PcrgRgbVideoGuide {
            num_frames: frames,
            frame_height: ph,
            frame_width: pw,
            sub_rgb,
            intra_temporal_motion: vec![0.0; total],
            spatial_detail: vec![0.0; total],
        };
        let img_data = vec![0.5_f32; v_ch * 4 * 4];
        let text_tags = vec![H3_TEXT_TAG; 4];

        // --- Arm A: `guide_video` + `<Picture 1>` (target canvas >= guide latent dims: 512×256, 56f -> 17 lat) ---
        let guide_refs = vec![RefLayoutEntry::image(4, 4)];
        let mut guide_plan =
            Ref2VaPackedPlan::build(&text_tags, &guide_refs, 512, 256, 56, patch, v_dim, a_dim)
                .unwrap();
        let vis_g = [VisualConditionLatent {
            shape: [1, v_ch, 1, 4, 4],
            data: &img_data,
        }];
        let guide_in = GuideLatentInput {
            video: VisualConditionLatent {
                shape: [1, v_ch, frames, lh, lw],
                data: &noisy_clip,
            },
            audio_rows: None,
        };
        let mut rng_g = DeterministicNormalRng::new(9);
        let (guide_rows, anchor_rows) = pack_ref2va_noised_latents(
            &mut guide_plan,
            &mut rng_g,
            &vis_g,
            &[],
            Some(guide_in),
            &[],
            v_ch,
        )
        .unwrap();
        guide_plan.unprotect_guide(anchor_rows, guide_rows).unwrap();
        let guide_clean = VisualConditionLatent {
            shape: [1, v_ch, frames, lh, lw],
            data: &noisy_clip,
        };
        let sum_g = guide_plan
            .apply_pcrg_pruning_with_rgb_guides(
                Some(&guide_clean),
                Some(&rgb_guide),
                &guide_refs,
                &vis_g,
                &[None],
                anchor_rows,
                guide_rows,
                &rgb_only,
            )
            .unwrap();
        assert!(sum_g.rgb_guided);
        assert_eq!(sum_g.videos_pruned, 1);
        assert_eq!(sum_g.kept_video_tokens, 1216); // anchors {0, 8, 15} left tile + all 16 frames right tile
        assert_eq!(sum_g.pruned_video_tokens, 2048 - 1216);

        // --- Arm B: `<Picture 1>` + `<Video 1>` ---
        let vid_refs = vec![
            RefLayoutEntry::image(4, 4),
            RefLayoutEntry::video(frames as u32, lh as u32, lw as u32, 0),
        ];
        let mut vid_plan =
            Ref2VaPackedPlan::build(&text_tags, &vid_refs, 64, 64, 5, patch, v_dim, a_dim).unwrap();
        let vis_v = [
            VisualConditionLatent {
                shape: [1, v_ch, 1, 4, 4],
                data: &img_data,
            },
            VisualConditionLatent {
                shape: [1, v_ch, frames, lh, lw],
                data: &noisy_clip,
            },
        ];
        let mut rng_v = DeterministicNormalRng::new(9);
        pack_ref2va_noised_latents(&mut vid_plan, &mut rng_v, &vis_v, &[], None, &[], v_ch)
            .unwrap();
        vid_plan.unprotect_reference_videos(&vid_refs, 0).unwrap();

        // Mismatched `vis_rgb_guides` length must fail loudly before mutating the plan.
        assert!(
            vid_plan
                .apply_pcrg_pruning_with_rgb_guides(
                    None,
                    None,
                    &vid_refs,
                    &vis_v,
                    &[None],
                    0,
                    0,
                    &rgb_only,
                )
                .is_err()
        );

        let sum_v = vid_plan
            .apply_pcrg_pruning_with_rgb_guides(
                None,
                None,
                &vid_refs,
                &vis_v,
                &[None, Some(&rgb_guide)],
                0,
                0,
                &rgb_only,
            )
            .unwrap();
        assert_eq!(sum_v, sum_g);

        // --- Arm C: `require_rgb_guide = true` skips pruning & reordering when RGB guide is absent ---
        let mut unguided_plan =
            Ref2VaPackedPlan::build(&text_tags, &vid_refs, 64, 64, 5, patch, v_dim, a_dim).unwrap();
        let static_clip = vec![1.0_f32; v_ch * frames * lh * lw];
        let vis_static = [
            VisualConditionLatent {
                shape: [1, v_ch, 1, 4, 4],
                data: &img_data,
            },
            VisualConditionLatent {
                shape: [1, v_ch, frames, lh, lw],
                data: &static_clip,
            },
        ];
        let mut rng_u = DeterministicNormalRng::new(9);
        pack_ref2va_noised_latents(&mut unguided_plan, &mut rng_u, &vis_static, &[], None, &[], v_ch)
            .unwrap();
        unguided_plan.unprotect_reference_videos(&vid_refs, 0).unwrap();
        let snapshot = unguided_plan.clone();
        let sum_noop = unguided_plan
            .apply_pcrg_pruning(None, &vid_refs, &vis_static, 0, 0, &rgb_only)
            .unwrap();
        assert_eq!(sum_noop, H3PcrgSummary::default());
        assert_eq!(unguided_plan, snapshot, "require_rgb_guide=true must leave plan completely untouched without RGB guide");

        // --- Arm D: Mixed RGB + latent videos never falsely claim `rgb_guided == true` or blend incompatible units ---
        let mixed_refs = vec![
            RefLayoutEntry::video(frames as u32, lh as u32, lw as u32, 0),
            RefLayoutEntry::video(frames as u32, lh as u32, lw as u32, 0),
        ];
        let mut mixed_plan =
            Ref2VaPackedPlan::build(&text_tags, &mixed_refs, 64, 64, 5, patch, v_dim, a_dim).unwrap();
        let vis_mixed = [
            VisualConditionLatent {
                shape: [1, v_ch, frames, lh, lw],
                data: &noisy_clip,
            },
            VisualConditionLatent {
                shape: [1, v_ch, frames, lh, lw],
                data: &static_clip,
            },
        ];
        let mut rng_m = DeterministicNormalRng::new(9);
        pack_ref2va_noised_latents(&mut mixed_plan, &mut rng_m, &vis_mixed, &[], None, &[], v_ch)
            .unwrap();
        mixed_plan.unprotect_reference_videos(&mixed_refs, 0).unwrap();
        let sum_mixed = mixed_plan
            .apply_pcrg_pruning_with_rgb_guides(
                None,
                None,
                &mixed_refs,
                &vis_mixed,
                &[Some(&rgb_guide), None],
                0,
                0,
                &PcrgPruneConfig::adaptive(),
            )
            .unwrap();
        assert_eq!(sum_mixed.videos_pruned, 2);
        assert!(!sum_mixed.rgb_guided, "mixed RGB+latent run must not falsely report rgb_guided=true");
        assert_eq!(sum_mixed.effective_threshold, 0.0);
        assert_eq!(sum_mixed.delta_p50, 0.0);
    }

    #[test]
    fn multimodal_ref_limits_enforces_modality_caps_and_visual_pairing() {
        assert!(H3_REF_LIMITS.validate("H3", 1, 0, 1).is_ok());
        assert!(H3_REF_LIMITS.validate("H3", 0, 0, 1).is_err());
        assert!(H3_REF_LIMITS.validate("H3", 0, 0, 0).is_err());
        assert!(H3_REF_LIMITS.validate("H3", 10, 0, 0).is_err());
    }

    #[test]
    fn ref2va_white_margin_pruning_preserves_rope_shortens_protected_prefix_and_protects_anchors() {
        // Video H3 Ref2VA with:
        // - `first_frame` anchor (MUST stay 100% untouched!)
        // - Ref 0 (`RefKind::Image`): 80%-white dual-figure character sheet (12×16 patch grid = 192 tok)
        // - Ref 1 (`RefKind::Image`): sage-green wall scene (8×8 patch grid = 64 tok -> MUST stay 100% untouched!)
        // - Ref 2 (`RefKind::Image`): edit image (`guide == None` -> MUST stay 100% untouched!)
        // - Ref 3 (`RefKind::Audio`): voice ref (MUST stay inside `protected_prefix`!)
        let text_tags = vec![H3_TEXT_TAG; 6];
        let refs = vec![
            RefLayoutEntry::image(24, 32), // 12×16 = 192 patches
            RefLayoutEntry::image(16, 16), // 8×8 = 64 patches
            RefLayoutEntry::image(8, 8),   // 4×4 = 16 patches (simulated role="edit" -> guide=None)
            RefLayoutEntry::audio(10),
        ];
        let patch = [1, 2, 2];
        let (v_ch, a_dim) = (2usize, 4usize);
        let v_dim = v_ch * 4;
        let mut plan =
            Ref2VaPackedPlan::build(&text_tags, &refs, 64, 64, 5, patch, v_dim, a_dim).unwrap();
        let ref0_data = vec![0.3_f32; v_ch * 24 * 32];
        let ref1_data = vec![0.5_f32; v_ch * 16 * 16];
        let ref2_data = vec![0.7_f32; v_ch * 8 * 8];
        let aud_data = vec![0.2_f32; 10 * a_dim];
        let anchor_data = vec![0.9_f32; v_ch * 4 * 4]; // 64×64 target -> 4×4 latent = 2×2 = 4 anchor rows
        let vis = [
            VisualConditionLatent { shape: [1, v_ch, 1, 24, 32], data: &ref0_data },
            VisualConditionLatent { shape: [1, v_ch, 1, 16, 16], data: &ref1_data },
            VisualConditionLatent { shape: [1, v_ch, 1, 8, 8], data: &ref2_data },
        ];
        let anchors = [AnchorLatentInput {
            video: VisualConditionLatent { shape: [1, v_ch, 1, 4, 4], data: &anchor_data },
            anchor: KeyframeAnchor::First,
        }];
        let mut rng = DeterministicNormalRng::new(77);
        let (guide_rows, anchor_rows) = pack_ref2va_noised_latents(
            &mut plan,
            &mut rng,
            &vis,
            &[aud_data.as_slice()],
            None,
            &anchors,
            v_ch,
        )
        .unwrap();
        assert_eq!(guide_rows, 0);
        assert_eq!(anchor_rows, 4);

        // Build Ref 0 white-margin sheet RGB (`12×16` grid × 8px = `96×128`) with central 4×4 subject.
        let (g0h, g0w, p) = (12usize, 16usize, 8usize);
        let mut sheet_rgb = vec![252u8; g0w * p * g0h * p * 3];
        for py in (4 * p)..(8 * p) {
            for px in (6 * p)..(10 * p) {
                let off = (py * g0w * p + px) * 3;
                sheet_rgb[off..off + 3].copy_from_slice(&[35, 70, 50]);
            }
        }
        let guide0 = SpatialRgbGuide::from_rgb8(&sheet_rgb, g0w * p, g0h * p, g0h, g0w).unwrap();

        // Build Ref 1 sage-green wall RGB (`8×8` grid × 8px = `64×64`).
        let mut sage_rgb = vec![0u8; 64 * 64 * 3];
        for px in sage_rgb.chunks_exact_mut(3) {
            px.copy_from_slice(&[184, 200, 180]);
        }
        let guide1 = SpatialRgbGuide::from_rgb8(&sage_rgb, 64, 64, 8, 8).unwrap();

        let before = plan.clone();
        let prefix_before = before.protected_prefix();
        let total_before = before.total_tokens();
        let spans = plan
            .collect_image_ref_packed_spans(&refs, anchor_rows + guide_rows)
            .unwrap();
        assert_eq!(spans.len(), 3);
        let ref0_packed_start = spans[0].packed_start;

        let summary = plan
            .apply_white_margin_pruning_spans(
                &spans,
                &[Some(&guide0), Some(&guide1), None],
                &WhiteMarginPruneConfig::default(),
            )
            .unwrap();
        // Only Ref 0 (4×4 fg + 1-token halo = 6×6 = 36 kept / 192 total -> 156 dropped) prunes!
        assert_eq!(summary.pruned_refs.len(), 1);
        assert_eq!(summary.pruned_refs[0].ref_idx, 0);
        assert_eq!(summary.pruned_refs[0].kept_tokens, 36);
        assert_eq!(summary.pruned_refs[0].dropped_tokens, 156);
        assert_eq!(plan.protected_prefix(), prefix_before - 156);
        assert_eq!(plan.total_tokens(), total_before - 156);

        // Verify exact 3D RoPE `[t, h, w]` preserved for every kept patch of Ref 0!
        let mut out_idx = 0usize;
        for gy in 3..9 {
            for gx in 5..11 {
                let old_packed = ref0_packed_start + gy * g0w + gx;
                let new_packed = ref0_packed_start + out_idx;
                assert_eq!(
                    plan.position_ids[new_packed], before.position_ids[old_packed],
                    "kept Ref 0 patch ({gy},{gx}) must keep bit-identical 3D RoPE"
                );
                out_idx += 1;
            }
        }
        // Verify anchor rows (`first_frame`) stayed at `[6..10)` untouched.
        for i in 0..anchor_rows {
            assert_eq!(plan.position_ids[6 + i], before.position_ids[6 + i]);
        }
        // Verify all audio rows remain strictly `< protected_prefix()` and target video rows
        // keep exact bit-identical 3D RoPE at `[protected_prefix()..total_tokens())`.
        assert!(plan.audio_indices.iter().all(|&i| i < plan.protected_prefix()));
        let tv_before = &before.video_indices[before.num_condition_video_rows..];
        let tv_after = &plan.video_indices[plan.num_condition_video_rows..];
        assert_eq!(tv_after.len(), tv_before.len());
        for (&ob, &oa) in tv_before.iter().zip(tv_after.iter()) {
            assert!(oa >= plan.protected_prefix());
            assert_eq!(plan.position_ids[oa], before.position_ids[ob]);
        }

        // Building timestep plan after white-margin pruning succeeds with exact lengths.
        let sched = H3DualSchedule::build(8, true).unwrap();
        plan.build_timestep_plan(&sched).unwrap();
        assert_eq!(plan.row_timestep_plan.len(), 8);
        assert_eq!(plan.row_timestep_plan[0].timestep_indices.len(), plan.total_tokens());
    }

    #[test]
    fn sol_sink_k_tokens_covers_frame0_aligned_to_64_and_clamped_to_seq_len() {
        let cfg = MinimaxH3Config::ref2va();
        let patch = [1u32, 2, 2];
        let v_dim = cfg.video_patch_dim() as usize;
        let a_dim = cfg.audio_in_channels as usize;

        // 15 s 768p T2VA/Ref2VA geometry: 128 text + 1206 audio = 1334 protected_prefix,
        // target_rows_per_frame = 24 * 42 = 1008, 107 latent frames.
        let text_tags = vec![H3_TEXT_TAG; 128];
        let plan_15s = Ref2VaPackedPlan::build(
            &text_tags,
            &[],
            1344,
            768,
            362,
            patch,
            v_dim,
            a_dim,
        )
        .unwrap();
        let p = plan_15s.protected_prefix();
        let frame0 = plan_15s.target_rows_per_frame();
        assert_eq!(p, 128 + 1206);
        assert_eq!(frame0, 24 * 42);
        assert_eq!(plan_15s.sol_sink_k_tokens(false), p);

        let sink_k = plan_15s.sol_sink_k_tokens(true);
        let raw_end = p + frame0;
        assert_eq!(raw_end, 2_342);
        assert_eq!(sink_k, 2_368, "2342 must round up to 37 * 64 = 2368");
        assert!(sink_k.is_multiple_of(H3_SOL_BLOCK_SIZE));
        assert!(sink_k >= raw_end && sink_k <= plan_15s.total_tokens());
        assert_eq!(sink_k.div_ceil(H3_SOL_BLOCK_SIZE), 37);
        assert_eq!(p.div_ceil(H3_SOL_BLOCK_SIZE), 21);

        // Short clip where rounding `p + frame0` up to 64 exceeds `total_tokens()`: must clamp to
        // `total_tokens()` (5 video frames = 2 latent frames x 4 rows/frame = 8 video rows,
        // 17 text rows, no target audio -> p=17, frame0=4, total=25, ceil_64(21)=64 -> clamped 25).
        let plan_short = Ref2VaPackedPlan::build_with_audio(
            &vec![H3_TEXT_TAG; 17],
            &[],
            64,
            64,
            5,
            patch,
            v_dim,
            a_dim,
            false,
        )
        .unwrap();
        assert_eq!(plan_short.protected_prefix(), 17);
        assert_eq!(plan_short.target_rows_per_frame(), 4);
        assert_eq!(plan_short.total_tokens(), 25);
        let sink_k_short = plan_short.sol_sink_k_tokens(true);
        assert_eq!(sink_k_short, plan_short.total_tokens());
        assert!(sink_k_short >= plan_short.protected_prefix() + plan_short.target_rows_per_frame());

        // When unprotected conditioning video `U` sits between `P` and `TV` (`[P | U | TV]`),
        // `sol_sink_k_tokens(true)` must NOT expand into `U`.
        let refs_vid = vec![RefLayoutEntry::video(3, 4, 4, 0)];
        let mut plan_u = Ref2VaPackedPlan::build(
            &vec![H3_TEXT_TAG; 16],
            &refs_vid,
            128,
            128,
            5,
            patch,
            v_dim,
            a_dim,
        )
        .unwrap();
        assert_eq!(plan_u.unprotect_reference_videos(&refs_vid, 0).unwrap(), 12);
        assert_eq!(plan_u.unprotected_cond_video_rows(), 12);
        assert_eq!(
            plan_u.sol_sink_k_tokens(true),
            plan_u.protected_prefix(),
            "[P | U | TV] must keep sink_k == protected_prefix so U stays sparse"
        );
    }
}
