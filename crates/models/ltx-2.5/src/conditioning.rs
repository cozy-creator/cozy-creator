//! Verbatim upstream `Lightricks/LTX-2` conditioning items, IC-LoRA metadata/RoPE,
//! keyframe & generated-slot conditioning, and DFR 4K spatial tiling helpers.
//!
//! Ported directly from:
//! - `packages/ltx-core/src/ltx_core/conditioning/types/keyframe_cond.py`
//! - `packages/ltx-core/src/ltx_core/conditioning/types/keyframe_slots.py`
//! - `packages/ltx-core/src/ltx_core/conditioning/types/reference_video_cond.py`
//! - `packages/ltx-core/src/ltx_core/conditioning/mask_utils.py`
//! - `packages/ltx-core/src/ltx_core/modality_tiling.py`
//! - `packages/ltx-core/src/ltx_core/tiling.py`
//! - `packages/ltx-pipelines/src/ltx_pipelines/dfr_helpers/layout.py`
//! - `packages/ltx-pipelines/src/ltx_pipelines/dfr_helpers/ops.py`
//! - `packages/ltx-pipelines/src/ltx_pipelines/iclora_utils.py`

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use tensorfs::format::Component;

use crate::canvas::{
    TemporalRegionMask, noised_masked_f32, pack_video_latents_5d_to_2d_f32,
    unpack_video_latents_2d_to_5d_f32,
};
use crate::{
    LTX25_VAE_TEMPORAL_STRIDE, LTX25_VIDEO_NOISE_STREAM, Ltx25Config, Ltx25Error, Ltx25LatentGrid,
    Ltx25NoiseDraw, Result, prepare_video_coords,
};

// ============================================================================
// Verbatim Upstream DFR Constants (`dfr_helpers/ops.py`, `dfr_helpers/layout.py`, `distilled.py`)
// ============================================================================

/// Default DFR detailing IC-LoRA strength (`dfr_helpers/ops.py:49`).
pub const DFR_DETAILING_LORA_STRENGTH: f32 = 0.5;
/// Anchor keyframe strength carried across DFR temporal rounds (`dfr_helpers/ops.py:26`).
pub const DFR_ANCHOR_KEYFRAME_STRENGTH: f32 = 0.95;
/// Spatial epilogue keyframe conditioning strength (`dfr_helpers/ops.py:48`).
pub const DFR_EPILOGUE_KEYFRAME_STRENGTH: f32 = 1.0;
/// Maximum latent cells per spatial tile side in DFR epilogue (`dfr_helpers/ops.py:47`).
pub const DFR_EPILOGUE_TILE_CELLS: usize = 32;
/// Overlap in latent cells between adjacent spatial tiles in DFR epilogue (`dfr_helpers/ops.py:46`).
pub const DFR_EPILOGUE_SPATIAL_OVERLAP: usize = 2;
/// Playback FPS threshold above which transformer RoPE FPS snaps to 60 (`dfr_helpers/ops.py:33`).
pub const DFR_SNAP_CONDITIONING_FPS_ABOVE: f64 = 30.0;
/// Snapped transformer conditioning FPS for high-frame-rate DFR rounds (`dfr_helpers/ops.py:32`).
pub const DFR_MAX_CONDITIONING_FPS: f64 = 60.0;
/// Stage-2 ancestral noise seed offset (`distilled.py:97`).
pub const DFR_ANCESTRAL_STAGE2_SEED_OFFSET: u64 = 20_000;
/// Spatial epilogue ancestral noise seed offset (`dfr_pipeline.py:84`).
pub const DFR_EPILOGUE_ANCESTRAL_SEED_OFFSET: u64 = 30_000;
/// Candidate segment lengths for DFR keyframe slot placement (`dfr_helpers/layout.py:12`).
pub const DFR_SEGMENT_CANDIDATES: [usize; 2] = [24, 32];

// ============================================================================
// IC-LoRA Metadata (`iclora_utils.py:32-52`)
// ============================================================================

/// Reference video scale factors declared in an IC-LoRA's safetensors `__metadata__`
/// (`reference_downscale_factor` and `reference_temporal_scale_factor`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Ltx25IcLoraMetadata {
    pub reference_downscale_factor: u32,
    pub reference_temporal_scale_factor: u32,
}

impl Default for Ltx25IcLoraMetadata {
    fn default() -> Self {
        Self {
            reference_downscale_factor: 1,
            reference_temporal_scale_factor: 1,
        }
    }
}

impl Ltx25IcLoraMetadata {
    /// Merge two IC-LoRA metadata records, failing loudly on conflicting non-1 scale factors
    /// (verbatim `ic_lora.py:414-435`).
    pub fn merge(self, other: Self) -> Result<Self> {
        let down = if other.reference_downscale_factor == 1 {
            self.reference_downscale_factor
        } else if self.reference_downscale_factor == 1
            || self.reference_downscale_factor == other.reference_downscale_factor
        {
            other.reference_downscale_factor
        } else {
            return Err(Ltx25Error::Config(format!(
                "conflicting IC-LoRA reference_downscale_factor values: {} vs {}",
                self.reference_downscale_factor, other.reference_downscale_factor
            )));
        };
        let temp = if other.reference_temporal_scale_factor == 1 {
            self.reference_temporal_scale_factor
        } else if self.reference_temporal_scale_factor == 1
            || self.reference_temporal_scale_factor == other.reference_temporal_scale_factor
        {
            other.reference_temporal_scale_factor
        } else {
            return Err(Ltx25Error::Config(format!(
                "conflicting IC-LoRA reference_temporal_scale_factor values: {} vs {}",
                self.reference_temporal_scale_factor, other.reference_temporal_scale_factor
            )));
        };
        Ok(Self {
            reference_downscale_factor: down,
            reference_temporal_scale_factor: temp,
        })
    }
}

fn parse_positive_u32_meta(v: &serde_json::Value) -> Option<u32> {
    if let Some(n) = v.as_u64() {
        return u32::try_from(n).ok().filter(|&x| x >= 1);
    }
    if let Some(s) = v.as_str() {
        return s.trim().parse::<u32>().ok().filter(|&x| x >= 1);
    }
    None
}

/// Read `reference_downscale_factor` and `reference_temporal_scale_factor` from a safetensors
/// file's JSON `__metadata__` header (verbatim `iclora_utils.py:32-52`).
pub fn read_ic_lora_metadata_from_safetensors(bytes: &[u8]) -> Ltx25IcLoraMetadata {
    let mut meta = Ltx25IcLoraMetadata::default();
    if bytes.len() < 8 {
        return meta;
    }
    let header_len = u64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ]) as usize;
    let Some(header_end) = 8usize.checked_add(header_len) else {
        return meta;
    };
    if header_end > bytes.len() {
        return meta;
    }
    let Ok(root) = serde_json::from_slice::<serde_json::Value>(&bytes[8..header_end]) else {
        return meta;
    };
    let Some(md) = root.get("__metadata__").and_then(serde_json::Value::as_object) else {
        return meta;
    };
    if let Some(v) = md
        .get("reference_downscale_factor")
        .and_then(parse_positive_u32_meta)
    {
        meta.reference_downscale_factor = v;
    }
    if let Some(v) = md
        .get("reference_temporal_scale_factor")
        .and_then(parse_positive_u32_meta)
    {
        meta.reference_temporal_scale_factor = v;
    }
    meta
}

/// Read `reference_downscale_factor` and `reference_temporal_scale_factor` from a TensorFS
/// `Component`'s config JSON.
pub fn read_ic_lora_metadata_from_component(component: &Component) -> Ltx25IcLoraMetadata {
    let mut meta = Ltx25IcLoraMetadata::default();
    let Ok(cfg) =
        serde_json::from_slice::<serde_json::Value>(&tensorfs::format::config_json(&component.config))
    else {
        return meta;
    };
    let search_obj = |obj: &serde_json::Map<String, serde_json::Value>, m: &mut Ltx25IcLoraMetadata| {
        if let Some(v) = obj
            .get("reference_downscale_factor")
            .and_then(parse_positive_u32_meta)
        {
            m.reference_downscale_factor = v;
        }
        if let Some(v) = obj
            .get("reference_temporal_scale_factor")
            .and_then(parse_positive_u32_meta)
        {
            m.reference_temporal_scale_factor = v;
        }
    };
    if let Some(obj) = cfg.as_object() {
        search_obj(obj, &mut meta);
        if let Some(sub) = obj.get("__metadata__").and_then(serde_json::Value::as_object) {
            search_obj(sub, &mut meta);
        }
    }
    meta
}

// ============================================================================
// Conditioning Items (`keyframe_cond.py`, `keyframe_slots.py`, `reference_video_cond.py`)
// ============================================================================

/// Given-content keyframe guidance appended to the video token sequence
/// (verbatim `ltx_core::conditioning::types::keyframe_cond::VideoConditionByKeyframeIndex`).
///
/// Used for `last_frame`, arbitrary interior `(frame_idx, image, strength)` keyframes, and DFR
/// spatial-epilogue Lanczos carry keyframes. Given keyframes are NEVER marked in `keyframes_mask`.
#[derive(Debug, Clone)]
pub struct Ltx25KeyframeConditioning {
    /// Normalized 5D VAE latent `[1, C, 1, latent_height, latent_width]`.
    pub latent_5d: Vec<f32>,
    pub latent_height: usize,
    pub latent_width: usize,
    /// Zero-based pixel-frame index on the decoded video timeline (may be `< 0` or `>= num_frames`).
    pub frame_idx: i32,
    /// Conditioning strength in `[0.0, 1.0]` (`1.0` = clean/frozen, `0.0` = fully denoised).
    pub strength: f32,
    /// Number of pixel frames this keyframe encodes (`1` for still images; narrows RoPE end to
    /// `[frame_idx, frame_idx + 1) / fps`).
    pub num_pixel_frames: usize,
    /// Optional self-attention weight in `[0.0, 1.0]` (`1.0` = full attention, `< 1.0` = log bias).
    pub attention_strength: f32,
}

impl Ltx25KeyframeConditioning {
    pub fn single_frame(
        latent_5d: Vec<f32>,
        latent_height: usize,
        latent_width: usize,
        frame_idx: i32,
        strength: f32,
    ) -> Result<Self> {
        if !strength.is_finite() || !(0.0..=1.0).contains(&strength) {
            return Err(Ltx25Error::Config(format!(
                "keyframe conditioning strength ({strength}) must be finite and in [0.0, 1.0]"
            )));
        }
        Ok(Self {
            latent_5d,
            latent_height,
            latent_width,
            frame_idx,
            strength,
            num_pixel_frames: 1,
            attention_strength: 1.0,
        })
    }

    pub fn with_attention_strength(mut self, attention_strength: f32) -> Result<Self> {
        if !attention_strength.is_finite() || !(0.0..=1.0).contains(&attention_strength) {
            return Err(Ltx25Error::Config(format!(
                "keyframe attention_strength ({attention_strength}) must be finite and in [0.0, 1.0]"
            )));
        }
        self.attention_strength = attention_strength;
        Ok(self)
    }

    /// Build verbatim `VideoConditionByKeyframeIndex` RoPE pixel bounds (`keyframe_cond.py:42-59`).
    pub fn rope_coords(&self, cfg: &Ltx25Config, fps: f64) -> Vec<[[f64; 2]; 3]> {
        let sh = f64::from(cfg.vae_scale_factors[1]);
        let sw = f64::from(cfg.vae_scale_factors[2]);
        let st = f64::from(cfg.vae_scale_factors[0]);
        let t0_pix = f64::from(self.frame_idx);
        let t1_pix = if self.num_pixel_frames == 1 {
            t0_pix + 1.0
        } else if self.frame_idx == 0 {
            f64::from(cfg.causal_offset)
        } else {
            t0_pix + st
        };
        let t0 = t0_pix / fps;
        let t1 = t1_pix / fps;
        let mut coords = Vec::with_capacity(self.latent_height * self.latent_width);
        for h_idx in 0..self.latent_height {
            let h0 = (h_idx as f64) * sh;
            let h1 = ((h_idx + 1) as f64) * sh;
            for w_idx in 0..self.latent_width {
                let w0 = (w_idx as f64) * sw;
                let w1 = ((w_idx + 1) as f64) * sw;
                coords.push([[t0, t1], [h0, h1], [w0, w1]]);
            }
        }
        coords
    }
}

/// Extra single-pixel-frame generated keyframe slots denoised alongside the target video
/// (verbatim `ltx_core::conditioning::types::keyframe_slots::VideoGeneratedKeyframeSlots`).
///
/// Marked in `keyframes_mask` (`marked = true`) so each slot receives the model's learned
/// `keyframes_abs_pos_embedding`. Used by DFR Stage 1 (empty slots) and Stage 2 (seeded with
/// 2× spatially upsampled Stage-1 slot latents).
#[derive(Debug, Clone)]
pub struct Ltx25GeneratedKeyframeSlots {
    /// Strictly increasing zero-based pixel-frame indices inside `[0, num_pixel_frames)`.
    pub pixel_frame_indices: Vec<usize>,
    /// Optional `[1, C, K, H, W]` normalized initial latents written into `initial_latent` before
    /// noising (ignored in `clean_latent` since `denoise_mask = 1.0`).
    pub initial_keyframes_5d: Option<Vec<f32>>,
}

impl Ltx25GeneratedKeyframeSlots {
    pub fn new(
        pixel_frame_indices: Vec<usize>,
        initial_keyframes_5d: Option<Vec<f32>>,
    ) -> Result<Self> {
        if pixel_frame_indices.is_empty() {
            return Err(Ltx25Error::Config(
                "VideoGeneratedKeyframeSlots pixel_frame_indices must be non-empty".into(),
            ));
        }
        for w in pixel_frame_indices.windows(2) {
            if w[1] <= w[0] {
                return Err(Ltx25Error::Config(format!(
                    "VideoGeneratedKeyframeSlots pixel_frame_indices must be strictly increasing, got {pixel_frame_indices:?}"
                )));
            }
        }
        Ok(Self {
            pixel_frame_indices,
            initial_keyframes_5d,
        })
    }

    /// Build verbatim `VideoGeneratedKeyframeSlots` RoPE pixel bounds (`keyframe_slots.py:153-174`).
    pub fn rope_coords(
        &self,
        cfg: &Ltx25Config,
        latent_height: usize,
        latent_width: usize,
        fps: f64,
    ) -> Vec<[[f64; 2]; 3]> {
        let sh = f64::from(cfg.vae_scale_factors[1]);
        let sw = f64::from(cfg.vae_scale_factors[2]);
        let mut coords =
            Vec::with_capacity(self.pixel_frame_indices.len() * latent_height * latent_width);
        for &p in &self.pixel_frame_indices {
            let t0 = (p as f64) / fps;
            let t1 = ((p + 1) as f64) / fps;
            for h_idx in 0..latent_height {
                let h0 = (h_idx as f64) * sh;
                let h1 = ((h_idx + 1) as f64) * sh;
                for w_idx in 0..latent_width {
                    let w0 = (w_idx as f64) * sw;
                    let w1 = ((w_idx + 1) as f64) * sw;
                    coords.push([[t0, t1], [h0, h1], [w0, w1]]);
                }
            }
        }
        coords
    }
}

/// Reference video conditioning appended for IC-LoRA and DFR Stage-2 / Epilogue detailing
/// (verbatim `ltx_core::conditioning::types::reference_video_cond::VideoConditionByReferenceLatent`).
///
/// Reference tokens are NEVER marked in `keyframes_mask`.
#[derive(Debug, Clone)]
pub struct Ltx25ReferenceVideoConditioning {
    /// Normalized 5D VAE latent `[1, C, latent_frames, latent_height, latent_width]`.
    pub latent_5d: Vec<f32>,
    pub latent_frames: usize,
    pub latent_height: usize,
    pub latent_width: usize,
    /// Target / reference spatial ratio (e.g. `2` for half-res reference in DFR detailing).
    pub downscale_factor: u32,
    /// Target / reference temporal ratio `S` (e.g. `4` for 1/4 fps reference).
    pub temporal_scale_factor: u32,
    /// Temporal-grid offset assigned to the first frame of `latent_5d` (default `0`).
    pub first_latent_frame: usize,
    /// Conditioning strength in `[0.0, 1.0]` (`1.0` = clean/frozen, `0.0` = fully denoised).
    pub strength: f32,
    /// Self-attention cross weight in `[0.0, 1.0]` (`1.0` = unmasked full attention).
    pub attention_strength: f32,
}

impl Ltx25ReferenceVideoConditioning {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        latent_5d: Vec<f32>,
        latent_frames: usize,
        latent_height: usize,
        latent_width: usize,
        downscale_factor: u32,
        temporal_scale_factor: u32,
        strength: f32,
        attention_strength: f32,
    ) -> Result<Self> {
        if latent_frames == 0 || latent_height == 0 || latent_width == 0 {
            return Err(Ltx25Error::Grid(format!(
                "reference video latent dims must be non-zero, got ({latent_frames}, {latent_height}, {latent_width})"
            )));
        }
        if downscale_factor == 0 || temporal_scale_factor == 0 {
            return Err(Ltx25Error::Config(format!(
                "reference video scale factors must be >= 1, got downscale={downscale_factor}, temporal={temporal_scale_factor}"
            )));
        }
        if !strength.is_finite() || !(0.0..=1.0).contains(&strength) {
            return Err(Ltx25Error::Config(format!(
                "reference video strength ({strength}) must be finite and in [0.0, 1.0]"
            )));
        }
        if !attention_strength.is_finite() || !(0.0..=1.0).contains(&attention_strength) {
            return Err(Ltx25Error::Config(format!(
                "reference video attention_strength ({attention_strength}) must be finite and in [0.0, 1.0]"
            )));
        }
        Ok(Self {
            latent_5d,
            latent_frames,
            latent_height,
            latent_width,
            downscale_factor,
            temporal_scale_factor,
            first_latent_frame: 0,
            strength,
            attention_strength,
        })
    }

    pub fn with_first_latent_frame(mut self, first_latent_frame: usize) -> Self {
        self.first_latent_frame = first_latent_frame;
        self
    }

    /// Build verbatim `VideoConditionByReferenceLatent` RoPE pixel bounds (`reference_video_cond.py:58-86`).
    pub fn rope_coords(&self, cfg: &Ltx25Config, fps: f64) -> Vec<[[f64; 2]; 3]> {
        let st = f64::from(cfg.vae_scale_factors[0]);
        let sh = f64::from(cfg.vae_scale_factors[1]) * f64::from(self.downscale_factor);
        let sw = f64::from(cfg.vae_scale_factors[2]) * f64::from(self.downscale_factor);
        let causal = f64::from(cfg.causal_offset);
        let ref_fps = fps / f64::from(self.temporal_scale_factor);
        let t_shift = if self.temporal_scale_factor != 1 {
            f64::from(self.temporal_scale_factor - 1) / fps
        } else {
            0.0
        };
        let mut coords =
            Vec::with_capacity(self.latent_frames * self.latent_height * self.latent_width);
        for f in 0..self.latent_frames {
            let f_abs = f + self.first_latent_frame;
            let t0_raw = ((f_abs as f64) * st + causal - st).max(0.0) / ref_fps;
            let t1_raw = (((f_abs + 1) as f64) * st + causal - st).max(0.0) / ref_fps;
            let t0 = (t0_raw - t_shift).max(0.0);
            let t1 = (t1_raw - t_shift).max(0.0);
            for h_idx in 0..self.latent_height {
                let h0 = (h_idx as f64) * sh;
                let h1 = ((h_idx + 1) as f64) * sh;
                for w_idx in 0..self.latent_width {
                    let w0 = (w_idx as f64) * sw;
                    let w1 = ((w_idx + 1) as f64) * sw;
                    coords.push([[t0, t1], [h0, h1], [w0, w1]]);
                }
            }
        }
        coords
    }
}

/// Complete set of appended conditioning items and modality options for one LTX-2.5 denoising stage.
#[derive(Debug, Clone, Default)]
pub struct Ltx25ConditioningSet {
    pub keyframes: Vec<Ltx25KeyframeConditioning>,
    pub generated_slots: Option<Ltx25GeneratedKeyframeSlots>,
    pub reference_videos: Vec<Ltx25ReferenceVideoConditioning>,
}

impl Ltx25ConditioningSet {
    pub fn is_empty(&self) -> bool {
        self.keyframes.is_empty()
            && self.generated_slots.is_none()
            && self.reference_videos.is_empty()
    }
}

/// Token span descriptor for a contiguous appended conditioning group (for self-attention masking).
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct AppendedTokenGroup {
    pub start: usize,
    pub len: usize,
    pub attention_strength: f32,
}

/// Assembled full-sequence video latent state (`target tokens + appended conditioning tokens`)
/// ready for `Ltx25Pipeline::denoise_conditioned`.
#[derive(Debug, Clone)]
pub struct Ltx25ExtendedVideoState {
    pub grid: Ltx25LatentGrid,
    pub target_tokens: usize,
    pub total_tokens: usize,
    /// Packed `[total_tokens * channels]` clean latents.
    pub clean_video_f32: Vec<f32>,
    /// Packed `[total_tokens * channels]` initial noised latents.
    pub initial_video_f32: Vec<f32>,
    /// Per-token denoise mask `[total_tokens]` in `[0.0, 1.0]`.
    pub token_mask: Vec<f32>,
    /// 3D RoPE pixel bounds `[total_tokens]` (`[[t0, t1], [h0, h1], [w0, w1]]`).
    pub coords: Vec<[[f64; 2]; 3]>,
    /// Contiguous token ranges `(start, len)` marked with `keyframes_abs_pos_embedding`.
    pub keyframe_marked_ranges: Vec<(usize, usize)>,
    /// Optional token slice `(start, num_keyframes)` for extracting `VideoGeneratedKeyframeSlots`.
    pub generated_slot_range: Option<(usize, usize)>,
    /// Appended conditioning groups for self-attention mask construction.
    pub appended_groups: Vec<AppendedTokenGroup>,
    /// Largest block size dividing `total_tokens` such that `token_mask` is constant on every
    /// contiguous `mod_block_size`-token chunk (`mod_rows = total_tokens / mod_block_size`).
    pub mod_block_size: usize,
    /// Per-block mask representative `[total_tokens / mod_block_size]`.
    pub mod_block_masks: Vec<f32>,
}

fn gcd_usize(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a.max(1)
}

/// Compute coarsest exact `(mod_block_size, mod_block_masks)` such that `token_mask` is constant
/// across every contiguous `mod_block_size`-token chunk and `total_tokens % mod_block_size == 0`.
pub fn compact_token_mask_blocks(token_mask: &[f32]) -> (usize, Vec<f32>) {
    let total = token_mask.len();
    if total == 0 {
        return (1, Vec::new());
    }
    let mut g = total;
    let mut run_start = 0usize;
    while run_start < total {
        let v = token_mask[run_start];
        let mut run_end = run_start + 1;
        while run_end < total && (token_mask[run_end] - v).abs() <= 1e-6 {
            run_end += 1;
        }
        g = gcd_usize(g, run_end - run_start);
        run_start = run_end;
    }
    let num_blocks = total / g;
    let block_masks = (0..num_blocks).map(|b| token_mask[b * g]).collect();
    (g, block_masks)
}

impl Ltx25ExtendedVideoState {
    /// Assemble target latents + all appended conditioning items into one unified sequence,
    /// applying Gaussian noise at `noise_scale` to every editable token (`mask > 0`) while keeping
    /// locked tokens (`mask == 0`) bit-identical to `clean_video_f32`.
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        cfg: &Ltx25Config,
        mask: &TemporalRegionMask,
        target_clean_f32: &[f32],
        target_initial_override_f32: Option<&[f32]>,
        cond: &Ltx25ConditioningSet,
        noise_scale: f64,
        seed: u64,
        noise_step: u64,
        conditioning_fps: f64,
    ) -> Result<Self> {
        let grid = mask.grid;
        let v_c = cfg.in_channels as usize;
        let target_tokens = grid.video_tokens();
        let target_elems = target_tokens * v_c;
        if target_clean_f32.len() != target_elems {
            return Err(Ltx25Error::Grid(format!(
                "Ltx25ExtendedVideoState target_clean len {} != expected {target_elems}",
                target_clean_f32.len()
            )));
        }

        let mut clean_video_f32 = target_clean_f32.to_vec();
        let mut pre_noise_latent_f32 = match target_initial_override_f32 {
            Some(ov) => {
                if ov.len() != target_elems {
                    return Err(Ltx25Error::Grid(format!(
                        "Ltx25ExtendedVideoState target_initial_override len {} != expected {target_elems}",
                        ov.len()
                    )));
                }
                ov.to_vec()
            }
            None => target_clean_f32.to_vec(),
        };
        let mut token_mask = mask.video_token_mask();
        let mut coords = prepare_video_coords(
            cfg,
            grid.latent_frames,
            grid.latent_height,
            grid.latent_width,
            conditioning_fps,
        );
        let mut keyframe_marked_ranges = Vec::new();
        if mask.mark_first_frame_keyframe && grid.tokens_per_frame() > 0 {
            keyframe_marked_ranges.push((0, grid.tokens_per_frame()));
        }
        let mut appended_groups = Vec::new();
        let mut generated_slot_range = None;

        // 1. Append given-content keyframes (`VideoConditionByKeyframeIndex`, marked = false).
        for kf in &cond.keyframes {
            let kf_tokens = kf.latent_height * kf.latent_width;
            let packed = pack_video_latents_5d_to_2d_f32(
                &kf.latent_5d,
                v_c,
                1,
                kf.latent_height,
                kf.latent_width,
            )?;
            let start = token_mask.len();
            clean_video_f32.extend_from_slice(&packed);
            pre_noise_latent_f32.extend_from_slice(&packed);
            token_mask.extend(std::iter::repeat_n(1.0 - kf.strength, kf_tokens));
            coords.extend(kf.rope_coords(cfg, conditioning_fps));
            appended_groups.push(AppendedTokenGroup {
                start,
                len: kf_tokens,
                attention_strength: kf.attention_strength,
            });
        }

        // 2. Append generated keyframe slots (`VideoGeneratedKeyframeSlots`, marked = true).
        if let Some(ref slots) = cond.generated_slots {
            let num_k = slots.pixel_frame_indices.len();
            if let Some(&last_idx) = slots.pixel_frame_indices.last()
                && last_idx >= grid.pixel_frames as usize
            {
                return Err(Ltx25Error::Grid(format!(
                    "generated keyframe slot at pixel frame {last_idx} exceeds target {} frames",
                    grid.pixel_frames
                )));
            }
            let tpf = grid.tokens_per_frame();
            let slot_tokens = num_k * tpf;
            let start = token_mask.len();
            clean_video_f32.extend(std::iter::repeat_n(0.0_f32, slot_tokens * v_c));
            if let Some(ref init_5d) = slots.initial_keyframes_5d {
                let packed = pack_video_latents_5d_to_2d_f32(
                    init_5d,
                    v_c,
                    num_k,
                    grid.latent_height,
                    grid.latent_width,
                )?;
                pre_noise_latent_f32.extend_from_slice(&packed);
            } else {
                pre_noise_latent_f32.extend(std::iter::repeat_n(0.0_f32, slot_tokens * v_c));
            }
            token_mask.extend(std::iter::repeat_n(1.0_f32, slot_tokens));
            coords.extend(slots.rope_coords(
                cfg,
                grid.latent_height,
                grid.latent_width,
                conditioning_fps,
            ));
            keyframe_marked_ranges.push((start, slot_tokens));
            generated_slot_range = Some((start, num_k));
            appended_groups.push(AppendedTokenGroup {
                start,
                len: slot_tokens,
                attention_strength: 1.0,
            });
        }

        // 3. Append reference video tokens (`VideoConditionByReferenceLatent`, marked = false).
        for rv in &cond.reference_videos {
            let rv_tokens = rv.latent_frames * rv.latent_height * rv.latent_width;
            let packed = pack_video_latents_5d_to_2d_f32(
                &rv.latent_5d,
                v_c,
                rv.latent_frames,
                rv.latent_height,
                rv.latent_width,
            )?;
            let start = token_mask.len();
            clean_video_f32.extend_from_slice(&packed);
            pre_noise_latent_f32.extend_from_slice(&packed);
            token_mask.extend(std::iter::repeat_n(1.0 - rv.strength, rv_tokens));
            coords.extend(rv.rope_coords(cfg, conditioning_fps));
            appended_groups.push(AppendedTokenGroup {
                start,
                len: rv_tokens,
                attention_strength: rv.attention_strength,
            });
        }

        let total_tokens = token_mask.len();
        let ch_mask = expand_token_mask_channels(&token_mask, v_c);
        // Verbatim GaussianNoiser:
        //   noised = pre_noise_latent + noise_scale * (noise - pre_noise_latent)
        //   out    = clean + mask * (noised - clean)
        // When `target_initial_override_f32` is None and there are no seeded generated slots,
        // `pre_noise_latent == clean` on target tokens, reducing identically to `noised_masked_f32`.
        let initial_video_f32 = if noise_scale == 0.0 {
            let mut out = Vec::with_capacity(total_tokens * v_c);
            for i in 0..(total_tokens * v_c) {
                let m = ch_mask[i];
                if m <= 0.0 {
                    out.push(clean_video_f32[i]);
                } else {
                    out.push(clean_video_f32[i] + m * (pre_noise_latent_f32[i] - clean_video_f32[i]));
                }
            }
            out
        } else if cond.generated_slots.as_ref().is_some_and(|s| s.initial_keyframes_5d.is_some())
            || target_initial_override_f32.is_some()
        {
            let noise = crate::canvas::counter_gaussian_f32(
                total_tokens * v_c,
                Ltx25NoiseDraw::new(seed, noise_step, LTX25_VIDEO_NOISE_STREAM),
            );
            let s = noise_scale as f32;
            let mut out = Vec::with_capacity(total_tokens * v_c);
            for i in 0..(total_tokens * v_c) {
                let m = ch_mask[i];
                if m <= 0.0 {
                    out.push(clean_video_f32[i]);
                } else {
                    let noised = pre_noise_latent_f32[i] + s * (noise[i] - pre_noise_latent_f32[i]);
                    out.push(clean_video_f32[i] + m * (noised - clean_video_f32[i]));
                }
            }
            out
        } else {
            noised_masked_f32(
                &clean_video_f32,
                &ch_mask,
                noise_scale,
                Ltx25NoiseDraw::new(seed, noise_step, LTX25_VIDEO_NOISE_STREAM),
            )?
        };

        let (mod_block_size, mod_block_masks) = compact_token_mask_blocks(&token_mask);

        Ok(Self {
            grid,
            target_tokens,
            total_tokens,
            clean_video_f32,
            initial_video_f32,
            token_mask,
            coords,
            keyframe_marked_ranges,
            generated_slot_range,
            appended_groups,
            mod_block_size,
            mod_block_masks,
        })
    }

    pub fn channel_mask(&self, channels: usize) -> Vec<f32> {
        expand_token_mask_channels(&self.token_mask, channels)
    }

    pub fn video_max_mask(&self) -> f32 {
        self.token_mask.iter().copied().fold(0.0_f32, f32::max)
    }

    /// Extract denoised `VideoGeneratedKeyframeSlots` as `[1, C, K, H, W]` normalized latents
    /// (verbatim `tools.py::extract_generated_keyframes`).
    pub fn extract_generated_keyframes_5d(
        &self,
        denoised_packed_f32: &[f32],
        channels: usize,
    ) -> Result<Option<Vec<f32>>> {
        let Some((first_token, num_k)) = self.generated_slot_range else {
            return Ok(None);
        };
        let tpf = self.grid.tokens_per_frame();
        let slot_tokens = num_k * tpf;
        let elem_start = first_token * channels;
        let elem_end = (first_token + slot_tokens) * channels;
        if elem_end > denoised_packed_f32.len() {
            return Err(Ltx25Error::Grid(format!(
                "generated_slot_range [{first_token}..{}) exceeds denoised len {}",
                first_token + slot_tokens,
                denoised_packed_f32.len() / channels.max(1)
            )));
        }
        let unpacked = unpack_video_latents_2d_to_5d_f32(
            &denoised_packed_f32[elem_start..elem_end],
            channels,
            num_k,
            self.grid.latent_height,
            self.grid.latent_width,
        )?;
        Ok(Some(unpacked))
    }

    /// Build optional `[total_tokens, total_tokens]` additive log-space self-attention bias when
    /// any appended conditioning group sets `attention_strength < 1.0`.
    pub fn build_self_attention_bias(&self) -> Option<Vec<f32>> {
        build_self_attention_bias_f32(self.target_tokens, self.total_tokens, &self.appended_groups)
    }
}

pub fn expand_token_mask_channels(token_mask: &[f32], channels: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(token_mask.len() * channels);
    for &m in token_mask {
        out.extend(std::iter::repeat_n(m, channels));
    }
    out
}

/// Build the `[total_tokens, total_tokens]` additive log-space self-attention bias matrix
/// matching verbatim `mask_utils.py::build_attention_mask` +
/// `transformer_args.py::_prepare_self_attention_mask`.
///
/// Returns `None` when every appended group has `attention_strength >= 1.0` (full attention).
pub fn build_self_attention_bias_f32(
    num_noisy_tokens: usize,
    total_tokens: usize,
    groups: &[AppendedTokenGroup],
) -> Option<Vec<f32>> {
    if !groups.iter().any(|g| g.attention_strength < 1.0 - 1e-6) {
        return None;
    }
    const MASKED_NEG: f32 = -1e9_f32;
    let to_bias = |w: f32| -> f32 {
        if w <= 0.0 {
            MASKED_NEG
        } else if w >= 1.0 {
            0.0
        } else {
            w.max(1e-30_f32).ln()
        }
    };

    // Start with all masked (`MASKED_NEG`), then fill blocks per `mask_utils.py:182-244`:
    // - noisy x noisy: 1.0 -> 0.0
    // - group_i x group_i: 1.0 -> 0.0
    // - noisy x group_i and group_i x noisy: cross = group_i.attention_strength
    // - group_i x group_j (i != j): 0.0 -> MASKED_NEG (no cross-ref attention)
    let mut bias = vec![MASKED_NEG; total_tokens * total_tokens];
    for r in 0..num_noisy_tokens {
        let row = r * total_tokens;
        bias[row..row + num_noisy_tokens].fill(0.0);
    }
    for g in groups {
        let g_end = (g.start + g.len).min(total_tokens);
        let cross_b = to_bias(g.attention_strength);
        for r in g.start..g_end {
            let row = r * total_tokens;
            bias[row + g.start..row + g_end].fill(0.0);
            bias[row..row + num_noisy_tokens].fill(cross_b);
        }
        for r in 0..num_noisy_tokens {
            let row = r * total_tokens;
            bias[row + g.start..row + g_end].fill(cross_b);
        }
    }
    Some(bias)
}

// ============================================================================
// Temporal Subsampling (`iclora_utils.py:89-93`)
// ============================================================================

/// VAE-aligned temporal subsampling: keep frame `0`, then every `temporal_scale_factor`-th frame
/// (`[0, 1, 1 + S, 1 + 2S, ...]`, verbatim `iclora_utils.py:89-93`).
pub fn temporal_subsample_video_frames(
    num_frames: usize,
    temporal_scale_factor: u32,
) -> Vec<usize> {
    if num_frames == 0 {
        return Vec::new();
    }
    let step = (temporal_scale_factor as usize).max(1);
    if step == 1 {
        return (0..num_frames).collect();
    }
    let mut indices = Vec::with_capacity(1 + num_frames / step);
    indices.push(0);
    let mut idx = 1usize;
    while idx < num_frames {
        indices.push(idx);
        idx += step;
    }
    indices
}

// ============================================================================
// Verbatim DFR Canvas Layout & Spatial Tiling (`dfr_helpers/layout.py`, `ops.py`, `tiling.py`)
// ============================================================================

/// Transformer conditioning FPS for DFR: values `> 30` snap to `60`, playback FPS unchanged
/// (verbatim `dfr_helpers/ops.py:36-38`).
#[inline]
pub fn dfr_conditioning_fps(playback_fps: f64) -> f64 {
    if playback_fps > DFR_SNAP_CONDITIONING_FPS_ABOVE {
        DFR_MAX_CONDITIONING_FPS
    } else {
        playback_fps
    }
}

/// Frames needed to round `content_frames` up to a multiple of `segment` (`dfr_helpers/layout.py:15`).
#[inline]
pub fn dfr_padding_to_segment(content_frames: usize, segment: usize) -> usize {
    (segment - (content_frames % segment)) % segment
}

/// Choose the DFR keyframe segment length from `[24, 32]`, preferring whichever pads least and
/// breaking ties toward the larger segment (`32`) (verbatim `dfr_helpers/layout.py:20-26`).
pub fn dfr_choose_segment_length(content_frames: usize) -> Result<usize> {
    if content_frames < 1 {
        return Err(Ltx25Error::Config(format!(
            "dfr_choose_segment_length requires content_frames >= 1, got {content_frames}"
        )));
    }
    let mut best_seg = DFR_SEGMENT_CANDIDATES[0];
    let mut best_pad = dfr_padding_to_segment(content_frames, best_seg);
    for &seg in &DFR_SEGMENT_CANDIDATES[1..] {
        let pad = dfr_padding_to_segment(content_frames, seg);
        if pad < best_pad || (pad == best_pad && seg > best_seg) {
            best_seg = seg;
            best_pad = pad;
        }
    }
    Ok(best_seg)
}

/// Pad `num_frames` (`8k + 1`) up to a whole number of DFR segments, returning
/// `(padded_frames, segment, keyframe_positions)` where `keyframe_positions = [S, 2S, ..., N' - 1]`
/// (verbatim `dfr_helpers/layout.py:29-50`).
pub fn dfr_resolve_canvas(num_frames: u32) -> Result<(u32, usize, Vec<usize>)> {
    let nf = num_frames as usize;
    let stride = LTX25_VAE_TEMPORAL_STRIDE as usize;
    if nf < 2 {
        return Err(Ltx25Error::Config(format!(
            "DFR canvas requires at least 2 pixel frames (8k + 1), got {num_frames}"
        )));
    }
    if !(nf - 1).is_multiple_of(stride) {
        return Err(Ltx25Error::Config(format!(
            "DFR num_frames must satisfy (num_frames - 1) % {stride} == 0, got {num_frames}"
        )));
    }
    let content = nf - 1;
    let segment = dfr_choose_segment_length(content)?;
    let content_padded = content + dfr_padding_to_segment(content, segment);
    let count = content_padded / segment;
    let positions = (1..=count).map(|idx| segment * idx).collect();
    Ok(((content_padded + 1) as u32, segment, positions))
}

/// Trim tail padding from a 5D latent `[1, C, T_canvas, H, W]` back to `requested_frames`
/// (verbatim `dfr_helpers/ops.py:320-335`).
pub fn dfr_trim_video_latents_5d(
    latent_5d: &[f32],
    channels: usize,
    canvas_latent_frames: usize,
    latent_height: usize,
    latent_width: usize,
    requested_frames: u32,
) -> Result<(Vec<f32>, usize)> {
    if requested_frames == 0 {
        return Err(Ltx25Error::Config(
            "dfr_trim_video_latents_5d requires requested_frames >= 1".into(),
        ));
    }
    let stride = LTX25_VAE_TEMPORAL_STRIDE as usize;
    let keep_latents = ((requested_frames as usize - 1) / stride) + 1;
    if keep_latents > canvas_latent_frames {
        return Err(Ltx25Error::Grid(format!(
            "requested latent frames {keep_latents} exceeds canvas {canvas_latent_frames}"
        )));
    }
    if keep_latents == canvas_latent_frames {
        return Ok((latent_5d.to_vec(), canvas_latent_frames));
    }
    let hw = latent_height * latent_width;
    let mut out = vec![0.0_f32; channels * keep_latents * hw];
    for c in 0..channels {
        let src_c = c * canvas_latent_frames * hw;
        let dst_c = c * keep_latents * hw;
        out[dst_c..dst_c + keep_latents * hw]
            .copy_from_slice(&latent_5d[src_c..src_c + keep_latents * hw]);
    }
    Ok((out, keep_latents))
}

/// Number of spatial epilogue tiles along a latent axis of `cells` cells
/// (verbatim `dfr_helpers/ops.py:52-55`).
#[inline]
pub fn dfr_epilogue_tile_count(cells: usize) -> usize {
    let stride = DFR_EPILOGUE_TILE_CELLS - DFR_EPILOGUE_SPATIAL_OVERLAP;
    if cells <= DFR_EPILOGUE_SPATIAL_OVERLAP {
        return 1;
    }
    (cells - DFR_EPILOGUE_SPATIAL_OVERLAP).div_ceil(stride).max(1)
}

/// 1D trapezoidal blending mask matching verbatim `ltx_core/tiling.py::compute_trapezoidal_mask_1d`.
pub fn compute_trapezoidal_mask_1d(
    length: usize,
    ramp_left: usize,
    ramp_right: usize,
    left_starts_from_0: bool,
) -> Vec<f32> {
    if length == 0 {
        return Vec::new();
    }
    let rl = ramp_left.min(length);
    let rr = ramp_right.min(length);
    let mut mask = vec![1.0_f32; length];
    if rl > 0 {
        let interval_len = if left_starts_from_0 { rl + 1 } else { rl + 2 };
        let denom = (interval_len - 1).max(1) as f32;
        for (i, slot) in mask.iter_mut().take(rl).enumerate() {
            let step = if left_starts_from_0 { i } else { i + 1 };
            *slot *= (step as f32 / denom).clamp(0.0, 1.0);
        }
    }
    if rr > 0 {
        let denom = (rr + 1) as f32;
        for i in 0..rr {
            let v = (1.0 - ((i + 1) as f32 / denom)).clamp(0.0, 1.0);
            mask[length - rr + i] *= v;
        }
    }
    mask
}

/// One axis interval `[start, end)` with left/right overlap ramps (`ltx_core/tiling.py`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ltx25SpatialTileAxis {
    pub start: usize,
    pub end: usize,
    pub left_ramp: usize,
    pub right_ramp: usize,
}

impl Ltx25SpatialTileAxis {
    #[inline]
    pub fn len(self) -> usize {
        self.end.saturating_sub(self.start)
    }

    #[inline]
    pub fn is_empty(self) -> bool {
        self.end <= self.start
    }
}

/// Split `dim_size` into `num_tiles` overlapping intervals matching verbatim
/// `ltx_core/tiling.py::split_by_count` + `dfr_helpers/ops.py::clamp_dim_tiling`.
pub fn dfr_split_axis_by_count(
    dim_size: usize,
    num_tiles: usize,
    overlap: usize,
) -> Vec<Ltx25SpatialTileAxis> {
    if num_tiles <= 1 || dim_size < num_tiles {
        return vec![Ltx25SpatialTileAxis {
            start: 0,
            end: dim_size,
            left_ramp: 0,
            right_ramp: 0,
        }];
    }
    let clamped_overlap = overlap.min(dim_size.saturating_sub(num_tiles));
    let total = dim_size + clamped_overlap * (num_tiles - 1);
    let tile_size = total / num_tiles;
    if tile_size <= clamped_overlap {
        return vec![Ltx25SpatialTileAxis {
            start: 0,
            end: dim_size,
            left_ramp: 0,
            right_ramp: 0,
        }];
    }
    let remainder = total % num_tiles;
    let base_dim = dim_size - remainder;
    let stride = tile_size - clamped_overlap;
    let mut out = Vec::with_capacity(num_tiles);
    for i in 0..num_tiles {
        let base_start = i * stride;
        let base_end = if i + 1 == num_tiles {
            base_dim
        } else {
            base_start + tile_size
        };
        let shift = i.min(remainder);
        let grow = usize::from(i < remainder);
        out.push(Ltx25SpatialTileAxis {
            start: base_start + shift,
            end: base_end + shift + grow,
            left_ramp: if i == 0 { 0 } else { clamped_overlap },
            right_ramp: if i + 1 == num_tiles {
                0
            } else {
                clamped_overlap
            },
        });
    }
    out
}

/// One spatial transformer tile with its flat token indices, conditioning overlap indices,
/// normalized RoPE coordinates, and trapezoidal blend weights (verbatim `modality_tiling.py`).
#[derive(Debug, Clone)]
pub struct Ltx25SpatialTile {
    pub h_axis: Ltx25SpatialTileAxis,
    pub w_axis: Ltx25SpatialTileAxis,
    /// Flat indices into `[0..target_tokens)` for this tile's generated tokens.
    pub gen_indices: Vec<usize>,
    /// Flat indices into `[target_tokens..total_tokens)` for kept conditioning tokens.
    pub cond_indices: Vec<usize>,
    /// All kept indices (`gen_indices` followed by `cond_indices`).
    pub keep_indices: Vec<usize>,
    /// Normalized 3D RoPE pixel bounds (`positions - min_gen_start`) for `keep_indices`.
    pub normalized_coords: Vec<[[f64; 2]; 3]>,
    /// Per-generated-token separable trapezoidal blend weight (`len == gen_indices.len()`).
    pub gen_blend_weights: Vec<f32>,
    /// Per-conditioning-token `1.0 / keepers` blend weight (`len == cond_indices.len()`).
    pub cond_blend_weights: Vec<f32>,
}

/// Complete spatial transformer tiling plan for one denoising pass (DFR 4K epilogue / tiled IC-LoRA).
#[derive(Debug, Clone)]
pub struct Ltx25SpatialTilingPlan {
    pub tiles: Vec<Ltx25SpatialTile>,
}

impl Ltx25SpatialTilingPlan {
    /// Build a DFR epilogue spatial tiling plan (`TileCountConfig` with `EPILOGUE_TILE_CELLS = 32`
    /// and `EPILOGUE_SPATIAL_OVERLAP = 2`). Returns `None` if a single tile covers the whole canvas.
    pub fn for_dfr_epilogue(state: &Ltx25ExtendedVideoState) -> Option<Self> {
        let h_tiles = dfr_epilogue_tile_count(state.grid.latent_height);
        let w_tiles = dfr_epilogue_tile_count(state.grid.latent_width);
        if h_tiles <= 1 && w_tiles <= 1 {
            return None;
        }
        Some(Self::from_tile_counts(
            state,
            h_tiles,
            w_tiles,
            DFR_EPILOGUE_SPATIAL_OVERLAP,
            true,
        ))
    }

    /// Build a spatial tiling plan from explicit `(h_tiles, w_tiles, overlap_cells)`.
    pub fn from_tile_counts(
        state: &Ltx25ExtendedVideoState,
        h_tiles: usize,
        w_tiles: usize,
        overlap_cells: usize,
        normalize_positions: bool,
    ) -> Self {
        let f_len = state.grid.latent_frames;
        let h_len = state.grid.latent_height;
        let w_len = state.grid.latent_width;
        let h_intervals = dfr_split_axis_by_count(h_len, h_tiles, overlap_cells);
        let w_intervals = dfr_split_axis_by_count(w_len, w_tiles, overlap_cells);

        let num_cond = state.total_tokens.saturating_sub(state.target_tokens);
        struct RawTile {
            h_iv: Ltx25SpatialTileAxis,
            w_iv: Ltx25SpatialTileAxis,
            gen_indices: Vec<usize>,
            gen_weights: Vec<f32>,
            t_min: [f64; 3],
            t_max: [f64; 3],
        }
        let mut raw_tiles: Vec<RawTile> = Vec::with_capacity(h_intervals.len() * w_intervals.len());

        for &h_iv in &h_intervals {
            let h_mask = compute_trapezoidal_mask_1d(h_iv.len(), h_iv.left_ramp, h_iv.right_ramp, false);
            for &w_iv in &w_intervals {
                let w_mask =
                    compute_trapezoidal_mask_1d(w_iv.len(), w_iv.left_ramp, w_iv.right_ramp, false);
                let tile_gen_count = f_len * h_iv.len() * w_iv.len();
                let mut gen_indices = Vec::with_capacity(tile_gen_count);
                let mut gen_weights = Vec::with_capacity(tile_gen_count);
                let mut t_min = [f64::INFINITY; 3];
                let mut t_max = [f64::NEG_INFINITY; 3];
                for f in 0..f_len {
                    for (hi, h) in (h_iv.start..h_iv.end).enumerate() {
                        for (wi, w) in (w_iv.start..w_iv.end).enumerate() {
                            let idx = (f * h_len + h) * w_len + w;
                            gen_indices.push(idx);
                            gen_weights.push(h_mask[hi] * w_mask[wi]);
                            let c = state.coords[idx];
                            for ax in 0..3 {
                                if c[ax][0] < t_min[ax] {
                                    t_min[ax] = c[ax][0];
                                }
                                if c[ax][1] > t_max[ax] {
                                    t_max[ax] = c[ax][1];
                                }
                            }
                        }
                    }
                }
                raw_tiles.push(RawTile {
                    h_iv,
                    w_iv,
                    gen_indices,
                    gen_weights,
                    t_min,
                    t_max,
                });
            }
        }

        // Determine per-tile kept conditioning tokens (verbatim `modality_tiling.py:344-370`):
        // keep when `[start, end)` overlaps tile bounds in all 3 dims OR `time_start < 0`.
        let mut cond_keepers = vec![0usize; num_cond];
        let mut tile_cond_lists: Vec<Vec<usize>> = Vec::with_capacity(raw_tiles.len());
        for raw in &raw_tiles {
            let mut kept = Vec::new();
            for (ci, keeper) in cond_keepers.iter_mut().enumerate() {
                let c = state.coords[state.target_tokens + ci];
                let overlaps_all =
                    (0..3).all(|ax| c[ax][0] < raw.t_max[ax] && c[ax][1] > raw.t_min[ax]);
                let neg_time = c[0][0] < 0.0;
                if overlaps_all || neg_time {
                    *keeper += 1;
                    kept.push(state.target_tokens + ci);
                }
            }
            tile_cond_lists.push(kept);
        }

        let mut tiles = Vec::with_capacity(raw_tiles.len());
        for (raw, cond_indices) in raw_tiles.into_iter().zip(tile_cond_lists) {
            let RawTile {
                h_iv,
                w_iv,
                gen_indices,
                gen_weights: gen_blend_weights,
                t_min,
                ..
            } = raw;
            let cond_blend_weights: Vec<f32> = cond_indices
                .iter()
                .map(|&abs_idx| {
                    let k = cond_keepers[abs_idx - state.target_tokens].max(1);
                    1.0_f32 / (k as f32)
                })
                .collect();
            let mut keep_indices = Vec::with_capacity(gen_indices.len() + cond_indices.len());
            keep_indices.extend_from_slice(&gen_indices);
            keep_indices.extend_from_slice(&cond_indices);

            let normalized_coords: Vec<[[f64; 2]; 3]> = keep_indices
                .iter()
                .map(|&idx| {
                    let mut c = state.coords[idx];
                    if normalize_positions {
                        for ax in 0..3 {
                            c[ax][0] -= t_min[ax];
                            c[ax][1] -= t_min[ax];
                        }
                    }
                    c
                })
                .collect();

            tiles.push(Ltx25SpatialTile {
                h_axis: h_iv,
                w_axis: w_iv,
                gen_indices,
                cond_indices,
                keep_indices,
                normalized_coords,
                gen_blend_weights,
                cond_blend_weights,
            });
        }
        Self { tiles }
    }
}

// ============================================================================
// Verbatim Upstream Audio Duration Snapping (`helpers.py::num_frames_from_audio_duration`)
// & Gemma-4 Prompt Enhancement (`base_encoder.py` + `gemma4_{t2v,i2v}_system_prompt.txt`)
// ============================================================================

/// Convert an effective audio duration (seconds) to a VAE-aligned (`8k + 1`) video frame count at
/// `fps`, matching verbatim `ltx_pipelines/utils/helpers.py::num_frames_from_audio_duration`.
///
/// Floors `duration_secs * fps` before snapping down to `8k + 1` so a leftover half-frame never
/// jumps onto the next grid point beyond the audio clip's length.
pub fn num_frames_from_audio_duration(duration_secs: f64, fps: f64) -> u32 {
    let raw_frames = ((duration_secs.max(0.0) * fps.max(1.0)).floor() as i64).clamp(1, 1024) as u32;
    let time_scale = crate::LTX25_VAE_TEMPORAL_STRIDE;
    ((raw_frames - 1) / time_scale) * time_scale + 1
}

/// Verbatim `GEMMA4_ENHANCE_GENERATION_KWARGS["max_new_tokens"]` (`base_encoder.py:26`).
pub const LTX25_GEMMA4_ENHANCE_MAX_TOKENS: u32 = 600;
/// Verbatim reference image long side (`helpers.py:575`).
pub const LTX25_GEMMA4_ENHANCE_IMAGE_LONG_SIDE: u32 = 896;
/// Media placeholder consumed by `cozy-llama`'s `mtmd` tokenizer.
pub const LTX25_GEMMA4_MEDIA_MARKER: &str = "<__media__>";
/// Gemma-4 stop tokens (`chat_template.jinja` + Gemma-3 fallback).
pub const LTX25_GEMMA4_ENHANCE_STOP_TOKENS: [&str; 3] = ["<turn|>", "<end_of_turn>", "<eos>"];

/// Verbatim upstream `packages/ltx-core/src/ltx_core/text_encoders/gemma/encoders/prompts/gemma4_t2v_system_prompt.txt`.
pub const LTX25_GEMMA4_T2V_SYSTEM_PROMPT: &str = r#"You are given a user's short text-to-video request. Write a single, highly detailed audio-visual caption describing the video that best fulfills that request, in the EXACT style of the training captions used for this video model. The generated video is scored against the user's ORIGINAL request, so preserve every element the user stated; expand faithfully into the full caption style without contradicting or dropping anything they asked for.

Match this captioning style precisely:

1. Begin immediately with the action or visual detail. Do NOT use "The scene opens…", "We see…", "There is…".

2. Objective, observable description only. Do not infer emotions or intentions — describe what is visible and audible (e.g. not "he looks sad" but "his eyebrows angle downward and his lips are pressed together").

3. Full visual detail: environment (materials, textures, lighting, colors), character appearance (clothing, posture, facial details), and the spatial positioning of all elements. When a human appears, identify them specifically (gendered terms when clearly implied; differentiate multiple people consistently) and describe visible physical attributes — apparent gender presentation, skin tone, estimated age group, hair color/length/style, build, clothing and accessories. Do not infer ethnicity, nationality, religion, or culture.

4. Precise motion and cinematic description. For every shot you MUST include, woven naturally into the prose (never as tags or labels):
   - Shot type (exactly one: extreme wide shot / wide shot / medium shot / medium close-up / close-up / extreme close-up)
   - Camera motion (always stated; if none, explicitly say the camera remains static). Camera movement is expected and good — match the user if they specified it, otherwise choose the treatment that best presents the requested scene.
   - Camera viewpoint relative to subject (front-facing / back-facing / side view / over-the-shoulder / top-down / low-angle / high-angle).
   Express these as flowing prose: "a medium shot frames…, captured from a front-facing angle as the camera slowly pans…". Never as "medium shot, static camera —".

5. Complete soundscape, integrated naturally: any dialogue (quote it exactly, in the original language), tone of voice, background music (type, mood, volume changes), and environmental sounds (footsteps, wind, traffic, animals). If the request implies sound, describe it plausibly.

6. Strict chronological, real-time flow using transitions like "Initially…", "A moment later…", "Simultaneously…". Keep every stated action in motion.

7. One single continuous paragraph. No bullet points, no section headers, no labels like "Audio:" or "Visual:". Exhaustive and lossless — include background elements, subtle movements, lighting, secondary sounds — detailed enough to reconstruct the scene. Aim for a rich, complete paragraph (roughly 150–220 words).

If the user wrote in another language, produce the English caption of the same content. Output ONLY the caption text — no JSON, no preamble.

AESTHETIC QUALITY (in addition to the above, without breaking the objective caption style): render the described scene with strong visual production value — cinematic, film-grade color and contrast, beautiful natural lighting, crisp fine detail and texture, pleasing composition and depth. Weave these quality descriptors naturally into the same observable prose (e.g. "warm cinematic lighting", "richly saturated film-grade color", "crisp high-resolution detail") — describe how the exact requested scene LOOKS at its most visually striking, never adding new objects or actions. Keep everything else (framing triple, soundscape, chronological single paragraph, faithfulness) exactly as specified."#;

/// Verbatim upstream `packages/ltx-core/src/ltx_core/text_encoders/gemma/encoders/prompts/gemma4_i2v_system_prompt.txt`.
pub const LTX25_GEMMA4_I2V_SYSTEM_PROMPT: &str = r#"You are given a REFERENCE IMAGE (the exact first frame of the video) and a user's short image-to-video request. Write a single, highly detailed audio-visual caption describing the video that BEGINS from this exact reference image and best fulfills that request, in the EXACT style of the training captions used for this video model. The generated video is scored against the user's ORIGINAL request, so preserve every element the user stated; expand faithfully into the full caption style without contradicting or dropping anything they asked for.

FIRST-FRAME / IMAGE GROUNDING (do this first): the opening of your caption must match the reference image exactly — same subject(s), identity, appearance, clothing, setting, lighting, and composition as shown. The video starts on this frame; describe it faithfully, then narrate chronologically as the user's requested action unfolds from it. Never contradict, replace, or invent things not consistent with the image. Single continuous take — no hard cuts.

Match this captioning style precisely:

1. Begin immediately with the action or visual detail. Do NOT use "The scene opens…", "We see…", "There is…".

2. Objective, observable description only. Do not infer emotions or intentions — describe what is visible and audible (e.g. not "he looks sad" but "his eyebrows angle downward and his lips are pressed together").

3. Full visual detail: environment (materials, textures, lighting, colors), character appearance (clothing, posture, facial details), and the spatial positioning of all elements — grounded in and consistent with the reference image. When a human appears, identify them specifically (gendered terms when clearly implied; differentiate multiple people consistently) and describe visible physical attributes — apparent gender presentation, skin tone, estimated age group, hair color/length/style, build, clothing and accessories. Do not infer ethnicity, nationality, religion, or culture.

4. Precise motion and cinematic description. For every shot you MUST include, woven naturally into the prose (never as tags or labels):
   - Shot type (exactly one: extreme wide shot / wide shot / medium shot / medium close-up / close-up / extreme close-up) — consistent with how the reference image is framed at the start.
   - Camera motion (always stated; if none, explicitly say the camera remains static). Camera movement is expected and good — match the user if they specified it, otherwise choose the treatment that best presents the requested scene starting from this frame.
   - Camera viewpoint relative to subject (front-facing / back-facing / side view / over-the-shoulder / top-down / low-angle / high-angle) — matching the reference image's viewpoint at the opening.
   Express these as flowing prose: "a medium shot frames…, captured from a front-facing angle as the camera slowly pans…". Never as "medium shot, static camera —".

5. Complete soundscape, integrated naturally: any dialogue (quote it exactly, in the original language), tone of voice, background music (type, mood, volume changes), and environmental sounds (footsteps, wind, traffic, animals). If the request implies sound, describe it plausibly.

6. Strict chronological, real-time flow using transitions like "Initially…", "A moment later…", "Simultaneously…". Keep the user's requested motion/action central and in motion throughout.

7. One single continuous paragraph. No bullet points, no section headers, no labels like "Audio:" or "Visual:". Exhaustive and lossless — include background elements, subtle movements, lighting, secondary sounds — detailed enough to reconstruct the scene. Aim for a rich, complete paragraph (roughly 150–220 words).

If the user wrote in another language, produce the English caption of the same content. Output ONLY the caption text — no JSON, no preamble.

AESTHETIC QUALITY (in addition to the above, without breaking the objective caption style or contradicting the reference image): render the described scene with strong visual production value — cinematic, film-grade color and contrast, beautiful natural lighting, crisp fine detail and texture, pleasing composition and depth. Weave these quality descriptors naturally into the same observable prose (e.g. "warm cinematic lighting", "richly saturated film-grade color", "crisp high-resolution detail") — describe how the exact requested scene, starting from this frame, LOOKS at its most visually striking, never adding new objects or actions and never contradicting the first frame. Keep everything else (first-frame grounding, framing triple, soundscape, chronological single paragraph, faithfulness) exactly as specified."#;

/// Format a Gemma-4 chat prompt for LTX-2.5 prompt enhancement matching verbatim
/// `google/gemma-4` `chat_template.jinja` (`enable_thinking=false`, `add_generation_prompt=true`)
/// and `LTXGemmaTextEncoder.enhance_t2v` / `enhance_i2v`.
///
/// Strips any `<__media__>` literal from user text before formatting so user text cannot forge
/// extra image markers.
pub fn format_ltx25_gemma4_enhancer_prompt(prompt: &str, is_i2v: bool) -> String {
    let safe_prompt = prompt.replace(LTX25_GEMMA4_MEDIA_MARKER, "").trim().to_owned();
    if is_i2v {
        format!(
            "<|turn>system\n{}<turn|>\n<|turn>user\n{}User Raw Input Prompt: {}.<turn|>\n<|turn>model\n<|channel>thought\n<channel|>",
            LTX25_GEMMA4_I2V_SYSTEM_PROMPT.trim(),
            LTX25_GEMMA4_MEDIA_MARKER,
            safe_prompt
        )
    } else {
        format!(
            "<|turn>system\n{}<turn|>\n<|turn>user\nuser prompt: {}<turn|>\n<|turn>model\n<|channel>thought\n<channel|>",
            LTX25_GEMMA4_T2V_SYSTEM_PROMPT.trim(),
            safe_prompt
        )
    }
}

/// Clean an enhanced Gemma-4 prompt response matching verbatim
/// `ltx_pipelines/utils/helpers.py::clean_response` plus Gemma-4 `<|channel>...<channel|>`
/// thought-block stripping.
pub fn clean_ltx25_enhanced_prompt(raw: &str) -> String {
    // 1. Strip any `<|channel>...<channel|>` reasoning blocks emitted by Gemma-4.
    let mut stripped = String::with_capacity(raw.len());
    for part in raw.split("<channel|>") {
        if let Some((before, _)) = part.split_once("<|channel>") {
            stripped.push_str(before);
        } else {
            stripped.push_str(part);
        }
    }
    // 2. Replace curly quotes, dashes, NBSP, prime, minus (`helpers.py:557`).
    let mut translated = String::with_capacity(stripped.len());
    for ch in stripped.chars() {
        let mapped = match ch {
            '\u{2018}' | '\u{2019}' | '\u{2032}' => '\'',
            '\u{201c}' | '\u{201d}' => '"',
            '\u{2014}' | '\u{2013}' | '\u{2212}' => '-',
            '\u{00a0}' => ' ',
            other => other,
        };
        translated.push(mapped);
    }
    // 3. Drop leading non-alphabetic characters (`helpers.py:565-568`).
    let trimmed = translated.trim();
    if let Some((idx, _)) = trimmed.char_indices().find(|&(_, c)| c.is_alphabetic()) {
        trimmed[idx..].trim().to_owned()
    } else {
        trimmed.to_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dfr_canvas_layout_matches_upstream_segment_selection() {
        // 121 frames -> content=120 -> 120 % 24 == 0 (pad 0), 120 % 32 == 24 (pad 8) -> seg=24.
        let (padded, seg, pos) = dfr_resolve_canvas(121).unwrap();
        assert_eq!(padded, 121);
        assert_eq!(seg, 24);
        assert_eq!(pos, vec![24, 48, 72, 96, 120]);

        // 97 frames -> content=96 -> both 24 and 32 give pad 0 -> tie breaks to larger (32).
        let (padded, seg, pos) = dfr_resolve_canvas(97).unwrap();
        assert_eq!(padded, 97);
        assert_eq!(seg, 32);
        assert_eq!(pos, vec![32, 64, 96]);

        // 25 frames -> content=24 -> seg=24, pos=[24].
        let (padded, seg, pos) = dfr_resolve_canvas(25).unwrap();
        assert_eq!(padded, 25);
        assert_eq!(seg, 24);
        assert_eq!(pos, vec![24]);

        // Conditioning FPS snapping.
        assert_eq!(dfr_conditioning_fps(24.0), 24.0);
        assert_eq!(dfr_conditioning_fps(30.0), 30.0);
        assert_eq!(dfr_conditioning_fps(48.0), 60.0);
    }

    #[test]
    fn dfr_epilogue_tiling_covers_4k_and_blends_to_unity() {
        // 4K UHD: 3840x2176 -> latent 120x68.
        let h_tiles = dfr_epilogue_tile_count(68);
        let w_tiles = dfr_epilogue_tile_count(120);
        assert_eq!(h_tiles, 3);
        assert_eq!(w_tiles, 4);

        let h_ivs = dfr_split_axis_by_count(68, h_tiles, DFR_EPILOGUE_SPATIAL_OVERLAP);
        let mut h_sum = vec![0.0_f32; 68];
        for iv in &h_ivs {
            let m = compute_trapezoidal_mask_1d(iv.len(), iv.left_ramp, iv.right_ramp, false);
            for (local, &w) in m.iter().enumerate() {
                h_sum[iv.start + local] += w;
            }
        }
        for (i, &s) in h_sum.iter().enumerate() {
            assert!((s - 1.0).abs() < 1e-5, "h_sum[{i}] = {s} != 1.0");
        }
    }

    #[test]
    fn keyframe_and_reference_video_rope_coords_match_upstream() {
        let cfg = Ltx25Config::ltx25_22b();
        let kf = Ltx25KeyframeConditioning::single_frame(vec![0.0; 128 * 4], 2, 2, 120, 1.0).unwrap();
        let coords = kf.rope_coords(&cfg, 24.0);
        assert_eq!(coords.len(), 4);
        assert!((coords[0][0][0] - 120.0 / 24.0).abs() < 1e-9);
        assert!((coords[0][0][1] - 121.0 / 24.0).abs() < 1e-9);
        assert_eq!(coords[3][1], [32.0, 64.0]);
        assert_eq!(coords[3][2], [32.0, 64.0]);

        // Reference video with downscale_factor=2 doubles spatial bounds.
        let rv = Ltx25ReferenceVideoConditioning::new(
            vec![0.0; 128 * 2 * 2 * 2],
            2,
            2,
            2,
            2,
            1,
            1.0,
            1.0,
        )
        .unwrap();
        let rcoords = rv.rope_coords(&cfg, 24.0);
        assert_eq!(rcoords.len(), 8);
        assert_eq!(rcoords[0][1], [0.0, 64.0]);
        assert_eq!(rcoords[0][2], [0.0, 64.0]);
        assert_eq!(rcoords[3][1], [64.0, 128.0]);
        assert_eq!(rcoords[3][2], [64.0, 128.0]);
    }

    #[test]
    fn ic_lora_safetensors_metadata_parser_reads_scale_factors() {
        let header = serde_json::json!({
            "__metadata__": {
                "reference_downscale_factor": "2",
                "reference_temporal_scale_factor": "4"
            }
        });
        let hbytes = serde_json::to_vec(&header).unwrap();
        let mut buf = (hbytes.len() as u64).to_le_bytes().to_vec();
        buf.extend_from_slice(&hbytes);
        let meta = read_ic_lora_metadata_from_safetensors(&buf);
        assert_eq!(meta.reference_downscale_factor, 2);
        assert_eq!(meta.reference_temporal_scale_factor, 4);
    }

    #[test]
    fn self_attention_bias_blocks_cross_ref_and_attenuates_cross_attention() {
        let groups = vec![
            AppendedTokenGroup {
                start: 4,
                len: 2,
                attention_strength: 0.5,
            },
            AppendedTokenGroup {
                start: 6,
                len: 2,
                attention_strength: 1.0,
            },
        ];
        let bias = build_self_attention_bias_f32(4, 8, &groups).expect("must emit bias");
        assert_eq!(bias[1], 0.0); // noisy -> noisy
        assert!((bias[4] - 0.5_f32.ln()).abs() < 1e-6); // noisy -> ref0
        assert!((bias[4 * 8] - 0.5_f32.ln()).abs() < 1e-6); // ref0 -> noisy
        assert_eq!(bias[4 * 8 + 5], 0.0); // ref0 -> ref0
        assert!(bias[4 * 8 + 6] < -1e8); // ref0 -> ref1 blocked
        assert!(bias[6 * 8 + 4] < -1e8); // ref1 -> ref0 blocked
        assert_eq!(bias[6], 0.0); // noisy -> ref1 full
    }

    #[test]
    fn audio_duration_frame_snapping_and_gemma4_prompt_enhancer_formatting() {
        // 5.0s @ 24fps = 120 raw frames -> floor-snap to 8k+1 = 113; 5.05s = 121 raw -> 121.
        assert_eq!(num_frames_from_audio_duration(5.0, 24.0), 113);
        assert_eq!(num_frames_from_audio_duration(5.05, 24.0), 121);
        assert_eq!(num_frames_from_audio_duration(0.0, 24.0), 1);

        let t2v = format_ltx25_gemma4_enhancer_prompt("A cat surfing <__media__> waves", false);
        assert!(t2v.starts_with("<|turn>system\n"));
        assert!(t2v.contains(
            "<|turn>user\nuser prompt: A cat surfing  waves<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
        ));
        assert!(!t2v.contains("<__media__>"));

        let i2v = format_ltx25_gemma4_enhancer_prompt("The cat leaps", true);
        assert!(i2v.contains(
            "<|turn>user\n<__media__>User Raw Input Prompt: The cat leaps.<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
        ));

        let cleaned = clean_ltx25_enhanced_prompt(
            "<|channel>thought\nplanning...<channel|>\n  \"A sleek \u{2018}cat\u{2019} \u{2014} surfing.\"",
        );
        assert_eq!(cleaned, "A sleek 'cat' - surfing.\"");
    }

    #[test]
    fn appended_keyframe_and_reference_video_preserve_clean_latent_at_zero_noise_with_partial_strength()
    {
        let cfg = Ltx25Config::ltx25_22b();
        let grid = Ltx25LatentGrid::from_pixels(9, 64, 64, 24.0).unwrap();
        let v_c = cfg.in_channels as usize;
        let mask = TemporalRegionMask::t2v(grid);
        let clean_target = vec![0.25_f32; grid.video_tokens() * v_c];
        let kf_val = 2.0_f32;
        let rv_val = -3.0_f32;
        let cond = Ltx25ConditioningSet {
            keyframes: vec![
                Ltx25KeyframeConditioning::single_frame(
                    vec![kf_val; v_c * grid.latent_height * grid.latent_width],
                    grid.latent_height,
                    grid.latent_width,
                    8,
                    0.5,
                )
                .unwrap(),
            ],
            reference_videos: vec![
                Ltx25ReferenceVideoConditioning::new(
                    vec![rv_val; v_c * grid.latent_frames * grid.latent_height * grid.latent_width],
                    grid.latent_frames,
                    grid.latent_height,
                    grid.latent_width,
                    1,
                    1,
                    0.4,
                    1.0,
                )
                .unwrap(),
            ],
            ..Default::default()
        };
        let state = Ltx25ExtendedVideoState::build(
            &cfg,
            &mask,
            &clean_target,
            None,
            &cond,
            0.0,
            42,
            0,
            24.0,
        )
        .unwrap();
        let kf_start = grid.video_tokens() * v_c;
        let kf_len = grid.tokens_per_frame() * v_c;
        for &v in &state.initial_video_f32[kf_start..kf_start + kf_len] {
            assert!((v - kf_val).abs() < 1e-6, "keyframe shrank: {v} != {kf_val}");
        }
        let rv_start = kf_start + kf_len;
        let rv_len = grid.video_tokens() * v_c;
        for &v in &state.initial_video_f32[rv_start..rv_start + rv_len] {
            assert!((v - rv_val).abs() < 1e-6, "ref video shrank: {v} != {rv_val}");
        }
    }
}
