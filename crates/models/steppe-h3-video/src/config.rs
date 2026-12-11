//! Configuration, H3 latent frame geometry, upscale modes, and checkpoint detection for
//! `TensorForger/Steppe-H3-Video` (`#4311`).

use serde::{Deserialize, Serialize};
use tensorfs::format::Component;

use crate::{Result, SteppeH3VideoError};

/// MiniMax-H3 video latent channel count.
pub const STEPPE_LATENT_CHANNELS: usize = 24;
/// Spatial attention window size (`8×8` latent tokens).
pub const STEPPE_WINDOW_SIZE: usize = 8;
/// Shifted-window circular roll offset on odd blocks (`WINDOW_SIZE / 2 = 4`).
pub const STEPPE_WINDOW_SHIFT: usize = 4;
/// Axial RoPE base frequency (`ROPE_BASE = 100.0`).
pub const STEPPE_ROPE_BASE: f64 = 100.0;
/// Sinusoidal conditioning embedding width (`FREQUENCY_DIM = 256`).
pub const STEPPE_FREQUENCY_DIM: usize = 256;
/// MiniMax-H3 video VAE pixel frames per chunk (`H3_CHUNK_FRAMES = 17`).
pub const STEPPE_H3_CHUNK_FRAMES: usize = 17;
/// MiniMax-H3 video VAE latent frames per chunk (`H3_LATENTS_PER_CHUNK = 5`).
pub const STEPPE_H3_LATENTS_PER_CHUNK: usize = 5;
/// MiniMax-H3 video VAE dropped trailing latent tokens (`H3_TOKEN_DROP = 3`).
pub const STEPPE_H3_TOKEN_DROP: usize = 3;
/// MiniMax-H3 video VAE spatial compression factor (`16×`).
pub const STEPPE_H3_SPATIAL_COMPRESSION: usize = 16;
/// Number of learned upscale mode embeddings (`0=spatiotemporal, 1=spatial, 2=temporal`).
pub const STEPPE_NUM_MODES: usize = 3;
/// Number of H3 frame phase embeddings (`frame_idx % 5`).
pub const STEPPE_NUM_PHASES: usize = 5;
/// Exact tensor count of `steppe_h3_video_259M_4step.safetensors`.
pub const STEPPE_4STEP_TENSOR_COUNT: usize = 377;
/// Exact tensor count of `steppe_h3_video_259M_base.safetensors`.
pub const STEPPE_BASE_TENSOR_COUNT: usize = 373;
/// Exact parameter count of `steppe_h3_video_259M_4step.safetensors` (including residual buffers).
pub const STEPPE_4STEP_PARAM_COUNT: u64 = 259_893_672;
/// Exact parameter count of `steppe_h3_video_259M_base.safetensors` (including residual buffers).
pub const STEPPE_BASE_PARAM_COUNT: u64 = 259_499_432;

/// Steppe-H3-Video upscale mode matching `UPSCALE_MODES` (`mode_embedding` / `residual_{mean,std}` row index).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SteppeUpscaleMode {
    /// Mode 0: 2× spatial + 2× temporal (`(T_s, h, w) -> (2*T_s - 2, 2h, 2w)`).
    Spatiotemporal = 0,
    /// Mode 1: 2× spatial only (`(T_s, h, w) -> (T_s, 2h, 2w)`).
    Spatial = 1,
    /// Mode 2: 2× temporal only (`(T_s, H, W) -> (2*T_s - 2, H, W)`).
    Temporal = 2,
}

impl SteppeUpscaleMode {
    /// Construct from `(spatial, temporal)` boolean flags; refuses `(false, false)`.
    pub fn from_flags(spatial: bool, temporal: bool) -> Result<Self> {
        match (spatial, temporal) {
            (true, true) => Ok(Self::Spatiotemporal),
            (true, false) => Ok(Self::Spatial),
            (false, true) => Ok(Self::Temporal),
            (false, false) => Err(SteppeH3VideoError::Config(
                "Steppe-H3-Video requires at least one of spatial=true or temporal=true".into(),
            )),
        }
    }

    /// Parse from string (`"spatiotemporal" | "spatial" | "temporal"`).
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "spatiotemporal" | "both" | "2x2x" | "spatial_temporal" => Ok(Self::Spatiotemporal),
            "spatial" | "2x" | "spatial_2x" => Ok(Self::Spatial),
            "temporal" | "fps" | "temporal_2x" | "48fps" => Ok(Self::Temporal),
            other => Err(SteppeH3VideoError::Config(format!(
                "unknown Steppe upscale mode {other:?}; expected spatiotemporal|spatial|temporal"
            ))),
        }
    }

    /// Embedding & residual-stats row index (`0`, `1`, or `2`).
    #[inline]
    pub const fn mode_id(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn is_spatial(self) -> bool {
        matches!(self, Self::Spatiotemporal | Self::Spatial)
    }

    #[inline]
    pub const fn is_temporal(self) -> bool {
        matches!(self, Self::Spatiotemporal | Self::Temporal)
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Spatiotemporal => "spatiotemporal",
            Self::Spatial => "spatial",
            Self::Temporal => "temporal",
        }
    }
}

/// Exact structural hyperparameters of `TensorForger/Steppe-H3-Video` (`H3VideoMultistepStudentTransformer`
/// / `H3VideoUpscalerTransformer`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SteppeH3VideoConfig {
    pub in_channels: usize,
    pub width: usize,
    pub depth: usize,
    pub head_dim: usize,
    pub mlp_ratio: usize,
    pub condition_dim: usize,
    pub frequency_dim: usize,
    pub source_encoder_blocks: usize,
    pub source_encoder_groups: usize,
    pub spatiotemporal_every: usize,
    pub window_size: usize,
    pub rope_base: f64,
    pub norm_eps: f32,
    /// `true` for `steppe_h3_video_259M_4step` (377 tensors, includes `conditioning.guidance_projection`);
    /// `false` for `steppe_h3_video_259M_base` (373 tensors).
    pub guided: bool,
}

impl SteppeH3VideoConfig {
    /// Canonical 259.9M 4-step distilled student (`steppe_h3_video_259M_4step.safetensors`, 377 tensors).
    pub fn canonical_4step() -> Self {
        Self {
            in_channels: STEPPE_LATENT_CHANNELS,
            width: 768,
            depth: 16,
            head_dim: 64,
            mlp_ratio: 4,
            condition_dim: 512,
            frequency_dim: STEPPE_FREQUENCY_DIM,
            source_encoder_blocks: 2,
            source_encoder_groups: 32,
            spatiotemporal_every: 4,
            window_size: STEPPE_WINDOW_SIZE,
            rope_base: STEPPE_ROPE_BASE,
            norm_eps: 1e-6,
            guided: true,
        }
    }

    /// Canonical 259.5M 30-step rectified flow base model (`steppe_h3_video_259M_base.safetensors`, 373 tensors).
    pub fn canonical_base() -> Self {
        Self {
            guided: false,
            ..Self::canonical_4step()
        }
    }

    /// Number of attention heads (`width / head_dim`, `12` for canonical).
    #[inline]
    pub const fn num_heads(&self) -> usize {
        self.width / self.head_dim
    }

    /// Feed-forward intermediate width (`width * mlp_ratio`, `3072` for canonical).
    #[inline]
    pub const fn ffn_dim(&self) -> usize {
        self.width * self.mlp_ratio
    }

    /// Whether block `idx` has the 3D spatiotemporal window attention sublayer (`idx % 4 == 3`: blocks 3, 7, 11, 15).
    #[inline]
    pub const fn is_spatiotemporal_block(&self, idx: usize) -> bool {
        self.spatiotemporal_every > 0 && (idx + 1).is_multiple_of(self.spatiotemporal_every)
    }

    /// Whether block `idx` uses circular shifted windows (`idx % 2 == 1`, `shift = window_size / 2 = 4`).
    #[inline]
    pub const fn is_shifted_block(&self, idx: usize) -> bool {
        !idx.is_multiple_of(2)
    }

    /// Circular shift offset (`window_size / 2 = 4` on odd blocks, `0` on even blocks).
    #[inline]
    pub const fn block_shift(&self, idx: usize) -> usize {
        if self.is_shifted_block(idx) {
            self.window_size / 2
        } else {
            0
        }
    }

    /// Number of AdaLN modulation sublayers for block `idx` (`4` for spatiotemporal blocks, `3` for regular blocks).
    #[inline]
    pub const fn block_sublayers(&self, idx: usize) -> usize {
        if self.is_spatiotemporal_block(idx) {
            4
        } else {
            3
        }
    }

    /// Validate structural invariants before loading or executing.
    pub fn validate(&self) -> Result<()> {
        if self.in_channels == 0 || self.width == 0 || self.depth == 0 || self.head_dim == 0 {
            return Err(SteppeH3VideoError::Config(format!(
                "invalid zero dimension in SteppeH3VideoConfig: in_channels={}, width={}, depth={}, head_dim={}",
                self.in_channels, self.width, self.depth, self.head_dim
            )));
        }
        if !self.width.is_multiple_of(self.head_dim) {
            return Err(SteppeH3VideoError::Config(format!(
                "width ({}) must be divisible by head_dim ({})",
                self.width, self.head_dim
            )));
        }
        if !self.head_dim.is_multiple_of(2) || self.head_dim < 6 {
            return Err(SteppeH3VideoError::Config(format!(
                "head_dim ({}) must be even and >= 6 for 3D axial RoPE",
                self.head_dim
            )));
        }
        if self.mlp_ratio == 0 || self.condition_dim == 0 || !self.frequency_dim.is_multiple_of(2) || self.frequency_dim == 0 {
            return Err(SteppeH3VideoError::Config(format!(
                "invalid mlp_ratio={}, condition_dim={}, frequency_dim={}",
                self.mlp_ratio, self.condition_dim, self.frequency_dim
            )));
        }
        if self.source_encoder_groups == 0 || !self.width.is_multiple_of(self.source_encoder_groups) {
            return Err(SteppeH3VideoError::Config(format!(
                "width ({}) must be divisible by source_encoder_groups ({})",
                self.width, self.source_encoder_groups
            )));
        }
        if self.window_size == 0 || !self.window_size.is_multiple_of(2) {
            return Err(SteppeH3VideoError::Config(format!(
                "window_size ({}) must be a positive even integer",
                self.window_size
            )));
        }
        Ok(())
    }

    /// Infer exact `SteppeH3VideoConfig` from a `cozytensors/1` [`Component`] header.
    pub fn from_component(component: &Component) -> Result<Self> {
        let mut cfg = Self::canonical_base();

        let json: serde_json::Value =
            serde_json::from_slice(&tensorfs::format::config_json(&component.config))
                .unwrap_or_else(|_| serde_json::Value::Object(Default::default()));
        let model_cfg = json.get("model_config").unwrap_or(&json);
        let get_usize = |k: &str| {
            model_cfg
                .get(k)
                .or_else(|| json.get(k))
                .and_then(serde_json::Value::as_u64)
                .and_then(|v| usize::try_from(v).ok())
        };

        let mut max_block: Option<usize> = None;
        let mut max_src_block: Option<usize> = None;
        let mut first_st_block: Option<usize> = None;
        let mut has_guidance = false;
        let mut ffn_dim_inferred: Option<usize> = None;

        for t in &component.tensors {
            if t.key == "conditioning.guidance_projection.0.weight" {
                has_guidance = true;
            } else if t.key == "conditioning.sigma_projection.0.weight" && t.shape.len() == 2 {
                cfg.condition_dim = t.shape[0] as usize;
                cfg.frequency_dim = t.shape[1] as usize;
            } else if t.key == "source_encoder.input_conv.weight" && t.shape.len() == 4 {
                cfg.width = t.shape[0] as usize;
                cfg.in_channels = t.shape[1] as usize;
            } else if t.key == "blocks.0.query_norm.weight" && t.shape.len() == 1 {
                cfg.head_dim = t.shape[0] as usize;
            } else if t.key == "blocks.0.feed_forward_input.weight" && t.shape.len() == 2 {
                ffn_dim_inferred = Some(t.shape[0] as usize);
                cfg.width = t.shape[1] as usize;
            } else if let Some(rest) = t.key.strip_prefix("blocks.")
                && let Some((idx_str, suffix)) = rest.split_once('.')
                && let Ok(idx) = idx_str.parse::<usize>()
            {
                max_block = Some(max_block.map_or(idx, |m| m.max(idx)));
                if suffix == "spatiotemporal.qkv.weight" {
                    first_st_block = Some(first_st_block.map_or(idx, |m| m.min(idx)));
                }
            } else if let Some(rest) = t.key.strip_prefix("source_encoder.blocks.")
                && let Some((idx_str, _)) = rest.split_once('.')
                && let Ok(idx) = idx_str.parse::<usize>()
            {
                max_src_block = Some(max_src_block.map_or(idx, |m| m.max(idx)));
            }
        }

        if let Some(v) = get_usize("width") {
            cfg.width = v;
        }
        if let Some(v) = get_usize("depth") {
            cfg.depth = v;
        } else if let Some(m) = max_block {
            cfg.depth = m + 1;
        }
        if let Some(v) = get_usize("head_dim") {
            cfg.head_dim = v;
        }
        if let Some(v) = get_usize("mlp_ratio") {
            cfg.mlp_ratio = v;
        } else if let Some(fd) = ffn_dim_inferred
            && cfg.width > 0
            && fd.is_multiple_of(cfg.width)
        {
            cfg.mlp_ratio = fd / cfg.width;
        }
        if let Some(v) = get_usize("condition_dim") {
            cfg.condition_dim = v;
        }
        if let Some(v) = get_usize("source_encoder_blocks") {
            cfg.source_encoder_blocks = v;
        } else if let Some(m) = max_src_block {
            cfg.source_encoder_blocks = m + 1;
        }
        if let Some(v) = get_usize("spatiotemporal_every") {
            cfg.spatiotemporal_every = v;
        } else if let Some(st_idx) = first_st_block {
            cfg.spatiotemporal_every = st_idx + 1;
        }
        if let Some(v) = get_usize("window_size") {
            cfg.window_size = v;
        }
        if !cfg.width.is_multiple_of(cfg.source_encoder_groups) {
            cfg.source_encoder_groups = gcd(cfg.width, 32).max(1);
        }
        cfg.guided = has_guidance;
        cfg.validate()?;
        Ok(cfg)
    }
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Structural heuristic identifying a `Steppe-H3-Video` component even when `ClassRef` is absent.
pub fn looks_like_steppe_h3_video_component(component: &Component) -> bool {
    let has_residual_mean = component.tensors.iter().any(|t| t.key == "residual_mean");
    let has_residual_std = component.tensors.iter().any(|t| t.key == "residual_std");
    let has_phase = component
        .tensors
        .iter()
        .any(|t| t.key == "phase_embedding.weight");
    let has_src_tc = component
        .tensors
        .iter()
        .any(|t| t.key == "source_encoder.temporal_correction.weight");
    let has_blk_temp = component
        .tensors
        .iter()
        .any(|t| t.key == "blocks.0.temporal.weight");
    has_residual_mean && has_residual_std && has_phase && has_src_tc && has_blk_temp
}

// ============================================================================
// H3 Video Latent Frame Geometry & Temporal Time Centers
// ============================================================================

/// Validate that a source latent frame count lies on MiniMax-H3's `1` or `2 + 5n` grid
/// (and `>= 7` when temporal 2× upscaling is requested).
pub fn validate_source_frames(t_src: usize, temporal: bool) -> Result<()> {
    let valid_grid = t_src == 1
        || (t_src >= 2 && (t_src - 2).is_multiple_of(STEPPE_H3_LATENTS_PER_CHUNK));
    if !valid_grid {
        return Err(SteppeH3VideoError::Geometry(format!(
            "source latent frame count T_s={t_src} must be 1 or 2 + 5*n (e.g. 2, 7, 12, 17, 22, 37)"
        )));
    }
    if temporal && t_src < 7 {
        return Err(SteppeH3VideoError::Geometry(format!(
            "temporal 2x upscaling requires T_s >= 7 (22 pixel frames), got T_s={t_src}"
        )));
    }
    Ok(())
}

/// Compute target latent frame count (`2 * T_s - 2` if `temporal`, else `T_s`).
pub fn target_frame_count(t_src: usize, temporal: bool) -> Result<usize> {
    validate_source_frames(t_src, temporal)?;
    Ok(if temporal { 2 * t_src - 2 } else { t_src })
}

/// Number of pixel frames represented by `t_lat` MiniMax-H3 video latent frames
/// (`1 -> 1`, `2 + 5n -> 5 + 17n`).
pub fn pixel_frames_of(t_lat: usize) -> Result<usize> {
    validate_source_frames(t_lat, false)?;
    if t_lat == 1 {
        Ok(1)
    } else {
        Ok(5 + STEPPE_H3_CHUNK_FRAMES * ((t_lat - 2) / STEPPE_H3_LATENTS_PER_CHUNK))
    }
}

/// Exact H3 video VAE latent time centers matching `steppe/h3_video_transformer.py`:
/// each 17-frame chunk produces 5 latents covering `[start]`, `[start+1..+4]`, `[start+5..+8]`,
/// `[start+9..+12]`, `[start+13..+16]`, clamped to `num_pixel_frames - 1`, dropping the final 3.
pub fn latent_time_centers(num_pixel_frames: usize, frame_step: f32) -> Result<Vec<f32>> {
    if num_pixel_frames == 0 {
        return Err(SteppeH3VideoError::Geometry(
            "num_pixel_frames must be positive".into(),
        ));
    }
    if num_pixel_frames == 1 {
        return Ok(vec![0.0]);
    }
    let num_chunks = num_pixel_frames.div_ceil(STEPPE_H3_CHUNK_FRAMES);
    let mut centers = Vec::with_capacity(num_chunks * STEPPE_H3_LATENTS_PER_CHUNK);
    let last = num_pixel_frames - 1;
    for chunk in 0..num_chunks {
        let start = chunk * STEPPE_H3_CHUNK_FRAMES;
        centers.push((start.min(last) as f32) * frame_step);
        for g in 0..4 {
            let mut sum = 0.0f32;
            for k in 0..4 {
                sum += (start + 1 + 4 * g + k).min(last) as f32;
            }
            centers.push((sum / 4.0) * frame_step);
        }
    }
    if centers.len() <= STEPPE_H3_TOKEN_DROP {
        return Err(SteppeH3VideoError::Geometry(format!(
            "num_pixel_frames={num_pixel_frames} produced too few centers ({})",
            centers.len()
        )));
    }
    centers.truncate(centers.len() - STEPPE_H3_TOKEN_DROP);
    Ok(centers)
}

/// One target frame's linear temporal interpolation pair `(first_src_idx, second_src_idx, weight)`
/// such that `interp[t] = src[first] * (1.0 - weight) + src[second] * weight`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TemporalInterpStep {
    pub first: usize,
    pub second: usize,
    pub weight: f32,
}

/// Compute exact temporal interpolation table from `t_src` to `t_tgt = 2 * t_src - 2`.
pub fn temporal_interpolation(t_src: usize, t_tgt: usize) -> Result<Vec<TemporalInterpStep>> {
    validate_source_frames(t_src, true)?;
    let expected_tgt = 2 * t_src - 2;
    if t_tgt != expected_tgt {
        return Err(SteppeH3VideoError::Geometry(format!(
            "temporal_interpolation expects t_tgt={expected_tgt} for t_src={t_src}, got {t_tgt}"
        )));
    }
    let src_times = latent_time_centers(pixel_frames_of(t_src)?, 2.0)?;
    let tgt_times = latent_time_centers(pixel_frames_of(t_tgt)?, 1.0)?;
    if src_times.len() != t_src || tgt_times.len() != t_tgt {
        return Err(SteppeH3VideoError::Geometry(format!(
            "latent_time_centers length mismatch: src={} (expected {t_src}), tgt={} (expected {t_tgt})",
            src_times.len(),
            tgt_times.len()
        )));
    }

    let mut steps = Vec::with_capacity(t_tgt);
    for &tv in &tgt_times {
        let second = src_times
            .iter()
            .position(|&st| st >= tv)
            .unwrap_or(t_src - 1);
        let first = if src_times[second] > tv {
            second.saturating_sub(1)
        } else {
            second
        };
        let span = src_times[second] - src_times[first];
        let weight = if span == 0.0 {
            0.0
        } else {
            ((tv - src_times[first]) / span).clamp(0.0, 1.0)
        };
        steps.push(TemporalInterpStep {
            first,
            second,
            weight,
        });
    }
    Ok(steps)
}

/// Required bottom/right replicate padding `(pad_h, pad_w)` on the source latent so the target
/// latent spatial dimensions are multiples of `window_size` (`8`).
#[inline]
pub fn source_spatial_padding(h_src: usize, w_src: usize, spatial: bool, window_size: usize) -> (usize, usize) {
    let multiple = if spatial {
        (window_size / 2).max(1)
    } else {
        window_size.max(1)
    };
    let pad_h = (multiple - (h_src % multiple)) % multiple;
    let pad_w = (multiple - (w_src % multiple)) % multiple;
    (pad_h, pad_w)
}
